"""Tests for the local batch download/extract loop (no network: download and run are faked)."""
import json

import pytest

from extraction.batch import main, session_files


@pytest.fixture
def split_file(tmp_path):
    split = {"exploration": ["P001", "P002", "P003"], "confirmation": ["P009"],
             "sessions": {"P001": [1], "P002": [1, 2], "P003": [1], "P009": [1]}}
    f = tmp_path / "split.json"
    f.write_text(json.dumps(split))
    return f


def fake_download(calls=None):
    """snapshot_download stand-in: writes every requested file under local_dir."""
    def download(repo_id, repo_type, local_dir, allow_patterns, max_workers=4):
        if calls is not None:
            calls.append(list(allow_patterns))
        for p in allow_patterns:
            f = local_dir / p
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("x")
    return download


def args(tmp_path, split_file, *extra):
    return ["--split", str(split_file), "--subset", "exploration", "--batch", "2",
            "--out", str(tmp_path / "out"), "--data", str(tmp_path / "data"), *extra]


def test_session_files_lists_the_emotion_video_files_and_metadata():
    f = session_files("P001", 1)
    assert len(f) == 3 and f[-1] == "PREPROCESSED/P001/P001_day-1_metadata.json"
    assert not any("resting-state" in p for p in f)


def test_confirmation_requires_frozen_settings(tmp_path, split_file):
    with pytest.raises(SystemExit, match="settings"):
        main(["--split", str(split_file), "--subset", "confirmation", "--out", str(tmp_path)])


def test_batch_deletes_raw_files_after_extraction(tmp_path, split_file, monkeypatch):
    runs = []
    monkeypatch.setattr("extraction.batch.snapshot_download", fake_download())
    monkeypatch.setattr("extraction.batch.run", lambda *a, **k: runs.append(a))
    main(args(tmp_path, split_file))
    assert not list((tmp_path / "data").rglob("*.bdf"))
    assert len(runs) == 2                                  # 3 participants, batches of 2
    assert (tmp_path / "data" / "labels_train.csv").exists()   # kept
    assert not (tmp_path / "data" / "PREPROCESSED" / "P001").exists()


def test_preexisting_files_survive_and_done_sessions_skipped(tmp_path, split_file, monkeypatch):
    data = tmp_path / "data"
    keep = data / "PREPROCESSED" / "P001" / session_files("P001", 1)[0].split("/")[-1]
    keep.parent.mkdir(parents=True)
    keep.write_text("pilot")
    (data / "labels_train.csv").write_text("x")
    done = tmp_path / "out" / "sessions"
    done.mkdir(parents=True)
    (done / "P003_day-1.csv.gz").write_text("x")           # P003 fully done
    calls = []
    monkeypatch.setattr("extraction.batch.snapshot_download", fake_download(calls))
    monkeypatch.setattr("extraction.batch.run", lambda *a, **k: None)
    main(args(tmp_path, split_file))
    assert keep.read_text() == "pilot"                     # pre-existing file never deleted
    assert not any("P003" in p for c in calls for p in c)
    assert not any("labels_train.csv" in p for c in calls for p in c)   # already present


def test_settings_file_is_passed_to_run(tmp_path, split_file, monkeypatch):
    sf = tmp_path / "s.json"
    sf.write_text(json.dumps({"settings": [{"a": 1}]}))
    seen = []
    monkeypatch.setattr("extraction.batch.snapshot_download", fake_download())
    monkeypatch.setattr("extraction.batch.run", lambda *a, **k: seen.append(k))
    main(args(tmp_path, split_file, "--settings", str(sf), "--workers", "2"))
    assert seen[0]["settings"] == [{"a": 1}] and seen[0]["workers"] == 2


def flaky_download(failures):
    """Fails `failures[0]` times, then writes the files like fake_download."""
    ok = fake_download()

    def download(**kwargs):
        if failures[0] > 0:
            failures[0] -= 1
            raise ConnectionError("hub unreachable")
        ok(**kwargs)
    return download


def test_download_is_retried_with_backoff(tmp_path, split_file, monkeypatch):
    sleeps, runs = [], []
    monkeypatch.setattr("extraction.batch.time.sleep", sleeps.append)
    monkeypatch.setattr("extraction.batch.snapshot_download", flaky_download([2]))
    monkeypatch.setattr("extraction.batch.run", lambda *a, **k: runs.append(k["pids"]))
    main(args(tmp_path, split_file))
    assert sleeps == [10, 30] and runs == [["P001", "P002"], ["P003"]]


def test_batch_is_skipped_after_three_retries_and_loop_continues(tmp_path, split_file, monkeypatch, capsys):
    sleeps, runs = [], []
    monkeypatch.setattr("extraction.batch.time.sleep", sleeps.append)
    monkeypatch.setattr("extraction.batch.snapshot_download", flaky_download([4]))   # first batch: 4 failures
    monkeypatch.setattr("extraction.batch.run", lambda *a, **k: runs.append(k["pids"]))
    main(args(tmp_path, split_file))
    assert sleeps == [10, 30, 90] and runs == [["P003"]]
    assert "skipped" in capsys.readouterr().out
    failed = (tmp_path / "out" / "sessions" / "failed.tsv").read_text()
    assert "P001" in failed and "ConnectionError" in failed
    assert not list((tmp_path / "data").rglob("*.bdf"))


def test_clean_subset_requires_settings(tmp_path, split_file):
    sub = tmp_path / "sub.json"
    sub.write_text(json.dumps({"participants": ["P001"]}))
    with pytest.raises(SystemExit, match="settings"):
        main(args(tmp_path, split_file, "--clean-subset", str(sub)))


def test_subset_sessions_are_cleaned_then_extracted_before_deletion(tmp_path, split_file, monkeypatch):
    sf, sub = tmp_path / "s.json", tmp_path / "sub.json"
    sf.write_text(json.dumps({"settings": [{"a": 1}]}))
    sub.write_text(json.dumps({"participants": ["P002", "P009"]}))
    data, events = tmp_path / "data", []

    def fake_clean(bdf, out_npz):
        events.append(("clean", bdf.name, out_npz.name, bdf.exists()))
        out_npz.write_text("x")

    def fake_run(*a, **k):
        events.append(("run", k.get("source", "bdf"), k["pids"], k["settings"],
                       len(list(data.rglob("*.bdf")))))
    monkeypatch.setattr("extraction.batch.snapshot_download", fake_download())
    monkeypatch.setattr("extraction.batch.clean_session", fake_clean)
    monkeypatch.setattr("extraction.batch.run", fake_run)
    main(args(tmp_path, split_file, "--settings", str(sf), "--clean-subset", str(sub)))
    cleans = [e for e in events if e[0] == "clean"]
    assert [(e[2], e[3]) for e in cleans] == [("P002_day-1.npz", True), ("P002_day-2.npz", True)]
    clean_runs = [e for e in events if e[0] == "run" and e[1] == "clean"]
    assert [e[2] for e in clean_runs] == [["P002"]] and clean_runs[0][3] == [{"a": 1}]
    assert clean_runs[0][4] > 0                                 # raw files still there during the run
    assert events.index(cleans[-1]) < events.index(clean_runs[0])
    assert not list(data.rglob("*.bdf"))                        # deleted afterwards


def test_cleaning_failure_is_logged_and_skips_that_session(tmp_path, split_file, monkeypatch):
    sf, sub = tmp_path / "s.json", tmp_path / "sub.json"
    sf.write_text(json.dumps({"settings": [{"a": 1}]}))
    sub.write_text(json.dumps({"participants": ["P001"]}))

    def boom(bdf, out_npz):
        raise ValueError("bad ecg")
    monkeypatch.setattr("extraction.batch.snapshot_download", fake_download())
    monkeypatch.setattr("extraction.batch.clean_session", boom)
    monkeypatch.setattr("extraction.batch.run", lambda *a, **k: None)
    main(args(tmp_path, split_file, "--settings", str(sf), "--clean-subset", str(sub)))
    assert "P001_day-1	clean ValueError" in (tmp_path / "out" / "sessions_clean" / "failed.tsv").read_text()


def periph_setup(tmp_path, monkeypatch):
    """P002 has days 1 (csv + periph) and 2 (csv only); P001 has no csv; P003 has csv only."""
    sf = tmp_path / "s.json"
    sf.write_text(json.dumps({"settings": [{"a": 1}]}))
    done = tmp_path / "out" / "sessions"
    done.mkdir(parents=True)
    for stem in ("P002_day-1", "P002_day-2", "P003_day-1"):
        (done / f"{stem}.csv.gz").write_text("main")
    (done / "P002_day-1.periph.csv.gz").write_text("periph")
    data, calls, written = tmp_path / "data", [], []
    pilot = data / "PREPROCESSED" / "P003" / "keep.txt"            # pre-existing file survives
    pilot.parent.mkdir(parents=True)
    pilot.write_text("pilot")
    (data / "labels_train.csv").write_text("participant_id\nP002\n")

    def fake_write(data_dir, out, pid, day, labels):
        written.append((pid, day))
        (out / f"{pid}_day-{day}.periph.csv.gz").write_text("new")
        return True
    monkeypatch.setattr("extraction.batch.snapshot_download", fake_download(calls))
    monkeypatch.setattr("extraction.batch.run", lambda *a, **k: pytest.fail("main run must not happen"))
    monkeypatch.setattr("extraction.batch.clean_session", lambda *a, **k: pytest.fail("no cleaning"))
    monkeypatch.setattr("extraction.batch.write_peripheral", fake_write)
    return sf, calls, written, done


def test_peripheral_only_requires_settings(tmp_path, split_file):
    with pytest.raises(SystemExit, match="settings"):
        main(args(tmp_path, split_file, "--peripheral-only"))


def test_peripheral_only_processes_missing_sessions_and_deletes_only_its_downloads(tmp_path, split_file, monkeypatch):
    sf, calls, written, done = periph_setup(tmp_path, monkeypatch)
    main(args(tmp_path, split_file, "--settings", str(sf), "--peripheral-only"))
    assert written == [("P002", 2), ("P003", 1)]            # P001: no csv; P002 day 1: has periph
    requested = [p for c in calls for p in c]
    assert not any("P001" in p or "P002_day-1" in p for p in requested)
    assert any("P002_day-2_task-emotion-video_multimodal.bdf" in p for p in requested)
    assert all("resting-state" not in p for p in requested)
    data = tmp_path / "data"
    assert not list(data.rglob("*.bdf")) and not list(data.rglob("*.record_map"))
    assert not list(data.rglob("*metadata.json"))
    assert (data / "PREPROCESSED" / "P003" / "keep.txt").read_text() == "pilot"
    assert not (data / "PREPROCESSED" / "P002").exists()
    assert (done / "P002_day-1.periph.csv.gz").read_text() == "periph"      # untouched
    assert all((done / f"{s}.csv.gz").read_text() == "main" for s in ("P002_day-1", "P002_day-2", "P003_day-1"))
    assert sorted(p.name for p in done.iterdir()) == sorted(
        ["P002_day-1.csv.gz", "P002_day-2.csv.gz", "P003_day-1.csv.gz", "P002_day-1.periph.csv.gz",
         "P002_day-2.periph.csv.gz", "P003_day-1.periph.csv.gz"])
    assert not (tmp_path / "out" / "clean").exists() and not list((tmp_path / "out").rglob("*.beats.npy"))


def test_peripheral_only_does_nothing_when_all_files_exist(tmp_path, split_file, monkeypatch, capsys):
    sf, calls, written, done = periph_setup(tmp_path, monkeypatch)
    for stem in ("P002_day-2", "P003_day-1"):
        (done / f"{stem}.periph.csv.gz").write_text("p")
    main(args(tmp_path, split_file, "--settings", str(sf), "--peripheral-only"))
    assert calls == [] and written == [] and "0 participant(s)" in capsys.readouterr().out


def extra_setup(tmp_path, monkeypatch):
    sf, calls, _, done = periph_setup(tmp_path, monkeypatch)
    written = []

    def fake_extra(data_dir, out, pid, day, labels, setting):
        written.append((pid, day, setting))
        (out / f"{pid}_day-{day}.extra.csv.gz").write_text("new")
        return True
    monkeypatch.setattr("extraction.batch.write_peripheral", lambda *a, **k: pytest.fail("no peripheral pass"))
    monkeypatch.setattr("extraction.batch.write_extra", fake_extra)
    return sf, calls, written, done


def test_extras_only_requires_settings_and_excludes_the_other_passes(tmp_path, split_file):
    with pytest.raises(SystemExit, match="settings"):
        main(args(tmp_path, split_file, "--extras-only"))
    with pytest.raises(SystemExit, match="separate"):
        main(args(tmp_path, split_file, "--extras-only", "--peripheral-only", "--settings", "x"))
    with pytest.raises(SystemExit, match="separate"):
        main(args(tmp_path, split_file, "--extras-only", "--hep-only", "--settings", "x"))


def test_extras_only_processes_sessions_with_a_main_table_and_deletes_its_downloads(tmp_path, split_file, monkeypatch):
    sf, calls, written, done = extra_setup(tmp_path, monkeypatch)
    (done / "P003_day-1.extra.csv.gz").write_text("old")
    main(args(tmp_path, split_file, "--settings", str(sf), "--extras-only", "--workers", "1"))
    assert written == [("P002", 1, {"a": 1}), ("P002", 2, {"a": 1})]      # P001: no csv; P003: already done
    data = tmp_path / "data"
    assert not list(data.rglob("*.bdf")) and not list(data.rglob("*metadata.json"))
    assert (data / "PREPROCESSED" / "P003" / "keep.txt").read_text() == "pilot"
    assert (done / "P003_day-1.extra.csv.gz").read_text() == "old"
    assert (done / "P002_day-1.periph.csv.gz").read_text() == "periph"
    assert all((done / f"{s}.csv.gz").read_text() == "main" for s in ("P002_day-1", "P002_day-2", "P003_day-1"))
    assert not list((tmp_path / "out").rglob("*.beats.npy")) and not (tmp_path / "out" / "clean").exists()


def test_hep_only_writes_the_missing_hep_tables_and_nothing_else(tmp_path, split_file, monkeypatch):
    sf, calls, _, done = periph_setup(tmp_path, monkeypatch)
    written = []

    def fake_hep(data_dir, out, pid, day, labels):
        written.append((pid, day))
        (out / f"{pid}_day-{day}.hep.csv.gz").write_text("new")
        return True
    monkeypatch.setattr("extraction.batch.write_peripheral", lambda *a, **k: pytest.fail("no peripheral pass"))
    monkeypatch.setattr("extraction.batch.write_extra", lambda *a, **k: pytest.fail("no extra pass"))
    monkeypatch.setattr("extraction.batch.write_hep", fake_hep)
    (done / "P003_day-1.hep.csv.gz").write_text("old")
    main(args(tmp_path, split_file, "--settings", str(sf), "--hep-only", "--workers", "1"))
    assert written == [("P002", 1), ("P002", 2)]
    assert (done / "P003_day-1.hep.csv.gz").read_text() == "old"
    assert not list((tmp_path / "data").rglob("*.bdf"))


def test_sdg_only_writes_the_missing_sdg_tables_and_nothing_else(tmp_path, split_file, monkeypatch):
    sf, calls, _, done = periph_setup(tmp_path, monkeypatch)
    written = []

    def fake_sdg(data_dir, out, pid, day):
        written.append((pid, day))
        (out / f"{pid}_day-{day}.sdg.csv.gz").write_text("new")
        return True
    monkeypatch.setattr("extraction.batch.write_peripheral", lambda *a, **k: pytest.fail("no peripheral pass"))
    monkeypatch.setattr("extraction.batch.write_hep", lambda *a, **k: pytest.fail("no hep pass"))
    monkeypatch.setattr("extraction.batch.write_sdg", fake_sdg)
    (done / "P003_day-1.sdg.csv.gz").write_text("old")
    main(args(tmp_path, split_file, "--settings", str(sf), "--sdg-only", "--workers", "1"))
    assert written == [("P002", 1), ("P002", 2)]
    assert (done / "P003_day-1.sdg.csv.gz").read_text() == "old"
    assert not list((tmp_path / "data").rglob("*.bdf"))
    with pytest.raises(SystemExit, match="separate"):
        main(args(tmp_path, split_file, "--settings", str(sf), "--sdg-only", "--hep-only"))


def test_series_only_writes_the_missing_series_and_nothing_else(tmp_path, split_file, monkeypatch):
    sf, calls, _, done = periph_setup(tmp_path, monkeypatch)
    written = []

    def fake_series(data_dir, out, pid, day):
        written.append((pid, day))
        (out / f"{pid}_day-{day}.series.csv.gz").write_text("new")
        return True
    monkeypatch.setattr("extraction.batch.write_peripheral", lambda *a, **k: pytest.fail("no peripheral pass"))
    monkeypatch.setattr("extraction.batch.write_sdg", lambda *a, **k: pytest.fail("no sdg pass"))
    monkeypatch.setattr("extraction.batch.write_series", fake_series)
    (done / "P003_day-1.series.csv.gz").write_text("old")
    main(args(tmp_path, split_file, "--settings", str(sf), "--series-only", "--workers", "1"))
    assert written == [("P002", 1), ("P002", 2)]
    assert (done / "P003_day-1.series.csv.gz").read_text() == "old"
    assert not list((tmp_path / "data").rglob("*.bdf"))
    with pytest.raises(SystemExit, match="separate"):
        main(args(tmp_path, split_file, "--settings", str(sf), "--series-only", "--sdg-only"))


def test_channels_only_writes_the_missing_channel_files_and_nothing_else(tmp_path, split_file, monkeypatch):
    sf, calls, _, done = periph_setup(tmp_path, monkeypatch)
    written = []

    def fake_channels(data_dir, out, pid, day):
        written.append((pid, day))
        (out / f"{pid}_day-{day}.chan.npz").write_text("new")
        return True
    monkeypatch.setattr("extraction.batch.write_series", lambda *a, **k: pytest.fail("no series pass"))
    monkeypatch.setattr("extraction.batch.write_channels", fake_channels)
    (done / "P003_day-1.chan.npz").write_text("old")
    main(args(tmp_path, split_file, "--settings", str(sf), "--channels-only", "--workers", "1"))
    assert written == [("P002", 1), ("P002", 2)]
    assert (done / "P003_day-1.chan.npz").read_text() == "old"
    assert not list((tmp_path / "data").rglob("*.bdf"))
    with pytest.raises(SystemExit, match="separate"):
        main(args(tmp_path, split_file, "--settings", str(sf), "--channels-only", "--series-only"))
