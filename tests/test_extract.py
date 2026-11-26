"""Per-session extraction and the process() entry point."""
import json
from concurrent.futures.process import BrokenProcessPool

import numpy as np
import pandas as pd
import pytest

from extraction.aperiodic import CANDIDATES
from extraction.clean import clean_session
from extraction.extract import extract_session, process, run
from extraction.peripheral import peripheral_session as real_peripheral_session
from conftest import ROOT

DATA = ROOT / "data"
needs_pilot = pytest.mark.skipif(
    not (DATA / "PREPROCESSED" / "P319").exists(), reason="pilot P319 not in data/")


@pytest.fixture(autouse=True)
def fake_peripheral(monkeypatch):
    """Peripheral stand-in (one row), so the other tests do not read the BDF a second time."""
    import extraction.extract as ex
    monkeypatch.setattr(ex.peripheral, "peripheral_session",
                        lambda data_dir, pid, day, labels: pd.DataFrame({"participant_id": [pid], "day": [day]}))


@pytest.fixture
def pilot_dir():
    return DATA


@pytest.fixture
def labels():
    return pd.read_csv(DATA / "labels_train.csv", na_values=["TESTSUBJECT"])


@needs_pilot
def test_extract_session_columns_and_rows(pilot_dir, labels):
    rows, summary, beats = extract_session(pilot_dir, "P319", 1, labels, CANDIDATES[:1])
    assert len(rows) == 35 and {"exp_0_all_video", "hr_video", "emg_frontal_video"} <= set(rows.columns)
    assert {"keep_eeg", "keep_hr", "gap_prev", "gap_next", "n_rr_pre", "n_rr_video", "n_rr_late",
            "n_el_all", "emg_all_first_half"} <= set(rows.columns)
    assert summary["ecg_ok"] and len(summary["leak"]) == 62
    assert 0 <= summary["rr_rejected_fraction"] < 0.2 and beats.dtype == np.float32 and beats.size > 100


SETTINGS = json.loads((ROOT / "analysis" / "config" / "settings_v1.json").read_text())["settings"]


def pilot_bdf(pid, day):
    return DATA / "PREPROCESSED" / pid / f"{pid}_day-{day}_task-emotion-video_multimodal.bdf"


@needs_pilot
def test_extract_from_clean_npz_matches_columns(tmp_path, pilot_dir, labels):
    clean_session(pilot_bdf("P319", 1), tmp_path / "clean" / "P319_day-1.npz")
    rows, _, _ = extract_session(pilot_dir, "P319", 1, labels, SETTINGS, out_dir=tmp_path, source="clean")
    ref, _, _ = extract_session(pilot_dir, "P319", 1, labels, SETTINGS)
    assert list(rows.columns) == list(ref.columns) and len(rows) == len(ref)
    for col in ("keep_eeg", "keep_hr", "reason"):
        assert rows[col].equals(ref[col]), col


def test_source_is_validated(tmp_path):
    # checked before any file is read, so no data is needed
    with pytest.raises(ValueError, match="source"):
        extract_session(tmp_path, "P319", 1, pd.DataFrame(), SETTINGS, source="cleaned")
    with pytest.raises(ValueError, match="out_dir"):
        extract_session(tmp_path, "P319", 1, pd.DataFrame(), SETTINGS, source="clean")


@needs_pilot
def test_missing_clean_npz_is_a_failure_not_a_done_session(tmp_path, pilot_dir):
    run(pilot_dir, tmp_path, pids=["P319"], settings=SETTINGS, workers=1, source="clean")
    assert not list((tmp_path / "sessions_clean").glob("*.csv.gz"))
    assert "P319_day-1" in (tmp_path / "sessions_clean" / "failed.tsv").read_text()


@needs_pilot
def test_incomplete_clean_npz_is_a_failure(tmp_path, pilot_dir):
    (tmp_path / "clean").mkdir()
    np.savez(tmp_path / "clean" / "P319_day-1.npz", eeg=np.zeros((2, 10), np.float32))   # no ecg keys
    run(pilot_dir, tmp_path, pids=["P319"], settings=SETTINGS, workers=1, source="clean")
    assert not list((tmp_path / "sessions_clean").glob("*.csv.gz"))
    assert "KeyError" in (tmp_path / "sessions_clean" / "failed.tsv").read_text()


@needs_pilot
def test_run_skips_done_sessions_and_ignores_partial_files(tmp_path, pilot_dir):
    (tmp_path / "sessions").mkdir()
    (tmp_path / "sessions" / "P319_day-1.csv.gz.tmp").write_text("partial")
    run(pilot_dir, tmp_path, pids=["P319"], settings=CANDIDATES[:1], workers=1)
    first = (tmp_path / "sessions" / "P319_day-1.csv.gz").stat().st_mtime
    run(pilot_dir, tmp_path, pids=["P319"], settings=CANDIDATES[:1], workers=1)
    assert (tmp_path / "sessions" / "P319_day-1.csv.gz").stat().st_mtime == first


@needs_pilot
def test_flat_ecg_gives_nan_heart_rate_not_a_crash(pilot_dir, labels, monkeypatch):
    monkeypatch.setattr("extraction.signals.r_peaks", lambda *a, **k: np.array([]))
    rows, summary, _ = extract_session(pilot_dir, "P319", 1, labels, CANDIDATES[:1])
    assert not summary["ecg_ok"] and rows.hr_video.isna().all()
    assert (rows.n_rr_video[rows.keep_hr] == 0).all() and summary["rr_rejected_fraction"] is None


def test_process_on_sample_runs(tmp_path):
    process(ROOT / "docs" / "starter_kit" / "sample", tmp_path)
    assert list((tmp_path / "sessions").glob("*.csv.gz"))


@needs_pilot
def test_short_recording_trials_are_dropped_with_reason(pilot_dir, labels, monkeypatch):
    import extraction.extract as ex
    real = ex.load_session

    def truncated(path):
        s = real(path)
        s.eeg = s.eeg[:, :int(300 * 250)]       # keep the first 300 s only
        return s
    monkeypatch.setattr(ex, "load_session", truncated)
    rows, _, _ = extract_session(pilot_dir, "P319", 1, labels, CANDIDATES[:1])
    late = rows[rows.onset + 20 > 300]
    assert len(late) and not late.keep_hr.any() and late.reason.str.contains("short_hr").all()
    assert late.hr_late.isna().all()
    cut = rows[rows.onset + 10 > 300]
    assert len(cut) and not cut.keep_eeg.any() and cut.reason.str.contains("short_eeg").all()
    assert cut.exp_0_all_video.isna().all()
    eeg_only = rows[(rows.onset + 10 <= 300) & (rows.onset + 20 > 300) & (rows.onset >= 5)]
    assert eeg_only.keep_eeg.all() and eeg_only.exp_0_all_video.notna().all()


def test_run_continues_after_a_failing_session(tmp_path, monkeypatch, capsys):
    import extraction.extract as ex
    data = tmp_path / "data"
    fake_sessions(data, ["PA", "PB"])
    monkeypatch.setattr(ex, "extract_session", fake_extract(fail={"PA"}))
    out = tmp_path / "out"
    run(data, out, workers=1)
    assert (out / "sessions" / "PB_day-1.csv.gz").exists()
    assert not (out / "sessions" / "PA_day-1.csv.gz").exists()
    text = capsys.readouterr().out
    assert "FAILED PA_day-1" in text and "done 1, failed 1" in text
    failed = (out / "sessions" / "failed.tsv").read_text().splitlines()
    assert failed[0] == "stem\terror\ttime" and failed[1].startswith("PA_day-1\tFileNotFoundError")


def fake_sessions(data, pids):
    for pid in pids:
        (data / "PREPROCESSED" / pid).mkdir(parents=True)
        (data / "PREPROCESSED" / pid / f"{pid}_day-1_task-emotion-video_multimodal.bdf").write_bytes(b"")


def fake_extract(fail=()):
    """extract_session stand-in: one row, a summary and two beats; raises for `fail` pids."""
    def fake(data_dir, pid, day, labels, settings, task="emotion-video", out_dir=None, source="bdf"):
        if pid in fail:
            raise FileNotFoundError("metadata missing")
        return pd.DataFrame({"a": [1]}), {"ecg_ok": True, "seconds": 0}, np.array([0.5, 1.3])
    return fake


def test_beats_and_provenance_are_saved(tmp_path, monkeypatch):
    import extraction.extract as ex
    fake_sessions(tmp_path / "data", ["PB"])
    monkeypatch.setattr(ex, "extract_session", fake_extract())
    run(tmp_path / "data", tmp_path / "out", settings=[{"method": "censored", "band": (2, 40)}], workers=1)
    folder = tmp_path / "out" / "sessions"
    beats = np.load(folder / "PB_day-1.beats.npy")
    assert beats.dtype == np.float32 and np.allclose(beats, [0.5, 1.3])
    summary = json.loads((folder / "PB_day-1.json").read_text())
    assert summary["settings"] == [{"method": "censored", "band": [2, 40]}]
    assert isinstance(summary["code_version"], str) and summary["code_version"]
    assert sorted(p.name for p in folder.iterdir()) == ["PB_day-1.beats.npy", "PB_day-1.csv.gz",
                                                        "PB_day-1.json", "PB_day-1.periph.csv.gz"]


def test_failed_beats_write_leaves_no_csv(tmp_path, monkeypatch):
    import extraction.extract as ex
    fake_sessions(tmp_path / "data", ["PB"])
    monkeypatch.setattr(ex, "extract_session", fake_extract())

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(ex.np, "save", boom)
    run(tmp_path / "data", tmp_path / "out", workers=1)
    folder = tmp_path / "out" / "sessions"
    assert not (folder / "PB_day-1.csv.gz").exists() and "OSError" in (folder / "failed.tsv").read_text()


class FakePool:
    """ProcessPoolExecutor stand-in running in-process: `map` breaks after the first result,
    and a job for a pid in `crash` breaks the pool it is submitted to."""
    crash = {"PC"}

    def __init__(self, workers):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def map(self, fn, jobs):
        yield fn(jobs[0])
        raise BrokenProcessPool("a worker died")

    def submit(self, fn, job):
        crash = job[2] in self.crash

        class Future:
            def result(self):
                if crash:
                    raise BrokenProcessPool("a worker died")
                return fn(job)
        return Future()


def test_broken_pool_does_not_stop_the_run(tmp_path, monkeypatch, capsys):
    import extraction.extract as ex
    fake_sessions(tmp_path / "data", ["PA", "PB", "PC", "PD"])
    monkeypatch.setattr(ex, "extract_session", fake_extract())
    monkeypatch.setattr(ex, "ProcessPoolExecutor", FakePool)
    run(tmp_path / "data", tmp_path / "out", workers=2)
    folder = tmp_path / "out" / "sessions"
    done = [(folder / f"{p}_day-1.csv.gz").exists() for p in ("PA", "PB", "PC", "PD")]
    assert done == [True, True, False, True]
    assert "PC_day-1\tBrokenProcessPool" in (folder / "failed.tsv").read_text()
    text = capsys.readouterr().out
    assert "BrokenProcessPool" in text and "done 3, failed 1" in text


def write_config(folder, settings=None, run_cfg=None):
    folder.mkdir()
    if settings is not None:
        (folder / "settings_v1.json").write_text(json.dumps({"settings": settings}))
    if run_cfg is not None:
        (folder / "run.json").write_text(json.dumps(run_cfg))
    return folder


def test_process_reads_frozen_settings_and_run_config(tmp_path, monkeypatch):
    import extraction.extract as ex
    data = tmp_path / "data"
    fake_sessions(data, ["PA", "PB", "PC"])
    (data / "labels_train.csv").write_text("x")
    frozen = [{"method": "fooof", "band": [2, 40]}]
    monkeypatch.setattr(ex, "CONFIG", write_config(tmp_path / "config", frozen,
                                                   {"pids": ["PA", "PB", "PC"], "slice": "1/2"}))
    seen = []
    monkeypatch.setattr(ex, "run", lambda *a, **k: seen.append(k))
    monkeypatch.delenv("COR_PIDS", raising=False)
    monkeypatch.delenv("COR_SLICE", raising=False)
    process(data, tmp_path / "out")
    assert seen[-1]["settings"] == frozen and seen[-1]["pids"] == ["PB"]
    monkeypatch.setenv("COR_PIDS", "PA,PC")              # environment overrides run.json
    monkeypatch.setenv("COR_SLICE", "0/1")
    process(data, tmp_path / "out")
    assert seen[-1]["pids"] == ["PA", "PC"]


def test_process_defaults_without_config(tmp_path, monkeypatch):
    import extraction.extract as ex
    data = tmp_path / "data"
    fake_sessions(data, ["PA"])
    (data / "labels_train.csv").write_text("x")
    monkeypatch.setattr(ex, "CONFIG", write_config(tmp_path / "config"))
    seen = []
    monkeypatch.setattr(ex, "run", lambda *a, **k: seen.append(k))
    monkeypatch.delenv("COR_PIDS", raising=False)
    monkeypatch.delenv("COR_SLICE", raising=False)
    process(data, tmp_path / "out")
    assert seen[0]["settings"] == CANDIDATES and seen[0]["pids"] is None


@needs_pilot
def test_peripheral_file_is_written_and_main_csv_is_unchanged(tmp_path, monkeypatch, pilot_dir, labels):
    import extraction.extract as ex
    monkeypatch.setattr(ex.peripheral, "peripheral_session", real_peripheral_session)
    frozen = json.loads((ROOT / "analysis" / "config" / "settings_v1.json").read_text())["settings"]
    run(pilot_dir, tmp_path, pids=["P319"], settings=frozen, workers=1)
    folder = tmp_path / "sessions"
    periph = pd.read_csv(folder / "P319_day-1.periph.csv.gz")
    rows, _, _ = extract_session(pilot_dir, "P319", 1, labels[labels.participant_id == "P319"], frozen)
    rows.to_csv(tmp_path / "reference.csv.gz", index=False, compression="gzip")   # pre-integration output
    main = pd.read_csv(folder / "P319_day-1.csv.gz")
    pd.testing.assert_frame_equal(main, pd.read_csv(tmp_path / "reference.csv.gz"))
    assert list(main.columns) == list(rows.columns) and not any("periph" in c for c in main.columns)
    assert len(periph) == len(main) and {"resp_rate_video", "eda_tonic_video", "pupil_video"} <= set(periph.columns)
    assert not (folder / "failed.tsv").exists()


def test_peripheral_failure_is_logged_and_session_still_done(tmp_path, monkeypatch):
    import extraction.extract as ex
    fake_sessions(tmp_path / "data", ["PB"])
    monkeypatch.setattr(ex, "extract_session", fake_extract())

    def boom(*a, **k):
        raise ValueError("no gaze")
    monkeypatch.setattr(ex.peripheral, "peripheral_session", boom)
    run(tmp_path / "data", tmp_path / "out", workers=1)
    folder = tmp_path / "out" / "sessions"
    assert (folder / "PB_day-1.csv.gz").exists() and not (folder / "PB_day-1.periph.csv.gz").exists()
    assert not list(folder.glob("*.tmp"))
    assert "PB_day-1\tperiph ValueError: no gaze" in (folder / "failed.tsv").read_text()


def test_clean_arm_writes_no_peripheral_file(tmp_path, monkeypatch):
    import extraction.extract as ex
    fake_sessions(tmp_path / "data", ["PB"])
    monkeypatch.setattr(ex, "extract_session", fake_extract())
    run(tmp_path / "data", tmp_path / "out", workers=1, source="clean")
    assert not list((tmp_path / "out").rglob("*.periph.csv.gz"))


def test_session_with_csv_but_no_peripheral_file_is_not_requeued(tmp_path, monkeypatch, capsys):
    import extraction.extract as ex
    fake_sessions(tmp_path / "data", ["PB"])
    folder = tmp_path / "out" / "sessions"
    folder.mkdir(parents=True)
    (folder / "PB_day-1.csv.gz").write_text("x")
    monkeypatch.setattr(ex, "extract_session", fake_extract(fail={"PB"}))
    run(tmp_path / "data", tmp_path / "out", workers=1)
    assert "1 already done, 0 to do" in capsys.readouterr().out
    assert sorted(p.name for p in folder.iterdir()) == ["PB_day-1.csv.gz"]
