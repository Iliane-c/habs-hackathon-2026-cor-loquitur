"""Extract many sessions in batches: download each batch from the gated dataset, extract it
(extraction/extract.py, then the optional passes) and delete its raw files.

    python -m extraction.batch --split analysis/config/split_v1.json --subset confirmation
        --settings analysis/config/settings_v1.json --clean-subset analysis/config/clean_subset_v1.json
        --batch 6 --out out/confirmation --data data --workers 3
"""
import argparse
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from extraction.aperiodic import CANDIDATES
from extraction.clean import clean_session
from extraction.extra import write_extra
from extraction.hep import write_hep
from extraction.sdg import write_sdg
from extraction.series import write_channels, write_series
from extraction.extract import log_failure, read_labels, run, write_peripheral
from extraction.split import REPO

LABELS = "labels_train.csv"
BACKOFF_S = (10, 30, 90)    # waits before each download retry


def snapshot_download(**kwargs):
    """Lazy wrapper: huggingface_hub is not a pinned dependency."""
    from huggingface_hub import snapshot_download as download
    return download(**kwargs)


def session_files(pid: str, day: int, source: str = "PREPROCESSED") -> list[str]:
    """Hub paths of one session: emotion-video BDF + record_map, then the metadata.

    The resting-state files are not downloaded: the extraction does not read them.
    """
    base = f"{source}/{pid}/{pid}_day-{day}"
    return [f"{base}_task-emotion-video_multimodal.{ext}" for ext in ("bdf", "record_map")] +         [f"{base}_metadata.json"]


def _download(**kwargs) -> None:
    """snapshot_download, retried after each wait of BACKOFF_S; the last error is raised."""
    for wait in BACKOFF_S:
        try:
            return snapshot_download(**kwargs)
        except Exception as err:   # network errors come in many types
            print(f"download failed ({type(err).__name__}: {err}); retry in {wait} s", flush=True)
            time.sleep(wait)
    return snapshot_download(**kwargs)


def _done(out: Path, pid: str, days: list[int], folder: str = "sessions") -> bool:
    return all((out / folder / f"{pid}_day-{d}.csv.gz").exists() for d in days)


def _periph_days(out: Path, pid: str, days: list[int], kind: str = "periph") -> list[int]:
    """Days whose main csv exists but whose side file (`periph` or `extra`) is missing."""
    suffix = "npz" if kind == "chan" else "csv.gz"
    return [d for d in days if (out / "sessions" / f"{pid}_day-{d}.csv.gz").exists()
            and not (out / "sessions" / f"{pid}_day-{d}.{kind}.{suffix}").exists()]


def _extra_job(args: tuple) -> tuple[str, bool]:
    """Top-level (picklable) wrapper of write_extra for one session."""
    data, out, pid, day, labels, setting = args
    return f"{pid}_day-{day}", write_extra(data, out, pid, day, labels, setting)


def _hep_job(args: tuple) -> tuple[str, bool]:
    """Top-level (picklable) wrapper of write_hep for one session."""
    data, out, pid, day, labels = args
    return f"{pid}_day-{day}", write_hep(data, out, pid, day, labels)


def _sdg_job(args: tuple) -> tuple[str, bool]:
    """Top-level (picklable) wrapper of write_sdg for one session."""
    data, out, pid, day = args
    return f"{pid}_day-{day}", write_sdg(data, out, pid, day)


def _series_job(args: tuple) -> tuple[str, bool]:
    """Top-level (picklable) wrapper of write_series for one session."""
    data, out, pid, day = args
    return f"{pid}_day-{day}", write_series(data, out, pid, day)


def _channels_job(args: tuple) -> tuple[str, bool]:
    """Top-level (picklable) wrapper of write_channels for one session."""
    data, out, pid, day = args
    return f"{pid}_day-{day}", write_channels(data, out, pid, day)


def _clean(data: Path, out: Path, pid: str, days: list[int]) -> None:
    """Clean each session of `pid` to out/clean/ (skipping existing files); failures are logged."""
    (out / "clean").mkdir(parents=True, exist_ok=True)
    for d in days:
        stem, npz = f"{pid}_day-{d}", out / "clean" / f"{pid}_day-{d}.npz"
        bdf = data / "PREPROCESSED" / pid / f"{stem}_task-emotion-video_multimodal.bdf"
        if npz.exists() or _done(out, pid, [d], "sessions_clean"):
            continue
        try:
            clean_session(bdf, npz)
        except Exception as err:   # one bad session must not stop the batch
            log_failure(out / "sessions_clean", stem, f"clean {type(err).__name__}: {err}")


def main(argv: list[str] | None = None) -> None:
    """Process the participants of one subset batch by batch."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", required=True)
    p.add_argument("--subset", choices=["exploration", "confirmation"], default="exploration")
    p.add_argument("--batch", type=int, default=8, help="participants per batch")
    p.add_argument("--out", required=True)
    p.add_argument("--data", default="data")
    p.add_argument("--settings", help="JSON file with a `settings` list (mandatory for confirmation)")
    p.add_argument("--clean-subset", help="JSON file with `participants`: also run the cardiac-cleaned arm for them")
    p.add_argument("--peripheral-only", action="store_true",
                   help="only write the missing .periph.csv.gz of sessions whose main csv exists")
    p.add_argument("--extras-only", action="store_true",
                   help="only write the missing .extra.csv.gz (oscillations, eye movements) of sessions "
                        "whose main csv exists")
    p.add_argument("--hep-only", action="store_true",
                   help="only write the missing .hep.csv.gz (heartbeat-evoked potential) of sessions whose "
                        "main csv exists")
    p.add_argument("--sdg-only", action="store_true",
                   help="only write the missing .sdg.csv.gz (continuous band power for the brain-heart model) "
                        "of sessions whose main csv exists")
    p.add_argument("--series-only", action="store_true",
                   help="only write the missing .series.csv.gz and .body.csv.gz (continuous brain and body "
                        "series for the alignment model) of sessions whose main csv exists")
    p.add_argument("--channels-only", action="store_true",
                   help="only write the missing .chan.npz (band power of every electrode) of sessions whose "
                        "main csv exists")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args(argv)
    if a.subset == "confirmation" and not a.settings:
        raise SystemExit("confirmation requires --settings: a frozen settings file")
    if a.clean_subset and not a.settings:
        raise SystemExit("--clean-subset requires --settings: the cleaned arm computes the frozen setting only")
    side = "periph" if a.peripheral_only else "extra" if a.extras_only else "hep" if a.hep_only         else "sdg" if a.sdg_only else "series" if a.series_only else "chan" if a.channels_only else None
    if a.peripheral_only + a.extras_only + a.hep_only + a.sdg_only + a.series_only + a.channels_only > 1:
        raise SystemExit("--peripheral-only, --extras-only, --hep-only, --sdg-only, --series-only and "
                         "--channels-only are separate passes")
    if side and not a.settings:
        raise SystemExit("--peripheral-only and --extras-only require --settings, like confirmation")
    if side and a.clean_subset:
        raise SystemExit("--peripheral-only and --extras-only never touch the cleaned arm: drop --clean-subset")
    settings = json.loads(Path(a.settings).read_text())["settings"] if a.settings else CANDIDATES

    split = json.loads(Path(a.split).read_text())
    out, data = Path(a.out), Path(a.data)
    cleaned = set(json.loads(Path(a.clean_subset).read_text())["participants"]) if a.clean_subset else set()
    if side:
        days = {pid: _periph_days(out, pid, split["sessions"][pid], side) for pid in split[a.subset]}
        todo = [pid for pid in split[a.subset] if days[pid]]
    else:
        days = split["sessions"]
        todo = [pid for pid in split[a.subset] if not _done(out, pid, split["sessions"][pid])
                or (pid in cleaned and not _done(out, pid, split["sessions"][pid], "sessions_clean"))]
    print(f"{len(todo)} participant(s) to process out of {len(split[a.subset])}")
    for i in range(0, len(todo), a.batch):
        batch = todo[i:i + a.batch]
        wanted = [f for pid in batch for d in days[pid] for f in session_files(pid, d)]
        if not (data / LABELS).exists():
            wanted.append(LABELS)                     # kept after the batch
        fresh = [f for f in wanted if not (data / f).exists()]
        t0 = time.time()
        try:
            try:
                _download(repo_id=REPO, repo_type="dataset", local_dir=data,
                          allow_patterns=fresh, max_workers=4)
            except Exception as err:
                error = f"{type(err).__name__}: {err}"
                print(f"batch {i // a.batch + 1} skipped, download failed: {error}", flush=True)
                log_failure(out / "sessions", "batch:" + ",".join(batch), "download " + error)
                continue
            t1 = time.time()
            if a.peripheral_only:                     # never touches main csvs, clean arm or beats
                labels = read_labels(data)
                for pid in batch:
                    for d in days[pid]:
                        ok = write_peripheral(data, out / "sessions", pid, d, labels[labels.participant_id == pid])
                        print(f"{pid}_day-{d}: periph {'ok' if ok else 'FAILED'}", flush=True)
                t2 = time.time()
                print(f"batch {i // a.batch + 1}: download {t1 - t0:.0f} s, peripheral {t2 - t1:.0f} s", flush=True)
                continue
            if a.hep_only:                            # never touches main csvs, clean arm or beats
                labels = read_labels(data)
                jobs = [(data, out / "sessions", pid, d, labels[labels.participant_id == pid])
                        for pid in batch for d in days[pid]]
                if a.workers > 1:
                    with ProcessPoolExecutor(a.workers) as pool:
                        done = list(pool.map(_hep_job, jobs))
                else:
                    done = [_hep_job(j) for j in jobs]
                for stem, ok in done:
                    print(f"{stem}: hep {'ok' if ok else 'FAILED'}", flush=True)
                t2 = time.time()
                print(f"batch {i // a.batch + 1}: download {t1 - t0:.0f} s, hep {t2 - t1:.0f} s", flush=True)
                continue
            if a.sdg_only:                            # never touches main csvs, clean arm or beats
                jobs = [(data, out / "sessions", pid, d) for pid in batch for d in days[pid]]
                if a.workers > 1:
                    with ProcessPoolExecutor(a.workers) as pool:
                        done = list(pool.map(_sdg_job, jobs))
                else:
                    done = [_sdg_job(j) for j in jobs]
                for stem, ok in done:
                    print(f"{stem}: sdg {'ok' if ok else 'FAILED'}", flush=True)
                t2 = time.time()
                print(f"batch {i // a.batch + 1}: download {t1 - t0:.0f} s, sdg {t2 - t1:.0f} s", flush=True)
                continue
            if a.series_only or a.channels_only:      # never touches main csvs, clean arm or beats
                job, what = (_series_job, "series") if a.series_only else (_channels_job, "chan")
                jobs = [(data, out / "sessions", pid, d) for pid in batch for d in days[pid]]
                if a.workers > 1:
                    with ProcessPoolExecutor(a.workers) as pool:
                        done = list(pool.map(job, jobs))
                else:
                    done = [job(j) for j in jobs]
                for stem, ok in done:
                    print(f"{stem}: {what} {'ok' if ok else 'FAILED'}", flush=True)
                t2 = time.time()
                print(f"batch {i // a.batch + 1}: download {t1 - t0:.0f} s, {what} {t2 - t1:.0f} s", flush=True)
                continue
            if a.extras_only:                         # never touches main csvs, clean arm or beats
                labels = read_labels(data)
                jobs = [(data, out / "sessions", pid, d, labels[labels.participant_id == pid], settings[0])
                        for pid in batch for d in days[pid]]
                if a.workers > 1:
                    with ProcessPoolExecutor(a.workers) as pool:
                        done = list(pool.map(_extra_job, jobs))
                else:
                    done = [_extra_job(j) for j in jobs]
                for stem, ok in done:
                    print(f"{stem}: extra {'ok' if ok else 'FAILED'}", flush=True)
                t2 = time.time()
                print(f"batch {i // a.batch + 1}: download {t1 - t0:.0f} s, extras {t2 - t1:.0f} s", flush=True)
                continue
            run(data, out, pids=batch, settings=settings, workers=a.workers)
            sub = [pid for pid in batch if pid in cleaned]
            for pid in sub:                           # raw files are still on disk here
                _clean(data, out, pid, split["sessions"][pid])
            if sub:
                run(data, out, pids=sub, settings=settings, workers=a.workers, source="clean")
            t2 = time.time()
        finally:
            for f in fresh:                           # only what this batch downloaded
                if f != LABELS:
                    (data / f).unlink(missing_ok=True)
            for pid in batch:
                folder = data / "PREPROCESSED" / pid
                if folder.is_dir() and not any(folder.iterdir()):
                    folder.rmdir()
        free = shutil.disk_usage(data).free / 1e9
        print(f"batch {i // a.batch + 1}: download {t1 - t0:.0f} s, extraction {t2 - t1:.0f} s, "
              f"free {free:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
