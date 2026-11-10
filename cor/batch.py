"""Local batch loop: download a few participants, extract them, delete the raw files.

The dataset (351 GB) does not fit on disk, so sessions are processed in batches.
Only files that this batch downloaded are deleted; files already present
(the pilot participants, labels_train.csv) are never touched. A download is retried
after 10, 30 and 90 s; if it still fails, the batch is skipped (logged to
<out>/sessions/failed.tsv) and the loop goes on.
"""
import argparse
import json
import shutil
import time
from pathlib import Path

from cor.aperiodic import CANDIDATES
from cor.extract import log_failure, run
from cor.split import REPO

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


def _done(out: Path, pid: str, days: list[int]) -> bool:
    return all((out / "sessions" / f"{pid}_day-{d}.csv.gz").exists() for d in days)


def main(argv: list[str] | None = None) -> None:
    """Process the participants of one subset batch by batch."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", required=True)
    p.add_argument("--subset", choices=["exploration", "confirmation"], default="exploration")
    p.add_argument("--batch", type=int, default=8, help="participants per batch")
    p.add_argument("--out", required=True)
    p.add_argument("--data", default="data")
    p.add_argument("--settings", help="JSON file with a `settings` list (mandatory for confirmation)")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args(argv)
    if a.subset == "confirmation" and not a.settings:
        raise SystemExit("confirmation requires --settings: a frozen settings file")
    settings = json.loads(Path(a.settings).read_text())["settings"] if a.settings else CANDIDATES

    split = json.loads(Path(a.split).read_text())
    out, data = Path(a.out), Path(a.data)
    todo = [pid for pid in split[a.subset] if not _done(out, pid, split["sessions"][pid])]
    print(f"{len(todo)} participant(s) to process out of {len(split[a.subset])}")
    for i in range(0, len(todo), a.batch):
        batch = todo[i:i + a.batch]
        wanted = [f for pid in batch for d in split["sessions"][pid] for f in session_files(pid, d)]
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
            run(data, out, pids=batch, settings=settings, workers=a.workers)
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
