"""The heart trace of every session, kept at ECG_FS Hz for a pre-trained heart encoder. EXPLORATORY.

    python analysis/representation/heart_raw.py --split analysis/config/split_v1.json --out out/ecg

The alignment models read the heart as a rate at 4 Hz, computed from the beats. A pre-trained
encoder of the electrocardiogram (analysis/representation/heart_encoder.py) reads the trace itself, which the
session files do not keep. This script downloads the recordings again, batch by batch as
extraction/batch.py does, reads the ECG channel only, writes it at ECG_FS Hz to `<out>/<pid>_day-<d>.npz`
and deletes what the batch downloaded. Time zero is the first sample of the recording, as for the
other series of the session.

The traces are data of the participants: `out/` is never committed and is deleted with the data.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import pyedflib
from scipy.signal import decimate

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from extraction import batch  # noqa: E402
from extraction.signals import RAW_FS  # noqa: E402
from extraction.split import REPO  # noqa: E402

ECG_FS = 500                    # Hz: above the rates the pre-trained encoders read (100 to 500 Hz)


def read_ecg(bdf: Path) -> np.ndarray:
    """The ECG channel of a BDF at RAW_FS, float32, trimmed to the TotalSamples of its record map."""
    bdf = Path(bdf)
    with pyedflib.EdfReader(str(bdf)) as r:
        i = r.getSignalLabels().index("ECG")
        if r.getSampleFrequency(i) != RAW_FS:
            raise ValueError(f"ECG sampled at {r.getSampleFrequency(i)} Hz, expected {RAW_FS} Hz.")
        x = r.readSignal(i).astype(np.float32)
    map_path = bdf.with_suffix(".record_map")
    if map_path.is_file():
        total = json.loads(map_path.read_text(encoding="utf-8")).get("TotalSamples")
        if isinstance(total, int) and total > 0:
            x = x[:total]
    return x


def to_rate(ecg: np.ndarray, raw_fs: int = RAW_FS, fs: int = ECG_FS) -> np.ndarray:
    """The trace at fs Hz (zero-phase decimation; missing samples count as zero)."""
    if raw_fs % fs:
        raise ValueError(f"{raw_fs} Hz is not a multiple of {fs} Hz")
    x = np.nan_to_num(np.asarray(ecg, float))
    return (x if raw_fs == fs else decimate(x, raw_fs // fs, zero_phase=True)).astype(np.float32)


def _write(path: Path, ecg: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as f:
            np.savez(f, ecg=ecg, fs=ECG_FS)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--data", default=str(ROOT / "data"))
    p.add_argument("--batch", type=int, default=8, help="participants per batch")
    a = p.parse_args(argv)
    split = json.loads(Path(a.split).read_text())
    out, data = Path(a.out), Path(a.data)
    out.mkdir(parents=True, exist_ok=True)
    days = {pid: [d for d in split["sessions"][pid] if not (out / f"{pid}_day-{d}.npz").exists()]
            for pid in [*split["exploration"], *split["confirmation"]]}
    todo = [pid for pid in days if days[pid]]
    print(f"{len(todo)} participant(s) to read out of {len(days)}", flush=True)
    failed = 0
    for i in range(0, len(todo), a.batch):
        group = todo[i:i + a.batch]
        wanted = [f for pid in group for d in days[pid] for f in batch.session_files(pid, d)[:2]]
        fresh = [f for f in wanted if not (data / f).exists()]
        t0 = time.time()
        try:
            try:
                if fresh:
                    batch._download(repo_id=REPO, repo_type="dataset", local_dir=data, allow_patterns=fresh,
                                    max_workers=4)
            except Exception as err:
                print(f"batch {i // a.batch + 1} skipped, download failed: {type(err).__name__}: {err}", flush=True)
                failed += sum(len(days[pid]) for pid in group)
                continue
            for pid in group:
                for d in days[pid]:
                    try:
                        _write(out / f"{pid}_day-{d}.npz", to_rate(read_ecg(data / batch.session_files(pid, d)[0])))
                    except Exception as err:
                        failed += 1
                        print(f"{pid}_day-{d}: FAILED {type(err).__name__}: {err}", flush=True)
        finally:
            for f in fresh:                           # only what this batch downloaded
                (data / f).unlink(missing_ok=True)
            for pid in group:
                folder = data / "PREPROCESSED" / pid
                if folder.is_dir() and not any(folder.iterdir()):
                    folder.rmdir()
        print(f"batch {i // a.batch + 1}: {time.time() - t0:.0f} s", flush=True)
    print(f"done, {failed} session(s) failed", flush=True)


if __name__ == "__main__":
    main()
