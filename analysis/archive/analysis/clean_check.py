"""Compare EEG before and after cardiac cleaning on real sessions.

Usage: python analysis/archive/analysis/clean_check.py --data data --pids P067 P119 --out out/exploration/clean_check.csv
Before and after share the 0.5-48 Hz filter and average reference (extraction.clean.filter_reference).
"""
import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from extraction.aperiodic import CANDIDATES, aperiodic, cardiac_leak  # noqa: E402
from extraction.clean import clean_session, filter_reference  # noqa: E402
from extraction.signals import FS, load_session  # noqa: E402


def measures(eeg: np.ndarray, t_peaks: np.ndarray) -> dict:
    """Median and max cardiac leak, and whole-recording mean exponent over all electrodes (setting 0)."""
    leak = cardiac_leak(eeg, FS, t_peaks)
    exp, _ = aperiodic(eeg.astype(float), FS, CANDIDATES[0])
    return {"leak_median": float(np.nanmedian(leak)), "leak_max": float(np.nanmax(leak)),
            "exponent_all": float(np.mean(exp))}


def check_session(bdf: Path) -> dict:
    """One row: measures before (filtered raw BDF) and after (cleaned npz) cleaning."""
    with tempfile.TemporaryDirectory() as tmp:
        npz = Path(tmp) / "clean.npz"
        info = clean_session(bdf, npz)
        before_s, after_s = load_session(bdf), load_session(npz)
        before = measures(filter_reference(before_s.eeg), before_s.t_peaks)
        after = measures(after_s.eeg, after_s.t_peaks)
    row = {"session": bdf.name, "n_beats": info["n_beats"], "n_corrected": info["n_corrected"]}
    row.update({f"{k}_before": v for k, v in before.items()})
    row.update({f"{k}_after": v for k, v in after.items()})
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--pids", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = []
    for pid in args.pids:
        for bdf in sorted((args.data / "PREPROCESSED" / pid).glob(f"{pid}_day-*_task-emotion-video_multimodal.bdf")):
            rows.append(check_session(bdf))
            print(rows[-1], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
