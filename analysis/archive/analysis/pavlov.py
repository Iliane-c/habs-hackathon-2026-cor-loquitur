"""Continuous brain and heart series of the dataset of Pavlov et al. 2022, for the alignment. EXPLORATORY.

    python analysis/archive/analysis/openneuro_fetch.py ds003838 --dest D:/PAVLOV --kinds eeg ecg beh
    python analysis/archive/analysis/pavlov.py --bids D:/PAVLOV/ds003838 --out out/pavlov --workers 2

Pavlov YG, Kasanov D, Kosachenko AI, Kotyusov AI, Busch NA (2022). Pupillometry and electroencephalography
in the digit span task. Scientific Data 9, 325, doi:10.1038/s41597-022-01414-2. Data: OpenNeuro
ds003838 (CC0). The dataset must be cited wherever these files are used. Its files are never
committed and never mixed with the HABS recordings.

What is used: for each participant who has both, the EEG (63 electrodes of the 10-20 system, 1000 Hz,
microvolts) and the ECG (same length, its own file) of the two recordings: rest and the digit span
task (`memory`). The photoplethysmogram and the pupil are not read; there is no respiration and no
skin conductance. No rating or answer is read: the alignment needs none.

Each recording gives the three files of extraction.series, by the code of analysis/archive/analysis/bbbd.py (`recording`):
the EEG brought to 250 Hz, the R peaks found as for HABS, the body table with empty respiration and
skin columns (a signal that was not recorded). Stem: PV<participant>_ses-1_<task>, so the two
recordings of a person form one external session (pretrain.load_external).
What this dataset forces, decided here before any alignment was trained:
  - the files are EEGLAB sets saved as MATLAB 7.3 (HDF5): they are read with h5py;
  - the reference (FCz) is that of the authors; the band power of extraction.series is taken as it is;
  - a recording whose EEG and ECG differ by more than 2 s, or without a usable heart, is left out
    and logged (as for BBBD).
"""
import argparse
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
from bbbd import recording  # noqa: E402
from extraction.extract import _atomic, _save_npy, log_failure  # noqa: E402

TASKS = ("rest", "memory")


def read_set(path: Path) -> tuple[np.ndarray, list[str], float]:
    """channels x samples, the channel labels and the rate of an EEGLAB set saved as MATLAB 7.3."""
    import h5py
    with h5py.File(path, "r") as f:
        data = np.asarray(f["data"][()], np.float32).T
        refs = f["chanlocs"]["labels"]
        labels = ["".join(chr(int(c)) for c in np.ravel(f[refs[i, 0]][()])) for i in range(refs.shape[0])]
        fs = float(np.ravel(f["srate"][()])[0])
    if data.shape[0] != len(labels):
        raise ValueError(f"{data.shape[0]} channels for {len(labels)} labels")
    return data, labels, fs


def recordings(bids: Path) -> dict[str, tuple[Path, Path]]:
    """stem -> (EEG set, ECG set), for the recordings that have both."""
    out = {}
    for eeg in sorted(Path(bids).glob("sub-*/eeg/sub-*_task-*_eeg.set")):
        m = re.match(r"sub-(\w+)_task-(\w+)_eeg\.set$", eeg.name)
        if not m or m.group(2) not in TASKS:
            continue
        ecg = eeg.parent.parent / "ecg" / f"sub-{m.group(1)}_task-{m.group(2)}_ecg.set"
        if ecg.exists():
            out[f"PV{m.group(1)}_ses-1_{m.group(2)}"] = (eeg, ecg)
    return out


def write_recording(args: tuple) -> tuple[str, bool]:
    """Write the three files of one recording; a failure is logged as "pavlov <Error>"."""
    stem, eeg_path, ecg_path, out = args
    out = Path(out)
    if (out / f"{stem}.series.csv.gz").exists():
        return stem, True
    try:
        eeg, electrodes, fs = read_set(eeg_path)
        ecg, labels, fs_ecg = read_set(ecg_path)
        if fs_ecg != fs:
            raise ValueError(f"EEG at {fs} Hz, ECG at {fs_ecg} Hz")
        brain, body, beats = recording(eeg, electrodes, ecg[labels.index("ECG")], None, fs)
        _atomic(out / f"{stem}.beats.npy", lambda p: _save_npy(p, beats))
        for name, tab in ((f"{stem}.body.csv.gz", body), (f"{stem}.series.csv.gz", brain)):
            _atomic(out / name, lambda p, tab=tab: tab.to_csv(p, index=False, compression="gzip", float_format="%.6g"))
    except Exception as err:   # exploratory files: one bad recording must not stop the pass
        log_failure(out, stem, f"pavlov {type(err).__name__}: {err}")
        return stem, False
    return stem, True


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--bids", required=True, help="folder ds003838 of analysis/archive/analysis/openneuro_fetch.py")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args(argv)
    out = Path(a.out) / "sessions"
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(stem, e, c, str(out)) for stem, (e, c) in recordings(Path(a.bids)).items()]
    print(f"{len(jobs)} recordings", flush=True)
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as pool:
            done = list(pool.map(write_recording, jobs, chunksize=2))
    else:
        done = [write_recording(j) for j in jobs]
    print(f"ok {sum(ok for _, ok in done)}, failed {sum(not ok for _, ok in done)}, "
          f"files {len(list(out.glob('*.series.csv.gz')))}")


if __name__ == "__main__":
    main()
