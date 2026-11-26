"""Continuous brain and body series of BBBD, an external dataset, for the alignment. EXPLORATORY.

    python analysis/archive/analysis/bbbd.py --zips D:/BBBD --out out/bbbd --workers 2

BBBD: Madsen J, Kuppa N, Parra LC (2025). The Brain, Body, and Behavior Dataset (BBBD): multimodal
recordings during educational videos. bioRxiv, doi:10.1101/2025.04.29.651259. Data: Zenodo,
doi:10.5281/zenodo.19241964 (CC-BY-4.0). BBBD must be cited wherever these files are used. Its
files are never committed and never mixed with the HABS recordings.

What is used: experiments 2 to 5 (experiment 1 has the eyes only), one recording per participant,
session and video (about 3 min): the 64-electrode EEG preprocessed by the authors
(derivatives/.../desc-eeg.bdf, 128 Hz), the raw ECG and, in experiments 4 and 5, the raw
respiration belt (128 Hz). No skin conductance was recorded. No rating, quiz or questionnaire is
read: the alignment needs none.

Each recording gives the three files of extraction.series, computed by the same code as for HABS:
  <stem>.series.csv.gz   band power per region and second, raw and heartbeat-cleaned
  <stem>.body.csv.gz     respiration at 4 Hz; `eda`, and `resp` in experiments 2 and 3, are empty:
                         an empty column is a signal that was not recorded
  <stem>.beats.npy       R-peak times (s), found by extraction.signals.r_peaks as for HABS
with <stem> = B<experiment>S<participant>_ses-<session>_<video>. A participant of two experiments
counts as two people.
What BBBD forces, decided here before any alignment was trained:
  - the EEG is resampled from 128 to 250 Hz so that the filters, the heartbeat template and the
    band power are those of HABS; the 60 Hz notch of the authors is above our bands;
  - the electrode Afz is renamed AFz so that the regions are those of the HABS analysis;
  - a recording whose EEG and ECG differ by more than 2 s, or without a usable heart, is left out
    and logged.
"""
import argparse
import re
import sys
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from extraction.extract import _atomic, _save_npy, log_failure  # noqa: E402
from extraction.series import body_table, series_table  # noqa: E402
from extraction.signals import FS, r_peaks  # noqa: E402

EXPERIMENTS = (2, 3, 4, 5)
RAW_FS = 128
RENAME = {"Afz": "AFz"}
MAX_GAP_S = 2.0
MIN_BEATS = 100                 # as analysis/inputs.py: plausible intervals needed
EEG = re.compile(r"derivatives/sub-(\w+)/ses-(\w+)/eeg/sub-\w+_ses-\w+_task-(\w+)_desc-eeg\.bdf$")


def members(names: Sequence[str], experiment: int) -> dict[str, dict[str, str | None]]:
    """Per recording of a zip (stem -> its EEG, ECG and respiration members); None for no respiration."""
    names, out = set(names), {}
    for n in sorted(names):
        m = EEG.search(n)
        if not m:
            continue
        sub, ses, task = m.groups()
        base = f"{n[:n.index('derivatives/')]}sub-{sub}/ses-{ses}/beh/sub-{sub}_ses-{ses}_task-{task}_recording-"
        ecg, resp = f"{base}ecg_physio.tsv.gz", f"{base}respiration_physio.tsv.gz"
        if ecg in names:
            out[f"B{experiment}S{sub}_ses-{ses}_{task}"] = {"eeg": n, "ecg": ecg, "resp": resp if resp in names else None}
    return out


def recording(eeg: np.ndarray, electrodes: list[str], ecg: np.ndarray, resp: np.ndarray | None,
              fs: float = RAW_FS) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """The series table, the body table and the R peaks of one recording at `fs` Hz (EEG in uV)."""
    if abs(eeg.shape[1] - len(ecg)) > MAX_GAP_S * fs:
        raise ValueError("the EEG and the ECG do not have the same length")
    beats = r_peaks(ecg, fs)
    if len(beats) < MIN_BEATS:
        raise ValueError("no usable heart")
    ratio = (FS / fs).as_integer_ratio()
    brain = series_table(resample_poly(np.asarray(eeg, float), *ratio, axis=1).astype(np.float32),
                         [RENAME.get(e, e) for e in electrodes], beats)
    n = len(ecg) if resp is None else min(len(ecg), len(resp))
    body = body_table({"fs": fs, "n": n, "resp": np.zeros(n) if resp is None else np.asarray(resp, float)[:n],
                       "gsr_uS": np.zeros(n)})
    body["eda"] = np.nan
    if resp is None:
        body["resp"] = np.nan
    return brain, body, beats


def _column(z: zipfile.ZipFile, member: str) -> np.ndarray:
    with z.open(member) as f:
        return pd.read_csv(f, sep="\t", header=None, compression="gzip")[0].to_numpy(float)


def _read_bdf(z: zipfile.ZipFile, member: str) -> tuple[np.ndarray, list[str], float]:
    import pyedflib
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "eeg.bdf"
        path.write_bytes(z.read(member))
        with pyedflib.EdfReader(str(path)) as r:
            labels = r.getSignalLabels()
            fs = {float(f) for f in r.getSampleFrequencies()}
            if len(fs) != 1:
                raise ValueError("the electrodes are not sampled at one rate")
            return np.stack([r.readSignal(i) for i in range(len(labels))]), labels, fs.pop()


def write_recording(args: tuple) -> tuple[str, bool]:
    """Write the three files of one recording; a failure is logged as "bbbd <Error>"."""
    zip_path, stem, files, out = args
    out = Path(out)
    if (out / f"{stem}.series.csv.gz").exists():
        return stem, True
    try:
        with zipfile.ZipFile(zip_path) as z:
            eeg, electrodes, fs = _read_bdf(z, files["eeg"])
            ecg = _column(z, files["ecg"])
            resp = _column(z, files["resp"]) if files["resp"] else None
        brain, body, beats = recording(eeg, electrodes, ecg, resp, fs)
        _atomic(out / f"{stem}.beats.npy", lambda p: _save_npy(p, beats))
        for name, tab in ((f"{stem}.body.csv.gz", body), (f"{stem}.series.csv.gz", brain)):
            _atomic(out / name, lambda p, tab=tab: tab.to_csv(p, index=False, compression="gzip", float_format="%.6g"))
    except Exception as err:   # exploratory files: one bad recording must not stop the pass
        log_failure(out, stem, f"bbbd {type(err).__name__}: {err}")
        return stem, False
    return stem, True


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--zips", required=True, help="folder with experiment2.zip ... experiment5.zip of the Zenodo record")
    p.add_argument("--out", required=True)
    p.add_argument("--experiments", type=int, nargs="+", default=list(EXPERIMENTS), choices=EXPERIMENTS)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args(argv)
    out = Path(a.out) / "sessions"
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for k in a.experiments:
        zip_path = Path(a.zips) / f"experiment{k}.zip"
        if not zip_path.exists():
            print(f"{zip_path.name}: missing, skipped", flush=True)
            continue
        with zipfile.ZipFile(zip_path) as z:
            jobs += [(str(zip_path), stem, files, str(out)) for stem, files in members(z.namelist(), k).items()]
    print(f"{len(jobs)} recordings", flush=True)
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as pool:
            done = list(pool.map(write_recording, jobs, chunksize=4))
    else:
        done = [write_recording(j) for j in jobs]
    print(f"ok {sum(ok for _, ok in done)}, failed {sum(not ok for _, ok in done)}, "
          f"files {len(list(out.glob('*.series.csv.gz')))}")


if __name__ == "__main__":
    main()
