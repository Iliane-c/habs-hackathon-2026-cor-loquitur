"""Exploratory per-trial heartbeat-evoked potential (HEP), added after the confirmatory run.

Written to `<stem>.hep.csv.gz`, one row per emotion-video trial in the order of the session table
(extraction.batch --hep-only); the frozen session tables are never touched.

For each trial with keep_eeg, the beats (R peaks of extraction.signals) whose epoch fits in the video,
from 0.2 s after onset to 0.6 s before its end, are kept. Per channel, the EEG epochs are averaged
and the HEP is the mean of that average over HEP_WINDOW (250-600 ms after the R peak, where the
fronto-central HEP is reported, Coll et al. 2021) minus its mean over BASELINE (-150 to -50 ms).
Region means are those of extraction.aperiodic.region_means.
  hep_<region>    HEP (uV)
  heps_<region>   the same on as many random instants in the same span (surrogate: no heartbeat
                  locking, seeded by the trial marker)
  hep_ecg         the same measure on the ECG: the T wave falls in the window, so this is the
                  size of the cardiac field that can reach the EEG (covariate); heps_ecg on the
                  surrogate instants
  hep_n           number of beats averaged; fewer than MIN_BEATS gives NaN
"""
from pathlib import Path

import numpy as np
import pandas as pd

from extraction.aperiodic import region_means
from extraction.extract import _atomic, log_failure
from extraction.signals import FS, read_bdf, r_peaks, to_fs
from extraction.trials import trial_table

HEP_WINDOW = (0.25, 0.6)
BASELINE = (-0.15, -0.05)
SPAN = (0.2, 10.0 - HEP_WINDOW[1])      # where a beat may fall, relative to the video onset
MIN_BEATS = 5
REGIONS = ("frontal", "central", "posterior")
HEP_COLUMNS = [*(f"hep_{r}" for r in REGIONS), *(f"heps_{r}" for r in REGIONS), "hep_ecg", "heps_ecg", "hep_n"]


def _locked(x: np.ndarray, fs: float, times: np.ndarray) -> np.ndarray:
    """Per row of x: mean over `times` of (mean in HEP_WINDOW - mean in BASELINE)."""
    x = np.atleast_2d(x)
    w = [(round((t + HEP_WINDOW[0]) * fs), round((t + HEP_WINDOW[1]) * fs)) for t in times]
    b = [(round((t + BASELINE[0]) * fs), round((t + BASELINE[1]) * fs)) for t in times]
    return np.mean([x[:, a:c].mean(axis=1) - x[:, d:e].mean(axis=1) for (a, c), (d, e) in zip(w, b)], axis=0)


def hep_trials(eeg: np.ndarray, electrodes: list[str], t_peaks: np.ndarray, ecg: np.ndarray, ecg_fs: float,
               trials: pd.DataFrame) -> pd.DataFrame:
    """One row per trial with the HEP_COLUMNS (see the module docstring)."""
    end_s = eeg.shape[1] / FS
    rows = []
    for tr in trials.itertuples(index=False):
        rec = dict.fromkeys(HEP_COLUMNS, np.nan)
        rec["hep_n"] = 0
        a, b = tr.onset + SPAN[0], tr.onset + SPAN[1]
        beats = np.asarray(t_peaks)[(t_peaks >= a) & (t_peaks <= b)]
        if tr.keep_eeg and tr.onset + 10.0 <= end_s and len(beats) >= MIN_BEATS:
            rng = np.random.default_rng(int(tr.marker))
            fake = np.sort(rng.uniform(a, b, len(beats)))
            for name, times in (("hep", beats), ("heps", fake)):
                vals = _locked(eeg.astype(float), FS, times)
                for r, (m, _) in region_means(vals, electrodes).items():
                    rec[f"{name}_{r}"] = m
                rec[f"{name}_ecg"] = float(_locked(ecg, ecg_fs, times)[0])
            rec["hep_n"] = len(beats)
        rows.append(rec)
    return pd.DataFrame(rows, columns=HEP_COLUMNS)


def hep_session(data_dir: Path, pid: str, day: int, labels: pd.DataFrame) -> pd.DataFrame:
    import json
    folder = Path(data_dir) / "PREPROCESSED" / pid
    meta = json.loads((folder / f"{pid}_day-{day}_metadata.json").read_text(encoding="utf-8"))
    eeg, electrodes, ecg, fs = read_bdf(folder / f"{pid}_day-{day}_task-emotion-video_multimodal.bdf")
    eeg = np.ascontiguousarray(to_fs(eeg, fs))
    trials = trial_table(meta, labels)
    h = hep_trials(eeg, electrodes, r_peaks(ecg, fs), np.nan_to_num(np.asarray(ecg, float)), fs, trials)
    ids = trials[["participant_id", "day", "marker", "onset"]].reset_index(drop=True)
    return pd.concat([ids, h], axis=1)


def write_hep(data_dir: Path, out: Path, pid: str, day: int, labels: pd.DataFrame) -> bool:
    """Write `<stem>.hep.csv.gz` atomically; a failure is logged as "hep <Error>" and returns False."""
    stem = f"{pid}_day-{day}"
    try:
        res = hep_session(data_dir, pid, day, labels)
        _atomic(Path(out) / f"{stem}.hep.csv.gz", lambda p: res.to_csv(p, index=False, compression="gzip"))
    except Exception as err:   # exploratory file: one bad session must not stop the pass
        log_failure(out, stem, f"hep {type(err).__name__}: {err}")
        return False
    return True
