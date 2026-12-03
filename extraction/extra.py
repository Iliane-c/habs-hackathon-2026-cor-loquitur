"""Exploratory per-trial measures added after the confirmatory run: oscillations.

Written to `<stem>.extra.csv.gz`, one row per emotion-video trial in the order of the session
table; the frozen session tables are never touched.

EEG (trials with keep_eeg, windows `video` [0,10) and `pre` [-5,0) s, region means as in
extraction.extract), from the same Welch spectrum as the exponent:
  pow_<band>_<region>_<w>   mean log10 power in theta (4-7 Hz), alpha (8-13 Hz), beta (14-30 Hz)
  osc_<band>_<region>_<w>   the same minus the fitted aperiodic line of the frozen setting: the
                            power above the 1/f background, which is not tied to the exponent
                            by construction as the raw power is
  expf_<region>_video       exponent from a fit that models the oscillation peaks (fooof, 3-30 Hz)

Since 25 November 2026 the eye data (gaze and pupil) is not used outside stimulus/: the organisers
announced that it is aligned neither with the other signals nor with the video timestamps. The blink,
saccade and gaze measures this file wrote before that date are gone (the pupil of stimulus/ comes from
extraction.peripheral).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from extraction.aperiodic import _psd, aperiodic, region_means
from extraction.extract import _atomic, log_failure
from extraction.signals import FS, load_session
from extraction.trials import trial_table

BANDS = {"theta": (4, 7), "alpha": (8, 13), "beta": (14, 30)}
EEG_WINDOWS = {"video": (0, 10), "pre": (-5, 0)}
FOOOF_SETTING = {"method": "fooof", "band": (3, 30)}


def band_powers(x: np.ndarray, fs: float, setting: dict) -> dict[str, np.ndarray]:
    """Per channel: `pow_<band>` and `osc_<band>` (see the module docstring); NaN for a dead channel."""
    x = np.atleast_2d(x)
    f, p = _psd(x, fs)
    exp, off = aperiodic(x, fs, setting)
    out = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.log10(p[:, 1:])
    line = off[:, None] - exp[:, None] * np.log10(f[1:])[None, :]
    for band, (lo, hi) in BANDS.items():
        sel = (f[1:] >= lo) & (f[1:] <= hi)
        ok = np.all(np.isfinite(logp[:, sel]), axis=1)
        out[f"pow_{band}"] = np.where(ok, np.where(ok[:, None], logp[:, sel], 0.0).mean(axis=1), np.nan)
        out[f"osc_{band}"] = np.where(ok, np.where(ok[:, None], (logp - line)[:, sel], 0.0).mean(axis=1), np.nan)
    return out


def eeg_trials(eeg: np.ndarray, electrodes: list[str], trials: pd.DataFrame, setting: dict) -> pd.DataFrame:
    """One row per trial: band powers per region and window, and the fooof exponent of the video."""
    out = []
    for tr in trials.itertuples(index=False):
        rec = {}
        if tr.keep_eeg:
            for w, (a, b) in EEG_WINDOWS.items():
                x = eeg[:, round((tr.onset + a) * FS):round((tr.onset + b) * FS)].astype(float)
                for name, vals in band_powers(x, FS, setting).items():
                    for r, (m, _) in region_means(vals, electrodes).items():
                        rec[f"{name}_{r}_{w}"] = m
                if w == "video":
                    for r, (m, _) in region_means(aperiodic(x, FS, FOOOF_SETTING)[0], electrodes).items():
                        rec[f"expf_{r}_video"] = m
        out.append(rec)
    return pd.DataFrame(out)


def extra_session(data_dir: Path, pid: str, day: int, labels: pd.DataFrame, setting: dict) -> pd.DataFrame:
    """The exploratory measures of every emotion-video trial of one session, with its identifiers."""
    from extraction.locate import session_folder
    folder = session_folder(Path(data_dir), pid, day)
    meta = json.loads((folder / f"{pid}_day-{day}_metadata.json").read_text(encoding="utf-8"))
    bdf = folder / f"{pid}_day-{day}_task-emotion-video_multimodal.bdf"
    trials = trial_table(meta, labels)
    sess = load_session(bdf)
    trials.loc[trials.onset + EEG_WINDOWS["video"][1] > sess.eeg.shape[1] / FS, "keep_eeg"] = False   # as extraction.extract
    eeg = eeg_trials(sess.eeg, sess.electrodes, trials, setting)
    del sess
    ids = trials[["participant_id", "day", "marker", "onset"]].reset_index(drop=True)
    return pd.concat([ids, eeg], axis=1)


def write_extra(data_dir: Path, out: Path, pid: str, day: int, labels: pd.DataFrame, setting: dict) -> bool:
    """Write `<stem>.extra.csv.gz` atomically; a failure is logged as "extra <Error>" and returns False."""
    stem = f"{pid}_day-{day}"
    try:
        res = extra_session(data_dir, pid, day, labels, setting)
        _atomic(Path(out) / f"{stem}.extra.csv.gz", lambda p: res.to_csv(p, index=False, compression="gzip"))
    except Exception as err:   # exploratory file: one bad session must not stop the pass
        log_failure(out, stem, f"extra {type(err).__name__}: {err}")
        return False
    return True
