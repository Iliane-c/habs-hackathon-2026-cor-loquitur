"""Exploratory per-trial measures added after the confirmatory run: oscillations and eye movements.

Written to `<stem>.extra.csv.gz`, one row per emotion-video trial in the order of the session
table; the frozen session tables are never touched.

EEG (trials with keep_eeg, windows `video` [0,10) and `pre` [-5,0) s, region means as in
extraction.extract), from the same Welch spectrum as the exponent:
  pow_<band>_<region>_<w>   mean log10 power in theta (4-7 Hz), alpha (8-13 Hz), beta (14-30 Hz)
  osc_<band>_<region>_<w>   the same minus the fitted aperiodic line of the frozen setting: the
                            power above the 1/f background, which is not tied to the exponent
                            by construction as the raw power is
  expf_<region>_video       exponent from a fit that models the oscillation peaks (fooof, 3-30 Hz)

Eyes (gaze position and pupil at the gaze rate, windows `video` and `pre`):
  blink_n_<w>     blink-like pupil events starting in the window. The tracker does not drop
                  samples during a blink: the pupil shrinks fast, then comes back. An event is a
                  run of invalid pupil samples (extraction.peripheral.pupil_valid: a loss or a fast
                  change, widened by 100 ms on each side) lasting BLINK_RUN_S; longer runs are
                  lost tracking, isolated spikes are not widened and do not count
  sacc_n_<w>      saccades starting in the window (Engbert & Kliegl 2003: velocity above
                  SACC_LAMBDA median-based SD on an ellipse, for at least SACC_MIN_SAMPLES samples;
                  the threshold is computed on the trial's own -5..10 s; samples that are not
                  valid pupil samples, hence blinks and their edges, are left out)
  sacc_amp_<w>    mean saccade amplitude, in the unit of the gaze channels (not documented)
  gaze_disp_<w>   dispersion of the valid gaze samples: sqrt(var x + var y)
  gaze_valid_<w>  valid gaze samples over the expected count
At about 194 Hz ordinary saccades are detected, microsaccades are not.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from extraction.aperiodic import _psd, aperiodic, region_means
from extraction.extract import _atomic, log_failure
from extraction.peripheral import PUPIL_WIDEN_S, _runs, pupil_valid, read_peripheral
from extraction.signals import FS, load_session
from extraction.trials import trial_table

BANDS = {"theta": (4, 7), "alpha": (8, 13), "beta": (14, 30)}
EEG_WINDOWS = {"video": (0, 10), "pre": (-5, 0)}
EYE_WINDOWS = {"video": (0, 10), "pre": (-5, 0)}
EYE_SPAN = (-5, 10)             # the saccade threshold is computed on this part of each trial
FOOOF_SETTING = {"method": "fooof", "band": (3, 30)}
BLINK_RUN_S = (2 * PUPIL_WIDEN_S + 0.015, 2 * PUPIL_WIDEN_S + 0.5)   # invalid run counted as a blink-like event
SACC_LAMBDA = 6.0
SACC_MIN_SAMPLES = 3
SACC_MIN_VALID = 20             # fewer valid velocity samples in the trial: no saccade detection
EYE_COLUMNS = [f"{m}_{w}" for w in EYE_WINDOWS for m in ("blink_n", "sacc_n", "sacc_amp", "gaze_disp", "gaze_valid")]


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


def blink_starts(t: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Start times of the blink-like events: runs of invalid pupil samples lasting BLINK_RUN_S.

    `valid` is the mask of extraction.peripheral.pupil_valid; the start is put after its 100 ms widening.
    """
    t, valid = np.asarray(t, float), np.asarray(valid, bool)
    if t.size < 2:
        return np.empty(0)
    dt = float(np.median(np.diff(t)))
    a, b = _runs(~valid)
    inside = (a > 0) & (b < t.size)                          # a run touching an end has no known length
    duration = (b - a) * dt
    return t[a[inside & (duration >= BLINK_RUN_S[0]) & (duration <= BLINK_RUN_S[1])]] + PUPIL_WIDEN_S


def saccades(t: np.ndarray, x: np.ndarray, y: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start times and amplitudes of the saccades in one stretch of gaze (Engbert & Kliegl 2003).

    Velocity is the 5-sample moving difference; a sample without five valid neighbours has none.
    """
    t, valid = np.asarray(t, float), np.asarray(valid, bool)
    none = (np.empty(0), np.empty(0))
    if t.size < 5:
        return none
    dt = float(np.median(np.diff(t)))
    pos = np.vstack([np.where(valid, np.asarray(x, float), np.nan), np.where(valid, np.asarray(y, float), np.nan)])
    v = np.full(pos.shape, np.nan)
    v[:, 2:-2] = (pos[:, 4:] + pos[:, 3:-1] - pos[:, 1:-3] - pos[:, :-4]) / (6 * dt)
    ok = np.isfinite(v).all(axis=0)
    if ok.sum() < SACC_MIN_VALID:
        return none
    sd = np.sqrt(np.maximum(np.median(v[:, ok] ** 2, axis=1) - np.median(v[:, ok], axis=1) ** 2, 0.0))
    if not np.all(sd > 0):
        return none
    fast = ok & (((np.nan_to_num(v) / (SACC_LAMBDA * sd[:, None])) ** 2).sum(axis=0) > 1)
    a, b = _runs(fast)
    keep = (b - a) >= SACC_MIN_SAMPLES
    a, b = a[keep], b[keep]
    return t[a], np.hypot(pos[0, b - 1] - pos[0, a], pos[1, b - 1] - pos[1, a])


def eye_trials(sig: dict, trials: pd.DataFrame) -> pd.DataFrame:
    """One row per trial: blinks, saccades and gaze dispersion in each window (NaN without gaze)."""
    fs, n = float(sig["fs"]), int(sig["n"])
    rows = np.asarray(sig.get("gaze_rows", np.empty(0, int)), int)
    gaze_fs, xy = float(sig.get("gaze_fs", np.nan)), sig.get("gaze_xy")
    t = rows / fs
    pupil = np.asarray(sig["pupil"], float)[rows]
    valid = pupil_valid(t, pupil) if rows.size else np.empty(0, bool)
    blinks = blink_starts(t, valid)
    if xy is not None:
        valid = valid & np.isfinite(xy).all(axis=0)
    out = []
    for onset in trials.onset.to_numpy(float):
        rec = dict.fromkeys(EYE_COLUMNS, np.nan)
        a, b = round((onset + EYE_SPAN[0]) * fs), round((onset + EYE_SPAN[1]) * fs)
        if rows.size and gaze_fs > 0 and 0 <= a < b <= n:
            i0, i1 = np.searchsorted(rows, a), np.searchsorted(rows, b)
            seg = slice(i0, i1)
            starts, amps = saccades(t[seg], xy[0, seg], xy[1, seg], valid[seg]) if xy is not None else (None, None)
            for w, (lo, hi) in EYE_WINDOWS.items():
                t0, t1 = onset + lo, onset + hi
                inside = (t >= t0) & (t < t1)
                rec[f"blink_n_{w}"] = float(np.sum((blinks >= t0) & (blinks < t1)))
                if xy is None:
                    continue
                good = inside & valid
                rec[f"gaze_valid_{w}"] = min(float(good.sum()) / ((hi - lo) * gaze_fs), 1.0)
                if good.sum() < SACC_MIN_VALID:
                    continue
                hit = (starts >= t0) & (starts < t1)
                rec[f"sacc_n_{w}"] = float(hit.sum())
                rec[f"sacc_amp_{w}"] = float(amps[hit].mean()) if hit.any() else np.nan
                rec[f"gaze_disp_{w}"] = float(np.sqrt(xy[0, good].var() + xy[1, good].var()))
        out.append(rec)
    return pd.DataFrame(out, columns=EYE_COLUMNS)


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
    eyes = eye_trials(read_peripheral(bdf), trials)
    ids = trials[["participant_id", "day", "marker", "onset"]].reset_index(drop=True)
    return pd.concat([ids, eeg, eyes], axis=1)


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
