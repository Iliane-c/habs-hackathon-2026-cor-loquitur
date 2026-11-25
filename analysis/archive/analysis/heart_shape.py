"""Shape of the heart-rate response to each video, from the stored beat times.

From the beat times (<session>.beats.npy) and the accepted RR intervals of extraction.signals:
instantaneous heart rate (60 / RR, placed at the middle of its interval) interpolated at 4 Hz,
averaged per second from -5 to +10 s, minus its mean over -5..0 s. hrs_early and hrs_late = mean
change over 0-5 s and 5-10 s; hrs_min, hrs_max = smallest and largest change of a second in 0-10 s;
hrs_min_time = middle of that second (s); hrs_log_rmssd = log of the RMSSD (ms) of consecutive
accepted intervals ending in 0-10 s. Missing where dhr is missing (same validity rules), or with
fewer than 8 accepted beats around the trial. The window stops at 10 s: after it comes the rating,
with mouse movements.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from extraction.signals import accepted_rr  # noqa: E402

SHAPE = ("hrs_early", "hrs_late", "hrs_min", "hrs_min_time", "hrs_max", "hrs_log_rmssd")
PRE_S, POST_S, GRID_HZ, MIN_BEATS = 5, 10, 4, 8


def cardiac_shape(t_peaks: np.ndarray, onsets: np.ndarray) -> pd.DataFrame:
    """The SHAPE measures of the heart-rate response to each onset (NaN when they cannot be computed)."""
    end, rr = accepted_rr(np.asarray(t_peaks, float))
    hr = 60.0 / rr if rr.size else rr
    mid = end - rr / 2                                   # an interval tells the rate around its middle
    rows = []
    for on in np.asarray(onsets, float):
        m = (mid >= on - PRE_S - 1.5) & (mid <= on + POST_S + 1.5)
        grid = on + np.arange(-PRE_S, POST_S, 1 / GRID_HZ) + 0.5 / GRID_HZ
        if m.sum() < MIN_BEATS or on < PRE_S or mid[m][0] > grid[0] + 1.5 or mid[m][-1] < grid[-1] - 1.5:
            rows.append(dict.fromkeys(SHAPE, np.nan))
            continue
        second = np.interp(grid, mid[m], hr[m]).reshape(-1, GRID_HZ).mean(axis=1)
        change = second[PRE_S:] - second[:PRE_S].mean()
        k = np.flatnonzero((end >= on) & (end < on + POST_S))
        consecutive = k[1:][np.abs(end[k[1:]] - end[k[:-1]] - rr[k[1:]]) < 1e-3]
        diffs = 1000 * (rr[consecutive] - rr[consecutive - 1])
        rows.append({"hrs_early": change[:5].mean(), "hrs_late": change[5:].mean(), "hrs_min": change.min(),
                     "hrs_min_time": float(np.argmin(change)) + 0.5, "hrs_max": change.max(),
                     "hrs_log_rmssd": float(np.log(np.sqrt(np.mean(diffs ** 2)))) if len(diffs) >= 2 and
                     np.any(diffs) else np.nan})
    return pd.DataFrame(rows, columns=list(SHAPE))



def add_shape(trials: pd.DataFrame, folder: Path) -> tuple[pd.DataFrame, dict]:
    """Trials with the SHAPE measures from the stored beat times (NaN where dhr is missing)."""
    if clash := [c for c in SHAPE if c in trials]:
        raise ValueError(f"the trials already hold columns named like the shape measures: {clash}")
    parts = []
    for session, g in trials.groupby("session", sort=False):
        path = Path(folder) / f"{session}.beats.npy"
        beats = np.load(path) if path.exists() else np.empty(0)
        parts.append(cardiac_shape(beats, g.onset.to_numpy()).set_index(g.index))
    shape = pd.concat(parts).reindex(trials.index)
    t = trials.join(shape)
    t.loc[t.dhr.isna(), list(SHAPE)] = np.nan
    return t, {"trials_with_dhr": int(t.dhr.notna().sum()), "trials_with_shape": int(t[list(SHAPE)].notna().all(axis=1).sum())}

