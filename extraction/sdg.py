"""Exploratory continuous EEG band-power series for the brain-heart SDG model, added after the confirmatory run.

Written to `<stem>.sdg.csv.gz` (extraction.batch --sdg-only), one row per second of the emotion-video
segment; the frozen session tables are never touched. The model itself (analysis/archive/analysis/sdg.py) is
computed from these series and the session's R peaks (`<stem>.beats.npy`), so that its settings
can change without downloading the recordings again.

Power follows the published PSV-SDG code (Candia-Rivera et al. 2023, MethodsX; Candia-Rivera et
al. 2022, PNAS): spectra on 2-s Hann windows with 50 % overlap (one value per second, at the window
centre), integrated over the bands below, in uV^2. Each band is then averaged over the channels of
each region (extraction.aperiodic.region_means, plus "all"); a flat channel is dead and left out.
Our code is written from the published equations; the authors' code is under the GPL and is not
copied.
  t                    window centre (s from the segment start, the time base of the trial onsets)
  pow_<band>_<region>  band power (uV^2)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import spectrogram

from extraction.aperiodic import region_means
from extraction.extract import _atomic, log_failure
from extraction.signals import FS, read_bdf, to_fs

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 12), "beta": (12, 30), "gamma": (30, 45)}
REGIONS = ("frontal", "central", "posterior", "all")
WINDOW_S = 2.0


def band_series(x: np.ndarray, fs: float) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Window centres (s) and, per band, the channels x time band power (NaN for a flat channel)."""
    x = np.atleast_2d(x)
    n = int(WINDOW_S * fs)
    out, times = {}, None
    for ch, row in enumerate(x):                 # one channel at a time: a whole-session spectrogram is large
        row = np.asarray(row, dtype=float)
        f, times, p = spectrogram(row, fs=fs, window="hann", nperseg=n, noverlap=n // 2, scaling="density",
                                  detrend="constant")
        for band, (lo, hi) in BANDS.items():
            sel = (f >= lo) & (f <= hi)
            out.setdefault(band, np.full((len(x), len(times)), np.nan))[ch] = (
                np.nan if np.ptp(row) == 0 else np.trapezoid(p[sel], f[sel], axis=0))
    return times, out


def sdg_table(eeg: np.ndarray, electrodes: list[str], fs: float) -> pd.DataFrame:
    """One row per second: `t` and pow_<band>_<region> (see the module docstring)."""
    times, power = band_series(eeg, fs)
    cols = {"t": times}
    for band in BANDS:
        means = [region_means(power[band][:, k], electrodes) for k in range(len(times))]
        for r in REGIONS:
            cols[f"pow_{band}_{r}"] = np.array([m[r][0] for m in means])
    return pd.DataFrame(cols)


def sdg_session(data_dir: Path, pid: str, day: int) -> pd.DataFrame:
    folder = Path(data_dir) / "PREPROCESSED" / pid
    eeg, electrodes, _, fs = read_bdf(folder / f"{pid}_day-{day}_task-emotion-video_multimodal.bdf")
    return sdg_table(np.ascontiguousarray(to_fs(eeg, fs)), electrodes, FS)


def write_sdg(data_dir: Path, out: Path, pid: str, day: int) -> bool:
    """Write `<stem>.sdg.csv.gz` atomically; a failure is logged as "sdg <Error>" and returns False."""
    stem = f"{pid}_day-{day}"
    try:
        res = sdg_session(data_dir, pid, day)
        _atomic(Path(out) / f"{stem}.sdg.csv.gz", lambda p: res.to_csv(p, index=False, compression="gzip"))
    except Exception as err:   # exploratory file: one bad session must not stop the pass
        log_failure(out, stem, f"sdg {type(err).__name__}: {err}")
        return False
    return True
