"""Aperiodic (1/f) exponent, muscle proxy, region means and cardiac leakage of EEG.

Sign convention: the exponent chi is positive and larger means a steeper spectrum,
power ~ 1/f^chi, so the log-log slope is -chi.
"""
import contextlib
import io
import warnings

import numpy as np
from scipy.signal import welch

with warnings.catch_warnings(record=True):   # fooof announces its deprecation on import
    from fooof import FOOOF
    from fooof.core.errors import DataError, FitError

CANDIDATES = [{"method": "censored", "band": (3, 30)}, {"method": "censored", "band": (2, 40)},
              {"method": "fooof", "band": (3, 30)}, {"method": "fooof", "band": (2, 40)}]
ALPHA_BAND = (7, 14)        # excluded from the censored fit
EMG_BAND = (30, 45)
MAX_PEAKS = 4
REGIONS = {"frontal": ("Fp", "AF", "F"), "central": ("FC", "C", "T"), "posterior": ("CP", "P", "PO", "O")}
LEAK_WINDOW_S = (-0.1, 0.3)


def _psd(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Welch PSD per channel: 2 s windows, 50 % overlap."""
    nper = int(2 * fs)
    return welch(x, fs=fs, nperseg=nper, noverlap=nper // 2, axis=-1)


def aperiodic(x: np.ndarray, fs: float, setting: dict) -> tuple[np.ndarray, np.ndarray]:
    """Exponent and offset (log10 power at 1 Hz) per channel; NaN where a fit fails.

    `censored`: least-squares line in log-log over the band without 7-14 Hz.
    `fooof`: fixed-mode (no knee) fit with at most 4 peaks.
    A channel with zero or non-finite power in the band (a dead channel) gives NaN.
    """
    x = np.atleast_2d(x)
    f, p = _psd(x, fs)
    lo, hi = setting["band"]
    inband = (f >= lo) & (f <= hi)
    usable = np.all(np.isfinite(p[:, inband]) & (p[:, inband] > 0), axis=1)
    exps, offs = np.full(len(x), np.nan), np.full(len(x), np.nan)
    if setting["method"] == "censored":
        sel = inband & ~((f >= ALPHA_BAND[0]) & (f <= ALPHA_BAND[1]))
        for i in np.flatnonzero(usable):
            slope, off = np.polyfit(np.log10(f[sel]), np.log10(p[i, sel]), 1)
            exps[i], offs[i] = -slope, off
        return exps, offs
    for i in np.flatnonzero(usable):
        model = FOOOF(max_n_peaks=MAX_PEAKS, aperiodic_mode="fixed", verbose=False)
        try:
            with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                warnings.simplefilter("ignore")
                model.fit(f[f > 0], p[i, f > 0], (lo, hi))
            offs[i], exps[i] = model.aperiodic_params_
        except (DataError, FitError, ValueError, RuntimeError):   # degenerate spectrum: leave NaN
            pass
    return exps, offs


def emg_proxy(x: np.ndarray, fs: float) -> np.ndarray:
    """Mean log10 power between 30 and 45 Hz, per channel; NaN if any of it is zero (dead channel)."""
    f, p = _psd(np.atleast_2d(x), fs)
    band = p[:, (f >= EMG_BAND[0]) & (f <= EMG_BAND[1])]
    ok = np.all(np.isfinite(band) & (band > 0), axis=1)
    out = np.full(len(band), np.nan)
    out[ok] = np.log10(band[ok]).mean(axis=1)
    return out


def region_means(values: np.ndarray, electrodes: list[str]) -> dict[str, tuple[float, int]]:
    """Mean of the finite values and their count, per region, plus "all".

    An electrode belongs to the region owning its longest matching prefix; electrodes
    matching none count only in "all". NaN or inf values (failed fits, dead channels) are
    left out; a region without any finite value gives (NaN, 0).
    """
    values = np.asarray(values, dtype=float)
    owner = {pre: region for region, pres in REGIONS.items() for pre in pres}

    def region_of(name: str):
        hits = [pre for pre in owner if name.startswith(pre)]
        return owner[max(hits, key=len)] if hits else None

    regions = np.array([region_of(e) for e in electrodes], dtype=object)
    finite = np.isfinite(values)
    out = {}
    for name in [*REGIONS, "all"]:
        sel = finite & (np.ones(len(values), bool) if name == "all" else regions == name)
        out[name] = (float(values[sel].mean()) if sel.any() else float("nan"), int(sel.sum()))
    return out


def _peak_of_average(eeg: np.ndarray, fs: float, times: np.ndarray) -> np.ndarray:
    """Max absolute value, per channel, of the mean epoch around `times` (offset removed)."""
    a, b = (int(round(w * fs)) for w in LEAK_WINDOW_S)
    idx = np.round(times * fs).astype(int)
    idx = idx[(idx + a >= 0) & (idx + b < eeg.shape[1])]
    if idx.size == 0:
        return np.full(eeg.shape[0], np.nan)
    avg = np.mean([eeg[:, i + a:i + b + 1] for i in idx], axis=0)
    return np.abs(avg - avg.mean(axis=1, keepdims=True)).max(axis=1)


def cardiac_leak(eeg: np.ndarray, fs: float, t_peaks: np.ndarray, seed: int = 0) -> np.ndarray:
    """Per channel: peak of the beat-locked average (-100..+300 ms) over the same measure
    around as many random instants. Near 1 means no heartbeat-locked signal."""
    eeg = np.atleast_2d(eeg)
    rng = np.random.default_rng(seed)
    random_t = rng.uniform(0.1, eeg.shape[1] / fs - 0.3, size=len(t_peaks))
    return _peak_of_average(eeg, fs, np.asarray(t_peaks)) / _peak_of_average(eeg, fs, random_t)
