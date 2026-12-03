"""The EEG measures: the aperiodic (1/f) fit and the removal of the heart's field.
"""

import contextlib
import io
import os
import warnings
from pathlib import Path

import mne
import numpy as np
from scipy.signal import welch

from extraction.signals import FS, r_peaks, read_bdf, to_fs  # noqa: E402


# ====================================================================================================
# aperiodic
# ====================================================================================================
DOC_APERIODIC = """Aperiodic (1/f) exponent, muscle proxy, region means and cardiac leakage of EEG.

Sign convention: the exponent chi is positive and larger means a steeper spectrum,
power ~ 1/f^chi, so the log-log slope is -chi.
"""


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


# ====================================================================================================
# clean
# ====================================================================================================
DOC_CLEAN = """Heartbeat-locked template subtraction: remove the heart's field leaking into the EEG."""


EPOCH = (-25, 76)   # samples around a beat at FS Hz: -100 to +300 ms, 101 samples


def filter_reference(eeg: np.ndarray) -> np.ndarray:
    """Band-pass 0.5-48 Hz and average-reference EEG at FS Hz (float64).

    Shared with analysis/archive/analysis/clean_check.py (git tag archive-2026-11-28)."""
    eeg = mne.filter.filter_data(np.asarray(eeg, dtype=np.float64), FS, 0.5, 48.0, verbose="ERROR")
    return eeg - eeg.mean(axis=0)


def subtract_beats(eeg: np.ndarray, t_peaks: np.ndarray, n_neighbours: int = 30) -> tuple[np.ndarray, int]:
    """Subtract the beat-locked template from EEG at FS Hz (see clean_session); the EEG and the beats corrected."""
    centres = np.round(np.asarray(t_peaks, float) * FS).astype(int)
    centres = centres[(centres + EPOCH[0] >= 0) & (centres + EPOCH[1] <= eeg.shape[1])]
    out = eeg.copy()
    if len(centres) > 1:
        epochs = np.stack([eeg[:, c + EPOCH[0]:c + EPOCH[1]] for c in centres])   # beats x ch x 101
        for i, c in enumerate(centres):
            others = np.delete(np.arange(len(centres)), i)
            near = others[np.argsort(np.abs(centres[others] - c), kind="stable")[:n_neighbours]]
            out[:, c + EPOCH[0]:c + EPOCH[1]] -= epochs[near].mean(axis=0)
    return out, (len(centres) if len(centres) > 1 else 0)


def clean_session(bdf: Path, out_npz: Path, n_neighbours: int = 30) -> dict:
    """Filter 0.5-48 Hz, average-reference, then subtract a beat-locked template per beat.

    For each beat the template is, per channel, the mean EEG epoch of the `n_neighbours`
    beats nearest in time, leaving the beat itself out so that an odd beat is not cancelled
    by its own template. Beats whose epoch leaves the recording are skipped. Epochs closer
    than 400 ms overlap: every template comes from the original (uncorrected) signal and is
    subtracted in turn, so a sample shared by two epochs receives both subtractions.
    The rectangular epoch edges leave a small step; on synthetic 1/f noise they were checked
    and do not shift the exponent (within +-0.005). A check on real sessions is planned.

    Limitation: brain activity that is locked to the heartbeat (the heartbeat-evoked potential,
    partly inside the 200-300 ms window) looks like the leak and is removed with it, so this
    cleaning slightly understates any genuine beat-locked brain signal.

    Writes an .npz (eeg in uV at FS Hz, electrodes, fs, ecg, ecg_fs) read by `load_session`,
    atomically, and returns the number of beats found and corrected.
    """
    if n_neighbours < 1:
        raise ValueError(f"n_neighbours must be at least 1, got {n_neighbours}.")
    eeg, electrodes, ecg, ecg_fs = read_bdf(bdf)
    eeg = filter_reference(to_fs(eeg, ecg_fs))        # its anti-alias filter lies above 48 Hz

    t = r_peaks(ecg, ecg_fs)
    out, n_corrected = subtract_beats(eeg, t, n_neighbours)

    Path(out_npz).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(out_npz).with_name(Path(out_npz).name + ".tmp")
    try:
        with open(tmp, "wb") as f:                    # a file object: savez adds no suffix
            np.savez(f, eeg=out.astype(np.float32), electrodes=np.array(electrodes), fs=FS,
                     ecg=ecg, ecg_fs=ecg_fs)
        os.replace(tmp, out_npz)
    finally:
        tmp.unlink(missing_ok=True)                   # nothing left behind if savez failed
    return {"n_beats": int(len(t)), "n_corrected": int(n_corrected), "method": "template",
            "n_neighbours": n_neighbours}
