"""Exploratory continuous brain and body series for the brain-body alignment model.

Added after the confirmatory run (extraction.batch --series-only); the frozen session tables are never
touched. Two files per session, on the time base of the trial onsets (s from the segment start):

`<stem>.series.csv.gz`, one row per second (2-s Hann windows, 50 % overlap, integrated over BANDS, as in the
PSV-SDG code of Candia-Rivera et al. 2022, PNAS, and 2023, MethodsX, rewritten from its equations):
  t                      window centre
  pow_<band>_<region>    band power (uV^2) of the EEG filtered 0.5-48 Hz and average-referenced
  powc_<band>_<region>   the same after the heartbeat-locked template is subtracted (extraction.clean):
                         what is left of a band once the field of the heart is removed. The
                         template is a mean of 30 epochs, so it adds a few percent of noise power
A flat channel is dead: it is left out of every column (but stays in the average reference, as
in extraction.clean). There is no separate muscle column: the released recordings are already low-passed
below 50 Hz (checked on the pilot session), so the only muscle index is the gamma band (30-45 Hz),
as in extraction.aperiodic.emg_proxy.

`<stem>.body.csv.gz`, one row per 1 / BODY_FS s, written first (the series file marks the session
as done):
  t      time
  resp   respiration, band-passed 0.1-1 Hz (extraction.peripheral.RESP_BAND), device units
  eda    skin conductance, low-passed at 1 Hz (uS)
A missing channel is NaN. The heart is not written: the R peaks are in `<stem>.beats.npy`.
The pupil is left out on purpose: it follows the luminance of the video.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, spectrogram

from extraction.aperiodic import region_means
from extraction.clean import filter_reference, subtract_beats
from extraction.extract import _atomic, log_failure
from extraction.peripheral import EDA_LOWPASS, RESP_BAND, _filtered, read_peripheral
from extraction.signals import FS, r_peaks, read_bdf, to_fs

BODY_FS = 4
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



def _regions(power: np.ndarray, electrodes: list[str], dead: np.ndarray) -> dict[str, np.ndarray]:
    """Region means of a channels x time power array, dead channels left out."""
    power = np.where(dead[:, None], np.nan, power)
    means = [region_means(power[:, k], electrodes) for k in range(power.shape[1])]
    return {r: np.array([m[r][0] for m in means]) for r in REGIONS}


def series_table(eeg: np.ndarray, electrodes: list[str], t_peaks: np.ndarray, fs: float = FS) -> pd.DataFrame:
    """One row per second from EEG at `fs` Hz (uV) and the R-peak times (see the module docstring)."""
    eeg = np.atleast_2d(eeg)
    dead = np.ptp(eeg, axis=1) == 0
    filt = filter_reference(eeg)
    cols = {}
    for prefix, x in (("pow", filt), ("powc", subtract_beats(filt, t_peaks)[0])):
        cols["t"], power = band_series(x, fs)
        for band in BANDS:
            for r, v in _regions(power[band], electrodes, dead).items():
                cols[f"{prefix}_{band}_{r}"] = v
    return pd.DataFrame(cols)


def body_table(sig: dict) -> pd.DataFrame:
    """Respiration and skin conductance of extraction.peripheral.read_peripheral, filtered, at BODY_FS Hz."""
    fs, n = float(sig["fs"]), int(sig["n"])
    resp = _filtered(np.asarray(sig["resp"], float), butter(2, RESP_BAND, "bandpass", fs=fs, output="sos"))
    eda = _filtered(np.asarray(sig["gsr_uS"], float), butter(2, EDA_LOWPASS, "lowpass", fs=fs, output="sos"))
    t = np.arange(int(n / fs * BODY_FS)) / BODY_FS
    rows = np.round(t * fs).astype(int)
    return pd.DataFrame({"t": t, "resp": resp[rows], "eda": eda[rows]})


def series_session(data_dir: Path, pid: str, day: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    bdf = Path(data_dir) / "PREPROCESSED" / pid / f"{pid}_day-{day}_task-emotion-video_multimodal.bdf"
    eeg, electrodes, ecg, fs = read_bdf(bdf)
    brain = series_table(np.ascontiguousarray(to_fs(eeg, fs)), electrodes, r_peaks(ecg, fs))
    del eeg
    return brain, body_table(read_peripheral(bdf))


def write_series(data_dir: Path, out: Path, pid: str, day: int) -> bool:
    """Write both files atomically, the series last; a failure is logged as "series <Error>" and returns False."""
    stem = f"{pid}_day-{day}"
    try:
        brain, body = series_session(data_dir, pid, day)
        for name, tab in ((f"{stem}.body.csv.gz", body), (f"{stem}.series.csv.gz", brain)):
            _atomic(Path(out) / name, lambda p, tab=tab: tab.to_csv(p, index=False, compression="gzip",
                                                                    float_format="%.6g"))
    except Exception as err:   # exploratory files: one bad session must not stop the pass
        log_failure(out, stem, f"series {type(err).__name__}: {err}")
        return False
    return True
