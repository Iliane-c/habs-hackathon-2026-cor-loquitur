"""Exploratory continuous brain and body series for the brain-body alignment model.

Added after the confirmatory run (extraction.batch --series-only); the frozen session tables are never
touched. Two files per session, on the time base of the trial onsets (s from the segment start):

`<stem>.series.csv.gz`, one row per second (2-s Hann windows, 50 % overlap, as extraction.sdg):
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

`<stem>.chan.npz` (extraction.batch --channels-only, a pass of its own): the band power of every
electrode, for a brain encoder that sees the scalp and not four regions:
  t            window centres, as above
  bands        the names of the bands
  electrodes   the names of the electrodes, in the order of the recording
  logpow       bands x electrodes x time, log10 of the power (uV^2) after the heartbeat-locked
               template is subtracted (as powc_ above), float16; NaN for a dead electrode
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter

from extraction.aperiodic import region_means
from extraction.clean import filter_reference, subtract_beats
from extraction.extract import _atomic, log_failure
from extraction.peripheral import EDA_LOWPASS, RESP_BAND, _filtered, read_peripheral
from extraction.sdg import BANDS, REGIONS, band_series
from extraction.signals import FS, r_peaks, read_bdf, to_fs

BODY_FS = 4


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


def channel_power(eeg: np.ndarray, electrodes: list[str], t_peaks: np.ndarray, fs: float = FS) -> dict:
    """The arrays of `<stem>.chan.npz` from EEG at `fs` Hz (uV) and the R-peak times (see the module docstring)."""
    eeg = np.atleast_2d(eeg)
    dead = np.ptp(eeg, axis=1) == 0
    t, power = band_series(subtract_beats(filter_reference(eeg), t_peaks)[0], fs)
    with np.errstate(divide="ignore", invalid="ignore"):
        logpow = np.log10(np.stack([power[b] for b in BANDS]).clip(1e-12))
    logpow[:, dead] = np.nan
    return {"t": t, "bands": np.array(list(BANDS)), "electrodes": np.array(list(electrodes)),
            "logpow": logpow.astype(np.float16)}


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


def _save_npz(path: Path, arrays: dict) -> None:
    with open(path, "wb") as f:        # a file object: numpy adds no ".npz" to the tmp name
        np.savez_compressed(f, **arrays)


def write_channels(data_dir: Path, out: Path, pid: str, day: int) -> bool:
    """Write `<stem>.chan.npz` atomically; a failure is logged as "chan <Error>" and returns False."""
    stem = f"{pid}_day-{day}"
    try:
        bdf = Path(data_dir) / "PREPROCESSED" / pid / f"{pid}_day-{day}_task-emotion-video_multimodal.bdf"
        eeg, electrodes, ecg, fs = read_bdf(bdf)
        arrays = channel_power(np.ascontiguousarray(to_fs(eeg, fs)), electrodes, r_peaks(ecg, fs))
        del eeg
        _atomic(Path(out) / f"{stem}.chan.npz", lambda p: _save_npz(p, arrays))
    except Exception as err:   # exploratory files: one bad session must not stop the pass
        log_failure(out, stem, f"chan {type(err).__name__}: {err}")
        return False
    return True
