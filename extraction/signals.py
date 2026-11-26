"""Load one BDF session (EEG at 250 Hz, in uV) and detect its heartbeats."""
import contextlib
import io
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyedflib
from scipy.signal import butter, decimate, find_peaks, sosfiltfilt

# Make docs/starter_kit/starting_notebooks importable, as process.py does.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs" / "starter_kit" / "starting_notebooks"))
from bdf_loader import load_bdf  # noqa: E402

FS = 250                    # EEG output rate (Hz)
RAW_FS = 1000               # master timeline of load_bdf (Hz)
RR_MIN, RR_MAX = 0.35, 1.7  # plausible beat-to-beat intervals (s)
RR_NEIGHBOURS = 11          # an interval is compared with the median of this many around it
RR_TOLERANCE = 0.3          # largest accepted relative deviation from that median
_TO_UV = {"V": 1e6, "mV": 1e3, "uV": 1.0, "µV": 1.0, "μV": 1.0, "nV": 1e-3}


@dataclass
class Session:
    eeg: np.ndarray          # channels x n, float32, uV, at FS Hz
    electrodes: list[str]
    t_peaks: np.ndarray      # R-peak times (s)
    ecg_ok: bool             # False when no plausible heartbeat series was found


def r_peaks(ecg: np.ndarray, fs: float = 1000.0) -> np.ndarray:
    """R-peak times in seconds; empty if under 30 plausible beats per minute of signal."""
    ecg = np.nan_to_num(np.asarray(ecg, dtype=float))
    if np.ptp(ecg) == 0:                     # constant (even non-zero) trace: filter noise is no beat
        return np.empty(0)
    x = sosfiltfilt(butter(4, [5, 25], btype="bandpass", fs=fs, output="sos"), ecg)
    if abs(x.min()) > abs(x.max()):          # inverted polarity
        x = -x
    peaks, _ = find_peaks(x, distance=int(RR_MIN * fs), height=0.5 * np.percentile(x, 99))
    t = peaks / fs
    ok = (np.diff(t) >= RR_MIN) & (np.diff(t) <= RR_MAX)
    keep = np.zeros(t.size, bool)            # keep peaks bordering a plausible interval
    keep[:-1] |= ok
    keep[1:] |= ok
    t = t[keep]
    return t if len(t) >= 30 * len(x) / fs / 60 else np.empty(0)


def accepted_rr(t_peaks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """End times and lengths of the accepted RR intervals.

    An interval is accepted when it is plausible (RR_MIN..RR_MAX) and deviates by at most
    30 % from the median of the 11 intervals centred on it (fewer at the ends), so a missed
    or an extra beat does not bias the heart rate.
    """
    t = np.asarray(t_peaks, dtype=float)
    rr, end = np.diff(t), t[1:]
    if rr.size == 0:
        return end, rr
    half = RR_NEIGHBOURS // 2
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(rr, half, constant_values=np.nan),
                                                       RR_NEIGHBOURS)
    med = np.nanmedian(windows, axis=1)       # each window holds its own (finite) interval
    ok = (rr >= RR_MIN) & (rr <= RR_MAX) & (np.abs(rr - med) <= RR_TOLERANCE * med)
    return end[ok], rr[ok]


def heart_rate(t_peaks: np.ndarray, start: float, stop: float) -> float:
    """Mean of 60/RR over accepted intervals ending in [start, stop); NaN if none."""
    end, rr = accepted_rr(t_peaks)
    ok = (end >= start) & (end < stop)
    return float(np.mean(60.0 / rr[ok])) if ok.any() else float("nan")


def rr_count(t_peaks: np.ndarray, start: float, stop: float) -> int:
    """Number of accepted intervals ending in [start, stop)."""
    end, _ = accepted_rr(t_peaks)
    return int(((end >= start) & (end < stop)).sum())


def read_bdf(bdf: Path):
    """Read only the EEG and ECG channels of a BDF, as float32.

    Returns (eeg uV at RAW_FS, electrodes, ecg at RAW_FS, RAW_FS). With a .record_map the
    channels are picked as `load_bdf` does, but without its all-channel float64 table
    (several GB on long recordings), and a ValueError is raised if an EEG or the ECG channel
    is not sampled at RAW_FS. Without a map, `load_bdf` is used (small files only); it
    returns every channel on its RAW_FS master timeline.
    """
    bdf = Path(bdf)
    map_path = bdf.with_suffix(".record_map")
    if not map_path.is_file():
        with contextlib.redirect_stdout(io.StringIO()):     # load_bdf prints
            _, df, channels = load_bdf(bdf)
        eeg_ch = channels[channels.mne_type == "eeg"]
        electrodes = eeg_ch["bdf_label"].tolist()
        scale = eeg_ch["header_unit"].map(_TO_UV).fillna(1.0).to_numpy()
        eeg = (df[electrodes].to_numpy(float) * scale).T.astype(np.float32)
        return eeg, electrodes, df["ECG"].to_numpy(np.float32), RAW_FS

    with pyedflib.EdfReader(str(bdf)) as r:
        labels = r.getSignalLabels()
        units = [r.getPhysicalDimension(i) for i in range(len(labels))]
        counts = r.getNSamples()
        record_map = json.loads(map_path.read_text(encoding="utf-8"))
        stream_map = record_map["stream_map"]
        eeg_idx = []
        for stream in stream_map.values():
            for spec in stream.values():
                if spec.get("correction", {}).get("RecordType", "").upper() == "EEG":
                    if "channel_ranges" in spec:
                        a, b = spec["channel_ranges"]
                        eeg_idx += list(range(int(a), int(b) + 1))   # last index is inclusive
                    else:
                        eeg_idx += spec.get("channel_indices", [])
        if not eeg_idx:
            raise ValueError(f"No EEG channel group in {map_path.name}; inspect the record map.")
        eeg_idx.sort()                                   # file order, as in load_bdf
        ecg_idx = labels.index("ECG")
        for i in eeg_idx:
            if units[i] not in _TO_UV:
                raise ValueError(f"EEG channel {labels[i]!r} has unrecognized unit {units[i]!r}.")
        for i in [*eeg_idx, ecg_idx]:
            if r.getSampleFrequency(i) != RAW_FS:
                raise ValueError(f"Channel {labels[i]!r} has sampling frequency "
                                 f"{r.getSampleFrequency(i)} Hz, expected {RAW_FS} Hz.")
        n = int(max(counts[i] for i in eeg_idx))
        total = record_map.get("TotalSamples")           # load_bdf trims to it
        if isinstance(total, int) and total > 0:
            n = min(n, total)
        scale = [_TO_UV[units[i]] for i in eeg_idx]
        eeg = np.full((len(eeg_idx), n), np.nan, np.float32)
        for row, (i, k) in enumerate(zip(eeg_idx, scale)):
            x = r.readSignal(i)
            m = min(n, len(x))
            eeg[row, :m] = x[:m] * k
        x = r.readSignal(ecg_idx)[:n]
        ecg = np.full(n, np.nan, np.float32)             # NaN-pad a short ECG, as load_bdf did
        ecg[:len(x)] = x
    return eeg, [labels[i] for i in eeg_idx], ecg, RAW_FS


def to_fs(x: np.ndarray, fs: float) -> np.ndarray:
    """Decimate rows of x from fs to FS Hz, one row at a time (no float64 copy of the whole array)."""
    x = np.atleast_2d(x)
    return np.stack([decimate(np.nan_to_num(row), int(fs // FS), zero_phase=True) for row in x]).astype(np.float32)


def load_session(bdf: Path) -> Session:
    """Read a BDF (EEG decimated to FS Hz, in uV) or a cleaned .npz; add heartbeat times."""
    if Path(bdf).suffix == ".npz":                       # written by extraction.clean.clean_session
        with np.load(bdf) as z:
            eeg, electrodes, ecg, ecg_fs = z["eeg"], [str(e) for e in z["electrodes"]], z["ecg"], float(z["ecg_fs"])
        t_peaks = r_peaks(ecg, ecg_fs)
        return Session(eeg.astype(np.float32), electrodes, t_peaks, t_peaks.size > 0)
    eeg, electrodes, ecg, fs = read_bdf(bdf)
    eeg = to_fs(eeg, fs)
    t_peaks = r_peaks(ecg, fs)
    return Session(np.ascontiguousarray(eeg), electrodes, t_peaks, t_peaks.size > 0)
