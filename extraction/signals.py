"""Reading a recording: EEG, ECG and the trial table, and where a session's files are.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyedflib
from scipy.signal import butter, decimate, find_peaks, sosfiltfilt

from extraction.bdf_loader import load_bdf  # noqa: E402


# ====================================================================================================
# signals
# ====================================================================================================
DOC_SIGNALS = """Load one BDF session (EEG at 250 Hz, in uV) and detect its heartbeats."""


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
    if Path(bdf).suffix == ".npz":                       # written by extraction.eeg.clean_session
        with np.load(bdf) as z:
            eeg, electrodes, ecg, ecg_fs = z["eeg"], [str(e) for e in z["electrodes"]], z["ecg"], float(z["ecg_fs"])
        t_peaks = r_peaks(ecg, ecg_fs)
        return Session(eeg.astype(np.float32), electrodes, t_peaks, t_peaks.size > 0)
    eeg, electrodes, ecg, fs = read_bdf(bdf)
    eeg = to_fs(eeg, fs)
    t_peaks = r_peaks(ecg, fs)
    return Session(np.ascontiguousarray(eeg), electrodes, t_peaks, t_peaks.size > 0)


# ====================================================================================================
# trials
# ====================================================================================================
DOC_TRIALS = """Per-session trial table: one row per emotion video, timed relative to the video segment."""


COLUMNS = ["participant_id", "day", "cohort", "marker", "video", "onset", "order", "gap_prev",
           "gap_next", "arousal", "valence", "keep_eeg", "keep_hr", "reason"]
MIN_ONSET_S = 5.0   # room for the -5..0 s baseline
EEG_TAIL_S = 10.0   # the EEG windows end with the video, 10 s after its onset
HR_TAIL_S = 20.0    # the late cardiac window ends 20 s after video onset


def trial_table(metadata: dict, labels: pd.DataFrame) -> pd.DataFrame:
    """Trials of one session, with ratings joined on (participant, day, start marker).

    `keep_eeg`: the baseline and the video (-5..10 s) fit in the segment, else reason "edge_eeg".
    `keep_hr`: the baseline and the late window (-5..20 s) fit, else reason "edge_hr".
    `reason` joins every failing condition with ";" ("" when both hold).
    `gap_prev`/`gap_next`: seconds to the previous/next video onset in the segment (NaN at the ends).
    Trials without a rating stay, with NaN ratings.
    """
    export = metadata["dataset_export"]
    pid, day = export["participant_id"], int(export["day"].removeprefix("day"))
    seg = export["segments"]["emotion-video"]
    origin, duration = seg["metadata_time_origin_s"], seg["duration_s"]

    events = [e for e in metadata["events"]
              if e["trial_type"] == "emotion_video" and 0 <= e["onset_s"] - origin < duration]
    events.sort(key=lambda e: e["onset_s"])

    own = labels[(labels.participant_id == pid) & (labels.day == day)].set_index("start_marker")
    session_cohort = own.cohort.iloc[0] if len(own) else np.nan
    onsets = [e["onset_s"] - origin for e in events]
    rows = []
    for order, (e, onset) in enumerate(zip(events, onsets)):
        lab = own.loc[e["marker_id"]] if e["marker_id"] in own.index else None
        keep_eeg = onset >= MIN_ONSET_S and onset + EEG_TAIL_S <= duration
        keep_hr = onset >= MIN_ONSET_S and onset + HR_TAIL_S <= duration
        reason = ";".join(r for r, ok in (("edge_eeg", keep_eeg), ("edge_hr", keep_hr)) if not ok)
        rows.append({"participant_id": pid, "day": day,
                     "cohort": session_cohort if lab is None else lab.cohort,
                     "marker": e["marker_id"], "video": e["media_file"], "onset": onset, "order": order,
                     "gap_prev": onset - onsets[order - 1] if order > 0 else np.nan,
                     "gap_next": onsets[order + 1] - onset if order + 1 < len(onsets) else np.nan,
                     "arousal": np.nan if lab is None else lab.rating_arousal,
                     "valence": np.nan if lab is None else lab.rating_valence,
                     "keep_eeg": keep_eeg, "keep_hr": keep_hr, "reason": reason})
    return pd.DataFrame(rows, columns=COLUMNS)


# ====================================================================================================
# locate
# ====================================================================================================
DOC_LOCATE = """Where the recordings of a session are.

The models were trained on data_dir/PREPROCESSED/<pid>/. The participants held out by the organisers are
in neither PREPROCESSED nor CURATED of the public dataset (checked on 24 November 2026), so their files
may sit elsewhere at evaluation time. The folder of a session is the first that holds
<pid>_day-<day>_metadata.json among: PREPROCESSED/<pid>, CURATED/<pid>, <pid>, then any folder below
data_dir. A session found nowhere keeps PREPROCESSED/<pid>, so the error names the usual path.

The search below data_dir walks the folder tree once and keeps every metadata file it saw: on the
platform the data are a mounted store where one walk takes one to two minutes, and a walk per missing
session made the run of 24 November stop before writing its predictions.
"""


SOURCES = ("PREPROCESSED", "CURATED")
SUFFIX = "_metadata.json"
_found: dict[tuple[str, str, int], Path] = {}
_index: dict[str, dict[str, Path]] = {}


def _metadata_index(data_dir: Path) -> dict[str, Path]:
    """Every <name>_metadata.json below data_dir, name -> folder (the first in sorted order), walked once."""
    key = str(data_dir)
    if key not in _index:
        found: dict[str, Path] = {}
        for root, dirs, files in os.walk(data_dir):
            dirs.sort()
            for f in sorted(files):
                if f.endswith(SUFFIX):
                    found.setdefault(f, Path(root))
        _index[key] = found
    return _index[key]


def session_folder(data_dir: Path, pid: str, day: int) -> Path:
    """The folder holding the metadata (and recordings) of one session."""
    data_dir = Path(data_dir)
    key = (str(data_dir), pid, int(day))
    if key in _found:
        return _found[key]
    name = f"{pid}_day-{day}{SUFFIX}"
    for folder in [data_dir / s / pid for s in SOURCES] + [data_dir / pid]:
        if (folder / name).is_file():
            _found[key] = folder
            return folder
    hit = _metadata_index(data_dir).get(name)
    if hit is not None:
        _found[key] = hit
        return hit
    return data_dir / SOURCES[0] / pid


def source_of(data_dir: Path, pid: str, day: int) -> str:
    """The folder of the session relative to data_dir, without the participant (for the log)."""
    folder = session_folder(data_dir, pid, day)
    rel = folder.relative_to(Path(data_dir))
    parts = rel.parts[:-1] if rel.parts and rel.parts[-1] == pid else rel.parts
    return "/".join(parts) or "."
