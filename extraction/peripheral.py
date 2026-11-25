"""Peripheral signals per trial: respiration, skin conductance (EDA) and pupil diameter.

Exploratory only: written to a separate file per session, never into the confirmatory tables.
Windows are relative to video onset: pre [-5,0), video [0,10), late [10,20) s.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyedflib
from scipy.signal import butter, find_peaks, sosfiltfilt

from extraction.trials import trial_table

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs" / "starter_kit" / "starting_notebooks"))
from bdf_loader import uV_to_uS  # noqa: E402

WINDOWS = {"pre": (-5, 0), "video": (0, 10), "late": (10, 20)}
SCR_WINDOW = (1, 5)          # skin conductance response search window (s)
DIL_WINDOW = (2, 6)          # pupil dilation window, compared with "pre" (s)
RESP_BAND = (0.1, 1.0)       # breathing band (Hz)
BREATH_MIN_S = 1.5           # shortest accepted breath
BREATH_PROMINENCE = 0.3      # peak prominence, as a fraction of the session's band-passed IQR
EDA_LOWPASS = 1.0            # Hz
PUPIL_RANGE = (1.5, 9.0)     # plausible pupil diameter (mm)
PUPIL_MAD_N = 16             # speed threshold: median + 16 MAD
PUPIL_WIDEN_S = 0.1          # invalid runs also invalidate their 100 ms neighbourhood
PUPIL_SPEED_RUN = 4          # speed flags are widened only in runs of at least this many samples
PUPIL_NAMES = ("pupildiameter_left", "pupildiameter_right")
GAZE_NAMES = ("gaze_x", "gaze_y")


def _indices(spec: dict) -> list[int]:
    if "channel_ranges" in spec:
        a, b = spec["channel_ranges"]
        return list(range(int(a), int(b) + 1))       # last index is inclusive
    return spec.get("channel_indices", [])


def read_peripheral(bdf: Path) -> dict:
    """Respiration, GSR (uS) and mean pupil diameter on the 1 kHz master timeline of `load_bdf`.

    Only these channels are read. Pupil values sit at the gaze rows `load_bdf` computes
    (effective rate, OnsetSeconds, TotalSamples trim) and are NaN elsewhere; the mean of both
    eyes skips a missing eye. A channel that is absent (or, for gaze, has no record map) is
    all-NaN and named in `missing`. `gaze_rows` holds the master-timeline rows of the gaze
    samples and `gaze_fs` their effective rate (NaN without gaze); `gaze_xy` the gaze position
    (2 x gaze rows) when the file has gaze_x and gaze_y, else None.
    """
    bdf = Path(bdf)
    map_path = bdf.with_suffix(".record_map")
    record_map = json.loads(map_path.read_text(encoding="utf-8")) if map_path.is_file() else {}
    groups = [spec for stream in record_map.get("stream_map", {}).values() for spec in stream.values()]

    def group(rtype: str) -> list[dict]:
        return [g for g in groups if g.get("correction", {}).get("RecordType", "").lower() == rtype]

    with pyedflib.EdfReader(str(bdf)) as r:
        labels = r.getSignalLabels()
        rates = [r.getSampleFrequency(i) for i in range(len(labels))]
        counts = r.getNSamples()
        sfreq = float(max(rates))
        n = int(max(counts))
        total = record_map.get("TotalSamples")
        if isinstance(total, int) and total > 0:
            n = min(n, total)

        def channel(rtype: str, label: str) -> np.ndarray | None:
            specs = group(rtype)
            idx = _indices(specs[0])[0] if specs else (labels.index(label) if not record_map and label in labels else None)
            if idx is None or not np.isclose(rates[idx], sfreq):
                return None
            x = np.full(n, np.nan)
            m = min(n, int(counts[idx]))
            x[:m] = r.readSignal(idx, 0, m)
            return x

        sig = {"fs": sfreq, "n": n, "missing": [], "resp": channel("respiration", "Resp")}
        gsr = channel("gsr", "GSR")
        sig["gsr_uS"] = None if gsr is None else uV_to_uS(gsr)

        sig["pupil"], sig["gaze_rows"], sig["gaze_fs"], sig["gaze_xy"] = None, np.empty(0, int), np.nan, None
        gaze = group("oculometry")
        if gaze:
            corr = gaze[0]["correction"]
            idx = dict(zip([c.get("name") for c in corr.get("Channels", [])], _indices(gaze[0])))
            eyes = [idx[name] for name in PUPIL_NAMES if name in idx]
            if eyes:
                rate = float(corr.get("EffectiveSamplingFrequency", corr.get("SamplingFrequency", 0)))
                onset = float(corr.get("OnsetSeconds", 0.0))
                native = round(n * rate / sfreq)              # same arithmetic as load_bdf
                onset_idx = min(max(round(onset * sfreq), 0), n - 1)
                filler = round(onset * rate)
                if not (0 < native < n and filler < native):
                    raise ValueError(f"Unexpected gaze sample count or onset in {map_path.name}.")
                rows = np.round(np.linspace(onset_idx, n - 1, native - filler)).astype(int)
                total_v, count = np.zeros(rows.size), np.zeros(rows.size)
                for i in eyes:
                    packed = np.full(native, np.nan)
                    m = min(native, int(counts[i]))
                    packed[:m] = r.readSignal(i, 0, m)
                    v = packed[filler:]
                    ok = np.isfinite(v)
                    total_v[ok] += v[ok]
                    count[ok] += 1
                pupil = np.full(n, np.nan)
                with np.errstate(invalid="ignore"):
                    pupil[rows] = total_v / count             # 0/0 -> NaN when both eyes are missing
                sig["pupil"], sig["gaze_rows"], sig["gaze_fs"] = pupil, rows, rate
                if all(name in idx for name in GAZE_NAMES):   # gaze position, one value per gaze row
                    xy = np.full((2, rows.size), np.nan)
                    for k, name in enumerate(GAZE_NAMES):
                        packed = np.full(native, np.nan)
                        m = min(native, int(counts[idx[name]]))
                        packed[:m] = r.readSignal(idx[name], 0, m)
                        xy[k] = packed[filler:]
                    sig["gaze_xy"] = xy

    for key in ("resp", "gsr_uS", "pupil"):
        if sig[key] is None:
            sig[key] = np.full(n, np.nan)
            sig["missing"].append(key)
    return sig


def _runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start and stop (exclusive) indices of the runs of True in mask."""
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def pupil_valid(t: np.ndarray, p: np.ndarray) -> np.ndarray:
    """True for usable pupil samples (times t in s, diameters p in mm).

    Invalid: NaN, outside PUPIL_RANGE, or a dilation speed (largest of the backward and forward
    slopes) above median + 16 MAD (no speed test when the MAD is 0). Samples within 100 ms of a
    NaN or out-of-range sample, or of a run of at least 4 speed flags, are invalid too; shorter
    speed runs (one spike flags itself and its two neighbours) are masked without widening.
    """
    t, p = np.asarray(t, float), np.asarray(p, float).copy()
    p[(p < PUPIL_RANGE[0]) | (p > PUPIL_RANGE[1])] = np.nan
    hard = ~np.isfinite(p)
    fast = np.zeros(p.size, bool)
    if p.size > 2:
        slope = np.abs(np.diff(p) / np.diff(t))
        speed = np.fmax(np.r_[np.nan, slope], np.r_[slope, np.nan])   # NaN only if both are NaN
        finite = np.isfinite(speed)
        if finite.any():
            med = np.median(speed[finite])
            mad = np.median(np.abs(speed[finite] - med))
            if mad > 0:
                fast = finite & (speed > med + PUPIL_MAD_N * mad)
    seed = hard.copy()
    for a, b in zip(*_runs(fast)):
        if b - a >= PUPIL_SPEED_RUN:
            seed[a:b] = True
    tb = t[seed]
    if tb.size == 0:
        return ~(hard | fast)
    k = np.clip(np.searchsorted(tb, t), 1, tb.size)
    near = np.minimum(np.abs(t - tb[k - 1]), np.abs(tb[np.minimum(k, tb.size - 1)] - t))
    return (near > PUPIL_WIDEN_S + 1e-9) & ~(hard | fast)


def _filtered(x: np.ndarray, sos) -> np.ndarray:
    """Zero-phase filter; samples that were NaN stay NaN."""
    ok = np.isfinite(x)
    y = sosfiltfilt(sos, np.where(ok, x, 0.0)) if ok.any() else np.full(x.size, np.nan)
    y[~ok] = np.nan
    return y


def peripheral_trials(sig: dict, trials: pd.DataFrame) -> pd.DataFrame:
    """One row per trial (order and `marker` of `trials`): respiration, EDA and pupil measures.

    `resp_rate_<w>` is 60 / mean breath interval, over the intervals between consecutive peaks
    (whole session) whose midpoint lies in the window. A measure whose window does not fit in
    the recording, or holds NaN signal, is NaN.
    """
    fs, n = float(sig["fs"]), int(sig["n"])
    resp = _filtered(np.asarray(sig["resp"], float), butter(2, RESP_BAND, "bandpass", fs=fs, output="sos"))
    finite = resp[np.isfinite(resp)]
    iqr = np.subtract(*np.percentile(finite, [75, 25])) if finite.size else 0.0
    peaks, _ = find_peaks(np.nan_to_num(resp), distance=int(BREATH_MIN_S * fs),
                          prominence=BREATH_PROMINENCE * iqr if iqr > 0 else None)
    trough = np.array([resp[a:b].min() for a, b in zip(peaks[:-1], peaks[1:])])   # after each peak
    interval = np.diff(peaks) / fs                       # breath intervals over the whole session
    midpoint = (peaks[:-1] + peaks[1:]) / 2
    gsr_raw = np.asarray(sig["gsr_uS"], float)
    gsr = _filtered(gsr_raw, butter(2, EDA_LOWPASS, "lowpass", fs=fs, output="sos"))
    rows = np.asarray(sig.get("gaze_rows", np.empty(0, int)), int)
    gaze_fs = float(sig.get("gaze_fs", np.nan))
    pupil = np.asarray(sig["pupil"], float)[rows]
    pupil = np.where(pupil_valid(rows / fs, pupil), pupil, np.nan)

    def span(onset, w):
        a, b = round((onset + w[0]) * fs), round((onset + w[1]) * fs)
        return (a, b) if 0 <= a < b <= n else None

    def pupil_mean(s):
        if s is None or rows.size == 0:
            return np.nan
        v = pupil[np.searchsorted(rows, s[0]):np.searchsorted(rows, s[1])]
        return float(np.nanmean(v)) if np.isfinite(v).any() else np.nan

    out = []
    for onset in trials.onset.to_numpy(float):
        rec = {}
        for w, win in WINDOWS.items():
            s = span(onset, win)
            seg = resp[s[0]:s[1]] if s else None
            rate = amp = insp = np.nan
            if s and np.isfinite(seg).all():
                j = (midpoint >= s[0]) & (midpoint < s[1])          # intervals centred in the window
                if j.any():
                    rate = 60 / np.mean(interval[j])
                k = np.flatnonzero((peaks >= s[0]) & (peaks < s[1]))
                k = k[k < trough.size]
                if k.size:
                    amp = float(np.median(resp[peaks[k]] - trough[k]))
                insp = float(np.mean(np.diff(seg) > 0))
            rec[f"resp_rate_{w}"], rec[f"resp_amp_{w}"], rec[f"resp_insp_{w}"] = rate, amp, insp
            rec[f"eda_tonic_{w}"] = float(np.mean(gsr[s[0]:s[1]])) if s else np.nan
            rec[f"pupil_{w}"] = pupil_mean(s)
            rec[f"pupil_valid_{w}"] = np.nan
            if s and gaze_fs > 0:                   # valid samples over the expected gaze count
                i0, i1 = np.searchsorted(rows, s[0]), np.searchsorted(rows, s[1])
                expected = (s[1] - s[0]) / fs * gaze_fs
                rec[f"pupil_valid_{w}"] = min(float(np.isfinite(pupil[i0:i1]).sum()) / expected, 1.0)
        s = span(onset, SCR_WINDOW)
        rec["eda_scr"] = max(float(gsr[s[0]:s[1]].max() - gsr[s[0] - round(SCR_WINDOW[0] * fs)]), 0.0) \
            if s and np.isfinite(gsr[s[0] - round(SCR_WINDOW[0] * fs):s[1]]).all() else np.nan
        a, b = max(round((onset - 5) * fs), 0), min(round((onset + 20) * fs), n)
        seg = gsr_raw[a:b]
        rec["eda_ok"] = bool(seg.size > 0 and np.isfinite(seg).all() and np.ptp(seg) > 0)
        rec["pupil_dil"] = pupil_mean(span(onset, DIL_WINDOW)) - rec["pupil_pre"]
        out.append(rec)
    res = pd.DataFrame(out, index=trials.index)
    res.insert(0, "marker", trials.marker.to_numpy())
    return res.reset_index(drop=True)


def peripheral_session(data_dir: Path, pid: str, day: int, labels: pd.DataFrame) -> pd.DataFrame:
    """Peripheral measures of every emotion-video trial of one session, with its identifiers."""
    from extraction.locate import session_folder
    folder = session_folder(Path(data_dir), pid, day)
    meta = json.loads((folder / f"{pid}_day-{day}_metadata.json").read_text(encoding="utf-8"))
    trials = trial_table(meta, labels)
    sig = read_peripheral(folder / f"{pid}_day-{day}_task-emotion-video_multimodal.bdf")
    res = peripheral_trials(sig, trials)
    res.insert(0, "participant_id", pid)
    res.insert(1, "day", day)
    res.insert(3, "onset", trials.onset.to_numpy())
    return res
