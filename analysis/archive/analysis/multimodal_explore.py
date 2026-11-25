"""Multimodal exploration of ONE exploration session (track 2): which channels exist, and how
pupil size, skin conductance, respiration and heart rate respond around the videos.

Use ONLY participants from the "exploration" list of analysis/config/split_v1.json.

    python analysis/archive/analysis/multimodal_explore.py --data data --pid P067 --day 1

Outputs: the channel list (terminal) and out/explore_multimodal/<pid>_day-<day>.png
"""
import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "docs" / "starter_kit" / "starting_notebooks"))
from bdf_loader import load_bdf  # noqa: E402
from extraction.signals import r_peaks, accepted_rr  # noqa: E402
from extraction.trials import trial_table  # noqa: E402

FS = 1000                      # load_bdf master timeline (Hz)
WIN = (-5.0, 20.0)             # seconds around video onset
PATTERNS = {                   # the first channel whose name or modality matches is used
    "pupil": r"pupil",
    "skin conductance": r"gsr|eda|skin|conduct",
    "respiration": r"resp|breath",
    "ecg": r"ecg",
}


def check_exploration(pid: str) -> None:
    """Refuse any participant outside the exploration set."""
    split = json.loads((ROOT / "analysis" / "config" / "split_v1.json").read_text())
    if pid not in split["exploration"]:
        raise SystemExit(f"{pid} is not in the exploration set: it must not be inspected.")


def pick_channels(channels: pd.DataFrame) -> dict:
    """Map each signal of PATTERNS to the label of the first matching channel."""
    text = channels.astype(str).agg(" ".join, axis=1).str.lower()
    found = {}
    for name, pat in PATTERNS.items():
        hits = channels.index[text.str.contains(pat, regex=True)]
        if len(hits):
            found[name] = channels.loc[hits[0], "bdf_label"]
    return found


def hr_trace(ecg: np.ndarray) -> np.ndarray:
    """Instantaneous heart rate (bpm), interpolated onto the FS Hz grid."""
    end, rr = accepted_rr(r_peaks(ecg, FS))
    out = np.full(len(ecg), np.nan)
    if len(rr) > 2:
        out = np.interp(np.arange(len(ecg)) / FS, end, 60.0 / rr)
    return out


def epochs(x: np.ndarray, onsets: np.ndarray) -> np.ndarray:
    """Trials x time, baseline (-1..0 s) subtracted; NaN when the window leaves the signal."""
    a, b = int(WIN[0] * FS), int(WIN[1] * FS)
    out = np.full((len(onsets), b - a), np.nan)
    for i, t in enumerate(onsets):
        c = int(round(t * FS))
        if c + a >= 0 and c + b <= len(x):
            seg = x[c + a:c + b]
            out[i] = seg - np.nanmean(seg[-a - FS:-a])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--pid", default="P067")
    ap.add_argument("--day", type=int, default=1)
    a = ap.parse_args()
    check_exploration(a.pid)

    folder = a.data / "PREPROCESSED" / a.pid
    bdf = folder / f"{a.pid}_day-{a.day}_task-emotion-video_multimodal.bdf"
    meta = json.loads((folder / f"{a.pid}_day-{a.day}_metadata.json").read_text(encoding="utf-8"))
    labels = pd.read_csv(a.data / "labels_train.csv", na_values=["TESTSUBJECT"])

    print(f"Reading {bdf.name} (may take a minute)...")
    with contextlib.redirect_stdout(io.StringIO()):
        _, df, channels = load_bdf(bdf)
    pd.set_option("display.width", 200, "display.max_rows", 200)
    print("\n=== Non-EEG channels ===")
    print(channels[channels.mne_type != "eeg"].to_string())
    print(f"\n{(channels.mne_type == 'eeg').sum()} EEG channels; columns: {list(channels.columns)}")

    found = pick_channels(channels[channels.mne_type != "eeg"])
    print("\n=== Selected channels ===")
    for k, v in found.items():
        print(f"  {k:18s} -> {v}")
    missing = set(PATTERNS) - set(found)
    if missing:
        print(f"  not found: {sorted(missing)} -> check the list above")

    trials = trial_table(meta, labels)
    trials = trials[trials.keep_hr]
    print(f"\n{len(trials)} usable trials; arousal: "
          f"{trials.arousal.describe()[['min', 'mean', 'max']].round(2).to_dict()}")

    traces = {k: df[v].to_numpy(float) for k, v in found.items() if k != "ecg"}
    if "ecg" in found:
        traces["heart rate (bpm)"] = hr_trace(df[found["ecg"]].to_numpy(float))
    for k, x in traces.items():
        s = pd.Series(x)
        print(f"  {k:18s} NaN: {s.isna().mean():5.1%}   median: {s.median():.4g}")
        traces[k] = s.interpolate(limit_direction="both").to_numpy()   # blinks, gaps

    high = trials.arousal >= trials.arousal.median()
    t = np.arange(int(WIN[0] * FS), int(WIN[1] * FS)) / FS
    fig, axes = plt.subplots(len(traces), 1, figsize=(8, 2.4 * len(traces)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (k, x) in zip(axes, traces.items()):
        ep = epochs(x, trials.onset.to_numpy())
        for mask, lab, col in ((high, "high arousal", "#c0392b"), (~high, "low arousal", "#2c7fb8")):
            ax.plot(t, np.nanmean(ep[mask.to_numpy()], axis=0), color=col,
                    label=f"{lab} (n={int(mask.sum())})")
        ax.axvspan(0, 10, color="0.92", zorder=0)
        ax.axvline(0, color="0.5", lw=0.8)
        ax.set_ylabel(k, fontsize=8)
    axes[0].legend(fontsize=8)
    axes[-1].set_xlabel("time from video onset (s); grey area = video")
    fig.suptitle(f"{a.pid} day {a.day}: mean response (baseline -1..0 s)")
    fig.tight_layout()
    out = ROOT / "out" / "explore_multimodal" / f"{a.pid}_day-{a.day}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"\nFigure: {out}")


if __name__ == "__main__":
    main()
