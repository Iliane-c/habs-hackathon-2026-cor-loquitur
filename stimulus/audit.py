"""How long was each clip actually on screen?

videos.csv gives each file's duration (7 to 490 s, median about 15 s), while the trial windows of
extraction/trials.py assume 10-s videos. This audit reads the session metadata (events and their onsets)
and measures, for every emotion-video event, the time until the next event of any kind, then
compares it with the file duration. It only reads metadata JSON files: no recording is needed.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

DURATION_KEYS = ("duration_s", "duration")


def _clip_key(name) -> str:
    """Comparable clip name: basename, lower case (the container spells Injustice_2.mp4)."""
    return Path(str(name)).name.lower()


def presentation_events(metadata_files: list[Path]) -> pd.DataFrame:
    """One row per emotion-video event: onset, time to the next event, any stored duration."""
    rows = []
    for path in metadata_files:
        meta = json.loads(Path(path).read_text(encoding="utf-8"))
        m = re.match(r"(?P<pid>[^_]+)_day-(?P<day>\d+)", Path(path).name)
        events = sorted(meta.get("events", []), key=lambda e: e.get("onset_s", np.inf))
        onsets = [e.get("onset_s", np.nan) for e in events]
        for i, e in enumerate(events):
            if e.get("trial_type") != "emotion_video":
                continue
            stored = next((e[k] for k in DURATION_KEYS if k in e), np.nan)
            rows.append({"participant_id": m["pid"] if m else "", "day": int(m["day"]) if m else -1,
                         "media_file": e.get("media_file", ""), "clip": _clip_key(e.get("media_file", "")),
                         "onset_s": onsets[i],
                         "to_next_event_s": onsets[i + 1] - onsets[i] if i + 1 < len(onsets) else np.nan,
                         "stored_duration_s": stored})
    return pd.DataFrame(rows)


def compare_with_files(events: pd.DataFrame, videos: pd.DataFrame) -> pd.DataFrame:
    """Per clip: file duration against the median on-screen interval found in the metadata."""
    v = videos.assign(clip=videos.video.map(_clip_key))[["clip", "video", "duration_s"]]
    per_clip = events.groupby("clip").agg(n_events=("onset_s", "size"),
                                          to_next_median_s=("to_next_event_s", "median"),
                                          stored_median_s=("stored_duration_s", "median"))
    out = v.merge(per_clip, on="clip", how="inner")
    out["file_minus_interval_s"] = out.duration_s - out.to_next_median_s
    return out.sort_values("duration_s", ascending=False).reset_index(drop=True)


def summary(table: pd.DataFrame, tolerance_s: float = 1.0) -> dict:
    """What was shown: the recorded presentation duration, when the metadata store one, is the
    reference; the time to the next event also includes the rating screen, so it only bounds it."""
    stored = table.stored_median_s
    out = {"n_clips": int(len(table)),
           "median_file_duration_s": float(table.duration_s.median()),
           "median_time_to_next_event_s": float(table.to_next_median_s.median()),
           "min_time_to_next_event_s": float(table.to_next_median_s.min()),
           "stored_duration_available": bool(stored.notna().any())}
    if out["stored_duration_available"]:
        out.update({"stored_durations_s": sorted(float(v) for v in stored.dropna().unique())[:10],
                    "n_clips_longer_than_shown": int((table.duration_s > stored + tolerance_s).sum())})
    return out
