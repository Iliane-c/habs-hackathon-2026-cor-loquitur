"""Repeated viewings: how often did a participant see the same clip more than once?

A second viewing of the same clip is expected to elicit a weaker response (habituation), so
trials that are repeats should be checked before reading H1 and H3. This script only reads
labels_train.csv and the frozen split: it writes, per trial, the rank of the viewing of that clip
by that participant, and aggregate counts per subset. The per-trial file joins on
participant_id, day, start_marker (= marker in the session tables), video.

Viewings are ordered by day, then by video_presentation_order when it is recorded, then by
start_marker. Within a day without a recorded order the rank is a best guess, and such trials are
flagged (order_known = False); the session tables, which hold onsets, give the exact order.

    python analysis/archive/analysis/repeats.py --data data --split analysis/config/split_v1.json --out out/repeats
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
KEYS = ["participant_id", "day", "start_marker", "video"]


def viewing_ranks(labels: pd.DataFrame) -> pd.DataFrame:
    """One row per trial with the rank of this viewing of the clip by this participant."""
    d = labels[KEYS + ["video_presentation_order"]].copy()
    d["_order"] = d.video_presentation_order.fillna(d.start_marker)
    d = d.sort_values(["participant_id", "day", "_order", "start_marker"], kind="stable")
    d["view_rank"] = d.groupby(["participant_id", "video"]).cumcount() + 1
    d["n_views"] = d.groupby(["participant_id", "video"]).video.transform("size")
    d["is_repeat"] = d.view_rank > 1
    same_day = d.groupby(["participant_id", "video", "day"]).video.transform("size") > 1
    d["order_known"] = ~(same_day & d.video_presentation_order.isna())
    return d.drop(columns="_order").reset_index(drop=True)


def _within_one_day(r: pd.DataFrame) -> int:
    """Participant-clip pairs viewed more than once, all viewings on the same day."""
    g = r[r.n_views > 1].groupby(["participant_id", "video"]).day.nunique()
    return int((g == 1).sum())


def summarise(ranks: pd.DataFrame, split: dict) -> dict:
    """Counts of repeated viewings per subset of the split."""
    out = {}
    for subset in ("exploration", "confirmation"):
        r = ranks[ranks.participant_id.isin(set(split.get(subset, [])))]
        if r.empty:
            continue
        repeats = r[r.is_repeat]
        out[subset] = {
            "n_trials": int(len(r)), "n_repeat_trials": int(len(repeats)),
            "share_repeat": float(r.is_repeat.mean()),
            "n_participants_with_repeats": int(repeats.participant_id.nunique()),
            "n_participants": int(r.participant_id.nunique()),
            "clips_repeated_within_one_day": int(_within_one_day(r)),
            "max_views_of_one_clip": int(r.n_views.max()),
            "trials_with_uncertain_order": int((~r.order_known).sum()),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--split", type=Path, default=ROOT / "analysis" / "config" / "split_v1.json")
    ap.add_argument("--out", type=Path, default=ROOT / "out" / "repeats")
    a = ap.parse_args()
    labels = pd.read_csv(a.data / "labels_train.csv", na_values=["TESTSUBJECT"])
    ranks = viewing_ranks(labels)
    summary = summarise(ranks, json.loads(a.split.read_text(encoding="utf-8")))
    a.out.mkdir(parents=True, exist_ok=True)
    ranks.to_csv(a.out / "viewing_ranks.csv", index=False)
    (a.out / "repeats.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    print(f"\nper-trial ranks -> {a.out / 'viewing_ranks.csv'}")


if __name__ == "__main__":
    main()
