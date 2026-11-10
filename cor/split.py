"""Exploration/confirmation participant split.

Roughly `frac` of the participants of each cohort go to exploration (where all
tuning happens); the rest are confirmation and stay untouched until the freeze.
"""
import argparse
import json
import re
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

# The 8 participants of the 9 November pilot: already inspected with their
# notes, so always placed in exploration. They count in their cohort's quota.
PILOT = ("P067", "P119", "P207", "P221", "P319", "P337", "P340", "P448")

_PATTERN = re.compile(r"^PREPROCESSED/[^/]+/(?P<pid>[^/_]+)_day-(?P<day>\d+)_task-(?P<task>[a-z-]+)_")
REPO = "HABSteam/multimodal-eeg-emotion"


def sessions_on_hub(paths: Iterable[str]) -> pd.DataFrame:
    """Sessions with both an emotion-video and a resting-state file on the same day."""
    tasks: dict[tuple[str, int], set[str]] = {}
    for path in paths:
        m = _PATTERN.match(path)
        if m:
            tasks.setdefault((m["pid"], int(m["day"])), set()).add(m["task"])
    keep = sorted(k for k, t in tasks.items() if {"emotion-video", "resting-state"} <= t)
    return pd.DataFrame(keep, columns=["participant_id", "day"])


def make_split(labels: pd.DataFrame, sessions: pd.DataFrame, frac: float = 0.2,
               seed: int = 0, force_exploration: Sequence[str] = PILOT) -> dict:
    """Split eligible participants per cohort.

    Eligible: at least one non-empty `rating_arousal` and at least one session.
    Forced participants enter exploration first, then a seeded draw over the
    sorted remainder completes the quota of `round(frac * n)` per cohort.
    """
    rated = labels.dropna(subset=["rating_arousal"])
    cohort_of = rated.groupby("participant_id")["cohort"].first()
    eligible = cohort_of[cohort_of.index.isin(sessions["participant_id"])]
    rng = np.random.default_rng(seed)
    exploration: list[str] = []
    for _, members in eligible.groupby(eligible):
        ids = sorted(members.index)
        forced = [p for p in ids if p in set(force_exploration)]
        rest = [p for p in ids if p not in forced]
        extra = max(round(frac * len(ids)) - len(forced), 0)
        drawn = rng.choice(len(rest), size=extra, replace=False) if extra else []
        exploration += forced + [rest[i] for i in drawn]
    exploration = sorted(exploration)
    confirmation = sorted(set(eligible.index) - set(exploration))
    kept = sessions[sessions["participant_id"].isin(eligible.index)]
    days = {p: sorted(int(d) for d in g["day"]) for p, g in kept.groupby("participant_id")}
    return {"exploration": exploration, "confirmation": confirmation, "sessions": days}


def main(argv: list[str] | None = None) -> None:
    """List the Hub files, build the split and write it as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    from huggingface_hub import HfApi  # not a pinned dependency: imported only here

    paths = HfApi().list_repo_files(REPO, repo_type="dataset")
    labels = pd.read_csv(args.labels, na_values=["TESTSUBJECT"])
    split = make_split(labels, sessions_on_hub(paths))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(split, indent=1))


if __name__ == "__main__":
    main()
