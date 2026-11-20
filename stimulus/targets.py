"""What each clip makes people feel, measured on a chosen group of raters only.

The clip mean of videos.csv (`mean_arousal`) is computed over everybody, so using it as a target
would leak the evaluation raters into training. Here the clip target is recomputed from a given
set of participants, and the exploration and confirmation raters are kept apart.

Viewers are not random: each participant's clips were chosen from their own theme-emotion
associations, so a clip's viewers share a disposition. Centring each person's ratings on their own
mean (`center_ratings`) removes how generously each viewer uses the scale before averaging.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def clip_targets(labels: pd.DataFrame, participants, rating: str = "rating_arousal",
                 center: bool = True, min_raters: int = 1) -> pd.DataFrame:
    """Per clip: mean rating over the given participants, with its sd and counts.

    A person who saw a clip several times counts once (their trials are averaged first), so the
    mean is over people, not trials; centring also uses these per-clip values, so a repeated clip
    does not weigh more in a person's mean. Clips rated by fewer than `min_raters` people are dropped.
    """
    d = labels[labels.participant_id.isin(set(participants)) & labels[rating].notna()]
    d = d[["participant_id", "video", rating]]
    per_person = d.groupby(["participant_id", "video"])[rating].mean()
    if center:
        per_person = per_person - per_person.groupby(level="participant_id").transform("mean")
    out = per_person.groupby(level="video").agg(target="mean", target_sd="std", n_raters="size")
    out["n_trials"] = d.groupby("video").size()
    return out[out.n_raters >= min_raters]


def rater_agreement(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """How well one group's clip means predict another group's: the human benchmark.

    Pearson and Spearman correlations of the two `target` columns over their shared clips. A model
    trained on group a and scored on group b is bounded, in practice, by this agreement.
    """
    shared = a.join(b, lsuffix="_a", rsuffix="_b", how="inner")
    x, y = shared.target_a.to_numpy(), shared.target_b.to_numpy()
    return {"n_clips": int(len(shared)), "pearson": float(np.corrcoef(x, y)[0, 1]),
            "spearman": float(pd.Series(x).corr(pd.Series(y), method="spearman"))}
