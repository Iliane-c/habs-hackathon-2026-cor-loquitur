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

# The clip's part of a rating, as each analysis of the project defines it (see `clip_part`):
#   EXPLORATION  Q3 of this module (rule of 18 November 2026): the clip's mean among the exploration
#                raters, who are never scored; a clip seen twice by a rater counts once, averaged.
#   OTHERS       analysis/readout/components.py (rule of 24 November 2026): the clip's mean among the OTHER
#                confirmation participants, the person left out; a clip seen twice counts once, the first.
# Both centre each rater's ratings on that rater's own mean first. Each analysis keeps the definition its
# rule fixed before it ran; analysis/reproduce/two_parts.py measures how closely the two agree.
EXPLORATION = {"raters": "exploration", "leave_out_self": False, "repeats": "mean"}
OTHERS = {"raters": "confirmation", "leave_out_self": True, "repeats": "first"}


def person_centred(labels: pd.DataFrame, raters, rating: str = "rating_arousal",
                   repeats: str = "mean") -> pd.Series:
    """Each rater's rating of each clip, centred on that rater's mean over their clips.

    Index (participant_id, video). Ratings are read as numbers; blanks and text are dropped. A clip a rater
    saw several times counts once: `repeats="mean"` averages the views, `repeats="first"` keeps the first.
    """
    if repeats not in ("mean", "first"):
        raise ValueError(f"repeats must be 'mean' or 'first', got {repeats!r}")
    d = labels.loc[labels.participant_id.isin(set(raters)), ["participant_id", "video", rating]].copy()
    d[rating] = pd.to_numeric(d[rating], errors="coerce")
    d = d.dropna(subset=[rating])
    if repeats == "mean":
        per = d.groupby(["participant_id", "video"])[rating].mean()
    else:
        per = d.drop_duplicates(["participant_id", "video"]).set_index(["participant_id", "video"])[rating]
    return per - per.groupby(level="participant_id").transform("mean")


def clip_part(labels: pd.DataFrame, raters, *, rating: str = "rating_arousal", leave_out_self: bool = False,
              repeats: str = "mean") -> pd.DataFrame:
    """The clip's part of arousal: the mean person-centred rating of each clip among `raters`.

    Without `leave_out_self`: columns video, clip_part. With it: columns participant_id, video, clip_part,
    the mean over the OTHER raters of the clip, so a rater's own rating never enters their clip part;
    a clip with a single rater then has no value and is left out.
    """
    c = person_centred(labels, raters, rating, repeats)
    if not leave_out_self:
        return c.groupby(level="video").mean().rename("clip_part").reset_index()
    tot = c.groupby(level="video").transform("sum")
    n = c.groupby(level="video").transform("count")
    keep = n > 1
    out = (tot[keep] - c[keep]) / (n[keep] - 1)
    return out.rename("clip_part").reset_index()[["participant_id", "video", "clip_part"]]


def clip_targets(labels: pd.DataFrame, participants, rating: str = "rating_arousal",
                 center: bool = True, min_raters: int = 1) -> pd.DataFrame:
    """Per clip: mean rating over the given participants, with its sd and counts.

    A person who saw a clip several times counts once (their trials are averaged first), so the
    mean is over people, not trials; centring also uses these per-clip values, so a repeated clip
    does not weigh more in a person's mean. Clips rated by fewer than `min_raters` people are dropped.
    """
    d = labels[labels.participant_id.isin(set(participants)) & labels[rating].notna()]
    d = d[["participant_id", "video", rating]]
    if center:                                       # the EXPLORATION definition of clip_part
        per_person = person_centred(d, participants, rating, repeats="mean")
    else:
        per_person = d.groupby(["participant_id", "video"])[rating].mean()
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
