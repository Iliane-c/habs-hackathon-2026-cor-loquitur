"""How much of the rated arousal can any model predict? EXPLORATORY and descriptive, choices written
before the run (23 November); no delivery rule.

    python analysis/readout/ceiling.py --sessions out/confirmation --split analysis/config/split_v1.json
        --fusion out/confirmation/pretrain_seeds_gpu --body out/confirmation/pretrain_seeds_combined_emb
        --out out/confirmation/ceiling.json

Reliability. Ratings of arousal are centred within the participant (confirmation participants, every
rated video). Videos come in themes of about three sibling videos (`video_theme`); for each participant,
every pair of different videos of the same theme gives one pair of centred ratings, marked same day or
different days. The Pearson correlation over all pairs (95 % interval by bootstrap of the participants)
bounds the reliability of a rating: sibling videos are not the same video, so it is an estimate of the
reliable part shared within a theme. The gap between same day and different days measures the state
of the day.

Ceiling. With rating = reliable part + noise and reliability r, the balanced accuracy (ratings split at
each participant's median, as the task) of a perfect predictor of the reliable part is simulated
(gaussian, CEILING_TRIALS trials per participant, n_sim participants), for r = the different-days
correlation and its interval bounds.

Shares. On the same centred ratings: r^2 of the mean centred rating of the video among the other
participants (the video reference; the video is never a model input), and r^2 of the out-of-fold
probability of `position` (analysis/representation/stack.py, seeds 1 to 5), centred within the participant.

The output holds no value of a single participant or session.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CEILING_TRIALS = 30


def _centred(labels: pd.DataFrame) -> pd.DataFrame:
    d = labels.assign(rating_arousal=pd.to_numeric(labels.rating_arousal, errors="coerce")).dropna(subset=["rating_arousal"]).copy()
    d["c"] = d.rating_arousal - d.groupby("participant_id").rating_arousal.transform("mean")
    return d


def sibling_pairs(labels: pd.DataFrame) -> pd.DataFrame:
    """One row per pair of different videos of a theme rated by one participant: participant, a, b
    (centred ratings), same_day."""
    rows = []
    for (pid, _), g in _centred(labels).groupby(["participant_id", "video_theme"]):
        g = g.drop_duplicates("video")
        for (_, x), (_, y) in itertools.combinations(g.iterrows(), 2):
            rows.append({"participant": pid, "a": x.c, "b": y.c, "same_day": bool(x.day == y.day)})
    return pd.DataFrame(rows, columns=["participant", "a", "b", "same_day"])


def _boot_r(d: pd.DataFrame, n_boot: int, rng) -> dict:
    ids = d.participant.unique()
    groups = {p: g for p, g in d.groupby("participant")}
    boot = []
    for _ in range(n_boot):
        s = pd.concat([groups[p] for p in rng.choice(ids, len(ids))])
        boot.append(np.corrcoef(s.a, s.b)[0, 1])
    return {"r": float(np.corrcoef(d.a, d.b)[0, 1]), "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "n_pairs": int(len(d)), "n_participants": int(len(ids))}


def reliability(pairs: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    """Pearson correlation of sibling pairs, same day and different days, bootstrap of the participants."""
    rng = np.random.default_rng(seed)
    return {"same_day": _boot_r(pairs[pairs.same_day], n_boot, rng),
            "other_day": _boot_r(pairs[~pairs.same_day], n_boot, rng)}


def ceiling_accuracy(rel: float, n_sim: int = 200, seed: int = 0) -> float:
    """Balanced accuracy of a perfect predictor of the reliable part when rating = reliable + noise."""
    rng = np.random.default_rng(seed)
    rel = float(np.clip(rel, 0, 1))
    acc = []
    for _ in range(n_sim):
        true = rng.standard_normal(CEILING_TRIALS)
        rating = np.sqrt(rel) * true + np.sqrt(1 - rel) * rng.standard_normal(CEILING_TRIALS)
        y, guess = rating > np.median(rating), true > np.median(true)
        acc.append(((guess & y).sum() / y.sum() + (~guess & ~y).sum() / (~y).sum()) / 2)
    return float(np.mean(acc))


def video_share(labels: pd.DataFrame) -> float:
    """r^2 of the centred rating and the mean centred rating of the video among the other participants."""
    d = _centred(labels)
    s, n = d.groupby("video").c.transform("sum"), d.groupby("video").c.transform("count")
    ok = n > 1
    other = (s - d.c)[ok] / (n - 1)[ok]
    return float(np.corrcoef(d.c[ok], other)[0, 1] ** 2)


def balanced_by_participant(y: np.ndarray, p: np.ndarray, who: np.ndarray) -> float:
    """Mean over participants of the balanced accuracy of p > 0.5 against y."""
    acc = []
    for w in np.unique(who):
        m = who == w
        t, g = y[m] > 0.5, p[m] > 0.5
        if t.any() and (~t).any():
            acc.append(((g & t).sum() / t.sum() + (~g & ~t).sum() / (~t).sum()) / 2)
    return float(np.mean(acc))


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sessions", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--fusion", required=True)
    p.add_argument("--body", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--extra", default=str(ROOT / "out" / "exploration_v2"))
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    p.add_argument("--labels", default=str(ROOT / "data" / "labels_train.csv"))
    p.add_argument("--proba", default=str(ROOT / "out" / "confirmation" / "readability.proba.npy"),
                   help="cached out-of-fold probabilities of `position` (analysis/readout/readability.py)")
    a = p.parse_args(argv)
    conf = set(json.loads(Path(a.split).read_text(encoding="utf-8"))["confirmation"])
    labels = pd.read_csv(a.labels)
    labels = labels[labels.participant_id.isin(conf)]
    rel = reliability(sibling_pairs(labels))
    r, lo, hi = rel["other_day"]["r"], *rel["other_day"]["ci"]
    sys.path.insert(0, str(ROOT / "analysis"))
    import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
    import stack
    trials, sessions, _ = stack.load_sessions(a.sessions, a.extra, a.split, a.participants)
    y, who, hand = stack.scored_measures(trials, sessions)
    fusion, body = stack.load(a.fusion), stack.load(a.body)
    first = next(iter(fusion.values()))
    keep = {}
    if Path(a.proba).exists():
        prob = pd.Series(np.load(a.proba))
    else:
        stack.summarise(fusion, body, hand["measures"], keep=keep, session=stack.sessions_of(trials, sessions),
                        weigh_trials=True, position=stack.position_of(trials, sessions))
        prob = pd.Series(keep["proba"]["position"])
    assert len(prob) == len(who)
    rating = pd.Series(np.asarray(first["rating"], float))
    g = pd.Series(who)
    body_r = np.corrcoef(rating - rating.groupby(g).transform("mean"), prob - prob.groupby(g).transform("mean"))[0, 1]
    results = {"exploratory": True, "reliability": rel,
               "ceiling_balanced_accuracy": {"at_r": ceiling_accuracy(r), "at_ci": [ceiling_accuracy(lo), ceiling_accuracy(hi)]},
               "share_video_r2": video_share(labels), "share_body_r2": float(body_r ** 2),
               "model_balanced_accuracy": balanced_by_participant(y, prob.to_numpy(), who)}
    import confirm
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print("wrote", a.out)
    print("same day", round(rel["same_day"]["r"], 3), [round(v, 3) for v in rel["same_day"]["ci"]],
          "other day", round(r, 3), [round(lo, 3), round(hi, 3)])
    print("ceiling", round(results["ceiling_balanced_accuracy"]["at_r"], 3),
          [round(v, 3) for v in results["ceiling_balanced_accuracy"]["at_ci"]],
          "video r2", round(results["share_video_r2"], 3), "body r2", round(results["share_body_r2"], 3))


if __name__ == "__main__":
    main()
