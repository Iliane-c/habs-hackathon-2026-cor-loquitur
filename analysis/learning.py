"""Exploratory: would more participants, or a few rated trials of the person, help to predict rated arousal?

Run after the one-shot confirmatory analysis, on the confirmation set: every number here is
exploratory. The rules below were written before any score was looked at. Target, per-participant
z-scoring of the features, splits and models are those of analysis/decode.py. Nothing is tuned.

1. Learning curve. In every fold of the splits `participants` and `participants_videos`, the model
   is trained on a random subset of 25, 50, 100, 150 training participants, then on all of them
   (sizes that are not below the full training set are skipped). The test trials never change.
   Each size is drawn 10 times; the mean and the range over the draws are reported. A flat curve
   says that the score is limited by the signal, not by the number of participants.

2. Calibration with a few rated trials of the tested person (split `participants`).
   The first k usable trials of the person, in the order they were seen (day, then position), are
   the calibration trials, k = 5, 10, 20. Every method is tested on the same trials: those after
   the first 20. A participant needs 20 + 10 usable trials.
     population  the model trained on the other participants (k = 0)
     adapted     logistic regression on the k trials, penalised towards the population model
                 (squared distance to its coefficients and intercept, weight 1: the strength of
                 scikit-learn's C = 1)
     personal    the same estimator penalised towards zero: the k trials alone
   The calibration labels use only what would be known at that moment: a trial is high when its
   rating is above the median of the k calibration ratings. The test labels stay those of
   decode.py (above the participant's median over all trials). The z-scoring of the features uses
   all the trials of the person and no rating, as in decode.py: at deployment it would have to
   come from a running estimate. Reported: balanced accuracy with a 95 % interval from resampling
   participants, AUC, and the paired gain over `population` with its interval.
   This is a different protocol from "participants left out": the two must not be mixed in a table.

    python analysis/learning.py --sessions out/confirmation --split config/split_v1.json
        --out out/confirmation/learning.json
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import confirm  # noqa: E402
import decode  # noqa: E402
from decode import APERIODIC, K, MODELS, _model, centre, fold_ids, score, splits  # noqa: E402
from multimodal import BODY  # noqa: E402

SIZES = (25, 50, 100, 150)
N_REPEAT = 10
KS = (0, 5, 10, 20)
K_MAX = max(KS)
MIN_TEST = 10
PRIOR = 1.0
SETS = {"heart_eda": decode.SETS["heart_eda"], "body": BODY, "aperiodic": APERIODIC,
        "body_aperiodic": (*BODY, *APERIODIC), "all": decode.SETS["all"]}


def subset(participants: np.ndarray, rows: np.ndarray, n: int | None, rng: np.random.Generator) -> np.ndarray:
    """The rows of `n` participants drawn among those of `rows`; all the rows when n is None or too large."""
    ids = pd.unique(participants[rows])
    if n is None or n >= len(ids):
        return rows
    return rows[np.isin(participants[rows], rng.choice(ids, n, replace=False))]


def _curve_predict(data: pd.DataFrame, features: Sequence[str], scheme: str, n: int | None, model: str,
                   seed: int, draw: int) -> np.ndarray:
    """Out-of-fold probabilities when every fold is trained on `n` of its training participants."""
    y, x = data.y.to_numpy(float), data[list(features)].to_numpy(float)
    who, videos = data.participant_id.to_numpy(), data.video.to_numpy()
    rng = np.random.default_rng([seed, draw])
    out = np.full(len(y), np.nan)
    for train, test in splits(scheme, who, videos, y, seed):
        train = subset(who, train, n, rng)
        if len(np.unique(y[train])) < 2 or np.ptp(x[train], axis=0).max() == 0:
            out[test] = 0.5
            continue
        out[test] = _model(model).fit(x[train], y[train]).predict_proba(x[test])[:, 1]
    return out


def curve(trials: pd.DataFrame, features: Sequence[str], schemes: Sequence[str] = ("participants", "participants_videos"),
          models: Sequence[str] = MODELS, sizes: Sequence[int] = SIZES, n_repeat: int = N_REPEAT,
          n_boot: int = 2000, seed: int = 0) -> dict:
    """Scores against the number of training participants."""
    data = centre(trials.dropna(subset=[*features, "y", "arousal_c", "video"]).reset_index(drop=True), features)
    y, rating, who = data.y.to_numpy(float), data.arousal_c.to_numpy(float), data.participant_id.to_numpy()
    n_train = data.participant_id.nunique() * (K - 1) // K
    out = {"n_participants": int(data.participant_id.nunique()), "n_trials": int(len(data)),
           "n_train_participants": int(n_train)}
    for scheme in schemes:
        out[scheme] = {}
        fold = fold_ids(scheme, who, data.video.to_numpy(), y, seed)
        for model in models:
            rows = {}
            for n in sizes:
                if n >= n_train:
                    continue
                draws = [score(y, _curve_predict(data, features, scheme, n, model, seed, d), who, rating, 1, seed, fold)
                         for d in range(n_repeat)]
                ba = [d["balanced_accuracy"] for d in draws]
                rows[str(n)] = {"balanced_accuracy": float(np.mean(ba)), "range": (float(min(ba)), float(max(ba))),
                                "auc": float(np.mean([d["auc"] for d in draws])),
                                "auc_per_participant": float(np.mean([d["auc_per_participant"]["mean"] for d in draws])),
                                "n_repeat": n_repeat}
            rows["all"] = score(y, _curve_predict(data, features, scheme, None, model, seed, 0), who, rating,
                                n_boot, seed, fold)
            out[scheme][model] = rows
    return out


def labels(arousal: np.ndarray) -> np.ndarray:
    """High when above the median of these ratings only: what is known during calibration."""
    return (arousal > np.median(arousal)).astype(float)


def adapt(x: np.ndarray, y: np.ndarray, coef: np.ndarray, intercept: float, prior: float = PRIOR
          ) -> tuple[np.ndarray, float]:
    """Logistic regression on (x, y) penalised by prior / 2 times the squared distance to (coef, intercept)."""
    if len(y) == 0:
        return coef, intercept
    start = np.append(coef, intercept).astype(float)
    xb = np.hstack([x, np.ones((len(y), 1))])

    def loss(w):
        z, d = xb @ w, w - start
        return np.logaddexp(0, z).sum() - y @ z + 0.5 * prior * d @ d, xb.T @ (expit(z) - y) + prior * d

    w = minimize(loss, start, jac=True, method="L-BFGS-B").x
    return w[:-1], float(w[-1])


def _stats(y: np.ndarray, proba: np.ndarray, codes: np.ndarray, n: int) -> np.ndarray:
    hit = (proba > 0.5) == (y == 1)
    return np.stack([np.bincount(codes, (y == c) * w, n) for c in (1, 0) for w in (hit, 1.0)])


def paired(y: np.ndarray, a: np.ndarray, b: np.ndarray, participants: np.ndarray, n_boot: int = 2000,
           seed: int = 0) -> dict:
    """Balanced accuracy of `a` minus that of `b` on the same trials, interval from resampling participants."""
    codes, ids = pd.factorize(participants)
    draws = np.random.default_rng(seed).integers(0, len(ids), (n_boot, len(ids)))

    def ba(proba, pick):
        tp, pos, tn, neg = (pick(s) for s in _stats(y, proba, codes, len(ids)))
        with np.errstate(invalid="ignore", divide="ignore"):
            return 0.5 * (tp / pos + tn / neg)

    whole, boot = (lambda s: s.sum()), (lambda s: s[draws].sum(axis=1))
    diff = ba(a, boot) - ba(b, boot)
    return {"difference": float(ba(a, whole) - ba(b, whole)),
            "ci": tuple(float(v) for v in np.nanpercentile(diff, [2.5, 97.5]))}


def calibrate(trials: pd.DataFrame, features: Sequence[str], ks: Sequence[int] = KS, n_boot: int = 2000,
              seed: int = 0) -> dict:
    """Population model against models calibrated on the first k rated trials of the tested person."""
    data = centre(trials.dropna(subset=[*features, "y", "arousal_c", "video"]), features)
    data = data.sort_values(["session", "order"], kind="stable")
    data["rank"] = data.groupby("participant_id").cumcount()
    size = data.groupby("participant_id")["rank"].transform("size")
    dropped = int(data.participant_id[size < K_MAX + MIN_TEST].nunique())
    data = data[size >= K_MAX + MIN_TEST].reset_index(drop=True)
    y, x = data.y.to_numpy(float), data[list(features)].to_numpy(float)
    who, videos, rank = data.participant_id.to_numpy(), data.video.to_numpy(), data["rank"].to_numpy()
    arousal, rating = data.arousal.to_numpy(float), data.arousal_c.to_numpy(float)
    later = [k for k in ks if k]
    proba = {"population": np.full(len(y), np.nan), **{(m, k): np.full(len(y), np.nan)
                                                       for m in ("adapted", "personal") for k in later}}
    for train, test in splits("participants", who, videos, y, seed):
        pop = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced").fit(x[train], y[train])
        coef, b = pop.coef_[0], float(pop.intercept_[0])
        for rows in pd.Series(test).groupby(who[test]).apply(np.asarray):
            te = rows[rank[rows] >= K_MAX]
            proba["population"][te] = expit(x[te] @ coef + b)
            for k in later:
                cal = rows[rank[rows] < k]
                yk = labels(arousal[cal])
                for name, (c0, b0) in (("adapted", (coef, b)), ("personal", (np.zeros_like(coef), 0.0))):
                    c, i = adapt(x[cal], yk, c0, b0)
                    proba[name, k][te] = expit(x[te] @ c + i)
    m = rank >= K_MAX
    fold = fold_ids("participants", who, videos, y, seed)[m]
    out = {"n_participants": int(pd.unique(who).size), "n_participants_dropped": dropped,
           "n_trials_test": int(m.sum()),
           "population": score(y[m], proba["population"][m], who[m], rating[m], n_boot, seed, fold),
           "adapted": {}, "personal": {}}
    for name in ("adapted", "personal"):
        for k in later:
            res = score(y[m], proba[name, k][m], who[m], rating[m], n_boot, seed, fold)
            res["gain"] = paired(y[m], proba[name, k][m], proba["population"][m], who[m], n_boot, seed)
            out[name][str(k)] = res
    return out


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sessions", required=True, help="folder holding sessions/")
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-extra", action="store_true", help="skip the cor.extra tables (the set `all`)")
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    a = p.parse_args(argv)
    trials, counts = decode.prepare(a.sessions, a.split, a.participants, a.no_extra)
    sets = {name: cols for name, cols in SETS.items() if all(c in trials and trials[c].notna().any() for c in cols)}
    results = {"status": "partial", "exploratory": True, "code_version": confirm.code_version(), "seed": a.seed,
               "sizes": SIZES, "n_repeat": N_REPEAT, "ks": KS, "prior": PRIOR, "no_extra": a.no_extra,
               "extra_counts": counts, "skipped": sorted(set(SETS) - set(sets)), "curve": {}, "calibration": {}}
    out = Path(a.out)

    def save():
        out.write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")

    for name, cols in sets.items():
        results["calibration"][name] = calibrate(trials, cols, seed=a.seed)
        save()
    for name, cols in sets.items():
        results["curve"][name] = curve(trials, cols, seed=a.seed)
        save()
    results["status"] = "complete"
    save()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
