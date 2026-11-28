"""Does a regression that learns the order of the ratings beat the one on two classes? EXPLORATORY.

    python analysis/representation/pretrain_seeds.py ... --embeddings --out out/confirmation/pretrain_seeds_emb.json
    python analysis/representation/ranking.py --seeds out/confirmation/pretrain_seeds_emb --out out/confirmation/ranking.json

Run after the one-shot confirmatory analysis: every number here is exploratory. The regression of
the delivered model learns two classes: a video rated above or below the participant's own
median. A rating one point above the median and a rating four points above count the same.
Ratings of affect are more reliable as an order than as values or classes (Yannakakis, Cowie and
Busso 2017, ACII; Martinez, Yannakakis and Hallam 2014, IEEE Trans. Affective Computing). Here
the regression learns the order instead: for every pair of rated trials of one training
participant with different ratings, the trial rated higher must get the higher score (logistic
regression without intercept on the difference of their standardised inputs, each pair once in
each direction). Its strength is C = n_trials / n_pairs, so that the pairs weigh in total what
the trials weigh in the delivered regression (C = 1). The answer is "high" when the score is
above zero: the inputs are already centred within the participant.

Nothing else changes, and no encoder is trained here: the inputs of the regression are those of
`fusion_pre`, kept for every seed and fold by pretrain_seeds.py --embeddings. The two-class
regression is fitted again on them and must give back the stored probabilities (checked, to
MAX_GAP: the inputs are kept in single precision, and in a few folds the optimiser then stops at
a slightly different point).
Only this pairwise regression is tried: no other loss, no other strength.

Compared on the same trials: the ensemble of the five seeds with the pairwise regression against
the ensemble with the two-class one. The evaluation is unchanged: above or below the median.
Rule, written before the run: the pairwise regression is delivered only if its ensemble minus the
two-class ensemble is positive and its interval excludes zero (participants resampled).
The output holds no value of a single participant or session.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
sys.path.insert(0, str(ROOT))
import confirm  # noqa: E402
from fusion import _logistic, _stats, paired_difference  # noqa: E402
from pretrain_seeds import _balanced  # noqa: E402

MODEL = "fusion_pre"
MAX_GAP = 0.01                  # largest difference accepted with the stored probabilities


def pairs(rating: np.ndarray, who: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows (higher, lower) of every pair of `rows` of one participant whose ratings differ."""
    hi, lo = [], []
    order = np.argsort(who[rows], kind="stable")
    rows = rows[order]
    bounds = np.flatnonzero(np.r_[True, who[rows][1:] != who[rows][:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        r = rows[a:b]
        i, j = np.nonzero(rating[r][:, None] > rating[r][None, :])
        hi.append(r[i]), lo.append(r[j])
    return np.concatenate(hi), np.concatenate(lo)


def rank_fit(x: np.ndarray, rating: np.ndarray, who: np.ndarray, train: np.ndarray
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean and scale of the inputs of the training rows, and the coefficients of the pairwise regression.

    The coefficients are zero (every score 0.5) without a pair or without any variation of the inputs.
    """
    scaler = StandardScaler().fit(x[train])
    hi, lo = pairs(rating, who, train)
    if len(hi) == 0 or np.ptp(x[train], axis=0).max() == 0:
        return scaler.mean_, scaler.scale_, np.zeros(x.shape[1])
    z = scaler.transform(x)
    d = z[hi] - z[lo]
    model = LogisticRegression(C=len(train) / len(hi), fit_intercept=False, max_iter=1000)
    model.fit(np.vstack([d, -d]), np.r_[np.ones(len(d)), np.zeros(len(d))])
    return scaler.mean_, scaler.scale_, model.coef_[0]


def rank_scores(x: np.ndarray, rating: np.ndarray, who: np.ndarray, train: np.ndarray, test: np.ndarray) -> np.ndarray:
    """Probability-like score (above 0.5: rated high) of the test rows from the pairwise regression."""
    mean, scale, coef = rank_fit(x, rating, who, train)
    return expit((x[test] - mean) / scale @ coef)


def probe(run: dict) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold probabilities of the two-class and of the pairwise regression on the kept inputs of a seed."""
    y, who, fold, rating, emb = run["y"], run["who"], run["fold"].astype(int), run["rating"], run[f"emb_{MODEL}"]
    two, rank = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for k in range(len(emb)):
        train, test = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        x = emb[k].astype(float)
        two[test] = _logistic(x, y, train, test)
        rank[test] = rank_scores(x, rating, who, train, test)
    return two, rank


def summarise(runs: dict[int, dict], n_boot: int = 2000, seed: int = 0) -> dict:
    """The ensemble with the pairwise regression against the two-class one (see the module docstring)."""
    first = next(iter(runs.values()))
    assert all(np.array_equal(r["y"], first["y"]) and np.array_equal(r["who"], first["who"]) for r in runs.values()), \
        "the seeds do not hold the same trials"
    y, who = np.asarray(first["y"], float), first["who"]
    ids, codes = np.unique(who, return_inverse=True)
    everybody = np.arange(len(ids))
    done = {k: probe(r) for k, r in runs.items()}
    gap = max(float(np.abs(done[k][0] - r[MODEL]).max()) for k, r in runs.items())
    assert gap < MAX_GAP, f"the two-class regression does not give back the stored probabilities (gap {gap:.4f})"
    out = {}
    for i, name in enumerate(("two_classes", "pairs")):
        mean = np.mean([d[i] for d in done.values()], axis=0)
        out[name] = {"ensemble": float(_balanced(_stats(y, mean, codes, len(ids)), everybody)),
                     "single": float(np.mean([_balanced(_stats(y, d[i], codes, len(ids)), everybody)
                                              for d in done.values()])),
                     "share_answered_high": float((mean > 0.5).mean()), "proba": mean}
    d = paired_difference(y, out["pairs"].pop("proba"), out["two_classes"].pop("proba"), who, n_boot, seed)
    return {"seeds": sorted(runs), "n_trials": int(len(y)), "n_participants": int(len(ids)), "model": MODEL,
            "max_gap_with_stored": gap, **out, "pairs_minus_two_classes": d,
            "rule": {"text": "deliver the pairwise regression only if its ensemble minus the two-class ensemble is "
                             "positive and its interval excludes zero", "deliver_the_pairwise_regression": bool(d["ci"][0] > 0)}}


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seeds", required=True, help="folder of the seed files of pretrain_seeds.py --embeddings")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    runs = {}
    for f in sorted(Path(a.seeds).glob("seed*.npz")):
        with np.load(f, allow_pickle=False) as d:
            runs[int(f.stem.removeprefix("seed"))] = {n: d[n] for n in d.files}
    if not runs:
        raise SystemExit("no seed file")
    results = {"code_version": confirm.code_version(), "status": "complete", "exploratory": True, **summarise(runs)}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
