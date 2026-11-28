"""Does choosing the strength of the fusion member's regression by nested cross-validation help? EXPLORATORY.

    python analysis/experiments/fusion_c.py --seeds out/confirmation/pretrain_seeds_emb --out out/confirmation/fusion_c.json
    python analysis/experiments/fusion_c.py --seeds out/confirmation/pretrain_seeds_gpu_new --out out/confirmation/fusion_c_new.json

Fifty-first test, written on 27 November 2026 before any run. The regression of `fusion_pre` in the
delivered model learns the order of the ratings (analysis/representation/ranking.py) with a strength fixed by a formula,
C = n_trials / n_pairs, never chosen on data. Here, in every outer fold, C is chosen among MULTIPLIERS
times that value by an inner cross-validation on the training participants only (INNER folds of whole
participants), on the balanced accuracy above or below the median; a tie keeps the formula. The
regression is then fitted on the whole training part with that C. No encoder is trained: the inputs are
the embeddings kept by pretrain_seeds.py --embeddings. No rating of an outer test participant is read.
Only this grid is tried.

Compared on the same trials: the ensemble of the five seeds with the chosen C against the ensemble with
the formula. Rule, written before the run: delivered only if the difference is positive with a 95 %
interval excluding zero (participants resampled) on seeds 1 to 5, then on seeds 6 to 10.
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
from fusion import _stats, paired_difference  # noqa: E402
from pretrain_seeds import _balanced  # noqa: E402
from ranking import MODEL, pairs  # noqa: E402

MULTIPLIERS = (0.1, 0.3, 1.0, 3.0, 10.0)
INNER = 3


HEADS = ("pairs", "weighted")
HEAD = "pairs"                   # set by --head
Y = np.empty(0)                  # the classes of the seed in progress (set by probe)


def weighted(x, rating, who, train, test, mult: float) -> np.ndarray:
    """The regression of the delivered combined model (model/reweight_combined.head): two balanced classes,
    trials weighted by |rating - participant's median|, C = `mult` (1 in the delivered model)."""
    from model.reweight_combined import weights_of
    y = Y
    scaler = StandardScaler().fit(x[train])
    if len(np.unique(y[train])) < 2:
        return np.full(len(test), 0.5)
    m = LogisticRegression(C=mult, max_iter=1000, class_weight="balanced")
    m.fit(scaler.transform(x[train]), y[train], sample_weight=weights_of(rating[train], who[train]))
    return m.predict_proba(scaler.transform(x[test]))[:, 1]


def scores(x: np.ndarray, rating: np.ndarray, who: np.ndarray, train: np.ndarray, test: np.ndarray,
           mult: float) -> np.ndarray:
    """The pairwise regression of analysis/representation/ranking.py with its strength times `mult` (or `weighted`)."""
    if HEAD == "weighted":
        return weighted(x, rating, who, train, test, mult)
    scaler = StandardScaler().fit(x[train])
    hi, lo = pairs(rating, who, train)
    if len(hi) == 0 or np.ptp(x[train], axis=0).max() == 0:
        return np.full(len(test), 0.5)
    z = scaler.transform(x)
    d = z[hi] - z[lo]
    m = LogisticRegression(C=mult * len(train) / len(hi), fit_intercept=False, max_iter=1000)
    m.fit(np.vstack([d, -d]), np.r_[np.ones(len(d)), np.zeros(len(d))])
    return expit(z[test] @ m.coef_[0])


def balanced(y: np.ndarray, p: np.ndarray, who: np.ndarray) -> float:
    ids, codes = np.unique(who, return_inverse=True)
    return float(_balanced(_stats(y, p, codes, len(ids)), np.arange(len(ids))))


def choose(x, y, rating, who, train, seed: int) -> float:
    """The multiplier of the best inner balanced accuracy; the formula (1) on a tie."""
    people = np.unique(who[train])
    group = dict(zip(people, np.random.default_rng(seed).permutation(len(people)) % INNER))
    g = np.array([group[w] for w in who[train]])
    acc = {}
    for mult in MULTIPLIERS:
        p = np.full(len(train), np.nan)
        for k in range(INNER):
            p[g == k] = scores(x, rating, who, train[g != k], train[g == k], mult)
        acc[mult] = balanced(y[train], p, who[train])
    best = max(acc.values())
    return 1.0 if acc[1.0] == best else max(acc, key=acc.get)


def probe(run: dict, seed: int) -> tuple[np.ndarray, np.ndarray, list[float]]:
    global Y
    y, who, fold, rating, emb = run["y"], run["who"], run["fold"].astype(int), run["rating"], run[f"emb_{MODEL}"]
    Y = np.asarray(y, float)
    base, tuned, chosen = np.full(len(y), np.nan), np.full(len(y), np.nan), []
    for k in range(len(emb)):
        train, test = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        x = emb[k].astype(float)
        base[test] = scores(x, rating, who, train, test, 1.0)
        mult = choose(x, y, rating, who, train, seed * 100 + k)
        chosen.append(mult)
        tuned[test] = base[test] if mult == 1.0 else scores(x, rating, who, train, test, mult)
    return base, tuned, chosen


def summarise(runs: dict[int, dict], n_boot: int = 2000) -> dict:
    first = next(iter(runs.values()))
    y, who = np.asarray(first["y"], float), first["who"]
    done = {k: probe(r, k) for k, r in runs.items()}
    out = {}
    for i, name in enumerate(("formula", "chosen")):
        mean = np.mean([d[i] for d in done.values()], axis=0)
        out[name] = {"ensemble": balanced(y, mean, who),
                     "single": float(np.mean([balanced(y, d[i], who) for d in done.values()])), "proba": mean}
    d = paired_difference(y, out["chosen"].pop("proba"), out["formula"].pop("proba"), who, n_boot, 0)
    return {"seeds": sorted(runs), "n_trials": int(len(y)), "model": MODEL, "multipliers": list(MULTIPLIERS),
            "chosen_per_seed_and_fold": {str(k): d[2] for k, d in done.items()}, **out, "chosen_minus_formula": d,
            "rule": {"text": "delivered only if chosen minus formula is positive with a 95 % interval excluding zero "
                             "on seeds 1 to 5, then on seeds 6 to 10", "passes_on_these_seeds": bool(d["ci"][0] > 0)}}


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seeds", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--head", choices=HEADS, default="pairs", help="weighted: the regression of the delivered "
                   "combined model, tested on 27 November 2026 after the pairwise one")
    a = p.parse_args(argv)
    global HEAD
    HEAD = a.head
    runs = {}
    for f in sorted(Path(a.seeds).glob("seed*.npz")):
        with np.load(f, allow_pickle=False) as d:
            runs[int(f.stem.removeprefix("seed"))] = {n: d[n] for n in d.files}
    assert runs, "no seed file"
    results = {"code_version": confirm.code_version(), "status": "complete", "exploratory": True, "head": HEAD,
               **summarise(runs)}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}", results["chosen_minus_formula"], results["chosen_per_seed_and_fold"])


if __name__ == "__main__":
    main()
