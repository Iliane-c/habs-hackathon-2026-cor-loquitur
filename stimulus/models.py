"""Q1: does the content of a clip predict how arousing it is, for clips never seen in training?

Design, chosen to rule out both kinds of leakage:
  - clips:  repeated K-fold over clips, so every prediction is for a clip absent from training;
  - people: the model is trained on clip means from one group of raters (`fit_subset`) and scored
            against clip means from a disjoint group (`eval_subset`).
The regularisation of the ridge regression is chosen inside each training fold (RidgeCV), and
features are standardised inside the fold. Out-of-fold predictions are averaged over repeats.

Inference:
  - `r` is the Pearson correlation of out-of-fold predictions with the evaluation clip means;
  - its 95 % interval resamples clips (bootstrap);
  - its p value compares it with the same pipeline refitted on clip targets shuffled across clips;
  - two feature sets are compared on the same folds by a paired bootstrap of the difference in r.
The human benchmark is the agreement between the two rater groups (targets.rater_agreement).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from stimulus.config import Config


def out_of_fold(X: np.ndarray, y_fit: np.ndarray, cfg: Config, n_repeats: int | None = None,
                seed: int | None = None) -> np.ndarray:
    """Predictions for every clip from models that never saw it, averaged over repeats."""
    n_repeats = cfg.n_repeats if n_repeats is None else n_repeats
    seed = cfg.seed if seed is None else seed
    preds = np.zeros((n_repeats, len(y_fit)))
    for r in range(n_repeats):
        folds = KFold(n_splits=min(cfg.n_folds, len(y_fit)), shuffle=True, random_state=seed + r)
        for train, test in folds.split(X):
            model = make_pipeline(StandardScaler(), RidgeCV(alphas=cfg.alphas))
            model.fit(X[train], y_fit[train])
            preds[r, test] = model.predict(X[test])
    return preds.mean(axis=0)


def _r(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else float("nan")


def bootstrap_r(pred: np.ndarray, y: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    rs = [_r(pred[i], y[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n_boot))]
    return float(np.nanquantile(rs, 0.025)), float(np.nanquantile(rs, 0.975))


def evaluate(X: np.ndarray, y_fit: np.ndarray, y_eval: np.ndarray, cfg: Config) -> dict:
    """Out-of-fold r against the evaluation raters, its bootstrap interval and permutation p."""
    pred = out_of_fold(X, y_fit, cfg)
    r = _r(pred, y_eval)
    lo, hi = bootstrap_r(pred, y_eval, cfg.n_boot, cfg.seed)
    rng = np.random.default_rng(cfg.seed + 1)
    null = np.array([_r(out_of_fold(X, rng.permutation(y_fit), cfg, n_repeats=1, seed=cfg.seed + 1000 + i), y_eval)
                     for i in range(cfg.n_perm)])
    p = float((1 + np.sum(null >= r)) / (cfg.n_perm + 1))
    ss_res = np.sum((y_eval - pred) ** 2)
    ss_tot = np.sum((y_eval - y_eval.mean()) ** 2)
    return {"r": r, "ci": [lo, hi], "p_perm": p, "null_mean": float(np.nanmean(null)),
            "null_95": float(np.nanquantile(null, 0.95)), "r2": float(1 - ss_res / ss_tot),
            "spearman": float(pd.Series(pred).corr(pd.Series(y_eval), method="spearman")),
            "n_clips": int(len(y_eval)), "n_features": int(X.shape[1]), "prediction": pred}


def compare(pred_a: np.ndarray, pred_b: np.ndarray, y: np.ndarray, n_boot: int, seed: int) -> dict:
    """Paired bootstrap over clips of r(a) - r(b), both scored against the same clip means."""
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        diffs.append(_r(pred_a[i], y[i]) - _r(pred_b[i], y[i]))
    return {"difference": _r(pred_a, y) - _r(pred_b, y),
            "ci": [float(np.nanquantile(diffs, 0.025)), float(np.nanquantile(diffs, 0.975))]}


def decide(result: dict) -> bool:
    """Decision rule, written before any run: the interval of r excludes 0 and p_perm < 0.05."""
    return bool(result["ci"][0] > 0 and result["p_perm"] < 0.05)
