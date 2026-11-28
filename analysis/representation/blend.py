"""Does the delivered ensemble gain from the model of the per-trial measures? EXPLORATORY.

    python analysis/representation/blend.py --sessions out/confirmation --split analysis/config/split_v1.json
        --seeds out/confirmation/pretrain_seeds --out out/confirmation/blend.json

Run after the one-shot confirmatory analysis: every number here is exploratory. Two things
improved the multimodal model: more recordings, and the mean of several models
(analysis/archive/analysis/ensemble.py). The five members of the delivered ensemble are the same model with
other seeds. A model of another kind makes other errors: the logistic regression on the
per-trial measures made by hand (`all` of analysis/measures/decode.py: body, eyes, aperiodic exponent,
band power). Here its probability is averaged with the one of the delivered ensemble, with equal
weights (no weight is tuned).

Same scored trials as analysis/representation/pretrain_seeds.py (checked against its seed files), and for every
seed the same groups of participants: the regression on the measures is fitted on the training
groups only, on measures centred within the participant, as in analysis/representation/fusion.py.
  fusion      mean over the seeds of the probability of `fusion_pre`: the delivered ensemble
  measures    mean over the seeds of the probability of the regression on the measures
  blend       mean of the two (the candidate)
  heart_eda, blend_heart_eda   the same with the two-signal model, which the delivered code
              already computes for every trial; described, not in the rule

Rule, written before the run: the blend is delivered only if `blend` minus `fusion` is positive
and its interval excludes zero (participants resampled).
The output holds no value of a single participant or session.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
sys.path.insert(0, str(ROOT))
import confirm  # noqa: E402
import decode  # noqa: E402
from align import K_FOLDS, load_session  # noqa: E402
from fusion import DELIVERED, _logistic, _stats, all_windows, centre_rows, paired_difference  # noqa: E402
from pretrain_seeds import load_runs as load  # noqa: E402
from pretrain_seeds import _balanced  # noqa: E402

MODEL = "fusion_pre"
SETS = {"measures": decode.SETS["all"], "heart_eda": DELIVERED}
# the scored trials stay those chosen before 25 November 2026 with the eye measures (the trials of the seed
# files); since that date no model reads the eye data (decode.EYE_DATA)
SCORED = decode.SETS["all_with_eyes"]


def folds(participants: np.ndarray, seed: int) -> np.ndarray:
    """The test group of every trial for a seed, as analysis/representation/pretrain.py draws it."""
    pids = sorted(set(participants))
    fold_of = dict(zip(np.random.default_rng(seed).permutation(pids), np.arange(len(pids)) % K_FOLDS))
    return np.array([fold_of[p] for p in participants])


def out_of_fold(x: np.ndarray, y: np.ndarray, fold: np.ndarray) -> np.ndarray:
    """Probability of every trial from the regression fitted without its group."""
    p = np.full(len(y), np.nan)
    for k in np.unique(fold):
        train, test = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        p[test] = _logistic(x, y, train, test)
    return p


def summarise(runs: dict[int, dict], hand: dict[str, np.ndarray], n_boot: int = 2000, seed: int = 0) -> dict:
    """The delivered ensemble, the regressions on the measures and their blends (see the module docstring).

    runs: the seed files; hand: per set of SETS, the centred measures of the scored trials, in the same order.
    """
    first = next(iter(runs.values()))
    assert all(np.array_equal(r["y"], first["y"]) and np.array_equal(r["who"], first["who"]) for r in runs.values()), \
        "the seeds do not hold the same trials"
    y, who = np.asarray(first["y"], float), first["who"]
    for k, r in runs.items():
        if "fold" in r:
            assert np.array_equal(r["fold"].astype(int), folds(who, k)), "the groups of a seed are not found again"
    proba = {"fusion": np.mean([r[MODEL] for r in runs.values()], axis=0)}
    for name, x in hand.items():
        proba[name] = np.mean([out_of_fold(x, y, folds(who, k)) for k in runs], axis=0)
    proba["blend"] = (proba["fusion"] + proba["measures"]) / 2
    proba["blend_heart_eda"] = (proba["fusion"] + proba["heart_eda"]) / 2
    ids, codes = np.unique(who, return_inverse=True)
    draws = np.random.default_rng(seed).integers(0, len(ids), (n_boot, len(ids)))
    models = {}
    for name, p in proba.items():
        s = _stats(y, p, codes, len(ids))
        models[name] = {"balanced_accuracy": float(_balanced(s, np.arange(len(ids)))),
                        "ci": [float(q) for q in np.nanpercentile(_balanced(s, draws), [2.5, 97.5])]}
    diffs = {f"{a}_minus_fusion": paired_difference(y, proba[a], proba["fusion"], who, n_boot, seed)
             for a in ("blend", "blend_heart_eda")}
    return {"seeds": sorted(runs), "n_trials": int(len(y)), "n_participants": int(len(ids)), "model": MODEL,
            "r_fusion_measures": float(np.corrcoef(proba["fusion"], proba["measures"])[0, 1]),
            "models": models, "differences": diffs,
            "rule": {"text": "deliver the blend only if blend minus fusion is positive and its interval excludes zero",
                     "deliver_the_blend": bool(diffs["blend_minus_fusion"]["ci"][0] > 0)}}


def scored_measures(trials: pd.DataFrame, sessions: list[dict]) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Target, participant and centred measures of the scored trials of analysis/representation/pretrain.py, in its order."""
    trials, _, usable = all_windows(trials, sessions)
    who = trials.participant_id.to_numpy()
    scored = usable & trials[[*decode.scored_columns(trials, decode.SETS["all"]), *DELIVERED, "y", "arousal_c"]].notna().all(axis=1).to_numpy()
    hand = {n: centre_rows(np.where(scored[:, None], trials[list(c)].to_numpy(float), np.nan), who)[scored]
            for n, c in SETS.items()}
    return trials.y.to_numpy(float)[scored], who[scored], hand


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sessions", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--seeds", required=True, help="folder of the seed files of analysis/representation/pretrain_seeds.py")
    p.add_argument("--out", required=True)
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    a = p.parse_args(argv)
    runs = load(a.seeds)
    if not runs:
        raise SystemExit("no seed file")
    folder = Path(a.sessions) / "sessions"
    trials, _ = decode.prepare(a.sessions, a.split, a.participants)
    ecg_ok = confirm.session_ecg_ok(folder)
    sessions = [load_session(folder, stem, tr) for stem, tr in trials.groupby("session") if ecg_ok.get(stem, False)]
    y, who, hand = scored_measures(trials, [s for s in sessions if s is not None])
    first = next(iter(runs.values()))
    assert np.array_equal(y, first["y"]) and np.array_equal(who, first["who"]), "the trials are not those of the seed files"
    results = {"code_version": confirm.code_version(), "status": "complete", "exploratory": True,
               "n_measures": {n: len(c) for n, c in SETS.items()}, **summarise(runs, hand)}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
