"""Exploratory: how well can rated arousal be predicted, once every leak is closed?

The rules below were written before any score was looked at. Nothing is tuned: no
feature selection, no hyperparameter search, so no inner validation is needed.

Target (as in the organisers' starting notebook): is the video rated above the participant's own
median arousal? Classes are balanced by construction and the tendency to rate high or low is
removed. The scores of the models are also correlated with the person-centred rating.

Feature sets (each on its own complete trials, and all of them on their common trials):
  heart_eda       heart-rate change and skin conductance response: the starting notebook's signals
  body            heart_eda plus the change of breathing rate and amplitude
  aperiodic       exponent and offset of the EEG, frontal, central and posterior
  band            log power in theta, alpha, beta, per region                          [extraction.extra]
  band_corrected  the same above the 1/f background                                    [extraction.extra]
  eeg             aperiodic + band_corrected;  all = body + eeg
Since 25 November 2026 the eye data (gaze and pupil) is not used outside stimulus/: the organisers
announced that it is aligned neither with the other signals nor with the video timestamps. The pupil
left `body` and the set `eyes` (blinks, saccades, gaze dispersion) is gone.
A set whose columns are missing (extraction.extra not run) is skipped.

Two protocols:
  personal  features z-scored within each participant (no rating used), target above the
            participant's median. This is the protocol that answers the question.
  naive     raw features, target above the median of everybody. What a careless pipeline does.
Three splits, 5 groups each:
  mixed                trials shuffled: participants and videos are on both sides (the leak)
  participants         whole participants left out
  participants_videos  test trials have a participant and a video that training never saw
Two models, fixed: logistic regression (C = 1) and gradient boosting (scikit-learn defaults), both
with balanced class weights, as in the starting notebook, so that 0.5 is the right threshold.
References: the majority class (always 0.5 in balanced accuracy), and `video`, the mean
person-centred rating that the training participants gave to the video (no physiology at all;
empty when the video is left out), alone and added to `all`.

Reported: balanced accuracy with a 95 % interval from resampling participants, AUC, the mean
per-participant AUC, the correlation with the person-centred rating, and for the logistic model
under `personal` a permutation p-value on the AUC (ratings shuffled within each participant).
The AUC is computed inside each test fold and averaged (weighted by the size of the fold): each
fold has its own model, and ranking the probabilities of different models together gives an AUC
away from 0.5 even without any information (seen on the first pass, where the video reference
scored 0.52 on videos it had never seen). The pooled value is kept as `auc_pooled`.
Expected from the literature (docs/STATE_OF_THE_ART.md, part 5): 0.50 to 0.58 for physiology. A
higher score is to be treated as a suspected leak first.

    python analysis/measures/decode.py --sessions out/confirmation --split analysis/config/split_v1.json
        --out out/confirmation/decode.json
"""
import argparse
import functools
import json
import sys
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import confirm  # noqa: E402
from confirm import load_trials  # noqa: E402
from extras import add_extra, load_extra  # noqa: E402
from multimodal import BODY, add_signals  # noqa: E402
from respiration import load_peripheral  # noqa: E402

K = 5
REGIONS = ("frontal", "central", "posterior")
BANDS = ("theta", "alpha", "beta")
APERIODIC = tuple(f"{k}_0_{r}_video" for k in ("exp", "off") for r in REGIONS)
BAND = tuple(f"pow_{b}_{r}_video" for b in BANDS for r in REGIONS)
BAND_CORRECTED = tuple(f"osc_{b}_{r}_video" for b in BANDS for r in REGIONS)
# The eye measures no code reads any more (see the module docstring); tests check that no set holds them.
EYE_DATA = ("pupil", "blink_n_video", "sacc_n_video", "sacc_amp_video", "gaze_disp_video")
SETS = {"heart_eda": ("dhr", "eda"), "body": BODY, "aperiodic": APERIODIC, "band": BAND,
        "band_corrected": BAND_CORRECTED, "eeg": (*APERIODIC, *BAND_CORRECTED),
        "all": (*BODY, *APERIODIC, *BAND_CORRECTED)}
SCHEMES = ("mixed", "participants", "participants_videos")
# The trials the models score were chosen before 25 November 2026, among others with valid eye measures. Their
# list (session, marker) was frozen on 3 December 2026 from the tables of that code (commit 716f7be), so that
# the scored trials, hence every score of the model, stay the same while no code reads the eyes.
TRIAL_SELECTION = ROOT / "analysis" / "config" / "trial_selection_v1.csv.gz"


@functools.lru_cache(maxsize=1)
def _selection() -> pd.MultiIndex:
    return pd.MultiIndex.from_frame(pd.read_csv(TRIAL_SELECTION, dtype={"session": str, "marker": int}))


def selected(table: pd.DataFrame) -> np.ndarray:
    """Whether each trial of `table` is in the frozen selection (TRIAL_SELECTION)."""
    return pd.MultiIndex.from_frame(table[["session", "marker"]].astype({"marker": int})).isin(_selection())


def scored_rows(table: pd.DataFrame, first=(), more=()) -> np.ndarray:
    """The trials a model scores: in the frozen selection, with `first`, the columns of `all` that `table`
    holds and `more` all known."""
    cols = [*dict.fromkeys([*first, *(c for c in SETS["all"] if c in table.columns), *more])]
    return table[cols].notna().all(axis=1).to_numpy() & selected(table)
MODELS = ("logistic", "boosting")
VIDEO = "video_ref"
MIN_TRIALS_AUC = 10             # a participant needs this many test trials, and both classes, for an AUC


def add_target(trials: pd.DataFrame) -> pd.DataFrame:
    """`y` (above the participant's median arousal), `y_global` (above everybody's median) and
    `arousal_c` (arousal minus the participant's mean); NaN without a rating."""
    t = trials.copy()
    rated = t.arousal.notna()
    by = t.groupby("participant_id").arousal
    t["y"] = (t.arousal > by.transform("median")).astype(float).where(rated)
    t["y_global"] = (t.arousal > t.arousal.median()).astype(float).where(rated)
    t["arousal_c"] = t.arousal - by.transform("mean")
    return t


def centre(data: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Each column z-scored within its participant; a constant column becomes 0."""
    out = data.copy()
    g = out.groupby("participant_id")[list(columns)]
    sd = g.transform("std").replace(0.0, np.nan)
    out[list(columns)] = ((out[list(columns)] - g.transform("mean")) / sd).fillna(0.0)
    return out


def _groups(labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Each distinct label put in one of K groups of nearly equal size, at random."""
    unique = pd.unique(labels)
    order = rng.permutation(len(unique))
    return pd.Series(order % K, index=unique).reindex(labels).to_numpy()


def splits(scheme: str, participants: np.ndarray, videos: np.ndarray, y: np.ndarray,
           seed: int = 0) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """(train, test) row indices; every row is tested exactly once."""
    rng = np.random.default_rng(seed)
    rows = np.arange(len(y))
    if scheme == "mixed":
        yield from StratifiedKFold(K, shuffle=True, random_state=seed).split(rows, y)
        return
    pg = _groups(participants, rng)
    if scheme == "participants":
        for i in range(K):
            yield rows[pg != i], rows[pg == i]
        return
    if scheme != "participants_videos":
        raise ValueError(f"unknown scheme {scheme!r}")
    vg = _groups(videos, rng)
    for i in range(K):
        for j in range(K):
            test = (pg == i) & (vg == j)
            if test.any():
                yield rows[(pg != i) & (vg != j)], rows[test]


def fold_ids(scheme: str, participants: np.ndarray, videos: np.ndarray, y: np.ndarray, seed: int = 0) -> np.ndarray:
    """The index of the test fold of every row, for the same arguments as `splits`."""
    out = np.full(len(y), -1)
    for i, (_, test) in enumerate(splits(scheme, participants, videos, y, seed)):
        out[test] = i
    return out


def fold_auc(y: np.ndarray, proba: np.ndarray, fold: np.ndarray) -> float:
    """Mean of the AUC of each fold, weighted by its size; folds with a single class are left out."""
    total, weight = 0.0, 0
    for f in np.unique(fold):
        m = fold == f
        if 0 < y[m].sum() < m.sum():
            total, weight = total + m.sum() * roc_auc_score(y[m], proba[m]), weight + m.sum()
    return float(total / weight) if weight else float("nan")


def _model(name: str):
    if name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced"))
    if name == "boosting":
        return HistGradientBoostingClassifier(random_state=0, class_weight="balanced")
    raise ValueError(f"unknown model {name!r}")


def predict(data: pd.DataFrame, features: Sequence[str], scheme: str, model: str = "logistic",
            target: str = "y", seed: int = 0, y: np.ndarray | None = None,
            rating: np.ndarray | None = None) -> np.ndarray:
    """Out-of-fold probability of the high class for every row.

    With VIDEO among the features, that column is rebuilt in every fold from the training rows:
    the mean person-centred rating of the video (0 for a video training never saw). `y` and
    `rating` override the target and the person-centred rating (for the permutation test).
    """
    y = data[target].to_numpy(float) if y is None else y
    rating = data.arousal_c.to_numpy(float) if rating is None else rating
    plain = [f for f in features if f != VIDEO]
    x = data[plain].to_numpy(float)
    videos, participants = data.video.to_numpy(), data.participant_id.to_numpy()
    out = np.full(len(y), np.nan)
    for train, test in splits(scheme, participants, videos, y, seed):
        xtr, xte = x[train], x[test]
        if VIDEO in features:
            means = pd.Series(rating[train]).groupby(videos[train]).mean()
            ref = lambda rows: means.reindex(videos[rows]).fillna(0.0).to_numpy()[:, None]  # noqa: E731
            xtr, xte = np.hstack([xtr, ref(train)]), np.hstack([xte, ref(test)])
        if len(np.unique(y[train])) < 2 or np.ptp(xtr, axis=0).max() == 0:
            out[test] = 0.5                              # nothing to learn from: the trivial answer
            continue
        out[test] = _model(model).fit(xtr, y[train]).predict_proba(xte)[:, 1]
    return out


def _balanced(y: np.ndarray, hit: np.ndarray, weights: np.ndarray | None = None) -> float:
    w = np.ones(len(y)) if weights is None else weights
    pos, neg = w @ (y == 1), w @ (y == 0)
    return float(0.5 * (w @ (hit & (y == 1)) / pos + w @ (hit & (y == 0)) / neg))


def score(y: np.ndarray, proba: np.ndarray, participants: np.ndarray, rating: np.ndarray,
          n_boot: int = 2000, seed: int = 0, fold: np.ndarray | None = None) -> dict:
    """Balanced accuracy (interval from resampling participants), AUC, per-participant AUC,
    correlation of the score with the person-centred rating, accuracy of the majority class.
    With `fold` (the test fold of every row), `auc` is the fold-wise AUC; without it, the pooled one."""
    hit = (proba > 0.5) == (y == 1)
    codes, ids = pd.factorize(participants)
    stats = np.stack([np.bincount(codes, (y == c) * w, len(ids)) for c in (1, 0) for w in (hit, 1.0)])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), (n_boot, len(ids)))
    tp, pos, tn, neg = (stats[k][draws].sum(axis=1) for k in range(4))
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = 0.5 * (tp / pos + tn / neg)
    per = []
    for c in range(len(ids)):
        m = codes == c
        if m.sum() >= MIN_TRIALS_AUC and 0 < y[m].sum() < m.sum():
            per.append(roc_auc_score(y[m], proba[m]))
    per = np.asarray(per)
    pooled = float(roc_auc_score(y, proba)) if 0 < y.sum() < len(y) else float("nan")
    return {"n_trials": int(len(y)), "n_participants": int(len(ids)), "share_high": float(y.mean()),
            "balanced_accuracy": _balanced(y, hit),
            "ci": tuple(float(v) for v in np.nanpercentile(boot, [2.5, 97.5])),
            "auc": pooled if fold is None else fold_auc(y, proba, fold), "auc_pooled": pooled,
            "auc_per_participant": {"mean": float(per.mean()) if per.size else float("nan"), "n": int(per.size),
                                    "share_above_half": float((per > 0.5).mean()) if per.size else float("nan")},
            "r_rating": float(np.corrcoef(proba, rating)[0, 1]) if np.ptp(proba) > 0 else 0.0,
            "majority_accuracy": float(max(y.mean(), 1 - y.mean()))}


def permutation_p(data: pd.DataFrame, features: Sequence[str], scheme: str, observed: float, n_perm: int,
                  seed: int = 0) -> float:
    """Share of permutations (ratings shuffled within each participant) reaching the observed
    fold-wise AUC, with the logistic model: (1 + count) / (n_perm + 1).

    The AUC is used because it does not depend on a threshold: under permutation the model answers
    almost the same probability everywhere, and the balanced accuracy is then stuck at 0.5 exactly.
    """
    rng = np.random.default_rng(seed)
    y, rating = data.y.to_numpy(float), data.arousal_c.to_numpy(float)
    codes = pd.factorize(data.participant_id)[0]
    index = [np.flatnonzero(codes == c) for c in range(codes.max() + 1)]
    fold = fold_ids(scheme, data.participant_id.to_numpy(), data.video.to_numpy(), y, seed)
    count = 0
    for _ in range(n_perm):
        order = np.arange(len(y))
        for rows in index:
            order[rows] = rng.permutation(rows)
        proba = predict(data, features, scheme, "logistic", seed=seed, y=y[order], rating=rating[order])
        count += fold_auc(y[order], proba, fold) >= observed
    return float((1 + count) / (n_perm + 1))


def evaluate(trials: pd.DataFrame, features: Sequence[str], protocol: str = "personal",
             schemes: Sequence[str] = SCHEMES, models: Sequence[str] = MODELS, n_perm: int = 0,
             n_boot: int = 2000, seed: int = 0) -> dict:
    """Scores of one feature set under one protocol, for every split and model."""
    if protocol not in ("personal", "naive"):
        raise ValueError(f"unknown protocol {protocol!r}")
    plain = [f for f in features if f != VIDEO]
    target = "y" if protocol == "personal" else "y_global"
    data = trials.dropna(subset=[*plain, "y", "arousal_c", "video"]).reset_index(drop=True)
    if protocol == "personal":
        data = centre(data, plain)
    y, rating, who = data[target].to_numpy(float), data.arousal_c.to_numpy(float), data.participant_id.to_numpy()
    out = {}
    for scheme in schemes:
        out[scheme] = {}
        fold = fold_ids(scheme, who, data.video.to_numpy(), y, seed)
        for model in models:
            proba = predict(data, features, scheme, model, target, seed)
            res = score(y, proba, who, rating, n_boot, seed, fold)
            if n_perm and protocol == "personal" and model == "logistic" and scheme != "mixed":
                res["p_perm"] = permutation_p(data, features, scheme, res["auc"], n_perm, seed)
            out[scheme][model] = res
    return out


def available(trials: pd.DataFrame) -> dict:
    """The feature sets whose columns all exist and hold at least one value."""
    return {name: cols for name, cols in SETS.items()
            if all(c in trials and trials[c].notna().any() for c in cols)}


def run(trials: pd.DataFrame, n_perm: int = 0, n_boot: int = 2000, seed: int = 0, save=lambda r: None) -> dict:
    """Every feature set, on its own trials and on the common trials, plus the references."""
    sets = available(trials)
    union = sorted({c for cols in sets.values() for c in cols})
    common = trials.dropna(subset=union)
    results = {"sets": {k: list(v) for k, v in sets.items()}, "skipped": sorted(set(SETS) - set(sets)),
               "n_trials_common": int(common.dropna(subset=["y"]).shape[0]), "own": {}, "common": {}, "naive": {},
               "video": {}}
    largest = max(sets, key=lambda k: len(sets[k]))
    for name, cols in sets.items():
        results["own"][name] = evaluate(trials, cols, n_perm=n_perm, n_boot=n_boot, seed=seed)
        save(results)
        results["common"][name] = evaluate(common, cols, n_boot=n_boot, seed=seed)
        results["naive"][name] = evaluate(common, cols, "naive", ("mixed", "participants"), n_boot=n_boot, seed=seed)
        save(results)
    for name, cols in (("video", (VIDEO,)), (f"video+{largest}", (VIDEO, *sets[largest]))):
        results["video"][name] = evaluate(common, cols, schemes=("mixed", "participants", "participants_videos"),
                                          n_boot=n_boot, seed=seed)
        save(results)
    return results


def prepare(sessions: str, split_file: str, participants: str, no_extra: bool = False,
            subset: str = "confirmation") -> tuple[pd.DataFrame, dict | None]:
    """The trials of a subset (confirmation by default) with every signal and the target, and the counts of
    the extraction.extra merge."""
    folder = Path(sessions) / "sessions"
    split = json.loads(Path(split_file).read_text(encoding="utf-8"))
    trials = load_trials(folder, split, subset, participants)
    trials["ecg_ok"] = trials.session.map(confirm.session_ecg_ok(folder)).fillna(False).astype(bool)
    trials["rr_rejected_fraction"] = trials.session.map(confirm.session_rr_rejected(folder))
    trials, _ = add_signals(trials, load_peripheral(folder))
    counts = None
    if not no_extra:
        extra = load_extra(folder)
        trials, counts = add_extra(trials.drop(columns="trial_ix"), extra)
        regional = [c for c in (*BAND, *BAND_CORRECTED) if c in extra]
        trials = trials.merge(extra[["session", "trial_ix", *regional]], on=["session", "trial_ix"], how="left",
                              validate="one_to_one")
    eeg = [c for c in (*APERIODIC, *BAND, *BAND_CORRECTED) if c in trials]
    trials[eeg] = trials[eeg].where(trials.keep_eeg.astype(bool), np.nan)
    return add_target(trials), counts


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sessions", required=True, help="folder holding sessions/")
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-perm", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-extra", action="store_true", help="skip the extraction.extra tables (sets marked [extraction.extra])")
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    a = p.parse_args(argv)
    trials, counts = prepare(a.sessions, a.split, a.participants, a.no_extra)
    head = {"status": "partial", "exploratory": True, "code_version": confirm.code_version(), "k": K,
            "n_perm": a.n_perm, "seed": a.seed, "extra_counts": counts, "no_extra": a.no_extra}
    out = Path(a.out)

    def save(results, status="partial"):
        out.write_text(json.dumps(confirm._json_safe({**head, "status": status, **results}), indent=1,
                                  allow_nan=False), encoding="utf-8")

    save(run(trials, a.n_perm, seed=a.seed, save=save), "complete")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
