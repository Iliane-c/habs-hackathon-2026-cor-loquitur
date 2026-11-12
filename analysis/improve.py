"""Exploratory: can the delivered model of rated arousal be improved, and does its score come from the order of the videos?

Run after the one-shot confirmatory analysis, on the confirmation set: every number here is
exploratory. The rules below were written on 12 November 2026, before any score was looked at
(docs/ETAT_DE_L_ART.md, part 7). Target, per-participant z-scoring of the features (no rating used)
and splits are those of analysis/decode.py; nothing is tuned.

Signals:
  order        position of the video in its session (0, 1, 2...). Not physiology.
  dhr, eda     the delivered model (deliver/model.py): change of heart rate (0-10 s against the
               5 s before) and skin conductance response.
  heart shape  from the beat times already stored (<session>.beats.npy) and the accepted RR
               intervals of cor.signals: instantaneous heart rate (60 / RR, placed at the middle of its
               interval) interpolated at 4 Hz, averaged per
               second from -5 to +10 s, minus its mean over -5..0 s. hrs_early and hrs_late = mean
               change over 0-5 s and 5-10 s; hrs_min, hrs_max = smallest and largest change of a
               second in 0-10 s; hrs_min_time = middle of that second (s); hrs_log_rmssd = log of the
               RMSSD (ms) of consecutive accepted intervals ending in 0-10 s. Missing where dhr is
               missing (same validity rules), or with fewer than 8 accepted beats around the trial.
               The window stops at 10 s: after it comes the rating, with mouse movements.
Sets: order; heart_eda (dhr, eda); heart_eda_order; heart_shape (the six shape measures, eda);
heart_shape_order. All are compared on the same trials (every signal present).
Methods:
  logistic         the delivered model: logistic regression, high when p > 0.5
  logistic_median  the same scores, high when above the median of the participant's test trials
  pairwise         logistic regression without intercept on differences between two trials of the
                   same training participant with different ratings (at most 2,000 pairs per
                   participant, random orientation), high when above the participant's median
  ridge            ridge regression (alpha = 1) of the person-centred rating, same decision rule
Splits: participants (primary: the situation of the organisers' held-out participants) and
participants_videos. Scores: balanced accuracy with a 95 % interval from resampling participants;
fold-wise AUC of the continuous score. Paired differences of balanced accuracy on the same trials,
with an interval and a two-sided p-value from the same resampling.
Planned comparisons:
  1. guard: order alone against chance; heart_eda_order against order; heart_eda_order against
     heart_eda (logistic). If order alone does as well as heart_eda, the delivered score may come
     from the order of the videos, not from the body.
  2. shape: heart_shape against heart_eda (logistic).
  3. learning: logistic_median against logistic (the decision rule alone), then pairwise and ridge
     against logistic_median, on heart_eda and on heart_shape.
Candidate for the delivered model: among the physiology sets (heart_eda, heart_shape; order is not
physiology and stays out) and the four methods, the one with the largest paired gain over the
delivered model (heart_eda, logistic) on the split `participants`, if the 95 % interval of that gain
is above zero; otherwise the delivered model stays. This is stricter than the half-point rule of
deliver/model.py because several alternatives are tried at once.

    python analysis/improve.py --sessions out/confirmation --split config/split_v1.json
        --out out/confirmation/improve.json
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
import confirm  # noqa: E402
from cor.signals import accepted_rr  # noqa: E402
from decode import centre, fold_auc, prepare, score, splits  # noqa: E402

SHAPE = ("hrs_early", "hrs_late", "hrs_min", "hrs_min_time", "hrs_max", "hrs_log_rmssd")
PRE_S, POST_S, GRID_HZ, MIN_BEATS = 5, 10, 4, 8
SETS = {"order": ("order",), "heart_eda": ("dhr", "eda"), "heart_eda_order": ("dhr", "eda", "order"),
        "heart_shape": (*SHAPE, "eda"), "heart_shape_order": (*SHAPE, "eda", "order")}
PHYSIOLOGY = ("heart_eda", "heart_shape")
METHODS = ("logistic", "logistic_median", "pairwise", "ridge")
SCHEMES = ("participants", "participants_videos")
DELIVERED = ("heart_eda", "logistic")
MAX_PAIRS = 2000


def cardiac_shape(t_peaks: np.ndarray, onsets: np.ndarray) -> pd.DataFrame:
    """The SHAPE measures of the heart-rate response to each onset (NaN when they cannot be computed)."""
    end, rr = accepted_rr(np.asarray(t_peaks, float))
    hr = 60.0 / rr if rr.size else rr
    mid = end - rr / 2                                   # an interval tells the rate around its middle
    rows = []
    for on in np.asarray(onsets, float):
        m = (mid >= on - PRE_S - 1.5) & (mid <= on + POST_S + 1.5)
        grid = on + np.arange(-PRE_S, POST_S, 1 / GRID_HZ) + 0.5 / GRID_HZ
        if m.sum() < MIN_BEATS or on < PRE_S or mid[m][0] > grid[0] + 1.5 or mid[m][-1] < grid[-1] - 1.5:
            rows.append(dict.fromkeys(SHAPE, np.nan))
            continue
        second = np.interp(grid, mid[m], hr[m]).reshape(-1, GRID_HZ).mean(axis=1)
        change = second[PRE_S:] - second[:PRE_S].mean()
        k = np.flatnonzero((end >= on) & (end < on + POST_S))
        consecutive = k[1:][np.abs(end[k[1:]] - end[k[:-1]] - rr[k[1:]]) < 1e-3]
        diffs = 1000 * (rr[consecutive] - rr[consecutive - 1])
        rows.append({"hrs_early": change[:5].mean(), "hrs_late": change[5:].mean(), "hrs_min": change.min(),
                     "hrs_min_time": float(np.argmin(change)) + 0.5, "hrs_max": change.max(),
                     "hrs_log_rmssd": float(np.log(np.sqrt(np.mean(diffs ** 2)))) if len(diffs) >= 2 and
                     np.any(diffs) else np.nan})
    return pd.DataFrame(rows, columns=list(SHAPE))


def median_split(score_: np.ndarray, group: np.ndarray) -> np.ndarray:
    """1 where the score is above the median of its group, else 0."""
    out = np.zeros(len(score_), int)
    for g in pd.unique(group):
        m = group == g
        out[m] = score_[m] > np.median(score_[m])
    return out


def pairs(who: np.ndarray, arousal: np.ndarray, rows: np.ndarray, cap: int = MAX_PAIRS,
          rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pairs (i, j) of rows of the same participant with different ratings; label 1 when i is rated higher."""
    rng = rng or np.random.default_rng(0)
    first, second = [], []
    for g in pd.unique(who[rows]):
        r = rows[who[rows] == g]
        a, b = np.triu_indices(len(r), 1)
        keep = arousal[r[a]] != arousal[r[b]]
        a, b = r[a[keep]], r[b[keep]]
        if len(a) > cap:
            pick = rng.choice(len(a), cap, replace=False)
            a, b = a[pick], b[pick]
        flip = rng.random(len(a)) < 0.5
        first.append(np.where(flip, b, a))
        second.append(np.where(flip, a, b))
    i, j = (np.concatenate(x) if x else np.empty(0, int) for x in (first, second))
    return i, j, (arousal[i] > arousal[j]).astype(int)


def predict(data: pd.DataFrame, features: Sequence[str], scheme: str, method: str, seed: int = 0) -> dict:
    """Out-of-fold decision (0/1), continuous score and test fold of every row."""
    d = centre(data.reset_index(drop=True), features)
    x, y = d[list(features)].to_numpy(float), d.y.to_numpy(float)
    who, videos = d.participant_id.to_numpy(), d.video.to_numpy()
    arousal, rating = d.arousal.to_numpy(float), d.arousal_c.to_numpy(float)
    decision, value, fold = np.zeros(len(y), int), np.zeros(len(y)), np.full(len(y), -1)
    rng = np.random.default_rng(seed)
    for k, (train, test) in enumerate(splits(scheme, who, videos, y, seed)):
        fold[test] = k
        if method in ("logistic", "logistic_median"):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced"))
            s = m.fit(x[train], y[train]).predict_proba(x[test])[:, 1]
        elif method == "pairwise":
            scaler = StandardScaler().fit(x[train])
            z = scaler.transform(x)
            i, j, label = pairs(who, arousal, train, rng=rng)
            m = LogisticRegression(C=1.0, max_iter=1000, fit_intercept=False).fit(z[i] - z[j], label)
            s = z[test] @ m.coef_[0]
        elif method == "ridge":
            m = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            s = m.fit(x[train], rating[train]).predict(x[test])
        else:
            raise ValueError(f"unknown method {method!r}")
        value[test] = s
        decision[test] = (s > 0.5) if method == "logistic" else median_split(s, who[test])
    return {"decision": decision, "score": value, "fold": fold}


def summarise(y: np.ndarray, out: dict, who: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    s = score(y, out["decision"].astype(float), who, out["score"], n_boot, seed)
    return {"n_trials": s["n_trials"], "n_participants": s["n_participants"], "balanced_accuracy": s["balanced_accuracy"],
            "ci": s["ci"], "auc": fold_auc(y, out["score"], out["fold"]), "share_high_predicted": float(out["decision"].mean())}


def paired_p(y: np.ndarray, a: dict, b: dict, who: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    """Balanced accuracy of a minus that of b on the same trials: interval and two-sided p from resampling participants."""
    codes, ids = pd.factorize(who)
    draws = np.random.default_rng(seed).integers(0, len(ids), (n_boot, len(ids)))

    def ba(decision, pick):
        hit = decision.astype(int) == y.astype(int)
        tp, pos, tn, neg = (pick(np.bincount(codes, (y == c) * w, len(ids))) for c in (1, 0) for w in (hit, 1.0))
        with np.errstate(invalid="ignore", divide="ignore"):
            return 0.5 * (tp / pos + tn / neg)

    whole, boot = (lambda v: v.sum()), (lambda v: v[draws].sum(axis=1))
    diff = ba(a["decision"], boot) - ba(b["decision"], boot)
    p = min(1.0, max(2 * min(np.mean(diff <= 0), np.mean(diff >= 0)), 1 / n_boot))
    return {"difference": float(ba(a["decision"], whole) - ba(b["decision"], whole)),
            "ci": tuple(float(v) for v in np.nanpercentile(diff, [2.5, 97.5])), "p": float(p),
            "auc_difference": float(fold_auc(y, a["score"], a["fold"]) - fold_auc(y, b["score"], b["fold"]))}


def run(trials: pd.DataFrame, n_boot: int = 2000, schemes: Sequence[str] = SCHEMES, seed: int = 0) -> dict:
    union = sorted({c for cols in SETS.values() for c in cols})
    data = trials.dropna(subset=[*union, "y", "arousal", "arousal_c", "video"]).reset_index(drop=True)
    y, who = data.y.to_numpy(float), data.participant_id.to_numpy()
    out = {"n_trials": int(len(data)), "n_participants": int(data.participant_id.nunique()), "comparisons": {}}
    chance = {"decision": np.zeros(len(y), int), "score": np.zeros(len(y)), "fold": np.zeros(len(y))}
    for scheme in schemes:
        got = {(s, m): predict(data, cols, scheme, m, seed) for s, cols in SETS.items() for m in METHODS}
        out[scheme] = {s: {m: summarise(y, got[s, m], who, n_boot, seed) for m in METHODS} for s in SETS}

        def vs(a, b):
            return paired_p(y, got[a], got[b] if b != "chance" else chance, who, n_boot, seed)

        comp = {"order_vs_chance": vs(("order", "logistic"), "chance"),
                "heart_eda_vs_chance": vs(("heart_eda", "logistic"), "chance"),
                "heart_eda_order_vs_order": vs(("heart_eda_order", "logistic"), ("order", "logistic")),
                "heart_eda_order_vs_heart_eda": vs(("heart_eda_order", "logistic"), ("heart_eda", "logistic")),
                "heart_shape_vs_heart_eda": vs(("heart_shape", "logistic"), ("heart_eda", "logistic"))}
        for s in PHYSIOLOGY:
            comp[f"logistic_median_vs_logistic_{s}"] = vs((s, "logistic_median"), (s, "logistic"))
            for m in ("pairwise", "ridge"):
                comp[f"{m}_vs_logistic_median_{s}"] = vs((s, m), (s, "logistic_median"))
        comp["against_delivered"] = {f"{s}/{m}": vs((s, m), DELIVERED) for s in PHYSIOLOGY for m in METHODS
                                     if (s, m) != DELIVERED}
        out["comparisons"][scheme] = comp
    primary = out["comparisons"][schemes[0]]["against_delivered"]
    winners = {k: v["difference"] for k, v in primary.items() if v["ci"][0] > 0}
    out["candidate"] = {"delivered": "/".join(DELIVERED), "scheme": schemes[0],
                        "choice": max(winners, key=winners.get) if winners else "/".join(DELIVERED),
                        "gains_above_zero": winners}
    return out


def add_shape(trials: pd.DataFrame, folder: Path) -> tuple[pd.DataFrame, dict]:
    """Trials with the SHAPE measures from the stored beat times (NaN where dhr is missing)."""
    if clash := [c for c in SHAPE if c in trials]:
        raise ValueError(f"the trials already hold columns named like the shape measures: {clash}")
    parts = []
    for session, g in trials.groupby("session", sort=False):
        path = Path(folder) / f"{session}.beats.npy"
        beats = np.load(path) if path.exists() else np.empty(0)
        parts.append(cardiac_shape(beats, g.onset.to_numpy()).set_index(g.index))
    shape = pd.concat(parts).reindex(trials.index)
    t = trials.join(shape)
    t.loc[t.dhr.isna(), list(SHAPE)] = np.nan
    return t, {"trials_with_dhr": int(t.dhr.notna().sum()), "trials_with_shape": int(t[list(SHAPE)].notna().all(axis=1).sum())}


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sessions", required=True, help="folder holding sessions/")
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    a = p.parse_args(argv)
    trials, _ = prepare(a.sessions, a.split, a.participants, no_extra=True)
    trials, counts = add_shape(trials, Path(a.sessions) / "sessions")
    results = {"status": "complete", "exploratory": True, "code_version": confirm.code_version(), "seed": a.seed,
               "counts": counts, **run(trials, seed=a.seed)}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
