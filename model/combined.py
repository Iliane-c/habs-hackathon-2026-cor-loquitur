"""The combined model, delivered by the rule of analysis/representation/stack.py (decision of 19 November 2026).

On the training participants it beat the blend delivered before on seeds 1 to 5 and again on seeds 6
to 10, each interval excluding zero (docs/RESULTS.md). It is the mean of six models, then a shift by
the median of the session:
  fusion    the alignment of the four signals (model/fusion.py), five members, two-class regression;
  body      the same alignment where heart, respiration and skin are read first by the frozen
            pre-trained encoders (model/body.py), negatives from every session of the batch except the
            same video; five members, two-class regression;
  jepa      five members whose encoders are trained on the recordings of `fusion` by the joint-embedding
            predictive objective of analysis/representation/jepa.py (160 epochs), then the weighted
            two-class regression on the peak-end summary of its windows;
  flow      five members whose encoders are trained by conditional flow matching between the signals, with
            the loss of `fusion` added (analysis/representation/flow.py --flow-contrast, test 60, 160 epochs,
            the body read 6 s after the brain as for `jepa`), then the weighted regression;
  logistic  the regression on the per-trial measures (`blend` of model/fusion.py; 19 since the eye data
            was withdrawn on 25 November 2026, 22 since the muscle seen in the EEG was added on
            28 November 2026);
  boosting  gradient-boosted trees on the same measures, centred within the participant;
  then      the shrunk session shift below (analysis/measures/threshold.py), no rating used.

Seven changes were delivered by decision of the author, no rule met (21-24 Nov: `place`, the shift shrunk
by the session's size, the smoothing with neighbouring trials, the peak-end summary, the fifth model
`jepa`; 30 Nov: the sixth model `flow`, whose test did not meet its rule; 1 Dec: the peak-end summary in `jepa`
and `flow`, test 61, rule not met); each one, with its test on seeds 1 to 5 and 6 to 10, is in the table of model/MODEL_CARD.md.
A trial missing a model gets the mean of the models it has; a trial with none is left to the delivered
path. Trained by model/train_combined.py; predictions by model/predict.py.

Files: model/combined_model.npz (the encoders and regressions, `f<k>.`, `b<k>.` and `j<k>.`, and `meta`)
and model/combined_boosting.pkl (the trees, scikit-learn). No participant data.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
from decode import centre  # noqa: E402
from model import fusion  # noqa: E402

MODEL_FILE = ROOT / "model" / "combined_model.npz"
BOOSTING_FILE = ROOT / "model" / "combined_boosting.pkl"
GROUPS = {"fusion": "f", "body": "b", "jepa": "j", "flow": "w"}


PLACE = "place"


def place(onset: np.ndarray, session: np.ndarray) -> np.ndarray:
    """Rank of each onset in its session over the number of trials minus one (0 first, 1 last); NaN
    without an onset. No video and no rating is read."""
    onset = np.asarray(onset, float)
    s = pd.Series(onset).where(np.isfinite(onset))
    g = s.groupby(pd.Series(np.asarray(session)))
    r = g.rank(method="first").to_numpy() - 1
    n = g.transform("count").to_numpy()
    return np.where(np.isfinite(r), np.where(n > 1, r / np.maximum(n - 1, 1), 0.5), np.nan)


def save(fusion_members: list, body_members: list, boosting, meta: dict, path: Path = MODEL_FILE,
         boosting_path: Path = BOOSTING_FILE, jepa_members: list = (), flow_members: list = ()) -> None:
    groups = (("fusion", fusion_members), ("body", body_members), ("jepa", jepa_members), ("flow", flow_members))
    arrays = {f"{GROUPS[g]}{k}.{name}": v for g, members in groups
              for k, (w, lg) in enumerate(members) for name, v in fusion._arrays(w, lg).items()}
    np.savez_compressed(path, meta=np.array(json.dumps(meta, ensure_ascii=False)), **arrays)
    with open(boosting_path, "wb") as f:
        pickle.dump(boosting, f)


def load(path: Path = MODEL_FILE, boosting_path: Path = BOOSTING_FILE) -> dict:
    with np.load(path, allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files}
    model = {"meta": json.loads(str(arrays.pop("meta")))}
    for g, p in GROUPS.items():
        ks = sorted({int(k.split(".", 1)[0][1:]) for k in arrays if k.startswith(p) and k.split(".", 1)[0][1:].isdigit()})
        model[g] = {"members": [{k.split(".", 1)[1]: v for k, v in arrays.items() if k.startswith(f"{p}{i}.")}
                                for i in ks]}
        for m in model[g]["members"]:
            m["intercept"] = float(m["intercept"])
    with open(boosting_path, "rb") as f:      # our own file, written by model/train_combined.py in this repository
        model["boosting"] = pickle.load(f)
    return model


def boosting_proba(boosting, features: list, table: pd.DataFrame) -> np.ndarray:
    """Probability of the trees; NaN for a trial without every measure (centred as at training)."""
    p = np.full(len(table), np.nan)
    ok = table[features].notna().all(axis=1).to_numpy()
    if ok.any():
        x = centre(table.loc[ok, ["participant_id", *features]].astype({c: float for c in features}), features)
        p[ok] = boosting.predict_proba(x[features].to_numpy(float))[:, 1]
    return p


SHRINK_K = 32
SMOOTH, MAX_GAP = 0.1, 120.0


def neighbours(p: np.ndarray, onset: np.ndarray, session: np.ndarray, max_gap: float = MAX_GAP) -> np.ndarray:
    """Mean p of the previous and next trial of the same session by onset, a neighbour more than
    `max_gap` s away (or without an onset) not used; its own p without any neighbour."""
    out = p.copy()
    for s_ in pd.unique(session):
        idx = np.flatnonzero((session == s_) & np.isfinite(onset))
        idx = idx[np.argsort(onset[idx], kind="stable")]
        if len(idx) < 2:
            continue
        q = p[idx]
        prev, nxt = np.r_[np.nan, q[:-1]], np.r_[q[1:], np.nan]
        gap = np.diff(onset[idx])
        prev[1:][gap > max_gap] = np.nan
        nxt[:-1][gap > max_gap] = np.nan
        both = np.vstack([prev, nxt])
        has = np.isfinite(both).any(0)
        out[idx[has]] = np.nanmean(both[:, has], 0)
    return out


def shrunk_shift(p: np.ndarray, who: np.ndarray, session: np.ndarray, k: float = SHRINK_K) -> np.ndarray:
    """p - (m_part - 0.5) - n / (n + k) * (m_sess - m_part); k = 0 is the full shift by the session."""
    s = pd.Series(p)
    m_part = s.groupby(pd.Series(who)).transform("median").to_numpy()
    by = s.groupby(pd.Series(session))
    m_sess, n = by.transform("median").to_numpy(), by.transform("size").to_numpy(float)
    return p - (m_part - 0.5) - n / (n + k) * (m_sess - m_part)


def stacked(members: dict[str, np.ndarray], session: np.ndarray, who: np.ndarray | None = None,
            onset: np.ndarray | None = None) -> np.ndarray:
    """Mean of the models each trial has, smoothed with its neighbours (with `onset`), then shifted by
    its session, shrunk by the session's size (`shrunk_shift`; the full shift without `who`); NaN
    without any model."""
    from threshold import shift
    p = np.vstack(list(members.values()))
    n = np.isfinite(p).sum(0)
    mean = np.where(n > 0, np.nansum(p, 0) / np.maximum(n, 1), np.nan)
    out = np.full(len(mean), np.nan)
    ok = np.isfinite(mean)
    if ok.any():
        sess, m = np.asarray(session)[ok], mean[ok]
        if onset is not None:
            m = (1 - SMOOTH) * m + SMOOTH * neighbours(m, np.asarray(onset, float)[ok], sess)
        moved = shift(m, sess) if who is None else shrunk_shift(m, np.asarray(who)[ok], sess)
        out[ok] = np.clip(moved, 0.0, 1.0)
    return out


def predict(model: dict, table: pd.DataFrame, win: dict, usable: np.ndarray, body_win: dict,
            body_usable: np.ndarray, moved: list[dict] | None = None, body_moved: list[dict] | None = None,
            jepa_win: dict | None = None, jepa_moved: list[dict] | None = None
            ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The probability of the combined model for every row of `table` (one row per trial, with
    `participant_id`, `session` and the measures), and that of each of its models (four, five with
    `jepa`, six with `flow`). `moved`, `body_moved`: the windows moved by fusion.PEAK_END_SHIFTS, used when `meta` holds
    `peak_end`. `jepa_win`: the windows of `jepa` when
    its meta holds `lag_s` (inputs.lagged_windows: the body read lag_s s after the brain), required then.
    `jepa_moved`: those windows moved by fusion.PEAK_END_SHIFTS, read by `jepa` and `flow` when their meta
    holds `peak_end` (30 November 2026), required then."""
    if "peak_end" not in model["meta"]:
        moved = body_moved = None
    who = table.participant_id.to_numpy()
    blend = model["meta"]["blend"]
    members = {"fusion": fusion.predict_windows(model["fusion"], win, usable, who, moved),
               "body": fusion.predict_windows(model["body"], body_win, body_usable, who, body_moved),
               "logistic": fusion.measures_proba(blend, table),
               "boosting": boosting_proba(model["boosting"], list(blend["features"]), table)}
    if model.get("jepa", {}).get("members"):
        lag = model["meta"].get("jepa", {}).get("lag_s", 0)
        assert not lag or jepa_win is not None, "this jepa reads the body lag_s s after the brain: give jepa_win"
    for g in ("jepa", "flow"):                        # flow is trained on the windows of jepa, the same lag
        if not model.get(g, {}).get("members"):
            continue
        lag = model["meta"].get("jepa", {}).get("lag_s", 0)
        assert not lag or jepa_win is not None, f"this {g} reads the body lag_s s after the brain: give jepa_win"
        peak = model["meta"].get(g, {}).get("peak_end", False)
        assert not peak or jepa_moved is not None, f"this {g} reads the peak-end summary: give jepa_moved"
        members[g] = fusion.predict_windows(model[g], jepa_win if lag else win, usable, who,
                                            jepa_moved if peak else None)
    onset = table.onset.to_numpy(float) if "onset" in table else None
    return stacked(members, table.session.to_numpy(), who, onset), members
