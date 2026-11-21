"""The combined model, delivered by the rule of analysis/stack.py (decision of 19 November 2026).

On the training participants, the combined candidate of analysis/stack.py beat the delivered blend
on seeds 1 to 5 and again on seeds 6 to 10, each interval excluding zero (docs/RESULTATS.md). It is
the mean of four models, then a shift by the median of the session:
  fusion    the alignment of the four signals (deliver/fusion.py), five members, two-class regression;
  body      the same alignment where the heart, the respiration and the skin are read first by the
            frozen pre-trained encoders (deliver/body.py) and the negatives come from every session of
            the batch except the same video; five members, two-class regression;
  logistic  the regression on the 24 per-trial measures (`blend` of deliver/fusion.py);
  boosting  gradient-boosted trees on the same measures, centred within the participant;
  then      p - median of the session + 0.5 (analysis/threshold.shift), no rating used.
Since 21 November 2026 (decision of the author, no rule met: analysis/stack.py --position), the
measures of `logistic` and `boosting` include `place`, the rank of the trial's onset in its session
divided by the number of trials minus one (0 first, 1 last; `place` below), from the recording only.
A trial missing a model gets the mean of the models it has; a trial with none is left to the
delivered path. Trained by deliver/train_combined.py; predictions by deliver/predict.py.

Files: deliver/combined_model.npz (the encoders and regressions, `f<k>.` and `b<k>.`, and `meta`) and
deliver/combined_boosting.pkl (the trees, scikit-learn). No participant data.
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
from decode import centre  # noqa: E402
from deliver import fusion  # noqa: E402

MODEL_FILE = ROOT / "deliver" / "combined_model.npz"
BOOSTING_FILE = ROOT / "deliver" / "combined_boosting.pkl"
GROUPS = {"fusion": "f", "body": "b"}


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
         boosting_path: Path = BOOSTING_FILE) -> None:
    arrays = {f"{GROUPS[g]}{k}.{name}": v for g, members in (("fusion", fusion_members), ("body", body_members))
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
    with open(boosting_path, "rb") as f:      # our own file, written by deliver/train_combined.py in this repository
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


def stacked(members: dict[str, np.ndarray], session: np.ndarray) -> np.ndarray:
    """Mean of the models each trial has, then shifted by the median of its session; NaN without any model."""
    from threshold import shift
    p = np.vstack(list(members.values()))
    n = np.isfinite(p).sum(0)
    mean = np.where(n > 0, np.nansum(p, 0) / np.maximum(n, 1), np.nan)
    out = np.full(len(mean), np.nan)
    ok = np.isfinite(mean)
    if ok.any():
        out[ok] = np.clip(shift(mean[ok], np.asarray(session)[ok]), 0.0, 1.0)
    return out


def predict(model: dict, table: pd.DataFrame, win: dict, usable: np.ndarray, body_win: dict,
            body_usable: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The probability of the combined model for every row of `table` (one row per trial, with
    `participant_id`, `session` and the measures), and that of each of its four models."""
    who = table.participant_id.to_numpy()
    blend = model["meta"]["blend"]
    members = {"fusion": fusion.predict_windows(model["fusion"], win, usable, who),
               "body": fusion.predict_windows(model["body"], body_win, body_usable, who),
               "logistic": fusion.measures_proba(blend, table),
               "boosting": boosting_proba(model["boosting"], list(blend["features"]), table)}
    return stacked(members, table.session.to_numpy()), members
