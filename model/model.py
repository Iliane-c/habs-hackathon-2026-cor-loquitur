"""The last fallback (heart and skin): each signal centred within its participant, then a logistic regression.

It is the model evaluated by analysis/measures/decode.py under the protocol `personal`, fitted once on all
the training trials: same target (is the video rated above the participant's own median
arousal?), same z-scoring within each participant (no rating used), same logistic regression
(C = 1, balanced class weights) after a standard scaling. Physiology only: the video is not used
(decision of 12 November 2026), so the score says what the body tells, not what the video is.

Rule for the signals, written on 12 November 2026 before the full pass of analysis/measures/decode.py:
among the sets of signals evaluated there, the one with the highest balanced accuracy for the
logistic model on whole participants left out (split `participants`, the situation of the
organisers' held-out participants); a set within half a point of the best is preferred when it
has fewer signals (fewer sensors that can fail, faster to compute).

At prediction time a signal missing in a trial is replaced by the participant's mean (0 after
centring); a trial with no signal at all gets the trivial answer 0.5.
"""
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
from decode import centre  # noqa: E402

MODEL_FILE = ROOT / "model" / "arousal_model.json"
SCHEME = "participants"
TIE = 0.005
ID = ("participant_id", "day", "start_marker", "video")


def choose(decode: dict, scheme: str = SCHEME, tie: float = TIE) -> dict:
    """The set of signals given by the rule, from the results of analysis/measures/decode.py."""
    scores = {name: r[scheme]["logistic"]["balanced_accuracy"] for name, r in decode["own"].items()}
    best = max(scores, key=scores.get)
    close = [name for name, s in scores.items() if scores[best] - s < tie]
    pick = min(close, key=lambda name: (len(decode["sets"][name]), -scores[name]))
    return {"set": pick, "features": list(decode["sets"][pick]), "best": best, "scheme": scheme, "tie": tie,
            "scores": scores, "ci": list(decode["own"][pick][scheme]["logistic"]["ci"])}


def fit(trials: pd.DataFrame, features: Sequence[str], target: str = "y") -> dict:
    """The model fitted on the trials that have every signal and a target, as plain numbers."""
    data = centre(trials.dropna(subset=[*features, target]).reset_index(drop=True), features)
    x, y = data[list(features)].to_numpy(float), data[target].to_numpy(float)
    scaler = StandardScaler().fit(x)
    lr = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced").fit(scaler.transform(x), y)
    return {"features": list(features), "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
            "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]), "n_trials": int(len(data)),
            "n_participants": int(data.participant_id.nunique())}


def predict(model: dict, trials: pd.DataFrame) -> pd.DataFrame:
    """Probability that each trial is rated above its participant's median arousal; uses no rating."""
    f = model["features"]
    present = trials[f].notna().sum(axis=1).to_numpy()
    x = centre(trials, f)[f].to_numpy(float)
    z = (x - np.asarray(model["scaler_mean"])) / np.asarray(model["scaler_scale"])
    p = np.where(present > 0, expit(z @ np.asarray(model["coef"]) + model["intercept"]), 0.5)
    out = trials[[c for c in ID if c in trials]].reset_index(drop=True)
    return out.assign(p_high_arousal=p, high_arousal=(p > 0.5).astype(int), n_signals=present)


def save(model: dict, path: Path = MODEL_FILE) -> None:
    Path(path).write_text(json.dumps(model, indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def load(path: Path = MODEL_FILE) -> dict:
    if not Path(path).exists():
        raise ValueError(f"no model at {path}: run model/train.py first")
    return json.loads(Path(path).read_text(encoding="utf-8"))
