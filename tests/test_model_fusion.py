"""Tests of model/fusion.py (the numpy encoders of the combined model), simulated data only."""
import json
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT

torch = pytest.importorskip("torch")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
from align import Encoder  # noqa: E402
from model import fusion  # noqa: E402
from fusion import MODALITIES, all_windows  # noqa: E402
from test_fusion import table  # noqa: E402


def encoders(seed=0):
    torch.manual_seed(seed)
    return {m: Encoder(20, 3, 1) if m == "brain" else Encoder(1, 7, 2) for m in MODALITIES}


def state(enc):
    return {f"{m}.{k}": v.numpy() for m, e in enc.items() for k, v in e.state_dict().items()}


def test_the_numpy_encoders_give_what_torch_gives():
    enc, rng = encoders(), np.random.default_rng(0)
    win = {"brain": rng.standard_normal((7, 20, 14)).astype("float32"),
           **{m: rng.standard_normal((7, 1, 60)).astype("float32") for m in MODALITIES[1:]}}
    weights = state(enc)
    for m in MODALITIES:
        with torch.no_grad():
            want = enc[m].eval()(torch.from_numpy(win[m])).numpy()
        assert np.allclose(fusion.encode(weights, m, win[m]), want, atol=1e-5)
    assert fusion.embed(weights, win).shape == (7, 4 * 32)


def test_predict_windows_uses_no_rating_and_leaves_an_unusable_trial_empty():
    trials, sessions = table(6, True)
    trials, win, usable = all_windows(trials, sessions)
    m = {**state(encoders()), "scaler_mean": np.zeros(128), "scaler_scale": np.ones(128),
         "coef": np.random.default_rng(0).standard_normal(128), "intercept": 0.0}
    usable[4] = False
    p = fusion.predict_windows(m, win, usable, trials.participant_id.to_numpy())
    assert np.isnan(p[4]) and np.isfinite(np.delete(p, 4)).all() and ((p > 0) & (p < 1))[usable].all()
    assert np.isnan(fusion.predict_windows(m, win, np.zeros(len(usable), bool), trials.participant_id.to_numpy())).all()
