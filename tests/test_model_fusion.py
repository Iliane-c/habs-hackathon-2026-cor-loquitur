"""Tests of model/fusion.py and of the trial windows it reads, simulated data only."""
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
from fusion import BODY_FS, MODALITIES, POST, PRE, all_windows, trial_windows  # noqa: E402


def session(pid="P000", n_trials=30, seed=0, effect=None):
    """A session of noise; `effect` (one value per trial) is added to every signal during the video."""
    rng = np.random.default_rng(seed)
    T = n_trials * 22 + 30
    onset = 10 + 22 * np.arange(n_trials)
    fast = {k: rng.standard_normal(T * BODY_FS) for k in ("h", "resp", "eda")}
    clean = rng.standard_normal((T, 20))
    for a, e in zip(onset, np.zeros(n_trials) if effect is None else effect):
        clean[a:a + POST] += e
        for v in fast.values():
            v[a * BODY_FS:(a + POST) * BODY_FS] += e
    return {"pid": pid, "session": f"{pid}_day-1", "onset": onset.astype(float), "clean": clean.astype("float32"),
            "bad": np.zeros(T * BODY_FS, bool), "eda_bad": np.zeros(T * BODY_FS, bool),
            **{k: v.astype("float32") for k, v in fast.items()}}


def test_trial_windows_cover_the_seconds_before_the_video_and_the_video_only():
    s = session()
    s["clean"][:] = np.arange(len(s["clean"]))[:, None]
    s["h"][:] = np.arange(len(s["h"])) / BODY_FS
    win, ok = trial_windows(s, s["onset"])
    assert ok.all() and set(win) == set(MODALITIES)
    assert win["brain"].shape == (30, 20, PRE + POST - 1) and win["heart"].shape == (30, 1, (PRE + POST) * BODY_FS)
    a = int(s["onset"][3])
    assert win["brain"][3, 0, 0] == a - PRE and win["brain"][3, 0, -1] == a + POST - 2     # row j covers j..j+2 s
    assert win["heart"][3, 0, 0] == a - PRE and win["heart"][3, 0, -1] == a + POST - 1 / BODY_FS


def test_trial_windows_drop_a_trial_at_an_edge_or_on_an_unusable_sample():
    s = session()
    a = int(s["onset"][5])
    s["bad"][(a + 2) * BODY_FS] = True
    s["eda_bad"][(int(s["onset"][7]) - 1) * BODY_FS] = True
    onsets = np.concatenate([[2.0], s["onset"], [len(s["clean"]) - 3.0]])
    win, ok = trial_windows(s, onsets)
    assert list(np.flatnonzero(~ok)) == [0, 6, 8, 31]
    assert len(win["eda"]) == len(onsets) and np.isfinite(win["eda"]).all()


def table(n_people, informative, seed=0):
    rng = np.random.default_rng(seed)
    sessions, rows = [], []
    for p in range(n_people):
        effect = rng.standard_normal(30)
        s = session(f"P{p:03d}", seed=seed * 1000 + p, effect=effect if informative else None)
        sessions.append(s)
        rows.append(pd.DataFrame({"participant_id": s["pid"], "session": s["session"], "onset": s["onset"],
                                  "video": [f"v{k}" for k in rng.permutation(30)],
                                  "y": (effect > np.median(effect)).astype(float), "arousal_c": effect,
                                  "dhr": rng.standard_normal(30), "eda": rng.standard_normal(30),
                                  "s3": informative * effect + 2 * rng.standard_normal(30)}))
    return pd.concat(rows, ignore_index=True), sessions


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
