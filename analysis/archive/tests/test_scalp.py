"""Tests of analysis/archive/analysis/scalp.py: the multimodal model with the band power of every electrode."""
import sys

import numpy as np
import pytest

from conftest import ROOT

pytest.importorskip("torch")
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "analysis" / "archive" / "analysis"))
from inputs import POST  # noqa: E402
from scalp import load_scalp, run, scalp_input  # noqa: E402
from test_fusion import table  # noqa: E402

NAMES = ["Fz", "Cz", "Pz", "Oz"]


def test_scalp_input_z_scores_each_band_and_electrode_in_the_reference_order():
    rng = np.random.default_rng(0)
    logpow = rng.standard_normal((5, 3, 200)) * 2 + 7
    logpow[:, 1] = np.nan                                             # a dead electrode
    x = scalp_input(logpow, ["Pz", "Cz", "Fz"], NAMES)
    assert x.shape == (200, 5 * 4) and x.dtype == np.float32 and np.isfinite(x).all()
    block = x.reshape(200, 5, 4)                                      # time x band x electrode
    assert np.allclose(block[:, :, 0].mean(0), 0, atol=1e-5) and np.allclose(block[:, :, 0].std(0), 1, atol=1e-3)
    want = (logpow[2, 2] - logpow[2, 2].mean()) / logpow[2, 2].std()
    assert np.allclose(block[:, 2, 0], want, atol=1e-4)               # Fz was third in the file, first in the reference
    assert (block[:, :, 1] == 0).all() and (block[:, :, 3] == 0).all()   # dead, and absent from the file


def test_load_scalp_replaces_the_brain_input_and_drops_a_session_without_file(tmp_path):
    rng = np.random.default_rng(1)
    sessions = [{"session": "P001_day-1", "clean": np.zeros((120, 20), "float32"), "h": 1},
                {"session": "P002_day-1", "clean": np.zeros((90, 20), "float32"), "h": 2}]
    np.savez_compressed(tmp_path / "P001_day-1.chan.npz", logpow=rng.standard_normal((5, 4, 120)).astype("float16"),
                        electrodes=np.array(NAMES), bands=np.array(list("abcde")), t=np.arange(1.0, 121))
    kept, scalp = load_scalp(tmp_path, sessions)
    assert [s["session"] for s in kept] == ["P001_day-1"] and kept[0]["clean"].shape == (120, 20)
    assert scalp[0]["clean"].shape == (120, 20) and scalp[0]["h"] == 1 and scalp[0]["clean"].std() > 0.5


def scalp_of(sessions, trials, informative, seed=0):
    """62 electrodes x 5 bands of noise; the effect of each trial sits on one electrode only."""
    rng = np.random.default_rng(seed)
    out = []
    for s in sessions:
        x = rng.standard_normal((len(s["clean"]), 310)).astype("float32")
        effect = trials.arousal_c[trials.session == s["session"]].to_numpy()
        if informative:
            for a, e in zip(s["onset"].astype(int), effect):
                x[a:a + POST, 7::62] += 2 * e
        out.append({**s, "clean": x})
    return out


def test_run_scores_both_brain_inputs_on_the_same_trials_and_applies_the_rule():
    trials, sessions = table(20, False)                               # nothing in the four regions or the body
    res = run(trials, sessions, scalp_of(sessions, trials, True), summaries=("dhr", "eda", "s3"), epochs=10, n_boot=200)
    m = res["models"]
    assert set(m) == {"brain", "fusion", "brain_scalp", "fusion_scalp"}
    assert len({v["n_trials"] for v in m.values()}) == 1 and m["fusion"]["n_trials"] == 600
    assert m["brain_scalp"]["balanced_accuracy"] > 0.65 and abs(m["brain"]["balanced_accuracy"] - 0.5) < 0.08
    assert set(res["differences"]) == {"fusion_scalp_minus_fusion", "brain_scalp_minus_brain"}
    assert res["differences"]["brain_scalp_minus_brain"]["ci"][0] > 0
    assert isinstance(res["rule"]["replace_the_delivered_fusion"], bool) and res["n_brain_inputs"] == [20, 310]


def test_run_keeps_the_delivered_fusion_when_the_scalp_adds_nothing():
    trials, sessions = table(20, False, seed=1)
    res = run(trials, sessions, scalp_of(sessions, trials, False), summaries=("dhr", "eda", "s3"), epochs=3, n_boot=200)
    assert res["rule"]["replace_the_delivered_fusion"] is False
