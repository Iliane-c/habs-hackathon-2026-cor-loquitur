"""Tests of analysis/representation/body_encoders.py: simulated data only, a stand-in for the pre-trained encoders (no weights read)."""
import sys

import numpy as np
import pytest

from conftest import ROOT

torch = pytest.importorskip("torch")
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import pretrain  # noqa: E402
from body_encoders import (GENERAL, LENGTH, SIZE, attach, compare, dense_general, dense_with, embedder,  # noqa: E402
                           trial_body, trial_general)
from fusion import MODALITIES, all_windows  # noqa: E402
from heart_encoder import SIZE as HEART_SIZE  # noqa: E402
from test_fusion import session, table  # noqa: E402
from test_heart_encoder import with_hub  # noqa: E402
from test_longer import runs  # noqa: E402


class Model:
    """Reads what it is given: the mean, the first, the last value and the length, then fixed mixtures of them."""

    def __call__(self, x):
        assert x.shape[1:] == (1, LENGTH)
        basis = torch.stack([x.mean((1, 2)), x[:, 0, 0], x[:, 0, -1], x[:, 0, LENGTH // 2]], 1)
        mix = torch.from_numpy(np.random.default_rng(0).standard_normal((4, SIZE)).astype(np.float32))
        mix[:, :3] = torch.eye(4)[:, :3]
        return basis @ mix


def test_embedder_stretches_each_window_and_gives_one_row_per_window():
    embed = embedder(Model())
    x = np.zeros((3, 1, 60), np.float32)
    x[1, 0] = np.linspace(-1, 2, 60)
    x[2, 0, 0] = np.nan
    e = embed(x)
    assert e.shape == (3, SIZE) and e.dtype == np.float32 and np.isfinite(e).all()
    assert np.allclose(e[1, :3], [0.5, -1, 2], atol=1e-5) and not e[0].any()      # the ends are kept by the stretch
    assert embed(x[:0]).shape == (0, SIZE)


def prepared(sessions):
    attach(sessions, embedder(Model()))
    return sessions


def test_attach_z_scores_the_embeddings_of_the_dense_windows_within_the_session():
    s = prepared([session()])[0]
    g = s["general"]
    assert set(g["dense"]) == set(GENERAL) == {"resp", "eda"}
    for m in GENERAL:
        z = g["dense"][m]
        assert z.shape[1] == SIZE and len(z) > 100 and z.dtype == np.float32
        assert np.allclose(z.mean(0), 0, atol=1e-3) and np.allclose(z.std(0), 1, atol=1e-2)


def test_trial_body_and_dense_with_replace_the_three_body_modalities():
    trials, sessions = table(3, True)
    sessions = prepared([with_hub(sessions[0]), {**sessions[1], "hub": None}, with_hub(sessions[2], 2)])
    trials, win, usable = all_windows(trials, sessions)
    body, has = trial_body(trials, sessions, win)
    assert set(body) == {"heart", "resp", "eda"} and has[:30].all() and not has[30:60].any()
    assert body["heart"].shape == (90, HEART_SIZE, 3) and body["resp"].shape == body["eda"].shape == (90, SIZE, 1)
    g = sessions[0]["general"]
    want = (g["embed"](win["resp"][:1]) - g["stats"]["resp"][0]) / g["stats"]["resp"][1]
    assert np.allclose(body["resp"][0, :, 0], want[0], atol=1e-5) and np.isfinite(body["eda"]).all()
    dense = dense_with(sessions[0])
    assert set(dense) == set(MODALITIES) and len({len(v) for v in dense.values()}) == 1 and len(dense["brain"]) > 100
    assert dense["heart"].shape[1:] == (HEART_SIZE, 3) and dense["resp"].shape[1:] == (SIZE, 1)
    assert all(len(v) == 0 for v in dense_with(sessions[1]).values())
    with pytest.raises(AssertionError):
        dense_with(sessions[0], step=3)


def test_run_with_the_pretrained_body_scores_the_trials_of_the_plain_run():
    trials, sessions = table(10, True)
    trials["arousal"] = trials.arousal_c + 5
    args = dict(summaries=("dhr", "eda", "s3"), epochs=2, n_boot=20, names=("fusion_pre",), seed=3)
    plain, body = {}, {}
    pretrain.run(trials, sessions, [], keep=plain, **args)
    sessions = prepared([with_hub(s, i) for i, s in enumerate(sessions[:-1])] + [{**sessions[-1], "hub": None}])
    pretrain.run(trials, sessions, [], keep=body, pretrained_heart="body", **args)
    assert np.array_equal(body["y"], plain["y"]) and np.array_equal(body["who"], plain["who"])
    assert not np.allclose(body["fusion_pre"], plain["fusion_pre"]) and np.isfinite(body["fusion_pre"]).all()
    assert body["n_without_trace"] == 30


def test_the_general_run_keeps_our_heart_and_every_window():
    trials, sessions = table(10, True)
    trials["arousal"] = trials.arousal_c + 5
    sessions = prepared(sessions)
    tr, win, _ = all_windows(trials, sessions)
    general, has = trial_general(tr, sessions, win)
    assert set(general) == set(GENERAL) and has.all() and general["resp"].shape == (len(tr), SIZE, 1)
    dense, plain_dense = dense_general(sessions[0]), pretrain.dense_windows(sessions[0])
    assert torch.equal(dense["heart"], plain_dense["heart"]) and torch.equal(dense["brain"], plain_dense["brain"])
    assert dense["eda"].shape == (len(plain_dense["eda"]), SIZE, 1)
    args = dict(summaries=("dhr", "eda", "s3"), epochs=2, n_boot=20, names=("fusion_pre",), seed=3)
    plain, kept = {}, {}
    pretrain.run(trials, sessions, [], keep=plain, **args)
    pretrain.run(trials, sessions, [], keep=kept, pretrained_heart="general", **args)
    assert np.array_equal(kept["y"], plain["y"]) and kept["n_without_trace"] == 0
    assert not np.allclose(kept["fusion_pre"], plain["fusion_pre"]) and np.isfinite(kept["fusion_pre"]).all()


def test_compare_applies_the_rule_of_the_other_variants():
    res = compare(runs(4.0), runs(1.5), n_boot=300)
    assert res["variant"] == "body_encoders" and res["rule"]["deliver_the_change"] is True
    assert compare(runs(4.0), runs(1.5), n_boot=300, name="general_encoders")["variant"] == "general_encoders"
