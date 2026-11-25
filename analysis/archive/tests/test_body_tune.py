"""Tests of analysis/body_tune.py: simulated data only, small random encoders (no weights read)."""
import sys

import numpy as np
import pytest

from conftest import ROOT

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
architecture = pytest.importorskip("mantis.architecture")
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "analysis" / "archive" / "analysis"))
sys.path.insert(0, str(ROOT / "analysis" / "archive" / "tests"))
import body_encoders  # noqa: E402
import pretrain  # noqa: E402
from body_encoders import GENERAL, SIZE, embedder  # noqa: E402
from body_tune import TunedGeneral, compare, dense_with, pack, trainer, trial_body  # noqa: E402
from fusion import MODALITIES, all_windows  # noqa: E402
from heart_tune import FRAMES, LAYERS, Dense  # noqa: E402
from test_fusion import session, table  # noqa: E402
from test_heart_tune import small_model, with_feat  # noqa: E402
from test_longer import runs  # noqa: E402


def small_general(seed=0):
    """A random Mantis of 3 layers with the width of the real one."""
    torch.manual_seed(seed)
    return architecture.MantisV1(device="cpu", transf_depth=3, transf_num_heads=2, transf_mlp_dim=32, transf_dim_head=16).eval()


def prepared(sessions, model):
    body_encoders.attach(sessions, embedder(model))
    return sessions


def test_the_trainable_encoder_starts_as_the_frozen_one():
    model = small_general()
    s = prepared([session()], model)[0]
    _, win, ok = body_encoders._dense(s)
    x = pack(win["resp"][ok], s["general"]["stats"]["resp"])
    assert x.shape == (int(ok.sum()), 1, win["resp"].shape[2] + 2 * SIZE) and x.dtype == np.float32
    tuned = TunedGeneral(model).eval()
    with torch.no_grad():
        got = tuned.pooled(torch.from_numpy(x)).numpy()
    assert np.allclose(got, s["general"]["dense"]["resp"], atol=1e-3)
    assert len(tuned.layers) == LAYERS and tuned.model is not model     # a copy: the model is left as it was
    assert not any(p.requires_grad for p in tuned.model.parameters())
    tuned.tune(True)
    trainable = {id(p) for p in tuned.model.parameters() if p.requires_grad}
    assert trainable == {id(p) for p in tuned.layers.parameters()} and tuned.layers.training
    assert not tuned.model.tokgen_unit.training


def body_sessions(sessions, model):
    return prepared([with_feat(s, i) for i, s in enumerate(sessions)], model)


def test_trial_body_and_dense_with_pack_the_windows_of_the_three_modalities():
    model = small_general()
    trials, sessions = table(3, True)
    sessions = body_sessions(sessions, model)
    trials, win, _ = all_windows(trials, sessions)
    body, has = trial_body(trials, sessions, win)
    assert set(body) == {"heart", "resp", "eda"} and has.all()
    assert body["heart"].shape == (90, 3, FRAMES + 2, 768) and body["eda"].shape == (90, 1, win["eda"].shape[2] + 2 * SIZE)
    assert np.array_equal(body["eda"][:, :, :win["eda"].shape[2]], win["eda"])
    dense = dense_with(sessions[0])
    assert isinstance(dense["heart"], Dense) and len(dense["heart"]) == len(dense["brain"]) == len(dense["resp"]) > 100
    assert dense["resp"].shape[1:] == (1, win["resp"].shape[2] + 2 * SIZE)


def test_the_trainer_trains_the_last_layers_of_the_three_after_the_head():
    model, hubert = small_general(), small_model().encoder.layers[-LAYERS:]
    _, sessions = table(6, True)
    data = [dense_with(s) for s in body_sessions(sessions, model)]
    before = [p.detach().clone() for p in model.parameters()]
    torch.manual_seed(0)
    enc = trainer(hubert, model)(data, 2, np.random.default_rng(0))
    assert set(enc) == set(MODALITIES) and not any(e.training for e in enc.values())
    for m in GENERAL:
        moved = [not torch.equal(p, q) for p, q in zip(enc[m].model.parameters(), before)]
        last = {id(p) for p in enc[m].layers.parameters()}
        assert any(moved) and all(id(p) in last for p, mv in zip(enc[m].model.parameters(), moved) if mv)
    assert any(not torch.equal(p, q) for p, q in zip(enc["heart"].layers.parameters(), hubert.parameters()))
    assert all(torch.equal(p, q) for p, q in zip(model.parameters(), before))     # the given model is left as it was


def test_run_with_the_tuned_body_scores_the_trials_of_the_plain_run():
    model = small_general()
    trials, sessions = table(10, True)
    trials["arousal"] = trials.arousal_c + 5
    args = dict(summaries=("dhr", "eda", "s3"), epochs=2, n_boot=20, names=("fusion_pre",), seed=3)
    plain, tuned = {}, {}
    pretrain.run(trials, sessions, [], keep=plain, **args)
    sessions = body_sessions(sessions[:-1], model) + prepared([{**sessions[-1], "hub_feat": None, "hub_stats": None}], model)
    pretrain.run(trials, sessions, [], keep=tuned, pretrained_heart="body_tuned",
                 trainer=trainer(small_model().encoder.layers[-LAYERS:], model), **args)
    assert np.array_equal(tuned["y"], plain["y"]) and np.array_equal(tuned["who"], plain["who"])
    assert not np.allclose(tuned["fusion_pre"], plain["fusion_pre"]) and np.isfinite(tuned["fusion_pre"]).all()
    assert tuned["n_without_trace"] == 30


def test_compare_applies_the_rule_of_the_other_variants():
    res = compare(runs(4.0), runs(1.5), n_boot=300)
    assert res["variant"] == "body_tuned" and res["rule"]["deliver_the_change"] is True
