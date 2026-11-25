"""Tests of analysis/lora.py and of the LoRA run of analysis/body_tune.py: small random models, no weights read."""
import sys

import numpy as np
import pytest

from conftest import ROOT

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("mantis.architecture")
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "analysis" / "archive" / "analysis"))
sys.path.insert(0, str(ROOT / "analysis" / "archive" / "tests"))
import pretrain  # noqa: E402
from body_tune import LORA_TARGETS, compare, dense_with, trainer  # noqa: E402
from fusion import MODALITIES  # noqa: E402
from heart_tune import LAYERS  # noqa: E402
from lora import LoRALinear, add_lora  # noqa: E402
from test_body_tune import body_sessions, prepared, small_general  # noqa: E402
from test_fusion import table  # noqa: E402
from test_heart_tune import small_model  # noqa: E402
from test_longer import runs  # noqa: E402


def test_an_adapted_layer_starts_as_the_frozen_one_and_trains_only_its_adapter():
    torch.manual_seed(0)
    base = torch.nn.Linear(6, 5)
    layer = LoRALinear(base, rank=2, alpha=4)
    x = torch.randn(3, 6)
    assert torch.allclose(layer(x), base(x)) and layer.scale == 2
    assert not any(p.requires_grad for p in layer.base.parameters()) and layer.a.requires_grad and layer.b.requires_grad
    with torch.no_grad():
        layer.b.fill_(0.1)
    want = base(x) + 2 * (x @ layer.a.T @ layer.b.T)
    assert torch.allclose(layer(x), want, atol=1e-6)


def test_add_lora_replaces_the_named_projections_of_both_encoders():
    hubert = small_model().encoder.layers[-LAYERS:]
    params = add_lora(hubert, LORA_TARGETS, 4, 8)
    adapted = [n for n, m in hubert.named_modules() if isinstance(m, LoRALinear)]
    assert len(adapted) == 4 * LAYERS and len(params) == 2 * len(adapted)
    assert all(n.split(".")[-1] in ("q_proj", "k_proj", "v_proj", "out_proj") for n in adapted)
    general = small_general()
    params = add_lora(general.transf_unit.transformer.layers[-LAYERS:], LORA_TARGETS, 4, 8)
    adapted = [n for n, m in general.named_modules() if isinstance(m, LoRALinear)]
    assert len(adapted) == 2 * LAYERS and len(params) == 4 * LAYERS
    assert all(n.endswith(("to_qkv", "to_out.0")) for n in adapted)
    with pytest.raises(AssertionError, match="no layer"):
        add_lora(torch.nn.Sequential(torch.nn.ReLU()), LORA_TARGETS, 4, 8)


def test_the_lora_trainer_moves_the_adapters_and_leaves_the_weights_alone():
    model, hubert = small_general(), small_model().encoder.layers[-LAYERS:]
    _, sessions = table(6, True)
    data = [dense_with(s) for s in body_sessions(sessions, model)]
    torch.manual_seed(0)
    enc = trainer(hubert, model, lora=2)(data, 2, np.random.default_rng(0))
    assert set(enc) == set(MODALITIES)
    for m in ("heart", "resp", "eda"):
        layers = enc[m].layers
        adapters = [x for x in layers.modules() if isinstance(x, LoRALinear)]
        assert adapters and any(x.b.abs().max() > 0 for x in adapters)          # trained after the head
        weights = {n: p for n, p in layers.named_parameters() if not n.endswith((".a", ".b"))}
        source = dict((hubert if m == "heart" else model.transf_unit.transformer.layers[-LAYERS:]).named_parameters())
        for n, p in weights.items():
            assert torch.equal(p, source[n.replace(".base.", ".")]), n
    assert not any(isinstance(x, LoRALinear) for x in model.modules())          # the given model is left as it was


def test_run_with_the_lora_body_scores_the_trials_of_the_plain_run():
    model = small_general()
    trials, sessions = table(10, True)
    trials["arousal"] = trials.arousal_c + 5
    args = dict(summaries=("dhr", "eda", "s3"), epochs=2, n_boot=20, names=("fusion_pre",), seed=3)
    plain, tuned = {}, {}
    pretrain.run(trials, sessions, [], keep=plain, **args)
    sessions = body_sessions(sessions[:-1], model) + prepared([{**sessions[-1], "hub_feat": None, "hub_stats": None}], model)
    pretrain.run(trials, sessions, [], keep=tuned, pretrained_heart="body_tuned",
                 trainer=trainer(small_model().encoder.layers[-LAYERS:], model, lora=2), **args)
    assert np.array_equal(tuned["y"], plain["y"]) and np.isfinite(tuned["fusion_pre"]).all()
    assert not np.allclose(tuned["fusion_pre"], plain["fusion_pre"])


def test_compare_names_the_lora_run():
    assert compare(runs(4.0), runs(1.5), n_boot=300, name="body_lora")["variant"] == "body_lora"
