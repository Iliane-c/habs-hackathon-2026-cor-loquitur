"""Tests of the sigmoid loss of the alignment (fusion.loo_loss with `bias`)."""
import sys

import numpy as np
import pytest

from conftest import ROOT

torch = pytest.importorskip("torch")
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import negatives  # noqa: E402
import pretrain  # noqa: E402
from fusion import MODALITIES, SIGMOID_BIAS, loo_loss, train_encoders  # noqa: E402
from test_fusion import table  # noqa: E402


def unit(n, d=4, seed=0):
    torch.manual_seed(seed)
    return [torch.nn.functional.normalize(torch.randn(n, d), dim=1) for _ in MODALITIES]


def test_the_sigmoid_loss_judges_each_pair_alone():
    z, log_t, bias = unit(4), torch.tensor(np.log(10.0)), torch.tensor(-3.0)
    group = torch.tensor([0, 0, 1, 1])
    total = sum(z)
    want = 0.0
    for zm in z:
        logits = zm @ torch.nn.functional.normalize(total - zm, dim=1).T * 10.0 + (-3.0)
        for i in range(4):
            for j in range(4):
                if group[i] == group[j]:
                    want += float(torch.nn.functional.softplus(-(1.0 if i == j else -1.0) * logits[i, j])) / 4
    assert float(loo_loss(z, group, log_t, bias=bias)) == pytest.approx(want / len(z), rel=1e-5)
    assert SIGMOID_BIAS == -10.0


def test_the_sigmoid_loss_stays_in_the_session_and_learns_the_bias():
    z, log_t = unit(6, seed=1), torch.tensor(np.log(10.0))
    group = torch.tensor([0, 0, 0, 1, 1, 1])
    bias = torch.tensor(-10.0, requires_grad=True)
    loo_loss(z, group, log_t, bias=bias).backward()
    assert bias.grad is not None and float(bias.grad.abs()) > 0
    other = [zm.clone() for zm in z]
    for zm in other:
        zm[3:] = torch.nn.functional.normalize(torch.randn(3, 4), dim=1)
    one = torch.zeros(6, dtype=torch.long)
    b0 = torch.tensor(-10.0)
    assert not torch.allclose(loo_loss(z, one, log_t, bias=b0), loo_loss(other, one, log_t, bias=b0))


def test_encoders_and_run_with_the_sigmoid_loss():
    trials, sessions = table(10, True)
    trials["arousal"] = trials.arousal_c + 5
    data = [pretrain.dense_windows(s) for s in sessions[:4]]
    assert set(train_encoders(data, 1, np.random.default_rng(0), sigmoid=True)) == set(MODALITIES)
    args = dict(summaries=("dhr", "eda", "s3"), epochs=2, n_boot=10, names=("fusion_pre",), seed=3)
    plain, changed = {}, {}
    pretrain.run(trials, sessions, [], keep=plain, **args)
    pretrain.run(trials, sessions, [], keep=changed, sigmoid=True, **args)
    assert np.array_equal(plain["y"], changed["y"]) and not np.allclose(plain["fusion_pre"], changed["fusion_pre"])
    with pytest.raises(AssertionError, match="apart"):
        pretrain.run(trials, sessions, [], sigmoid=True, cross_session=True, **args)


def test_the_inner_loop_knows_the_change():
    assert negatives.CHANGES["sigmoid"] == "sigmoid"
