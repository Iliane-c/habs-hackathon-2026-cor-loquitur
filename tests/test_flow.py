"""Tests of analysis/representation/flow.py and of pretrain_seeds.py --flow: simulated windows only."""
import sys

import numpy as np
import pytest

from conftest import ROOT

torch = pytest.importorskip("torch")
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import flow  # noqa: E402
from align import DIM  # noqa: E402
from fusion import MODALITIES  # noqa: E402


def test_flow_loss_is_positive_and_reaches_the_condition():
    g = torch.Generator().manual_seed(0)
    z = [torch.nn.functional.normalize(torch.randn(8, DIM, generator=g), dim=1).requires_grad_() for _ in MODALITIES]
    target = [torch.randn(8, DIM, generator=g).requires_grad_() for _ in MODALITIES]
    vel = [flow.velocity() for _ in MODALITIES]
    loss = flow.flow_loss(z, target, vel, torch.Generator().manual_seed(1))
    assert loss.ndim == 0 and torch.isfinite(loss) and loss.item() > 0
    loss.backward()
    assert all(zi.grad is not None and zi.grad.abs().sum() > 0 for zi in z)
    assert all(t.grad is None for t in target)


def windows(n, seed):
    g = torch.Generator().manual_seed(seed)
    return {m: torch.randn(n, 4, 30, generator=g) if m == "brain" else torch.randn(n, 1, 120, generator=g)
            for m in MODALITIES}


def test_train_flow_one_epoch_on_cpu():
    before = len(flow.COLLAPSE)
    enc = flow.train_flow([windows(6, 0), windows(6, 1), windows(6, 2), windows(3, 3)], 1, np.random.default_rng(0))
    assert sorted(enc) == sorted(MODALITIES)
    assert all(not e.training and next(e.parameters()).device.type == "cpu" for e in enc.values())
    assert len(flow.COLLAPSE) == before + 1


def test_collapsed_uses_the_jepa_level():
    assert flow.collapsed([{m: 0.0 for m in MODALITIES}])
    assert not flow.collapsed([{m: flow.COLLAPSE_LEVEL * 2 for m in MODALITIES}])


def test_pretrain_seeds_accepts_flow():
    import pretrain_seeds
    base = ["--sessions", "s", "--extra", "e", "--split", "p", "--out", "o", "--embeddings"]
    a = pretrain_seeds.options([*base, "--flow", "--jepa-lag", "6"])
    assert a.flow and a.jepa_lag == 6
    with pytest.raises((SystemExit, AssertionError)):
        pretrain_seeds.options([*base, "--flow", "--jepa"])


def test_contrast_adds_the_fusion_loss_and_trains():
    enc = flow.train_flow([windows(6, 0), windows(6, 1), windows(6, 2)], 1, np.random.default_rng(0), contrast=True)
    assert sorted(enc) == sorted(MODALITIES)
    import pretrain_seeds
    base = ["--sessions", "s", "--extra", "e", "--split", "p", "--out", "o", "--embeddings"]
    assert pretrain_seeds.options([*base, "--flow", "--flow-contrast"]).flow_contrast
    with pytest.raises((SystemExit, AssertionError)):
        pretrain_seeds.options([*base, "--flow-contrast"])
