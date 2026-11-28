"""Tests of analysis/representation/jepa.py: simulated windows only."""
import sys

import numpy as np
import torch

from conftest import ROOT

sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import jepa  # noqa: E402
from fusion import MODALITIES  # noqa: E402


def sessions(n=10, windows=20, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [{m: torch.randn(windows, 4, 10, generator=g) if m == "brain" else torch.randn(windows, 1, 40, generator=g)
             for m in MODALITIES} for _ in range(n)]


def test_momentum_rises_from_the_base_to_one():
    assert abs(jepa.momentum(0, 100) - jepa.MOMENTUM_BASE) < 1e-12
    assert abs(jepa.momentum(100, 100) - 1) < 1e-12
    assert jepa.momentum(30, 100) < jepa.momentum(60, 100)


def test_loss_is_zero_when_the_predictor_hits_the_target_and_four_at_the_opposite():
    z = [torch.nn.functional.normalize(torch.randn(8, jepa.DIM), dim=1) for _ in range(2)]

    class Fixed(torch.nn.Module):
        def __init__(self, out):
            super().__init__()
            self.out = out

        def forward(self, x):
            return self.out
    assert jepa.jepa_loss(z, z, [Fixed(z[0]), Fixed(z[1])]).item() < 1e-5
    assert abs(jepa.jepa_loss(z, z, [Fixed(-z[0]), Fixed(-z[1])]).item() - 4) < 1e-4


def test_training_gives_unit_encoders_moves_the_targets_and_records_the_spread():
    jepa.COLLAPSE.clear()
    enc = jepa.train_jepa(sessions(), 2, np.random.default_rng(0))
    assert set(enc) == set(MODALITIES)
    x = sessions(1)[0]
    for m in MODALITIES:
        assert torch.allclose(enc[m](x[m]).norm(dim=1), torch.ones(len(x[m])), atol=1e-5)
    assert len(jepa.COLLAPSE) == 1 and set(jepa.COLLAPSE[0]) == set(MODALITIES)
    jepa.train_jepa(sessions(), 1, np.random.default_rng(0), variance=True)
    assert len(jepa.COLLAPSE) == 2


def test_collapse_is_any_spread_below_the_level():
    assert jepa.collapsed([{"brain": 1.0, "heart": jepa.COLLAPSE_LEVEL / 2}])
    assert not jepa.collapsed([{"brain": 1.0, "heart": 1.0}])


def test_hybrid_adds_the_contrastive_loss_and_still_gives_unit_encoders():
    jepa.COLLAPSE.clear()
    plain = jepa.train_jepa(sessions(), 1, np.random.default_rng(0))
    torch.manual_seed(0)
    hybrid = jepa.train_jepa(sessions(), 1, np.random.default_rng(0), hybrid=True)
    x = sessions(1)[0]
    for m in MODALITIES:
        assert torch.allclose(hybrid[m](x[m]).norm(dim=1), torch.ones(len(x[m])), atol=1e-5)
    assert len(jepa.COLLAPSE) == 2
    assert any(not torch.equal(a, b) for m in MODALITIES
               for a, b in zip(plain[m].state_dict().values(), hybrid[m].state_dict().values()))
