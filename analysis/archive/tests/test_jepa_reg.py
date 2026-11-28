"""Tests of the regularisers of analysis/jepa.py, of analysis/archive/analysis/jepa_reg.py and of --jepa-regulariser: simulated data only."""
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from conftest import ROOT

sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "analysis" / "archive" / "analysis"))
import jepa  # noqa: E402
import jepa_reg  # noqa: E402
import pretrain_seeds  # noqa: E402
from fusion import MODALITIES  # noqa: E402


def spread_out(n=2048, seed=0):
    return F.normalize(torch.randn(n, jepa.DIM, generator=torch.Generator().manual_seed(seed)), dim=1)


def collapsed(n=2048, seed=0):
    one = spread_out(1, seed)
    return F.normalize(one + 0.01 * torch.randn(n, jepa.DIM, generator=torch.Generator().manual_seed(seed + 1)), dim=1)


def test_vicreg_is_small_for_isotropic_unit_vectors_and_large_for_collapsed_ones():
    assert jepa.vicreg_term([spread_out()]).item() < 0.05
    assert jepa.vicreg_term([collapsed()]).item() > 0.5


def test_sigreg_is_small_for_isotropic_unit_vectors_and_large_for_collapsed_ones():
    g = torch.Generator().manual_seed(0)
    low, high = jepa.sigreg_term([spread_out()], g).item(), jepa.sigreg_term([collapsed()], g).item()
    assert low < 3 and high > 50 * low          # the statistic is scaled by the batch: about 1.3 by chance


@pytest.mark.parametrize("term", jepa.REGULARISERS)
def test_training_with_a_term_gives_unit_encoders_and_records_the_spread(term):
    from test_jepa import sessions
    jepa.COLLAPSE.clear()
    enc = jepa.train_jepa(sessions(), 1, np.random.default_rng(0), regulariser=term)
    x = sessions(1)[0]
    for m in MODALITIES:
        assert torch.allclose(enc[m](x[m]).norm(dim=1), torch.ones(len(x[m])), atol=1e-5)
    assert len(jepa.COLLAPSE) == 1


def test_a_term_is_tested_alone():
    from test_jepa import sessions
    with pytest.raises(AssertionError, match="alone"):
        jepa.train_jepa(sessions(), 1, np.random.default_rng(0), variance=True, regulariser="vicreg")
    with pytest.raises(AssertionError):
        jepa.train_jepa(sessions(), 1, np.random.default_rng(0), regulariser="other")


def kept(y, who, member, rng):
    return {"y": y, "who": who, "proba": {"jepa_member": member, "fusion_member": rng.random(len(y)),
                                          "position": rng.random(len(y)), "jepa": rng.random(len(y))}}


def test_compare_sees_a_term_that_helps_and_corrects_for_two_terms():
    rng = np.random.default_rng(0)
    who = np.repeat([f"P{i:03d}" for i in range(40)], 20)
    y = np.tile([0.0, 1.0], 400)
    good = kept(y, who, np.where(rng.random(len(y)) < 0.8, y, 1 - y) * 0.6 + 0.2, rng)
    out = jepa_reg.compare(kept(y, who, rng.random(len(y)), rng),
                           {"vicreg": good, "sigreg": kept(y, who, rng.random(len(y)), rng)}, n_boot=200)
    assert out["vicreg"]["the_term_helps_on_these_seeds"] and not out["sigreg"]["the_term_helps_on_these_seeds"]
    assert out["vicreg"]["regularised_minus_plain_member"]["level"] == pytest.approx(0.975)


def test_the_term_goes_with_the_jepa_alone():
    base = ["--sessions", "s", "--extra", "e", "--split", "x", "--out", "o", "--embeddings"]
    with pytest.raises(AssertionError, match="--jepa-regulariser"):
        pretrain_seeds.main([*base, "--jepa-regulariser", "vicreg"])
    with pytest.raises(AssertionError, match="--jepa-regulariser"):
        pretrain_seeds.main([*base, "--jepa", "--jepa-lag", "2", "--jepa-regulariser", "sigreg"])
