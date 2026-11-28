"""Tests of analysis/experiments/jepa_lag.py and of the --jepa-lag option of analysis/representation/pretrain_seeds.py: simulated data only."""
import sys

import numpy as np
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import jepa_lag  # noqa: E402
import pretrain_seeds  # noqa: E402


def kept(y, who, member, rng):
    noise = lambda: rng.random(len(y))  # noqa: E731
    return {"y": y, "who": who, "proba": {"jepa_member": member, "fusion_member": noise(),
                                          "position": noise(), "jepa": noise()}}


def setting(seed=0):
    rng = np.random.default_rng(seed)
    who = np.repeat([f"P{i:03d}" for i in range(40)], 20)
    y = np.tile([0.0, 1.0], 400)
    return rng, who, y


def test_a_lag_that_reads_the_target_helps_and_a_useless_one_does_not():
    rng, who, y = setting()
    base = kept(y, who, rng.random(len(y)), rng)
    good = kept(y, who, np.where(rng.random(len(y)) < 0.8, y, 1 - y) * 0.6 + 0.2, rng)
    useless = kept(y, who, rng.random(len(y)), rng)
    out = jepa_lag.compare(base, {2: good, 4: useless}, n_boot=200)
    assert out["2"]["the_lag_helps_on_these_seeds"] and not out["4"]["the_lag_helps_on_these_seeds"]
    assert out["2"]["lagged_minus_unlagged_member"]["level"] == pytest.approx(0.975)


def test_one_lag_gets_the_ordinary_interval_and_the_secondary_differences():
    rng, who, y = setting(1)
    out = jepa_lag.compare(kept(y, who, rng.random(len(y)), rng), {4: kept(y, who, rng.random(len(y)), rng)}, n_boot=50)
    assert out["4"]["lagged_minus_unlagged_member"]["level"] == pytest.approx(0.95)
    assert set(out["4"]) == {"lagged_minus_unlagged_member", "lagged_minus_fusion_member", "five_lagged_minus_four",
                             "five_lagged_minus_five", "the_lag_helps_on_these_seeds"}


def test_compare_refuses_other_trials():
    rng, who, y = setting(2)
    other = kept(1 - y, who, rng.random(len(y)), rng)
    with pytest.raises(AssertionError, match="same trials"):
        jepa_lag.compare(kept(y, who, rng.random(len(y)), rng), {2: other}, n_boot=10)


def test_the_lag_goes_with_the_jepa_alone():
    base = ["--sessions", "s", "--extra", "e", "--split", "x", "--out", "o", "--embeddings"]
    with pytest.raises(AssertionError, match="--jepa-lag"):
        pretrain_seeds.main([*base, "--jepa-lag", "2"])
    with pytest.raises(AssertionError, match="--jepa-lag"):
        pretrain_seeds.main([*base, "--jepa", "--hybrid", "--jepa-lag", "2"])
