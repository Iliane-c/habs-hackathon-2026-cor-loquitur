"""Tests of analysis/experiments/jepa_lag_long.py: simulated data only."""
import sys

import numpy as np
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import jepa_lag_long  # noqa: E402


def kept(y, who, five, rng):
    noise = lambda: rng.random(len(y))  # noqa: E731
    return {"y": y, "who": who, "proba": {"jepa": five, "position": noise(), "jepa_member": noise(),
                                          "fusion_member": noise()}}


def setting(seed=0):
    rng = np.random.default_rng(seed)
    return rng, np.repeat([f"P{i:03d}" for i in range(40)], 20), np.tile([0.0, 1.0], 400)


def test_the_primary_is_the_five_members_against_the_four():
    rng, who, y = setting()
    good = kept(y, who, np.where(rng.random(len(y)) < 0.8, y, 1 - y) * 0.6 + 0.2, rng)
    out = jepa_lag_long.compare(kept(y, who, rng.random(len(y)), rng), {6: good, 8: kept(y, who, rng.random(len(y)), rng)},
                                n_boot=200)
    assert out["6"]["the_lag_helps_on_these_seeds"] and not out["8"]["the_lag_helps_on_these_seeds"]
    assert out["6"]["five_lagged_minus_four"]["level"] == pytest.approx(0.975)


def test_one_lag_gets_the_ordinary_interval():
    rng, who, y = setting(1)
    out = jepa_lag_long.compare(kept(y, who, rng.random(len(y)), rng), {8: kept(y, who, rng.random(len(y)), rng)}, n_boot=50)
    assert out["8"]["five_lagged_minus_four"]["level"] == pytest.approx(0.95)


def test_only_the_written_lags():
    with pytest.raises(AssertionError, match="only the lags"):
        jepa_lag_long.main(["--sessions", "s", "--split", "x", "--fusion", "f", "--body", "b", "--jepa", "j",
                            "--lagged", "4=folder", "--out", "o"])
