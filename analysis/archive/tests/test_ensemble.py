"""Tests of analysis/archive/analysis/ensemble.py: the mean of several models against one of them."""
import sys

import numpy as np
import pytest

from conftest import ROOT

pytest.importorskip("torch")
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "analysis" / "archive" / "analysis"))
from ensemble import summarise  # noqa: E402


def runs(noise, seeds=(1, 2, 3, 4, 5), n_people=60, n_trials=40):
    """The same trials for every seed; each model is a weak common signal plus its own noise."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, n_people * n_trials).astype(float)
    who = np.repeat([f"P{p:03d}" for p in range(n_people)], n_trials)
    signal = (y - 0.5) + rng.standard_normal(len(y))
    proba = lambda: 1 / (1 + np.exp(-(signal + noise * rng.standard_normal(len(y)))))   # noqa: E731
    return {k: {"y": y, "who": who, "fusion": proba(), "fusion_pre": proba()} for k in seeds}


def test_ensemble_beats_its_members_when_their_noise_is_their_own():
    res = summarise(runs(3.0), n_boot=300)
    m = res["models"]["fusion_pre"]
    assert res["seeds"] == [1, 2, 3, 4, 5] and res["n_trials"] == 2400 and res["n_participants"] == 60
    assert m["ensemble"] > m["single"] + 0.03 and m["ci"][0] > 0 and res["rule"]["deliver_an_ensemble"] is True
    sizes = [m["by_size"][str(k)] for k in range(1, 6)]
    assert np.isclose(sizes[0], m["single"]) and np.isclose(sizes[-1], m["ensemble"]) and sizes == sorted(sizes)
    assert np.isclose(m["difference"], m["ensemble"] - m["single"]) and m["ensemble_ci"][0] < m["ensemble"] < m["ensemble_ci"][1]


def test_ensemble_of_identical_members_changes_nothing():
    res = summarise(runs(0.0), n_boot=300)
    m = res["models"]["fusion_pre"]
    assert m["difference"] == 0 and m["ci"] == [0.0, 0.0] and res["rule"]["deliver_an_ensemble"] is False


def test_seeds_with_different_trials_are_refused():
    r = runs(1.0, seeds=(1, 2))
    r[2] = {**r[2], "y": 1 - r[2]["y"]}
    with pytest.raises(AssertionError, match="same trials"):
        summarise(r, n_boot=50)
