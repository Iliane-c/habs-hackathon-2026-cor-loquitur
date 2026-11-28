"""Tests of analysis/measures/threshold.py: a threshold at the participant's own median probability."""
import sys

import numpy as np
import pytest

from conftest import ROOT

pytest.importorskip("torch")
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
from threshold import shift, summarise  # noqa: E402


def people(offset, n_people=60, n_trials=40, seed=0):
    """A weak signal within each person, and a person-wide offset of the probabilities."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n_people * n_trials).astype(float)
    who = np.repeat([f"P{p:03d}" for p in range(n_people)], n_trials)
    level = np.repeat(offset * rng.standard_normal(n_people), n_trials)
    return y, 1 / (1 + np.exp(-((y - 0.5) + rng.standard_normal(len(y)) + level))), who


def test_shift_puts_the_median_of_every_participant_at_one_half():
    p = np.array([0.1, 0.2, 0.9, 0.6, 0.7, 0.8])
    out = shift(p, np.array(["a", "a", "a", "b", "b", "b"]))
    assert np.allclose(out, [0.4, 0.5, 1.2, 0.4, 0.5, 0.6])


def test_the_shift_helps_when_the_probabilities_of_a_person_are_offset_and_the_rule_sees_it():
    y, p, who = people(2.0)
    res = summarise(y, p, who, n_boot=300)
    t = res["thresholds"]
    assert res["n_trials"] == 2400 and res["n_participants"] == 60
    assert t["own_median"]["balanced_accuracy"] > t["fixed"]["balanced_accuracy"] + 0.03
    assert res["own_median_minus_fixed"]["ci"][0] > 0 and res["rule"]["deliver_the_shift"] is True
    assert abs(t["own_median"]["share_answered_high"] - 0.5) < 0.03


def test_the_shift_changes_little_and_is_not_delivered_without_an_offset():
    y, p, who = people(0.0, seed=1)
    res = summarise(y, p, who, n_boot=300)
    assert abs(res["own_median_minus_fixed"]["difference"]) < 0.02 and res["rule"]["deliver_the_shift"] is False
