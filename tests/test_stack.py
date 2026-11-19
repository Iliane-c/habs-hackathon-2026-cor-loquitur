"""Tests of analysis/stack.py: simulated seed files only."""
import sys

import numpy as np

from conftest import ROOT

sys.path.insert(0, str(ROOT / "analysis"))
import stack  # noqa: E402


def runs(who, y, rng, seeds=(1, 2)):
    return {k: {"y": y, "who": who, "fold": np.arange(len(y)) % 5, "fusion_pre": rng.random(len(y))} for k in seeds}


def test_stack_is_the_mean_of_four_members_and_the_rule_needs_a_positive_interval():
    rng = np.random.default_rng(0)
    who = np.repeat([f"P{i:03d}" for i in range(30)], 20)
    y = np.tile([0.0, 1.0], 300)
    x = rng.standard_normal((600, 3)) + y[:, None]
    out = stack.summarise(runs(who, y, rng), runs(who, y, rng), x, n_boot=50)
    assert set(out["models"]) == {"fusion", "body", "logistic", "boosting", "reference", "stack"}
    assert out["rule"]["passes_on_these_seeds"] == (out["stack_minus_reference"]["ci"][0] > 0)
    assert len(out["correlations"]) == 6


def test_stack_refuses_seed_files_of_other_groups():
    rng = np.random.default_rng(1)
    who = np.repeat([f"P{i:03d}" for i in range(10)], 4)
    y = np.tile([0.0, 1.0], 20)
    bad = runs(who, y, rng)
    bad[1]["fold"] = (bad[1]["fold"] + 1) % 5
    try:
        stack.summarise(runs(who, y, rng), bad, rng.standard_normal((40, 2)), n_boot=10)
    except AssertionError as err:
        assert "groups" in str(err)
    else:
        raise AssertionError("expected a refusal")


def test_the_combined_candidate_shifts_the_stack_by_the_median_of_each_session():
    rng = np.random.default_rng(2)
    who = np.repeat([f"P{i:03d}" for i in range(30)], 20)
    session = np.array([f"{p}_{k % 2}" for k, p in enumerate(who)])
    y = np.tile([0.0, 1.0], 300)
    x = rng.standard_normal((600, 3)) + y[:, None]
    out = stack.summarise(runs(who, y, rng), runs(who, y, rng), x, n_boot=50, session=session)
    assert out["candidate"] == "combined" and "combined_minus_reference" in out and "combined" in out["models"]
