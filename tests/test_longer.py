"""Tests of analysis/representation/longer.py: the ensemble of a longer alignment against the delivered one."""
import sys

import numpy as np
import pytest

from conftest import ROOT

pytest.importorskip("torch")
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
from longer import load, summarise  # noqa: E402


def runs(noise, seeds=(1, 2, 3), n_people=60, n_trials=40):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, n_people * n_trials).astype(float)
    who = np.repeat([f"P{p:03d}" for p in range(n_people)], n_trials)
    rng = np.random.default_rng(int(10 * noise) + 1)
    proba = lambda: 1 / (1 + np.exp(-((y - 0.5) + noise * rng.standard_normal(len(y)))))   # noqa: E731
    return {k: {"y": y, "who": who, "fusion": proba(), "fusion_pre": proba()} for k in seeds}


def test_a_better_set_is_seen_and_the_rule_applies():
    res = summarise(runs(4.0), runs(1.5), n_boot=300)
    assert res["seeds"] == [1, 2, 3] and res["n_trials"] == 2400 and res["n_participants"] == 60
    assert res["long"]["ensemble"] > res["short"]["ensemble"] + 0.03 and res["long"]["single"] > res["short"]["single"]
    assert res["long_minus_short"]["ci"][0] > 0 and res["rule"]["deliver_the_longer_alignment"] is True
    assert "proba" not in res["long"] and "proba" not in res["short"]


def test_the_same_set_changes_nothing_and_other_seeds_or_trials_are_refused():
    r = runs(2.0)
    res = summarise(r, r, n_boot=200)
    assert res["long_minus_short"]["difference"] == 0 and res["rule"]["deliver_the_longer_alignment"] is False
    with pytest.raises(AssertionError, match="same seeds"):
        summarise(r, runs(2.0, seeds=(1, 2)), n_boot=50)
    other = {k: {**v, "y": 1 - v["y"]} for k, v in r.items()}
    with pytest.raises(AssertionError, match="same trials"):
        summarise(r, other, n_boot=50)


def test_load_reads_the_seed_files_of_a_folder(tmp_path):
    for k, r in runs(1.0, seeds=(2, 7)).items():
        np.savez_compressed(tmp_path / f"seed{k}.npz", **r)
    got = load(tmp_path)
    assert sorted(got) == [2, 7] and set(got[2]) == {"y", "who", "fusion", "fusion_pre"}
