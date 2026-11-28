"""Tests of analysis/representation/blend.py: the delivered ensemble averaged with the model of the per-trial measures."""
import sys

import numpy as np
import pytest

from conftest import ROOT

pytest.importorskip("torch")
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import pretrain  # noqa: E402
from blend import folds, out_of_fold, scored_measures, summarise  # noqa: E402
from test_fusion import table  # noqa: E402


def data(measure_signal, seeds=(1, 2, 3), n_people=50, n_trials=40):
    """Seed files of a weak fusion, and measures that carry their own signal (or none)."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, n_people * n_trials).astype(float)
    who = np.repeat([f"P{p:03d}" for p in range(n_people)], n_trials)
    runs = {k: {"y": y, "who": who, "fusion_pre": 1 / (1 + np.exp(-((y - 0.5) + 2 * rng.standard_normal(len(y)))))}
            for k in seeds}
    hand = {"measures": np.column_stack([measure_signal * (y - 0.5) + rng.standard_normal(len(y)),
                                         rng.standard_normal((len(y), 3))]),
            "heart_eda": rng.standard_normal((len(y), 2))}
    return runs, hand


def test_folds_are_those_of_the_alignment_and_out_of_fold_never_reads_the_test_group():
    trials, sessions = table(10, True)
    trials["arousal"] = trials.arousal_c + 5
    keep = {}
    pretrain.run(trials, sessions, [], summaries=("dhr", "eda", "s3"), epochs=1, n_boot=20, names=("fusion_pre",),
                 keep=keep, keep_embeddings=True, seed=3)
    assert np.array_equal(folds(keep["who"], 3), keep["fold"].astype(int))
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400).astype(float)
    fold = np.repeat(np.arange(5), 80)
    x = rng.standard_normal((400, 2))
    x[:, 0] += 5 * (y - 0.5) * np.where(fold == 0, -1, 1)                 # the first group has the opposite signal
    p = out_of_fold(x, y, fold)
    hit = (p > 0.5) == (y == 1)
    assert np.isfinite(p).all() and hit[fold == 0].mean() < 0.1 and hit[fold == 3].mean() > 0.7


def test_a_model_of_another_kind_with_its_own_signal_improves_the_blend_and_the_rule_sees_it():
    runs, hand = data(1.5)
    res = summarise(runs, hand, n_boot=300)
    m = res["models"]
    assert set(m) == {"fusion", "measures", "heart_eda", "blend", "blend_heart_eda"} and res["n_trials"] == 2000
    assert m["blend"]["balanced_accuracy"] > m["fusion"]["balanced_accuracy"] + 0.03
    assert res["differences"]["blend_minus_fusion"]["ci"][0] > 0 and res["rule"]["deliver_the_blend"] is True
    assert abs(m["heart_eda"]["balanced_accuracy"] - 0.5) < 0.05 and res["r_fusion_measures"] < 0.5


def test_measures_without_signal_do_not_pass_the_rule_and_wrong_groups_are_refused():
    runs, hand = data(0.0)
    res = summarise(runs, hand, n_boot=300)
    assert res["rule"]["deliver_the_blend"] is False
    runs[2]["fold"] = np.zeros(len(runs[2]["y"]))
    with pytest.raises(AssertionError, match="groups"):
        summarise(runs, hand, n_boot=50)


def test_scored_measures_follow_the_trials_of_the_alignment(monkeypatch):
    import blend
    import decode
    monkeypatch.setitem(decode.SETS, "all", ("dhr", "eda", "s3"))
    monkeypatch.setattr(blend, "SETS", {"measures": ("dhr", "eda", "s3"), "heart_eda": ("dhr", "eda")})
    trials, sessions = table(10, True)
    trials.loc[5, "s3"] = np.nan                                          # a trial without a measure is not scored
    keep = {}
    pretrain.run(trials, sessions, [], summaries=("dhr", "eda", "s3"), epochs=1, n_boot=20, names=("fusion_pre",), keep=keep)
    y, who, hand = scored_measures(trials, sessions)
    assert np.array_equal(y, keep["y"]) and np.array_equal(who, keep["who"]) and len(y) == 299
    assert hand["measures"].shape == (299, 3) and hand["heart_eda"].shape == (299, 2)
    assert np.allclose(hand["measures"][who == "P000"].mean(0), 0, atol=1e-9)
