"""Tests of analysis/representation/ranking.py: a regression on the order of the ratings."""
import sys

import numpy as np
import pytest

from conftest import ROOT

pytest.importorskip("torch")
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import pretrain  # noqa: E402
from fusion import _logistic  # noqa: E402
from ranking import pairs, probe, rank_scores, summarise  # noqa: E402
from test_fusion import table  # noqa: E402


def test_pairs_stay_inside_a_participant_and_skip_equal_ratings():
    rating = np.array([3.0, 1.0, 3.0, 5.0, 2.0, 9.0])
    who = np.array(["a", "a", "a", "b", "b", "c"])
    hi, lo = pairs(rating, who, np.arange(5))                            # row 5 is not a training row
    assert sorted(zip(hi.tolist(), lo.tolist())) == [(0, 1), (2, 1), (3, 4)]


def seed_run(seed, n_people=40, n_trials=30, graded=True):
    """Kept inputs of one seed: one feature follows the rating, more closely for extreme ratings when graded."""
    who = np.repeat([f"P{p:03d}" for p in range(n_people)], n_trials)
    rating = np.random.default_rng(0).integers(1, 10, len(who)).astype(float)      # the same trials for every seed
    rng = np.random.default_rng(seed + 1)
    centred = rating - np.repeat(rating.reshape(n_people, n_trials).mean(1), n_trials)
    y = (rating > np.repeat(np.median(rating.reshape(n_people, n_trials), 1), n_trials)).astype(float)
    signal = centred if graded else np.sign(centred)
    x = np.column_stack([0.25 * signal + rng.standard_normal(len(who)), rng.standard_normal((len(who), 5))])
    fold = np.repeat(np.arange(n_people) % 5, n_trials)
    emb = np.stack([x + 0.01 * k for k in range(5)]).astype("float32")
    two = np.full(len(y), np.nan)
    for k in range(5):
        train, test = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        two[test] = _logistic(emb[k].astype(float), y, train, test)
    return {"y": y, "who": who, "fold": fold.astype(float), "rating": rating, "emb_fusion_pre": emb, "fusion_pre": two}


def test_rank_scores_follow_the_feature_that_orders_the_ratings():
    r = seed_run(0)
    train, test = np.flatnonzero(r["fold"] != 0), np.flatnonzero(r["fold"] == 0)
    p = rank_scores(r["emb_fusion_pre"][0].astype(float), r["rating"], r["who"], train, test)
    assert p.shape == (len(test),) and ((p > 0.5) == (r["y"][test] == 1)).mean() > 0.6
    assert np.corrcoef(p, r["emb_fusion_pre"][0][test, 0])[0, 1] > 0.9


def test_summarise_gives_back_the_stored_two_class_probabilities_and_applies_the_rule():
    runs = {k: seed_run(k) for k in (1, 2, 3)}
    two, rank = probe(runs[1])
    assert np.allclose(two, runs[1]["fusion_pre"]) and np.isfinite(rank).all()
    res = summarise(runs, n_boot=200)
    assert res["seeds"] == [1, 2, 3] and res["n_trials"] == 1200 and res["max_gap_with_stored"] < 1e-9
    assert set(res["two_classes"]) == {"ensemble", "single", "share_answered_high"} == set(res["pairs"])
    assert res["pairs"]["ensemble"] > 0.6 and isinstance(res["rule"]["deliver_the_pairwise_regression"], bool)
    runs[2]["fusion_pre"] = 1 - runs[2]["fusion_pre"]
    with pytest.raises(AssertionError, match="stored probabilities"):
        summarise(runs, n_boot=50)


def test_run_keeps_the_inputs_of_the_regression_of_every_fold():
    trials, sessions = table(10, True)
    trials["arousal"] = trials.arousal_c + 5
    keep = {}
    pretrain.run(trials, sessions, [], summaries=("dhr", "eda", "s3"), epochs=2, n_boot=50, names=("fusion_pre",),
                 keep=keep, keep_embeddings=True)
    assert keep["emb_fusion_pre"].shape == (5, 300, 128) and keep["emb_fusion_pre"].dtype == np.float32
    assert set(keep["fold"]) == {0, 1, 2, 3, 4} and np.allclose(keep["rating"], trials.arousal)
    two, _ = probe({k: np.asarray(v) for k, v in keep.items()})
    assert np.allclose(two, keep["fusion_pre"], atol=1e-4)                # the kept inputs give the model back
