"""Tests of analysis/measures/decode.py (leak-free prediction of rated arousal) on simulated trials only."""
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
from decode import (K, SETS, VIDEO, add_target, available, centre, evaluate, fold_auc, fold_ids, permutation_p,  # noqa: E402
                    predict, run, score, splits)


def crossed(seed=0, n_participants=40, n_videos=60, seen=30, person_slope=0.0, video_sd=0.0):
    """Ratings = participant mean + video part + own part. `signal` follows the own part with
    `person_slope`; `trait` is a constant of the participant, unrelated to the ratings of others."""
    rng = np.random.default_rng(seed)
    means, video = rng.normal(5, 1.5, n_participants), rng.normal(0, video_sd, n_videos)
    trait = rng.normal(0, 3, n_participants)
    rows = []
    for i in range(n_participants):
        for j in rng.choice(n_videos, seen, replace=False):
            own = rng.normal(0, 1)
            rows.append({"participant_id": f"P{i:03d}", "video": f"v{j}", "arousal": means[i] + video[j] + own,
                         "signal": person_slope * own + rng.normal(0, 1), "noise": rng.normal(0, 1),
                         "trait": trait[i] + rng.normal(0, 0.05)})
    return add_target(pd.DataFrame(rows))


def test_add_target_is_balanced_within_each_participant():
    t = crossed()
    t.loc[0, "arousal"] = np.nan
    t = add_target(t)
    assert np.isnan(t.y[0]) and np.isnan(t.y_global[0]) and np.isnan(t.arousal_c[0])
    share = t.groupby("participant_id").y.mean()
    assert share.between(0.45, 0.55).all() and abs(t.groupby("participant_id").arousal_c.mean()).max() < 1e-9
    assert t.groupby("participant_id").y_global.mean().std() > 0.2          # the global cut follows the person


def test_centre_removes_what_identifies_the_participant():
    t = centre(crossed(), ["trait", "signal"])
    g = t.groupby("participant_id")
    assert abs(g.trait.mean()).max() < 1e-9 and g.trait.std().round(6).eq(1).all()
    flat = centre(pd.DataFrame({"participant_id": ["a"] * 3, "x": [2.0, 2.0, 2.0]}), ["x"])
    assert (flat.x == 0).all()


def test_splits_keep_participants_and_videos_apart():
    t = crossed()
    who, what, y = t.participant_id.to_numpy(), t.video.to_numpy(), t.y.to_numpy()
    for scheme in ("mixed", "participants", "participants_videos"):
        folds = list(splits(scheme, who, what, y))
        tested = np.concatenate([test for _, test in folds])
        assert sorted(tested) == list(range(len(t)))                     # every trial tested once
        for train, test in folds:
            assert not set(train) & set(test)
            if scheme != "mixed":
                assert not set(who[train]) & set(who[test])
            if scheme == "participants_videos":
                assert not set(what[train]) & set(what[test])
    assert len(list(splits("participants_videos", who, what, y))) == K * K
    with pytest.raises(ValueError):
        list(splits("other", who, what, y))


def test_evaluate_finds_a_personal_signal_under_every_split_and_nothing_in_noise():
    t = crossed(seed=1, person_slope=1.0)
    r = evaluate(t, ["signal"], models=("logistic",), n_boot=200)
    for scheme in ("mixed", "participants", "participants_videos"):
        s = r[scheme]["logistic"]
        assert s["balanced_accuracy"] > 0.65 and s["ci"][0] > 0.6 and s["auc"] > 0.7 and s["r_rating"] > 0.3
        assert s["auc_per_participant"]["share_above_half"] > 0.9 and s["n_trials"] == 1200
    n = evaluate(t, ["noise"], models=("logistic",), n_boot=200)["participants_videos"]["logistic"]
    assert abs(n["balanced_accuracy"] - 0.5) < 0.05 and n["ci"][0] < 0.5 < n["ci"][1]
    assert n["majority_accuracy"] == pytest.approx(0.5, abs=0.03)


def test_naive_protocol_scores_high_only_because_it_recognises_the_participant():
    t = crossed(seed=2)
    r = evaluate(t, ["trait"], "naive", ("mixed", "participants"), ("boosting",), n_boot=200)
    assert r["mixed"]["boosting"]["balanced_accuracy"] > 0.7
    assert r["participants"]["boosting"]["balanced_accuracy"] < 0.6
    honest = evaluate(t, ["trait"], "personal", ("mixed",), ("boosting",), n_boot=200)["mixed"]["boosting"]
    assert abs(honest["balanced_accuracy"] - 0.5) < 0.06
    with pytest.raises(ValueError):
        evaluate(t, ["trait"], "other")


def test_video_reference_knows_the_video_and_nothing_when_it_is_left_out():
    t = crossed(seed=3, video_sd=1.5)
    r = evaluate(t, [VIDEO], models=("logistic",), n_boot=200)
    assert r["participants"]["logistic"]["balanced_accuracy"] > 0.65
    assert r["participants_videos"]["logistic"]["balanced_accuracy"] == pytest.approx(0.5, abs=0.02)
    assert r["participants_videos"]["logistic"]["auc"] == pytest.approx(0.5, abs=1e-9)   # nothing known: exactly chance
    both = evaluate(t, [VIDEO, "noise"], schemes=("participants",), models=("logistic",), n_boot=200)
    assert both["participants"]["logistic"]["balanced_accuracy"] > 0.65


def test_permutation_p_separates_signal_from_noise():
    t = crossed(seed=4, n_participants=20, seen=20, person_slope=1.0)
    data = centre(t, ["signal", "noise"])
    hit = lambda f: evaluate(t, [f], schemes=("participants",), models=("logistic",), n_boot=50)["participants"]["logistic"]["auc"]  # noqa: E731
    assert permutation_p(data, ["signal"], "participants", hit("signal"), 39) == pytest.approx(1 / 40)
    assert permutation_p(data, ["noise"], "participants", hit("noise"), 39) > 0.05
    r = evaluate(t, ["signal"], schemes=("mixed", "participants"), models=("logistic", "boosting"), n_perm=9, n_boot=50)
    assert "p_perm" in r["participants"]["logistic"] and "p_perm" not in r["participants"]["boosting"]
    assert "p_perm" not in r["mixed"]["logistic"]


def test_score_interval_comes_from_resampling_participants():
    y = np.tile([1.0, 0.0], 100)
    who = np.repeat(np.arange(20), 10)
    proba = np.where(who < 10, y, 1 - y) * 0.8 + 0.1          # ten participants always right, ten always wrong
    s = score(y, proba, who, y - 0.5, n_boot=500)
    assert s["balanced_accuracy"] == pytest.approx(0.5) and s["ci"][0] < 0.35 and s["ci"][1] > 0.65
    assert s["auc_per_participant"] == {"mean": 0.5, "n": 20, "share_above_half": 0.5}


def test_predict_gives_the_trivial_answer_when_nothing_can_be_learnt():
    t = crossed(seed=5, n_participants=10, seen=10)
    assert (predict(t.assign(flat=1.0), ["flat"], "participants") == 0.5).all()


def test_run_skips_missing_sets_and_reports_every_block():
    t = crossed(seed=6, n_participants=15, seen=15, person_slope=1.0)
    for c in SETS["heart_eda"]:
        t[c] = t.signal + np.random.default_rng(1).normal(0, 0.5, len(t))
    t["pupil"] = np.nan
    assert set(available(t)) == {"heart_eda"}
    saved = []
    r = run(t, n_perm=0, n_boot=50, save=lambda res: saved.append(len(res["own"])))
    assert r["skipped"] == sorted(set(SETS) - {"heart_eda"}) and set(r["own"]) == set(r["common"]) == {"heart_eda"}
    assert set(r["naive"]["heart_eda"]) == {"mixed", "participants"} and set(r["video"]) == {"video", "video+heart_eda"}
    assert r["own"]["heart_eda"]["participants_videos"]["logistic"]["balanced_accuracy"] > 0.6 and saved[0] == 1


def test_fold_wise_auc_ignores_what_differs_between_the_models_of_the_folds():
    y = np.r_[np.tile([1.0, 1, 1, 1, 0], 20), np.tile([0.0, 0, 0, 0, 1], 20)]
    fold = np.repeat([0, 1], 100)
    proba = np.where(fold == 0, 0.9, 0.1)              # each model answers one value: no information
    who = np.tile(np.arange(20), 10)
    s = score(y, proba, who, y - 0.5, n_boot=50, fold=fold)
    assert s["auc"] == pytest.approx(0.5) and s["auc_pooled"] > 0.75
    assert score(y, proba, who, y - 0.5, n_boot=50)["auc"] == s["auc_pooled"]        # no fold given: pooled
    informed = np.where(y == 1, 0.7, 0.3) + np.where(fold == 0, 0.2, -0.2)
    assert fold_auc(y, informed, fold) == pytest.approx(1.0)
    assert fold_auc(y, proba, np.where(y == 1, 0, 1)) != fold_auc(y, proba, np.where(y == 1, 0, 1))   # NaN: one class per fold


def test_fold_ids_follow_the_splits():
    t = crossed()
    who, what, y = t.participant_id.to_numpy(), t.video.to_numpy(), t.y.to_numpy()
    for scheme in ("mixed", "participants", "participants_videos"):
        ids = fold_ids(scheme, who, what, y)
        for i, (_, test) in enumerate(splits(scheme, who, what, y)):
            assert (ids[test] == i).all()
        assert (ids >= 0).all()
