"""Tests of analysis/improve.py (order baseline, shape of the cardiac response, pairwise ranking) on simulated data."""
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "analysis"))
from decode import add_target  # noqa: E402
from improve import (SHAPE, add_shape, cardiac_shape, median_split, pairs, paired_p, predict, run,  # noqa: E402
                     summarise)


def beats(rate_of, start=0.0, stop=200.0):
    """Beat times whose instantaneous rate (bpm) at time t is rate_of(t)."""
    t, out = start, []
    while t < stop:
        out.append(t)
        t += 60.0 / rate_of(t)
    return np.asarray(out)


def test_cardiac_shape_finds_a_deceleration_and_its_time():
    def rate(t):
        return 60.0 - 10.0 * np.exp(-0.5 * ((t - 104.0) / 1.0) ** 2)       # dip of 10 bpm, 4 s after onset 100
    s = cardiac_shape(beats(rate), np.array([100.0, 1.0, 50.0]))
    assert list(s.columns) == list(SHAPE)
    assert s.hrs_min[0] == pytest.approx(-8.5, abs=1.5) and 3.0 <= s.hrs_min_time[0] <= 5.0
    assert s.hrs_early[0] < -2 and s.hrs_late[0] > s.hrs_early[0] and s.hrs_max[0] < 1.0
    assert s.iloc[1].isna().all()                                          # no 5 s baseline before onset 1 s
    assert abs(s.hrs_min[2]) < 0.5 and np.isfinite(s.hrs_log_rmssd[0])          # flat rate: nothing happens
    assert np.isnan(s.hrs_log_rmssd[2])                                        # a perfectly regular rhythm has no log RMSSD
    assert cardiac_shape(np.empty(0), np.array([100.0])).isna().all().all()


def test_median_split_gives_half_of_each_group():
    score = np.array([0.1, 0.5, 0.9, 0.3, 2.0, 1.0, 1.0, 1.0])
    group = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    d = median_split(score, group)
    assert d.tolist() == [0, 1, 1, 0, 1, 0, 0, 0]


def people(seed=0, n_participants=40, n_trials=40, slope=1.0, drift=0.0, n_videos=60):
    """Ratings = participant mean + drift with order + own part; `signal` follows the own part."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_participants):
        mean = rng.normal(5, 1.5)
        for order, j in enumerate(rng.choice(n_videos, n_trials, replace=False)):
            own = rng.normal(0, 1)
            rows.append({"participant_id": f"P{i:03d}", "video": f"v{j}", "order": order,
                         "arousal": mean + own - drift * order / n_trials, "signal": slope * own + rng.normal(0, 1),
                         "noise": rng.normal(0, 1)})
    return add_target(pd.DataFrame(rows))


def test_pairs_stay_within_a_participant_and_respect_the_cap():
    t = people(n_participants=3, n_trials=10)
    i, j, label = pairs(t.participant_id.to_numpy(), t.arousal.to_numpy(), np.arange(len(t)), cap=20,
                        rng=np.random.default_rng(0))
    assert len(i) == 3 * 20 and (t.participant_id.to_numpy()[i] == t.participant_id.to_numpy()[j]).all()
    assert ((t.arousal.to_numpy()[i] > t.arousal.to_numpy()[j]) == (label == 1)).all()
    assert 0.3 < label.mean() < 0.7                                        # orientation is random


@pytest.mark.parametrize("method", ["logistic", "logistic_median", "pairwise", "ridge"])
def test_every_method_finds_a_personal_signal_and_nothing_in_noise(method):
    t = people(seed=1)
    for feature, good in (("signal", True), ("noise", False)):
        out = predict(t, [feature], "participants", method)
        s = summarise(t.y.to_numpy(), out, t.participant_id.to_numpy(), n_boot=100)
        if good:
            assert s["balanced_accuracy"] > 0.65 and s["auc"] > 0.7
        else:
            assert abs(s["balanced_accuracy"] - 0.5) < 0.05 and abs(s["auc"] - 0.5) < 0.05


def test_order_alone_beats_chance_only_when_ratings_drift():
    drift = people(seed=2, slope=0.0, drift=3.0)
    flat = people(seed=3, slope=0.0, drift=0.0)
    for t, beats_chance in ((drift, True), (flat, False)):
        s = summarise(t.y.to_numpy(), predict(t, ["order"], "participants", "logistic"), t.participant_id.to_numpy(),
                      n_boot=100)
        assert (s["ci"][0] > 0.5) == beats_chance


def test_paired_p():
    y = np.tile([1.0, 0.0], 100)
    who = np.repeat(np.arange(20), 10)
    good = {"decision": y.copy(), "score": y.copy(), "fold": np.zeros(200)}
    bad = {"decision": np.zeros(200), "score": np.zeros(200), "fold": np.zeros(200)}
    same = paired_p(y, good, good, who, 200)
    assert same["difference"] == 0 and same["p"] == 1.0
    far = paired_p(y, good, bad, who, 200)
    assert far["difference"] == pytest.approx(0.5) and far["ci"][0] > 0.4 and far["p"] <= 2 / 200


def test_run_reports_the_planned_comparisons_and_the_candidate():
    t = people(seed=4, n_participants=30, n_trials=30, drift=1.0)
    t = t.rename(columns={"signal": "dhr", "noise": "eda"})
    rng = np.random.default_rng(0)
    for c in SHAPE:
        t[c] = t.dhr + rng.normal(0, 0.5, len(t))
    r = run(t, n_boot=100, schemes=("participants",))
    assert r["n_trials"] == 900 and set(r["participants"]) == {"order", "heart_eda", "heart_eda_order", "heart_shape",
                                                                 "heart_shape_order"}
    assert set(r["comparisons"]["participants"]) >= {"order_vs_chance", "heart_eda_order_vs_order",
                                                     "heart_eda_order_vs_heart_eda", "heart_shape_vs_heart_eda",
                                                     "pairwise_vs_logistic_median_heart_eda", "ridge_vs_logistic_median_heart_eda"}
    c = r["candidate"]
    assert c["delivered"] == "heart_eda/logistic" and "order" not in c["choice"]


def test_add_shape_reads_the_beats_of_each_session_and_keeps_the_existing_columns(tmp_path):
    np.save(tmp_path / "P001_day-1.beats.npy", beats(lambda t: 60.0 + 0.5 * np.sin(t)).astype(np.float32))
    trials = pd.DataFrame({"session": ["P001_day-1", "P001_day-1", "P002_day-1"], "onset": [20.0, 60.0, 20.0],
                           "dhr": [1.0, np.nan, 1.0], "hr_late": [70.0, 71.0, 72.0]})
    t, counts = add_shape(trials, tmp_path)
    assert t.hr_late.tolist() == [70.0, 71.0, 72.0]                         # the 10-20 s heart rate is untouched
    assert t.loc[0, list(SHAPE)].notna().all() and t.loc[1, list(SHAPE)].isna().all()   # no dhr: no shape
    assert t.loc[2, list(SHAPE)].isna().all()                               # no beat file
    assert counts == {"trials_with_dhr": 2, "trials_with_shape": 1}
    with pytest.raises(ValueError):
        add_shape(trials.assign(hrs_min=0.0), tmp_path)
