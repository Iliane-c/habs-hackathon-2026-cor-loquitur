"""Tests of analysis/learning.py (learning curve and per-person calibration) on simulated trials only."""
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "analysis"))
from decode import add_target  # noqa: E402
from learning import K_MAX, KS, MIN_TEST, adapt, calibrate, curve, labels, paired, subset  # noqa: E402


def people(seed=0, n_participants=40, n_trials=60, n_videos=80, slopes=(1.0,), short=0):
    """Ratings = participant mean + own part; `signal` follows the own part with a slope drawn for
    each participant among `slopes`. The last `short` participants have too few trials."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_participants):
        slope, mean = rng.choice(slopes), rng.normal(5, 1.5)
        n = K_MAX + MIN_TEST - 1 if i >= n_participants - short else n_trials
        for order, j in enumerate(rng.choice(n_videos, n, replace=False)):
            own = rng.normal(0, 1)
            rows.append({"participant_id": f"P{i:03d}", "session": f"P{i:03d}_day-{1 + (order >= n // 2)}",
                         "order": order % (n // 2), "video": f"v{j}", "arousal": mean + own,
                         "signal": slope * own + rng.normal(0, 1), "noise": rng.normal(0, 1)})
    return add_target(pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True))


def test_subset_keeps_whole_participants():
    who = np.repeat(np.array(["a", "b", "c", "d"]), 3)
    rows = np.arange(3, 12)                                             # b, c, d
    kept = subset(who, rows, 2, np.random.default_rng(0))
    assert len(set(who[kept])) == 2 and len(kept) == 6 and set(kept) <= set(rows)
    assert (subset(who, rows, 3, np.random.default_rng(0)) == rows).all()
    assert (subset(who, rows, None, np.random.default_rng(0)) == rows).all()


def test_curve_reports_every_size_below_the_full_training_set():
    t = people(seed=1)
    r = curve(t, ["signal"], schemes=("participants",), models=("logistic",), sizes=(5, 15, 100), n_repeat=3, n_boot=100)
    c = r["participants"]["logistic"]
    assert set(c) == {"5", "15", "all"} and r["n_participants"] == 40 and r["n_train_participants"] == 32
    assert c["5"]["n_repeat"] == 3 and c["5"]["range"][0] <= c["5"]["balanced_accuracy"] <= c["5"]["range"][1]
    for size in c.values():
        assert size["balanced_accuracy"] > 0.65 and size["auc"] > 0.7
    assert c["all"]["ci"][0] > 0.6 and c["all"]["n_trials"] == 2400


def test_curve_stays_at_chance_for_noise_at_every_size():
    t = people(seed=2)
    c = curve(t, ["noise"], schemes=("participants_videos",), models=("logistic",), sizes=(10,), n_repeat=3,
              n_boot=100)["participants_videos"]["logistic"]
    assert abs(c["10"]["balanced_accuracy"] - 0.5) < 0.04 and abs(c["all"]["balanced_accuracy"] - 0.5) < 0.04


def test_labels_use_only_the_calibration_ratings():
    assert labels(np.array([1.0, 5.0, 9.0, 2.0, 8.0])).tolist() == [0, 0, 1, 0, 1]
    assert labels(np.array([3.0, 3.0, 3.0])).tolist() == [0, 0, 0]


def test_adapt_starts_from_the_prior_and_follows_the_data():
    coef, b = np.array([1.0, -0.5]), 0.2
    c0, b0 = adapt(np.empty((0, 2)), np.empty(0), coef, b)
    assert (c0 == coef).all() and b0 == b
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, (400, 2))
    y = (rng.random(400) < 1 / (1 + np.exp(2 * x[:, 0]))).astype(float)   # the true slope is -2 on the first
    c1, _ = adapt(x, y, coef, b)
    assert c1[0] < -1.5 and abs(c1[1]) < 0.4
    few, _ = adapt(x[:3], y[:3], coef, b)
    assert abs(few[0] - coef[0]) < abs(c1[0] - coef[0])                    # three trials move it less


def test_calibration_helps_when_people_differ_and_costs_little_when_they_do_not():
    r = calibrate(people(seed=3, slopes=(1.0, -1.0)), ["signal"], n_boot=200)
    assert abs(r["population"]["balanced_accuracy"] - 0.5) < 0.06
    assert r["adapted"]["20"]["balanced_accuracy"] > 0.62 and r["personal"]["20"]["balanced_accuracy"] > 0.62
    assert r["adapted"]["20"]["gain"]["ci"][0] > 0
    assert r["adapted"]["5"]["balanced_accuracy"] < r["adapted"]["20"]["balanced_accuracy"]
    same = calibrate(people(seed=4), ["signal"], n_boot=200)
    assert same["population"]["balanced_accuracy"] > 0.65
    assert same["adapted"]["20"]["gain"]["difference"] > -0.03
    assert same["personal"]["5"]["balanced_accuracy"] < same["population"]["balanced_accuracy"]


def test_calibration_tests_the_same_later_trials_for_every_k():
    t = people(seed=5, n_participants=30, short=4)
    r = calibrate(t, ["signal"], n_boot=100)
    assert r["n_participants"] == 26 and r["n_participants_dropped"] == 4
    assert r["n_trials_test"] == 26 * (60 - K_MAX) == r["population"]["n_trials"]
    assert set(r["adapted"]) == set(r["personal"]) == {str(k) for k in KS if k}
    for k in r["adapted"]:
        assert r["adapted"][k]["n_trials"] == r["personal"][k]["n_trials"] == r["n_trials_test"]
    with pytest.raises(KeyError):
        calibrate(t.drop(columns="order"), ["signal"])




def test_paired_difference_resamples_participants():
    y = np.tile([1.0, 0.0], 100)
    who = np.repeat(np.arange(20), 10)
    good, bad = y * 0.8 + 0.1, np.full(200, 0.4)
    same = paired(y, good, good, who, 200)
    assert same["difference"] == 0 and same["ci"] == (0.0, 0.0)
    d = paired(y, good, bad, who, 200)
    assert d["difference"] == pytest.approx(0.5) and d["ci"][0] > 0.4
