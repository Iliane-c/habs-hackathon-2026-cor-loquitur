"""Tests of analysis/archive/analysis/counter.py (competing explanations of H1 and H3) on simulated trials only."""
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "analysis" / "archive" / "analysis"))
from confirm import add_centred  # noqa: E402
from counter import _h1_data, h3_cleaned, h3_leak, leave_one_out, shape, stability  # noqa: E402
from test_confirm import simulate_trials  # noqa: E402


def heart(seed, slope=0.0, n=30, trials=30):
    """Trials whose exponent follows the heart-rate change with `slope` (a number or one per trial)."""
    t = simulate_trials(n, trials, beta_arousal_w=0.0, seed=seed).assign(ecg_ok=True)
    t["exp_0_all_video"] = t.exp_0_all_video + slope * (t.hr_video - t.hr_pre)
    return t


def test_h3_cleaned_shows_a_link_that_cleaning_removes():
    before, after = heart(0, slope=0.03), heart(0).drop(index=[0, 1, 2])
    r = h3_cleaned(before, after)
    assert r["before"]["n_trials"] == r["after"]["n_trials"] == 30 * 30 - 3
    assert r["before"]["p"] < 0.001 and abs(r["after"]["beta"]) < 0.01 and r["change_pct"] > 70


def test_h3_cleaned_keeps_a_link_that_is_not_the_artefact():
    r = h3_cleaned(heart(1, slope=0.03), heart(1, slope=0.03))
    assert abs(r["change_pct"]) < 1e-6 and r["after"]["p"] < 0.001


def test_h3_leak_finds_a_link_that_grows_with_the_leak():
    t = heart(20)
    leak = pd.Series(np.random.default_rng(21).uniform(0.0, 1.0, t.session.nunique()), index=t.session.unique())
    t["exp_0_all_video"] = t.exp_0_all_video + 0.06 * t.session.map(leak) * (t.hr_video - t.hr_pre)
    r = h3_leak(t, leak)
    i = r["interaction"]
    assert i["p"]["dhr_w_leak"] < 0.001 and i["beta"]["dhr_w_leak"] > 0
    lo, hi = i["at_zero_leak"]["ci"]
    assert lo < 0 < hi and r["high"]["beta"] > r["low"]["beta"] + 0.01
    assert r["low"]["n_trials"] + r["high"]["n_trials"] == r["covariate"]["n_trials"] == i["n_trials"]
    assert r["leak"]["n_sessions"] == 30 and 0 <= r["leak"]["min"] < r["leak"]["median"] < r["leak"]["max"] <= 1


def test_h3_leak_finds_no_dose_response_for_a_link_of_its_own():
    t = heart(4, slope=0.03)
    leak = pd.Series(np.random.default_rng(5).uniform(0.0, 1.0, t.session.nunique()), index=t.session.unique())
    i = h3_leak(t, leak)["interaction"]
    assert abs(i["beta"]["dhr_w_leak"]) < 0.01 and i["p"]["dhr_w"] < 0.001 and i["at_zero_leak"]["p"] < 0.001


def recentred(t):
    return add_centred(t.drop(columns=["arousal_w", "arousal_b", "valence_w", "valence_b"]))


def test_shape_finds_a_plain_slope():
    r = shape(simulate_trials(30, 30, beta_arousal_w=0.05, seed=6))
    q, e, n = r["quadratic"], r["extremity"], r["negative"]
    assert q["p"]["arousal_w"] < 0.001 and abs(q["beta"]["arousal_w_sq"]) < 0.01
    assert e["p"]["arousal_w"] < 0.001 and abs(e["beta"]["extremity_w"]) < 0.03
    assert abs(n["beta"]["arousal_w_neg"]) < 0.03 and n["slope_negative"]["p"] < 0.001
    assert q["n_trials"] == e["n_trials"] == n["n_trials"] == 900 and 0 < n["n_trials_negative"] < 900


def test_shape_finds_a_curve_an_extremity_effect_and_a_one_sided_link():
    t = simulate_trials(30, 30, beta_arousal_w=0.0, seed=7)
    assert shape(t.assign(exp_0_all_video=t.exp_0_all_video + 0.03 * t.arousal_w ** 2))["quadratic"]["p"]["arousal_w_sq"] < 0.001
    ext = (t.valence - 5).abs()
    r = shape(recentred(t.assign(arousal=t.arousal + 1.5 * ext, exp_0_all_video=t.exp_0_all_video + 0.08 * ext)))
    assert r["extremity"]["p"]["extremity_w"] < 0.001 and abs(r["extremity"]["beta"]["arousal_w"]) < 0.015
    by_video = t.groupby("video").valence.mean()
    neg = t.video.map(by_video < by_video.median())
    n = shape(t.assign(exp_0_all_video=t.exp_0_all_video + 0.06 * t.arousal_w * neg))["negative"]
    assert n["p"]["arousal_w_neg"] < 0.001 and abs(n["beta"]["arousal_w"]) < 0.02 and n["slope_negative"]["beta"] > 0.03


def test_leave_one_out_shows_a_link_shared_by_everyone():
    r = leave_one_out(_h1_data(simulate_trials(25, 30, beta_arousal_w=0.08, seed=8)), "arousal", ["valence"])
    assert r["beta"] == pytest.approx(0.08, abs=0.015) and r["n_participants"] == 25
    assert r["share_positive"] > 0.9 and r["sign_test_p"] < 0.001
    assert r["leave_one_out"]["max_change_pct"] < 15 and r["leave_one_out"]["n_sign_flips"] == 0


def test_leave_one_out_shows_a_link_carried_by_one_person():
    t = simulate_trials(25, 30, beta_arousal_w=0.0, seed=9)
    one = t.participant_id == "P003"
    r = leave_one_out(_h1_data(t.assign(exp_0_all_video=t.exp_0_all_video + 0.6 * t.arousal_w * one)), "arousal", ["valence"])
    assert r["leave_one_out"]["max_change_pct"] > 60 and r["share_positive"] < 0.8


def test_stability_reports_subgroups_for_both_hypotheses():
    t = heart(10, n=24, trials=30)
    t["day"] = np.where(t.order < 15, 1, 2)
    t["cohort"] = t.participant_id.str[1:].astype(int) % 3 + 1
    t["exp_0_all_video"] = t.exp_0_all_video + 0.08 * t.arousal_w * (t.cohort == 3)
    r = stability(t)
    c = r["h1"]["cohort"]
    assert c["heterogeneity"]["df"] == 2 and c["heterogeneity"]["p"] < 0.001 and "beta" not in c
    assert set(c["slopes"]) == {"1", "2", "3"} and c["slopes"]["3"]["beta"] > 0.05
    assert abs(c["slopes"]["1"]["beta"]) < 0.02 and abs(c["slopes"]["2"]["beta"]) < 0.02
    assert c["slopes"]["3"]["n_trials"] == 240 and c["slopes"]["3"]["n_participants"] == 8
    assert abs(r["h1"]["day"]["beta"]["arousal_w_x"]) < 0.03
    assert set(r["h3"]) >= {"beta", "leave_one_out", "share_positive", "cohort", "day"}
    assert r["h3"]["cohort"]["heterogeneity"]["p"] > 0.001
    one = stability(t.assign(day=1, cohort=1))
    assert one["h1"]["day"] == {"available": False, "reason": "one day only"}
    assert one["h1"]["cohort"] == {"available": False, "reason": "one cohort only"}
