"""Tests of analysis/measures/multimodal.py (exponent against the body signals) on simulated trials only."""
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
from multimodal import BODY, SIGNALS, add_signals, fit_rating, joint, single, standardise  # noqa: E402
from test_confirm import simulate_trials  # noqa: E402
from test_respiration import periph_table, session_trials  # noqa: E402


def periph_full(n):
    return periph_table(n).assign(session="P000_day-1", trial_ix=range(n), pupil_dil=0.2, pupil_valid_pre=0.9,
                                  pupil_valid_video=0.9, eda_scr=0.5, eda_ok=True)


def test_add_signals_applies_the_usability_rules():
    t = session_trials(5).assign(ecg_ok=True)
    t.loc[0, "keep_eeg"] = False
    t.loc[4, "keep_hr"] = False
    p = periph_full(5)
    p.loc[1, "pupil_valid_video"] = 0.4
    p.loc[2, "eda_ok"] = False
    p.loc[3, "resp_rate_pre"] = 60.0
    out, counts = add_signals(t, p)
    assert counts["usable"] == {"exponent": 4, "pupil": 4, "eda": 4, "dhr": 4, "d_resp_rate": 4, "d_resp_amp": 4}
    assert counts["all_signals"] == 0 and counts["trials"] == 5
    assert np.isnan(out.exponent[0]) and np.isnan(out.pupil[1]) and np.isnan(out.eda[2])
    assert np.isnan(out.d_resp_rate[3]) and np.isnan(out.dhr[4])
    assert out.eda[0] == pytest.approx(np.log(1.5)) and out.pupil[0] == pytest.approx(0.2)
    assert out.dhr[0] == pytest.approx(t.hr_video[0] - t.hr_pre[0])


def test_standardise_centres_per_participant_with_a_pooled_scale():
    d = pd.DataFrame({"participant_id": ["a"] * 3 + ["b"] * 3, "x": [1.0, 2.0, 3.0, 10.0, 30.0, 50.0]})
    z = standardise(d, ["x"])
    assert np.allclose(z.groupby("participant_id").x.mean(), 0) and z.x.std() == pytest.approx(1.0)
    assert abs(z.x[3]) > abs(z.x[0])            # one pooled scale, not one per participant


def simulated(seed=0, exponent_slope=0.0):
    """Arousal ratings driven by the pupil, and by the exponent with slope `exponent_slope`."""
    t = simulate_trials(40, 30, beta_arousal_w=0.0, seed=seed)
    rng = np.random.default_rng(seed + 11)
    for s in SIGNALS:
        t[s] = rng.normal(0, 1, len(t))
    t["arousal"] = t.arousal + 0.6 * t.pupil + exponent_slope * t.exponent
    return t


def test_single_finds_the_signal_that_follows_arousal():
    r = single(simulated())
    assert set(r) == set(SIGNALS) and r["pupil"]["n_trials"] == 1200
    lo, hi = r["pupil"]["ci"]["pupil"]
    assert lo < 0.6 < hi and r["pupil"]["p"]["pupil"] < 0.001 and r["eda"]["p"]["eda"] > 0.001


def test_joint_reports_no_gain_from_an_uninformative_exponent():
    r = joint(simulated())
    assert r["body"]["n_trials"] == r["full"]["n_trials"] == 1200
    assert set(r["body"]["beta"]) == set(BODY) and set(r["full"]["beta"]) == set(SIGNALS)
    g = r["exponent_gain"]
    assert abs(g["beta"]) < 0.15 and g["bf01"] > 1 and g["lr_p"] > 0.001


def test_joint_reports_the_gain_of_an_informative_exponent():
    g = joint(simulated(seed=1, exponent_slope=0.4))["exponent_gain"]
    assert abs(g["beta"] - 0.4) < 0.15 and g["lr_p"] < 0.001 and g["bf01"] < 1


def test_fit_rating_uses_only_complete_trials():
    t = simulated(seed=2)
    t.loc[:99, "pupil"] = np.nan
    assert fit_rating(t, ["pupil"])["n_trials"] == 1100 and fit_rating(t, ["eda"])["n_trials"] == 1200
