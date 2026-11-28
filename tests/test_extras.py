"""Tests of analysis/measures/extras.py (oscillations and eye movements as competing explanations), simulated only."""
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
from extras import EYES, FOOOF, OSC, RAW, add_extra, follow, load_extra, method, with_without  # noqa: E402
from multimodal import SIGNALS  # noqa: E402
from test_confirm import simulate_trials  # noqa: E402
from test_respiration import session_trials  # noqa: E402


def extra_table(n, **values):
    cols = {c: 1.0 for c in RAW} | {"gaze_valid_video": 0.9} | values
    return pd.DataFrame({"marker": np.arange(n) + 100, **cols})


def test_load_extra_reads_only_extra_tables(tmp_path):
    extra_table(3).to_csv(tmp_path / "P000_day-1.extra.csv.gz", index=False, compression="gzip")
    extra_table(2).to_csv(tmp_path / "P000_day-1.periph.csv.gz", index=False, compression="gzip")
    e = load_extra(tmp_path)
    assert list(e.session.unique()) == ["P000_day-1"] and list(e.trial_ix) == [0, 1, 2]
    with pytest.raises(ValueError, match="no extra tables"):
        load_extra(tmp_path / "nowhere")


def test_add_extra_matches_rows_and_applies_the_gaze_rule():
    t = pd.concat([session_trials(4), session_trials(3, pid="P001")], ignore_index=True)
    e = extra_table(4, sacc_n_video=[10.0, 20.0, 30.0, 40.0]).assign(session="P000_day-1", trial_ix=range(4))
    e.loc[1, "gaze_valid_video"] = 0.3
    e.loc[2, "osc_beta_all_video"] = np.nan
    out, counts = add_extra(t, e)
    assert list(out.sacc_n_video[:4].fillna(-1)) == [10.0, -1, 30.0, 40.0] and out.sacc_n_video[4:].isna().all()
    assert out.osc_alpha_all_video[1] == 1.0                # only the eye measures need valid gaze
    assert counts["no_extra_table"] == 3 and counts["sessions_without_table"] == 1 and counts["gaze_not_valid"] == 1
    assert counts["usable"] == {"oscillations": 3, "eyes": 3, "both": 2, "fooof": 4} and counts["trials"] == 7
    assert "gaze_valid_video" not in out and len(out) == 7


def test_add_extra_refuses_tables_that_do_not_match():
    t = session_trials(4)
    e = extra_table(4).assign(session="P000_day-1", trial_ix=range(4))
    with pytest.raises(ValueError, match="number of rows"):
        add_extra(t, e.iloc[:3])
    with pytest.raises(ValueError, match="marker order"):
        add_extra(t, e.assign(marker=e.marker.to_numpy()[::-1]))
    with pytest.raises(ValueError, match="without the columns"):
        add_extra(t, e.drop(columns=FOOOF))


def simulated(seed, slope=0.0, carried_by=None):
    """Trials with every signal and covariate. `slope`: the exponent follows arousal directly;
    `carried_by`: a covariate follows arousal and moves the exponent."""
    t = simulate_trials(30, 30, beta_arousal_w=slope, seed=seed).assign(ecg_ok=True)
    rng = np.random.default_rng(seed + 20)
    for c in (*OSC, *EYES, *SIGNALS[1:]):
        t[c] = rng.normal(0, 1, len(t))
    if carried_by:
        t[carried_by] = 0.5 * t.arousal_w + rng.normal(0, 0.5, len(t))
        t["exp_0_all_video"] = t.exp_0_all_video + 0.1 * t[carried_by]
    t["exponent"] = t.exp_0_all_video
    return t


def test_with_without_shows_a_link_carried_by_an_oscillation():
    r = with_without(simulated(0, carried_by="osc_beta_all_video"), OSC)
    h1 = r["h1"]
    assert h1["without"]["p"]["arousal_w"] < 0.001 and abs(h1["with"]["beta"]["arousal_w"]) < 0.015
    assert h1["change_pct"] > 70 and h1["without"]["n_trials"] == h1["with"]["n_trials"] == 900
    assert r["gain"]["change_pct"] > 50 and set(r) == {"n_trials_with_covariates", "h1", "h3", "gain"}


def test_with_without_keeps_a_link_of_its_own_and_uses_trials_with_covariates():
    t = simulated(1, slope=0.05)
    t.loc[:99, "sacc_amp_video"] = np.nan
    r = with_without(t, EYES)
    assert abs(r["h1"]["change_pct"]) < 15 and r["h1"]["with"]["p"]["arousal_w"] < 0.001
    assert r["n_trials_with_covariates"] == 800 == r["h1"]["with"]["n_trials"]
    assert r["h3"]["without"]["n_trials"] == r["h3"]["with"]["n_trials"] and np.isfinite(r["h3"]["change_pct"])
    assert r["gain"]["with"]["p"] < 0.001


def test_follow_finds_the_covariate_that_follows_arousal():
    r = follow(simulated(2, carried_by="sacc_n_video"), ("sacc_n_video", "osc_alpha_all_video"))
    assert r["sacc_n_video"]["p"]["arousal_w"] < 0.001 and r["sacc_n_video"]["beta"]["arousal_w"] > 0
    assert r["osc_alpha_all_video"]["p"]["arousal_w"] > 0.001 and r["sacc_n_video"]["signal_sd"] > 0


def test_method_compares_the_two_exponents_on_the_same_trials():
    t = simulated(3, slope=0.05)
    t[FOOOF] = t.exp_0_all_video + np.random.default_rng(9).normal(0, 0.05, len(t))
    t.loc[:49, FOOOF] = np.nan
    r = method(t)
    assert r["frozen"]["n_trials"] == r["fooof"]["n_trials"] == 850 and r["r_within"] > 0.9
    assert r["fooof"]["p"]["arousal_w"] < 0.001 and r["fooof"]["beta"]["arousal_w"] == pytest.approx(0.05, abs=0.015)
