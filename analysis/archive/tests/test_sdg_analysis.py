"""Tests of analysis/archive/analysis/sdg.py: the PSV-SDG brain-heart model and its test against rated arousal."""
import sys

import numpy as np
import pandas as pd

from conftest import ROOT

sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "analysis" / "archive" / "analysis"))
from sdg import (COEFS, brain_to_heart, heart_to_brain, hrv_coefficients, poincare, run,  # noqa: E402
                 trial_values)


def beats(n=900, seed=0):
    rng = np.random.default_rng(seed)
    return np.cumsum(0.8 + 0.05 * rng.standard_normal(n))


def test_poincare_gives_sd1_and_sd2_times_ten_around_their_whole_session_values():
    t = beats()
    grid = np.arange(20.0, 600.0)
    csi, cvi = poincare(t, grid)
    ibi = np.diff(t)
    sd1 = np.sqrt(0.5 * np.std(np.diff(ibi), ddof=1) ** 2)
    sd2 = np.sqrt(2 * np.std(ibi, ddof=1) ** 2 - 0.5 * np.std(np.diff(ibi), ddof=1) ** 2)
    assert np.isclose(np.nanmean(cvi), 10 * sd1) and np.isclose(np.nanmean(csi), 10 * sd2)
    assert np.all(np.isfinite(csi)) and np.nanstd(cvi) > 0


def test_hrv_coefficients_are_finite_and_grow_with_the_spread_of_the_intervals():
    calm, wild = beats(seed=1), np.cumsum(0.8 + 0.15 * np.random.default_rng(1).standard_normal(900))
    grid = np.arange(20.0, 600.0)
    cs_calm, cp_calm = hrv_coefficients(calm, grid)
    cs_wild, cp_wild = hrv_coefficients(wild, grid)
    assert np.all(np.isfinite(cs_calm)) and np.all(np.isfinite(cp_calm))
    assert np.nanmean(np.abs(cp_wild)) > 2 * np.nanmean(np.abs(cp_calm))


def test_heart_to_brain_recovers_the_lagged_coefficient_of_a_simulated_arx():
    rng = np.random.default_rng(2)
    u = rng.normal(5, 1, 400)
    y = np.zeros(400)
    y[0] = 20
    for k in range(1, 400):
        y[k] = 0.5 * y[k - 1] + 2.0 * u[k - 1] + 0.01 * rng.standard_normal()
    b = heart_to_brain(y, u)
    assert np.nanmedian(b) == np.clip(np.nanmedian(b), 1.95, 2.05)
    assert np.isnan(b[-1]) and np.isfinite(b[200])                 # centred windows: no value near the edges


def test_brain_to_heart_is_the_mean_ratio_of_the_cardiac_coefficient_to_the_eeg_power():
    b = brain_to_heart(np.full(100, 1.5), np.full(100, 3.0))
    assert np.allclose(b[20:80], 2.0) and np.isnan(b[0]) and np.isnan(b[-1])


def test_trial_values_average_the_series_over_each_video():
    series = pd.DataFrame({"t": np.arange(100.0), "x": np.arange(100.0)})
    v = trial_values(series, np.array([10.0, 50.0]), ["x"])
    assert np.allclose(v.x, [14.5, 54.5])                         # centres 10..19 and 50..59


def trials(seed=0, effect=0.5, n_participants=30, n_trials=30):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_participants):
        mean = rng.normal(5, 1)
        for j in range(n_trials):
            a = mean + rng.normal(0, 1.5)
            row = {"participant_id": f"P{i:03d}", "session": f"P{i:03d}_day-1", "marker": j, "video": f"v{j}",
                   "cohort": 1 + i % 2, "order": j, "keep_eeg": True, "arousal": a, "valence": rng.normal(5, 1.5),
                   "emg_all_video": rng.normal(0, 1)}
            for c in COEFS:
                row[f"sdg_{c}_alpha"] = effect * (a - mean) + rng.normal(0, 1)
                row[f"sdgs_{c}_alpha"] = rng.normal(0, 1)
            rows.append(row)
    return pd.DataFrame(rows)


def test_run_finds_the_arousal_effect_on_the_coefficients_and_not_on_the_shifted_control():
    r = run(trials(seed=3), bands=("alpha",))
    for c in COEFS:
        assert r["models"][f"{c}_alpha"]["ci"]["arousal_w"][0] > 0
        assert r["models"][f"{c}_alpha"]["p_holm"] <= r["models"][f"{c}_alpha"]["p"]["arousal_w"] * len(COEFS)
    assert all(m["p"]["arousal_w"] > 0.001 for m in r["shifted"].values())
    assert r["exploratory"] and r["n_tests"] == len(COEFS)


def test_add_sdg_reads_the_series_and_beats_and_gives_normal_scores_per_session(tmp_path):
    from sdg import BANDS, add_sdg
    rng = np.random.default_rng(4)
    t = np.arange(1.0, 600.0)
    tab = pd.DataFrame({"t": t, **{f"pow_{b}_all": rng.gamma(4, 1, len(t)) for b in BANDS}})
    tab.to_csv(tmp_path / "P001_day-1.sdg.csv.gz", index=False)
    np.save(tmp_path / "P001_day-1.beats.npy", beats(seed=4))
    tr = pd.DataFrame({"session": "P001_day-1", "participant_id": "P001", "marker": range(20),
                       "onset": 30.0 + 25 * np.arange(20)})
    out = add_sdg(tr, tmp_path)
    cols = [f"{p}_{c}_{b}" for p in ("sdg", "sdgs") for c in COEFS for b in BANDS]
    assert len(out) == 20 and set(cols) <= set(out.columns)
    assert out[cols].notna().all().all() and np.allclose(out[cols].mean(), 0, atol=1e-9)


def test_run_tests_the_real_minus_shifted_difference_with_holm():
    t = trials(seed=5, effect=0.0)
    rng = np.random.default_rng(5)
    a_w = t.arousal - t.groupby("participant_id").arousal.transform("mean")
    level = 0.5 * a_w                                            # shared by real and shifted: EEG level
    for c in COEFS:
        t[f"sdg_{c}_alpha"] = level + rng.normal(0, 1, len(t))
        t[f"sdgs_{c}_alpha"] = level + rng.normal(0, 1, len(t))
    t["sdg_cvi2b_alpha"] += 0.5 * a_w                            # true coupling on one coefficient only
    r = run(t, bands=("alpha",))
    d = r["difference"]
    assert d["cvi2b_alpha"]["ci"]["arousal_w"][0] > 0 and d["cvi2b_alpha"]["p_holm"] < 0.05
    assert all(d[f"{c}_alpha"]["p"]["arousal_w"] > 0.001 for c in COEFS if c != "cvi2b")
