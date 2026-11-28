import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import readability  # noqa: E402


def test_session_readability_skips_short_or_flat_sessions():
    s = np.r_[["P1_day-1"] * 12, ["P1_day-2"] * 5, ["P2_day-1"] * 12]
    p = np.r_[np.arange(12.0), np.arange(5.0), np.full(12, 0.5)]
    r = np.r_[np.arange(12.0), np.arange(5.0), np.arange(12.0)]
    df = readability.session_readability(p, r, s)
    assert list(df.session) == ["P1_day-1"] and df.rho.iloc[0] == 1 and df.day.iloc[0] == 1


def test_day_pairs_keep_days_one_and_two_only():
    df = pd.DataFrame({"participant": ["A", "A", "A", "B", "C"], "day": [1, 2, 3, 2, 1],
                       "rho": [0.1, 0.2, 0.9, 0.3, 0.4]})
    pr = readability.day_pairs(df)
    assert list(pr.index) == ["A"] and pr.rho_1.iloc[0] == 0.1 and pr.rho_2.iloc[0] == 0.2


def test_stability_finds_a_shared_trait_and_not_noise():
    rng = np.random.default_rng(0)
    t = rng.standard_normal(200)
    yes = readability.stability(t + 0.5 * rng.standard_normal(200), t + 0.5 * rng.standard_normal(200), n_perm=2000)
    no = readability.stability(rng.standard_normal(200), rng.standard_normal(200), n_perm=2000)
    assert yes["rho"] > 0.5 and yes["p"] < 0.01 and yes["ci"][0] > 0
    assert no["p"] > 0.01


def test_stability_controls_remove_a_shared_confound():
    rng = np.random.default_rng(1)
    c = rng.standard_normal(300)
    a, b = c + 0.3 * rng.standard_normal(300), c + 0.3 * rng.standard_normal(300)
    assert readability.stability(a, b, n_perm=1000)["p"] < 0.01
    assert readability.stability(a, b, c[:, None], n_perm=1000)["p"] > 0.01


def test_min_detectable_shrinks_with_n():
    assert 0.15 < readability.min_detectable(150) < 0.25 and readability.min_detectable(600) < 0.12


def test_quality_needs_heart_skin_and_breathing():
    t = pd.DataFrame({"ecg_ok": [True, True, False], "keep_hr": [True, True, True], "eda_ok": [True, False, True],
                      "resp_rate_pre": [12.0, 12, 12], "resp_rate_video": [14.0, 14, 14]})
    assert list(readability.trial_quality(t)) == [1, 0, 0]


def test_exploratory_reads_gender_whatever_its_case():
    rho = pd.Series([0.1, 0.3, 0.2, 0.4], index=["A", "B", "C", "D"])
    part = pd.DataFrame({"participant_id": list("ABCD"), "age": [20, 30, 40, 50],
                         "gender": ["Female", "Male", "female", "MALE"]})
    g = readability.exploratory(rho, part, n_boot=50)["gender_female_minus_male"]
    assert g["n"] == [2, 2] and abs(g["difference"] - (-0.2)) < 1e-9


def test_exploration_proba_learns_on_confirmation_and_predicts_new_trials():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(60), np.zeros(60)]
    yx = np.r_[np.ones(20), np.zeros(20)]
    emb = (y[None, :, None] * 2 + rng.standard_normal((2, 120, 4))).astype("float32")
    emb_x = (yx[None, :, None] * 2 + rng.standard_normal((2, 40, 4))).astype("float32")
    runs = {1: {"y": y, "emb_fusion_pre": emb, "emb_x_fusion_pre": emb_x}}
    hand = y[:, None] + rng.standard_normal((120, 2))
    hand_x = yx[:, None] + rng.standard_normal((40, 2))
    p = readability.exploration_proba(runs, runs, hand, hand_x, np.ones(120))
    assert p.shape == (40,) and p[:20].mean() > p[20:].mean() + 0.2
