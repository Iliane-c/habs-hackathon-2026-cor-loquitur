"""Tests of analysis/archive/analysis/explore.py on synthetic session files."""
import json
import sys

import numpy as np
import pandas as pd

from conftest import ROOT

sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "analysis" / "archive" / "analysis"))
import explore  # noqa: E402


def write_session(folder, pid, halves, n=20, seed=0, arousal="x", day=1, shift=0.0, emg_load=0.0,
                  nan_rows=0):
    """One session csv.gz + json; `halves[i]` is the correlation of the two halves of setting i.

    `shift` is added to both halves of every trial (a session-level offset); `emg_load` adds
    that multiple of each half's EMG to it (muscle-driven agreement); the first `nan_rows`
    trials get NaN exponents.
    """
    rng = np.random.default_rng(seed)
    emg_a, emg_b = rng.standard_normal(n), rng.standard_normal(n)
    emg_b = 0.9 * emg_a + 0.44 * emg_b                       # the muscle tone persists across halves
    cols = {"participant_id": pid, "day": day, "keep_eeg": True, "keep_hr": True, "reason": "",
            "order": np.arange(n), "arousal": arousal, "valence": arousal, "rating_arousal": arousal,
            "junk": "never loaded", "emg_all_video": emg_a + emg_b,
            "emg_all_first_half": emg_a, "emg_all_second_half": emg_b}
    for i, rho in enumerate(halves):
        a = rng.standard_normal(n)
        b = rho * a + np.sqrt(1 - rho ** 2) * rng.standard_normal(n)
        a, b = a + shift + emg_load * emg_a, b + shift + emg_load * emg_b
        a[:nan_rows] = b[:nan_rows] = np.nan
        for kind in ("exp", "off"):
            cols[f"{kind}_{i}_all_first_half"], cols[f"{kind}_{i}_all_second_half"] = a, b
            cols[f"{kind}_{i}_all_video"] = a + b
    pd.DataFrame(cols).to_csv(folder / f"{pid}_day-{day}.csv.gz", index=False, compression="gzip")
    (folder / f"{pid}_day-{day}.json").write_text(json.dumps({"ecg_ok": True, "leak": {"Fz": 1.0 + seed}}))


def run_on(folder, halves, arousal="x", n_sessions=6, **kw):
    for s in range(n_sessions):
        write_session(folder, f"P{s:03d}", halves, seed=s, arousal=arousal, **kw)
    return explore.analyse(folder)


def value(table, metric, setting):
    t = table[(table.metric == metric) & (table.setting == setting)]
    return t[t.region.isin(["all", ""])].value.iloc[0]


def test_never_reads_ratings_or_unlisted_columns(tmp_path):
    res = run_on(tmp_path, [0.5, 0.5], arousal="not a number")   # would crash a numeric parse
    cols = set(res["frame"].columns)
    assert not {"arousal", "valence", "rating_arousal", "junk"} & cols
    assert {"keep_eeg", "order", "emg_all_first_half", "exp_0_all_video"} <= cols


def test_reliability_ranks_correlated_halves_first(tmp_path):
    res = run_on(tmp_path, [0.0, 0.9, 0.0, 0.0])
    rel = res["reliability"]
    r = lambda i: rel[(rel.setting == i) & (rel.region == "all")].value.iloc[0]
    assert r(1) > r(0) + 0.5
    assert res["proposed"] == 1


def test_reliability_is_computed_within_session(tmp_path):
    # Two days per participant with a large day offset: pooling the days would inflate it.
    for s in range(6):
        write_session(tmp_path, f"P{s:03d}", [0.0], seed=s, day=1)
        write_session(tmp_path, f"P{s:03d}", [0.0], seed=s + 10, day=2, shift=10.0)
    res = explore.analyse(tmp_path)
    assert abs(value(res["table"], "reliability_exp", 0)) < 0.3
    assert abs(value(res["table"], "reliability_exp_raw", 0)) < 0.3


def test_emg_driven_agreement_is_removed_by_residualising(tmp_path):
    res = run_on(tmp_path, [0.0], emg_load=3.0)
    assert value(res["table"], "reliability_exp_raw", 0) > 0.6       # halves agree through the EMG
    assert abs(value(res["table"], "reliability_exp", 0)) < 0.3      # not once it is regressed out


def test_nan_fraction_of_video_exponent_is_reported(tmp_path):
    res = run_on(tmp_path, [0.5, 0.5], nan_rows=5)
    assert value(res["table"], "nan_fraction_exp_all_video", 0) == 0.25


def test_tie_goes_to_index_zero():
    assert explore.select([0.80, 0.815, 0.3]) == 0
    assert explore.select([0.50, 0.80, 0.3]) == 1
    assert explore.select([0.70, 0.73, 0.725]) == 1
