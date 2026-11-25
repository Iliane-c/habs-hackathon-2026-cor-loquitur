"""Tests of analysis/archive/analysis/hep.py on simulated trials."""
import sys

import numpy as np
import pandas as pd

from conftest import ROOT

sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "analysis" / "archive" / "analysis"))
from hep import add_hep, run  # noqa: E402


def trials(seed=0, effect=0.5, n_participants=30, n_trials=30):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_participants):
        mean = rng.normal(5, 1)
        for j in range(n_trials):
            a = mean + rng.normal(0, 1.5)
            rows.append({"participant_id": f"P{i:03d}", "session": f"P{i:03d}_day-1", "marker": j, "video": f"v{j}",
                         "cohort": 1 + i % 2, "order": j, "keep_eeg": True, "arousal": a, "valence": rng.normal(5, 1.5),
                         "emg_all_video": rng.normal(0, 1), "hr_video": rng.normal(70, 5), "_a": a - mean})
    t = pd.DataFrame(rows)
    hep = t[["session", "marker"]].copy()
    for r in ("frontal", "central", "posterior"):
        hep[f"hep_{r}"] = effect * t._a + rng.normal(0, 1, len(t))
        hep[f"heps_{r}"] = rng.normal(0, 1, len(t))
    hep["hep_ecg"], hep["heps_ecg"], hep["hep_n"] = rng.normal(0, 1, len(t)), rng.normal(0, 1, len(t)), 10
    return add_hep(t.drop(columns="_a"), hep)


def test_add_hep_matches_trials_and_averages_frontal_and_central():
    t = trials()
    assert len(t) == 900 and np.allclose(t.hep_fc, (t.hep_frontal + t.hep_central) / 2)


def test_run_finds_an_arousal_effect_on_the_hep_and_none_on_the_surrogate():
    r = run(trials(seed=1, effect=0.5))
    assert r["main"]["ci"]["arousal_w"][0] > 0 and r["cardiac"]["ci"]["arousal_w"][0] > 0
    assert r["surrogate"]["p"]["arousal_w"] > 0.01
    assert set(r["regions"]) == {"frontal", "central", "posterior"} and r["n_trials_with_hep"] == 900
    flat = run(trials(seed=2, effect=0.0))
    assert flat["main"]["p"]["arousal_w"] > 0.01
