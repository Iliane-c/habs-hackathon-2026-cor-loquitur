"""Tests of analysis/archive/analysis/coupling.py (brain -> heart and heart -> brain prediction) on simulated data."""
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "analysis" / "archive" / "analysis"))
from coupling import BRAIN, HEART, cross_video_null, directed, r2_by, run  # noqa: E402
from decode import add_target  # noqa: E402


def people(seed=0, n_participants=40, n_trials=40, personal=1.0, shared=0.0, low_arousal_coupling=1.0, n_videos=80):
    """A brain-heart link inside each person (`personal`), a video driving both organs (`shared`),
    and a link weaker in low-arousal trials when low_arousal_coupling < 1."""
    rng = np.random.default_rng(seed)
    video_effect = rng.normal(0, 1, n_videos)
    rows = []
    for i in range(n_participants):
        mean = rng.normal(5, 1.5)
        for j in rng.choice(n_videos, n_trials, replace=False):
            arousal = mean + rng.normal(0, 1)
            common = rng.normal(0, 1)
            row = {"participant_id": f"P{i:03d}", "video": f"v{j}", "arousal": arousal}
            row["_c"] = common
            rows.append(row)
    t = add_target(pd.DataFrame(rows))
    k = np.where(t.y == 1, 1.0, low_arousal_coupling) * personal
    v = video_effect[t.video.str[1:].astype(int)] * shared
    for c in BRAIN:
        t[c] = k * t._c + v + rng.normal(0, 1, len(t))
    for c in HEART:
        t[c] = k * t._c + v + rng.normal(0, 1, len(t))
    t["exp_0_all_video"] = t[list(BRAIN)].mean(axis=1) + rng.normal(0, 0.3, len(t))
    return t.drop(columns="_c")


def test_r2_by_groups_and_bootstrap():
    y = np.array([1.0, -1.0, 2.0, -2.0])
    out = r2_by(y, y.copy(), np.array([0, 0, 1, 1]), np.array([1, 0, 1, 0]))
    assert out == {"all": 1.0, "high": 1.0, "low": 1.0}
    assert r2_by(y, np.zeros(4), np.array([0, 0, 1, 1]), np.ones(4))["all"] == 0.0


def test_a_personal_link_is_predicted_in_new_people_and_noise_is_not():
    for personal, good in ((1.0, True), (0.0, False)):
        t = people(seed=1, personal=personal)
        d = directed(t, list(BRAIN), "dhr")
        assert (d["r2"]["all"] > 0.15) == good
        if not good:
            assert d["r2"]["all"] < 0.02


def test_cross_video_null_tells_a_personal_link_from_a_shared_video():
    personal = people(seed=2, personal=1.0, shared=0.0)
    shared = people(seed=3, personal=0.0, shared=1.5, n_trials=20, n_videos=30)
    p_personal = cross_video_null(personal, list(BRAIN), "dhr", n_perm=20)
    p_shared = cross_video_null(shared, list(BRAIN), "dhr", n_perm=20)
    assert p_personal["p"] <= 0.05 and p_personal["observed"] > p_personal["null_mean"] + 0.1
    assert p_shared["p"] > 0.05


def test_run_finds_a_link_that_weakens_at_low_arousal():
    weak = run(people(seed=4, low_arousal_coupling=0.2), n_perm=10, n_boot=200)
    flat = run(people(seed=5, low_arousal_coupling=1.0), n_perm=10, n_boot=200)
    for name in ("brain_to_heart", "heart_to_brain"):
        assert weak[name]["arousal"]["difference"] > 0.1 and weak[name]["arousal"]["ci"][0] > 0
        assert abs(flat[name]["arousal"]["difference"]) < 0.08      # p is calibrated: about 5 % below 0.05 with no effect
    assert set(weak["direction"]) >= {"difference", "ci", "p"}
    assert weak["exploratory"] is True and weak["n_trials"] == 1600


def test_artefact_checks_split_by_leak_subsets_and_cleaning():
    from coupling import APERIODIC, artefact_checks
    t = people(seed=6)
    t["session"] = t.participant_id + "_day-1"
    t["marker"] = t.groupby("participant_id").cumcount()
    sessions = t.session.unique()
    leak = pd.Series(np.linspace(0, 1, len(sessions)), index=sessions)
    clean = t[t.session.isin(sessions[:20])][["session", "marker", *APERIODIC]].copy()
    clean[list(APERIODIC)] = np.random.default_rng(0).normal(0, 1, (len(clean), len(APERIODIC)))   # cleaning kills the link
    r = artefact_checks(t, leak, clean, n_boot=200)
    assert r["aperiodic_only"]["r2"]["all"] > 0.1 and r["band_only"]["r2"]["all"] > 0.1
    assert set(r["aperiodic_only"]["arousal"]) == {"difference", "ci", "p"}
    assert abs(r["leak"]["difference"]) < 0.1                        # no leak effect in these data
    c = r["cleaned"]
    assert c["n_sessions"] == 20 and c["before"] > 0.1 and c["after"] < 0.05 and c["difference"]["ci"][0] > 0


def test_beyond_emg_removes_a_link_carried_by_the_muscles_only():
    rng = np.random.default_rng(7)
    t = people(seed=7, personal=0.0)
    t["emg_all_video"] = rng.normal(0, 1, len(t))
    for c in (*BRAIN, *HEART):
        t[c] = t[c] + t.emg_all_video
    raw = directed(t, list(BRAIN), "dhr")["r2"]["all"]
    beyond = directed(t, list(BRAIN), "dhr", control=["emg_all_video"])["r2"]["all"]
    assert raw > 0.15 and beyond < 0.02
    linked = people(seed=8, personal=1.0).assign(emg_all_video=rng.normal(0, 1, 1600))
    assert directed(linked, list(BRAIN), "dhr", control=["emg_all_video"])["r2"]["all"] > 0.15
    r = run(t, n_perm=5, n_boot=100, control=["emg_all_video"])
    assert r["control"] == ["emg_all_video"] and r["brain_to_heart"]["r2"]["all"] < 0.02
