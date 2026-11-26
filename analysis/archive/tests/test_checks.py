"""Tests of analysis/archive/analysis/checks.py (baseline, eyes, video-level heart link) on simulated trials only."""
import sys

import numpy as np

from conftest import ROOT

sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "analysis" / "archive" / "analysis"))
from checks import baseline, eyes, placebo, video_link  # noqa: E402
from confirm import add_centred  # noqa: E402
from test_confirm import simulate_trials  # noqa: E402


def with_pre(seed, state_slope=0.0, reaction_slope=0.0):
    """`state_slope`: a passing state moves the rating and the exponent before and during the video.
    `reaction_slope`: the rating moves the exponent during the video only."""
    t = simulate_trials(40, 30, beta_arousal_w=0.0, seed=seed)
    rng = np.random.default_rng(seed + 3)
    state = rng.normal(0, 1, len(t))
    person = t.groupby("participant_id").exp_0_all_video.transform("mean")
    t["arousal"] = t.arousal + state
    t = add_centred(t.drop(columns=["arousal_w", "arousal_b", "valence_w", "valence_b"]))
    t["exp_0_all_pre"] = person + state_slope * state + rng.normal(0, 0.2, len(t))
    t["exp_0_all_video"] = t.exp_0_all_video + state_slope * state + reaction_slope * t.arousal_w
    t["emg_all_pre"] = rng.normal(0, 1, len(t))
    return t


def test_baseline_shows_a_state_already_there_before_the_video():
    r = baseline(with_pre(0, state_slope=0.1))
    assert r["video"]["p"]["arousal_w"] < 0.001 and r["pre"]["p"]["arousal_w"] < 0.001
    assert abs(r["change"]["beta"]["arousal_w"]) < 0.015
    assert r["video"]["n_trials"] == r["pre"]["n_trials"] == r["change"]["n_trials"] == r["adjusted"]["n_trials"]


def test_baseline_shows_a_reaction_to_the_video():
    r = baseline(with_pre(1, reaction_slope=0.05))
    assert r["change"]["p"]["arousal_w"] < 0.001 and r["adjusted"]["p"]["arousal_w"] < 0.001
    assert abs(r["pre"]["beta"]["arousal_w"]) < 0.015


def test_eyes_shows_a_link_carried_by_blinks():
    t = simulate_trials(40, 30, beta_arousal_w=0.0, seed=2)
    rng = np.random.default_rng(8)
    t["blink"] = 0.2 * t.arousal_w + rng.normal(0, 0.2, len(t))
    for region in ("all", "frontal"):
        t[f"exp_0_{region}_video"] = t.exp_0_all_video + 0.5 * t.blink
        t[f"emg_{region}_video"] = t.emg_all_video
    r = eyes(t)
    assert set(r) == {"all", "frontal"}
    assert r["frontal"]["without"]["p"]["arousal_w"] < 0.001 and abs(r["frontal"]["with"]["beta"]["arousal_w"]) < 0.02
    assert r["frontal"]["change_pct"]["arousal_w"] > 70


def test_video_link_finds_what_videos_do_to_both_signals():
    t = simulate_trials(60, 40, beta_arousal_w=0.0, seed=4).assign(ecg_ok=True)
    codes = t.video.str[1:].astype(int)
    push = np.sin(codes * 1.7)                              # one value per video
    t["hr_pre"] = t.hr_video - (3 * push + np.random.default_rng(5).normal(0, 2, len(t)))
    plain = video_link(t, min_viewers=10)
    assert plain["n_videos"] == 60 and plain["p"] > 0.001
    r = video_link(t.assign(exp_0_all_video=t.exp_0_all_video + 0.3 * push), min_viewers=10)
    assert r["p"] < 0.001 and r["beta"] > 0 and r["r"] > 0.5


def test_placebo_finds_no_link_with_neighbouring_trials_for_a_reaction():
    r = placebo(simulate_trials(40, 30, beta_arousal_w=0.05, seed=6))
    assert r["own"]["n_trials"] == r["previous"]["n_trials"] == r["next"]["n_trials"] == r["both"]["n_trials"] == 40 * 28
    assert r["own"]["p"]["arousal_w"] < 0.001 and r["both"]["p"]["arousal_w"] < 0.001
    assert abs(r["previous"]["beta"]["arousal_w"]) < 0.015 and abs(r["next"]["beta"]["arousal_w"]) < 0.015
    assert abs(r["both"]["previous"]["beta"]["arousal_prev_w"]) < 0.015
    assert set(r["both"]["previous"]["p"]) == {"arousal_prev_w", "valence_prev_w"}


def test_placebo_shows_a_slow_state_shared_by_neighbouring_trials():
    t = simulate_trials(40, 30, beta_arousal_w=0.0, seed=7)
    rng = np.random.default_rng(12)
    state = np.concatenate([np.convolve(rng.normal(0, 1, 34), np.ones(5) / np.sqrt(5), "valid") for _ in range(40)])
    t["arousal"] = t.arousal + 2 * state
    t["exp_0_all_video"] = t.exp_0_all_video + 0.1 * state
    r = placebo(t)
    assert r["own"]["p"]["arousal_w"] < 0.001
    assert r["previous"]["p"]["arousal_w"] < 0.001 and r["next"]["p"]["arousal_w"] < 0.001
    assert r["previous"]["beta"]["arousal_w"] > 0 and r["both"]["previous"]["p"]["arousal_prev_w"] < 0.01
