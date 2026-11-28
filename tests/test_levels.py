"""Tests of analysis/readout/levels.py (video level against person level) on simulated trials only."""
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
from levels import person_level, regions, variance_parts, video_level  # noqa: E402
from multimodal import SIGNALS  # noqa: E402


def crossed(seed=0, n_participants=60, n_videos=80, seen=40, sd_p=1.0, sd_v=1.5, sd_e=1.0,
            video_slope=0.0, person_slope=0.0):
    """Ratings = participant + video + idiosyncratic part; a signal follows the video part of the
    arousal rating with `video_slope` and the idiosyncratic part with `person_slope`."""
    rng = np.random.default_rng(seed)
    a_p, a_v = rng.normal(0, sd_p, n_participants), rng.normal(0, sd_v, n_videos)
    rows = []
    for i in range(n_participants):
        for k, j in enumerate(rng.choice(n_videos, seen, replace=False)):
            idio = rng.normal(0, sd_e)
            rows.append({"participant_id": f"P{i:03d}", "video": f"v{j}", "order": k, "cohort": i % 2 + 1,
                         "keep_eeg": True, "arousal": 5 + a_p[i] + a_v[j] + idio,
                         "valence": 5 + rng.normal(0, 1.5), "emg_all_video": rng.normal(),
                         "exponent": video_slope * a_v[j] + person_slope * idio + rng.normal(0, 1)})
    return pd.DataFrame(rows)


def test_variance_parts_recovers_planted_variances():
    r = variance_parts(crossed(n_participants=120, n_videos=150))
    v = r["variance"]
    assert v["participant"] == pytest.approx(1.0, rel=0.35) and v["video"] == pytest.approx(2.25, rel=0.3)
    assert v["residual"] == pytest.approx(1.0, rel=0.1) and sum(r["share"].values()) == pytest.approx(1.0)
    assert r["n_participants"] == 120 and r["n_videos"] == 150 and r["n_trials"] == 4800


def test_video_level_finds_what_the_video_does_to_everyone():
    t = crossed(seed=1, video_slope=0.5)
    r = video_level(t, "exponent")
    assert r["n_videos"] == 80 and r["p"]["arousal"] < 0.001 and r["beta"]["arousal"] > 0
    assert r["p"]["valence"] > 0.001 and r["r_arousal"] > 0.8
    assert abs(person_level(t, "exponent")["beta"]["arousal_w"]) < 0.05      # nothing left within a video


def test_person_level_finds_the_idiosyncratic_link():
    t = crossed(seed=2, person_slope=0.5)
    r = person_level(t, "exponent")
    assert r["p"]["arousal_w"] < 0.001 and r["beta"]["arousal_w"] > 0.2
    v = video_level(t, "exponent")
    assert v["beta"]["arousal"] < r["beta"]["arousal_w"] * 2      # no extra video effect was planted


def test_video_level_leaves_out_rarely_seen_videos():
    t = crossed(seed=3)
    counts = t.video.value_counts()
    assert video_level(t, "exponent", min_viewers=int(counts.median()))["n_videos"] < 80


def test_regions_reports_h1_and_gain_per_region():
    t = crossed(seed=4, n_participants=30, n_videos=40, seen=25, person_slope=0.4)
    rng = np.random.default_rng(9)
    for s in SIGNALS[1:]:
        t[s] = rng.normal(0, 1, len(t))
    t["exp_0_central_video"], t["emg_central_video"] = t.exponent, rng.normal(0, 1, len(t))
    r = regions(t, names=("central",))
    assert set(r) == {"central"} and r["central"]["h1"]["p"]["arousal_w"] < 0.001
    assert set(r["central"]["gain"]) == {"arousal", "valence"} and r["central"]["gain"]["arousal"]["p"] < 0.001
