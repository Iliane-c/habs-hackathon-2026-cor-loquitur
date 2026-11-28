import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import crowd  # noqa: E402


def _toy(n_people=60, n_clips=80, body_noise=3.0, seed=0):
    """Every person sees every clip; the rating and the body both follow the clip's level, with noise."""
    rng = np.random.default_rng(seed)
    level = rng.standard_normal(n_clips)
    who = np.repeat(np.arange(n_people).astype(str), n_clips)
    video = np.tile(np.arange(n_clips).astype(str), n_people)
    lv = np.tile(level, n_people)
    rating = lv + rng.standard_normal(len(lv))
    p = lv + body_noise * rng.standard_normal(len(lv))
    return p, rating, who, video


def test_viewers_centres_and_counts_a_repeat_once():
    who = np.array(["A", "A", "A", "B", "B"])
    video = np.array(["v", "w", "v", "v", "w"])
    by = crowd.viewers(np.array([1.0, 0, 9, 2, 0]), np.array([4.0, 2, 9, 5, 1]), who, video)
    assert len(by["v"][0]) == 2 and len(by["w"][0]) == 2      # A's second viewing of v dropped
    assert np.isclose(by["v"][1][0], 4 - 5)                    # centred over A's three trials


def test_keep_clips_lowers_nmax_when_too_few_clips():
    by = {str(i): (np.zeros(35), np.zeros(35)) for i in range(60)}
    clips, nmax = crowd.keep_clips(by)
    assert nmax == 20 and len(clips) == 60


def test_a_crowd_of_noisy_bodies_recovers_the_clip():
    p, rating, who, video = _toy()
    by = crowd.viewers(p, rating, who, video)
    clips, nmax = crowd.keep_clips(by)
    grid = [1, 5, 20]
    s = crowd.summarise(crowd.curve(by, clips, grid, n_draws=40), grid)
    assert s["r_body"]["20"]["r"] > s["r_body"]["1"]["r"] + 0.3
    assert s["gain_ref_minus_1"]["ci"][0] > 0
    assert s["r_human"]["1"]["r"] > s["r_body"]["1"]["r"]      # one rating beats one noisy body
    assert s["K_bodies_worth_one_rating"] in (5, 20)


def test_a_body_blind_to_the_clip_gives_no_crowd_signal():
    p, rating, who, video = _toy()
    p = np.random.default_rng(1).standard_normal(len(p))
    by = crowd.viewers(p, rating, who, video)
    clips, _ = crowd.keep_clips(by)
    s = crowd.summarise(crowd.curve(by, clips, [1, 20], n_draws=40), [1, 20])
    lo, hi = s["r_body"]["20"]["ci"]
    assert lo < 0 < hi
