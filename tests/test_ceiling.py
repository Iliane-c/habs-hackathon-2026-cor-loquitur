import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import ceiling  # noqa: E402


def test_sibling_pairs_need_two_videos_of_a_theme():
    lab = pd.DataFrame({"participant_id": ["A"] * 3, "day": [1, 2, 1], "video": ["x_1", "x_2", "y_1"],
                        "video_theme": ["x", "x", "y"], "rating_arousal": [8.0, 6, 2]})
    pr = ceiling.sibling_pairs(lab)
    assert len(pr) == 1 and not pr.same_day.iloc[0]


def test_ceiling_is_perfect_without_noise_and_falls_with_it():
    assert ceiling.ceiling_accuracy(1.0) > 0.99
    assert 0.5 < ceiling.ceiling_accuracy(0.3) < ceiling.ceiling_accuracy(0.6) < 0.99


def test_non_numeric_ratings_are_dropped():
    lab = pd.DataFrame({"participant_id": ["A"] * 3, "day": [1, 2, 1], "video": ["x_1", "x_2", "x_3"],
                        "video_theme": ["x", "x", "x"], "rating_arousal": ["8", "6", "TESTSUBJECT"]})
    assert len(ceiling.sibling_pairs(lab)) == 1
