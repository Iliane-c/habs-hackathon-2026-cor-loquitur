import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import components  # noqa: E402


def test_shared_part_leaves_the_participant_out():
    lab = pd.DataFrame({"participant_id": ["A", "A", "B", "B", "C", "C"],
                        "video": ["v", "w", "v", "w", "v", "w"],
                        "rating_arousal": ["8", "2", "6", "4", "7", "TESTSUBJECT"]})
    s = components.shared_part(lab).set_index(["participant_id", "video"]).s
    # centred ratings: A v +3 w -3 ; B v +1 w -1 ; C v 0 (only one rated video)
    assert np.isclose(s[("A", "v")], (1 + 0) / 2) and np.isclose(s[("C", "v")], (3 + 1) / 2)
    assert np.isclose(s[("A", "w")], -1) and ("C", "w") not in s.index


def test_split_rating_adds_up_and_centres():
    who = np.array(["A"] * 3 + ["B"] * 3)
    rating = np.array([1.0, 5, 9, 2, 4, 6])
    s_raw = np.array([0.5, 1.0, 3.0, -1.0, 0.0, 1.0])
    s, d = components.split_rating(rating, s_raw, who)
    c = rating - pd.Series(rating).groupby(who).transform("mean").to_numpy()
    assert np.allclose(s + d, c) and np.allclose(pd.Series(s).groupby(who).mean(), 0)


def test_compare_tells_which_part_the_prediction_follows():
    rng = np.random.default_rng(0)
    who = np.repeat(np.arange(100).astype(str), 20)
    s, d = rng.standard_normal(2000), rng.standard_normal(2000)
    out = components.compare(s + 0.5 * rng.standard_normal(2000), s, d, who, n_boot=200)
    assert out["r_shared"]["r"] > 0.8 and abs(out["r_personal"]["r"]) < 0.1
    assert out["shared_minus_personal"]["ci"][0] > 0
