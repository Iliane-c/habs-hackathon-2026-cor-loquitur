import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analysis"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import repeats  # noqa: E402


def _labels():
    rows = [
        # P1 sees clip a on day 1 and again on day 2; clip b once
        ("P1", 1, 10, "a", 1.0), ("P1", 1, 11, "b", 2.0), ("P1", 2, 10, "a", 1.0),
        # P2 sees clip a twice on the same day, without a recorded order
        ("P2", 1, 10, "a", np.nan), ("P2", 1, 12, "a", np.nan),
        # P3 sees each clip once
        ("P3", 1, 10, "a", 1.0), ("P3", 1, 11, "b", 2.0),
    ]
    return pd.DataFrame(rows, columns=["participant_id", "day", "start_marker", "video", "video_presentation_order"])


def test_ranks_count_viewings_across_days():
    r = repeats.viewing_ranks(_labels()).set_index(["participant_id", "day", "start_marker"])
    assert r.loc[("P1", 1, 10), "view_rank"] == 1
    assert r.loc[("P1", 2, 10), "view_rank"] == 2 and bool(r.loc[("P1", 2, 10), "is_repeat"])
    assert not r.loc[("P3", 1, 11), "is_repeat"]


def test_same_day_repeats_without_order_are_flagged():
    r = repeats.viewing_ranks(_labels())
    p2 = r[r.participant_id == "P2"]
    assert p2.is_repeat.sum() == 1 and not p2.order_known.any()
    assert r[r.participant_id == "P1"].order_known.all()


def test_summary_per_subset():
    s = repeats.summarise(repeats.viewing_ranks(_labels()), {"exploration": ["P1", "P2"], "confirmation": ["P3"]})
    assert s["exploration"]["n_repeat_trials"] == 2
    assert s["exploration"]["clips_repeated_within_one_day"] == 1
    assert s["confirmation"]["n_repeat_trials"] == 0
