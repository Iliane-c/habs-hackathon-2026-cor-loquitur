"""Tests for the exploration/confirmation participant split (small fixtures only)."""
import numpy as np
import pandas as pd
import pytest

from extraction.split import make_split, sessions_on_hub

SIZES = {1: 50, 2: 30, 3: 20}


@pytest.fixture
def labels_three_cohorts():
    """Cohorts of 50/30/20 participants with arousal, plus one HELD participant."""
    rows = [
        {"cohort": c, "participant_id": f"C{c}_{i:03d}", "day": 1.0, "rating_arousal": 5.0}
        for c, n in SIZES.items()
        for i in range(n)
    ]
    rows.append({"cohort": 1, "participant_id": "HELD", "day": 1.0, "rating_arousal": np.nan})
    return pd.DataFrame(rows)


@pytest.fixture
def sessions_all(labels_three_cohorts):
    pids = sorted(labels_three_cohorts["participant_id"].unique())
    return pd.DataFrame({"participant_id": pids, "day": 1})


def test_sessions_need_video_and_rest_on_same_day():
    paths = ["PREPROCESSED/P001/P001_day-1_task-emotion-video_multimodal.bdf",
             "PREPROCESSED/P001/P001_day-1_task-resting-state_multimodal.bdf",
             "PREPROCESSED/P002/P002_day-1_task-emotion-video_multimodal.bdf",
             "CURATED/P003/P003_day-1_task-emotion-video_multimodal.bdf"]
    assert sessions_on_hub(paths).to_dict("records") == [{"participant_id": "P001", "day": 1}]


def test_split_is_disjoint_stratified_and_reproducible(labels_three_cohorts, sessions_all):
    s = make_split(labels_three_cohorts, sessions_all)
    assert not set(s["exploration"]) & set(s["confirmation"])
    for c, n in [(1, 50), (2, 30), (3, 20)]:
        assert sum(p.startswith(f"C{c}") for p in s["exploration"]) == round(0.2 * n)
    assert s == make_split(labels_three_cohorts, sessions_all)


def test_participant_without_arousal_or_session_is_excluded(labels_three_cohorts, sessions_all):
    s = make_split(labels_three_cohorts, sessions_all)
    assert "HELD" not in s["exploration"] + s["confirmation"]


def test_forced_participants_go_to_exploration_within_quota(labels_three_cohorts, sessions_all):
    s = make_split(labels_three_cohorts, sessions_all, force_exploration=["C1_007", "C1_013"])
    assert {"C1_007", "C1_013"} <= set(s["exploration"])
    assert sum(p.startswith("C1") for p in s["exploration"]) == 10
