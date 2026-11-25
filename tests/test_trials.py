import numpy as np

from extraction.trials import trial_table


def test_trial_onsets_are_segment_relative(meta_three_videos, labels_three):
    t = trial_table(meta_three_videos, labels_three)
    assert t.onset.tolist() == [6.0, 30.0, 52.0] and t.order.tolist() == [0, 1, 2]


def test_eeg_and_hr_keep_are_split_with_reasons(meta_three_videos, labels_three):
    t = trial_table(meta_three_videos, labels_three)        # 70 s segment, onsets 6, 30, 52
    assert t.keep_eeg.tolist() == [True, True, True]        # 52 + 10 <= 70
    assert t.keep_hr.tolist() == [True, True, False]        # 52 + 20 > 70
    assert t.reason.tolist() == ["", "", "edge_hr"]
    assert "keep" not in t.columns


def test_too_early_trial_fails_both_conditions(meta_three_videos, labels_three):
    meta_three_videos["events"][1]["onset_s"] = 103.0       # onset 3 s: no room for the baseline
    t = trial_table(meta_three_videos, labels_three)
    assert not t.keep_eeg.iloc[0] and not t.keep_hr.iloc[0] and t.reason.iloc[0] == "edge_eeg;edge_hr"


def test_gaps_to_neighbouring_videos(meta_three_videos, labels_three):
    t = trial_table(meta_three_videos, labels_three)
    assert np.isnan(t.gap_prev.iloc[0]) and t.gap_prev.tolist()[1:] == [24.0, 22.0]
    assert np.isnan(t.gap_next.iloc[2]) and t.gap_next.tolist()[:2] == [24.0, 22.0]


def test_missing_rating_keeps_trial_without_arousal(meta_three_videos, labels_three):
    t = trial_table(meta_three_videos, labels_three.iloc[:2])
    assert len(t) == 3 and np.isnan(t.arousal.iloc[2])
    assert t.cohort.iloc[2] == 1 and t.video.iloc[2] == "v10112.mp4"


def test_events_outside_segment_are_ignored(meta_three_videos, labels_three):
    meta_three_videos["events"].append({**meta_three_videos["events"][1], "onset_s": 1e6})
    assert len(trial_table(meta_three_videos, labels_three)) == 3


def test_ratings_come_from_own_session_only(meta_three_videos, labels_three):
    t = trial_table(meta_three_videos, labels_three)
    assert t.arousal.tolist() == [5.0, 6.0, 7.0] and t.valence.tolist() == [4.0, 3.0, 2.0]
    assert t.participant_id.unique().tolist() == ["P001"] and t.day.unique().tolist() == [1]


def test_session_without_any_label_has_nan_cohort(meta_three_videos, labels_three):
    t = trial_table(meta_three_videos, labels_three.iloc[3:])
    assert len(t) == 3 and t.cohort.isna().all() and t.arousal.isna().all()
