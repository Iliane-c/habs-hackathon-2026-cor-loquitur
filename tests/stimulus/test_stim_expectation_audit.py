import numpy as np
import pandas as pd

from stimulus import audit, expectation
from stimulus.tables import load_labels, load_videos, rated


def _trials(felt_first, expected, felt_second=None):
    n = len(expected)
    return pd.DataFrame({"participant_id": ["P0"] * n, "day": 1, "start_marker": range(n), "video": "v",
                         "expected_emotion_label": expected, "expected_emotion_source": "personalised",
                         "self_reported_emotion_1": felt_first,
                         "self_reported_emotion_2": felt_second or [np.nan] * n,
                         "self_reported_emotion_3": [np.nan] * n, "rating_arousal": 5.0, "rating_valence": 5.0})


def test_congruence_ignores_case_and_spaces_and_uses_all_reports():
    t = expectation.congruence_table(_trials(["Joy ", "fear", "anger"], ["joy", "Joy", "sadness"],
                                             felt_second=[np.nan, "joy", np.nan]))
    assert t.congruent_first.tolist() == [True, False, False]
    assert t.congruent_any.tolist() == [True, True, False]
    assert t.n_reported.tolist() == [1, 2, 1]


def test_trials_without_a_report_or_of_another_source_are_dropped():
    d = _trials(["joy", np.nan], ["joy", "joy"])
    assert len(expectation.congruence_table(d)) == 1
    assert expectation.congruence_table(d, source="default").empty


def test_wilson_interval_contains_the_proportion():
    lo, hi = expectation.wilson(30, 100)
    assert lo < 0.3 < hi and 0 <= lo and hi <= 1


def test_chance_rate_is_below_a_strong_observed_congruence(dataset):
    table = expectation.congruence_table(rated(load_labels(dataset)))
    res = expectation.chance_rate(table, n_perm=100, seed=0)
    assert res["observed"] > res["chance_95"][1] and res["p"] < 0.05


def test_audit_measures_time_to_next_event(dataset):
    events = audit.presentation_events(sorted(dataset.glob("PREPROCESSED/*/*_metadata.json")))
    assert np.allclose(events.to_next_event_s, 2.5)          # each clip is followed by a rating at +2.5 s
    table = audit.compare_with_files(events, load_videos(dataset))
    summary = audit.summary(table)
    assert summary["n_clips"] == 6 and summary["min_time_to_next_event_s"] == 2.5
    assert not summary["stored_duration_available"]


def test_clip_path_tolerates_a_case_mismatch(tmp_path):
    from stimulus.tables import clip_path
    folder = tmp_path / "videos" / "injustice"
    folder.mkdir(parents=True)
    (folder / "Injustice_2.mp4").write_bytes(b"")
    assert clip_path("injustice/injustice_2.mp4", tmp_path).is_file()
    assert clip_path("videos/injustice/injustice_2.mp4", tmp_path).is_file()


def test_audit_summary_uses_the_recorded_presentation_duration():
    table = pd.DataFrame({"duration_s": [7.3, 15.0, 490.0], "to_next_median_s": [17.0, 18.5, 20.0],
                          "stored_median_s": [10.0, 10.0, 10.0]})
    s = audit.summary(table)
    assert s["stored_durations_s"] == [10.0]
    assert s["n_clips_longer_than_shown"] == 2          # the 15-s and 490-s files were cut to 10 s
