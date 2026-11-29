"""Tests of model/predict.py (the prediction path of the delivered model) on simulated data only."""
import json
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT))
import process as entry  # noqa: E402
from model import combined, predict  # noqa: E402

sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
from decode import add_target  # noqa: E402


def people(seed=0, n_participants=40, n_trials=40, slope=1.0):
    """Ratings = participant mean + own part; `dhr` follows the own part, `eda` is noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_participants):
        mean, offset = rng.normal(5, 1.5), rng.normal(0, 5)
        for j in range(n_trials):
            own = rng.normal(0, 1)
            rows.append({"participant_id": f"P{i:03d}", "day": 1, "start_marker": 10100 + 2 * j, "video": f"v{j}",
                         "arousal": mean + own, "dhr": offset + slope * own + rng.normal(0, 1),
                         "eda": rng.normal(0, 1)})
    return add_target(pd.DataFrame(rows))


def labels_table():
    rows = []
    for pid, day, rated in (("P001", 1, True), ("P002", 1, False), ("P002", 2, False), ("P003", 1, False)):
        for j in range(3):
            rows.append({"cohort": 1, "participant_id": pid, "day": float(day), "video": f"v{j}.mp4",
                         "start_marker": 10100 + 2 * j, "final_emotion_label": "anger" if rated else np.nan,
                         "rating_arousal": 5.0 if rated else np.nan, "rating_valence": 5.0 if rated else np.nan})
    return pd.DataFrame(rows)


def test_targets_are_the_participants_without_any_label():
    labels = labels_table()
    assert predict.targets(labels) == [("P002", 1), ("P002", 2), ("P003", 1)]
    assert predict.targets(labels, ["P001"]) == [("P001", 1)]
    assert predict.targets(labels.iloc[0:0]) == []


def fake_session(data_dir, pid, day, labels, settings):
    """What extraction.extract.extract_session returns, without reading any file."""
    rows = pd.DataFrame({"participant_id": pid, "day": day, "cohort": 1, "marker": [10100, 10102, 10104],
                         "video": ["v0.mp4", "v1.mp4", "v2.mp4"], "onset": [10.0, 40.0, 70.0], "order": [0, 1, 2],
                         "arousal": np.nan, "valence": np.nan, "keep_eeg": True, "keep_hr": [True, True, False],
                         "reason": ["", "", "edge_hr"], "hr_pre": [70.0, 70.0, np.nan],
                         "hr_video": [75.0, 99.0, np.nan], "n_rr_pre": [5, 5, np.nan], "n_rr_video": [10, 10, np.nan]})
    return rows, {"ecg_ok": True, "rr_rejected_fraction": 0.01}, np.empty(0)


def fake_periph(data_dir, pid, day, labels):
    return pd.DataFrame({"participant_id": pid, "day": day, "marker": [10100, 10102, 10104], "onset": [10.0, 40.0, 70.0],
                         "eda_scr": [0.5, 0.2, 0.1], "eda_ok": [True, False, True], "pupil_dil": np.nan,
                         "pupil_valid_pre": np.nan, "pupil_valid_video": np.nan, "resp_rate_pre": 15.0,
                         "resp_rate_video": 16.0, "resp_amp_pre": 1.0, "resp_amp_video": 1.1, "resp_insp_video": 0.4})


def test_session_features_apply_the_rules_of_the_evaluated_model(monkeypatch):
    monkeypatch.setattr(predict, "extract_session", fake_session)
    monkeypatch.setattr(predict, "peripheral_session", fake_periph)
    f = predict.session_features("data", "P002", 1, labels_table(), ["dhr", "eda"], [])
    assert list(f.columns) == ["participant_id", "day", "start_marker", "dhr", "eda"]
    assert f.dhr[0] == 5.0 and np.isnan(f.dhr[1]) and np.isnan(f.dhr[2])     # |dhr| > 20 bpm, then no heart window
    assert f.eda[0] == pytest.approx(np.log1p(0.5)) and np.isnan(f.eda[1])   # eda_ok False
    with pytest.raises(NotImplementedError):
        predict.session_features("data", "P002", 1, labels_table(), ["hep_video"], [])


def fake_extra(data_dir, pid, day, labels, setting):
    """What extraction.extra.extra_session returns, without reading any file."""
    cols = {f"osc_{b}_{r}_video": [0.1, 0.2, 0.3] for b in ("theta", "alpha", "beta")
            for r in ("all", "frontal", "central", "posterior")}
    return pd.DataFrame({"participant_id": pid, "day": day, "marker": [10100, 10102, 10104], "onset": [10.0, 40.0, 70.0],
                         **cols, "expf_all_video": 1.0, "blink_n_video": [1.0, 2.0, 3.0], "sacc_n_video": [4.0, 5.0, 6.0],
                         "sacc_amp_video": [1.0, 1.5, 2.0], "gaze_disp_video": [0.3, 0.2, 0.1],
                         "gaze_valid_video": [0.9, 0.2, 0.9]})


def test_session_features_measure_the_eyes_and_the_bands_as_the_training_tables(monkeypatch):
    def session(data_dir, pid, day, labels, settings):
        rows, summary, beats = fake_session(data_dir, pid, day, labels, settings)
        return rows.assign(keep_eeg=[True, True, False], exp_0_all_video=1.5), summary, beats

    monkeypatch.setattr(predict, "extract_session", session)
    monkeypatch.setattr(predict, "peripheral_session", fake_periph)
    monkeypatch.setattr(predict, "extra_session", fake_extra)
    wanted = ["dhr", "blink_n_video", "osc_alpha_frontal_video"]
    f = predict.session_features("data", "P002", 1, labels_table(), wanted, [{"method": "censored", "band": [3, 30]}])
    assert list(f.columns) == ["participant_id", "day", "start_marker", *wanted] and len(f) == 3
    assert f.blink_n_video[0] == 1.0 and np.isnan(f.blink_n_video[1]) and f.blink_n_video[2] == 3.0   # gaze not valid
    assert f.osc_alpha_frontal_video[1] == 0.2 and np.isnan(f.osc_alpha_frontal_video[2])            # keep_eeg False
    with pytest.raises(ValueError, match="frozen settings"):
        predict.session_features("data", "P002", 1, labels_table(), wanted, [])


def test_entry_point_predicts_by_default_and_extracts_on_request(monkeypatch):
    calls = []
    monkeypatch.setattr(entry, "predict_process", lambda d, o: calls.append(("predict", d, o)))
    monkeypatch.setattr(entry, "extract_process", lambda d, o: calls.append(("extract", d, o)))
    monkeypatch.delenv("COR_MODE", raising=False)
    entry.process("d", "o")
    monkeypatch.setenv("COR_MODE", "extract")
    entry.process("d", "o")
    assert calls == [("predict", "d", "o"), ("extract", "d", "o")]
    monkeypatch.setenv("COR_MODE", "other")
    with pytest.raises(ValueError):
        entry.process("d", "o")


def combined_file(tmp_path):
    """A combined model whose `logistic` and `boosting` read dhr, eda and place."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    features = ["dhr", "eda", combined.PLACE]
    x = np.random.default_rng(0).standard_normal((40, 3))
    trees = HistGradientBoostingClassifier(max_iter=5).fit(x, (x[:, 0] > 0).astype(int))
    blend = {"features": features, "scaler_mean": [0, 0, 0], "scaler_scale": [1, 1, 1], "coef": [1.0, 0.5, 0.0],
             "intercept": 0.0}
    from test_model_combined import _member
    rng = np.random.default_rng(1)
    combined.save([_member(rng)], [_member(rng)], trees, {"blend": blend}, tmp_path / "c.npz",
                  tmp_path / combined.BOOSTING_FILE.name)
    return tmp_path / "c.npz"


def test_process_predicts_every_held_out_trial_even_when_a_session_fails(tmp_path, monkeypatch):
    data, out = tmp_path / "data", tmp_path / "out"
    data.mkdir()
    labels_table().to_csv(data / "labels_train.csv", index=False)

    def session(data_dir, pid, day, labels, settings):
        if pid == "P003":
            raise OSError("no recording")
        return fake_session(data_dir, pid, day, labels, settings)

    def no_windows(*args):
        raise ValueError("the heart or the EEG of the session cannot be used")

    monkeypatch.setattr(predict, "extract_session", session)
    monkeypatch.setattr(predict, "peripheral_session", fake_periph)
    monkeypatch.setattr(predict.fusion, "session_of", no_windows)
    monkeypatch.setattr(predict, "load_encoders", lambda out_dir: None)
    monkeypatch.setattr(predict, "source_of", lambda *a: "PREPROCESSED")
    predict.process(data, out, model_file=combined_file(tmp_path))
    p = pd.read_csv(out / "predictions.csv")
    assert len(p) == 9 and set(p.participant_id) == {"P002", "P003"}
    p3 = p[p.participant_id == "P003"]
    assert (p3.p_high_arousal == 0.5).all() and (p3.n_signals == 0).all() and (p3.model == "none").all()
    for day in (1, 2):                                # only the first trial has every measure
        assert list(p[(p.participant_id == "P002") & (p.day == day)].model) == ["combined", "none", "none"]
    summary = json.loads((out / "predictions_summary.json").read_text(encoding="utf-8"))
    assert summary["n_trials"] == 9 and summary["failed_sessions"] == ["P003_day-1"]
    assert summary["windows_failed_sessions"] == ["P002_day-1", "P002_day-2"] and summary["encoders_available"] is False
    assert "P003_day-1" in (out / "failed.tsv").read_text(encoding="utf-8")


def test_process_without_any_held_out_session_writes_an_empty_table(tmp_path):
    predict.process(tmp_path, tmp_path / "out", model_file=combined_file(tmp_path))   # no labels_train.csv
    assert pd.read_csv(tmp_path / "out" / "predictions.csv").empty
