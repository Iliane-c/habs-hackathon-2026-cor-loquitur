"""Tests of model/ (the delivered arousal model) on simulated data only."""
import json
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT))
import process as entry  # noqa: E402
from model import model, predict  # noqa: E402

sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
from decode import add_target, score  # noqa: E402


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


def test_fit_and_predict_find_a_personal_signal_in_new_participants():
    train, test = people(seed=1), people(seed=2, n_participants=20)
    m = model.fit(train, ["dhr", "eda"])
    assert m["n_participants"] == 40 and m["n_trials"] == 1600 and m["coef"][0] > 0.3
    json.dumps(m)                                                          # the model is plain JSON
    p = model.predict(m, test)
    assert list(p.columns) == [*model.ID, "p_high_arousal", "high_arousal", "n_signals"]
    s = score(test.y.to_numpy(), p.p_high_arousal.to_numpy(), test.participant_id.to_numpy(),
              test.arousal_c.to_numpy(), n_boot=100)
    assert s["balanced_accuracy"] > 0.65
    assert ((p.p_high_arousal > 0.5) == p.high_arousal.astype(bool)).all()


def test_predict_uses_no_rating_and_fills_what_is_missing():
    m = model.fit(people(seed=3), ["dhr", "eda"])
    test = people(seed=4, n_participants=3).drop(columns=["arousal", "y", "y_global", "arousal_c"])
    test.loc[0, "eda"] = np.nan
    test.loc[1, ["dhr", "eda"]] = np.nan
    p = model.predict(m, test)
    assert p.n_signals[0] == 1 and p.n_signals[1] == 0 and p.n_signals[2] == 2
    assert p.p_high_arousal[1] == 0.5 and np.isfinite(p.p_high_arousal).all()
    flat = test.assign(dhr=1.0, eda=1.0)
    assert np.allclose(model.predict(m, flat).p_high_arousal, model.predict(m, flat).p_high_arousal[0])


def test_choose_takes_the_best_set_or_the_simplest_one_within_half_a_point():
    def cell(ba):
        return {"participants": {"logistic": {"balanced_accuracy": ba, "ci": [ba - 0.01, ba + 0.01]}}}
    decode = {"sets": {"heart_eda": ["dhr", "eda"], "body": ["pupil", "eda", "dhr", "d_resp_rate", "d_resp_amp"],
                       "eyes": ["blink_n_video"]},
              "own": {"heart_eda": cell(0.524), "body": cell(0.527), "eyes": cell(0.510)}}
    c = model.choose(decode)
    assert c["set"] == "heart_eda" and c["best"] == "body" and c["features"] == ["dhr", "eda"]
    decode["own"]["body"] = cell(0.531)
    assert model.choose(decode)["set"] == "body"


def test_save_and_load(tmp_path):
    m = model.fit(people(seed=5), ["dhr", "eda"])
    model.save(m, tmp_path / "m.json")
    assert model.load(tmp_path / "m.json") == m
    with pytest.raises(ValueError):
        model.load(tmp_path / "missing.json")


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


def test_process_predicts_every_held_out_trial_even_when_a_session_fails(tmp_path, monkeypatch):
    data, out = tmp_path / "data", tmp_path / "out"
    data.mkdir()
    labels_table().to_csv(data / "labels_train.csv", index=False)
    m = model.fit(people(seed=6), ["dhr", "eda"])
    model.save(m, tmp_path / "m.json")

    def session(data_dir, pid, day, labels, settings):
        if pid == "P003":
            raise OSError("no recording")
        return fake_session(data_dir, pid, day, labels, settings)

    monkeypatch.setattr(predict, "extract_session", session)
    monkeypatch.setattr(predict, "peripheral_session", fake_periph)
    predict.process(data, out, tmp_path / "m.json", combined_file=tmp_path / "none.npz")
    p = pd.read_csv(out / "predictions.csv")
    assert len(p) == 9 and set(p.participant_id) == {"P002", "P003"}
    assert (p[p.participant_id == "P003"].p_high_arousal == 0.5).all() and (p[p.participant_id == "P003"].n_signals == 0).all()
    summary = json.loads((out / "predictions_summary.json").read_text(encoding="utf-8"))
    assert summary["n_trials"] == 9 and summary["failed_sessions"] == ["P003_day-1"] and summary["model"]["features"] == ["dhr", "eda"]
    assert "P003_day-1" in (out / "failed.tsv").read_text(encoding="utf-8")


def test_process_without_any_held_out_session_writes_an_empty_table(tmp_path):
    m = model.fit(people(seed=7), ["dhr", "eda"])
    model.save(m, tmp_path / "m.json")
    predict.process(tmp_path, tmp_path / "out", tmp_path / "m.json")     # no labels_train.csv, as in docs/starter_kit/sample/
    assert pd.read_csv(tmp_path / "out" / "predictions.csv").empty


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


def test_rehearsal_sets_participants_aside_and_scores_them_as_held_out():
    from model.train import rehearse
    t = people(seed=8, n_participants=50)
    r = rehearse(t, ["dhr", "eda"], n=15, n_boot=100)
    assert r["n_participants"] == 15 and r["n_trials"] == 15 * 40 and r["share_trials_without_signal"] == 0
    assert r["balanced_accuracy"] > 0.65 and r["ci"][0] > 0.55
    assert rehearse(t, ["dhr", "eda"], n=15, n_boot=100) == r                 # the same participants every time
    noise = rehearse(people(seed=9, n_participants=50, slope=0.0), ["dhr", "eda"], n=15, n_boot=100)
    assert abs(noise["balanced_accuracy"] - 0.5) < 0.06
