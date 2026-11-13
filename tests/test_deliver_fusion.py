"""Tests of deliver/fusion.py and deliver/train_fusion.py (the delivered multimodal model), simulated data only."""
import json
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT

torch = pytest.importorskip("torch")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
from align import Encoder  # noqa: E402
from deliver import fusion, model, predict  # noqa: E402
from deliver.train_fusion import answers, fit, rehearse  # noqa: E402
from fusion import MODALITIES, all_windows  # noqa: E402
from test_deliver import fake_periph, fake_session, labels_table, people  # noqa: E402
from test_fusion import table  # noqa: E402


def encoders(seed=0):
    torch.manual_seed(seed)
    return {m: Encoder(20, 3, 1) if m == "brain" else Encoder(1, 7, 2) for m in MODALITIES}


def state(enc):
    return {f"{m}.{k}": v.numpy() for m, e in enc.items() for k, v in e.state_dict().items()}


def test_the_numpy_encoders_give_what_torch_gives():
    enc, rng = encoders(), np.random.default_rng(0)
    win = {"brain": rng.standard_normal((7, 20, 14)).astype("float32"),
           **{m: rng.standard_normal((7, 1, 60)).astype("float32") for m in MODALITIES[1:]}}
    weights = state(enc)
    for m in MODALITIES:
        with torch.no_grad():
            want = enc[m].eval()(torch.from_numpy(win[m])).numpy()
        assert np.allclose(fusion.encode(weights, m, win[m]), want, atol=1e-5)
    assert fusion.embed(weights, win).shape == (7, 4 * 32)


def test_save_and_load_keep_the_weights_and_hold_no_pickle(tmp_path):
    weights = state(encoders())
    logistic = {"scaler_mean": np.zeros(128), "scaler_scale": np.ones(128), "coef": np.arange(128.0), "intercept": 0.25}
    fusion.save(weights, logistic, {"model": "fusion", "expected": {"balanced_accuracy": 0.53}}, tmp_path / "m.npz")
    m = fusion.load(tmp_path / "m.npz")
    assert m["meta"]["expected"]["balanced_accuracy"] == 0.53 and m["intercept"] == 0.25
    assert all(np.allclose(m[k], v) for k, v in weights.items()) and np.allclose(m["coef"], logistic["coef"])


def test_predict_windows_uses_no_rating_and_leaves_an_unusable_trial_empty():
    trials, sessions = table(6, True)
    trials, win, usable = all_windows(trials, sessions)
    m = {**state(encoders()), "scaler_mean": np.zeros(128), "scaler_scale": np.ones(128),
         "coef": np.random.default_rng(0).standard_normal(128), "intercept": 0.0}
    usable[4] = False
    p = fusion.predict_windows(m, win, usable, trials.participant_id.to_numpy())
    assert np.isnan(p[4]) and np.isfinite(np.delete(p, 4)).all() and ((p > 0) & (p < 1))[usable].all()
    assert np.isnan(fusion.predict_windows(m, win, np.zeros(len(usable), bool), trials.participant_id.to_numpy())).all()


def test_fit_then_answers_find_the_signal_in_new_participants_and_fall_back():
    trials, sessions = table(24, True)
    trials, win, usable = all_windows(trials, sessions)
    new = trials.participant_id.isin([f"P{k:03d}" for k in range(20, 24)]).to_numpy()
    rest = trials[~new].reset_index(drop=True)
    weights, logistic = fit(rest, {m: v[~new] for m, v in win.items()}, usable[~new], epochs=10)
    assert logistic["n_participants"] == 20 and logistic["n_trials"] == 600
    test = trials[new].reset_index(drop=True)
    ok = usable[new].copy()
    ok[:2] = False
    test.loc[0, ["dhr", "eda"]] = np.nan
    a = answers({**weights, **logistic}, model.fit(rest, ["dhr", "eda"]), test, {m: v[new] for m, v in win.items()}, ok)
    assert list(a.model[:3]) == ["none", "heart_eda", "fusion"] and a.p_high_arousal[0] == 0.5
    hit = (a.p_high_arousal > 0.5) == (test.y == 1)
    assert hit[2:].mean() > 0.7


def test_rehearsal_sets_participants_aside_and_reports_who_answered():
    trials, sessions = table(16, True, seed=2)
    trials, win, usable = all_windows(trials, sessions)
    r = rehearse(trials, win, usable, n=4, epochs=6, n_boot=100)
    assert r["n_participants"] == 4 and r["n_trials"] == 120 and r["share_trials_by_model"] == {"fusion": 1.0}
    assert 0.5 < r["balanced_accuracy"] <= 1


def test_an_ensemble_is_saved_in_one_file_and_gives_the_mean_of_its_members(tmp_path):
    trials, sessions = table(8, True, seed=3)
    trials, win, usable = all_windows(trials, sessions)
    who = trials.participant_id.to_numpy()
    members = [fit(trials, win, usable, epochs=2, seed=k) for k in (1, 2, 3)]
    fusion.save_ensemble(members, {"model": "fusion", "members": 3}, tmp_path / "e.npz")
    m = fusion.load(tmp_path / "e.npz")
    assert len(m["members"]) == 3 and m["meta"]["members"] == 3 and isinstance(m["members"][0]["intercept"], float)
    each = [fusion.predict_windows({**w, **lg}, win, usable, who) for w, lg in members]
    assert not np.allclose(each[0], each[1], equal_nan=True)              # another seed is another model
    p = fusion.predict_windows(m, win, usable, who)
    assert np.allclose(p, np.mean(each, axis=0), atol=1e-6, equal_nan=True) and np.isnan(p[~usable]).all()
    r = rehearse(trials, win, usable, n=2, epochs=2, n_boot=50, seeds=(1, 2))
    assert r["members"] == 2 and r["n_participants"] == 2 and r["n_trials"] == 60
    assert rehearse(trials, win, usable, n=2, epochs=2, n_boot=50)["members"] == 1


def test_rehearsal_with_a_wider_alignment_keeps_the_set_aside_participants_out_of_it(monkeypatch):
    from deliver import train_fusion
    from pretrain import dense_windows
    from test_fusion import session
    trials, sessions = table(16, True, seed=2)
    trials, win, usable = all_windows(trials, sessions)
    dense = [(s["pid"], dense_windows(s)) for s in sessions]
    more = [dense_windows(session(f"X{k:03d}", seed=700 + k)) for k in range(3)]
    seen = []
    real = train_fusion.train_encoders
    monkeypatch.setattr(train_fusion, "train_encoders",
                        lambda data, epochs, rng: (seen.append([len(d["brain"]) for d in data]), real(data, epochs, rng))[1])
    r = rehearse(trials, win, usable, n=4, epochs=6, n_boot=100, dense=dense, more=more)
    assert len(seen[0]) == 12 + 3 and min(seen[0]) > 100                 # whole sessions, without the four set aside
    assert r["n_trials"] == 120 and r["share_trials_by_model"] == {"fusion": 1.0} and 0.5 < r["balanced_accuracy"] <= 1
    weights, logistic = fit(trials, win, usable, epochs=2, align=[d for _, d in dense] + more)
    assert logistic["n_alignment_sessions"] == 19 and logistic["n_alignment_windows"] == sum(seen[1])
    assert logistic["n_windows"] == 480 and logistic["n_trials"] == 480   # the regression still reads the trials only
    _, plain = fit(trials, win, usable, epochs=2)
    assert plain["n_alignment_sessions"] == 16 and plain["n_alignment_windows"] == 480


def test_process_lets_the_fusion_answer_where_it_can_and_the_two_signals_elsewhere(tmp_path, monkeypatch):
    data, out = tmp_path / "data", tmp_path / "out"
    data.mkdir()
    labels_table().to_csv(data / "labels_train.csv", index=False)
    model.save(model.fit(people(seed=6), ["dhr", "eda"]), tmp_path / "m.json")
    fusion.save(state(encoders()), {"scaler_mean": np.zeros(128), "scaler_scale": np.ones(128),
                                    "coef": np.ones(128), "intercept": 0.0},
                {"trained_on": {"n_participants": 3}, "expected": {"balanced_accuracy": 0.53}, "code_version": "x"},
                tmp_path / "f.npz")
    rng = np.random.default_rng(0)

    def windows(data_dir, pid, day, beats, onsets):
        if (pid, day) == ("P002", 2):
            raise ValueError("the heart or the EEG of the session cannot be used")
        win = {"brain": rng.standard_normal((3, 20, 14)).astype("float32"),
               **{m: rng.standard_normal((3, 1, 60)).astype("float32") for m in MODALITIES[1:]}}
        return win, np.array([True, True, False])

    monkeypatch.setattr(predict, "extract_session", fake_session)
    monkeypatch.setattr(predict, "peripheral_session", fake_periph)
    monkeypatch.setattr(predict.fusion, "session_windows", windows)
    predict.process(data, out, tmp_path / "m.json", fusion_file=tmp_path / "f.npz")
    p = pd.read_csv(out / "predictions.csv")
    by = lambda pid, day: list(p[(p.participant_id == pid) & (p.day == day)].model)   # noqa: E731
    assert by("P002", 1) == ["fusion", "fusion", "heart_eda"] and by("P003", 1) == ["fusion", "fusion", "heart_eda"]
    assert by("P002", 2) == ["heart_eda", "none", "heart_eda"]     # the second trial has no signal at all
    assert ((p.p_high_arousal > 0.5).astype(int) == p.high_arousal).all() and p.p_high_arousal.between(0, 1).all()
    summary = json.loads((out / "predictions_summary.json").read_text(encoding="utf-8"))
    assert summary["fusion_failed_sessions"] == ["P002_day-2"] and summary["failed_sessions"] == []
    assert summary["n_trials_by_model"] == {"fusion": 4, "heart_eda": 4, "none": 1}
    assert summary["fusion"]["expected"]["balanced_accuracy"] == 0.53


def test_process_without_a_fusion_file_is_the_two_signal_model(tmp_path, monkeypatch):
    data, out = tmp_path / "data", tmp_path / "out"
    data.mkdir()
    labels_table().to_csv(data / "labels_train.csv", index=False)
    model.save(model.fit(people(seed=6), ["dhr", "eda"]), tmp_path / "m.json")
    monkeypatch.setattr(predict, "extract_session", fake_session)
    monkeypatch.setattr(predict, "peripheral_session", fake_periph)
    predict.process(data, out, tmp_path / "m.json", fusion_file=tmp_path / "absent.npz")
    p = pd.read_csv(out / "predictions.csv")
    assert set(p.model) == {"heart_eda", "none"}
    assert json.loads((out / "predictions_summary.json").read_text(encoding="utf-8"))["fusion"] is None
