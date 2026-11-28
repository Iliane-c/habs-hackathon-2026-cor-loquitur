"""Tests of model/combined.py and of its place in model/predict.py: simulated data only."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from model import combined, predict


def test_stacked_averages_the_models_each_trial_has_then_centres_each_session_on_one_half():
    members = {"a": np.array([0.2, 0.4, 0.9, np.nan, np.nan]), "b": np.array([0.4, np.nan, 0.7, 0.6, np.nan])}
    session = np.array(["s1", "s1", "s1", "s2", "s2"])
    p = combined.stacked(members, session)
    mean = np.array([0.3, 0.4, 0.8])
    assert np.allclose(p[:3], mean - np.median(mean) + 0.5)
    assert p[3] == 0.5 and np.isnan(p[4])


def _member(rng):
    w = {}
    for m, c, k in (("brain", 2, 3), ("heart", 2, 7), ("resp", 1, 7), ("eda", 1, 7)):
        w.update({f"{m}.conv.0.weight": rng.standard_normal((48, c, k)), f"{m}.conv.0.bias": np.zeros(48),
                  f"{m}.conv.2.weight": rng.standard_normal((64, 48, k)), f"{m}.conv.2.bias": np.zeros(64),
                  f"{m}.conv.4.weight": rng.standard_normal((64, 64, 3)), f"{m}.conv.4.bias": np.zeros(64),
                  f"{m}.out.weight": rng.standard_normal((8, 128)), f"{m}.out.bias": np.zeros(8)})
    lg = {"scaler_mean": np.zeros(32), "scaler_scale": np.ones(32), "coef": rng.standard_normal(32), "intercept": 0.1}
    return w, lg


def test_the_combined_file_round_trips_and_predicts_every_trial(tmp_path):
    rng = np.random.default_rng(0)
    features = ["m1", "m2"]
    n = 24
    table = pd.DataFrame({"participant_id": np.repeat(["P1", "P2"], n // 2), "session": np.repeat(["P1_d1", "P2_d1"], n // 2),
                          "m1": rng.standard_normal(n), "m2": rng.standard_normal(n)})
    trees = HistGradientBoostingClassifier(max_iter=5).fit(table[features].to_numpy(), np.tile([0, 1], n // 2))
    blend = {"features": features, "scaler_mean": [0, 0], "scaler_scale": [1, 1], "coef": [1.0, -1.0], "intercept": 0.0}
    combined.save([_member(rng)] * 2, [_member(rng)], trees, {"blend": blend}, tmp_path / "c.npz", tmp_path / "c.pkl")
    model = combined.load(tmp_path / "c.npz", tmp_path / "c.pkl")
    assert len(model["fusion"]["members"]) == 2 and len(model["body"]["members"]) == 1
    win = {"brain": rng.standard_normal((n, 2, 15)), "heart": rng.standard_normal((n, 2, 60)),
           "resp": rng.standard_normal((n, 1, 60)), "eda": rng.standard_normal((n, 1, 60))}
    body = {**win, "heart": rng.standard_normal((n, 2, 3)), "resp": rng.standard_normal((n, 1, 1)),
            "eda": rng.standard_normal((n, 1, 1))}
    usable = np.ones(n, bool)
    p, members = combined.predict(model, table, win, usable, body, usable)
    assert set(members) == {"fusion", "body", "logistic", "boosting"}
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    for s in ("P1_d1", "P2_d1"):
        assert np.isclose(np.median(p[table.session == s]), 0.5)
    combined.save([_member(rng)] * 2, [_member(rng)], trees, {"blend": blend}, tmp_path / "j.npz", tmp_path / "j.pkl",
                  [_member(rng)] * 3)
    with_jepa = combined.load(tmp_path / "j.npz", tmp_path / "j.pkl")
    assert len(with_jepa["jepa"]["members"]) == 3
    q, members = combined.predict(with_jepa, table, win, usable, body, usable)
    assert set(members) == {"fusion", "body", "logistic", "boosting", "jepa"}
    assert np.isfinite(q).all() and not np.allclose(q, combined.predict(model, table, win, usable, body, usable)[0])


def test_without_its_file_the_combined_model_steps_aside(tmp_path):
    assert predict.load_combined(tmp_path, tmp_path / "none.npz") == (None, None)


def test_when_the_encoders_cannot_be_had_the_delivered_model_answers(tmp_path, monkeypatch):
    from model import body
    (tmp_path / "c.npz").write_bytes(b"")
    monkeypatch.setattr(combined, "load", lambda *a, **k: {"meta": {}})

    def offline():
        raise OSError("no network")
    monkeypatch.setattr(body, "load_encoders", offline)
    assert predict.load_combined(tmp_path, tmp_path / "c.npz") == (None, None)
    assert "no network" in (tmp_path / "failed.tsv").read_text(encoding="utf-8")


def test_reweighting_gives_zero_weight_at_the_median_and_a_mean_of_one():
    from model.reweight_combined import weights_of
    w = weights_of(np.array([1.0, 2.0, 3.0, 5.0, 5.0, 9.0]), np.array(["a", "a", "a", "b", "b", "b"]))
    assert np.isclose(w.mean(), 1) and w[1] == 0 and w[3] == 0 and w[5] > w[0]


def test_a_refitted_member_keeps_its_encoder(tmp_path):
    from model.reweight_combined import refit_member
    rng = np.random.default_rng(1)
    w, lg = _member(rng)
    n = 40
    trials = pd.DataFrame({"participant_id": np.repeat(["P1", "P2"], n // 2), "y": np.tile([0.0, 1.0], n // 2),
                           "arousal": rng.integers(1, 9, n).astype(float)})
    win = {"brain": rng.standard_normal((n, 2, 15)), "heart": rng.standard_normal((n, 2, 60)),
           "resp": rng.standard_normal((n, 1, 60)), "eda": rng.standard_normal((n, 1, 60))}
    enc, head = refit_member({**w, **lg}, trials, win, np.ones(n, bool))
    assert set(enc) == set(w) and all(np.array_equal(enc[k], w[k]) for k in w)
    assert head["coef"].shape == (32,)


def test_place_ranks_the_onsets_of_each_session_and_leaves_missing_ones():
    onset = np.array([30.0, 10.0, np.nan, 20.0, 5.0, 50.0])
    session = np.array(["a", "a", "a", "a", "b", "b"])
    p = combined.place(onset, session)
    assert np.allclose(p[[0, 1, 3, 4, 5]], [1.0, 0.0, 0.5, 0.0, 1.0]) and np.isnan(p[2])


def test_the_shrunk_shift_moves_a_small_session_less_and_is_the_full_shift_at_k_zero():
    p = np.array([0.2, 0.4, 0.6, 0.8, 0.7, 0.9])
    who = np.array(["P1"] * 6)
    session = np.array(["a", "a", "a", "a", "b", "b"])
    full = combined.shrunk_shift(p, who, session, k=0)
    assert np.allclose(full, p - np.array([0.5] * 4 + [0.8] * 2) + 0.5)
    half = combined.shrunk_shift(p, who, session, k=2)
    assert np.allclose(half[4:], p[4:] - (0.65 - 0.5) - 0.5 * (0.8 - 0.65))


def test_neighbours_skip_a_far_or_unknown_onset():
    p = np.array([0.1, 0.9, 0.5, 0.3])
    onset = np.array([0.0, 20.0, 500.0, np.nan])
    out = combined.neighbours(p, onset, np.array(["a"] * 4))
    assert np.allclose(out, [0.9, 0.1, 0.5, 0.3])


def test_stacked_smooths_only_with_onsets():
    members = {"m": np.array([0.2, 0.8, 0.2, 0.8])}
    session, who = np.array(["a"] * 4), np.array(["P1"] * 4)
    plain = combined.stacked(members, session, who)
    smooth = combined.stacked(members, session, who, onset=np.array([0.0, 20.0, 40.0, 60.0]))
    assert not np.allclose(plain, smooth) and np.all(np.abs(smooth - 0.5) < np.abs(plain - 0.5) + 1e-12)


def test_peak_end_is_the_mean_of_the_maximum_and_the_last_window():
    from model import fusion
    rng = np.random.default_rng(2)
    w, _ = _member(rng)
    n = 6
    views = [{"brain": rng.standard_normal((n, 2, 15)), "heart": rng.standard_normal((n, 2, 60)),
              "resp": rng.standard_normal((n, 1, 60)), "eda": rng.standard_normal((n, 1, 60))} for _ in range(3)]
    e = [fusion.embed(w, v) for v in views]
    assert np.allclose(fusion.peak_end(w, views), (np.maximum(np.maximum(e[0], e[1]), e[2]) + e[2]) / 2)
    assert np.allclose(fusion.peak_end(w, [views[0]]), e[0])


def test_the_moved_windows_are_used_only_by_a_peak_end_model(tmp_path):
    rng = np.random.default_rng(3)
    n = 16
    features = ["m1"]
    table = pd.DataFrame({"participant_id": np.repeat(["P1", "P2"], n // 2), "session": np.repeat(["P1_d1", "P2_d1"], n // 2),
                          "m1": rng.standard_normal(n)})
    trees = HistGradientBoostingClassifier(max_iter=5).fit(table[features].to_numpy(), np.tile([0, 1], n // 2))
    blend = {"features": features, "scaler_mean": [0], "scaler_scale": [1], "coef": [1.0], "intercept": 0.0}

    def win():
        return {"brain": rng.standard_normal((n, 2, 15)), "heart": rng.standard_normal((n, 2, 60)),
                "resp": rng.standard_normal((n, 1, 60)), "eda": rng.standard_normal((n, 1, 60))}
    own, moved = win(), [win(), win()]
    usable = np.ones(n, bool)
    members = [_member(rng)]
    combined.save(members, members, trees, {"blend": blend}, tmp_path / "a.npz", tmp_path / "a.pkl")
    combined.save(members, members, trees, {"blend": blend, "peak_end": {}}, tmp_path / "b.npz", tmp_path / "b.pkl")
    plain = combined.load(tmp_path / "a.npz", tmp_path / "a.pkl")
    pe = combined.load(tmp_path / "b.npz", tmp_path / "b.pkl")
    _, m0 = combined.predict(plain, table, own, usable, own, usable)
    _, m1 = combined.predict(plain, table, own, usable, own, usable, moved, moved)
    _, m2 = combined.predict(pe, table, own, usable, own, usable, moved, moved)
    assert np.allclose(m0["fusion"], m1["fusion"]) and not np.allclose(m0["fusion"], m2["fusion"])


def test_a_peak_end_refit_keeps_the_encoder(tmp_path):
    from model.reweight_combined import refit_member
    rng = np.random.default_rng(4)
    w, lg = _member(rng)
    n = 40
    trials = pd.DataFrame({"participant_id": np.repeat(["P1", "P2"], n // 2), "y": np.tile([0.0, 1.0], n // 2),
                           "arousal": rng.integers(1, 9, n).astype(float)})

    def win():
        return {"brain": rng.standard_normal((n, 2, 15)), "heart": rng.standard_normal((n, 2, 60)),
                "resp": rng.standard_normal((n, 1, 60)), "eda": rng.standard_normal((n, 1, 60))}
    own = win()
    _, plain = refit_member({**w, **lg}, trials, own, np.ones(n, bool))
    enc, pe = refit_member({**w, **lg}, trials, own, np.ones(n, bool), [win(), win()])
    assert all(np.array_equal(enc[k], w[k]) for k in w) and not np.allclose(plain["coef"], pe["coef"])


def test_no_delivered_model_reads_the_eye_data():
    """Since 25 November 2026 the organisers ask not to use gaze and pupil (misaligned)."""
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
    import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
    import decode
    assert not set(decode.SETS["all"]) & set(decode.EYE_DATA)
    root = Path(__file__).resolve().parents[1] / "model"
    if (root / "combined_model.npz").exists():
        model = combined.load(root / "combined_model.npz", root / "combined_boosting.pkl")
        assert not set(model["meta"]["blend"]["features"]) & set(decode.EYE_DATA)
        assert model["boosting"].n_features_in_ == len(model["meta"]["blend"]["features"])
    if (root / "fusion_model.npz").exists():
        with np.load(root / "fusion_model.npz", allow_pickle=False) as f:
            meta = json.loads(str(f["meta"]))
        assert not set(meta.get("blend", {}).get("features", [])) & set(decode.EYE_DATA)


def test_choose_c_picks_from_the_grid_and_keeps_one_on_a_tie():
    from model import reweight_combined as rc
    rng = np.random.default_rng(0)
    who = np.repeat([f"P{i:02d}" for i in range(30)], 20)
    rating = rng.integers(1, 10, len(who)).astype(float)
    y = (rating > 5).astype(float)
    x = np.c_[y + rng.normal(0, 1, len(y)), rng.normal(0, 1, (len(y), 5))]
    assert rc.choose_c(x, y, rating, who) in rc.C_GRID
    assert rc.choose_c(np.zeros((len(y), 3)), y, rating, who) == 1.0
