"""Tests of analysis/representation/align.py: contrastive alignment of the EEG and the heart, and its controls."""
import json
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT

pytest.importorskip("torch")
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
from align import (BODY_FS, CONFIGS, W, heart_series, main, other_person_auc, pair_auc, residualise,  # noqa: E402
                   resp_regressors, run, summarise)


def test_heart_series_interpolates_the_intervals_and_flags_the_implausible_ones():
    beats = np.arange(0.5, 300, 0.8)
    beats = np.delete(beats, 100)                       # one missed beat: an interval of 1.6 s is fine
    beats = beats[(beats < 150) | (beats > 155)]        # a hole of 5 s is not
    h, bad = heart_series(beats, 300)
    assert len(h) == len(bad) == 300 * BODY_FS
    t = np.arange(len(h)) / BODY_FS
    assert bad[(t > 150) & (t < 154)].all() and not bad[(t > 10) & (t < 140)].any()
    assert bad[0] and bad[-1]                            # before the first and after the last interval
    assert abs(h[~bad].mean()) < 0.5 and np.isfinite(h).all()
    assert heart_series(np.arange(0.5, 40, 0.8), 300) is None      # too few intervals


def test_resp_regressors_are_one_row_per_series_second_with_lags():
    resp = np.sin(2 * np.pi * 0.25 * np.arange(200 * BODY_FS) / BODY_FS)
    reg = resp_regressors(resp, 199)
    assert reg.shape == (199, 15) and np.isfinite(reg).all()


def test_residualise_removes_what_the_regressors_predict_and_keeps_the_rest():
    rng = np.random.default_rng(0)
    reg, own = rng.standard_normal((1000, 3)), rng.standard_normal((1000, 2))
    y = own + reg @ rng.standard_normal((3, 2)) * 2
    out = residualise(y, reg)
    assert np.abs(np.corrcoef(out.T, reg.T)[:2, 2:]).max() < 1e-6
    assert min(np.corrcoef(out[:, k], own[:, k])[0, 1] for k in range(2)) > 0.95
    assert np.allclose(out.std(0), 1, atol=0.01)


def test_pair_auc_is_one_for_a_dominant_diagonal_and_a_half_without_information():
    assert pair_auc(np.eye(10)) == 1.0
    assert abs(pair_auc(np.random.default_rng(0).standard_normal((200, 200))) - 0.5) < 0.02
    assert np.isnan(pair_auc(np.eye(3)))                # too few windows


def test_other_person_auc_scores_the_same_video_seen_by_somebody_else():
    rng = np.random.default_rng(1)
    code = rng.standard_normal((12, 8))                 # one direction per video
    def emb(pid, shared):
        own = rng.standard_normal((12, 8))
        z = code + 0.1 * own if shared else own
        return {"pid": pid, "video": np.arange(12), "ze": z, "zh": z}
    driven = other_person_auc([emb("a", True), emb("b", True), emb("c", True)])
    free = other_person_auc([emb("a", False), emb("b", False), emb("c", False)])
    assert len(driven) == 3 and min(driven) > 0.95
    assert abs(np.mean(free) - 0.5) < 0.15
    assert np.isnan(other_person_auc([emb("a", True), emb("a", True)])).all()      # nobody else


def sessions(n_people, coupled, seed=0, n_trials=30):
    """Sessions whose heart follows (or not) a slow series that also drives every EEG column."""
    rng = np.random.default_rng(seed)
    out = []
    for p in range(n_people):
        T = n_trials * 22 + 30
        slow = np.convolve(rng.standard_normal(T * BODY_FS + 40), np.hanning(41), "same")[20:-20]
        slow = (slow - slow.mean()) / slow.std()
        drive = slow if coupled else np.roll(slow, T * BODY_FS // 2)
        x = drive.reshape(T, BODY_FS).mean(1)[:, None] + 0.3 * rng.standard_normal((T, 20))
        out.append({"pid": f"P{p:03d}", "session": f"P{p:03d}_day-1", "onset": 5 + 22 * np.arange(n_trials),
                    "video": np.arange(n_trials), "h": slow.astype("float32"), "bad": np.zeros(T * BODY_FS, bool),
                    "resp": drive.astype("float32"),
                    **{k: x[:, :len(c)].astype("float32") for k, c in (("raw", range(20)), ("clean", range(20)),
                                                                       ("gamma", range(4)), ("residual", range(16)))}})
    return out


def test_run_finds_a_coupling_that_is_there_and_none_when_the_heart_is_shifted():
    found = run(sessions(15, True), configs=("clean", "resp"), epochs=12, n_boot=200)
    for name in ("clean", "resp"):
        r = found["configs"][name]
        assert r["auc"] > 0.8 and r["ci"][0] > 0.5 and r["n_sessions"] == 15 and r["n_participants"] == 15
    none = run(sessions(15, False), configs=("clean",), epochs=12, n_boot=200)["configs"]["clean"]
    assert abs(none["auc"] - 0.5) < 0.08
    assert found["window_s"] == W and found["exploratory"] is True


def test_summarise_applies_the_rule_written_in_advance():
    def cfg(lo):
        return {"auc": lo + 0.02, "ci": [lo, lo + 0.04], "per_session": {"a": lo + 0.02, "b": lo + 0.02}}
    pids = {"a": "P1", "b": "P2"}
    yes = summarise({"raw": cfg(0.6), "clean": cfg(0.6), "residual": cfg(0.51)}, pids, n_boot=50)
    no = summarise({"raw": cfg(0.6), "clean": cfg(0.6), "residual": cfg(0.49)}, pids, n_boot=50)
    assert yes["rule"]["coupling_beyond_muscle_and_respiration"] is True
    assert no["rule"]["coupling_beyond_muscle_and_respiration"] is False
    assert set(yes["differences"]) == {"clean_minus_raw", "residual_minus_clean"}
    assert summarise({"clean": cfg(0.6)}, pids, n_boot=50)["rule"]["coupling_beyond_muscle_and_respiration"] is None


def test_main_reads_a_folder_of_sessions_and_writes_the_json(tmp_path):
    folder = tmp_path / "sessions"
    folder.mkdir()
    rng = np.random.default_rng(3)
    pids = [f"P{k:03d}" for k in range(10)]
    for pid in pids:
        stem, T = f"{pid}_day-1", 400
        onset = 5 + 22 * np.arange(16.0)
        pd.DataFrame({"participant_id": pid, "day": 1, "cohort": 1, "marker": np.arange(16), "video": [f"v{k}" for k in range(16)],
                      "onset": onset, "arousal": 3.0, "valence": 3.0, "keep_eeg": True}).to_csv(folder / f"{stem}.csv.gz", index=False)
        cols = {"t": np.arange(1.0, T)}
        for kind in ("pow", "powc"):
            for band in ("delta", "theta", "alpha", "beta", "gamma"):
                for region in ("frontal", "central", "posterior", "all"):
                    cols[f"{kind}_{band}_{region}"] = np.exp(rng.standard_normal(T - 1))
        pd.DataFrame(cols).to_csv(folder / f"{stem}.series.csv.gz", index=False)
        t = np.arange(T * BODY_FS) / BODY_FS
        pd.DataFrame({"t": t, "resp": np.sin(1.5 * t), "eda": 2.0}).to_csv(folder / f"{stem}.body.csv.gz", index=False)
        np.save(folder / f"{stem}.beats.npy", np.cumsum(rng.uniform(0.7, 0.9, 480)))
        (folder / f"{stem}.json").write_text(json.dumps({"ecg_ok": pid != "P009", "leak": {}}))
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"confirmation": pids}))
    out = tmp_path / "align.json"
    main(["--sessions", str(tmp_path), "--split", str(split), "--out", str(out), "--epochs", "1", "--workers", "1"])
    res = json.loads(out.read_text())
    assert set(res["configs"]) == set(CONFIGS) and res["n_sessions"] == 9          # P009 has no usable ECG
    assert all(0 <= r["auc"] <= 1 for r in res["configs"].values())
    assert "per_session" not in json.dumps(res)                                    # no participant-level value
