"""Tests of analysis/representation/pretrain.py: the alignment trained on the whole recordings."""
import json
import sys

import numpy as np
import pytest

from conftest import ROOT

pytest.importorskip("torch")
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import fusion  # noqa: E402
import pretrain  # noqa: E402
from inputs import BODY_FS, POST, PRE  # noqa: E402
from pretrain import STEP, dense_windows, load_extra, run  # noqa: E402
from test_fusion import session, table  # noqa: E402


def test_dense_windows_cover_the_whole_session_and_skip_the_unusable_samples():
    s = session()
    s["clean"][:] = np.arange(len(s["clean"]))[:, None]
    win = dense_windows(s)
    n = len(np.arange(PRE, len(s["clean"]) - POST + 2, STEP))
    assert win["brain"].shape == (n, 20, PRE + POST - 1) and win["heart"].shape == (n, 1, (PRE + POST) * BODY_FS)
    assert win["brain"][0, 0, 0] == 0 and win["brain"][1, 0, 0] == STEP
    assert win["brain"][-1, 0, -1] >= len(s["clean"]) - STEP - 1          # the end of the recording is reached
    s["bad"][100 * BODY_FS] = True                                        # inside three windows of 15 s every 5 s
    assert len(dense_windows(s)["brain"]) == n - 3


def test_load_extra_keeps_no_session_without_its_series_or_with_a_bad_heart(tmp_path):
    (tmp_path / "P001_day-1.json").write_text(json.dumps({"ecg_ok": True}))
    (tmp_path / "P002_day-1.json").write_text(json.dumps({"ecg_ok": False}))
    assert load_extra(tmp_path) == []


def test_run_gives_each_alignment_its_recordings_and_scores_the_same_trials(monkeypatch):
    trials, sessions = table(20, True)
    extra = [session(f"X{p:03d}", seed=500 + p) for p in range(6)]
    seen = []
    monkeypatch.setattr(pretrain, "train_encoders",
                        lambda data, epochs, rng: (seen.append((len(data), sum(len(d["brain"]) for d in data))),
                                                   fusion.train_encoders(data, epochs, rng))[1])
    res = run(trials, sessions, extra, summaries=("dhr", "eda", "s3"), epochs=10, n_boot=200)
    assert [n for n, _ in seen] == [16, 22] * 5                           # the test participants never enter
    assert seen[1][1] > 2 * seen[0][1]                                    # more windows than trials
    m = res["models"]
    assert set(m) == {"fusion", "fusion_pre"} and len({v["n_trials"] for v in m.values()}) == 1
    assert m["fusion"]["n_trials"] == 600 and m["fusion"]["balanced_accuracy"] > 0.7
    same = fusion.run(trials, sessions, summaries=("dhr", "eda", "s3"), epochs=10, n_boot=200)
    assert m["fusion"]["balanced_accuracy"] == same["models"]["fusion"]["balanced_accuracy"]
    assert set(res["differences"]) == {"fusion_pre_minus_fusion"}
    assert res["n_extra_sessions"] == 6 and res["n_extra_participants"] == 6


def test_run_refuses_an_extra_participant_who_is_scored():
    trials, sessions = table(10, False)
    with pytest.raises(AssertionError, match="scored set"):
        run(trials, sessions, [sessions[0]], summaries=("dhr", "eda", "s3"), epochs=1, n_boot=50)


def test_the_exploration_trials_are_embedded_but_never_scored():
    trials, sessions = table(10, True)
    trials["arousal"] = trials.arousal_c
    tx, sx = table(4, True)
    tx["arousal"] = tx.arousal_c
    tx["participant_id"] = "X" + tx.participant_id.astype(str)
    for s in sx:
        s["pid"], s["session"] = "X" + s["pid"], "X" + s["session"]
    tx["session"] = "X" + tx.session.astype(str)
    keep = {}
    plain = {}
    kw = dict(summaries=("dhr", "eda", "s3"), epochs=1, n_boot=50, names=("fusion_pre",), seed=3, keep_embeddings=True)
    run(trials, sessions, [], keep=keep, labelled=(tx, sx), **kw)
    run(trials, sessions, [], keep=plain, **kw)
    assert np.allclose(keep["fusion_pre"], plain["fusion_pre"]) and len(keep["x_y"]) == keep["emb_x_fusion_pre"].shape[1]
    assert keep["emb_x_fusion_pre"].shape[0] == keep["emb_fusion_pre"].shape[0] and set(keep["x_who"]) <= set(tx.participant_id)
