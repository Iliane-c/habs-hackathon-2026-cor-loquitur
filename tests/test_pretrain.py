"""Tests of analysis/representation/pretrain.py: the multimodal model with an alignment trained on more recordings."""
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
from pretrain import STEP, dense_windows, load_extra, load_external, run, train_mixed  # noqa: E402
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


def external(n, seed=900):
    """Window dicts of an external dataset: no skin, and no respiration for every other session."""
    out = []
    for p in range(n):
        win = dense_windows(session(f"B{p:03d}", seed=seed + p))
        drop = ("eda", "resp") if p % 2 else ("eda",)
        out.append({"pid": f"B{p:03d}", **{m: v for m, v in win.items() if m not in drop}})
    return out


def test_train_mixed_aligns_the_modalities_that_were_recorded():
    rng = np.random.default_rng(0)
    data = []
    for p in range(12):                                                   # a common signal in every modality
        s = session(f"P{p:03d}", seed=p, effect=3 * rng.standard_normal(30))
        win = dense_windows(s)
        data.append(win if p < 6 else {m: v for m, v in win.items() if m != "eda"})
    pretrain.torch.manual_seed(0)
    enc = train_mixed(data, 15, np.random.default_rng(0))
    test = dense_windows(session("T000", seed=99, effect=3 * rng.standard_normal(30)))
    with pretrain.torch.no_grad():
        z = {m: enc[m](test[m]).numpy() for m in ("brain", "heart", "eda")}
    sim = z["brain"] @ z["heart"].T
    assert np.diag(sim).mean() > sim.mean() + 0.2                         # the right window is the closest
    with pytest.raises(AssertionError, match="single modality"):
        train_mixed([{"brain": test["brain"]}], 1, np.random.default_rng(0))


def test_load_external_reads_an_empty_column_as_a_missing_modality(tmp_path):
    import pandas as pd
    from extraction.sdg import BANDS, REGIONS
    rng = np.random.default_rng(0)
    for stem, resp in (("B5S01_ses-01_stim01", True), ("B5S01_ses-01_stim02", True), ("B2S07_ses-02_stim01", False)):
        n = 200
        cols = {"t": np.arange(1.0, n + 1)}
        cols.update({f"{k}_{b}_{r}": rng.uniform(1, 2, n) for k in ("pow", "powc") for b in BANDS for r in REGIONS})
        pd.DataFrame(cols).to_csv(tmp_path / f"{stem}.series.csv.gz", index=False)
        body = pd.DataFrame({"t": np.arange((n + 1) * BODY_FS) / BODY_FS,
                             "resp": rng.standard_normal((n + 1) * BODY_FS), "eda": np.nan})
        if not resp:
            body["resp"] = np.nan
        body.to_csv(tmp_path / f"{stem}.body.csv.gz", index=False)
        np.save(tmp_path / f"{stem}.beats.npy", np.cumsum(rng.uniform(0.7, 0.9, 260)))
    out = {d["pid"]: d for d in load_external(tmp_path)}
    assert set(out) == {"B5S01", "B2S07"}
    assert set(out["B5S01"]) == {"pid", "brain", "heart", "resp"} and set(out["B2S07"]) == {"pid", "brain", "heart"}
    assert len(out["B5S01"]["brain"]) == 2 * len(out["B2S07"]["brain"]) and out["B5S01"]["brain"].shape[1] == 20


def test_run_gives_each_alignment_its_recordings_and_scores_the_same_trials(monkeypatch):
    trials, sessions = table(20, True)
    extra = [session(f"X{p:03d}", seed=500 + p) for p in range(6)]
    seen = []
    monkeypatch.setattr(pretrain, "train_encoders",
                        lambda data, epochs, rng: (seen.append((len(data), sum(len(d["brain"]) for d in data))),
                                                   fusion.train_encoders(data, epochs, rng))[1])
    monkeypatch.setattr(pretrain, "train_mixed",
                        lambda data, epochs, rng: (seen.append((len(data), 0)), train_mixed(data, epochs, rng))[1])
    res = run(trials, sessions, extra, external(4), summaries=("dhr", "eda", "s3"), epochs=10, n_boot=200)
    assert [n for n, _ in seen] == [16, 16, 22, 26] * 5                   # the test participants never enter
    assert seen[1][1] > 2 * seen[0][1]                                    # more windows than trials
    m = res["models"]
    assert set(m) == {"fusion", "fusion_dense", "fusion_pre", "fusion_bbbd"} and len({v["n_trials"] for v in m.values()}) == 1
    assert m["fusion"]["n_trials"] == 600 and m["fusion"]["balanced_accuracy"] > 0.7
    same = fusion.run(trials, sessions, summaries=("dhr", "eda", "s3"), epochs=10, n_boot=200)
    assert m["fusion"]["balanced_accuracy"] == same["models"]["fusion"]["balanced_accuracy"]
    assert set(res["differences"]) == {"fusion_bbbd_minus_fusion", "fusion_pre_minus_fusion",
                                       "fusion_dense_minus_fusion", "fusion_bbbd_minus_fusion_pre"}
    assert res["n_external_sessions"] == 4 and res["n_external_participants"] == 4
    assert res["n_external_sessions_by_modalities"] == {"brain+heart+resp": 2, "brain+heart": 2}
    assert isinstance(res["rule"]["replace_the_delivered_fusion"], bool)
    assert res["n_extra_sessions"] == 6 and res["n_extra_participants"] == 6
    assert res["mean_alignment_windows"]["fusion_pre"] > res["mean_alignment_windows"]["fusion_dense"]


def test_run_refuses_an_extra_participant_who_is_scored():
    trials, sessions = table(10, False)
    with pytest.raises(AssertionError, match="scored set"):
        run(trials, sessions, [sessions[0]], summaries=("dhr", "eda", "s3"), epochs=1, n_boot=50)


def test_shifted_windows_keep_the_scored_trials_and_change_the_inputs():
    trials, sessions = table(10, True)
    trials["arousal"] = trials.arousal_c
    plain, moved = {}, {}
    run(trials, sessions, [], summaries=("dhr", "eda", "s3"), epochs=2, n_boot=50, names=("fusion_pre",),
        keep=plain, keep_embeddings=True, seed=3)
    run(trials, sessions, [], summaries=("dhr", "eda", "s3"), epochs=2, n_boot=50, names=("fusion_pre",),
        keep=moved, keep_embeddings=True, seed=3, tta=(-1, 1))
    assert np.array_equal(plain["who"], moved["who"]) and plain["emb_fusion_pre"].shape == moved["emb_fusion_pre"].shape
    assert not np.allclose(plain["emb_fusion_pre"], moved["emb_fusion_pre"])


def test_peak_end_pools_the_maximum_and_the_last_window():
    trials, sessions = table(10, True)
    trials["arousal"] = trials.arousal_c
    mean, pe = {}, {}
    kw = dict(summaries=("dhr", "eda", "s3"), epochs=2, n_boot=50, names=("fusion_pre",), keep_embeddings=True, seed=3, tta=(1, 2))
    run(trials, sessions, [], keep=mean, **kw)
    run(trials, sessions, [], keep=pe, peak_end=True, **kw)
    assert np.array_equal(mean["who"], pe["who"]) and mean["emb_fusion_pre"].shape == pe["emb_fusion_pre"].shape
    assert not np.allclose(mean["emb_fusion_pre"], pe["emb_fusion_pre"])


def test_the_transductive_alignment_also_sees_the_test_participants():
    trials, sessions = table(10, True)
    kw = dict(summaries=("dhr", "eda", "s3"), epochs=1, n_boot=50, names=("fusion_pre",), seed=3)
    plain = run(trials, sessions, [], **kw)["mean_alignment_windows"]["fusion_pre"]
    seen = run(trials, sessions, [], transductive=True, **kw)["mean_alignment_windows"]["fusion_pre"]
    assert seen > plain * 1.2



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


def test_the_views_of_every_moved_window_are_kept():
    trials, sessions = table(10, True)
    trials["arousal"] = trials.arousal_c
    kept = {}
    run(trials, sessions, [], summaries=("dhr", "eda", "s3"), epochs=1, n_boot=50, names=("fusion_pre",),
        keep=kept, keep_embeddings=True, keep_views=True, seed=3, tta=(2, 4))
    v = kept["emb_views_fusion_pre"]
    assert list(kept["view_shifts"]) == [0, 2, 4] and v.shape[1] == 3
    assert v.shape[0] == kept["emb_fusion_pre"].shape[0] and v.shape[2:] == kept["emb_fusion_pre"].shape[1:]
