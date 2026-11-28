"""Tests of analysis/representation/heart_encoder.py: simulated data only, a stand-in for the pre-trained encoder (no weights read)."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.signal import find_peaks

from conftest import ROOT, synthetic_ecg

torch = pytest.importorskip("torch")
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import pretrain  # noqa: E402
from fusion import MODALITIES, all_windows  # noqa: E402
from heart_encoder import (FS, OFFSETS, SEGMENT, SIZE, attach, compare, dense_with, embed_trace, heart_windows, prepare,  # noqa: E402
                           segments, session_embeddings, trial_heart)
from inputs import POST, PRE  # noqa: E402
from test_fusion import session, table  # noqa: E402
from test_longer import runs  # noqa: E402


def test_prepare_brings_the_trace_to_the_rate_of_the_encoder_and_removes_the_drift():
    ecg = synthetic_ecg(bpm=60, seconds=40, fs=500) + 3 + 0.5 * np.arange(40 * 500) / (40 * 500)
    x = prepare(np.r_[ecg[:100], np.nan, ecg[101:]], 500)
    assert x.dtype == np.float32 and len(x) == 40 * FS and np.isfinite(x).all()
    assert abs(x[5 * FS:-5 * FS].mean()) < 0.1                            # the offset and the drift are gone
    peaks = find_peaks(x, height=0.3, distance=FS // 4)[0] / FS
    assert len(peaks) == 40 and np.allclose(peaks, np.arange(0.5, 40, 1.0), atol=0.02)


def test_segments_start_every_second_last_five_seconds_and_are_scaled():
    x = np.arange(12 * FS, dtype=np.float32)
    x[8 * FS:] = 7.0                                                      # the last segments hold a flat part
    seg = segments(x)
    assert seg.shape == (12 - SEGMENT + 1, SEGMENT * FS) and seg.dtype == np.float32
    assert seg[2, 0] == -1 and seg[2, -1] == 1 and np.allclose(np.diff(seg[2]), 2 / (SEGMENT * FS - 1), atol=1e-5)
    assert np.array_equal(segments(np.full(6 * FS, 3.0, np.float32)), np.zeros((2, SEGMENT * FS)))
    assert segments(x[:3 * FS]).shape == (0, SEGMENT * FS)


def test_embed_trace_gives_one_row_per_second_from_the_mean_of_the_last_layer():
    class Model:
        def __call__(self, x):                                            # 4 frames of SIZE values: the mean of the segment
            return SimpleNamespace(last_hidden_state=x.mean(1)[:, None, None].expand(-1, 4, SIZE) * 1.0)
    x = np.sin(np.arange(20 * FS) / 30).astype(np.float32)
    emb = embed_trace(Model(), x)
    assert emb.shape == (16, SIZE) and emb.dtype == np.float16
    assert np.allclose(emb[:, 0], segments(x).mean(1), atol=1e-3)
    assert embed_trace(Model(), x[:2 * FS]).shape == (0, SIZE)


def with_hub(s, seed=0):
    """Embeddings whose first value at second t is t, the others noise."""
    hub = np.random.default_rng(seed).standard_normal((len(s["clean"]) - SEGMENT + 1, SIZE)).astype(np.float32)
    hub[:, 0] = np.arange(len(hub))
    return {**s, "hub": hub}


def test_heart_windows_take_the_three_segments_that_cover_the_window():
    assert OFFSETS == (-5, 0, 5) and PRE + POST == len(OFFSETS) * SEGMENT
    s = with_hub(session())
    win, ok = heart_windows(s, [3.0, 40.2, len(s["hub"]) - 5, len(s["hub"]) - 6])
    assert win.shape == (4, SIZE, 3) and ok.tolist() == [False, True, False, True]
    assert win[1, 0].tolist() == [35, 40, 45] and not win[0].any() and not win[2].any()
    none, ok = heart_windows({**s, "hub": None}, [40.0])
    assert not none.any() and not ok.any()


def test_session_embeddings_are_z_scored_within_the_session_and_attached(tmp_path):
    e = np.random.default_rng(0).standard_normal((50, SIZE)) * 3 + 2
    e[:, 5] = 1.0                                                         # a constant value stays finite
    np.save(tmp_path / "P000_day-1.npy", e.astype(np.float16))
    z = session_embeddings(tmp_path, "P000_day-1")
    assert z.dtype == np.float32 and np.allclose(z.mean(0), 0, atol=1e-4) and np.allclose(np.delete(z.std(0), 5), 1, atol=1e-3)
    assert not z[:, 5].any() and session_embeddings(tmp_path, "P001_day-1") is None
    sessions = [session("P000"), session("P001")]
    assert attach(sessions, tmp_path) == 1 and sessions[1]["hub"] is None and sessions[0]["hub"].shape == (50, SIZE)


def test_trial_heart_and_dense_with_follow_the_trials_and_leave_out_what_has_no_trace():
    trials, sessions = table(3, True)
    sessions = [with_hub(sessions[0]), {**sessions[1], "hub": None}, with_hub(sessions[2], 2)]
    trials, _, usable = all_windows(trials, sessions)
    win, has = trial_heart(trials, sessions)
    assert win.shape == (90, SIZE, 3) and has[:30].all() and not has[30:60].any() and has[60:].all()
    assert win[4, 0, 1] == trials.onset[4] and not win[30:60].any()
    dense = dense_with(sessions[0])
    assert dense["heart"].shape[1:] == (SIZE, 3) and len(dense["heart"]) == len(dense["brain"]) > 100
    assert (dense["heart"][:, 0, 1] % 5 == 0).all()
    empty = dense_with(sessions[1])
    assert empty["heart"].shape == (0, SIZE, 3) and len(empty["brain"]) == 0


def test_run_with_the_pretrained_heart_scores_the_trials_of_the_plain_run():
    trials, sessions = table(10, True)
    trials["arousal"] = trials.arousal_c + 5
    args = dict(summaries=("dhr", "eda", "s3"), epochs=2, n_boot=20, names=("fusion_pre",), seed=3)
    plain, hub = {}, {}
    pretrain.run(trials, sessions, [], keep=plain, **args)
    sessions = [with_hub(s, i) for i, s in enumerate(sessions[:-1])] + [{**sessions[-1], "hub": None}]
    pretrain.run(trials, sessions, [], keep=hub, pretrained_heart=True, **args)
    assert np.array_equal(hub["y"], plain["y"]) and np.array_equal(hub["who"], plain["who"])
    assert not np.allclose(hub["fusion_pre"], plain["fusion_pre"]) and np.isfinite(hub["fusion_pre"]).all()
    assert hub["n_without_trace"] == 30 and "n_without_trace" not in plain
    with pytest.raises(AssertionError, match="apart"):
        pretrain.run(trials, sessions, [], pretrained_heart=True, lag=2, **args)


def test_compare_applies_the_rule_of_the_other_variants():
    res = compare(runs(4.0), runs(1.5), n_boot=300)
    assert res["variant"] == "heart_encoder" and res["rule"]["deliver_the_change"] is True
    assert set(MODALITIES) == {"brain", "heart", "resp", "eda"}
