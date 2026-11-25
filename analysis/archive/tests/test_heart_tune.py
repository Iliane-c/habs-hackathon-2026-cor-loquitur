"""Tests of analysis/heart_tune.py: simulated data only, a small random HuBERT (no weights read)."""
import sys

import numpy as np
import pytest

from conftest import ROOT

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "analysis" / "archive" / "analysis"))
sys.path.insert(0, str(ROOT / "analysis" / "archive" / "tests"))
import heart_tune  # noqa: E402
import pretrain  # noqa: E402
from fusion import MODALITIES, all_windows  # noqa: E402
from heart_encoder import FS, OFFSETS, SEGMENT, SIZE, embed_trace  # noqa: E402
from heart_tune import (FRAMES, HEAD_FIRST, LAYERS, Dense, TunedHeart, attach, cache, compare, dense_with,  # noqa: E402
                        heart_windows, trainer, trial_heart)
from test_fusion import session, table  # noqa: E402
from test_longer import runs  # noqa: E402


def small_model(seed=0):
    """A random HuBERT of 4 layers with the width and the frames of the real one (500 samples: 7 frames)."""
    torch.manual_seed(seed)
    config = transformers.HubertConfig(
        hidden_size=SIZE, num_hidden_layers=4, num_attention_heads=4, intermediate_size=64, conv_dim=(8, 8, 8, 8, 8),
        conv_stride=(4, 2, 2, 2, 2), conv_kernel=(10, 3, 3, 2, 2), num_conv_pos_embeddings=4,
        num_conv_pos_embedding_groups=2, do_stable_layer_norm=False, feat_extract_norm="group")
    return transformers.HubertModel(config).eval()


def test_the_last_layers_on_the_cache_give_the_frozen_embeddings():
    model = small_model()
    x = np.sin(np.arange(9 * FS) / 7).astype(np.float32) + np.random.default_rng(0).standard_normal(9 * FS).astype("f4")
    feat = cache(model, x)
    assert feat.shape == (9 - SEGMENT + 1, FRAMES, SIZE) and feat.dtype == np.float16
    assert cache(model, x[:2 * FS]).shape == (0, FRAMES, SIZE)
    frozen = embed_trace(model, x).astype(np.float32)                     # seconds x SIZE, the frozen run
    stats = np.stack([frozen.mean(0), frozen.std(0)]).astype(np.float16)
    win = np.concatenate([feat, np.broadcast_to(stats, (len(feat), 2, SIZE))], 1)[:, None]    # one segment per window
    tuned = TunedHeart(model.encoder.layers[-LAYERS:]).eval()
    with torch.no_grad():
        got = tuned.pooled(torch.from_numpy(win))[:, 0].numpy()
    want = (frozen - frozen.mean(0)) / frozen.std(0)
    assert np.allclose(got, want, atol=0.05)                              # float16 on the way
    win[2, :, -1] = 0                                                     # no deviation: zeros
    with torch.no_grad():
        assert not tuned.pooled(torch.from_numpy(win))[2].any()
    assert tuned.layers[0] is not model.encoder.layers[-LAYERS]           # a copy: the model is left as it was


def with_feat(s, seed=0):
    """Cached layers whose first value at second t is t, and statistics of 1 and 2."""
    feat = np.random.default_rng(seed).standard_normal((len(s["clean"]) - SEGMENT + 1, FRAMES, SIZE)).astype(np.float16)
    feat[:, :, 0] = np.arange(len(feat))[:, None]
    return {**s, "hub_feat": feat, "hub_stats": np.stack([np.ones(SIZE), 2 * np.ones(SIZE)]).astype(np.float16)}


def test_heart_windows_hold_the_three_segments_then_the_statistics():
    s = with_feat(session())
    n = len(s["hub_feat"])
    win, ok = heart_windows(s, [3.0, 40.2, n - 5, n - 6])
    assert win.shape == (4, len(OFFSETS), FRAMES + 2, SIZE) and win.dtype == np.float16
    assert ok.tolist() == [False, True, False, True] and not win[0].any() and not win[2].any()
    assert win[1, :, 0, 0].tolist() == [35, 40, 45] and (win[1, :, FRAMES] == 1).all() and (win[1, :, FRAMES + 1] == 2).all()
    none, ok = heart_windows({**s, "hub_feat": None, "hub_stats": None}, [40.0])
    assert not none.any() and not ok.any()


def test_attach_reads_the_cache_and_the_statistics_of_the_frozen_embeddings(tmp_path):
    emb, lay = tmp_path / "emb", tmp_path / "lay"
    emb.mkdir(), lay.mkdir()
    e = np.random.default_rng(0).standard_normal((50, SIZE)) * 3 + 2
    np.save(emb / "P000_day-1.npy", e.astype(np.float16))
    np.save(lay / "P000_day-1.npy", np.zeros((50, FRAMES, SIZE), np.float16))
    np.save(emb / "P001_day-1.npy", e.astype(np.float16))                 # no cache: no trace
    sessions = [session("P000"), session("P001")]
    assert attach(sessions, emb, lay) == 1 and sessions[1]["hub_feat"] is None and sessions[1]["hub_stats"] is None
    assert sessions[0]["hub_feat"].shape == (50, FRAMES, SIZE)
    assert np.allclose(sessions[0]["hub_stats"], [e.mean(0), e.std(0)], atol=0.01)


def test_trial_heart_and_dense_with_follow_the_trials_and_keep_each_segment_once():
    trials, sessions = table(3, True)
    sessions = [with_feat(sessions[0]), {**sessions[1], "hub_feat": None, "hub_stats": None}, with_feat(sessions[2], 2)]
    trials, _, usable = all_windows(trials, sessions)
    win, has = trial_heart(trials, sessions)
    assert win.shape == (90, 3, FRAMES + 2, SIZE) and has[:30].all() and not has[30:60].any() and has[60:].all()
    assert win[4, 1, 0, 0] == trials.onset[4] and not win[30:60].any()
    dense = dense_with(sessions[0])
    heart = dense["heart"]
    assert isinstance(heart, Dense) and len(heart) == len(dense["brain"]) > 100
    assert len(heart.table) < len(heart) + 3                              # the segments are shared between windows
    pick = torch.tensor([0, 5, 7])
    got, _ = heart_windows(sessions[0], 5 + 5 * pick.numpy())             # the windows start every 5 s from 5 s
    assert np.array_equal(heart[pick].numpy(), got) and heart[pick].dtype == torch.float16
    empty = dense_with(sessions[1])
    assert len(empty["heart"]) == 0 and len(empty["brain"]) == 0


def test_the_trainer_trains_the_head_first_then_the_last_layers():
    _, sessions = table(6, True)
    data = [dense_with(with_feat(s, i)) for i, s in enumerate(sessions)]
    layers = small_model().encoder.layers[-LAYERS:]
    before = [p.detach().clone() for p in layers.parameters()]

    def moved(epochs):
        torch.manual_seed(0)
        enc = trainer(layers)(data, epochs, np.random.default_rng(0))
        assert set(enc) == set(MODALITIES) and not enc["heart"].training
        return max(float((p - q).abs().max()) for p, q in zip(enc["heart"].layers.parameters(), before))
    assert 0 < HEAD_FIRST < 1 and moved(2) > 0                            # the second epoch trains the layers
    assert all(torch.equal(p, q) for p, q in zip(layers.parameters(), before))    # the given layers are left as they were


def test_head_only_epochs_leave_the_layers_alone(monkeypatch):
    _, sessions = table(6, True)
    data = [dense_with(with_feat(s, i)) for i, s in enumerate(sessions)]
    layers = small_model().encoder.layers[-LAYERS:]
    monkeypatch.setattr(heart_tune, "HEAD_FIRST", 1.0)
    enc = trainer(layers)(data, 2, np.random.default_rng(0))
    assert all(torch.equal(p, q) for p, q in zip(enc["heart"].layers.parameters(), layers.parameters()))


def test_run_with_the_tuned_heart_scores_the_trials_of_the_plain_run():
    trials, sessions = table(10, True)
    trials["arousal"] = trials.arousal_c + 5
    args = dict(summaries=("dhr", "eda", "s3"), epochs=2, n_boot=20, names=("fusion_pre",), seed=3)
    plain, tuned = {}, {}
    pretrain.run(trials, sessions, [], keep=plain, **args)
    sessions = [with_feat(s, i) for i, s in enumerate(sessions[:-1])] + [{**sessions[-1], "hub_feat": None, "hub_stats": None}]
    pretrain.run(trials, sessions, [], keep=tuned, pretrained_heart="tuned",
                 trainer=trainer(small_model().encoder.layers[-LAYERS:]), **args)
    assert np.array_equal(tuned["y"], plain["y"]) and np.array_equal(tuned["who"], plain["who"])
    assert not np.allclose(tuned["fusion_pre"], plain["fusion_pre"]) and np.isfinite(tuned["fusion_pre"]).all()
    assert tuned["n_without_trace"] == 30


def test_compare_applies_the_rule_of_the_other_variants():
    res = compare(runs(4.0), runs(1.5), n_boot=300)
    assert res["variant"] == "heart_tuned" and res["rule"]["deliver_the_change"] is True
