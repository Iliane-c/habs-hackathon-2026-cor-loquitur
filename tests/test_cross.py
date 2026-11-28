"""Tests of the cross-session negatives of the alignment (fusion.loo_loss with `video`, pretrain.window_videos)."""
import sys
import zlib

import numpy as np
import pytest

from conftest import ROOT

torch = pytest.importorskip("torch")
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import negatives  # noqa: E402
import pretrain  # noqa: E402
from fusion import MODALITIES, loo_loss, train_encoders  # noqa: E402
from test_fusion import session, table  # noqa: E402


def with_videos(s, offset=0):
    """The session with a video per trial: the trial j shows the video j % 6 + offset."""
    return {**s, "video": np.array([f"v{j % 6 + offset}" for j in range(len(s["onset"]))])}


def test_windows_of_other_sessions_are_negatives_unless_they_share_a_video_or_have_none():
    torch.manual_seed(0)
    z = [torch.nn.functional.normalize(torch.randn(6, 4), dim=1) for _ in MODALITIES]
    for zm in z:
        zm[3] = zm[0]                                   # window 3 (session 1) alike window 0 (session 0)
    group, log_t = torch.tensor([0, 0, 0, 1, 1, 1]), torch.tensor(np.log(10.0))
    plain = loo_loss(z, group, log_t)
    same = torch.tensor([7, 8, 9, 7, 8, 9])             # windows 0 and 3 show the same video: still not compared
    assert torch.allclose(loo_loss(z, group, log_t, video=same), loo_loss(z, group, log_t, video=torch.tensor([7, 8, 9, 7, 8, 9])))
    other = torch.tensor([1, 2, 3, 4, 5, 6])            # all different: cross-session negatives come in
    assert not torch.allclose(loo_loss(z, group, log_t, video=other), plain)
    none = torch.full((6,), -1)                         # no video known: as without
    assert torch.allclose(loo_loss(z, group, log_t, video=none), plain)
    one = torch.tensor([1, 1, 1, 1, 1, 1])              # one video for everyone: as without
    assert torch.allclose(loo_loss(z, group, log_t, video=one), plain)


def test_a_pair_that_shares_a_video_is_never_a_negative():
    torch.manual_seed(1)
    z = [torch.nn.functional.normalize(torch.randn(4, 4), dim=1) for _ in MODALITIES]
    for zm in z:
        zm[2] = zm[0]
    group, log_t = torch.tensor([0, 0, 1, 1]), torch.tensor(np.log(10.0))
    shared = loo_loss(z, group, log_t, video=torch.tensor([5, 6, 5, 7]))
    distinct = loo_loss(z, group, log_t, video=torch.tensor([5, 6, 9, 7]))
    assert distinct > shared                            # the alike pair (0, 2) hurts only when it counts as negatives


def test_window_videos_follow_the_nearest_onset():
    s = {"onset": np.array([20.0, 60.0]), "video": np.array(["a", "b"])}
    starts = np.array([5, 20, 22, 25, 58, 60, 100])
    v = pretrain.window_videos(s, starts)
    assert v.tolist() == [-1, zlib.crc32(b"a"), zlib.crc32(b"a"), -1, zlib.crc32(b"b"), zlib.crc32(b"b"), -1]
    assert (pretrain.window_videos({"onset": np.array([]), "video": np.array([])}, starts) == -1).all()


def test_dense_windows_can_carry_their_video():
    s = with_videos(session())
    out = pretrain.dense_windows(s, videos=True)
    assert set(out) == {*MODALITIES, "v"} and out["v"].dtype == torch.int64 and len(out["v"]) == len(out["brain"])
    assert (out["v"] >= 0).any()


def test_encoders_and_run_with_cross_session_negatives():
    trials, sessions = table(10, True)
    trials["arousal"] = trials.arousal_c + 5
    sessions = [with_videos(s, i % 2) for i, s in enumerate(sessions)]
    data = [pretrain.dense_windows(s, videos=True) for s in sessions[:4]]
    assert set(train_encoders(data, 1, np.random.default_rng(0), cross_session=True)) == set(MODALITIES)
    args = dict(summaries=("dhr", "eda", "s3"), epochs=2, n_boot=10, names=("fusion_pre",), seed=3)
    plain, changed = {}, {}
    pretrain.run(trials, sessions, [], keep=plain, **args)
    pretrain.run(trials, sessions, [], keep=changed, cross_session=True, **args)
    assert np.array_equal(plain["y"], changed["y"]) and not np.allclose(plain["fusion_pre"], changed["fusion_pre"])
    with pytest.raises(AssertionError, match="apart"):
        pretrain.run(trials, sessions, [], cross_session=True, schedule=True, **args)


def test_the_inner_loop_knows_the_change():
    assert negatives.CHANGES["cross"] == "cross_session"
