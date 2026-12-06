import numpy as np

from stimulus import features
from stimulus.config import Config
from tests.stimulus.synth import H, W, flat, moving_bar, write_clip


def test_luminance_orders_dark_and_bright(tmp_path):
    cfg = Config()
    dark = features.clip_features(write_clip(tmp_path / "d.avi", flat(30)), cfg)
    bright = features.clip_features(write_clip(tmp_path / "b.avi", flat(220)), cfg)
    assert dark["lum_mean"] < 60 < 190 < bright["lum_mean"]


def test_static_clip_has_no_motion_and_moving_clip_has_some(tmp_path):
    cfg = Config()
    still = features.clip_features(write_clip(tmp_path / "s.avi", flat(120)), cfg)
    moving = features.clip_features(write_clip(tmp_path / "m.avi", moving_bar), cfg)
    assert still["motion"] < 1.0
    assert moving["motion"] > 5.0


def test_cut_is_detected(tmp_path):
    def cut(k):
        f = np.zeros((H, W, 3), np.uint8)
        f[..., 2 if k < 37 else 0] = 200          # red, then blue
        return f
    res = features.clip_features(write_clip(tmp_path / "c.avi", cut), Config())
    assert 0 < res["cuts_per_s"] * res["analysed_s"] <= 2


def test_window_limits_the_analysed_span(tmp_path):
    path = write_clip(tmp_path / "w.avi", flat(100), seconds=3.0)
    full = features.clip_features(path, Config())
    short = features.clip_features(path, Config(window_s=1.0))
    assert abs(full["analysed_s"] - 3.0) < 0.3
    assert abs(short["analysed_s"] - 1.0) < 0.3
    assert abs(full["duration_s"] - 3.0) < 0.1          # the file duration is reported either way


def test_luminance_change_follows_a_fade(tmp_path):
    path = write_clip(tmp_path / "f.avi", lambda k: flat(int(30 + 2.5 * k))(k))   # 30 -> 215 over 3 s
    res = features.clip_features(path, Config(edge_s=0.5))
    assert res["lum_change"] > 100 and res["lum_first"] < res["lum_last"]


def test_unreadable_clip_is_reported_not_raised(dataset):
    import pandas as pd
    videos = pd.DataFrame({"video": ["missing.avi"], "path": ["clips/missing.avi"], "duration_s": [3.0]})
    table = features.extract_all(videos, dataset, Config())
    assert table.error.iloc[0].startswith("FileNotFoundError")
