"""Sound features (Q1b), the zero-shot probe (Q1c) and the q1bc step, on synthetic data."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from stimulus import audio, cli, semantic
from stimulus.config import Config

CFG = Config()
RATE = CFG.audio_rate


def _tone(freq, seconds, amp):
    t = np.arange(int(seconds * RATE)) / RATE
    return amp * np.sin(2 * np.pi * freq * t)


def test_silence_counts_as_silent():
    f = audio.sound_features(np.zeros(0), CFG)
    assert f["silence_share"] == 1 and f["onset_rate"] == 0 and not f["has_audio"]
    assert audio.sound_features(np.zeros(10 * RATE), CFG)["silence_share"] == 1


def test_loudness_brightness_and_change():
    quiet_to_loud = np.concatenate([_tone(440, 5, 0.01), _tone(440, 5, 0.5)])
    f = audio.sound_features(quiet_to_loud, CFG)
    assert f["loud_change"] > 20 and f["loud_p95"] > f["loud_mean"]
    assert abs(f["centroid_mean"] - 440) < 60
    assert audio.sound_features(_tone(3000, 4, 0.3), CFG)["centroid_mean"] > 2500


def test_a_sudden_sound_is_an_onset():
    bang = np.concatenate([_tone(300, 2, 0.003), _tone(300, 0.2, 0.8), _tone(300, 2, 0.003)])
    steady = _tone(300, 4.2, 0.3)
    assert audio.sound_features(bang, CFG)["onset_rate"] > 0
    assert audio.sound_features(steady, CFG)["onset_rate"] == 0


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_a_file_without_soundtrack_is_silent(dataset):
    table = audio.extract_all(pd.read_csv(dataset / "videos" / "videos.csv"), dataset, CFG)
    assert (table.error == "").all() and not table.has_audio.any()


def test_zero_shot_score_orders_clips_by_their_closeness_to_the_texts():
    images = pd.DataFrame([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]], index=["intense", "calm", "mixed"])
    s = semantic.zero_shot_scores(images, high=np.array([[1.0, 0.0]]), low=np.array([[0.0, 1.0]]))
    assert s["intense"] > s["mixed"] > s["calm"] and abs(s["mixed"]) < 1e-9


def test_q1bc_step(dataset, tmp_path, monkeypatch):
    from tests.stimulus.test_stim_cli import FakeEncoder
    out = tmp_path / "out"
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"n_folds": 3, "n_repeats": 1, "n_perm": 20, "n_boot": 50, "min_raters": 3}))
    common = ["--data", str(dataset), "--out", str(out), "--config", str(cfg)]
    monkeypatch.setattr(semantic, "ClipEncoder", lambda model: FakeEncoder())
    for step in ("features", "embed"):
        cli.main([step, *common])
    rng = np.random.default_rng(0)
    videos = pd.read_csv(dataset / "videos" / "videos.csv").video
    pd.DataFrame({"video": videos, **{c: rng.normal(size=len(videos)) for c in audio.AUDIO_FEATURES},
                  "has_audio": True, "error": ""}).to_csv(out / "clip_audio.csv", index=False)
    pd.DataFrame({"video": videos, "zero_shot": rng.normal(size=len(videos))}).to_csv(out / "clip_zeroshot.csv",
                                                                                       index=False)
    cli.main(["q1bc", *common, "--split", str(tmp_path / "split.json")])
    res = json.loads((out / "stimulus_q1b.json").read_text())
    assert res["n_clips"] == res["n_clips_q1"] == 6
    assert {"supported", "ci", "difference"} <= set(res["q1b"]["added_by_sound"])
    assert "p_holm" in res["q1b"]["audio_alone"] and "p_holm" in res["q1c"]["zero_shot"]
