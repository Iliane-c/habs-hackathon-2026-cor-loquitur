"""What a clip sounds like: seven loudness and timbre features of the soundtrack played on screen.

The dataset paper describes the stimuli as audiovisual and every clip file carries a soundtrack.
Over the analysed window (the 10 s shown), the soundtrack is decoded by ffmpeg to mono at
`audio_rate` and cut into `audio_frame_s` frames. Per frame: loudness (RMS, in dBFS) and spectral
centroid (the "brightness" of the sound). Per clip (Q1b, rules in the module README, 19 Nov 2026):

  loud_mean       mean loudness (dBFS)
  loud_sd         its standard deviation over frames
  loud_p95        its 95th percentile (the loud moments)
  loud_change     mean of the last `edge_s` minus mean of the first `edge_s`
  silence_share   share of frames quieter than `silence_db`
  onset_rate      frames louder by at least `onset_db` than the median of the previous 0.5 s, per second
  centroid_mean   mean spectral centroid (Hz) over non-silent frames

A clip without a soundtrack counts as silent: loudness at the floor, silence_share 1, no onset,
centroid 0. Needs the ffmpeg executable.
"""
from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from stimulus.config import Config
from stimulus.tables import clip_path

log = logging.getLogger(__name__)

AUDIO_FEATURES = ["loud_mean", "loud_sd", "loud_p95", "loud_change", "silence_share", "onset_rate",
                  "centroid_mean"]
FLOOR_DB = -100.0


def read_soundtrack(path: Path, cfg: Config) -> np.ndarray:
    """Mono float samples of the analysed window; empty when the file has no audio stream."""
    if shutil.which("ffmpeg") is None:
        raise OSError("ffmpeg is needed for the sound features")
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(cfg.audio_rate)]
    if cfg.window_s is not None:
        cmd += ["-t", str(cfg.window_s)]
    out = subprocess.run(cmd + ["-f", "f32le", "-"], capture_output=True, check=False)
    if out.returncode != 0 and b"does not contain any stream" not in out.stderr \
            and b"Output file #0 does not contain any stream" not in out.stderr:
        raise OSError(out.stderr.decode(errors="replace").strip()[:200])
    return np.frombuffer(out.stdout, dtype=np.float32).astype(float)


def sound_features(samples: np.ndarray, cfg: Config) -> dict:
    """The seven features of one soundtrack (see the module docstring)."""
    n = int(round(cfg.audio_frame_s * cfg.audio_rate))
    k = len(samples) // n
    if k == 0:                                         # no soundtrack: silent
        return {"loud_mean": FLOOR_DB, "loud_sd": 0.0, "loud_p95": FLOOR_DB, "loud_change": 0.0,
                "silence_share": 1.0, "onset_rate": 0.0, "centroid_mean": 0.0, "has_audio": False}
    frames = samples[: k * n].reshape(k, n)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    db = np.maximum(20 * np.log10(rms + 1e-12), FLOOR_DB)
    edge = max(1, int(round(cfg.edge_s / cfg.audio_frame_s)))
    look = max(1, int(round(0.5 / cfg.audio_frame_s)))
    onsets = sum(db[i] - np.median(db[i - look:i]) >= cfg.onset_db for i in range(look, k))
    spectrum = np.abs(np.fft.rfft(frames * np.hanning(n), axis=1))
    freqs = np.fft.rfftfreq(n, 1 / cfg.audio_rate)
    power = spectrum.sum(axis=1)
    centroid = (spectrum @ freqs) / np.where(power > 0, power, 1)
    loud = db >= cfg.silence_db
    return {"loud_mean": float(db.mean()), "loud_sd": float(db.std()),
            "loud_p95": float(np.percentile(db, 95)),
            "loud_change": float(db[-edge:].mean() - db[:edge].mean()),
            "silence_share": float(1 - loud.mean()), "onset_rate": float(onsets / (k * cfg.audio_frame_s)),
            "centroid_mean": float(centroid[loud].mean()) if loud.any() else 0.0, "has_audio": True}


def extract_all(videos: pd.DataFrame, data_dir: Path, cfg: Config) -> pd.DataFrame:
    """One row per clip of videos.csv; a clip that cannot be read keeps its error and NaN features."""
    rows = []
    for k, v in enumerate(videos.itertuples(index=False), 1):
        try:
            rows.append({"video": v.video, **sound_features(read_soundtrack(clip_path(v.path, data_dir), cfg), cfg),
                         "error": ""})
        except Exception as err:            # one bad clip must not stop the run
            log.warning("clip %s failed: %s", v.video, err)
            rows.append({"video": v.video, "error": f"{type(err).__name__}: {err}"})
        if k % 25 == 0:
            log.info("audio: %d/%d clips", k, len(videos))
    return pd.DataFrame(rows)
