"""Low-level physical features of each stimulus clip.

These are the variables film research links to viewers' emotional tension and physiological
synchrony (Armstrong & Cutting 2023: luminance, motion, clutter, shot density), plus the
luminance that drives the pupillary light reflex (Pansara et al. 2025). They describe the image,
not its meaning (see semantic.py for that).

Per clip, over the analysed window (the whole clip, or its first `window_s` seconds):
    lum_mean        mean luminance (0-255, Rec. 601 luma)
    lum_sd_time     how much the mean luminance changes over time
    lum_first, lum_last, lum_change   luminance in the first / last `edge_s` seconds, and their difference
    contrast        RMS contrast (spatial sd of luminance / 255)
    saturation      mean HSV saturation (0-255)
    colorfulness    Hasler & Suesstrunk (2003) colourfulness
    clutter         share of edge pixels (Canny), a common proxy of visual clutter
    motion, motion_sd, motion_last   mean absolute luminance change between sampled frames
    cuts_per_s      abrupt changes of the colour histogram (shot cuts) per second
    duration_s, analysed_s, fps, n_frames
"""
from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from stimulus.config import Config
from stimulus.tables import clip_path

log = logging.getLogger(__name__)
FEATURES = ["lum_mean", "lum_sd_time", "lum_first", "lum_last", "lum_change", "contrast", "saturation",
            "colorfulness", "clutter", "motion", "motion_sd", "motion_last", "cuts_per_s"]


def sample_frames(path: Path, cfg: Config):
    """Yield (time_s, BGR frame reduced to cfg.frame_size) at about cfg.sample_fps.

    Frames are read in order and skipped with grab(), which is much faster than seeking.
    Returns the clip's (fps, total duration) through StopIteration.value.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open {path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        last = n if cfg.window_s is None else min(n, int(round(cfg.window_s * fps)))
        step = max(int(round(fps / cfg.sample_fps)), 1)
        for i in range(last):
            if i % step:
                if not cap.grab():
                    break
                continue
            ok, frame = cap.read()
            if not ok:
                break
            yield i / fps, cv2.resize(frame, cfg.frame_size, interpolation=cv2.INTER_AREA)
        return fps, n / fps
    finally:
        cap.release()


def colorfulness(frame: np.ndarray) -> float:
    """Hasler & Suesstrunk (2003) colourfulness of a BGR frame."""
    b, g, r = (frame[..., k].astype(float) for k in range(3))
    rg, yb = r - g, 0.5 * (r + g) - b
    return float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))


def _histogram(frame: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


def clip_features(path: Path, cfg: Config) -> dict:
    """The features of one clip (see the module docstring)."""
    frames = sample_frames(path, cfg)
    times, lum, contrast, sat, colour, clutter, motion, cuts = [], [], [], [], [], [], [], 0
    prev_gray = prev_hist = None
    while True:
        try:
            t, frame = next(frames)
        except StopIteration as stop:
            fps, duration = stop.value
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hist = _histogram(frame)
        times.append(t)
        lum.append(gray.mean())
        contrast.append(gray.std() / 255.0)
        sat.append(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[..., 1].mean())
        colour.append(colorfulness(frame))
        clutter.append((cv2.Canny(gray, 100, 200) > 0).mean())
        if prev_gray is None:
            motion.append(np.nan)
        else:
            motion.append(np.abs(gray.astype(float) - prev_gray).mean())
            cuts += cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL) < cfg.cut_threshold
        prev_gray, prev_hist = gray.astype(float), hist
    if not times:
        raise ValueError(f"no frame could be read from {Path(path).name}")
    t, lum, motion = np.asarray(times), np.asarray(lum), np.asarray(motion)
    analysed = t[-1] + 1.0 / cfg.sample_fps
    first, last = t < cfg.edge_s, t >= analysed - cfg.edge_s
    return {"duration_s": duration, "analysed_s": analysed, "fps": fps, "n_frames": len(t),
            "lum_mean": lum.mean(), "lum_sd_time": lum.std(),
            "lum_first": lum[first].mean(), "lum_last": lum[last].mean(),
            "lum_change": lum[last].mean() - lum[first].mean(),
            "contrast": float(np.mean(contrast)), "saturation": float(np.mean(sat)),
            "colorfulness": float(np.mean(colour)), "clutter": float(np.mean(clutter)),
            "motion": _nanmean(motion), "motion_sd": _nanstd(motion), "motion_last": _nanmean(motion[last]),
            "cuts_per_s": cuts / analysed}


def _nanmean(x: np.ndarray) -> float:
    return float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")


def _nanstd(x: np.ndarray) -> float:
    return float(np.nanstd(x)) if np.isfinite(x).any() else float("nan")


def extract_all(videos: pd.DataFrame, data_dir: Path, cfg: Config) -> pd.DataFrame:
    """One row per clip of videos.csv; a clip that cannot be read keeps its error and NaN features."""
    rows = []
    for k, v in enumerate(videos.itertuples(index=False), 1):
        try:
            rows.append({"video": v.video, **clip_features(clip_path(v.path, data_dir), cfg), "error": ""})
        except Exception as err:            # one bad clip must not stop the run
            log.warning("clip %s failed: %s", v.video, err)
            rows.append({"video": v.video, "error": f"{type(err).__name__}: {err}"})
        if k % 25 == 0:
            log.info("features: %d/%d clips", k, len(videos))
    return pd.DataFrame(rows)
