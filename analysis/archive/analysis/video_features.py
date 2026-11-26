"""Low-level features of every stimulus clip: luminance, motion and colour, overall and in time windows.

One row per clip, computed from the clip files only (no participant data). The windows match the
trial measures: the first 2 s (light reflex of the pupil), the last 2 s (pupil window) and the whole
clip. Frames are sampled at SAMPLE_FPS to keep the run short.

    python analysis/archive/analysis/video_features.py --data data --out out/video_features/video_features.csv

Needs: pip install opencv-python
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
SAMPLE_FPS = 5.0     # frames read per second of video
EDGE_S = 2.0         # length of the first / last window (s)


def resolve(path: str, data: Path) -> Path:
    """Clip path from videos.csv, tried relative to the dataset root, then to data/videos/."""
    for base in (data, data / "videos"):
        p = base / path
        if p.is_file():
            return p
    raise FileNotFoundError(f"clip not found: {path}")


def clip_features(path: Path) -> dict:
    """Luminance (0-255), saturation (0-255) and motion (mean absolute frame difference)."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(int(round(fps / SAMPLE_FPS)), 1)
    times, lum, sat, motion = [], [], [], []
    prev = None
    for i in range(0, n, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(float)   # Rec. 601 luma
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        times.append(i / fps)
        lum.append(gray.mean())
        sat.append(hsv[..., 1].mean())
        motion.append(np.nan if prev is None else np.abs(gray - prev).mean())
        prev = gray
    cap.release()
    if not times:
        raise ValueError(f"no frame could be read from {path.name}")
    t, lum, sat, motion = map(np.asarray, (times, lum, sat, motion))
    duration = n / fps
    first, last = t < EDGE_S, t >= duration - EDGE_S
    return {"duration_s": duration, "fps": fps, "n_sampled": len(t),
            "lum_mean": lum.mean(), "lum_sd": lum.std(),
            "lum_first2s": lum[first].mean(), "lum_last2s": lum[last].mean(),
            "lum_change": lum[last].mean() - lum[first].mean(),
            "sat_mean": sat.mean(),
            "motion_mean": np.nanmean(motion), "motion_sd": np.nanstd(motion),
            "motion_last2s": np.nanmean(motion[last])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--out", type=Path, default=ROOT / "out" / "video_features" / "video_features.csv")
    a = ap.parse_args()
    videos = pd.read_csv(a.data / "videos" / "videos.csv")
    print(f"{len(videos)} clips; columns of videos.csv: {list(videos.columns)}")
    rows = []
    for k, v in enumerate(videos.itertuples(index=False), 1):
        try:
            feats = clip_features(resolve(v.path, a.data))
            rows.append({"video": v.video, **feats})
        except Exception as err:   # one unreadable clip must not stop the run
            rows.append({"video": v.video, "error": f"{type(err).__name__}: {err}"})
        if k % 25 == 0:
            print(f"  {k}/{len(videos)}", flush=True)
    table = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(a.out, index=False)
    failed = table["error"].notna().sum() if "error" in table else 0
    print(f"\n{len(table) - failed} clips done, {failed} failed -> {a.out}")
    print(table.drop(columns=["error"], errors="ignore").describe().round(2).T.to_string())


if __name__ == "__main__":
    main()
