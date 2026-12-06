"""Synthetic clips used by the stimulus tests."""
from pathlib import Path

import cv2
import numpy as np

FPS, W, H = 25, 64, 36



def write_clip(path: Path, frame_at, seconds: float = 3.0) -> Path:
    """An .avi clip (MJPG, readable everywhere) whose frame k is frame_at(k) (BGR uint8)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    for k in range(int(seconds * FPS)):
        out.write(frame_at(k))
    out.release()
    return path


def flat(value: int):
    return lambda k: np.full((H, W, 3), value, np.uint8)


def moving_bar(k: int) -> np.ndarray:
    f = np.zeros((H, W, 3), np.uint8)
    x = (k * 3) % W
    f[:, x:x + 6] = 255
    return f
