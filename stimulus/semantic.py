"""What a clip shows: one semantic embedding per clip from a pre-trained vision-language model.

CLIP (Radford et al. 2021) maps an image to a vector organised by meaning; linear read-outs of
such vectors carry visual sentiment and affect information (see the module README). Each clip is
represented by the mean of the L2-normalised embeddings of `n_semantic_frames` frames spread
evenly over the analysed window.

The model is an optional dependency (torch + transformers): it is imported only when an encoder
is built, and any object with an `encode(list of RGB arrays) -> (n, d) array` method can be used
instead, which keeps the rest of the module testable without it.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import pandas as pd

from stimulus.config import Config
from stimulus.tables import clip_path

log = logging.getLogger(__name__)


class Encoder(Protocol):
    name: str

    def encode(self, frames: list[np.ndarray]) -> np.ndarray: ...


class ClipEncoder:
    """Image encoder of a Hugging Face CLIP model, on the GPU when torch sees one."""

    def __init__(self, model: str):
        import torch                                          # optional dependency
        from transformers import CLIPModel, CLIPProcessor
        self.name = model
        self._torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained(model).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model)

    def encode(self, frames: list[np.ndarray]) -> np.ndarray:
        with self._torch.no_grad():
            inputs = self.processor(images=frames, return_tensors="pt").to(self.device)
            out = self.model.get_image_features(**inputs)
        return out.float().cpu().numpy()

    def encode_text(self, texts: list[str]) -> np.ndarray:
        """Text embeddings in the same space as the image embeddings (for the zero-shot probe)."""
        with self._torch.no_grad():
            inputs = self.processor(text=texts, return_tensors="pt", padding=True).to(self.device)
            out = self.model.get_text_features(**inputs)
        return out.float().cpu().numpy()


def zero_shot_scores(images: pd.DataFrame, high: np.ndarray, low: np.ndarray) -> pd.Series:
    """Q1c: mean cosine similarity of each clip to the high-arousal texts minus the low-arousal ones.

    `images` holds one clip embedding per row (index: video); `high` and `low` one text embedding per
    row. No model is fitted and no rating is used."""
    unit = lambda m: m / np.linalg.norm(m, axis=1, keepdims=True)
    z = unit(images.to_numpy(float))
    score = (z @ unit(np.asarray(high, float)).T).mean(axis=1) - (z @ unit(np.asarray(low, float)).T).mean(axis=1)
    return pd.Series(score, index=images.index, name="zero_shot")


def frame_times(duration_s: float, cfg: Config) -> np.ndarray:
    """Centres of n_semantic_frames equal slices of the analysed window."""
    span = duration_s if cfg.window_s is None else min(duration_s, cfg.window_s)
    k = cfg.n_semantic_frames
    return (np.arange(k) + 0.5) * span / k


def read_rgb_frames(path: Path, times: np.ndarray) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    try:
        frames = []
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
            ok, frame = cap.read()
            if ok:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        return frames
    finally:
        cap.release()


def clip_embedding(path: Path, duration_s: float, encoder: Encoder, cfg: Config) -> np.ndarray:
    frames = read_rgb_frames(path, frame_times(duration_s, cfg))
    if not frames:
        raise ValueError(f"no frame could be read from {Path(path).name}")
    z = np.asarray(encoder.encode(frames), dtype=float)
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    return z.mean(axis=0)


def embed_all(videos: pd.DataFrame, data_dir: Path, encoder: Encoder, cfg: Config) -> tuple[list[str], np.ndarray]:
    """Clip names and their embeddings (rows); unreadable clips are skipped with a warning."""
    names, rows = [], []
    for k, v in enumerate(videos.itertuples(index=False), 1):
        try:
            rows.append(clip_embedding(clip_path(v.path, data_dir), float(v.duration_s), encoder, cfg))
            names.append(v.video)
        except Exception as err:
            log.warning("clip %s not embedded: %s", v.video, err)
        if k % 25 == 0:
            log.info("embeddings: %d/%d clips", k, len(videos))
    return names, np.vstack(rows) if rows else np.empty((0, 0))


def save_embeddings(path: Path, names: list[str], matrix: np.ndarray, model: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, video=np.asarray(names), embedding=matrix, model=np.asarray(model))
    tmp.replace(path)


def load_embeddings(path: Path) -> pd.DataFrame:
    """Embeddings as a DataFrame indexed by clip name, columns emb_000..."""
    with np.load(path) as z:
        m = z["embedding"]
        return pd.DataFrame(m, index=[str(v) for v in z["video"]],
                            columns=[f"emb_{i:03d}" for i in range(m.shape[1])])
