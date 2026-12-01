"""Run settings of the stimulus module, read from a frozen JSON file
(analysis/config/stimulus_v1.json for Q1, analysis/config/stimulus_v2.json for Q1b and Q1c).

Every analysis reads its parameters from one `Config`, and every output records the config it
used (see `stimulus.io.write_manifest`), so a result can always be traced back to its settings.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


@dataclass(frozen=True)
class Config:
    # Frame sampling (features.py, semantic.py)
    sample_fps: float = 5.0            # frames read per second of clip
    frame_size: tuple[int, int] = (160, 90)   # (width, height) frames are reduced to
    window_s: float | None = None      # analyse only the first window_s seconds (None: whole clip)
    edge_s: float = 2.0                # length of the first / last window
    cut_threshold: float = 0.5         # histogram correlation below which two frames are a cut
    # Semantic embeddings (semantic.py)
    clip_model: str = "openai/clip-vit-base-patch32"
    n_semantic_frames: int = 8         # frames encoded per clip, evenly spaced
    # Targets and prediction (targets.py, models.py)
    rating: str = "rating_arousal"
    center_ratings: bool = True        # centre each person's ratings before averaging per clip
    min_raters: int = 5                # clips rated by fewer people are left out
    fit_subset: str = "exploration"    # split subset whose ratings train the model
    eval_subset: str = "confirmation"  # split subset whose ratings score it
    primary_set: str = "both"         # feature set that answers Q1; the others are secondary
    group_by: str = "video_theme"      # videos.csv column whose groups are held out whole
    n_folds: int = 10
    n_repeats: int = 5
    n_perm: int = 500
    n_boot: int = 2000
    alphas: tuple[float, ...] = field(default_factory=lambda: tuple(10.0 ** k for k in range(-2, 5)))
    seed: int = 0
    # Expectation (stimulus/expectation.py, archived at the git tag archive-2026-12-01; kept for the frozen configs)
    expected_source: str | None = None  # keep only this expected_emotion_source (None: all)
    # Sound (audio.py, Q1b; stimulus_v2.json)
    audio_rate: int = 16000            # mono resampling rate of the soundtrack (Hz)
    audio_frame_s: float = 0.05        # loudness frame length (s)
    silence_db: float = -50.0          # frames quieter than this (dBFS) count as silence
    onset_db: float = 10.0             # a sound onset: loudness this far above the previous 0.5 s
    # Zero-shot vision-language probe (Q1c; stimulus_v2.json)
    prompt_template: str = "a frame from a video of {}"
    prompts_high: tuple[str, ...] = ("an intense and exciting scene", "a shocking scene", "a thrilling and alarming scene")
    prompts_low: tuple[str, ...] = ("a calm and peaceful scene", "a boring scene", "a relaxing and soothing scene")

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(raw) - known - {"frozen_on", "note"})
        if unknown:
            raise ValueError(f"unknown config keys in {path}: {unknown}")
        values = {k: v for k, v in raw.items() if k in known}
        for key in ("frame_size", "alphas", "prompts_high", "prompts_low"):
            if key in values:
                values[key] = tuple(values[key])
        return cls(**values)

    def to_dict(self) -> dict:
        return asdict(self)

    def digest(self) -> str:
        """Short hash of the settings, written into every output manifest."""
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:12]
