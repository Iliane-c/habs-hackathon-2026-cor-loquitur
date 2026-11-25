"""Reading the dataset tables and writing results safely.

The tables are read, never modified. Every result file is written atomically (temporary file,
then rename) next to a manifest that records the settings, the code version and the inputs.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Callable

import pandas as pd

from stimulus.config import Config

SENTINEL = "TESTSUBJECT"            # held-out participants carry this string in place of values
REPO = Path(__file__).resolve().parents[1]


def load_labels(data_dir: Path) -> pd.DataFrame:
    """labels_train.csv with the held-out sentinel read as missing."""
    return pd.read_csv(Path(data_dir) / "labels_train.csv", na_values=[SENTINEL])


def rated(labels: pd.DataFrame, rating: str = "rating_arousal") -> pd.DataFrame:
    """Trials that carry a rating (drops the held-out participants)."""
    return labels[labels[rating].notna()].copy()


def load_videos(data_dir: Path) -> pd.DataFrame:
    """videos/videos.csv: one row per stimulus clip (path, theme, duration...)."""
    return pd.read_csv(Path(data_dir) / "videos" / "videos.csv")


def load_split(path: Path) -> dict:
    """The frozen exploration / confirmation split of the team (analysis/config/split_v1.json)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def clip_path(path: str, data_dir: Path) -> Path:
    """Resolve a path from videos.csv, relative to the dataset root or to data/videos/.

    Falls back to a case-insensitive match of the file name in the same folder: the container
    spells Injustice_2.mp4 where the tables say injustice_2.mp4, which only a case-insensitive file
    system (macOS) forgives.
    """
    for base in (Path(data_dir), Path(data_dir) / "videos"):
        candidate = base / path
        if candidate.is_file():
            return candidate
        if candidate.parent.is_dir():
            match = [p for p in candidate.parent.iterdir() if p.name.lower() == candidate.name.lower()]
            if match:
                return match[0]
    raise FileNotFoundError(f"clip not found under {data_dir}: {path}")


def _atomic(path: Path, write: Callable[[Path], None]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        write(tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write_csv(df: pd.DataFrame, path: Path) -> None:
    _atomic(path, lambda p: df.to_csv(p, index=False))


def write_json(obj: dict, path: Path) -> None:
    _atomic(path, lambda p: p.write_text(json.dumps(obj, indent=1, default=_jsonable), encoding="utf-8"))


def _jsonable(x):
    if hasattr(x, "item"):          # numpy scalars
        return x.item()
    if hasattr(x, "tolist"):        # numpy arrays
        return x.tolist()
    return str(x)


def code_version() -> str:
    """Short git SHA of the repository ("-dirty" if tracked files changed), or "unknown"."""
    try:
        # Read-only plumbing: `git describe --dirty` refreshes the index and writes .git/index.lock,
        # which blocks a commit running at the same time or stays behind where deleting is not allowed.
        env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
        git = lambda *args: subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True,
                                           timeout=10, env=env)
        out = git("rev-parse", "--short", "HEAD").stdout.strip()
        if out and git("diff-index", "--quiet", "HEAD", "--").returncode != 0:
            out += "-dirty"
        return out or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def write_manifest(out_dir: Path, step: str, cfg: Config, inputs: dict, extra: dict | None = None) -> None:
    """<out_dir>/<step>.manifest.json: what produced the outputs of this step, and with what."""
    write_json({"step": step, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "code_version": code_version(),
                "config": cfg.to_dict(), "config_digest": cfg.digest(),
                "inputs": {k: str(v) for k, v in inputs.items()}, **(extra or {})},
               Path(out_dir) / f"{step}.manifest.json")
