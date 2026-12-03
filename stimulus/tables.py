"""Reading the dataset tables: the labels, the rated trials and the team's split. They are read, never modified."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

SENTINEL = "TESTSUBJECT"            # held-out participants carry this string in place of values


def load_labels(data_dir: Path) -> pd.DataFrame:
    """labels_train.csv with the held-out sentinel read as missing."""
    return pd.read_csv(Path(data_dir) / "labels_train.csv", na_values=[SENTINEL])


def rated(labels: pd.DataFrame, rating: str = "rating_arousal") -> pd.DataFrame:
    """Trials that carry a rating (drops the held-out participants)."""
    return labels[labels[rating].notna()].copy()


def load_split(path: Path) -> dict:
    """The frozen exploration / confirmation split of the team (analysis/config/split_v1.json)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
