"""Settings of Q3, read from the frozen analysis/config/stimulus_v1.json (17 November 2026)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class Config:
    rating: str = "rating_arousal"
    center_ratings: bool = True        # centre each person's ratings before averaging per clip
    min_raters: int = 5                # clips rated by fewer people are left out
    fit_subset: str = "exploration"    # split subset whose ratings give the clip's part
    eval_subset: str = "confirmation"  # split subset whose ratings are split in two
    n_boot: int = 2000
    seed: int = 0

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}   # the frozen file also holds settings of archived analyses
        values = {k: v for k, v in raw.items() if k in known}
        return cls(**values)

    def to_dict(self) -> dict:
        return asdict(self)

    def digest(self) -> str:
        """Short hash of the settings, written into every output manifest."""
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:12]
