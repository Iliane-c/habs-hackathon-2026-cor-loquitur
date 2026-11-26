"""Where the recordings of a session are.

The models were trained on data_dir/PREPROCESSED/<pid>/. The participants held out by the organisers are
in neither PREPROCESSED nor CURATED of the public dataset (checked on 24 November 2026), so their files
may sit elsewhere at evaluation time. The folder of a session is the first that holds
<pid>_day-<day>_metadata.json among: PREPROCESSED/<pid>, CURATED/<pid>, <pid>, then any folder below
data_dir. A session found nowhere keeps PREPROCESSED/<pid>, so the error names the usual path.

The search below data_dir walks the folder tree once and keeps every metadata file it saw: on the
platform the data are a mounted store where one walk takes one to two minutes, and a walk per missing
session made the run of 24 November stop before writing its predictions.
"""
from __future__ import annotations

import os
from pathlib import Path

SOURCES = ("PREPROCESSED", "CURATED")
SUFFIX = "_metadata.json"
_found: dict[tuple[str, str, int], Path] = {}
_index: dict[str, dict[str, Path]] = {}


def _metadata_index(data_dir: Path) -> dict[str, Path]:
    """Every <name>_metadata.json below data_dir, name -> folder (the first in sorted order), walked once."""
    key = str(data_dir)
    if key not in _index:
        found: dict[str, Path] = {}
        for root, dirs, files in os.walk(data_dir):
            dirs.sort()
            for f in sorted(files):
                if f.endswith(SUFFIX):
                    found.setdefault(f, Path(root))
        _index[key] = found
    return _index[key]


def session_folder(data_dir: Path, pid: str, day: int) -> Path:
    """The folder holding the metadata (and recordings) of one session."""
    data_dir = Path(data_dir)
    key = (str(data_dir), pid, int(day))
    if key in _found:
        return _found[key]
    name = f"{pid}_day-{day}{SUFFIX}"
    for folder in [data_dir / s / pid for s in SOURCES] + [data_dir / pid]:
        if (folder / name).is_file():
            _found[key] = folder
            return folder
    hit = _metadata_index(data_dir).get(name)
    if hit is not None:
        _found[key] = hit
        return hit
    return data_dir / SOURCES[0] / pid


def source_of(data_dir: Path, pid: str, day: int) -> str:
    """The folder of the session relative to data_dir, without the participant (for the log)."""
    folder = session_folder(data_dir, pid, day)
    rel = folder.relative_to(Path(data_dir))
    parts = rel.parts[:-1] if rel.parts and rel.parts[-1] == pid else rel.parts
    return "/".join(parts) or "."
