"""Where the recordings of a session are.

The models were trained on data_dir/PREPROCESSED/<pid>/. The participants held out by the organisers are
in neither PREPROCESSED nor CURATED of the public dataset (checked on 24 November 2026), so their files
may sit elsewhere at evaluation time. The folder of a session is the first that holds
<pid>_day-<day>_metadata.json among: PREPROCESSED/<pid>, CURATED/<pid>, <pid>, then any folder below
data_dir. A session found nowhere keeps PREPROCESSED/<pid>, so the error names the usual path.
"""
from __future__ import annotations

from pathlib import Path

SOURCES = ("PREPROCESSED", "CURATED")
_found: dict[tuple[str, str, int], Path] = {}


def session_folder(data_dir: Path, pid: str, day: int) -> Path:
    """The folder holding the metadata (and recordings) of one session."""
    data_dir = Path(data_dir)
    key = (str(data_dir), pid, int(day))
    if key in _found:
        return _found[key]
    name = f"{pid}_day-{day}_metadata.json"
    for folder in [data_dir / s / pid for s in SOURCES] + [data_dir / pid]:
        if (folder / name).is_file():
            _found[key] = folder
            return folder
    hits = sorted(data_dir.rglob(name))
    if hits:
        _found[key] = hits[0].parent
        return hits[0].parent
    return data_dir / SOURCES[0] / pid


def source_of(data_dir: Path, pid: str, day: int) -> str:
    """The folder of the session relative to data_dir, without the participant (for the log)."""
    folder = session_folder(data_dir, pid, day)
    rel = folder.relative_to(Path(data_dir))
    parts = rel.parts[:-1] if rel.parts and rel.parts[-1] == pid else rel.parts
    return "/".join(parts) or "."
