from pathlib import Path

from cor import locate


def _session(folder: Path, pid: str, day: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{pid}_day-{day}_metadata.json").write_text("{}", encoding="utf-8")


def test_preprocessed_comes_first(tmp_path):
    _session(tmp_path / "PREPROCESSED" / "P1", "P1", 1)
    _session(tmp_path / "CURATED" / "P1", "P1", 1)
    assert locate.session_folder(tmp_path, "P1", 1) == tmp_path / "PREPROCESSED" / "P1"


def test_curated_is_the_fallback(tmp_path):
    _session(tmp_path / "CURATED" / "P2", "P2", 1)
    assert locate.session_folder(tmp_path, "P2", 1) == tmp_path / "CURATED" / "P2"


def test_any_folder_holding_the_metadata_is_found(tmp_path):
    _session(tmp_path / "TEST" / "subjects" / "P3", "P3", 2)
    assert locate.session_folder(tmp_path, "P3", 2) == tmp_path / "TEST" / "subjects" / "P3"


def test_a_missing_session_keeps_the_usual_path(tmp_path):
    assert locate.session_folder(tmp_path, "P4", 1) == tmp_path / "PREPROCESSED" / "P4"


def test_the_source_is_named_for_the_log(tmp_path):
    _session(tmp_path / "CURATED" / "P5", "P5", 1)
    assert locate.source_of(tmp_path, "P5", 1) == "CURATED"
