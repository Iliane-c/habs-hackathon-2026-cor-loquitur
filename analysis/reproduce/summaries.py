"""Copy the aggregate result files the notebooks read into notebooks/resultats/, with no participant in them.

    python analysis/reproduce/summaries.py      # after hypotheses.py, model_findings.py and two_parts.py

The result files of the project live in out/ (git-ignored, as the data). The notebooks of notebooks/ read
a copy of the aggregate ones, so that they run without the data. `scrub` removes from a result every
participant ID (a string such as P123, or a list of them) and every long list (a per-trial or
per-participant vector, never an aggregate), and writes every absolute path of this machine relative to
the project, so that the copy holds aggregate values only and nothing of the computer it ran on.
"""
import argparse
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PID = re.compile(r"^P\d{3}$")
MAX_LIST = 200                   # longer lists are vectors of trials or participants, not aggregates

FILES = {
    "out/reproduce": ["hypotheses", "faced", "coupling_personal", "coupling_equivalence", "score", "score_new",
                      "ceiling", "components", "readability", "crowd", "two_parts"],
    "out/confirmation": ["jepa_lag", "jepa_reg", "jepa_reg_vicreg", "jepa_lag_long", "jepa_lag5", "jepa_lag6_new",
                         "variant_lag", "variant_lag6", "variant_lag6_new", "fusion_c", "fusion_c_new",
                         "fusion_c_weighted", "fusion_c_weighted_new", "fusion_nobrain", "fusion_nobrain_new",
                         "members_loo", "members_loo_new"],
}


def scrub(value: Any) -> Any:
    """`value` without participant IDs and without long lists (see the module docstring)."""
    if isinstance(value, dict):
        return {k: scrub(v) for k, v in value.items() if not PID.match(str(k)) and _kept(v)}
    if isinstance(value, list):
        return [scrub(v) for v in value if _kept(v)]
    if isinstance(value, str) and re.match(r"^([A-Za-z]:[\\/]|/)", value):
        return _relative(value)
    return value


def _relative(path: str) -> str:
    """An absolute path relative to the project root; the file name alone when it lies outside."""
    p = Path(path)
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except (ValueError, OSError):
        return p.name


def _kept(v: Any) -> bool:
    if isinstance(v, str):
        return not PID.match(v)
    if isinstance(v, list):
        return len(v) <= MAX_LIST and not any(isinstance(x, str) and PID.match(x) for x in v)
    return True


def export(dest: Path = ROOT / "notebooks" / "resultats") -> list[str]:
    """Write the scrubbed copy of every result file of FILES that exists; the names written."""
    dest.mkdir(parents=True, exist_ok=True)
    done = []
    for folder, names in FILES.items():
        for name in names:
            src = ROOT / folder / f"{name}.json"
            if src.exists():
                data = scrub(json.loads(src.read_text(encoding="utf-8")))
                (dest / f"{name}.json").write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
                done.append(name)
    return done


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=str(ROOT / "notebooks" / "resultats"))
    print("wrote", ", ".join(export(Path(p.parse_args().out))))


if __name__ == "__main__":
    main()
