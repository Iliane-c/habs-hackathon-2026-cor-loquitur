"""Does a longer alignment improve the delivered ensemble? EXPLORATORY.

    python analysis/representation/pretrain_seeds.py ... --epochs 120 --out out/confirmation/pretrain_seeds_e120.json
    python analysis/representation/longer.py --short out/confirmation/pretrain_seeds --long out/confirmation/pretrain_seeds_e120
        --out out/confirmation/longer.json

Run after the one-shot confirmatory analysis: every number here is exploratory. The alignment of
the delivered model now sees about six times more windows than when its length was set (40
epochs, each going once through the sessions with 16 windows per session): a window is drawn
only a few times. Here the alignment runs for 120 epochs, three times longer, and nothing else
changes: same seeds (1 to 5), same groups of participants, same encoders, same regression.
Only this length is tried.

Compared, for `fusion_pre` (the delivered alignment), on the same trials: the ensemble of the
five seeds at 120 epochs against the ensemble of the five seeds at 40 epochs, and the mean of
the single models as a description.
Rule, written before the run: the longer alignment is delivered only if the ensemble at 120
epochs minus the ensemble at 40 epochs is positive and its interval excludes zero (participants
resampled). The output holds no value of a single participant or session.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
sys.path.insert(0, str(ROOT))
import confirm  # noqa: E402
from fusion import _stats, paired_difference  # noqa: E402
from pretrain_seeds import _balanced  # noqa: E402

MODEL = "fusion_pre"


def load(folder: Path) -> dict[int, dict]:
    runs = {}
    for f in sorted(Path(folder).glob("seed*.npz")):
        with np.load(f, allow_pickle=False) as d:
            runs[int(f.stem.removeprefix("seed"))] = {n: d[n] for n in d.files}
    return runs


def summarise(short: dict[int, dict], long: dict[int, dict], n_boot: int = 2000, seed: int = 0) -> dict:
    """The ensemble of `long` against the ensemble of `short` on the same trials (see the module docstring)."""
    assert sorted(short) == sorted(long), "the two sets do not hold the same seeds"
    first = next(iter(short.values()))
    assert all(np.array_equal(r["y"], first["y"]) and np.array_equal(r["who"], first["who"])
               for runs in (short, long) for r in runs.values()), "the two sets do not hold the same trials"
    y, who = np.asarray(first["y"], float), first["who"]
    ids, codes = np.unique(who, return_inverse=True)
    everybody = np.arange(len(ids))
    out = {}
    for name, runs in (("short", short), ("long", long)):
        mean = np.mean([r[MODEL] for r in runs.values()], axis=0)
        out[name] = {"ensemble": float(_balanced(_stats(y, mean, codes, len(ids)), everybody)),
                     "single": float(np.mean([_balanced(_stats(y, r[MODEL], codes, len(ids)), everybody)
                                              for r in runs.values()])), "proba": mean}
    d = paired_difference(y, out["long"].pop("proba"), out["short"].pop("proba"), who, n_boot, seed)
    return {"seeds": sorted(short), "n_trials": int(len(y)), "n_participants": int(len(ids)), "model": MODEL,
            "short": out["short"], "long": out["long"], "long_minus_short": d,
            "rule": {"text": "deliver the longer alignment only if the ensemble of the long set minus the ensemble "
                             "of the short set is positive and its interval excludes zero",
                     "deliver_the_longer_alignment": bool(d["ci"][0] > 0)}}


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--short", required=True, help="folder of the seed files at the usual length")
    p.add_argument("--long", required=True, help="folder of the seed files of the longer alignment")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    results = {"code_version": confirm.code_version(), "status": "complete", "exploratory": True,
               **summarise(load(a.short), load(a.long))}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
