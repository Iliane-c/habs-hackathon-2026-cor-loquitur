"""Does the mean of several multimodal models beat one of them? EXPLORATORY.

    python analysis/archive/analysis/ensemble.py --seeds out/confirmation/pretrain_seeds --out out/confirmation/ensemble.json

Run after the one-shot confirmatory analysis: every number here is exploratory. The score of the
multimodal model moves with the seed (analysis/pretrain_seeds.py): the encoders start from random
weights and see random batches. Averaging the probabilities of models trained with different
seeds removes a part of this noise. Nothing is trained here: the files of pretrain_seeds.py hold,
for every seed, the cross-validated probability of every scored trial, given by a model that
never saw the participant of the trial (the groups of participants change with the seed, so the
members of the ensemble were not trained on the same participants; none saw the one it predicts).

For each model (`fusion`, the alignment on the rated trials, and `fusion_pre`, the delivered one):
  single     mean over the seeds of the balanced accuracy of one model
  ensemble   balanced accuracy of the mean probability over the seeds
  by_size    for each number of members, the mean balanced accuracy over every choice of that
             many seeds: says whether more members would still help (described, not tested)
Rule, written before the run: an ensemble is delivered only if, for `fusion_pre`, ensemble minus
single is positive and its interval excludes zero (participants resampled, the same draw for
every seed). The output holds no value of a single participant or session.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from itertools import combinations

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT))
import confirm  # noqa: E402
from fusion import _stats  # noqa: E402
from pretrain_seeds import MODELS, _balanced  # noqa: E402


def summarise(runs: dict[int, dict], n_boot: int = 2000, seed: int = 0) -> dict:
    """Single models against their ensemble, per model (see the module docstring)."""
    first = next(iter(runs.values()))
    assert all(np.array_equal(r["y"], first["y"]) and np.array_equal(r["who"], first["who"]) for r in runs.values()), \
        "the seeds do not hold the same trials"
    y = np.asarray(first["y"], float)
    ids, codes = np.unique(first["who"], return_inverse=True)
    draws = np.random.default_rng(seed).integers(0, len(ids), (n_boot, len(ids)))
    everybody = np.arange(len(ids))
    out = {}
    for m in MODELS:
        singles = [_stats(y, r[m], codes, len(ids)) for r in runs.values()]
        together = _stats(y, np.mean([r[m] for r in runs.values()], axis=0), codes, len(ids))
        boot = _balanced(together, draws) - np.mean([_balanced(s, draws) for s in singles], axis=0)
        single = float(np.mean([_balanced(s, everybody) for s in singles]))
        ensemble = float(_balanced(together, everybody))
        probas = [r[m] for r in runs.values()]
        by_size = {str(k): float(np.mean([_balanced(_stats(y, np.mean([probas[i] for i in pick], axis=0), codes,
                                                           len(ids)), everybody)
                                          for pick in combinations(range(len(probas)), k)]))
                   for k in range(1, len(probas) + 1)}
        out[m] = {"single": single, "ensemble": ensemble, "difference": ensemble - single, "by_size": by_size,
                  "ci": [float(q) for q in np.nanpercentile(boot, [2.5, 97.5])],
                  "ensemble_ci": [float(q) for q in np.nanpercentile(_balanced(together, draws), [2.5, 97.5])]}
    return {"seeds": sorted(runs), "n_trials": int(len(y)), "n_participants": int(len(ids)), "models": out,
            "rule": {"text": "deliver an ensemble only if, for fusion_pre, ensemble minus single is positive and "
                             "its interval excludes zero",
                     "deliver_an_ensemble": bool(out[MODELS[1]]["ci"][0] > 0)}}


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seeds", required=True, help="folder of the seed files of analysis/pretrain_seeds.py")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    runs = {}
    for f in sorted(Path(a.seeds).glob("seed*.npz")):
        with np.load(f, allow_pickle=False) as d:
            runs[int(f.stem.removeprefix("seed"))] = {n: d[n] for n in d.files}
    if len(runs) < 2:
        raise SystemExit("an ensemble needs at least two seeds")
    results = {"code_version": confirm.code_version(), "status": "complete", "exploratory": True, **summarise(runs)}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
