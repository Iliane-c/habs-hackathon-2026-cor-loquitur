"""Does the regression of the fusion member do better without the brain's embedding? EXPLORATORY.

    python analysis/archive/analysis/fusion_nobrain.py --seeds out/confirmation/pretrain_seeds_emb --out out/confirmation/fusion_nobrain.json
    python analysis/archive/analysis/fusion_nobrain.py --seeds out/confirmation/pretrain_seeds_gpu_new --out out/confirmation/fusion_nobrain_new.json

Fifty-second test, written on 27 November 2026 before any run. Alone the brain gives 0.518, yet its
embedding is a quarter of the inputs of the fusion regression (the first DIM of 4 x DIM, in the order of
inputs.MODALITIES). Here the regression of the delivered model (two balanced classes, trials weighted by
|rating - participant's median|, C = 1; analysis/fusion_c.py `weighted`) is fitted once on all four
embeddings and once on the three of the body, on the kept embeddings of every seed and fold. No encoder
is trained, and the encoders still learnt with the brain in the alignment.

Compared on the same trials: the ensemble of the five seeds without the brain against the ensemble with
it. Rule, written before the run: delivered only if the difference is positive with a 95 % interval
excluding zero (participants resampled) on seeds 1 to 5, then on seeds 6 to 10.
The output holds no value of a single participant or session.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT))
import confirm  # noqa: E402
import fusion_c  # noqa: E402
from fusion import paired_difference  # noqa: E402
from inputs import MODALITIES  # noqa: E402
from ranking import MODEL  # noqa: E402

assert MODALITIES[0] == "brain"


def probe(run: dict) -> tuple[np.ndarray, np.ndarray]:
    y, who, fold, rating, emb = run["y"], run["who"], run["fold"].astype(int), run["rating"], run[f"emb_{MODEL}"]
    fusion_c.Y = np.asarray(y, float)
    dim = emb.shape[-1] // len(MODALITIES)
    full, body = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for k in range(len(emb)):
        train, test = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        x = emb[k].astype(float)
        full[test] = fusion_c.weighted(x, rating, who, train, test, 1.0)
        body[test] = fusion_c.weighted(x[:, dim:], rating, who, train, test, 1.0)
    return full, body


def summarise(runs: dict[int, dict], n_boot: int = 2000) -> dict:
    first = next(iter(runs.values()))
    y, who = np.asarray(first["y"], float), first["who"]
    done = {k: probe(r) for k, r in runs.items()}
    out = {}
    for i, name in enumerate(("with_brain", "without_brain")):
        mean = np.mean([d[i] for d in done.values()], axis=0)
        out[name] = {"ensemble": fusion_c.balanced(y, mean, who),
                     "single": float(np.mean([fusion_c.balanced(y, d[i], who) for d in done.values()])), "proba": mean}
    d = paired_difference(y, out["without_brain"].pop("proba"), out["with_brain"].pop("proba"), who, n_boot, 0)
    return {"seeds": sorted(runs), "n_trials": int(len(y)), "model": MODEL, **out, "without_minus_with": d,
            "rule": {"text": "delivered only if without minus with the brain is positive with a 95 % interval "
                             "excluding zero on seeds 1 to 5, then on seeds 6 to 10",
                     "passes_on_these_seeds": bool(d["ci"][0] > 0)}}


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seeds", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    runs = {}
    for f in sorted(Path(a.seeds).glob("seed*.npz")):
        with np.load(f, allow_pickle=False) as d:
            runs[int(f.stem.removeprefix("seed"))] = {n: d[n] for n in d.files}
    assert runs, "no seed file"
    results = {"code_version": confirm.code_version(), "status": "complete", "exploratory": True, **summarise(runs)}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}", results["with_brain"], results["without_brain"], results["without_minus_with"])


if __name__ == "__main__":
    main()
