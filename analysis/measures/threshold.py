"""Does a threshold at the participant's own median probability beat the threshold 0.5? EXPLORATORY.

    python analysis/measures/threshold.py --seeds out/confirmation/pretrain_seeds --out out/confirmation/threshold.json

Run after the one-shot confirmatory analysis: every number here is exploratory. The target is
relative to the person: a video rated above the participant's own median arousal. About half of
the trials of every participant are therefore in the high class, whatever the person. The
delivered model answers "high" when its probability is above 0.5, the same threshold for
everybody: a participant whose probabilities all sit a little above or below 0.5 gets almost
only one answer. Here each probability is shifted by the median probability of its participant
(p - median + 0.5), so that about half of the trials of each participant are answered "high".
No rating is used: the shift only needs the probabilities of the participant's own trials, which
the delivered code already has when it predicts a participant.

Nothing is trained: the probabilities are those of the ensemble of analysis/archive/analysis/ensemble.py (mean
over the seed files of analysis/representation/pretrain_seeds.py, model `fusion_pre`, the delivered one).
Only this shift is tried: no other quantile, no other rule.

Rule, written before the run: the shift is delivered only if the balanced accuracy with it minus
the one without it is positive and its interval excludes zero (participants resampled).
The output holds no value of a single participant or session.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
sys.path.insert(0, str(ROOT))
import confirm  # noqa: E402
from fusion import _stats, paired_difference  # noqa: E402
from pretrain_seeds import _balanced  # noqa: E402

MODEL = "fusion_pre"


def shift(proba: np.ndarray, participants: np.ndarray) -> np.ndarray:
    """Each probability minus the median probability of its participant, plus 0.5."""
    p = pd.Series(np.asarray(proba, float))
    return (p - p.groupby(np.asarray(participants)).transform("median") + 0.5).to_numpy()


def summarise(y: np.ndarray, proba: np.ndarray, participants: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    """Balanced accuracy with the threshold 0.5 and with the participant's median, and their paired difference."""
    moved = shift(proba, participants)
    codes, ids = pd.factorize(participants)
    draws = np.random.default_rng(seed).integers(0, len(ids), (n_boot, len(ids)))
    out = {}
    for name, p in (("fixed", proba), ("own_median", moved)):
        s = _stats(y, p, codes, len(ids))
        out[name] = {"balanced_accuracy": float(_balanced(s, np.arange(len(ids)))),
                     "ci": [float(q) for q in np.nanpercentile(_balanced(s, draws), [2.5, 97.5])],
                     "share_answered_high": float((p > 0.5).mean())}
    d = paired_difference(y, moved, proba, participants, n_boot, seed)
    return {"n_trials": int(len(y)), "n_participants": int(len(ids)), "share_high": float(np.mean(y)),
            "thresholds": out, "own_median_minus_fixed": d,
            "rule": {"text": "deliver the shift only if own_median minus fixed is positive and its interval "
                             "excludes zero", "deliver_the_shift": bool(d["ci"][0] > 0)}}


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seeds", required=True, help="folder of the seed files of analysis/representation/pretrain_seeds.py")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    runs = []
    for f in sorted(Path(a.seeds).glob("seed*.npz")):
        with np.load(f, allow_pickle=False) as d:
            runs.append({n: d[n] for n in d.files})
    if not runs:
        raise SystemExit("no seed file")
    assert all(np.array_equal(r["y"], runs[0]["y"]) and np.array_equal(r["who"], runs[0]["who"]) for r in runs)
    results = {"code_version": confirm.code_version(), "status": "complete", "exploratory": True, "model": MODEL,
               "members": len(runs),
               **summarise(runs[0]["y"].astype(float), np.mean([r[MODEL] for r in runs], axis=0), runs[0]["who"])}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
