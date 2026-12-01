"""Secondary metrics of the delivered model, after delivered_figures.py. Descriptive: no rule is tested.

    python analysis/reproduce/secondary_metrics.py      # writes out/reproduce_delivered/secondary.json

AUC within each participant (threshold-free, the metric of much of the literature), averaged over
participants; accuracy and macro F1 within each participant (the metrics of the EEG review of Kukhilava
et al. 2025), averaged; and the spread of the per-participant balanced accuracy (share above and below chance).
Intervals: participants resampled 2000 times. Aggregate values only.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
from pretrain_seeds import load_runs  # noqa: E402

OUT = ROOT / "out" / "reproduce_delivered"


def per_participant(y: np.ndarray, p: np.ndarray, who: np.ndarray) -> tuple[np.ndarray, ...]:
    """AUC, balanced accuracy, accuracy and macro F1 (threshold 0.5) of each participant; NaN without both classes."""
    auc, ba, acc, f1 = [], [], [], []
    for i in np.unique(who):
        yy, pp = y[who == i], p[who == i]
        both = 0 < yy.sum() < len(yy)
        auc.append(roc_auc_score(yy, pp) if both else np.nan)
        hit = pp > 0.5
        ba.append(0.5 * (hit[yy == 1].mean() + (~hit[yy == 0]).mean()) if both else np.nan)
        acc.append(float((hit == (yy == 1)).mean()))
        f1.append(f1_score(yy, hit.astype(float), average="macro", zero_division=0))
    return np.array(auc), np.array(ba), np.array(acc), np.array(f1)


def main() -> None:
    run = next(iter(load_runs(ROOT / "out" / "confirmation" / "pretrain_seeds_gpu").values()))
    y, who = np.asarray(run["y"], float), run["who"]
    p = np.load(OUT / "delivered.proba.npy")
    assert len(p) == len(y), "not the trials of the seed files"
    auc, ba, acc, f1 = per_participant(y, p, who)
    draws = np.random.default_rng(0).integers(0, len(auc), (2000, len(auc)))
    res = {"n_participants": int(len(auc)),
           "auc_mean": float(np.nanmean(auc)),
           "auc_ci": [float(q) for q in np.nanpercentile(np.nanmean(auc[draws], 1), [2.5, 97.5])],
           **{f"{n}_mean": float(np.nanmean(v)) for n, v in (("accuracy", acc), ("f1_macro", f1))},
           **{f"{n}_ci": [float(q) for q in np.nanpercentile(np.nanmean(v[draws], 1), [2.5, 97.5])]
              for n, v in (("accuracy", acc), ("f1_macro", f1))},
           "balanced_accuracy_median": float(np.nanmedian(ba)),
           "share_above_chance": float(np.nanmean(ba[~np.isnan(ba)] > 0.5)),
           "share_below_chance": float(np.nanmean(ba[~np.isnan(ba)] < 0.5)),
           "balanced_accuracy_quartiles": [float(q) for q in np.nanpercentile(ba, [25, 75])]}
    (OUT / "secondary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(res)


if __name__ == "__main__":
    main()
