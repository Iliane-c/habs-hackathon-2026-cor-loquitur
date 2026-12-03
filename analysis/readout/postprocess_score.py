"""The score of the delivered model with its two last steps, smoothing and shrunk recentring. DESCRIPTIVE.

    python analysis/readout/postprocess_score.py --out out/confirmation/postprocess_score.json    # seeds 1-5

analysis/representation/stack.py scores the delivered model (`flow_sixth_pe`, 0.574) as the mean of its six
out-of-group probabilities shifted by the median of each session. The delivered model (model/combined.py,
`stacked`) does two more things: it smooths each probability with its neighbours (0.9 / 0.1, neighbours
within 120 s) and shrinks the session shift by n / (n + 32), then clips to [0, 1]. This script applies
those exact functions to the same out-of-group probabilities (same groups, seeds, trials and weights)
and reports four variants: neither step (should give back 0.574), smoothing only, shrinking only, both
(the delivered model). Paired differences against `neither`, participants resampled 2000 times. No rule:
both steps were delivered by decision; this only says what score the model as delivered reaches.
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
from blend import scored_measures  # noqa: E402
from fusion import _stats, centre_rows, paired_difference  # noqa: E402
from pretrain import load as load_sessions  # noqa: E402
from pretrain_seeds import _balanced  # noqa: E402
from pretrain_seeds import load_runs as load  # noqa: E402
from stack import _scored, position_of, refit, sessions_of  # noqa: E402
from threshold import shift  # noqa: E402
from model.combined import SMOOTH, neighbours, shrunk_shift  # noqa: E402

O = ROOT / "out" / "confirmation"
SPLIT = ROOT / "analysis" / "config" / "split_v1.json"
EMG = ["emg_frontal_video", "emg_central_video", "emg_posterior_video"]   # as in delivered_figures.py


def variants(mean: np.ndarray, who: np.ndarray, session: np.ndarray, onset: np.ndarray) -> dict:
    smooth = (1 - SMOOTH) * mean + SMOOTH * neighbours(mean, onset, session)
    return {"neither": shift(mean, session),                              # stack.py, 0.574
            "smoothing": shift(smooth, session),
            "shrinking": np.clip(shrunk_shift(mean, who, session), 0, 1),
            "both": np.clip(shrunk_shift(smooth, who, session), 0, 1)}  # model/combined.py, stacked()


def main(argv: Sequence[str] | None = None) -> None:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--out", default=str(O / "postprocess_score.json"))
    args = a.parse_args(argv)
    trials, sessions, _ = load_sessions(str(O), str(ROOT / "out" / "exploration_v2"), str(SPLIT),
                                        str(ROOT / "data" / "participants_train.csv"))
    _, who_m, hand = scored_measures(trials, sessions)
    t, _, scored = _scored(trials, sessions)
    emg = np.nan_to_num(centre_rows(t[EMG].to_numpy(float)[scored], who_m))
    xm = np.column_stack([hand["measures"], emg, position_of(trials, sessions)])
    session, onset = sessions_of(trials, sessions), t.onset.to_numpy(float)[scored]
    fusion, body = load(O / "pretrain_seeds_gpu"), load(O / "pretrain_seeds_combined_emb")
    jepa, flow = load(O / "pretrain_seeds_jepa160_lag6_pe"), load(O / "pretrain_seeds_flowcon160_lag6_pe")
    first = fusion[1]
    y, who, rating = np.asarray(first["y"], float), first["who"], np.asarray(first["rating"], float)
    assert np.array_equal(who, who_m) and len(session) == len(y) == len(onset), "not the trials of the seed files"
    members = [(fusion, True, "logistic", "emb_"), (body, True, "logistic", "emb_"),
               (fusion, False, "logistic", "emb_"), (fusion, False, "boosting", "emb_"),
               (jepa, True, "logistic", "emb_pe_"), (flow, True, "logistic", "emb_pe_")]   # flow_sixth_pe
    parts = [refit(runs, emb, kind, xm, True, y, who, rating, key) for runs, emb, kind, key in members]
    proba = variants(np.mean(parts, axis=0), who, session, onset)
    ids, codes = np.unique(who, return_inverse=True)
    draws = np.random.default_rng(0).integers(0, len(ids), (2000, len(ids)))
    res = {"n_trials": int(len(y)), "n_participants": int(len(ids)), "seeds": sorted(fusion), "variants": {}}
    for name, p in proba.items():
        s = _stats(y, p, codes, len(ids))
        res["variants"][name] = {"balanced_accuracy": float(_balanced(s, np.arange(len(ids)))),
                                 "ci": [float(q) for q in np.nanpercentile(_balanced(s, draws), [2.5, 97.5])]}
        if name != "neither":
            res["variants"][name]["minus_neither"] = paired_difference(y, p, proba["neither"], who, 2000, 0)
    Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
