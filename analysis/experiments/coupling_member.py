"""Test 55: the brain-body coupling of each trial, read in the alignment, as an input of the measure members.
EXPLORATORY.

    python analysis/experiments/coupling_member.py      # writes out/coupling_test/coupling_member.json

Rule written on 28 November 2026, before any computation:
  Coupling    the `fusion` alignment learns, for every window, to match the embedding of each signal (EEG,
              heart, breathing, skin; 32 dimensions each) with the normalised sum of the three others
              (analysis/representation/fusion.loo_loss). For each trial, seed and group, four measures:
              the cosine between the embedding of a signal and the sum of the three others, on the stored
              trial embeddings of that group's encoder (`emb_fusion_pre` of the seed files, centred within
              the participant), then centred within the participant like every measure. High = the
              signals of this trial agree as the alignment expects. No rating is read.
  Candidate   the delivered model (five members, trial weights, place in the session, the muscle seen in
              the EEG, session shift; `jepa` read 6 s later; fusion C at 1, as in stack.py) with the four
              coupling measures added to the measures of `logistic` and `boosting`, each group fitted with
              the coupling of its own encoder.
  Reference   the same model without them (0.572 / 0.572 expected), same 10,247 trials, same groups.
  Rule        deliver only if candidate minus reference is positive with a 95 % interval excluding zero
              (participants resampled 2000 times) on seeds 1 to 5 AND on seeds 6 to 10.
  Then, whatever the verdict (descriptive): the slopes of the difference on the clip's part and on the
              person's part of the rating, as for test 54.
  Written in advance: coupling of the exponent and the heart did not read the person's part
              (analysis/hypotheses/coupling_personal.py); a small or null gain is expected.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out" / "coupling_test"
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401
sys.path.insert(0, str(ROOT))
from blend import scored_measures  # noqa: E402
from fusion import centre_rows, paired_difference  # noqa: E402
from pretrain import load as load_sessions  # noqa: E402
from pretrain_seeds import load_runs as load  # noqa: E402
from stack import MODEL, _scored, fit_proba, position_of, refit, sessions_of, trial_weights  # noqa: E402
from threshold import shift  # noqa: E402

O = ROOT / "out" / "confirmation"
EMG = ["emg_frontal_video", "emg_central_video", "emg_posterior_video"]
DIM = 32
SEEDS = {"seeds_1_5": ("pretrain_seeds_gpu", "pretrain_seeds_combined_emb", "pretrain_seeds_jepa160_lag6"),
         "seeds_6_10": ("pretrain_seeds_gpu_new", "pretrain_seeds_combined_emb_new", "pretrain_seeds_jepa160_lag6_new")}


def coupling(emb: np.ndarray, who: np.ndarray) -> np.ndarray:
    """Four cosines (each signal against the sum of the three others), centred within the participant."""
    z = emb.reshape(len(emb), 4, DIM).astype(float)
    total = z.sum(1)
    out = np.empty((len(emb), 4))
    for m in range(4):
        rest = total - z[:, m]
        out[:, m] = (z[:, m] * rest).sum(1) / (np.linalg.norm(z[:, m], axis=1) * np.linalg.norm(rest, axis=1) + 1e-12)
    return np.nan_to_num(centre_rows(out, who))


def measures_member(runs: dict, kind: str, xm: np.ndarray, y, who, rating, extra: bool) -> np.ndarray:
    """`logistic` or `boosting` in the groups of every seed, weighted trials, averaged over the seeds; with
    `extra`, each group's measures get the coupling of that group's encoder."""
    ps = []
    for r in runs.values():
        p, fold = np.full(len(y), np.nan), r["fold"].astype(int)
        for k in np.unique(fold):
            train, test = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            xk = np.column_stack([xm, coupling(r["emb_" + MODEL][k], who)]) if extra else xm
            p[test] = fit_proba(kind, xk, y, train, test, trial_weights(rating, who, train))
        ps.append(p)
    return np.mean(ps, axis=0)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    trials, sessions, _ = load_sessions(str(O), str(ROOT / "out" / "exploration_v2"),
                                        str(ROOT / "analysis" / "config" / "split_v1.json"),
                                        str(ROOT / "data" / "participants_train.csv"))
    y, who, hand = scored_measures(trials, sessions)
    t, _, scored = _scored(trials, sessions)
    emg = np.nan_to_num(centre_rows(t[EMG].to_numpy(float)[scored], who))
    xm = np.column_stack([hand["measures"], position_of(trials, sessions), emg])
    session = sessions_of(trials, sessions)
    out, probas = {"rule": __doc__}, {}
    for name, (f, b, j) in SEEDS.items():
        fusion, body, jepa = load(O / f), load(O / b), load(O / j)
        rating = np.asarray(next(iter(fusion.values()))["rating"], float)
        shared = [refit(runs, True, "logistic", xm, True, y, who, rating) for runs in (fusion, body, jepa)]
        got = {}
        for label, extra in (("reference", False), ("candidate", True)):
            parts = [*shared, *(measures_member(fusion, kind, xm, y, who, rating, extra)
                                for kind in ("logistic", "boosting"))]
            got[label] = shift(np.mean(parts, axis=0), session)
        d = paired_difference(y, got["candidate"], got["reference"], who, 2000, 0)
        half = np.full(len(y), 0.5)
        out[name] = {k: 0.5 + paired_difference(y, p, half, who, 200, 0)["difference"] for k, p in got.items()}
        out[name]["candidate_minus_reference"] = d
        out[name]["passes"] = bool(d["difference"] > 0 and d["ci"][0] > 0)
        probas[name] = got
        print(name, json.dumps(out[name]), flush=True)
    out["delivered_by_rule"] = out["seeds_1_5"]["passes"] and out["seeds_6_10"]["passes"]
    np.savez(OUT / "coupling_proba.npz", y=y, who=who,
             **{f"{s}_{k}": v for s, g in probas.items() for k, v in g.items()})
    (OUT / "coupling_member.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("delivered by rule:", out["delivered_by_rule"])


if __name__ == "__main__":
    main()
