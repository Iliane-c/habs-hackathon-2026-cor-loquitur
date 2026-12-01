"""Test 62: a weighted mean of the six members, the weights chosen without the notes of the predicted people.
EXPLORATORY.

    python analysis/representation/weighted_mean.py    # writes out/weighted_mean/weighted_mean.json

Rule written on 1 December 2026, before the computation (after the cheating bound of out/combination_bound/,
which chose the weights on the predicted people themselves: +0.008 / +0.004):
  Members     the six delivered ones: fusion, body (logistic heads on the embeddings), logistic and boosting
              (measures, place, muscle), jepa and flow (logistic heads on their peak-end embeddings), trials
              weighted as delivered, in the groups of every seed of the fusion seed files.
  Weights     per seed and per group k, nested: each member is refitted on the groups other than k leaving
              out each inner group j in turn, which predicts j; no note of group k is read. On these inner
              predictions of the groups other than k, the weights (grid of step 0.1 on the simplex, 3003
              sets) maximising the pooled balanced accuracy after the session shift are taken, then shrunk
              halfway towards equal weights: w = 0.5 * w_best + 0.5 / 6. Group k is predicted by w applied to
              the members fitted on all groups other than k (as delivered).
  Candidate   the weighted predictions averaged over the seeds, then the session shift.
  Reference   the plain mean of the six, averaged over the seeds, then the shift (the delivered model).
  Rule        deliver only if candidate minus reference is positive with a 95 % interval excluding zero
              (participants resampled 2000 times) on seeds 1 to 5 AND on seeds 6 to 10.
  Also reported (descriptive): the same without the shrinkage, and the mean of the chosen weights.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out" / "weighted_mean"
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401
sys.path.insert(0, str(ROOT))
from blend import scored_measures  # noqa: E402
from fusion import centre_rows, paired_difference  # noqa: E402
from pretrain import load as load_sessions  # noqa: E402
from pretrain_seeds import load_runs as load  # noqa: E402
from stack import MODEL, _scored, fit_proba, position_of, sessions_of, trial_weights  # noqa: E402
from threshold import shift  # noqa: E402

O = ROOT / "out" / "confirmation"
EMG = ["emg_frontal_video", "emg_central_video", "emg_posterior_video"]
NAMES = ("fusion", "body", "logistic", "boosting", "jepa", "flow")
SEEDS = {"seeds_1_5": ("gpu", "combined_emb", "jepa160_lag6_pe", "flowcon160_lag6_pe"),
         "seeds_6_10": ("gpu_new", "combined_emb_new", "jepa160_lag6_pe_new", "flowcon160_lag6_pe_new")}
GRID = np.array([w for w in itertools.product(range(11), repeat=6) if sum(w) == 10]) / 10
SHRINK = 0.5


def pooled(y: np.ndarray, p: np.ndarray) -> float:
    return 0.5 * (((p > .5) & (y == 1)).sum() / (y == 1).sum() + ((p <= .5) & (y == 0)).sum() / (y == 0).sum())


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    trials, sessions, _ = load_sessions(str(O), str(ROOT / "out" / "exploration_v2"),
                                        str(ROOT / "analysis" / "config" / "split_v1.json"),
                                        str(ROOT / "data" / "participants_train.csv"))
    y, who, hand = scored_measures(trials, sessions)
    t, _, scored = _scored(trials, sessions)
    t = t[scored].reset_index(drop=True)
    emg = np.nan_to_num(centre_rows(t[EMG].to_numpy(float), who))
    xm = np.column_stack([hand["measures"], position_of(trials, sessions), emg])
    session = sessions_of(trials, sessions)
    out = {"rule": __doc__}
    for name, files in SEEDS.items():
        fu, bo, je, fl = (load(O / f"pretrain_seeds_{s}") for s in files)
        rating = np.asarray(next(iter(fu.values()))["rating"], float)
        spec = [(bo, "emb_", "logistic"), (None, None, "logistic"), (None, None, "boosting"),
                (je, "emb_pe_", "logistic"), (fl, "emb_pe_", "logistic")]
        plain, shrunk, raw, chosen = [], [], [], []
        for s in fu:
            members = [(fu[s], "emb_", "logistic")] + [(r[s] if r else None, key, kind) for r, key, kind in spec]
            fold = fu[s]["fold"].astype(int)
            for r, _, _ in members:
                assert r is None or np.array_equal(r["fold"], fold), "not the groups of the fusion seed"

            def predict(k: int, train: np.ndarray, test: np.ndarray) -> np.ndarray:
                w = trial_weights(rating, who, train)
                return np.array([fit_proba(kind, r[key + MODEL][k].astype(float) if r is not None else xm,
                                           y, train, test, w) for r, key, kind in members])
            outer = np.full((6, len(y)), np.nan)
            wk = {"shrunk": np.zeros((6, len(y))), "raw": np.zeros((6, len(y)))}
            for k in np.unique(fold):
                test, rest = np.flatnonzero(fold == k), np.flatnonzero(fold != k)
                outer[:, test] = predict(k, rest, test)
                inner = np.full((6, len(rest)), np.nan)
                for j in np.unique(fold[rest]):
                    tj = fold[rest] == j
                    inner[:, tj] = predict(k, rest[~tj], rest[tj])
                score = [pooled(y[rest], shift(g @ inner, session[rest])) for g in GRID]
                best = GRID[int(np.argmax(score))]
                chosen.append(best)
                wk["raw"][:, test] = best[:, None]
                wk["shrunk"][:, test] = (SHRINK * best + (1 - SHRINK) / 6)[:, None]
                print(name, "seed", s, "group", k, dict(zip(NAMES, best.round(1).tolist())), flush=True)
            plain.append(outer.mean(0))
            shrunk.append((wk["shrunk"] * outer).sum(0))
            raw.append((wk["raw"] * outer).sum(0))
        got = {k: shift(np.mean(v, axis=0), session) for k, v in
               (("reference", plain), ("candidate", shrunk), ("unshrunk", raw))}
        half = np.full(len(y), 0.5)
        r = {k: 0.5 + paired_difference(y, p, half, who, 20, 0)["difference"] for k, p in got.items()}
        r["candidate_minus_reference"] = d = paired_difference(y, got["candidate"], got["reference"], who, 2000, 0)
        r["unshrunk_minus_reference"] = paired_difference(y, got["unshrunk"], got["reference"], who, 2000, 0)
        r["mean_chosen_weights"] = dict(zip(NAMES, np.mean(chosen, axis=0).round(3).tolist()))
        r["passes"] = bool(d["difference"] > 0 and d["ci"][0] > 0)
        out[name] = r
        print(name, json.dumps(r), flush=True)
    out["delivered_by_rule"] = out["seeds_1_5"]["passes"] and out["seeds_6_10"]["passes"]
    (OUT / "weighted_mean.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("delivered by rule:", out["delivered_by_rule"])


if __name__ == "__main__":
    main()
