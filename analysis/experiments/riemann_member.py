"""Test 57: a sixth member reading the EEG covariance between electrodes in tangent space. EXPLORATORY.

    python analysis/experiments/eeg_cov.py          # per-trial covariances first (downloads, resumable)
    python analysis/experiments/riemann_member.py   # writes out/riemann_test/riemann_member.json

Rule written on 28 November 2026, before any covariance was looked at (lead 2 of the local state of the
art, reports/Pistes pour améliorer le modèle.md):
  Input       per trial, the 19 x 19 covariances of the EEG in 4-13 Hz and 13-30 Hz during the video
              (analysis/experiments/eeg_cov.py). Per participant and band, the log-Euclidean mean M of
              the participant's own valid trials (no rating read), then the tangent vector at the
              identity of M^-1/2 C M^-1/2: upper triangle of its matrix logarithm, off-diagonal terms
              times sqrt(2): 190 values per band, 380 per trial. This re-centring removes each person's
              own spatial covariance, which the within-participant z-scoring of channels does not. A
              trial without a valid covariance gets 0 (the participant's mean point).
  Member      `riemann`: the logistic regression of decode.py (standardised, C = 1, balanced classes) on
              the 380 values, trials weighted as in the delivered model, fitted in the groups of every
              seed of the fusion seed files and averaged over the seeds, like `logistic`.
  Candidate   the mean of the six members (the five delivered: fusion, body, jepa read 6 s later,
              logistic and boosting with the place and the muscle; plus `riemann`), then the session
              shift.
  Reference   the five delivered members, then the shift (expected 0.572 / 0.572); same trials, groups.
  Rule        deliver only if candidate minus reference is positive with a 95 % interval excluding zero
              (participants resampled 2000 times) on seeds 1 to 5 AND on seeds 6 to 10.
  Also reported (descriptive): `riemann` alone, and the share of scored trials with a covariance.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out" / "riemann_test"
COV = ROOT / "out" / "eeg_cov"
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401
sys.path.insert(0, str(ROOT))
from blend import scored_measures  # noqa: E402
from fusion import centre_rows, paired_difference  # noqa: E402
from pretrain import load as load_sessions  # noqa: E402
from pretrain_seeds import load_runs as load  # noqa: E402
from stack import _scored, fit_proba, position_of, refit, sessions_of, trial_weights  # noqa: E402
from threshold import shift  # noqa: E402

O = ROOT / "out" / "confirmation"
EMG = ["emg_frontal_video", "emg_central_video", "emg_posterior_video"]
SEEDS = {"seeds_1_5": ("pretrain_seeds_gpu", "pretrain_seeds_combined_emb", "pretrain_seeds_jepa160_lag6"),
         "seeds_6_10": ("pretrain_seeds_gpu_new", "pretrain_seeds_combined_emb_new", "pretrain_seeds_jepa160_lag6_new")}


def _fn(c: np.ndarray, f) -> np.ndarray:
    w, v = np.linalg.eigh(c)
    return (v * f(w)[..., None, :]) @ np.swapaxes(v, -1, -2)


def tangent(covs: np.ndarray, who: np.ndarray) -> np.ndarray:
    """Trials x bands x n x n (NaN where missing) -> trials x (bands * n(n+1)/2), re-centred per participant."""
    n_t, n_b, n, _ = covs.shape
    iu = np.triu_indices(n)
    scale = np.where(iu[0] == iu[1], 1.0, np.sqrt(2))
    out = np.zeros((n_t, n_b, len(iu[0])))
    ok = np.isfinite(covs).all(axis=(1, 2, 3))
    for p in np.unique(who):
        rows = np.flatnonzero((who == p) & ok)
        if len(rows) < 2:
            continue
        for b in range(n_b):
            logs = _fn(covs[rows, b].astype(float), np.log)
            m_isqrt = _fn(_fn(logs.mean(0), np.exp), lambda w: w ** -0.5)
            t = _fn(m_isqrt @ covs[rows, b].astype(float) @ m_isqrt, np.log)
            out[rows, b] = t[:, iu[0], iu[1]] * scale
    return out.reshape(n_t, -1)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    trials, sessions, _ = load_sessions(str(O), str(ROOT / "out" / "exploration_v2"),
                                        str(ROOT / "analysis" / "config" / "split_v1.json"),
                                        str(ROOT / "data" / "participants_train.csv"))
    y, who, hand = scored_measures(trials, sessions)
    t, _, scored = _scored(trials, sessions)
    t = t[scored].reset_index(drop=True)
    covs = np.full((len(t), 2, 19, 19), np.nan)
    for stem, rows in t.groupby("session").groups.items():
        f = COV / f"{stem}.cov.npz"
        if f.exists():
            with np.load(f) as d:
                pos = {m: i for i, m in enumerate(d["marker"])}
                for r in rows:
                    if (i := pos.get(t.marker[r])) is not None:
                        covs[r] = d["cov"][i]
    coverage = float(np.isfinite(covs).all(axis=(1, 2, 3)).mean())
    print(f"trials with a covariance: {coverage:.3f}", flush=True)
    xr = tangent(covs, who)
    emg = np.nan_to_num(centre_rows(t[EMG].to_numpy(float), who))
    xm = np.column_stack([hand["measures"], position_of(trials, sessions), emg])
    session = sessions_of(trials, sessions)
    out, probas = {"rule": __doc__, "coverage": coverage}, {}
    half = np.full(len(y), 0.5)
    for name, (f, b, j) in SEEDS.items():
        fusion, body, jepa = load(O / f), load(O / b), load(O / j)
        rating = np.asarray(next(iter(fusion.values()))["rating"], float)
        five = [refit(runs, True, "logistic", xm, True, y, who, rating) for runs in (fusion, body, jepa)]
        five += [refit(fusion, False, kind, xm, True, y, who, rating) for kind in ("logistic", "boosting")]
        riemann = refit(fusion, False, "logistic", xr, True, y, who, rating)
        got = {"reference": shift(np.mean(five, axis=0), session),
               "candidate": shift(np.mean([*five, riemann], axis=0), session)}
        d = paired_difference(y, got["candidate"], got["reference"], who, 2000, 0)
        out[name] = {k: 0.5 + paired_difference(y, p, half, who, 200, 0)["difference"] for k, p in got.items()}
        out[name]["riemann_alone"] = 0.5 + paired_difference(y, riemann, half, who, 200, 0)["difference"]
        out[name]["candidate_minus_reference"] = d
        out[name]["passes"] = bool(d["difference"] > 0 and d["ci"][0] > 0)
        probas[name] = got
        print(name, json.dumps(out[name]), flush=True)
    out["delivered_by_rule"] = out["seeds_1_5"]["passes"] and out["seeds_6_10"]["passes"]
    np.savez(OUT / "riemann_proba.npz", y=y, who=who,
             **{f"{s}_{k}": v for s, g in probas.items() for k, v in g.items()})
    (OUT / "riemann_member.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("delivered by rule:", out["delivered_by_rule"])


if __name__ == "__main__":
    main()
