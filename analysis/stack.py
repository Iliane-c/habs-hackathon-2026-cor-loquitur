"""Does a mean of models of other kinds beat the delivered blend? EXPLORATORY.

    python analysis/stack.py --sessions out/confirmation --split config/split_v1.json
        --fusion out/confirmation/pretrain_seeds_gpu --body out/confirmation/pretrain_seeds_body
        --out out/confirmation/stack.json
    python analysis/stack.py ... --fusion out/confirmation/pretrain_seeds_gpu_new
        --body out/confirmation/pretrain_seeds_body_new --out out/confirmation/stack_new.json

Run after the one-shot confirmatory analysis: every number here is exploratory. Written on 19
November, before any run of it. The mean of the delivered alignment and of the regression on the
measures gained (analysis/blend.py): models of other kinds make other errors. Here two more kinds join:
  fusion     mean over the seeds of `fusion_pre` (alignment trained on the graphics card)
  logistic   logistic regression on the per-trial measures (`all` of analysis/decode.py)
  boosting   gradient boosting on the same measures (scikit-learn defaults, as in decode.py)
  body       mean over the seeds of `fusion_pre` whose heart, breathing and skin come from the
             frozen pre-trained encoders (analysis/body_encoders.py: HuBERT-ECG, Mantis)
  reference  (fusion + logistic) / 2: the delivered blend
  stack      (fusion + logistic + boosting + body) / 4: the candidate
Equal weights: no weight is learned, so no inner loop is needed. The regressions are fitted on the
training groups of every seed only, on measures centred within the participant (as blend.py).

Rule, written before the run: the stack is delivered only if `stack` minus `reference` is positive and
its interval excludes zero (participants resampled) on seeds 1 to 5, AND again on the five new seeds
6 to 10 (pretrain_seeds_gpu_new, pretrain_seeds_body_new), run after. It is the fifteenth change
tested on these trials. HuBERT-ECG: Coppola et al. 2024, doi:10.1101/2024.11.14.24317328 (CC BY-NC
4.0); Mantis: Feofanov et al. 2025, arXiv:2502.15637 (Apache-2.0).
Combined candidate (`--session-shift`), written on 19 November after the run above and before its own.
It joins the changes whose gain came back in every run, each acting at another place of the model:
  - the alignment member `body` trained with the pre-trained body (HuBERT-ECG, Mantis, frozen) AND the
    negatives taken from every session of the batch except the same video (pretrain_seeds.py
    --heart-encoder --body-encoder --cross-session: pretrain_seeds_combined, seeds 1 to 5, and
    pretrain_seeds_combined_new, seeds 6 to 10);
  - the stack of four above, with that member in place of `body`;
  - then each probability shifted by the median of its session (p - median + 0.5), as
    analysis/threshold.py does by participant: no rating is used.
Reference: the delivered blend, as above. Rule: the combined candidate is delivered only if
`combined` minus `reference` is positive and its interval excludes zero on seeds 1 to 5 AND on seeds
6 to 10. One test, the sixteenth on these trials; nothing else is tried after it on the same seeds.
The output holds no value of a single participant or session.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT))
import confirm  # noqa: E402
import decode  # noqa: E402
from blend import scored_measures  # noqa: E402
from fusion import _stats, paired_difference  # noqa: E402
from longer import load  # noqa: E402
from negatives import load as load_sessions  # noqa: E402
from pretrain_seeds import _balanced  # noqa: E402
from threshold import shift  # noqa: E402

MODEL = "fusion_pre"


def out_of_fold(x: np.ndarray, y: np.ndarray, fold: np.ndarray, kind: str) -> np.ndarray:
    """Probability of every trial from the model `kind` fitted without its group."""
    p = np.full(len(y), np.nan)
    for k in np.unique(fold):
        train, test = fold != k, fold == k
        p[test] = decode._model(kind).fit(x[train], y[train]).predict_proba(x[test])[:, 1]
    return p


def summarise(fusion: dict[int, dict], body: dict[int, dict], x: np.ndarray, n_boot: int = 2000,
              seed: int = 0, session: np.ndarray | None = None) -> dict:
    """The members, the delivered blend and the stack (see the module docstring)."""
    assert sorted(fusion) == sorted(body), "not the same seeds"
    first = next(iter(fusion.values()))
    y, who = np.asarray(first["y"], float), first["who"]
    for k in fusion:
        for r in (fusion[k], body[k]):
            assert np.array_equal(r["y"], first["y"]) and np.array_equal(r["who"], who), "not the same trials"
            assert "fold" not in r or np.array_equal(r["fold"], fusion[k]["fold"]), "not the same groups"
    proba = {"fusion": np.mean([r[MODEL] for r in fusion.values()], axis=0),
             "body": np.mean([r[MODEL] for r in body.values()], axis=0)}
    for kind in ("logistic", "boosting"):
        proba[kind] = np.mean([out_of_fold(x, y, fusion[k]["fold"].astype(int), kind) for k in fusion], axis=0)
    proba["reference"] = (proba["fusion"] + proba["logistic"]) / 2
    proba["stack"] = (proba["fusion"] + proba["logistic"] + proba["boosting"] + proba["body"]) / 4
    if session is not None:
        proba["combined"] = shift(proba["stack"], session)
    ids, codes = np.unique(who, return_inverse=True)
    draws = np.random.default_rng(seed).integers(0, len(ids), (n_boot, len(ids)))
    models = {}
    for name, p in proba.items():
        s = _stats(y, p, codes, len(ids))
        models[name] = {"balanced_accuracy": float(_balanced(s, np.arange(len(ids)))),
                        "ci": [float(q) for q in np.nanpercentile(_balanced(s, draws), [2.5, 97.5])]}
    members = ("fusion", "logistic", "boosting", "body")
    cand = "combined" if session is not None else "stack"
    d = paired_difference(y, proba[cand], proba["reference"], who, n_boot, seed)
    return {"seeds": sorted(fusion), "n_trials": int(len(y)), "n_participants": int(len(ids)), "models": models,
            "correlations": {f"{a}_{b}": float(np.corrcoef(proba[a], proba[b])[0, 1])
                             for i, a in enumerate(members) for b in members[i + 1:]},
            "candidate": cand, f"{cand}_minus_reference": d,
            "rule": {"text": f"deliver the {cand} only if {cand} minus reference is positive and its interval "
                             "excludes zero, on seeds 1 to 5 and again on seeds 6 to 10",
                     "passes_on_these_seeds": bool(d["ci"][0] > 0)}}


def sessions_of(trials, sessions) -> np.ndarray:
    """The session of every scored trial, in the order of blend.scored_measures."""
    from blend import SETS
    from fusion import DELIVERED, all_windows
    t, _, usable = all_windows(trials, sessions)
    scored = usable & t[[*SETS["measures"], *DELIVERED, "y", "arousal_c"]].notna().all(axis=1).to_numpy()
    return t.session.to_numpy()[scored]


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sessions", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--fusion", required=True)
    p.add_argument("--body", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--extra", default=str(ROOT / "out" / "exploration_v2"))
    p.add_argument("--session-shift", action="store_true", help="the combined candidate (see the docstring)")
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    a = p.parse_args(argv)
    trials, sessions, _ = load_sessions(a.sessions, a.extra, a.split, a.participants)
    y, who, hand = scored_measures(trials, sessions)
    fusion, body = load(a.fusion), load(a.body)
    first = next(iter(fusion.values()))
    assert np.array_equal(y, first["y"]) and np.array_equal(who, first["who"]), "not the trials of the seed files"
    results = {"code_version": confirm.code_version(), "status": "complete", "exploratory": True,
               **summarise(fusion, body, hand["measures"], session=sessions_of(trials, sessions) if a.session_shift else None)}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
