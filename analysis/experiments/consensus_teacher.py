"""Test 56: soft targets from the video consensus, at training time only. EXPLORATORY.

    python analysis/experiments/consensus_teacher.py      # writes out/consensus_test/consensus_teacher.json

Rule written on 28 November 2026, before any computation (lead 1 of reports/Pistes pour améliorer le
modèle.md, the local state of the art):
  Consensus   for a training trial of person p on video v: the mean, over the OTHER training participants
              of the same group split who rated v, of their rating minus their own median rating (only
              training participants of that group: no rating of a test participant is ever read). The
              video is used to build the training target only; it is never an input, and the test trials
              are predicted from the body alone, as before.
  Soft target q = 0.5 * y + 0.5 * sigmoid(consensus / T), T = standard deviation of the consensus over the
              training trials of the group; q = y when no other participant rated v. Fixed in advance,
              not tuned. Fitted as a cross-entropy on soft targets: every training trial enters twice,
              as class 1 with weight w * q and as class 0 with weight w * (1 - q), w the delivered trial
              weight |rating - person's median| (scaled to a mean of 1).
  Candidate   the delivered model (five members: fusion, body, jepa read 6 s later, logistic and boosting
              on the measures with the place in the session and the muscle seen in the EEG; session
              shift; fusion C at 1) with every one of the five heads fitted on these soft targets.
  Reference   the same five heads on the hard targets (expected 0.572 / 0.572), same trials, same groups.
  Rule        deliver only if candidate minus reference is positive with a 95 % interval excluding zero
              (participants resampled 2000 times) on seeds 1 to 5 AND on seeds 6 to 10.
  Then, whatever the verdict (descriptive): the slopes of the difference on the clip's part and on the
              person's part of the rating, as for tests 54 and 55. Written in advance: a gain would come
              from the clip's part; since the held-out participants watch the same videos, part of it
              may be the body recognising the clip, which the article must say.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out" / "consensus_test"
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401
sys.path.insert(0, str(ROOT))
import decode  # noqa: E402
from blend import scored_measures  # noqa: E402
from fusion import centre_rows, paired_difference  # noqa: E402
from pretrain import load as load_sessions  # noqa: E402
from pretrain_seeds import load_runs as load  # noqa: E402
from stack import MODEL, _scored, position_of, sessions_of, trial_weights  # noqa: E402
from threshold import shift  # noqa: E402

O = ROOT / "out" / "confirmation"
EMG = ["emg_frontal_video", "emg_central_video", "emg_posterior_video"]
LAMBDA = 0.5
SEEDS = {"seeds_1_5": ("pretrain_seeds_gpu", "pretrain_seeds_combined_emb", "pretrain_seeds_jepa160_lag6"),
         "seeds_6_10": ("pretrain_seeds_gpu_new", "pretrain_seeds_combined_emb_new", "pretrain_seeds_jepa160_lag6_new")}


def consensus(rating: np.ndarray, who: np.ndarray, video: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """For each row of `rows`: mean of (rating - own median) over the other people of `rows` on its video;
    NaN when nobody else rated it."""
    d = pd.DataFrame({"r": rating[rows], "p": who[rows], "v": video[rows]})
    d["c"] = d.r - d.groupby("p").r.transform("median")
    s_v, n_v = d.groupby("v").c.transform("sum"), d.groupby("v").c.transform("size")
    s_pv, n_pv = d.groupby(["p", "v"]).c.transform("sum"), d.groupby(["p", "v"]).c.transform("size")
    n = n_v - n_pv
    return np.where(n > 0, (s_v - s_pv) / np.maximum(n, 1), np.nan)


def soft_target(y, rating, who, video, train) -> np.ndarray:
    c = consensus(rating, who, video, train)
    t = np.nanstd(c)
    teacher = 1 / (1 + np.exp(-c / t))
    return np.where(np.isnan(c), y[train], LAMBDA * y[train] + (1 - LAMBDA) * np.nan_to_num(teacher))


def fit_proba(kind, x, y, train, test, w, q=None) -> np.ndarray:
    """`kind` of decode.py on the train rows, weighted; with q, on soft targets (each row twice)."""
    model = decode._model(kind)
    key = "logisticregression__sample_weight" if kind == "logistic" else "sample_weight"
    if q is None:
        model.fit(x[train], y[train], **{key: w})
    else:
        xx = np.vstack([x[train], x[train]])
        yy = np.r_[np.ones(len(train)), np.zeros(len(train))]
        model.fit(xx, yy, **{key: np.r_[w * q, w * (1 - q)]})
    return model.predict_proba(x[test])[:, 1]


def member(runs, kind, xm, y, who, rating, video, soft: bool) -> np.ndarray:
    """One member in the groups of every seed of `runs`, averaged over the seeds: on the seed's embeddings
    of each group (xm None) or on the measures xm."""
    ps = []
    for r in runs.values():
        p, fold = np.full(len(y), np.nan), r["fold"].astype(int)
        for k in np.unique(fold):
            train, test = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            x = r["emb_" + MODEL][k].astype(float) if xm is None else xm
            w = trial_weights(rating, who, train)
            q = soft_target(y, rating, who, video, train) if soft else None
            p[test] = fit_proba(kind, x, y, train, test, w, q)
        ps.append(p)
    return np.mean(ps, axis=0)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    trials, sessions, _ = load_sessions(str(O), str(ROOT / "out" / "exploration_v2"),
                                        str(ROOT / "analysis" / "config" / "split_v1.json"),
                                        str(ROOT / "data" / "participants_train.csv"))
    y, who, hand = scored_measures(trials, sessions)
    t, _, scored = _scored(trials, sessions)
    video = t.video.to_numpy()[scored]
    emg = np.nan_to_num(centre_rows(t[EMG].to_numpy(float)[scored], who))
    xm = np.column_stack([hand["measures"], position_of(trials, sessions), emg])
    session = sessions_of(trials, sessions)
    out, probas = {"rule": __doc__, "lambda": LAMBDA}, {}
    for name, (f, b, j) in SEEDS.items():
        fusion, body, jepa = load(O / f), load(O / b), load(O / j)
        first = next(iter(fusion.values()))
        assert np.array_equal(first["y"], y) and np.array_equal(first["who"], who)
        rating = np.asarray(first["rating"], float)
        got = {}
        for label, soft in (("reference", False), ("candidate", True)):
            parts = [member(runs, "logistic", None, y, who, rating, video, soft) for runs in (fusion, body, jepa)]
            parts += [member(fusion, kind, xm, y, who, rating, video, soft) for kind in ("logistic", "boosting")]
            got[label] = shift(np.mean(parts, axis=0), session)
            print(name, label, "done", flush=True)
        d = paired_difference(y, got["candidate"], got["reference"], who, 2000, 0)
        half = np.full(len(y), 0.5)
        out[name] = {k: 0.5 + paired_difference(y, p, half, who, 200, 0)["difference"] for k, p in got.items()}
        out[name]["candidate_minus_reference"] = d
        out[name]["passes"] = bool(d["difference"] > 0 and d["ci"][0] > 0)
        probas[name] = got
        print(name, json.dumps(out[name]), flush=True)
    out["delivered_by_rule"] = out["seeds_1_5"]["passes"] and out["seeds_6_10"]["passes"]
    np.savez(OUT / "consensus_proba.npz", y=y, who=who,
             **{f"{s}_{k}": v for s, g in probas.items() for k, v in g.items()})
    (OUT / "consensus_teacher.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("delivered by rule:", out["delivered_by_rule"])


if __name__ == "__main__":
    main()
