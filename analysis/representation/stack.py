"""The score of the delivered model on participants never seen, and of each of its members. EXPLORATORY.

    python analysis/representation/stack.py --sessions out/confirmation --split analysis/config/split_v1.json \
        --fusion out/confirmation/pretrain_seeds_gpu --body out/confirmation/pretrain_seeds_combined_emb \
        --session-shift --trial-weights --position --jepa out/confirmation/pretrain_seeds_jepa160 \
        --out out/reproduce/score.json
    # the same with the seed files *_new for seeds 6 to 10 (analysis/reproduce/model_findings.py runs both)
    # test 58: --jepa out/confirmation/pretrain_seeds_jepa160_lag6 --flow out/confirmation/pretrain_seeds_flow160_lag6
    #          --out out/confirmation/flow.json (flow in place of jepa, and flow as a sixth member)
    # test 61: --jepa out/confirmation/pretrain_seeds_jepa160_lag6_pe --flow out/confirmation/pretrain_seeds_flowcon160_lag6_pe
    #          --peak-end --out out/confirmation/peak_end.json (jepa and flow on the peak-end summary)

The cross-validation behind every score of the delivered model (model/MODEL_CARD.md). Each member is
fitted on groups of participants and predicts the others, with the groups of the seed files of
analysis/representation/pretrain_seeds.py, so that no participant is ever in both training and test:
  fusion     mean over the seeds of `fusion_pre`: the alignment of EEG, heart, breathing and skin
  body       the same, heart, breathing and skin read by frozen pre-trained encoders (analysis/representation/body_encoders.py;
             HuBERT-ECG: Coppola et al. 2024, doi:10.1101/2024.11.14.24317328, CC BY-NC 4.0; Mantis:
             Feofanov et al. 2025, arXiv:2502.15637, Apache-2.0)
  logistic   logistic regression on the per-trial measures (`all` of analysis/measures/decode.py, no eye data)
  boosting   gradient boosting on the same measures (scikit-learn defaults, as in decode.py)
  jepa       logistic regression on encoders trained by joint-embedding prediction (analysis/representation/jepa.py)
The inputs are centred within the participant; no rating of a test participant is read.

The models of the output, in the order the delivered model was built (each step met its rule or was
delivered by decision, see model/MODEL_CARD.md):
  reference       (fusion + logistic) / 2: the blend delivered before 19 November
  stack           (fusion + logistic + boosting + body) / 4
  combined        `stack`, each probability shifted by the median of its session, p - median + 0.5
                  (--session-shift; delivered on 19 November, the sixteenth test)
  trial_weighted  the four members refitted with each training trial weighted by |rating - median of the
                  participant|, scaled to a mean of 1, then the shift (--trial-weights; `unweighted`: the
                  same refit without weights)
  position        the same with the place of the trial in its session (rank of its onset over the number
                  of trials, centred within the participant) among the measures (--position)
  jepa            the mean of five, with `jepa` (--jepa); `jepa_member` and `fusion_member` are the
                  two members alone, before the shift
  flow_sixth      the mean of six, with `flow` (--flow, the seed files of --flow-contrast): the delivered
                  model since 30 November 2026; `flow_instead` puts `flow` in place of `jepa`
Each candidate is compared with the step before it ("<candidate>_minus_<reference>": paired difference of
balanced accuracy, participants resampled 2000 times), and the rule says whether the difference is positive
with an interval excluding zero on these seeds; a change was delivered by rule only if it was so on seeds
1 to 5 AND on seeds 6 to 10.

Every other change tested against these models (tests 15 to 44), each with its rule, is in
analysis/archive/analysis/stack_variants.py at the git tag archive-2026-11-28; results in docs/RESULTS.md.
The output holds no value of a single participant or session.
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
import confirm  # noqa: E402
import decode  # noqa: E402
from blend import scored_measures  # noqa: E402
from fusion import _stats, paired_difference  # noqa: E402
from pretrain_seeds import load_runs as load  # noqa: E402
from pretrain import load as load_sessions  # noqa: E402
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


def trial_weights(rating: np.ndarray, who: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """|rating - median of the participant| for `rows`, scaled to a mean of 1 (all ones if every weight is 0)."""
    w = np.zeros(len(rows))
    for p in np.unique(who[rows]):
        m = who[rows] == p
        w[m] = np.abs(rating[rows][m] - np.median(rating[rows][m]))
    return w / w.mean() if w.mean() > 0 else np.ones(len(rows))


def fit_proba(kind: str, x: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray,
              weight: np.ndarray | None = None) -> np.ndarray:
    """Probability of the test rows from `kind` of decode.py fitted on the train rows, optionally weighted."""
    if len(np.unique(y[train])) < 2 or np.ptp(x[train], axis=0).max() == 0:
        return np.full(len(test), 0.5)
    model = decode._model(kind)
    key = "logisticregression__sample_weight" if kind == "logistic" else "sample_weight"
    model.fit(x[train], y[train], **({key: weight} if weight is not None else {}))
    return model.predict_proba(x[test])[:, 1]


def refit(runs: dict[int, dict], emb: bool, kind: str, xm: np.ndarray, weighted: bool,
          y: np.ndarray, who: np.ndarray, rating: np.ndarray, key: str = "emb_") -> np.ndarray:
    """One member refitted in the groups of every seed of `runs`, averaged over the seeds: on the seed's
    embeddings of each group (emb; `key` "emb_pe_": the peak-end ones) or on the measures `xm`, with the
    trial weights if `weighted`."""
    ps = []
    for r in runs.values():
        p, fold = np.full(len(y), np.nan), r["fold"].astype(int)
        for k in np.unique(fold):
            train, test = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            xk = r[key + MODEL][k].astype(float) if emb else xm
            w = trial_weights(rating, who, train) if weighted else None
            p[test] = fit_proba(kind, xk, y, train, test, w)
        ps.append(p)
    return np.mean(ps, axis=0)


def summarise(fusion: dict[int, dict], body: dict[int, dict], x: np.ndarray, n_boot: int = 2000,
              seed: int = 0, session: np.ndarray | None = None, weigh_trials: bool = False,
              position: np.ndarray | None = None, jepa: dict | None = None, keep: dict | None = None,
              flow: dict | None = None, peak_end: bool = False) -> dict:
    """The members, the steps of the delivered model and their comparison (see the module docstring).
    `keep`, if given, receives the probabilities of every model with y and who. `flow` (with `jepa`) adds
    `flow_instead` (the five with flow in place of jepa) and `flow_sixth` (the five and flow). `peak_end`
    (with `flow`) adds `flow_sixth_pe`: `flow_sixth` with jepa and flow on their peak-end inputs (test 61),
    and those two members alone before the shift (`jepa_pe_member`, `flow_pe_member`)."""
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
    if jepa is not None:
        assert weigh_trials and position is not None, "the fifth member joins `position`"
    assert flow is None or jepa is not None, "flow is compared with jepa"
    if weigh_trials:
        assert session is not None, "the trial weights are compared after the session shift"
        rating = np.asarray(first["rating"], float)
        if jepa is not None:
            xm = np.column_stack([x, position])
            cases = (("position", True, xm), ("jepa", True, xm))
            if flow is not None:
                cases += (("flow_instead", True, xm), ("flow_sixth", True, xm))
                if peak_end:
                    cases += (("flow_sixth_pe", True, xm),)
            for runs in (jepa, *([flow] if flow is not None else [])):
                for k in fusion:
                    assert k in runs and np.array_equal(runs[k]["fold"], fusion[k]["fold"]), "not the groups of --fusion"
                    assert np.array_equal(runs[k]["y"], first["y"]) and np.array_equal(runs[k]["who"], who), "not the same trials"
        elif position is not None:
            cases = (("trial_weighted", True, x), ("position", True, np.column_stack([x, position])))
        else:
            cases = (("unweighted", False, x), ("trial_weighted", True, x))
        for name, weighted, xm in cases:
            members = [(fusion, True, "logistic", "emb_"), (body, True, "logistic", "emb_"),
                       (fusion, False, "logistic", "emb_"), (fusion, False, "boosting", "emb_")]
            if name in ("jepa", "flow_sixth"):
                members.append((jepa, True, "logistic", "emb_"))
            if name in ("flow_instead", "flow_sixth"):
                members.append((flow, True, "logistic", "emb_"))
            if name == "flow_sixth_pe":
                members += [(jepa, True, "logistic", "emb_pe_"), (flow, True, "logistic", "emb_pe_")]
            parts = [refit(runs, emb, kind, xm, weighted, y, who, rating, key) for runs, emb, kind, key in members]
            if name == "jepa":
                proba["jepa_member"], proba["fusion_member"] = parts[4], parts[0]
                if keep is not None:      # the five members before the shift (analysis/experiments/members_loo.py, git tag archive-2026-11-28)
                    keep["parts"] = dict(zip(("fusion", "body", "logistic", "boosting", "jepa"), parts))
            if name == "flow_sixth_pe":
                proba["jepa_pe_member"], proba["flow_pe_member"] = parts[4], parts[5]
            proba[name] = shift(np.mean(parts, axis=0), session)
    ids, codes = np.unique(who, return_inverse=True)
    draws = np.random.default_rng(seed).integers(0, len(ids), (n_boot, len(ids)))
    models = {}
    for name, p in proba.items():
        s = _stats(y, p, codes, len(ids))
        models[name] = {"balanced_accuracy": float(_balanced(s, np.arange(len(ids)))),
                        "ci": [float(q) for q in np.nanpercentile(_balanced(s, draws), [2.5, 97.5])]}
    four = ("fusion", "logistic", "boosting", "body")
    cand, ref = (("jepa", "position") if jepa is not None else ("position", "trial_weighted") if position is not None
                 else ("trial_weighted", "unweighted") if weigh_trials else ("combined", "reference")
                 if session is not None else ("stack", "reference"))
    if keep is not None:
        keep.update(proba=proba, y=y, who=who)
    d = paired_difference(y, proba[cand], proba[ref], who, n_boot, seed)
    return {"seeds": sorted(fusion), "n_trials": int(len(y)), "n_participants": int(len(ids)), "models": models,
            "correlations": {f"{a}_{b}": float(np.corrcoef(proba[a], proba[b])[0, 1])
                             for i, a in enumerate(four) for b in four[i + 1:]},
            "candidate": cand, f"{cand}_minus_{ref}": d,
            "rule": {"text": f"deliver the {cand} only if {cand} minus {ref} is positive and its interval "
                             "excludes zero, on seeds 1 to 5 and again on seeds 6 to 10",
                     "passes_on_these_seeds": bool(d["ci"][0] > 0)}}


def _scored(trials, sessions):
    """The trial table, its windows and the scored rows (the order of blend.scored_measures)."""
    from blend import SCORED
    from fusion import DELIVERED, all_windows
    t, win, usable = all_windows(trials, sessions)
    return t, win, usable & t[[*SCORED, *DELIVERED, "y", "arousal_c"]].notna().all(axis=1).to_numpy()


def sessions_of(trials, sessions) -> np.ndarray:
    """The session of every scored trial, in the order of blend.scored_measures."""
    t, _, scored = _scored(trials, sessions)
    return t.session.to_numpy()[scored]


def place(onset: np.ndarray, session: np.ndarray) -> np.ndarray:
    """Rank of each onset in its session divided by the number of trials minus one (0 first, 1 last)."""
    import pandas as pd
    r = pd.Series(onset).groupby(pd.Series(session)).rank(method="first").to_numpy() - 1
    n = pd.Series(onset).groupby(pd.Series(session)).transform("size").to_numpy()
    return np.where(n > 1, r / np.maximum(n - 1, 1), 0.5)


def position_of(trials, sessions) -> np.ndarray:
    """The place of every scored trial in its session (all its trials counted), centred within the participant."""
    from blend import centre_rows
    t, _, scored = _scored(trials, sessions)
    v = place(t.onset.to_numpy(float), t.session.to_numpy())[:, None]
    return centre_rows(np.where(scored[:, None], v, np.nan), t.participant_id.to_numpy())[scored][:, 0]


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sessions", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--fusion", required=True, help="seed files of the fusion member")
    p.add_argument("--body", required=True, help="seed files of the body member (pretrain_seeds.py --embeddings)")
    p.add_argument("--out", required=True)
    p.add_argument("--extra", default=str(ROOT / "out" / "exploration_v2"))
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    p.add_argument("--session-shift", action="store_true", help="each probability shifted by its session's median")
    p.add_argument("--trial-weights", action="store_true", help="trials weighted by |rating - median|")
    p.add_argument("--position", action="store_true", help="with --trial-weights: the place of the trial in its session")
    p.add_argument("--jepa", help="with --position: seed files of pretrain_seeds.py --jepa --embeddings, the fifth member")
    p.add_argument("--flow", help="with --jepa: seed files of pretrain_seeds.py --flow --embeddings, the candidate")
    p.add_argument("--peak-end", action="store_true", help="with --flow (seed files of --peak-end): test 61")
    a = p.parse_args(argv)
    trials, sessions, _ = load_sessions(a.sessions, a.extra, a.split, a.participants)
    y, who, hand = scored_measures(trials, sessions)
    fusion, body = load(a.fusion), load(a.body)
    first = next(iter(fusion.values()))
    assert np.array_equal(y, first["y"]) and np.array_equal(who, first["who"]), "not the trials of the seed files"
    session = sessions_of(trials, sessions) if a.session_shift else None
    position = position_of(trials, sessions) if a.position else None
    results = {"code_version": confirm.code_version(), "status": "complete", "exploratory": True,
               **summarise(fusion, body, hand["measures"], session=session, weigh_trials=a.trial_weights,
                           position=position)}
    if a.jepa:
        import jepa as jepa_module
        stats = [json.loads(f.read_text()) for f in sorted(Path(a.jepa).glob("seed*.collapse.json"))]
        assert len(stats) == len(fusion), "a seed of the JEPA has no collapse statistic"
        if any(s["collapsed"] for s in stats):
            raise SystemExit("the JEPA collapsed (rule of the forty-second test)")
        mine = {}
        got = summarise(fusion, body, hand["measures"], keep=mine, session=sessions_of(trials, sessions),
                        weigh_trials=True, position=position_of(trials, sessions), jepa=load(a.jepa))
        d = paired_difference(y, mine["proba"]["jepa"], mine["proba"]["position"], who, 2000, 0)
        alone = paired_difference(y, mine["proba"]["jepa_member"], mine["proba"]["fusion_member"], who, 2000, 0)
        results = {**results, "candidate": "jepa", "jepa_models": got["models"], "jepa_minus_position": d,
                   "jepa_alone_minus_fusion_alone": alone,
                   "min_spread": min(v for s in stats for f in s["spread_per_fold"] for v in f.values()),
                   "collapse_level": jepa_module.COLLAPSE_LEVEL,
                   "rule": {"text": "deliver jepa only if jepa minus position is positive and its interval "
                                    "excludes zero, on seeds 1 to 5 and again on seeds 6 to 10",
                            "passes_on_these_seeds": bool(d["ci"][0] > 0)}}
    if a.flow:
        assert a.jepa, "--flow is compared with --jepa"
        import flow as flow_module
        stats = [json.loads(f.read_text()) for f in sorted(Path(a.flow).glob("seed*.collapse.json"))]
        assert len(stats) == len(fusion), "a seed of the flow member has no collapse statistic"
        if any(s["collapsed"] for s in stats):
            raise SystemExit("the flow member collapsed")
        mine = {}
        got = summarise(fusion, body, hand["measures"], keep=mine, session=sessions_of(trials, sessions),
                        weigh_trials=True, position=position_of(trials, sessions), jepa=load(a.jepa), flow=load(a.flow),
                        peak_end=a.peak_end)
        diffs = {c: paired_difference(y, mine["proba"][c], mine["proba"]["jepa"], who, 2000, 0)
                 for c in ("flow_instead", "flow_sixth")}
        results = {**results, "candidate": "flow", "flow_models": got["models"],
                   **{f"{c}_minus_jepa": d for c, d in diffs.items()},
                   "min_spread": min(v for s in stats for f in s["spread_per_fold"] for v in f.values()),
                   "collapse_level": flow_module.COLLAPSE_LEVEL,
                   "rule": {"text": "deliver flow only if the candidate minus jepa is positive and its interval "
                                    "excludes zero on seeds 1 to 5, and positive on seeds 6 to 10",
                            "passes_on_these_seeds": {c: bool(d["ci"][0] > 0) for c, d in diffs.items()}}}
        if a.peak_end:
            d = paired_difference(y, mine["proba"]["flow_sixth_pe"], mine["proba"]["flow_sixth"], who, 2000, 0)
            results = {**results, "candidate": "flow_sixth_pe", "flow_sixth_pe_minus_flow_sixth": d,
                       "rule": {"text": "keep the peak-end summary in jepa and flow only if flow_sixth_pe minus "
                                        "flow_sixth is positive and its interval excludes zero on seeds 1 to 5, "
                                        "and positive on seeds 6 to 10",
                                "passes_on_these_seeds": bool(d["ci"][0] > 0)}}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
