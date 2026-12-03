"""How much could a person holding two IDs flatter the score? An upper bound. EXPLORATORY.

    python analysis/readout/duplicate_bound.py --out out/confirmation/duplicate_bound.json      # seeds 1-5

Question. The organisers warn that some people may have taken part in two cohorts under two IDs. Such a
person can sit in a test group while their other ID trains the model, which is a leak. Their number cannot
be counted (demographics are withheld in three cohorts), but the largest gain one duplicate can bring can
be measured: give the model the test person's own other recording day, the most faithful duplicate there
is (same cohort, same protocol, days apart), and compare with giving it another test person's day.

Design (rule written on 2 December 2026, before the first run). The delivered model (six members, the
cross-validation of analysis/representation/stack.py, `flow_sixth_pe`, seeds 1 to 5, same groups, same
trials, same trial weights, the session shift) is refitted for each test group k as follows. The test
participants of k with at least two sessions among the scored trials are split at random into two halves
(seeded). Each person's sessions are split into their first session and the others. For each half h and
each direction (predict the first session with the others added, or the others with the first added):
  self   training = the other groups + the added sessions of the people of h; predicts h
  other  training = the other groups + the added sessions of the people of the other half; predicts h
The two arms add data from the same number of people (two halves of one group), so they differ only in
whether the added person is the one predicted. Scored on the trials of people with two sessions.

Rule. self minus other (paired difference of balanced accuracy, participants resampled 2000 times) is the
gain one perfect duplicate brings to its own score. The leak is called negligible if the upper end of its
95 % interval is below 0.01: even if every test person had a duplicate in training, the score would be
flattered by less than one point. A cross-cohort duplicate is recorded at another time, under another
cohort's conditions, so it should help less than one's own other day: the bound is generous.

Only aggregate values are written.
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
from stack import MODEL, _scored, fit_proba, position_of, sessions_of, trial_weights  # noqa: E402
from threshold import shift  # noqa: E402

O = ROOT / "out" / "confirmation"
SPLIT = ROOT / "analysis" / "config" / "split_v1.json"
EMG = ["emg_frontal_video", "emg_central_video", "emg_posterior_video"]   # as in delivered_figures.py
BOUND = 0.01


def halves_and_parts(who: np.ndarray, session: np.ndarray, test: np.ndarray, rng: np.random.Generator):
    """For the test rows: the eligible people split in two halves, and each row's part (0: the person's
    first session, 1: the others). Rows of people with one session get part -1."""
    part = np.full(len(who), -1)
    eligible = []
    for p in np.unique(who[test]):
        rows = np.flatnonzero(test & (who == p))
        names = sorted(set(session[rows]))
        if len(names) < 2:
            continue
        eligible.append(p)
        part[rows] = np.where(session[rows] == names[0], 0, 1)
    eligible = np.array(eligible)
    rng.shuffle(eligible)
    return eligible[: len(eligible) // 2], eligible[len(eligible) // 2:], part


def predict(members, y, who, rating, session, seed_rng: int = 0) -> tuple[dict, np.ndarray]:
    """Out-of-group probability of the delivered model in the arms `self` and `other` (NaN off the scored rows)."""
    out = {arm: [] for arm in ("self", "other")}
    for runs, emb, kind, xm, key in members:
        per_seed = {arm: [] for arm in out}
        for s, r in sorted(runs.items()):
            fold = r["fold"].astype(int)
            p = {arm: np.full(len(y), np.nan) for arm in out}
            for k in np.unique(fold):
                test = fold == k
                rng = np.random.default_rng([seed_rng, s, k])          # the same halves for every member
                h1, h2, part = halves_and_parts(who, session, test, rng)
                x = r[key + MODEL][k].astype(float) if emb else xm
                for mine, theirs in ((h1, h2), (h2, h1)):
                    for target in (0, 1):
                        rows = np.flatnonzero(np.isin(who, mine) & (part == target))
                        for arm, added in (("self", mine), ("other", theirs)):
                            extra = np.flatnonzero(np.isin(who, added) & (part == 1 - target))
                            train = np.concatenate([np.flatnonzero(~test), extra])
                            p[arm][rows] = fit_proba(kind, x, y, train, rows,
                                                     trial_weights(rating, who, train))
            for arm in out:
                per_seed[arm].append(p[arm])
        for arm in out:
            out[arm].append(np.mean(per_seed[arm], axis=0))
    scored = np.isfinite(out["self"][0])
    proba = {arm: np.full(len(y), np.nan) for arm in out}
    for arm in out:
        proba[arm][scored] = shift(np.mean(out[arm], axis=0)[scored], session[scored])
    return proba, scored


def main(argv: Sequence[str] | None = None) -> None:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--out", default=str(O / "duplicate_bound.json"))
    args = a.parse_args(argv)
    trials, sessions, _ = load_sessions(str(O), str(ROOT / "out" / "exploration_v2"), str(SPLIT),
                                        str(ROOT / "data" / "participants_train.csv"))
    _, who_m, hand = scored_measures(trials, sessions)
    t, _, scored_rows = _scored(trials, sessions)
    emg = np.nan_to_num(centre_rows(t[EMG].to_numpy(float)[scored_rows], who_m))
    xm = np.column_stack([hand["measures"], emg, position_of(trials, sessions)])
    session = sessions_of(trials, sessions)
    fusion, body = load(O / "pretrain_seeds_gpu"), load(O / "pretrain_seeds_combined_emb")
    jepa, flow = load(O / "pretrain_seeds_jepa160_lag6_pe"), load(O / "pretrain_seeds_flowcon160_lag6_pe")
    first = fusion[1]
    y, who, rating = np.asarray(first["y"], float), first["who"], np.asarray(first["rating"], float)
    assert np.array_equal(who, who_m) and len(session) == len(y), "not the trials of the seed files"
    for runs in (body, jepa, flow):
        for k in fusion:
            assert np.array_equal(runs[k]["fold"], fusion[k]["fold"]), "not the same groups"
    # the members of `flow_sixth_pe` in stack.summarise
    members = [(fusion, True, "logistic", xm, "emb_"), (body, True, "logistic", xm, "emb_"),
               (fusion, False, "logistic", xm, "emb_"), (fusion, False, "boosting", xm, "emb_"),
               (jepa, True, "logistic", xm, "emb_pe_"), (flow, True, "logistic", xm, "emb_pe_")]
    proba, scored = predict(members, y, who, rating, session)
    ys, ws = y[scored], who[scored]
    ids, codes = np.unique(ws, return_inverse=True)
    draws = np.random.default_rng(0).integers(0, len(ids), (2000, len(ids)))
    res = {"n_trials": int(scored.sum()), "n_participants": int(len(ids)), "seeds": sorted(fusion), "arms": {}}
    for arm, p in proba.items():
        st = _stats(ys, p[scored], codes, len(ids))
        res["arms"][arm] = {"balanced_accuracy": float(_balanced(st, np.arange(len(ids)))),
                            "ci": [float(q) for q in np.nanpercentile(_balanced(st, draws), [2.5, 97.5])]}
    d = paired_difference(ys, proba["self"][scored], proba["other"][scored], ws, 2000, 0)
    res["self_minus_other"] = d
    res["rule"] = {"text": f"the leak of one duplicate is negligible if the upper end of the interval of "
                           f"self minus other is below {BOUND}", "negligible": bool(d["ci"][1] < BOUND)}
    Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
