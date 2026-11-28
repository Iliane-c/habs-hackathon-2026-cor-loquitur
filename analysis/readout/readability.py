"""Is the readability of a participant a stable trait? EXPLORATORY, rule written before the run.

The readability of a session is how closely the participant's ratings of arousal follow what the
model reads from the body: the Spearman correlation, across the scored trials of the session, between
the out-of-fold probability of the model and the rating. If a participant's readability on day 1
predicts their readability on day 2, part of the error of the model is a difference between people
(how well they feel and report their body: interoception), not noise.

    python analysis/readout/readability.py --sessions out/confirmation --split analysis/config/split_v1.json
        --fusion out/confirmation/pretrain_seeds_gpu --body out/confirmation/pretrain_seeds_combined_emb
        --out out/confirmation/readability.json [--replication out/exploration_v2/delivered/predictions.csv]

Data. Confirmation: the out-of-fold probabilities of `position` (analysis/representation/stack.py: the combined model
with weighted trials, place and session shift) on seeds 1 to 5; each participant is predicted by a
model that never saw them. Replication: the 63 exploration participants, predicted by the delivered
model (trained on the confirmation; its alignment saw their recordings, never their ratings).
Ruling of 23 November, after the delivered model could not read most of their raw recordings (absent
from data/PREPROCESSED, 95 sessions failed): their predictions come instead from the seed files of the
thirty-fourth test (out/confirmation/lab_fusion, lab_body, seeds 1 to 5), whose encoders never read an
exploration rating. The four members of `position` are fitted on every scored confirmation trial (trial
weights; embedding members per fold encoder, then averaged) and predict the exploration trials; the
replication test is unchanged.

Measure. Per session with at least MIN_TRIALS scored trials and non-constant ratings and probabilities:
the Spearman correlation of probability and rating (unchanged by the session shift). Day 3 is ignored.

Rule, written on 23 November before the run. "Readability is a stable trait" is concluded only if
(1) the Spearman correlation, across participants, of the day 1 and day 2 readability is positive with
a one-sided permutation p < 0.05 (10 000 permutations of the pairing) on the confirmation, (2) it stays
so as a partial correlation controlling for the standard deviation of the ratings, the share of trials
whose heart, skin and breathing are valid (trial_quality) and the number of trials (each the mean of
the two days), and (3) it is positive with p < 0.05 on the exploration participants. Otherwise the null
is reported with the smallest correlation these numbers detect (min_detectable, power 0.8). Negative
control: probabilities shuffled within each session must give no stability. Exploratory, announced as
such: the mean readability against age (Spearman) and gender (difference, bootstrap interval).

The output holds no value of a single participant or session.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats

MIN_TRIALS = 10
ROOT = Path(__file__).resolve().parents[2]
RATE_RANGE = (6.0, 40.0)   # breaths per minute; replaced by respiration.RATE_RANGE when importable


def _split_session(session: str) -> tuple[str, int]:
    pid, day = session.rsplit("_day-", 1)
    return pid, int(day)


def session_readability(p: np.ndarray, rating: np.ndarray, session: np.ndarray) -> pd.DataFrame:
    """One row per valid session (at least MIN_TRIALS trials, ratings and probabilities not constant):
    session, participant, day, rho (Spearman of p and rating), n, rating_sd."""
    p, rating, session = np.asarray(p, float), np.asarray(rating, float), np.asarray(session)
    rows = []
    for s in pd.unique(session):
        m = (session == s) & np.isfinite(p) & np.isfinite(rating)
        if m.sum() < MIN_TRIALS or np.ptp(p[m]) == 0 or np.ptp(rating[m]) == 0:
            continue
        pid, day = _split_session(str(s))
        rows.append({"session": s, "participant": pid, "day": day,
                     "rho": float(stats.spearmanr(p[m], rating[m])[0]), "n": int(m.sum()),
                     "rating_sd": float(np.std(rating[m]))})
    return pd.DataFrame(rows, columns=["session", "participant", "day", "rho", "n", "rating_sd"])


def day_pairs(df: pd.DataFrame, cols: Sequence[str] = ("rho",)) -> pd.DataFrame:
    """One row per participant with a valid session on day 1 and on day 2: <col>_1, <col>_2."""
    d = df[df.day.isin([1, 2])]
    wide = d.pivot_table(index="participant", columns="day", values=list(cols), aggfunc="first")
    wide = wide.dropna()
    wide.columns = [f"{c}_{int(day)}" for c, day in wide.columns]
    return wide[[f"{c}_{k}" for c in cols for k in (1, 2)]]


def _residual_ranks(v: np.ndarray, controls: np.ndarray | None) -> np.ndarray:
    r = stats.rankdata(v)
    if controls is None:
        return r - r.mean()
    c = np.column_stack([np.ones(len(v)), np.apply_along_axis(stats.rankdata, 0, np.asarray(controls, float))])
    return r - c @ np.linalg.lstsq(c, r, rcond=None)[0]


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def stability(a: np.ndarray, b: np.ndarray, controls: np.ndarray | None = None, n_perm: int = 10000,
              n_boot: int = 2000, seed: int = 0) -> dict:
    """Spearman correlation of a and b (partial on the ranks of `controls`, participants x k), one-sided
    p by permutation of b, 95 % interval by bootstrap of the participants."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    ra, rb = _residual_ranks(a, controls), _residual_ranks(b, controls)
    rho = _corr(ra, rb)
    null = np.array([_corr(ra, rng.permutation(rb)) for _ in range(n_perm)])
    p = float((1 + (null >= rho).sum()) / (n_perm + 1))
    boot = []
    for _ in range(n_boot):
        i = rng.integers(0, len(a), len(a))
        ci_c = None if controls is None else np.asarray(controls, float)[i]
        x, y = _residual_ranks(a[i], ci_c), _residual_ranks(b[i], ci_c)
        if np.std(x) > 0 and np.std(y) > 0:
            boot.append(_corr(x, y))
    return {"rho": rho, "p": p, "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "n": int(len(a))}


def min_detectable(n: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest correlation a one-sided test at `alpha` detects with probability `power` (Fisher z)."""
    z = stats.norm.ppf(1 - alpha) + stats.norm.ppf(power)
    return float(np.tanh(z / np.sqrt(n - 3)))


def trial_quality(t: pd.DataFrame) -> np.ndarray:
    """1 where heart (ecg_ok and keep_hr), skin (eda_ok) and breathing (plausible rate before and during
    the video) are valid, else 0."""
    try:
        sys.path.insert(0, str(ROOT / "analysis"))
        import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
        from respiration import RATE_RANGE as rr
    except ImportError:
        rr = RATE_RANGE
    ok = t.ecg_ok.fillna(False).astype(bool) & t.keep_hr.fillna(False).astype(bool) & t.eda_ok.fillna(False).astype(bool)
    ok &= t.resp_rate_pre.between(*rr) & t.resp_rate_video.between(*rr)
    return ok.to_numpy().astype(int)


def quality_of(trials, sessions, folder: Path) -> np.ndarray:
    """trial_quality of every scored trial, in the order of blend.scored_measures."""
    from blend import SCORED
    from fusion import DELIVERED, all_windows
    from respiration import load_peripheral
    t, _, usable = all_windows(trials, sessions)
    scored = usable & t[[*SCORED, *DELIVERED, "y", "arousal_c"]].notna().all(axis=1).to_numpy()
    per = load_peripheral(Path(folder))[["session", "trial_ix", "eda_ok", "resp_rate_pre", "resp_rate_video"]]
    m = t[["session", "trial_ix", "ecg_ok", "keep_hr"]].merge(per, on=["session", "trial_ix"], how="left",
                                                              validate="one_to_one")
    return trial_quality(m)[scored]


def replication_table(pred: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Delivered predictions joined to the ratings: p, rating, session; without trivial answers or ratings."""
    pr = pred[pred.model != "none"].copy()
    lab = labels[["participant_id", "day", "start_marker", "rating_arousal"]].dropna().copy()
    lab["day"] = lab.day.astype(int)
    pr["day"] = pr.day.astype(int)
    m = pr.merge(lab, on=["participant_id", "day", "start_marker"], how="inner", validate="one_to_one")
    return pd.DataFrame({"p": m.p_high_arousal.to_numpy(float), "rating": m.rating_arousal.to_numpy(float),
                         "session": (m.participant_id + "_day-" + m.day.astype(str)).to_numpy()})


def _per_session(values: np.ndarray, session: np.ndarray, valid: pd.DataFrame) -> np.ndarray:
    s = pd.Series(values).groupby(session).mean()
    return valid.session.map(s).to_numpy(float)


def _shuffled(p: np.ndarray, session: np.ndarray, seed: int = 0) -> np.ndarray:
    rng, out = np.random.default_rng(seed), p.copy()
    for s in pd.unique(session):
        i = np.flatnonzero(session == s)
        out[i] = p[rng.permutation(i)]
    return out


def readability_test(p: np.ndarray, rating: np.ndarray, session: np.ndarray,
                     quality: np.ndarray | None = None) -> dict:
    """The main test (and, with `quality`, the controlled one and the negative control) on one set of trials."""
    df = session_readability(p, rating, session)
    out = {"n_sessions": int(len(df))}
    cols = ["rho", "rating_sd", "n"]
    if quality is not None:
        df["quality"] = _per_session(np.asarray(quality, float), session, df)
        cols.append("quality")
    pr = day_pairs(df, cols)
    out["n_pairs"] = int(len(pr))
    out["main"] = stability(pr.rho_1.to_numpy(), pr.rho_2.to_numpy())
    out["min_detectable"] = min_detectable(len(pr))
    if quality is not None:
        ctrl = np.column_stack([(pr[f"{c}_1"] + pr[f"{c}_2"]).to_numpy() / 2 for c in ("rating_sd", "quality", "n")])
        out["controlled"] = stability(pr.rho_1.to_numpy(), pr.rho_2.to_numpy(), ctrl)
        sh = day_pairs(session_readability(_shuffled(p, session), rating, session))
        out["shuffled"] = stability(sh.rho_1.to_numpy(), sh.rho_2.to_numpy())
    out["_mean_by_participant"] = df.groupby("participant").rho.mean()
    return out


def exploratory(mean_rho: pd.Series, participants: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    """Mean readability against age (Spearman) and gender (female minus male, bootstrap interval)."""
    d = participants.drop_duplicates("participant_id").set_index("participant_id").reindex(mean_rho.index)
    d["rho"] = mean_rho
    a = d.dropna(subset=["age", "rho"])
    r, pa = stats.spearmanr(a.age, a.rho)
    gender = d.gender.astype(str).str.lower()
    f, m = d.rho[gender == "female"].dropna().to_numpy(), d.rho[gender == "male"].dropna().to_numpy()
    rng = np.random.default_rng(seed)
    boot = [rng.choice(f, len(f)).mean() - rng.choice(m, len(m)).mean() for _ in range(n_boot)]
    return {"age": {"rho": float(r), "p": float(pa), "n": int(len(a))},
            "gender_female_minus_male": {"difference": float(f.mean() - m.mean()),
                                          "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                                          "n": [int(len(f)), int(len(m))]}}


def member_proba(kind: str, x: np.ndarray, y: np.ndarray, w: np.ndarray, x_new: np.ndarray) -> np.ndarray:
    """Probability of the rows of `x_new` from `kind` of decode.py fitted on every row of x (weights w)."""
    import stack
    return stack.fit_proba(kind, np.vstack([x, x_new]), np.r_[y, np.zeros(len(x_new))],
                           np.arange(len(x)), len(x) + np.arange(len(x_new)), w)


def exploration_proba(fusion: dict, body: dict, hand: np.ndarray, hand_x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Mean of the four members of `position` fitted on the confirmation and applied to the exploration
    trials: logistic on the embeddings of every fold encoder of every seed (fusion, then body), logistic
    and boosting on the measures (with the place)."""
    parts = []
    for runs in (fusion, body):
        ps = []
        for r in runs.values():
            y = np.asarray(r["y"], float)
            for k in range(len(r["emb_fusion_pre"])):
                ps.append(member_proba("logistic", r["emb_fusion_pre"][k].astype(float), y, w,
                                       r["emb_x_fusion_pre"][k].astype(float)))
        parts.append(np.mean(ps, axis=0))
    y = np.asarray(next(iter(fusion.values()))["y"], float)
    for kind in ("logistic", "boosting"):
        parts.append(member_proba(kind, hand, y, w, hand_x))
    return np.mean(parts, axis=0)


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sessions", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--fusion", required=True)
    p.add_argument("--body", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--extra", default=str(ROOT / "out" / "exploration_v2"))
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    p.add_argument("--labels", default=str(ROOT / "data" / "labels_train.csv"))
    p.add_argument("--replication", help="predictions.csv of model/predict.py for the exploration participants")
    p.add_argument("--replication-seeds", help="FUSION,BODY seed folders of the thirty-fourth test (see the docstring)")
    a = p.parse_args(argv)
    sys.path.insert(0, str(ROOT / "analysis"))
    import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
    import stack
    trials, sessions, _ = stack.load_sessions(a.sessions, a.extra, a.split, a.participants)
    y, who, hand = stack.scored_measures(trials, sessions)
    fusion, body = stack.load(a.fusion), stack.load(a.body)
    first = next(iter(fusion.values()))
    assert np.array_equal(y, first["y"]) and np.array_equal(who, first["who"]), "not the trials of the seed files"
    session = stack.sessions_of(trials, sessions)
    cache = Path(a.out).with_suffix(".proba.npy")
    if cache.exists():
        prob = np.load(cache)
    else:
        keep = {}
        stack.summarise(fusion, body, hand["measures"], keep=keep, session=session, weigh_trials=True,
                        position=stack.position_of(trials, sessions))
        prob = keep["proba"]["position"]
        np.save(cache, prob)
    rating = np.asarray(first["rating"], float)
    assert len(prob) == len(rating) == len(session)
    res = readability_test(prob, rating, session, quality_of(trials, sessions, Path(a.sessions) / "sessions"))
    mean_rho = res.pop("_mean_by_participant")
    results = {"exploratory": True, "confirmation": res,
               "age_gender": exploratory(mean_rho, pd.read_csv(a.participants))}
    if a.replication_seeds:
        import negatives
        fx, bx = (stack.load(f) for f in a.replication_seeds.split(","))
        tx, sx = negatives.labelled_extra(a.extra, a.split, a.participants)
        y_x, who_x, hand_x = stack.scored_measures(tx, sx)
        r0 = next(iter(fx.values()))
        assert np.array_equal(r0["x_y"], y_x) and np.array_equal(r0["x_who"], who_x), "not the exploration trials"
        assert np.array_equal(r0["y"], y) and np.array_equal(r0["who"], who), "not the confirmation trials"
        w = stack.trial_weights(rating, who, np.arange(len(y)))
        xm = np.column_stack([hand["measures"], stack.position_of(trials, sessions)])
        xm_x = np.column_stack([hand_x["measures"], stack.position_of(tx, sx)])
        px = exploration_proba(fx, bx, xm, xm_x, w)
        r = readability_test(px, np.asarray(r0["x_rating"], float), stack.sessions_of(tx, sx))
        r.pop("_mean_by_participant")
        results["replication"] = r
    elif a.replication:
        rep_t = replication_table(pd.read_csv(a.replication), pd.read_csv(a.labels))
        r = readability_test(rep_t.p.to_numpy(), rep_t.rating.to_numpy(), rep_t.session.to_numpy())
        r.pop("_mean_by_participant")
        results["replication"] = r
    c = res
    passes = (c["main"]["rho"] > 0 and c["main"]["p"] < 0.05 and c["controlled"]["p"] < 0.05
              and "replication" in results and results["replication"]["main"]["rho"] > 0
              and results["replication"]["main"]["p"] < 0.05)
    results["rule"] = {"text": "stable trait only if day 1 / day 2 Spearman > 0 with p < 0.05 on the confirmation, "
                               "still with the controls, and on the exploration participants",
                       "passes": bool(passes)}
    import confirm
    bad = [k for k, v in pd.json_normalize(results, sep=".").iloc[0].items()
           if isinstance(v, float) and not np.isfinite(v)]
    if bad:
        print("not finite:", bad)
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print("wrote", a.out)
    for k in ("main", "controlled", "shuffled"):
        print(k, res["n_pairs"], round(res[k]["rho"], 3), round(res[k]["p"], 4), [round(v, 3) for v in res[k]["ci"]])
    if "replication" in results:
        r = results["replication"]
        print("replication", r["n_pairs"], round(r["main"]["rho"], 3), round(r["main"]["p"], 4),
              [round(v, 3) for v in r["main"]["ci"]])


if __name__ == "__main__":
    main()
