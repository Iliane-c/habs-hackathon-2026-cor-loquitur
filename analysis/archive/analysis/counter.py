"""Exploratory tests of the explanations that compete with H1 and H3 and were not tested yet.

Run after the one-shot confirmatory analysis, on the confirmation set: every number here is
exploratory. The rules below were written before any result was looked at. For most of these
tests the expected answer is "no effect": the intervals matter, not the p-values.

1. Is the EEG-heart link of H3 the cardiac artefact in the EEG? (H2 only protected H1.)
   `h3_cleaned`  H3 on the cleaned sessions, before and after cleaning, on the same trials. The
                 artefact predicts a drop after cleaning. Few participants: compare the estimates.
   `h3_leak`     dose-response with the session's cardiac leak (leak_all, standardised):
                 `interaction` adds dhr_w x leak; the artefact predicts a positive interaction and
                 no link at zero leak (`at_zero_leak`, an extrapolation when no session is near
                 zero); `low` and `high` are H3 in the sessions below and above the median leak;
                 `covariate` is H3 with the leak as a plain covariate.
2. `shape`: is H1 a plain within-person slope?
   `quadratic`   adds the squared person-centred arousal: are extreme ratings carrying the link?
   `extremity`   adds the distance of valence from neutral (NEUTRAL), within and between persons:
                 is it the intensity of valence rather than arousal?
   `negative`    adds arousal_w x (video with a mean valence below the median video): is the link
                 there for pleasant and unpleasant videos alike?
3. `stability`, for H1 and H3: does the link rest on a few persons or one subgroup?
   `leave_one_out`  the within-person slope (participant, video and covariate fixed effects, the
                    estimator of the cross-pair null) refitted without each participant in turn;
   `share_positive` share of participants whose own slope has the sign of the pooled one;
   `cohort`         one slope per cohort and a joint Wald test that the slopes are equal;
   `day`            interaction of the effect with the sessions after the first day.

    python analysis/archive/analysis/counter.py --sessions out/confirmation --split analysis/config/split_v1.json
        --out out/confirmation/counter.json
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import patsy
from scipy.stats import binomtest, chi2, norm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "analysis"))
import confirm  # noqa: E402
from confirm import COVARIATES, add_centred, fit_h3, load_trials  # noqa: E402

VIDEO = "exp_0_all_video"
NEUTRAL = 5.0                       # midpoint of the 1-9 rating scales
H1_TERMS = ("arousal_w", "arousal_b", "valence_w", "valence_b")
H3_TERMS = ("dhr_w", "dhr_b")


def _combo(res, weights: dict) -> dict:
    """A linear combination of fixed effects with its normal 95 % interval and p-value."""
    names, w = list(weights), np.array(list(weights.values()), float)
    b = float(res.fe_params[names].to_numpy() @ w)
    se = float(np.sqrt(w @ res.cov_params().loc[names, names].to_numpy() @ w))
    return {"beta": b, "ci": (b - confirm.Z * se, b + confirm.Z * se), "p": float(2 * norm.sf(abs(b / se)))}


def _model(data: pd.DataFrame, terms: Sequence[str], report: Sequence[str], slope: str, label: str,
           covariates: Sequence[str] = COVARIATES) -> dict:
    """Mixed model VIDEO ~ terms + C(video) + covariates; the reported terms and the fit itself."""
    formula = f"{VIDEO} ~ " + " + ".join([*terms, "C(video)", *covariates])
    res, ok, msgs, model, _ = confirm._fit_with_fallback(formula, data, slope, [slope], label)
    out = {"n_trials": int(len(data)), "n_participants": int(data.participant_id.nunique()), "converged": ok,
           "model": model, "warnings": msgs, "result": res}
    if res is None:
        return out
    ci = res.conf_int()
    return {**out, "beta": {t: float(res.fe_params[t]) for t in report},
            "ci": {t: (float(ci.loc[t, 0]), float(ci.loc[t, 1])) for t in report},
            "p": {t: float(res.pvalues[t]) for t in report}}


def _h1_data(trials: pd.DataFrame) -> pd.DataFrame:
    cols = [VIDEO, "arousal", "valence", "video", *map(confirm._variable, COVARIATES)]
    return add_centred(trials[trials.keep_eeg.astype(bool)].dropna(subset=cols))


def _h3_data(trials: pd.DataFrame, covariates: Sequence[str] = COVARIATES) -> pd.DataFrame:
    return confirm._centre_dhr(confirm._h3_data(trials, VIDEO, covariates))


def h3_cleaned(trials: pd.DataFrame, clean: pd.DataFrame) -> dict:
    """H3 before and after the cardiac cleaning, on the trials usable in both arms."""
    key = lambda d: pd.MultiIndex.from_frame(d[["session", "order"]])  # noqa: E731
    shared = key(confirm._h3_data(trials, VIDEO, COVARIATES)).intersection(key(confirm._h3_data(clean, VIDEO, COVARIATES)))
    out = {"before": fit_h3(trials[key(trials).isin(shared)]), "after": fit_h3(clean[key(clean).isin(shared)])}
    if out["before"]["n_trials"] != out["after"]["n_trials"]:
        raise RuntimeError("the two arms do not use the same trials")
    out["change_pct"] = float(100 * (1 - out["after"]["beta"] / out["before"]["beta"]))
    return out


def h3_leak(trials: pd.DataFrame, leak: pd.Series) -> dict:
    """Dose-response of the H3 link with the session's cardiac leak."""
    t = trials.assign(leak_all=trials.session.map(leak))
    data = _h3_data(t, (*COVARIATES, "leak_all"))
    mean, sd = float(data.leak_all.mean()), float(data.leak_all.std())
    data = data.assign(leak_z=(data.leak_all - mean) / sd)
    data["dhr_w_leak"] = data.dhr_w * data.leak_z
    inter = _model(data, ["dhr_w", "dhr_w_leak", "leak_z", "dhr_b"], ["dhr_w", "dhr_w_leak", "leak_z"], "dhr_w",
                   "H3 x leak")
    if inter["result"] is not None:
        inter["at_zero_leak"] = _combo(inter["result"], {"dhr_w": 1.0, "dhr_w_leak": -mean / sd})
    per_session = data.groupby("session").leak_all.first()
    median = float(per_session.median())
    low = t.session.isin(per_session.index[per_session <= median])
    return {"leak": {"mean": mean, "sd": sd, "min": float(per_session.min()), "median": median,
                     "max": float(per_session.max()), "n_sessions": int(len(per_session))},
            "interaction": inter, "low": fit_h3(t[low]), "high": fit_h3(t[~low & t.leak_all.notna()]),
            "covariate": fit_h3(t, covariates=(*COVARIATES, "leak_all"))}


def shape(trials: pd.DataFrame) -> dict:
    """H1 with a quadratic term, with the extremity of valence, and by sign of the video's valence."""
    data = _h1_data(trials)
    data["arousal_w_sq"] = data.arousal_w ** 2
    ext = (data.valence - NEUTRAL).abs()
    data["extremity_b"] = ext.groupby(data.participant_id).transform("mean")
    data["extremity_w"] = ext - data.extremity_b
    by_video = data.groupby("video").valence.mean()
    negative = data.video.map(by_video < by_video.median()).astype(float)
    data["arousal_w_neg"] = data.arousal_w * negative
    out = {"quadratic": _model(data, [*H1_TERMS, "arousal_w_sq"], ["arousal_w", "valence_w", "arousal_w_sq"],
                               "arousal_w", "H1 quadratic"),
           "extremity": _model(data, [*H1_TERMS, "extremity_w", "extremity_b"],
                               ["arousal_w", "valence_w", "extremity_w"], "arousal_w", "H1 extremity"),
           "negative": _model(data, [*H1_TERMS, "arousal_w_neg"], ["arousal_w", "valence_w", "arousal_w_neg"],
                              "arousal_w", "H1 negative")}
    out["quadratic"]["sd_arousal_w"] = float(data.arousal_w.std())
    out["negative"].update(n_trials_negative=int(negative.sum()), n_videos_negative=int((by_video < by_video.median()).sum()))
    if out["negative"]["result"] is not None:
        out["negative"]["slope_negative"] = _combo(out["negative"]["result"], {"arousal_w": 1.0, "arousal_w_neg": 1.0})
    return out


def _residuals(data: pd.DataFrame, x: str, others: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """x and the exponent, both residualised on participant, video and covariate fixed effects."""
    rhs = " + ".join([*others, "C(video)", *COVARIATES, "C(participant_id)"])
    u, sv, _ = np.linalg.svd(np.asarray(patsy.dmatrix(rhs, data)), full_matrices=False)
    basis = u[:, sv > sv[0] * len(data) * np.finfo(float).eps]
    out = []
    for col in (x, VIDEO):
        v = data[col].to_numpy(float)
        out.append(v - basis @ (basis.T @ v))
    return out[0], out[1]


def _slope(data: pd.DataFrame, x: str, others: Sequence[str]) -> float:
    rx, ry = _residuals(data, x, others)
    return float(rx @ ry / (rx @ rx))


def leave_one_out(data: pd.DataFrame, x: str, others: Sequence[str] = ()) -> dict:
    """The within-person slope without each participant in turn, and each participant's own slope."""
    rx, ry = _residuals(data, x, others)
    beta = float(rx @ ry / (rx @ rx))
    codes = data.participant_id.to_numpy()
    ids = pd.unique(codes)
    own = np.array([rx[codes == p] @ ry[codes == p] / (rx[codes == p] @ rx[codes == p]) for p in ids])
    loo = np.array([_slope(data[codes != p], x, others) for p in ids])
    same = int(np.sum(np.sign(own) == np.sign(beta)))
    return {"beta": beta, "n_participants": int(len(ids)), "n_trials": int(len(data)),
            "leave_one_out": {"min": float(loo.min()), "max": float(loo.max()),
                              "max_change_pct": float(100 * np.max(np.abs(loo - beta)) / abs(beta)),
                              "n_sign_flips": int(np.sum(np.sign(loo) != np.sign(beta)))},
            "share_positive": same / len(ids), "sign_test_p": float(binomtest(same, len(ids), 0.5).pvalue)}


def _cohorts(data: pd.DataFrame, effect: str, terms: Sequence[str], label: str) -> dict:
    """One slope of `effect` per cohort, and a joint Wald test that they are all equal."""
    sizes = data.groupby("cohort").participant_id.agg(["size", "nunique"])
    if len(sizes) < 2:
        return {"available": False, "reason": "one cohort only"}
    ref = sizes["size"].idxmax()                                   # the largest cohort is the reference
    names = {c: f"{effect}_c{int(c)}" for c in sizes.index if c != ref}
    d = data.assign(**{n: data[effect] * (data.cohort == c) for c, n in names.items()})
    m = _model(d, [*terms, *names.values()], [effect], effect, f"{label} x cohort")
    res = m["result"]
    for k in ("beta", "ci", "p"):                                  # the slopes below hold the estimates
        m.pop(k, None)
    m["reference"] = int(ref)
    if res is None:
        return m
    inter = list(names.values())
    b, v = res.fe_params[inter].to_numpy(), res.cov_params().loc[inter, inter].to_numpy()
    stat = float(b @ np.linalg.solve(v, b))
    m["heterogeneity"] = {"chi2": stat, "df": len(inter), "p": float(chi2.sf(stat, len(inter)))}
    m["slopes"] = {str(int(c)): {**_combo(res, {effect: 1.0, **({names[c]: 1.0} if c != ref else {})}),
                                 "n_trials": int(sizes.loc[c, "size"]), "n_participants": int(sizes.loc[c, "nunique"])}
                   for c in sizes.index}
    return m


def _days(data: pd.DataFrame, effect: str, terms: Sequence[str], label: str) -> dict:
    """Interaction of `effect` with the sessions after the first day."""
    later = data.day > data.day.min()
    if later.nunique() < 2:
        return {"available": False, "reason": "one day only"}
    d = data.assign(later_day=later.astype(float), **{f"{effect}_x": data[effect] * later.astype(float)})
    m = _model(d, [*terms, f"{effect}_x", "later_day"], [effect, f"{effect}_x"], effect, f"{label} x day")
    m.update(n_trials_flagged=int(later.sum()), flagged=f"day > {data.day.min()}")
    if m["result"] is not None:
        m["slope_flagged"] = _combo(m["result"], {effect: 1.0, f"{effect}_x": 1.0})
    return m


def _groups(data: pd.DataFrame, effect: str, terms: Sequence[str], label: str) -> dict:
    return {"cohort": _cohorts(data, effect, terms, label), "day": _days(data, effect, terms, label)}


def stability(trials: pd.DataFrame) -> dict:
    """Leave-one-participant-out and subgroup interactions, for H1 and for H3."""
    h1, h3 = _h1_data(trials), _h3_data(trials)
    return {"h1": {**leave_one_out(h1, "arousal", ["valence"]), **_groups(h1, "arousal_w", H1_TERMS, "H1")},
            "h3": {**leave_one_out(h3, "dhr"), **_groups(h3, "dhr_w", H3_TERMS, "H3")}}


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sessions", required=True, help="folder holding sessions/ and sessions_clean/")
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    a = p.parse_args(argv)
    root = Path(a.sessions)
    split = json.loads(Path(a.split).read_text(encoding="utf-8"))
    trials = load_trials(root / "sessions", split, "confirmation", a.participants)
    clean = load_trials(root / "sessions_clean", split, "confirmation", a.participants)
    for t, folder in ((trials, root / "sessions"), (clean, root / "sessions_clean")):
        t["ecg_ok"] = t.session.map(confirm.session_ecg_ok(folder)).fillna(False).astype(bool)
        t["rr_rejected_fraction"] = t.session.map(confirm.session_rr_rejected(folder))
    ratings = trials[["arousal", "valence"]]
    if ratings.min().min() < 1 or ratings.max().max() > 9:
        raise RuntimeError("the ratings are not on a 1-9 scale: NEUTRAL is wrong")
    results = {"status": "partial", "exploratory": True, "code_version": confirm.code_version(), "neutral": NEUTRAL}
    out = Path(a.out)

    def save():
        out.write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")

    steps = (("h3_cleaned", lambda: h3_cleaned(trials, clean)),
             ("h3_leak", lambda: h3_leak(trials, confirm.session_leak(root / "sessions"))),
             ("shape", lambda: shape(trials)), ("stability", lambda: stability(trials)))
    for name, fn in steps:
        results[name] = fn()
        save()
    results["status"] = "complete"
    save()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
