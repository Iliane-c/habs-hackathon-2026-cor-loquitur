"""H1 to H3 (confirmatory, frozen) and their replication on FACED.

    python analysis/hypotheses.py COMMAND [options]      COMMAND: confirm, faced

Each section below keeps the documentation of the file it came from (DOC_...), with its rule.
"""

import argparse
import hashlib
import json
import re
import sys
import warnings
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import patsy
import pyedflib
from scipy.signal import decimate
from scipy.stats import norm
from statsmodels.regression.mixed_linear_model import MixedLM
from statsmodels.tools.sm_exceptions import ConvergenceWarning

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [p for p in (str(ROOT), str(ROOT / "analysis")) if p not in sys.path]

from extraction.extract import code_version, _atomic, log_failure  # noqa: E402
from extraction.eeg import aperiodic, emg_proxy, region_means  # noqa: E402


# ====================================================================================================
# confirm
# ====================================================================================================
DOC_CONFIRM = """Confirmatory mixed models: H1 (exponent ~ within-person arousal), H2 (cardiac controls) and
H3 (exponent ~ within-person heart-rate change, against a cross-pair null).

Run once on the confirmation set with frozen code. Sign: a larger exponent is a steeper spectrum.
Tests are two-sided, intervals are 95 %.

    python analysis/hypotheses.py confirm --sessions out/confirmation --split analysis/config/split_v1.json
        --out out/confirmation/results.json [--n-perm 200] [--allow-partial]
"""


Z = 1.959963984540054                      # two-sided 95 % normal quantile
COVARIATES = ("emg_all_video", "order", "C(cohort)")
EFFECTS = ("arousal_w", "valence_w")
SIDE_TABLES = (".periph.csv.gz", ".extra.csv.gz", ".hep.csv.gz", ".sdg.csv.gz", ".series.csv.gz", ".body.csv.gz")   # exploratory tables written next to the session tables
# Heart-rate plausibility (pre-launch amendment), for H3 and H2(b)'s hr_video covariate.
MAX_RR_REJECTED = 0.10      # session excluded when the json rr_rejected_fraction is above this
MAX_DHR = 20.0              # trial excluded when |hr_video - hr_pre| is above this (bpm)
MIN_RR_PRE = 3              # trial excluded when n_rr_pre is below this
MIN_RR_VIDEO = 5            # trial excluded when n_rr_video is below this
NULL_ESTIMATOR = ("within-participant OLS slope of the outcome on dhr with participant, video and covariate "
                  "fixed effects (no random slope), used for the real statistic and every permutation")
OPTIMIZERS = ["lbfgs", "powell"]           # tried in turn; bfgs (default) fails on near-zero variances
# ConvergenceWarning that does not mean failure: a variance estimated at zero (a valid fit).
BENIGN = ("on the boundary",)
DEVIATIONS = ("video is a fixed effect (C(video)), not a crossed random effect",
              "H2 control (c), the 20 least-contaminated electrodes, is not available: the session tables "
              "hold per-region exponents",
              "the cross-pair null uses a permutation estimator: " + NULL_ESTIMATOR,
              f"pre-launch amendment: heart rates are used only in sessions with rr_rejected_fraction <= "
              f"{MAX_RR_REJECTED} and trials with |hr_video - hr_pre| <= {MAX_DHR} bpm, n_rr_pre >= "
              f"{MIN_RR_PRE} and n_rr_video >= {MIN_RR_VIDEO} (H3 and H2(b))")


def add_centred(trials: pd.DataFrame) -> pd.DataFrame:
    """Add arousal_b/valence_b (participant means) and arousal_w/valence_w (deviations from them).

    Means use the trials H1 can use: keep_eeg and both ratings present. A participant without
    such a trial gets NaN and is later dropped from the models.
    """
    t = trials.copy()
    usable = t.keep_eeg.astype(bool) & t.arousal.notna() & t.valence.notna()
    for r in ("arousal", "valence"):
        means = t[usable].groupby("participant_id")[r].mean()
        t[f"{r}_b"] = t.participant_id.map(means)
        t[f"{r}_w"] = t[r] - t[f"{r}_b"]
    return t


def load_trials(sessions_dir: Path, split: dict, subset: str,
                participants: Path = ROOT / "data" / "participants_train.csv") -> pd.DataFrame:
    """All session tables of a folder, with a `session` column (file stem) and centred ratings.

    A missing cohort is filled per participant from `participants` (read only when needed).
    Raises ValueError if any participant is not in split[subset]: confirmation and exploration
    tables must never be mixed.
    """
    files = sorted(f for f in Path(sessions_dir).glob("*.csv.gz") if not f.name.endswith(SIDE_TABLES))
    if not files:
        raise ValueError(f"no session tables in {sessions_dir}")
    t = pd.concat([pd.read_csv(f, na_values=["TESTSUBJECT"]).assign(session=f.name.removesuffix(".csv.gz"))
                   for f in files], ignore_index=True)
    foreign = sorted(set(t.participant_id) - set(split[subset]))
    if foreign:
        raise ValueError(f"participants outside the {subset} set in {sessions_dir}: {foreign}")
    if t.cohort.isna().any():
        known = pd.read_csv(participants, na_values=["TESTSUBJECT"]).set_index("participant_id").cohort
        t["cohort"] = t.cohort.fillna(t.participant_id.map(known))
    return add_centred(t)


def coverage(folder: Path, expected: set) -> dict:
    """Expected session stems found as tables in `folder`, failed (in failed.tsv, not found) and missing.

    A failed download is logged as "batch:P1,P2": it counts for every expected session of those
    participants. "periph ..." lines (exploratory peripheral file; the session keeps its table) are
    not failures: they are counted apart as `periph_failed`.
    """
    folder = Path(folder)
    found = {f.name.removesuffix(".csv.gz") for f in folder.glob("*.csv.gz")} & expected
    failed, periph = set(), set()
    log = folder / "failed.tsv"
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines()[1:]:
            stem, _, rest = line.partition("\t")
            if rest.startswith(("periph", "extra", "hep", "sdg", "series", "chan")):      # exploratory side files: the session keeps its table
                periph.add(stem)
            elif stem.startswith("batch:"):
                pids = set(stem.removeprefix("batch:").split(","))
                failed |= {e for e in expected if e.split("_day-")[0] in pids}
            else:
                failed.add(stem)
    failed = (failed & expected) - found
    return {"expected": len(expected), "found": len(found), "failed": len(failed),
            "periph_failed": len(periph & expected),
            "missing": sorted(expected - found - failed)}


def session_leak(sessions_dir: Path) -> pd.Series:
    """Per session (file stem): median over electrodes of the json cardiac `leak` (leak_all)."""
    out = {}
    for f in sorted(Path(sessions_dir).glob("*.json")):
        leak = json.loads(f.read_text(encoding="utf-8"))["leak"]
        out[f.name.removesuffix(".json")] = float(np.nanmedian(np.array(list(leak.values()), dtype=float)))
    return pd.Series(out, name="leak_all")


def _variable(term: str) -> str:
    """Column behind a formula term: "C(cohort)" -> "cohort"."""
    m = re.fullmatch(r"C\((\w+)\)", term)
    return m.group(1) if m else term


def session_ecg_ok(sessions_dir: Path) -> pd.Series:
    """Per session (file stem): the json `ecg_ok` flag (False when no plausible heartbeat series)."""
    return pd.Series({f.name.removesuffix(".json"): bool(json.loads(f.read_text(encoding="utf-8"))["ecg_ok"])
                      for f in sorted(Path(sessions_dir).glob("*.json"))}, name="ecg_ok", dtype=bool)


def session_rr_rejected(sessions_dir: Path) -> pd.Series:
    """Per session (file stem): the json `rr_rejected_fraction` (None -> NaN)."""
    return pd.Series({f.name.removesuffix(".json"): json.loads(f.read_text(encoding="utf-8"))["rr_rejected_fraction"]
                      for f in sorted(Path(sessions_dir).glob("*.json"))}, name="rr_rejected_fraction", dtype=float)


def hr_plausible(trials: pd.DataFrame) -> tuple[pd.Series, dict]:
    """Trials whose heart rates pass the plausibility rules, and the keep_hr trials excluded by each rule.

    Rules (each counted on its own, `trials_any` is the union): session rr_rejected_fraction above
    MAX_RR_REJECTED, |hr_video - hr_pre| above MAX_DHR, n_rr_pre below MIN_RR_PRE, n_rr_video below
    MIN_RR_VIDEO. A missing value breaks no rule (the model drops it anyway).
    """
    need = ["rr_rejected_fraction", "hr_video", "hr_pre", "n_rr_pre", "n_rr_video"]
    if missing := [c for c in need if c not in trials]:
        raise ValueError(f"heart-rate plausibility needs the columns {missing}")
    rules = {"rr_rejected_fraction": trials.rr_rejected_fraction > MAX_RR_REJECTED,
             "dhr": (trials.hr_video - trials.hr_pre).abs() > MAX_DHR,
             "n_rr_pre": trials.n_rr_pre < MIN_RR_PRE,
             "n_rr_video": trials.n_rr_video < MIN_RR_VIDEO}
    bad = pd.concat(rules, axis=1).any(axis=1)
    hr = trials.keep_hr.astype(bool)
    counts = {"sessions_rr_rejected_fraction": int(trials.session[rules["rr_rejected_fraction"] & hr].nunique()),
              **{f"trials_{k}": int((v & hr).sum()) for k, v in rules.items()}, "trials_any": int((bad & hr).sum())}
    return ~bad, counts


def _drop_reasons(trials: pd.DataFrame, filters: Sequence[tuple[str, pd.Series]], cols: Sequence[str],
                  kept) -> dict:
    """Why each participant absent from `kept` has no model trial: the first (cumulative) filter that
    leaves none, else the model columns missing in every remaining trial."""
    out = {}
    for p, g in trials[~trials.participant_id.isin(set(kept))].groupby("participant_id"):
        names, reason = [], None
        for name, mask in filters:
            g, names = g[mask.loc[g.index]], names + [name]
            if g.empty:
                reason = "no trial with " + " and ".join(names)
                break
        if reason is None:
            empty = [c for c in cols if g[c].isna().all()]
            reason = (f"missing in every remaining trial ({' and '.join(names)}): {', '.join(empty)}" if empty
                      else f"no remaining trial ({' and '.join(names)}) has every model column")
        out[p] = reason
    return out


def _bf01(full, null, msgs: list) -> float:
    """bayes_factor_bic(full, null), or NaN with a message in `msgs` when it cannot be computed."""
    if null is None:
        msgs.append("BF01 not computed: the null model has no result")
        return float("nan")
    try:
        return bayes_factor_bic(full, null)
    except ValueError as err:
        msgs.append(f"BF01 not computed: {err}")
        return float("nan")


def _variance(res) -> dict | None:
    """Variance components of a fit: random-effects covariance and residual variance."""
    return None if res is None else {"cov_re": res.cov_re.to_dict(), "scale": float(res.scale)}


def _fit_once(model: MixedLM, method: str, effects: Sequence[str] = EFFECTS):
    """One ML fit with one optimizer; returns (result or None, ok, messages). See `_fit`."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            res, error = model.fit(reml=False, method=method), None
        except (np.linalg.LinAlgError, ValueError) as err:
            res, error = None, f"{type(err).__name__}: {err}"
    msgs = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    if res is None:
        return None, False, msgs + [error]
    bad = [m for m in msgs if not any(b in m for b in BENIGN)]
    ses = res.bse_fe[[e for e in effects if e in res.bse_fe.index]]   # the null lacks the effect
    return res, bool(res.converged) and not bad and bool(np.all(np.isfinite(ses))), msgs


def _fit(formula: str, data: pd.DataFrame, re_formula: str, effects: Sequence[str] = EFFECTS):
    """Maximum-likelihood MixedLM fit; returns (result or None, ok, messages).

    Groups are participants (random intercept, plus a random slope when re_formula asks for
    it); video is a fixed effect in the formula. Each optimizer in OPTIMIZERS is tried
    in turn until one fit is ok. A fit is not ok when it raises (LinAlgError, ValueError: the
    error goes in the messages), the optimizer reports non-convergence, a ConvergenceWarning
    outside BENIGN is raised, or the standard errors of the effects are not finite. The result
    is the ok fit, else the last one that produced a result (None if all raised).
    """
    model = MixedLM.from_formula(formula, data, groups="participant_id", re_formula=re_formula)
    best, msgs = None, []
    for method in OPTIMIZERS:
        res, ok, more = _fit_once(model, method, effects)
        msgs += [f"{method}: {m}" for m in more]
        best = res if res is not None else best
        if ok:
            return res, True, msgs
    return best, False, msgs


def _fit_with_fallback(formula: str, data: pd.DataFrame, slope: str, effects: Sequence[str], label: str):
    """Random-slope model ("complet"), else random-intercept model ("repli").

    Returns (result or None, ok, messages, model name, re_formula). If both fail, a RuntimeWarning
    is issued.
    """
    re_formula, model = f"~{slope}", "complet"
    res, ok, msgs = _fit(formula, data, re_formula, effects)
    if not ok:
        re_formula, model = "1", "repli"
        res, ok, more = _fit(formula, data, re_formula, effects)
        msgs = msgs + more
    if not ok:
        warnings.warn(f"{label} model did not converge, even without the random slope: {msgs}", RuntimeWarning)
    return res, ok, msgs, model, re_formula


def bayes_factor_bic(full, null) -> float:
    """BF01 (evidence for the null) approximated by exp((BIC_full - BIC_null) / 2).

    Raises ValueError unless both fits are maximum likelihood (finite BIC), use the same trials
    (nobs) and the same random-effects structure (groups and random terms).
    """
    if full.nobs != null.nobs:
        raise ValueError(f"different trials: nobs {full.nobs} vs {null.nobs}")
    if not (np.isfinite(full.bic) and np.isfinite(null.bic)):
        raise ValueError("BIC not finite: both fits must be maximum likelihood (reml=False)")
    if (full.model.data.exog_re_names != null.model.data.exog_re_names
            or full.model.n_groups != null.model.n_groups):
        raise ValueError("different random-effects structures")
    return float(np.exp((full.bic - null.bic) / 2))


def fit_h1(trials: pd.DataFrame, outcome: str = "exp_0_all_video",
           covariates: Sequence[str] = COVARIATES) -> dict:
    """H1 model: outcome ~ arousal_w + arousal_b + valence_w + valence_b + C(video) + covariates.

    Uses trials with keep_eeg and no missing value in the model columns; the ratings are centred
    per participant on exactly these trials. Participants left with no trial are listed in
    `dropped`. If the random-slope model ("complet") fails or raises, the random-intercept model
    ("repli") is fitted and reported instead; if that also fails, `converged` is False, a
    RuntimeWarning is issued, and the estimates are NaN when no result exists.
    `bf01_arousal` is the BIC Bayes factor for the model without the arousal_w fixed effect
    against the chosen model, on the same trials with the same random effects (NaN with a warning
    when it cannot be computed). Decisions: `supported` (arousal_w CI excludes 0) and `h1b`
    (arousal beats valence: the sign-aligned contrast |b_a| - |b_v|, delta-method 95 % CI > 0).
    """
    cols = [outcome, "arousal", "valence", "video", *map(_variable, covariates)]
    keep = trials.keep_eeg.astype(bool)
    data = add_centred(trials[keep].dropna(subset=cols))
    dropped = _drop_reasons(trials, [("keep_eeg", keep)], cols, data.participant_id)
    terms = ["arousal_w", "arousal_b", "valence_w", "valence_b", "C(video)", *covariates]
    formula = f"{outcome} ~ " + " + ".join(terms)
    null_formula = f"{outcome} ~ " + " + ".join(t for t in terms if t != "arousal_w")
    res, ok, msgs, model, re_formula = _fit_with_fallback(formula, data, "arousal_w", EFFECTS, "H1")
    out = {"n_trials": int(len(data)), "n_participants": int(data.participant_id.nunique()),
           "converged": ok, "model": model, "formula": formula, "re_formula": re_formula,
           "null_formula": null_formula, "variance": _variance(res), "warnings": msgs, "dropped": dropped,
           "result": res}
    nan = float("nan")
    if res is None:
        return {**out, "beta": dict.fromkeys(EFFECTS, nan), "ci": dict.fromkeys(EFFECTS, (nan, nan)),
                "p": dict.fromkeys(EFFECTS, nan), "supported": False,
                "h1b": {"estimate": nan, "ci": (nan, nan), "supported": False},
                "bf01_arousal": nan, "bf01_converged": False}
    ci = res.conf_int()
    cov = res.cov_params().loc[list(EFFECTS), list(EFFECTS)].to_numpy()
    b = res.fe_params[list(EFFECTS)].to_numpy()
    grad = np.array([np.sign(b[0]), -np.sign(b[1])])           # d(|b_a| - |b_v|) / d(b_a, b_v)
    contrast, se = float(abs(b[0]) - abs(b[1])), float(np.sqrt(grad @ cov @ grad))
    h1b_ci = (contrast - Z * se, contrast + Z * se)
    lo, hi = float(ci.loc["arousal_w", 0]), float(ci.loc["arousal_w", 1])
    null, null_ok, null_msgs = _fit(null_formula, data, re_formula)
    out["warnings"] = msgs + [f"null model: {m}" for m in null_msgs]
    return {**out, "beta": {e: float(res.fe_params[e]) for e in EFFECTS},
            "ci": {e: (float(ci.loc[e, 0]), float(ci.loc[e, 1])) for e in EFFECTS},
            "p": {e: float(res.pvalues[e]) for e in EFFECTS},
            "supported": bool(lo > 0 or hi < 0),
            "h1b": {"estimate": contrast, "ci": h1b_ci, "supported": bool(h1b_ci[0] > 0)},
            "bf01_arousal": _bf01(res, null, out["warnings"]), "bf01_converged": null_ok}


def h2_rule(control_a: dict, control_b: dict, h1_sign: int) -> bool:
    """H2 holds if, in both controls, the arousal effect has H1's sign and its 95 % CI excludes zero."""
    def holds(c):
        lo, hi = c["ci"]
        return bool(np.sign(c["beta"]) == h1_sign and (lo > 0 if h1_sign > 0 else hi < 0))
    return holds(control_a) and holds(control_b)


def _arousal(r: dict) -> dict:
    """The arousal_w estimate of an H1 fit, in the form h2_rule reads."""
    return {"beta": r["beta"]["arousal_w"], "ci": r["ci"]["arousal_w"]}


def fit_h2(trials: pd.DataFrame, clean_trials: pd.DataFrame, leak: pd.Series, h1: dict | None = None,
           covariates: Sequence[str] = COVARIATES) -> dict:
    """H1 refitted under the cardiac controls, and the H2 decision.

    (a) the cleaned sessions, main arm (a_before: the main-arm trials of the sessions present in
        `clean_trials`) and cleaned arm (a_after); `sessions` compares the two session lists;
    (b) the whole set with hr_video (only where keep_hr and hr_plausible) and leak_all (`leak`,
        indexed by session stem) as covariates;
    (c) the 20 least-contaminated electrodes: not available, the tables hold per-region exponents.
    The H2 rule uses a_after and b, against the sign of the H1 arousal_w estimate; `h1_significant`
    is H1's decision.
    """
    h1 = h1 or fit_h1(trials, covariates=covariates)
    clean_sessions = set(clean_trials.session)
    before = trials[trials.session.isin(clean_sessions)]
    main_sessions = set(before.session)
    sessions = {"n_main": len(main_sessions), "n_clean": len(clean_sessions),
                "only_main": sorted(main_sessions - clean_sessions),
                "only_clean": sorted(clean_sessions - main_sessions)}
    a_before = fit_h1(before, covariates=covariates)
    a_after = fit_h1(clean_trials, covariates=covariates)
    plausible, _ = hr_plausible(trials)
    tb = trials.assign(leak_all=trials.session.map(leak),
                       hr_video=trials.hr_video.where(trials.keep_hr.astype(bool) & plausible))
    b = fit_h1(tb, covariates=(*covariates, "hr_video", "leak_all"))
    c = {"available": False, "reason": "per-electrode exponents are not in the per-region session tables"}
    beta = h1["beta"]["arousal_w"]
    sign = int(np.sign(beta)) if np.isfinite(beta) else 0     # 0: no H1 estimate, H2 cannot hold
    return {"supported": h2_rule(_arousal(a_after), _arousal(b), sign), "h1_sign": sign,
            "h1_significant": bool(h1["supported"]), "sessions": sessions,
            "a_before": a_before, "a_after": a_after, "b": b, "c": c}


def _h3_filters(trials: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    """The H3 trial filters, in order: keep_eeg, keep_hr, ecg_ok session, heart-rate plausibility."""
    if "ecg_ok" not in trials:
        raise ValueError("H3 needs an `ecg_ok` column (session_ecg_ok)")
    return [("keep_eeg", trials.keep_eeg.astype(bool)), ("keep_hr", trials.keep_hr.astype(bool)),
            ("ecg_ok", trials.ecg_ok.fillna(False).astype(bool)), ("hr plausible", hr_plausible(trials)[0])]


def _h3_cols(outcome: str, covariates: Sequence[str]) -> list[str]:
    return [outcome, "hr_video", "hr_pre", "video", *map(_variable, covariates)]


def _h3_data(trials: pd.DataFrame, outcome: str, covariates: Sequence[str]) -> pd.DataFrame:
    """H3 trials (all of _h3_filters, no missing model value) with dhr = hr_video - hr_pre."""
    ok = np.logical_and.reduce([m.to_numpy() for _, m in _h3_filters(trials)])
    data = trials[ok].dropna(subset=_h3_cols(outcome, covariates))
    return data.assign(dhr=data.hr_video - data.hr_pre)


def _centre_dhr(data: pd.DataFrame) -> pd.DataFrame:
    """dhr_b: participant mean of dhr over the given trials; dhr_w: deviation from it."""
    dhr_b = data.groupby("participant_id").dhr.transform("mean")
    return data.assign(dhr_b=dhr_b, dhr_w=data.dhr - dhr_b)


def fit_h3(trials: pd.DataFrame, outcome: str = "exp_0_all_video",
           covariates: Sequence[str] = COVARIATES) -> dict:
    """H3 model: outcome ~ dhr_w + dhr_b + C(video) + covariates, random dhr_w slope per participant.

    Trials: keep_eeg, keep_hr, sessions with ecg_ok, plausible heart rates (hr_plausible), no
    missing model value; dhr is centred per participant on exactly these trials. Fallback, warnings
    and `dropped` as in fit_h1. `bf01` is the BIC Bayes factor for the model without the dhr_w
    fixed effect against the chosen model (NaN with a warning when it cannot be computed). The
    decision (h3_rule) also needs the cross-pair null and is taken in main.
    """
    data = _centre_dhr(_h3_data(trials, outcome, covariates))
    dropped = _drop_reasons(trials, _h3_filters(trials), _h3_cols(outcome, covariates), data.participant_id)
    terms = ["dhr_w", "dhr_b", "C(video)", *covariates]
    formula, null_formula = f"{outcome} ~ " + " + ".join(terms), f"{outcome} ~ " + " + ".join(terms[1:])
    res, ok, msgs, model, re_formula = _fit_with_fallback(formula, data, "dhr_w", ["dhr_w"], "H3")
    bad_ecg = ~trials.ecg_ok.fillna(False).astype(bool)
    out = {"n_trials": int(len(data)), "n_participants": int(data.participant_id.nunique()),
           "n_sessions_ecg_not_ok": int(trials.session[bad_ecg].nunique()),
           "converged": ok, "model": model, "formula": formula, "re_formula": re_formula,
           "null_formula": null_formula, "variance": _variance(res), "warnings": msgs, "dropped": dropped,
           "result": res}
    nan = float("nan")
    if res is None:
        return {**out, "beta": nan, "ci": (nan, nan), "p": nan, "bf01": nan, "bf01_converged": False}
    null, null_ok, null_msgs = _fit(null_formula, data, re_formula, ["dhr_w"])
    out["warnings"] = msgs + [f"null model: {m}" for m in null_msgs]
    ci = res.conf_int().loc["dhr_w"]
    return {**out, "beta": float(res.fe_params["dhr_w"]), "ci": (float(ci[0]), float(ci[1])),
            "p": float(res.pvalues["dhr_w"]), "bf01": _bf01(res, null, out["warnings"]), "bf01_converged": null_ok}


def h3_rule(h3: dict, null: dict) -> bool:
    """H3 holds if the mixed-model 95 % CI of dhr_w excludes zero and the cross-pair p is below 0.05."""
    lo, hi = h3["ci"]
    return bool((lo > 0 or hi < 0) and null["p"] < 0.05)


def donor_sampler(video: Sequence, participant: Sequence):
    """Donor trials for the cross-pair null: same video, another participant.

    Returns (keep, draw). `keep` marks the trials whose video was seen by at least one other
    participant; the others have no donor. `draw(rng)` returns, for each kept trial in input
    order, the input index of a donor drawn uniformly among the trials of other participants
    who saw the same video (independently per trial, with replacement).
    """
    df = pd.DataFrame({"video": np.asarray(video), "participant": np.asarray(participant)})
    n_v = df.groupby("video").video.transform("size").to_numpy()
    own_n = df.groupby(["video", "participant"]).video.transform("size").to_numpy()
    keep = n_v > own_n                            # False: every viewer of the video is this participant
    kept = np.flatnonzero(keep)
    s = df.iloc[kept].sort_values(["video", "participant"], kind="stable")
    by_video, by_pair = s.groupby("video"), s.groupby(["video", "participant"])
    pos = by_video.cumcount().to_numpy()          # position within the video block
    first = np.arange(len(s)) - pos               # first row of the video block
    m = by_pair.video.transform("size").to_numpy()               # own rows in the video
    own = pos - by_pair.cumcount().to_numpy()                    # where they start in the block
    n_other = by_video.video.transform("size").to_numpy() - m
    rows = s.index.to_numpy()                     # input index of each sorted row
    slot = np.searchsorted(kept, rows)            # its place among the kept trials

    def draw(rng: np.random.Generator) -> np.ndarray:
        k = np.floor(rng.random(len(s)) * n_other).astype(int)   # k-th trial of another viewer
        out = np.empty(len(s), dtype=int)
        out[slot] = rows[first + np.where(k < own, k, k + m)]
        return out

    return keep, draw


def cross_pair_null(trials: pd.DataFrame, n_perm: int = 200, seed: int = 0, outcome: str = "exp_0_all_video",
                    covariates: Sequence[str] = COVARIATES) -> dict:
    """Cross-pair null for H3: is the coupling personal, or carried by what the videos share?

    Each permutation gives every trial the dhr of a random trial (drawn with replacement) of
    another participant who saw the same video, recentres it per participant and refits.
    Trials of a video no other participant saw are ignored (`n_skipped`), for the real statistic
    too. Refitting the mixed model n_perm times is too slow on the real data, so the statistic is
    NULL_ESTIMATOR: the participant fixed effects absorb dhr_b and the recentring, and the other
    regressors do not change across permutations, so each refit is one projection. It estimates
    the same within-person slope as fit_h3, whose mixed model gives the primary estimate and CI.
    p is two-sided: (1 + #{|beta_perm| >= |beta|}) / (n_perm + 1). Raises ValueError if no trial
    has a donor.
    """
    data = _h3_data(trials, outcome, covariates).reset_index(drop=True)
    keep, draw = donor_sampler(data.video, data.participant_id)
    n_skipped = int((~keep).sum())
    if not keep.any():
        raise ValueError(f"no trials left for the cross-pair null ({len(data)} H3 trials, {n_skipped} "
                         "without a video seen by another participant)")
    dhr_all = data.dhr.to_numpy(float)
    data = data[keep]

    rhs = " + ".join(["C(video)", *covariates, "C(participant_id)"])
    u, sv, _ = np.linalg.svd(np.asarray(patsy.dmatrix(rhs, data)), full_matrices=False)
    basis = u[:, sv > sv[0] * len(data) * np.finfo(float).eps]           # column space, rank-safe
    y = data[outcome].to_numpy(float)
    y = y - basis @ (basis.T @ y)

    def slope(d):
        r = d - basis @ (basis.T @ d)
        return float(r @ y / (r @ r))

    beta = slope(dhr_all[keep])
    rng = np.random.default_rng(seed)
    betas = np.empty(n_perm)
    for i in range(n_perm):
        betas[i] = slope(dhr_all[draw(rng)])
    p = (1 + int(np.sum(np.abs(betas) >= abs(beta)))) / (n_perm + 1)
    return {"beta": beta, "betas": betas.tolist(), "p": float(p), "n_perm": n_perm, "seed": seed,
            "n_trials": int(len(data)), "n_participants": int(data.participant_id.nunique()),
            "n_skipped": n_skipped, "estimator": NULL_ESTIMATOR}


def _json_safe(x):
    """Plain JSON values: fitted model objects dropped, NaN/inf -> None, tuples/arrays -> lists."""
    if isinstance(x, dict):
        return {str(k): _json_safe(v) for k, v in x.items() if k != "result"}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_json_safe(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return x


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main_confirm(argv: Sequence[str] | None = None) -> None:
    """Fit H1, H2, H3 and the cross-pair null on the confirmation set; write one JSON.

    Before anything is fitted or written, refuses (SystemExit) when a session folder holds fewer
    tables than expected minus the logged failures, unless --allow-partial, and (ValueError from
    load_trials) when any table belongs to a participant outside the confirmation set. The JSON is
    rewritten after each step with `status` "partial", then "complete", so a crash loses nothing done.
    """
    p = argparse.ArgumentParser(description="Confirmatory H1-H3 models on the confirmation set.")
    p.add_argument("--sessions", required=True, help="folder holding sessions/ and sessions_clean/")
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-perm", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--settings", default=str(ROOT / "analysis" / "config" / "settings_v1.json"))
    p.add_argument("--clean-subset", default=str(ROOT / "analysis" / "config" / "clean_subset_v1.json"))
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    p.add_argument("--allow-partial", action="store_true", help="run even if session tables are missing")
    a = p.parse_args(argv)
    root = Path(a.sessions)
    split = json.loads(Path(a.split).read_text(encoding="utf-8"))
    cleaned = json.loads(Path(a.clean_subset).read_text(encoding="utf-8"))["participants"]
    stems = {pid: {f"{pid}_day-{d}" for d in split["sessions"][pid]} for pid in split["confirmation"]}
    cov = {"sessions": coverage(root / "sessions", set().union(*stems.values())),
           "sessions_clean": coverage(root / "sessions_clean", set().union(*(stems[p] for p in cleaned)))}
    short = [f"{k}: {c['found']} found, {c['expected']} expected, {c['failed']} failed"
             for k, c in cov.items() if c["found"] < c["expected"] - c["failed"]]
    if short and not a.allow_partial:
        raise SystemExit("session tables missing (use --allow-partial to run anyway): " + "; ".join(short))
    trials = load_trials(root / "sessions", split, "confirmation", a.participants)
    clean = load_trials(root / "sessions_clean", split, "confirmation", a.participants)
    for t, folder in ((trials, root / "sessions"), (clean, root / "sessions_clean")):
        t["ecg_ok"] = t.session.map(session_ecg_ok(folder)).fillna(False).astype(bool)
        t["rr_rejected_fraction"] = t.session.map(session_rr_rejected(folder))
    results = {"status": "partial", "code_version": code_version(),
               "settings": json.loads(Path(a.settings).read_text(encoding="utf-8")),
               "split": str(a.split), "clean_subset": str(a.clean_subset), "n_perm": a.n_perm, "seed": a.seed,
               "sha256": {"split": _sha256(a.split), "settings": _sha256(a.settings),
                          "clean_subset": _sha256(a.clean_subset)},
               "coverage": cov, "allow_partial": a.allow_partial, "deviations": list(DEVIATIONS),
               "hr_plausibility": {"rules": {"max_rr_rejected_fraction": MAX_RR_REJECTED, "max_abs_dhr": MAX_DHR,
                                             "min_n_rr_pre": MIN_RR_PRE, "min_n_rr_video": MIN_RR_VIDEO},
                                   "excluded": hr_plausible(trials)[1]}}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def save():
        out.write_text(json.dumps(_json_safe(results), indent=1, allow_nan=False), encoding="utf-8")

    save()
    results["h1"] = fit_h1(trials)
    save()
    results["h2"] = fit_h2(trials, clean, session_leak(root / "sessions"), results["h1"])
    save()
    results["h3"] = h3 = fit_h3(trials)
    save()
    results["cross_pair_null"] = null = cross_pair_null(trials, a.n_perm, a.seed)
    h3["n_trials_mixed"], h3["n_trials_null"] = h3["n_trials"], null["n_trials"]
    h3["supported"] = h3_rule(h3, null)
    if null["n_skipped"]:
        h3["warnings"].append(f"cross-pair null: {null['n_skipped']} trials skipped (no other participant "
                              "saw their video); the null uses fewer trials than the mixed model")
    results["status"] = "complete"
    save()
    print(f"wrote {out}")


# ====================================================================================================
# faced
# ====================================================================================================
DOC_FACED = """Exploratory: does H1 hold in an independent dataset? Replication on FACED.

FACED: Chen J, Wang X, Huang C, Hu X, Shen X, Zhang D (2023). A large finer-grained affective
computing EEG dataset. Scientific Data 10, 740. doi:10.1038/s41597-023-02650-w. Data: Synapse
syn50614194 (doi:10.7303/syn50614194), read from its BIDS copy on NEMAR (nm000112,
doi:10.82901/nemar.nm000112, CC-BY-4.0). FACED must be cited wherever these results appear. Its
files are never committed and never mixed with the HABS recordings.

H1 (confirmed once on the HABS confirmation set): within a participant, a video rated as more
arousing goes with a steeper EEG aperiodic exponent. FACED has 123 participants who each watched
the same 28 film clips (34 to 129 s) and rated arousal and valence from 0 to 7 after each clip.
This replication is exploratory. The rules below were written before any FACED recording was
opened; only the description of the dataset and one events file (no EEG) had been read.

Measurement, unchanged from the frozen HABS settings (analysis/config/settings_v1.json): exponent of the
censored log-log fit between 3 and 30 Hz without 7-14 Hz, Welch windows of 2 s at 250 Hz, mean
over electrodes; muscle covariate = mean log power between 30 and 45 Hz.
What FACED forces, decided here:
  - recordings at 1000 Hz are decimated to 250 Hz; volts are converted to microvolts;
  - the raw reference is CPz: the scalp electrodes are re-referenced to their common average
    (flat channels left out), as the authors do; the mastoids A1 and A2 are dropped;
  - T3, T4, T5, T6 are renamed T7, T8, P7, P8 so that the regions are those of the HABS analysis;
  - a video is its index; the long version of clip 22 (shown to 25 participants) is another video;
  - order is the rank of the clip in the session; cohort is 1 for sub-000 to sub-060, else 2;
  - a trial is kept when the clip lasts 30 s and the 5 s before it and its end are in the file.
Windows:
  last30   the last 30 s of the clip. PRIMARY: the convention of the authors, and a single rating
           given afterwards reflects mostly the end of the clip.
  first10  the first 10 s, the window of the HABS analysis. Secondary.
  pre      the 5 s before the clip. Stored, not tested.
Model, as H1: exponent ~ arousal_w + arousal_b + valence_w + valence_b + C(video) + muscle +
order + C(cohort), participants as groups, random slope of arousal_w with the same fallback.
One launch. Primary test: arousal_w on the mean over all electrodes in last30, two-sided 5 %.
Secondary, labelled as such: first10, and the three regions in last30.
Reported: estimate, interval and p; the same in standardised units (exponent change for one
within-participant standard deviation of the arousal rating), since the two rating scales differ;
whether the FACED interval holds the HABS estimate; the inverse-variance combination of the two
standardised estimates and the test of their difference.
Decision on the primary test, in standardised units:
  replicated    the interval is above zero
  contradicted  the interval is below zero
  consistent    the interval holds zero and the HABS estimate (expected if power is low: about
                3,400 trials against 15,300)
  inconsistent  the interval holds zero but not the HABS estimate
A result that is not significant says nothing against H1 by itself.

    python analysis/hypotheses.py faced extract --data D:/FACED --out out/faced
    python analysis/hypotheses.py faced fit --out out/faced --habs out/confirmation --split analysis/config/split_v1.json
"""


CITATION = ("Chen J, Wang X, Huang C, Hu X, Shen X, Zhang D (2023). A large finer-grained affective computing "
            "EEG dataset. Scientific Data 10, 740. doi:10.1038/s41597-023-02650-w. Data: Synapse syn50614194, "
            "doi:10.7303/syn50614194; BIDS copy on NEMAR nm000112, doi:10.82901/nemar.nm000112 (CC-BY-4.0).")
FS = 250
WINDOWS = ("last30", "first10", "pre")
PRIMARY = "exp_0_all_last30"
SECONDARY = ("exp_0_all_first10", "exp_0_frontal_last30", "exp_0_central_last30", "exp_0_posterior_last30")
OLD_NAMES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
MASTOIDS = ("A1", "A2", "M1", "M2")
MIN_CLIP_S = 30.0
PRE_S = 5.0
LONG_CLIP_22_S = 80.0           # clip 22 lasts 75.8 s, or 83.9 s for sub-036 to sub-060
FIRST_COHORT_2 = 61
TO_MICROVOLT = {"V": 1e6, "mV": 1e3, "uV": 1.0, "µV": 1.0, "μV": 1.0}
TASK = "task-watchingVideoClips"


def modern(names: Sequence[str]) -> list[str]:
    """Electrode names in the 10-10 nomenclature used by the regions of extraction.eeg."""
    return [OLD_NAMES.get(n.strip(), n.strip()) for n in names]


def cohort(participant: str) -> int:
    return 1 if int(participant.split("-")[1]) < FIRST_COHORT_2 else 2


def bounds(window: str, onset: float, offset: float) -> tuple[float, float]:
    """Start and stop (s) of a window, given the start and the end of the clip."""
    return {"last30": (offset - 30.0, offset), "first10": (onset, onset + 10.0),
            "pre": (onset - PRE_S, onset)}[window]


def trial_rows(events: Path, participant: str, length_s: float) -> pd.DataFrame:
    """One row per clip, in the order shown, with the ratings and whether the EEG windows fit."""
    e = pd.read_csv(events, sep="\t", encoding="utf-8-sig", na_values="n/a")
    e = e[e.video_index.notna()].sort_values("onset").reset_index(drop=True)
    index = e.video_index.astype(int)
    long22 = (index == 22) & (e.duration > LONG_CLIP_22_S)
    t = pd.DataFrame({"participant_id": participant, "cohort": cohort(participant),
                      "video": ["v%02d%s" % (i, "b" if b else "") for i, b in zip(index, long22)],
                      "order": np.arange(1, len(e) + 1), "onset": e.onset.astype(float),
                      "offset": e.onset.astype(float) + e.duration.astype(float),
                      "arousal": e.Arousal.astype(float), "valence": e.Valence.astype(float)})
    reason = np.select([t.onset - PRE_S < 0, t.offset - t.onset < MIN_CLIP_S, t.offset > length_s],
                       ["before_start", "short_video", "after_end"], "")
    t["keep_eeg"], t["reason"] = reason == "", reason
    return t


def reference(eeg: np.ndarray, names: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    """Scalp electrodes re-referenced to their common average; mastoids dropped, flat channels left out of the mean."""
    scalp = [i for i, n in enumerate(names) if n not in MASTOIDS]
    x = np.asarray(eeg[scalp], dtype=np.float32)
    live = np.ptp(x, axis=1) > 0
    return x - x[live].mean(axis=0, keepdims=True), [names[i] for i in scalp]


def read_eeg(bdf: Path) -> tuple[np.ndarray, list[str]]:
    """Every channel of the file in microvolts at FS Hz (float32), and their modern names."""
    rows = []
    with pyedflib.EdfReader(str(bdf)) as r:
        names = modern(r.getSignalLabels())
        for i in range(r.signals_in_file):
            fs, unit = r.getSampleFrequency(i), r.getPhysicalDimension(i).strip()
            if unit not in TO_MICROVOLT or fs % FS:
                raise ValueError(f"{names[i]}: unit {unit!r} or rate {fs} Hz not handled")
            x = r.readSignal(i) * TO_MICROVOLT[unit]
            q = int(fs // FS)
            rows.append((decimate(x, q, zero_phase=True) if q > 1 else x).astype(np.float32))
    n = min(len(x) for x in rows)
    return np.stack([x[:n] for x in rows]), names


def measure(eeg: np.ndarray, names: Sequence[str], trials: pd.DataFrame, settings: Sequence[dict]) -> pd.DataFrame:
    """`trials` with the exponent, offset and muscle proxy of every window, as region means."""
    records = []
    for tr in trials.itertuples(index=False):
        rec = tr._asdict()
        if tr.keep_eeg:
            for w in WINDOWS:
                a, b = bounds(w, tr.onset, tr.offset)
                x = eeg[:, round(a * FS):round(b * FS)].astype(float)
                for r, (m, _) in region_means(emg_proxy(x, FS), names).items():
                    rec[f"emg_{r}_{w}"] = m
                for i, setting in enumerate(settings):
                    exp, off = aperiodic(x, FS, setting)
                    for kind, vals in (("exp", exp), ("off", off)):
                        for r, (m, n) in region_means(vals, names).items():
                            rec[f"{kind}_{i}_{r}_{w}"] = m
                            if kind == "exp" and i == 0 and w == "last30":
                                rec[f"n_el_{r}"] = n
        records.append(rec)
    return pd.DataFrame(records)


def extract_subject(data: Path, participant: str, settings: Sequence[dict]) -> pd.DataFrame:
    stem = Path(data) / participant / "eeg" / f"{participant}_{TASK}"
    eeg, names = reference(*read_eeg(Path(f"{stem}_eeg.bdf")))
    trials = trial_rows(Path(f"{stem}_events.tsv"), participant, eeg.shape[1] / FS)
    return measure(eeg, names, trials, settings)


def standardised(beta: float, se: float, sd_w: float) -> dict:
    """Effect of one within-participant standard deviation of the rating."""
    b, s = beta * sd_w, se * sd_w
    return {"beta": float(b), "se": float(s), "ci": (float(b - Z * s), float(b + Z * s))}


def combine(a: dict, b: dict) -> dict:
    """Inverse-variance mean of two independent estimates, and the test of their difference."""
    wa, wb = 1 / a["se"] ** 2, 1 / b["se"] ** 2
    beta, se = (wa * a["beta"] + wb * b["beta"]) / (wa + wb), (wa + wb) ** -0.5
    z = (a["beta"] - b["beta"]) / np.hypot(a["se"], b["se"])
    return {"beta": float(beta), "se": float(se), "ci": (float(beta - Z * se), float(beta + Z * se)),
            "p": float(2 * norm.sf(abs(beta / se))), "difference": {"z": float(z), "p": float(2 * norm.sf(abs(z)))}}


def decide(ci: Sequence[float], habs: float | None) -> str:
    """Decision on the primary test, from the standardised FACED interval and the HABS estimate."""
    if ci[0] > 0:
        return "replicated"
    if ci[1] < 0:
        return "contradicted"
    if habs is None:
        return "inconclusive"
    return "consistent" if ci[0] <= habs <= ci[1] else "inconsistent"


def _one(trials: pd.DataFrame, outcome: str) -> dict:
    window = outcome.rsplit("_", 1)[1]
    covariates = (f"emg_all_{window}", "order", "C(cohort)")
    r = fit_h1(trials, outcome, covariates)
    cols = [outcome, "arousal", "valence", "video", covariates[0], "order", "cohort"]
    data = add_centred(trials[trials.keep_eeg.astype(bool)].dropna(subset=cols))
    sd_w = float(data.arousal_w.std())
    lo, hi = r["ci"]["arousal_w"]
    se = (hi - lo) / (2 * Z)
    return {"outcome": outcome, "n_trials": r["n_trials"], "n_participants": r["n_participants"],
            "beta": r["beta"]["arousal_w"], "se": float(se), "ci": (lo, hi), "p": r["p"]["arousal_w"],
            "valence": {"beta": r["beta"]["valence_w"], "ci": r["ci"]["valence_w"], "p": r["p"]["valence_w"]},
            "model": r["model"], "converged": r["converged"], "formula": r["formula"], "warnings": r["warnings"],
            "dropped": r["dropped"], "sd_w": sd_w, "standardised": standardised(r["beta"]["arousal_w"], se, sd_w)}


def fit(trials: pd.DataFrame, habs: dict | None) -> dict:
    """The primary and secondary models, the comparison with HABS (`beta`, `se`, `sd_w`) and the decision."""
    primary = _one(trials, PRIMARY)
    out = {"exploratory": True, "citation": CITATION, "primary": primary,
           "secondary": {o: _one(trials, o) for o in SECONDARY}, "habs": None, "combined": None}
    if habs is not None:
        out["habs"] = {**habs, "standardised": standardised(habs["beta"], habs["se"], habs["sd_w"])}
        out["combined"] = combine(primary["standardised"], out["habs"]["standardised"])
        lo, hi = primary["standardised"]["ci"]
        out["faced_interval_holds_habs"] = bool(lo <= out["habs"]["standardised"]["beta"] <= hi)
    out["decision"] = decide(primary["standardised"]["ci"], out["habs"] and out["habs"]["standardised"]["beta"])
    return out


def habs_h1(folder: Path, split_file: Path, participants: Path, results: Path | None = None) -> dict:
    """The confirmatory H1 estimate of HABS and the within-participant SD of its arousal ratings.

    `results` is the output of analysis/hypotheses.py confirm, by default `folder`/results.json."""
    h1 = json.loads(Path(results or Path(folder) / "results.json").read_text(encoding="utf-8"))["h1"]
    split = json.loads(Path(split_file).read_text(encoding="utf-8"))
    trials = load_trials(Path(folder) / "sessions", split, "confirmation", participants)
    cols = ["exp_0_all_video", "arousal", "valence", "video", "emg_all_video", "order", "cohort"]
    data = add_centred(trials[trials.keep_eeg.astype(bool)].dropna(subset=cols))
    lo, hi = h1["ci"]["arousal_w"]
    return {"beta": h1["beta"]["arousal_w"], "se": (hi - lo) / (2 * Z), "sd_w": float(data.arousal_w.std()),
            "n_trials": h1["n_trials"], "n_participants": h1["n_participants"]}


def main_faced(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=DOC_FACED.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("extract", help="one table per participant in <out>/sessions")
    e.add_argument("--data", required=True, help="folder of the BIDS copy of FACED")
    e.add_argument("--out", required=True)
    e.add_argument("--settings", default=str(ROOT / "analysis" / "config" / "settings_v1.json"))
    e.add_argument("--only", nargs="*", help="participants to extract (default: all, skipping those done)")
    f = sub.add_parser("fit", help="the models, once every participant is extracted")
    f.add_argument("--out", required=True)
    f.add_argument("--habs", required=True, help="folder of the HABS confirmatory run")
    f.add_argument("--split", required=True)
    f.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    f.add_argument("--n-expected", type=int, default=123)
    a = p.parse_args(argv)
    folder = Path(a.out) / "sessions"
    folder.mkdir(parents=True, exist_ok=True)
    if a.command == "extract":
        settings = json.loads(Path(a.settings).read_text(encoding="utf-8"))["settings"]
        for pid in a.only or sorted(d.name for d in Path(a.data).glob("sub-*") if d.is_dir()):
            target = folder / f"{pid}.csv.gz"
            if target.exists() and not a.only:
                continue
            try:
                rows = extract_subject(Path(a.data), pid, settings)
                _atomic(target, lambda tmp: rows.to_csv(tmp, index=False, compression="gzip"))
                print(f"{pid}: {int(rows.keep_eeg.sum())} of {len(rows)} trials", flush=True)
            except Exception as err:                      # one unreadable recording must not stop the others
                log_failure(folder, pid, f"{type(err).__name__}: {err}")
                print(f"{pid}: FAILED {type(err).__name__}: {err}", flush=True)
        return
    tables = sorted(folder.glob("sub-*.csv.gz"))
    if len(tables) != a.n_expected:
        raise SystemExit(f"{len(tables)} participants extracted, {a.n_expected} expected: the model is run once, on all")
    trials = pd.concat([pd.read_csv(t) for t in tables], ignore_index=True)
    results = fit(trials, habs_h1(Path(a.habs), Path(a.split), Path(a.participants)))
    results = {"status": "complete", "code_version": code_version(), "n_tables": len(tables), **results}
    out = Path(a.out) / "faced.json"
    out.write_text(json.dumps(_json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {out}")


COMMANDS = {"confirm": main_confirm, "faced": main_faced}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit(f"usage: python {sys.argv[0]} {{{'|'.join(COMMANDS)}}} [options]")
    command = sys.argv.pop(1)
    sys.argv[0] = f"{sys.argv[0]} {command}"
    COMMANDS[command]()
