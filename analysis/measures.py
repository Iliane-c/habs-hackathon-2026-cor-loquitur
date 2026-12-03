"""The per-trial measures beyond the exponent, and decoding arousal from them.

    python analysis/measures.py COMMAND [options]      COMMAND: respiration, multimodal, extras, decode

Each command is documented, with its rule, in its DOC_<COMMAND> string.
"""

import argparse
import functools
import json
import sys
from pathlib import Path
from typing import Sequence, Callable, Iterator

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [p for p in (str(ROOT), str(ROOT / "analysis")) if p not in sys.path]

import hypotheses  # noqa: E402
from hypotheses import COVARIATES, cross_pair_null, fit_h1, fit_h3, load_trials, hr_plausible  # noqa: E402


# ====================================================================================================
# respiration
# ====================================================================================================
DOC_RESPIRATION = """Exploratory: is respiration a confound of H1 (exponent ~ arousal) and H3 (exponent ~ heart-rate change)?

The rules below were written before any respiration result was looked at.

1. Does breathing follow rated arousal? One H1-shaped model per respiration measure.
2. H1 and H3 refitted with and without the respiration measures as covariates, on exactly the
   same trials (those where respiration is measurable), plus the cross-pair null of H3.

Respiration measures per trial (RESP), from the <session>.periph.csv.gz tables:
    d_resp_rate      resp_rate_video - resp_rate_pre (breaths per minute)
    d_resp_amp       log(resp_amp_video / resp_amp_pre) (amplitude is in arbitrary units)
    resp_insp_video  fraction of the video spent inspiring
A trial is not used when any of them is missing, or when its breathing rate before or during the
video is outside RATE_RANGE.

    python analysis/measures.py respiration --sessions out/confirmation --split analysis/config/split_v1.json
        --out out/confirmation/respiration.json [--n-perm 200]
"""


RESP = ("d_resp_rate", "d_resp_amp", "resp_insp_video")
RATE_RANGE = (6.0, 40.0)                    # plausible breaths per minute
RAW = ("resp_rate_pre", "resp_rate_video", "resp_amp_pre", "resp_amp_video", "resp_insp_video")
SUFFIX = ".periph.csv.gz"


def load_peripheral(sessions_dir: Path) -> pd.DataFrame:
    """All peripheral tables of a folder, with `session` (file stem) and `trial_ix` (row in the table)."""
    files = sorted(Path(sessions_dir).glob("*" + SUFFIX))
    if not files:
        raise ValueError(f"no peripheral tables in {sessions_dir}")
    return pd.concat([pd.read_csv(f).assign(session=f.name.removesuffix(SUFFIX)).rename_axis("trial_ix")
                      .reset_index() for f in files], ignore_index=True)


def add_respiration(trials: pd.DataFrame, periph: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Trials with the RESP columns, and the exclusion counts.

    Tables are matched row by row within a session; a session whose peripheral table has another
    number of rows or other markers raises ValueError. RESP is NaN (trial not used) when the
    session has no peripheral table, when a raw measure is missing, or when a breathing rate is
    outside RATE_RANGE.
    """
    t = trials.reset_index(drop=True)
    t["trial_ix"] = t.groupby("session").cumcount()
    p = periph[["session", "trial_ix", "marker", *RAW]].rename(columns={"marker": "marker_periph"})
    n_t, n_p = t.groupby("session").size(), p.groupby("session").size()
    both = n_t.index.intersection(n_p.index)
    if bad := sorted(both[n_t[both].to_numpy() != n_p[both].to_numpy()]):
        raise ValueError(f"peripheral tables with another number of rows: {bad}")
    m = t.merge(p, on=["session", "trial_ix"], how="left", validate="one_to_one")
    has = m.marker_periph.notna()
    if "marker" in m and (wrong := sorted(m.session[has & (m.marker != m.marker_periph)].unique())):
        raise ValueError(f"peripheral tables with another marker order: {wrong}")
    measurable = m[list(RAW)].notna().all(axis=1) & (m.resp_amp_pre > 0) & (m.resp_amp_video > 0)
    lo, hi = RATE_RANGE
    plausible = m.resp_rate_pre.between(lo, hi) & m.resp_rate_video.between(lo, hi)
    ok = has & measurable & plausible
    m["d_resp_rate"] = (m.resp_rate_video - m.resp_rate_pre).where(ok)
    m["d_resp_amp"] = np.log(m.resp_amp_video.where(ok) / m.resp_amp_pre.where(ok))
    m["resp_insp_video"] = m.resp_insp_video.where(ok)
    counts = {"trials": int(len(m)), "no_peripheral_table": int((~has).sum()),
              "not_measurable": int((has & ~measurable).sum()),
              "implausible_rate": int((has & measurable & ~plausible).sum()), "usable": int(ok.sum())}
    return m.drop(columns=["marker_periph", *(c for c in RAW if c != "resp_insp_video")]), counts


def _usable(trials: pd.DataFrame) -> pd.DataFrame:
    return trials[trials[list(RESP)].notna().all(axis=1)]


def resp_arousal(trials: pd.DataFrame) -> dict:
    """Does breathing follow rated arousal? The H1 model with each RESP measure as the outcome
    (within-person arousal and valence, video fixed effect, order and cohort; no EMG covariate)."""
    data = _usable(trials)
    return {r: fit_h1(data, outcome=r, covariates=("order", "C(cohort)")) for r in RESP}


def _change(without: float, with_: float) -> float:
    """Percent of the effect lost once respiration is in the model (negative: the effect grew)."""
    return float(100 * (1 - with_ / without)) if without else float("nan")


def with_without(trials: pd.DataFrame, n_perm: int = 200, seed: int = 0,
                 covariates: Sequence[str] = COVARIATES) -> dict:
    """H1, H3 and the cross-pair null of H3, without and with RESP as covariates, on the same trials."""
    data, full = _usable(trials), (*covariates, *RESP)
    h1 = {"without": fit_h1(data, covariates=covariates), "with": fit_h1(data, covariates=full)}
    h1["change_pct"] = {e: _change(h1["without"]["beta"][e], h1["with"]["beta"][e]) for e in hypotheses.EFFECTS}
    h3 = {"without": fit_h3(data, covariates=covariates), "with": fit_h3(data, covariates=full)}
    h3["change_pct"] = _change(h3["without"]["beta"], h3["with"]["beta"])
    null = {"without": cross_pair_null(data, n_perm, seed, covariates=covariates),
            "with": cross_pair_null(data, n_perm, seed, covariates=full)}
    null["change_pct"] = _change(null["without"]["beta"], null["with"]["beta"])
    for name, pair in (("H1", h1), ("H3", h3), ("cross-pair null", null)):
        if pair["without"]["n_trials"] != pair["with"]["n_trials"]:
            raise RuntimeError(f"{name}: the two models do not use the same trials")
    return {"h1": h1, "h3": h3, "cross_pair_null": null}


def main_respiration(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=DOC_RESPIRATION.splitlines()[0])
    p.add_argument("--sessions", required=True, help="folder holding sessions/")
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-perm", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    a = p.parse_args(argv)
    folder = Path(a.sessions) / "sessions"
    split = json.loads(Path(a.split).read_text(encoding="utf-8"))
    trials = load_trials(folder, split, "confirmation", a.participants)
    trials["ecg_ok"] = trials.session.map(hypotheses.session_ecg_ok(folder)).fillna(False).astype(bool)
    trials["rr_rejected_fraction"] = trials.session.map(hypotheses.session_rr_rejected(folder))
    trials, counts = add_respiration(trials, load_peripheral(folder))
    results = {"status": "partial", "exploratory": True, "code_version": hypotheses.code_version(),
               "measures": list(RESP), "rate_range": list(RATE_RANGE), "n_perm": a.n_perm, "seed": a.seed,
               "exclusions": counts}
    out = Path(a.out)

    def save():
        out.write_text(json.dumps(hypotheses._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")

    save()
    results["resp_arousal"] = resp_arousal(trials)
    save()
    results.update(with_without(trials, a.n_perm, a.seed))
    results["status"] = "complete"
    save()
    print(f"wrote {out}")


# ====================================================================================================
# multimodal
# ====================================================================================================
DOC_MULTIMODAL = """Exploratory: does the EEG aperiodic exponent tell rated arousal apart beyond the body signals?

The rules below were written before any result was looked at.

Signals per trial (SIGNALS), each centred per participant and divided by its pooled within-person
standard deviation on the trials of the model, so that the slopes are comparable:
    exponent     exp_0_all_video, trials with keep_eeg
    eda          log(1 + eda_scr), trials with eda_ok
    dhr          hr_video - hr_pre, with the heart-rate rules of the confirmatory analysis
    d_resp_rate, d_resp_amp   as in analysis/measures.py respiration

Models (random intercept per participant, video fixed effect, the H1 covariates):
    rating ~ signals + C(video) + emg_all_video + order + C(cohort)
1. `single`: one model per signal, on the trials where that signal is usable.
2. `joint`: the body signals together, then with the exponent added, on the trials where every
   signal is usable. The gain of the exponent is its slope, a likelihood-ratio test and BF01.
Both are run for arousal and for valence.

    python analysis/measures.py multimodal --sessions out/confirmation --split analysis/config/split_v1.json
        --out out/confirmation/multimodal.json

Since 25 November 2026 the pupil is not one of the signals: the organisers announced that gaze and pupil are
aligned neither with the other signals nor with the video timestamps. `add_signals` still builds the `pupil`
column (pupil_dil, when at least MIN_PUPIL_VALID of the samples are valid before and during the video) for
Q3 alone (analysis/readout.py), whose rule of 18 November 2026 names it; no model of this file reads it.
"""


BODY = ("eda", "dhr", "d_resp_rate", "d_resp_amp")
SIGNALS = ("exponent", *BODY)
RATINGS = ("arousal", "valence")
MIN_PUPIL_VALID = 0.5
PERIPH = ("pupil_dil", "pupil_valid_pre", "pupil_valid_video", "eda_scr", "eda_ok")


def add_signals(trials: pd.DataFrame, periph: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Trials with the SIGNALS columns and `pupil` for Q3 (NaN when not usable), and the usable counts."""
    t, resp = add_respiration(trials, periph)
    t = t.merge(periph[["session", "trial_ix", *PERIPH]], on=["session", "trial_ix"], how="left",
                validate="one_to_one")
    t["exponent"] = t.exp_0_all_video.where(t.keep_eeg.astype(bool))
    valid = (t.pupil_valid_pre >= MIN_PUPIL_VALID) & (t.pupil_valid_video >= MIN_PUPIL_VALID)
    t["pupil"] = t.pupil_dil.where(valid)
    t["eda"] = np.log1p(t.eda_scr.where(t.eda_ok.fillna(False).astype(bool)))
    heart = t.keep_hr.astype(bool) & t.ecg_ok.fillna(False).astype(bool) & hr_plausible(t)[0]
    t["dhr"] = (t.hr_video - t.hr_pre).where(heart)
    counts = {"trials": int(len(t)), "respiration": resp,
              "usable": {s: int(t[s].notna().sum()) for s in SIGNALS},
              "all_signals": int(t[list(SIGNALS)].notna().all(axis=1).sum())}
    return t.drop(columns=list(PERIPH)), counts


def standardise(data: pd.DataFrame, signals: Sequence[str]) -> pd.DataFrame:
    """Each signal centred per participant and divided by its pooled within-person SD, on these trials."""
    out = data.copy()
    for s in signals:
        w = out[s] - out.groupby("participant_id")[s].transform("mean")
        out[s] = w / w.std()
    return out


def fit_rating(trials: pd.DataFrame, signals: Sequence[str], rating: str = "arousal",
               covariates: Sequence[str] = COVARIATES, rows: pd.Series | None = None) -> dict:
    """rating ~ signals + C(video) + covariates, random intercept per participant.

    Uses the trials (`rows`, default all) with no missing value in the model columns; the signals
    are standardised on exactly these trials. Returns the slopes with 95 % CI and p, and the fit.
    """
    cols = [rating, "video", *signals, *map(hypotheses._variable, covariates)]
    data = trials if rows is None else trials[rows]
    data = standardise(data.dropna(subset=cols), signals)
    formula = f"{rating} ~ " + " + ".join([*signals, "C(video)", *covariates])
    res, ok, msgs = hypotheses._fit(formula, data, "1", signals)
    out = {"n_trials": int(len(data)), "n_participants": int(data.participant_id.nunique()),
           "formula": formula, "converged": ok, "warnings": msgs, "result": res}
    if res is None:
        nan = float("nan")
        return {**out, "beta": dict.fromkeys(signals, nan), "ci": dict.fromkeys(signals, (nan, nan)),
                "p": dict.fromkeys(signals, nan), "scale": nan}
    ci = res.conf_int()
    return {**out, "beta": {s: float(res.fe_params[s]) for s in signals},
            "ci": {s: (float(ci.loc[s, 0]), float(ci.loc[s, 1])) for s in signals},
            "p": {s: float(res.pvalues[s]) for s in signals}, "scale": float(res.scale)}


def single(trials: pd.DataFrame, rating: str = "arousal", covariates: Sequence[str] = COVARIATES) -> dict:
    """One model per signal, each on the trials where that signal is usable."""
    return {s: fit_rating(trials, [s], rating, covariates) for s in SIGNALS}


def joint(trials: pd.DataFrame, rating: str = "arousal", covariates: Sequence[str] = COVARIATES) -> dict:
    """Body signals, then body signals and the exponent, on the trials where every signal is usable."""
    rows = trials[list(SIGNALS)].notna().all(axis=1)
    body = fit_rating(trials, BODY, rating, covariates, rows)
    full = fit_rating(trials, SIGNALS, rating, covariates, rows)
    if body["n_trials"] != full["n_trials"]:
        raise RuntimeError("the two joint models do not use the same trials")
    gain = {"beta": full["beta"]["exponent"], "ci": full["ci"]["exponent"], "p": full["p"]["exponent"],
            "lr_p": float("nan"), "bf01": float("nan")}
    if body["result"] is not None and full["result"] is not None:
        gain["lr_p"] = float(chi2.sf(max(2 * (full["result"].llf - body["result"].llf), 0.0), 1))
        gain["bf01"] = hypotheses._bf01(full["result"], body["result"], full["warnings"])
    return {"body": body, "full": full, "exponent_gain": gain}


def main_multimodal(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=DOC_MULTIMODAL.splitlines()[0])
    p.add_argument("--sessions", required=True, help="folder holding sessions/")
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    a = p.parse_args(argv)
    folder = Path(a.sessions) / "sessions"
    split = json.loads(Path(a.split).read_text(encoding="utf-8"))
    trials = load_trials(folder, split, "confirmation", a.participants)
    trials["ecg_ok"] = trials.session.map(hypotheses.session_ecg_ok(folder)).fillna(False).astype(bool)
    trials["rr_rejected_fraction"] = trials.session.map(hypotheses.session_rr_rejected(folder))
    trials, counts = add_signals(trials, load_peripheral(folder))
    results = {"status": "partial", "exploratory": True, "code_version": hypotheses.code_version(),
               "signals": list(SIGNALS), "min_pupil_valid": MIN_PUPIL_VALID, "counts": counts}
    out = Path(a.out)

    def save():
        out.write_text(json.dumps(hypotheses._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")

    save()
    for rating in RATINGS:
        results[rating] = {"single": single(trials, rating)}
        save()
        results[rating]["joint"] = joint(trials, rating)
        save()
    results["status"] = "complete"
    save()
    print(f"wrote {out}")


# ====================================================================================================
# extras
# ====================================================================================================
DOC_EXTRAS = """Exploratory: do oscillations explain the links of H1 and H3?

The rules below were written, and this file committed, before the measures of
extraction.extract existed for the confirmation set.

Covariate sets, all taken during the video, all electrodes:
  oscillations  power above the 1/f background in theta, alpha and beta (osc_*_all_video).
                The censored fit covers 3-30 Hz without 7-14 Hz: a change of theta or beta power
                can tilt the fitted line without any change of the background.
Since 25 November 2026 the eye data (gaze and pupil) is not used outside Q3 (analysis/readout.py): the organisers
announced that it is aligned neither with the other signals nor with the video timestamps. The sets
`eyes` (blinks, saccades, gaze dispersion) and `both` that this file ran before that date are gone.
The competing explanation predicts that the link vanishes or drops sharply once its covariates
are in the model. On the trials where they exist:
  `h1`    H1 without and with the covariates
  `h3`    H3 without and with the covariates
  `gain`  the gain of the exponent over the body signals (analysis/measures.py multimodal), without and with
Also:
  `follow`  does each covariate itself follow rated arousal within persons (the H1 model with the
            covariate as the outcome)? A covariate that does not cannot carry H1.
  `method`  H1 with the exponent of a fit that models the oscillation peaks (fooof, 3-30 Hz) in
            place of the frozen exponent, on the same trials, and the within-person correlation
            of the two exponents.

    python analysis/measures.py extras --sessions out/confirmation --split analysis/config/split_v1.json
        --out out/confirmation/extras.json
"""


EXTRAS_SUFFIX = ".extra.csv.gz"
VIDEO, FOOOF = "exp_0_all_video", "expf_all_video"
OSC = ("osc_theta_all_video", "osc_alpha_all_video", "osc_beta_all_video")
SETS = {"oscillations": OSC}
EXTRAS_RAW = (*OSC, FOOOF)
BODY_COVARIATES = ("order", "C(cohort)")


def load_extra(sessions_dir: Path) -> pd.DataFrame:
    """All extra tables of a folder, with `session` (file stem) and `trial_ix` (row in the table)."""
    files = sorted(Path(sessions_dir).glob("*" + EXTRAS_SUFFIX))
    if not files:
        raise ValueError(f"no extra tables in {sessions_dir}")
    return pd.concat([pd.read_csv(f).assign(session=f.name.removesuffix(EXTRAS_SUFFIX)).rename_axis("trial_ix")
                      .reset_index() for f in files], ignore_index=True)


def add_extra(trials: pd.DataFrame, extra: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Trials with the RAW columns, and the usable counts.

    Tables are matched row by row within a session; a session whose extra table has another number
    of rows or other markers raises ValueError; a session without an extra table has NaN everywhere.
    """
    t = trials.reset_index(drop=True)
    t["trial_ix"] = t.groupby("session").cumcount()
    have = [c for c in EXTRAS_RAW if c in extra]
    if missing := sorted(set(EXTRAS_RAW) - set(have)):
        raise ValueError(f"extra tables without the columns {missing}")
    e = extra[["session", "trial_ix", "marker", *EXTRAS_RAW]].rename(columns={"marker": "marker_extra"})
    n_t, n_e = t.groupby("session").size(), e.groupby("session").size()
    both = n_t.index.intersection(n_e.index)
    if bad := sorted(both[n_t[both].to_numpy() != n_e[both].to_numpy()]):
        raise ValueError(f"extra tables with another number of rows: {bad}")
    m = t.merge(e, on=["session", "trial_ix"], how="left", validate="one_to_one")
    has = m.marker_extra.notna()
    if "marker" in m and (wrong := sorted(m.session[has & (m.marker != m.marker_extra)].unique())):
        raise ValueError(f"extra tables with another marker order: {wrong}")
    counts = {"trials": int(len(m)), "no_extra_table": int((~has).sum()),
              "sessions_without_table": int(m.session[~has].nunique()),
              "usable": {name: int(m[list(cols)].notna().all(axis=1).sum()) for name, cols in SETS.items()}
              | {"fooof": int(m[FOOOF].notna().sum())}}
    return m.drop(columns="marker_extra"), counts


def _change_extras(pair: dict, value: Callable[[dict], float]) -> float:
    return float(100 * (1 - value(pair["with"]) / value(pair["without"])))


def with_without_extras(trials: pd.DataFrame, covariates: Sequence[str]) -> dict:
    """H1, H3 and the gain of the exponent, without and with `covariates`, on the same trials."""
    data = trials.dropna(subset=list(covariates))
    both = (*COVARIATES, *covariates)
    h1 = {"without": fit_h1(data), "with": fit_h1(data, covariates=both)}
    h3 = {"without": fit_h3(data), "with": fit_h3(data, covariates=both)}
    gain = {"without": joint(data, "arousal")["exponent_gain"], "with": joint(data, "arousal", both)["exponent_gain"]}
    for name, pair in (("H1", h1), ("H3", h3)):
        if pair["without"]["n_trials"] != pair["with"]["n_trials"]:
            raise RuntimeError(f"the two {name} models do not use the same trials")
    h1["change_pct"] = _change_extras(h1, lambda m: m["beta"]["arousal_w"])
    h3["change_pct"] = _change_extras(h3, lambda m: m["beta"])
    gain["change_pct"] = _change_extras(gain, lambda m: m["beta"])
    return {"n_trials_with_covariates": int(len(data)), "h1": h1, "h3": h3, "gain": gain}


def follow(trials: pd.DataFrame, columns: Sequence[str] = OSC) -> dict:
    """The H1 model with each covariate, in within-person SD units, as the outcome."""
    out = {}
    for c in columns:
        data = trials[trials.keep_eeg.astype(bool)].dropna(subset=[c, "arousal", "valence"])
        data = data.assign(keep_eeg=True)
        sd = float((data[c] - data.groupby("participant_id")[c].transform("mean")).std())
        out[c] = {**fit_h1(data.assign(**{c: data[c] / sd}), outcome=c, covariates=BODY_COVARIATES), "signal_sd": sd}
    return out


def method(trials: pd.DataFrame) -> dict:
    """H1 with the frozen exponent and with the fooof exponent, on the trials that have both."""
    data = trials[trials.keep_eeg.astype(bool)].dropna(subset=[VIDEO, FOOOF])
    out = {"frozen": fit_h1(data), "fooof": fit_h1(data, outcome=FOOOF)}
    if out["frozen"]["n_trials"] != out["fooof"]["n_trials"]:
        raise RuntimeError("the two exponents are not compared on the same trials")
    w = data[[VIDEO, FOOOF]] - data.groupby("participant_id")[[VIDEO, FOOOF]].transform("mean")
    out["r_within"] = float(np.corrcoef(w[VIDEO], w[FOOOF])[0, 1])
    return out


def main_extras(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=DOC_EXTRAS.splitlines()[0])
    p.add_argument("--sessions", required=True, help="folder holding sessions/")
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    a = p.parse_args(argv)
    folder = Path(a.sessions) / "sessions"
    split = json.loads(Path(a.split).read_text(encoding="utf-8"))
    trials = load_trials(folder, split, "confirmation", a.participants)
    trials["ecg_ok"] = trials.session.map(hypotheses.session_ecg_ok(folder)).fillna(False).astype(bool)
    trials["rr_rejected_fraction"] = trials.session.map(hypotheses.session_rr_rejected(folder))
    trials, signal_counts = add_signals(trials, load_peripheral(folder))
    trials, counts = add_extra(trials.drop(columns="trial_ix"), load_extra(folder))
    results = {"status": "partial", "exploratory": True, "code_version": hypotheses.code_version(),
               "sets": {k: list(v) for k, v in SETS.items()},
               "counts": counts, "usable_signals": signal_counts["usable"]}
    out = Path(a.out)

    def save():
        out.write_text(json.dumps(hypotheses._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")

    save()
    results["follow"] = follow(trials)
    save()
    results["method"] = method(trials)
    save()
    for name, cols in SETS.items():
        results[name] = with_without_extras(trials, cols)
        save()
    results["status"] = "complete"
    save()
    print(f"wrote {out}")


# ====================================================================================================
# decode
# ====================================================================================================
DOC_DECODE = """Exploratory: how well can rated arousal be predicted, once every leak is closed?

The rules below were written before any score was looked at. Nothing is tuned: no
feature selection, no hyperparameter search, so no inner validation is needed.

Target (as in the organisers' starting notebook): is the video rated above the participant's own
median arousal? Classes are balanced by construction and the tendency to rate high or low is
removed. The scores of the models are also correlated with the person-centred rating.

Feature sets (each on its own complete trials, and all of them on their common trials):
  heart_eda       heart-rate change and skin conductance response: the starting notebook's signals
  body            heart_eda plus the change of breathing rate and amplitude
  aperiodic       exponent and offset of the EEG, frontal, central and posterior
  band            log power in theta, alpha, beta, per region                          [extraction.extract]
  band_corrected  the same above the 1/f background                                    [extraction.extract]
  eeg             aperiodic + band_corrected;  all = body + eeg
Since 25 November 2026 the eye data (gaze and pupil) is not used outside Q3 (analysis/readout.py): the organisers
announced that it is aligned neither with the other signals nor with the video timestamps. The pupil
left `body` and the set `eyes` (blinks, saccades, gaze dispersion) is gone.
A set whose columns are missing (extraction.extract not run) is skipped.

Two protocols:
  personal  features z-scored within each participant (no rating used), target above the
            participant's median. This is the protocol that answers the question.
  naive     raw features, target above the median of everybody. What a careless pipeline does.
Three splits, 5 groups each:
  mixed                trials shuffled: participants and videos are on both sides (the leak)
  participants         whole participants left out
  participants_videos  test trials have a participant and a video that training never saw
Two models, fixed: logistic regression (C = 1) and gradient boosting (scikit-learn defaults), both
with balanced class weights, as in the starting notebook, so that 0.5 is the right threshold.
References: the majority class (always 0.5 in balanced accuracy), and `video`, the mean
person-centred rating that the training participants gave to the video (no physiology at all;
empty when the video is left out), alone and added to `all`.

Reported: balanced accuracy with a 95 % interval from resampling participants, AUC, the mean
per-participant AUC, the correlation with the person-centred rating, and for the logistic model
under `personal` a permutation p-value on the AUC (ratings shuffled within each participant).
The AUC is computed inside each test fold and averaged (weighted by the size of the fold): each
fold has its own model, and ranking the probabilities of different models together gives an AUC
away from 0.5 even without any information (seen on the first pass, where the video reference
scored 0.52 on videos it had never seen). The pooled value is kept as `auc_pooled`.
Expected from the literature (docs/STATE_OF_THE_ART.md, part 7): 0.50 to 0.58 for physiology. A
higher score is to be treated as a suspected leak first.

    python analysis/measures.py decode --sessions out/confirmation --split analysis/config/split_v1.json
        --out out/confirmation/decode.json
"""


K = 5
REGIONS = ("frontal", "central", "posterior")
BANDS = ("theta", "alpha", "beta")
APERIODIC = tuple(f"{k}_0_{r}_video" for k in ("exp", "off") for r in REGIONS)
BAND = tuple(f"pow_{b}_{r}_video" for b in BANDS for r in REGIONS)
BAND_CORRECTED = tuple(f"osc_{b}_{r}_video" for b in BANDS for r in REGIONS)
# The eye measures no code reads any more (see the module docstring); tests check that no set holds them.
EYE_DATA = ("pupil", "blink_n_video", "sacc_n_video", "sacc_amp_video", "gaze_disp_video")
DECODE_SETS = {"heart_eda": ("dhr", "eda"), "body": BODY, "aperiodic": APERIODIC, "band": BAND,
        "band_corrected": BAND_CORRECTED, "eeg": (*APERIODIC, *BAND_CORRECTED),
        "all": (*BODY, *APERIODIC, *BAND_CORRECTED)}
SCHEMES = ("mixed", "participants", "participants_videos")
# The trials the models score were chosen before 25 November 2026, among others with valid eye measures. Their
# list (session, marker) was frozen on 3 December 2026 from the tables of that code (commit 716f7be), so that
# the scored trials, hence every score of the model, stay the same while no code reads the eyes.
TRIAL_SELECTION = ROOT / "analysis" / "config" / "trial_selection_v1.csv.gz"


@functools.lru_cache(maxsize=1)
def _selection() -> pd.MultiIndex:
    return pd.MultiIndex.from_frame(pd.read_csv(TRIAL_SELECTION, dtype={"session": str, "marker": int}))


def selected(table: pd.DataFrame) -> np.ndarray:
    """Whether each trial of `table` is in the frozen selection (TRIAL_SELECTION)."""
    return pd.MultiIndex.from_frame(table[["session", "marker"]].astype({"marker": int})).isin(_selection())


def scored_rows(table: pd.DataFrame, first=(), more=()) -> np.ndarray:
    """The trials a model scores: in the frozen selection, with `first`, the columns of `all` that `table`
    holds and `more` all known."""
    cols = [*dict.fromkeys([*first, *(c for c in DECODE_SETS["all"] if c in table.columns), *more])]
    return table[cols].notna().all(axis=1).to_numpy() & selected(table)
MODELS = ("logistic", "boosting")
VIDEO = "video_ref"
MIN_TRIALS_AUC = 10             # a participant needs this many test trials, and both classes, for an AUC


def add_target(trials: pd.DataFrame) -> pd.DataFrame:
    """`y` (above the participant's median arousal), `y_global` (above everybody's median) and
    `arousal_c` (arousal minus the participant's mean); NaN without a rating."""
    t = trials.copy()
    rated = t.arousal.notna()
    by = t.groupby("participant_id").arousal
    t["y"] = (t.arousal > by.transform("median")).astype(float).where(rated)
    t["y_global"] = (t.arousal > t.arousal.median()).astype(float).where(rated)
    t["arousal_c"] = t.arousal - by.transform("mean")
    return t


def centre(data: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Each column z-scored within its participant; a constant column becomes 0."""
    out = data.copy()
    g = out.groupby("participant_id")[list(columns)]
    sd = g.transform("std").replace(0.0, np.nan)
    out[list(columns)] = ((out[list(columns)] - g.transform("mean")) / sd).fillna(0.0)
    return out


def _groups(labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Each distinct label put in one of K groups of nearly equal size, at random."""
    unique = pd.unique(labels)
    order = rng.permutation(len(unique))
    return pd.Series(order % K, index=unique).reindex(labels).to_numpy()


def splits(scheme: str, participants: np.ndarray, videos: np.ndarray, y: np.ndarray,
           seed: int = 0) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """(train, test) row indices; every row is tested exactly once."""
    rng = np.random.default_rng(seed)
    rows = np.arange(len(y))
    if scheme == "mixed":
        yield from StratifiedKFold(K, shuffle=True, random_state=seed).split(rows, y)
        return
    pg = _groups(participants, rng)
    if scheme == "participants":
        for i in range(K):
            yield rows[pg != i], rows[pg == i]
        return
    if scheme != "participants_videos":
        raise ValueError(f"unknown scheme {scheme!r}")
    vg = _groups(videos, rng)
    for i in range(K):
        for j in range(K):
            test = (pg == i) & (vg == j)
            if test.any():
                yield rows[(pg != i) & (vg != j)], rows[test]


def fold_ids(scheme: str, participants: np.ndarray, videos: np.ndarray, y: np.ndarray, seed: int = 0) -> np.ndarray:
    """The index of the test fold of every row, for the same arguments as `splits`."""
    out = np.full(len(y), -1)
    for i, (_, test) in enumerate(splits(scheme, participants, videos, y, seed)):
        out[test] = i
    return out


def fold_auc(y: np.ndarray, proba: np.ndarray, fold: np.ndarray) -> float:
    """Mean of the AUC of each fold, weighted by its size; folds with a single class are left out."""
    total, weight = 0.0, 0
    for f in np.unique(fold):
        m = fold == f
        if 0 < y[m].sum() < m.sum():
            total, weight = total + m.sum() * roc_auc_score(y[m], proba[m]), weight + m.sum()
    return float(total / weight) if weight else float("nan")


def _model(name: str):
    if name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced"))
    if name == "boosting":
        return HistGradientBoostingClassifier(random_state=0, class_weight="balanced")
    raise ValueError(f"unknown model {name!r}")


def predict(data: pd.DataFrame, features: Sequence[str], scheme: str, model: str = "logistic",
            target: str = "y", seed: int = 0, y: np.ndarray | None = None,
            rating: np.ndarray | None = None) -> np.ndarray:
    """Out-of-fold probability of the high class for every row.

    With VIDEO among the features, that column is rebuilt in every fold from the training rows:
    the mean person-centred rating of the video (0 for a video training never saw). `y` and
    `rating` override the target and the person-centred rating (for the permutation test).
    """
    y = data[target].to_numpy(float) if y is None else y
    rating = data.arousal_c.to_numpy(float) if rating is None else rating
    plain = [f for f in features if f != VIDEO]
    x = data[plain].to_numpy(float)
    videos, participants = data.video.to_numpy(), data.participant_id.to_numpy()
    out = np.full(len(y), np.nan)
    for train, test in splits(scheme, participants, videos, y, seed):
        xtr, xte = x[train], x[test]
        if VIDEO in features:
            means = pd.Series(rating[train]).groupby(videos[train]).mean()
            ref = lambda rows: means.reindex(videos[rows]).fillna(0.0).to_numpy()[:, None]  # noqa: E731
            xtr, xte = np.hstack([xtr, ref(train)]), np.hstack([xte, ref(test)])
        if len(np.unique(y[train])) < 2 or np.ptp(xtr, axis=0).max() == 0:
            out[test] = 0.5                              # nothing to learn from: the trivial answer
            continue
        out[test] = _model(model).fit(xtr, y[train]).predict_proba(xte)[:, 1]
    return out


def _balanced(y: np.ndarray, hit: np.ndarray, weights: np.ndarray | None = None) -> float:
    w = np.ones(len(y)) if weights is None else weights
    pos, neg = w @ (y == 1), w @ (y == 0)
    return float(0.5 * (w @ (hit & (y == 1)) / pos + w @ (hit & (y == 0)) / neg))


def score(y: np.ndarray, proba: np.ndarray, participants: np.ndarray, rating: np.ndarray,
          n_boot: int = 2000, seed: int = 0, fold: np.ndarray | None = None) -> dict:
    """Balanced accuracy (interval from resampling participants), AUC, per-participant AUC,
    correlation of the score with the person-centred rating, accuracy of the majority class.
    With `fold` (the test fold of every row), `auc` is the fold-wise AUC; without it, the pooled one."""
    hit = (proba > 0.5) == (y == 1)
    codes, ids = pd.factorize(participants)
    stats = np.stack([np.bincount(codes, (y == c) * w, len(ids)) for c in (1, 0) for w in (hit, 1.0)])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), (n_boot, len(ids)))
    tp, pos, tn, neg = (stats[k][draws].sum(axis=1) for k in range(4))
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = 0.5 * (tp / pos + tn / neg)
    per = []
    for c in range(len(ids)):
        m = codes == c
        if m.sum() >= MIN_TRIALS_AUC and 0 < y[m].sum() < m.sum():
            per.append(roc_auc_score(y[m], proba[m]))
    per = np.asarray(per)
    pooled = float(roc_auc_score(y, proba)) if 0 < y.sum() < len(y) else float("nan")
    return {"n_trials": int(len(y)), "n_participants": int(len(ids)), "share_high": float(y.mean()),
            "balanced_accuracy": _balanced(y, hit),
            "ci": tuple(float(v) for v in np.nanpercentile(boot, [2.5, 97.5])),
            "auc": pooled if fold is None else fold_auc(y, proba, fold), "auc_pooled": pooled,
            "auc_per_participant": {"mean": float(per.mean()) if per.size else float("nan"), "n": int(per.size),
                                    "share_above_half": float((per > 0.5).mean()) if per.size else float("nan")},
            "r_rating": float(np.corrcoef(proba, rating)[0, 1]) if np.ptp(proba) > 0 else 0.0,
            "majority_accuracy": float(max(y.mean(), 1 - y.mean()))}


def permutation_p(data: pd.DataFrame, features: Sequence[str], scheme: str, observed: float, n_perm: int,
                  seed: int = 0) -> float:
    """Share of permutations (ratings shuffled within each participant) reaching the observed
    fold-wise AUC, with the logistic model: (1 + count) / (n_perm + 1).

    The AUC is used because it does not depend on a threshold: under permutation the model answers
    almost the same probability everywhere, and the balanced accuracy is then stuck at 0.5 exactly.
    """
    rng = np.random.default_rng(seed)
    y, rating = data.y.to_numpy(float), data.arousal_c.to_numpy(float)
    codes = pd.factorize(data.participant_id)[0]
    index = [np.flatnonzero(codes == c) for c in range(codes.max() + 1)]
    fold = fold_ids(scheme, data.participant_id.to_numpy(), data.video.to_numpy(), y, seed)
    count = 0
    for _ in range(n_perm):
        order = np.arange(len(y))
        for rows in index:
            order[rows] = rng.permutation(rows)
        proba = predict(data, features, scheme, "logistic", seed=seed, y=y[order], rating=rating[order])
        count += fold_auc(y[order], proba, fold) >= observed
    return float((1 + count) / (n_perm + 1))


def evaluate(trials: pd.DataFrame, features: Sequence[str], protocol: str = "personal",
             schemes: Sequence[str] = SCHEMES, models: Sequence[str] = MODELS, n_perm: int = 0,
             n_boot: int = 2000, seed: int = 0) -> dict:
    """Scores of one feature set under one protocol, for every split and model."""
    if protocol not in ("personal", "naive"):
        raise ValueError(f"unknown protocol {protocol!r}")
    plain = [f for f in features if f != VIDEO]
    target = "y" if protocol == "personal" else "y_global"
    data = trials.dropna(subset=[*plain, "y", "arousal_c", "video"]).reset_index(drop=True)
    if protocol == "personal":
        data = centre(data, plain)
    y, rating, who = data[target].to_numpy(float), data.arousal_c.to_numpy(float), data.participant_id.to_numpy()
    out = {}
    for scheme in schemes:
        out[scheme] = {}
        fold = fold_ids(scheme, who, data.video.to_numpy(), y, seed)
        for model in models:
            proba = predict(data, features, scheme, model, target, seed)
            res = score(y, proba, who, rating, n_boot, seed, fold)
            if n_perm and protocol == "personal" and model == "logistic" and scheme != "mixed":
                res["p_perm"] = permutation_p(data, features, scheme, res["auc"], n_perm, seed)
            out[scheme][model] = res
    return out


def available(trials: pd.DataFrame) -> dict:
    """The feature sets whose columns all exist and hold at least one value."""
    return {name: cols for name, cols in DECODE_SETS.items()
            if all(c in trials and trials[c].notna().any() for c in cols)}


def run(trials: pd.DataFrame, n_perm: int = 0, n_boot: int = 2000, seed: int = 0, save=lambda r: None) -> dict:
    """Every feature set, on its own trials and on the common trials, plus the references."""
    sets = available(trials)
    union = sorted({c for cols in sets.values() for c in cols})
    common = trials.dropna(subset=union)
    results = {"sets": {k: list(v) for k, v in sets.items()}, "skipped": sorted(set(DECODE_SETS) - set(sets)),
               "n_trials_common": int(common.dropna(subset=["y"]).shape[0]), "own": {}, "common": {}, "naive": {},
               "video": {}}
    largest = max(sets, key=lambda k: len(sets[k]))
    for name, cols in sets.items():
        results["own"][name] = evaluate(trials, cols, n_perm=n_perm, n_boot=n_boot, seed=seed)
        save(results)
        results["common"][name] = evaluate(common, cols, n_boot=n_boot, seed=seed)
        results["naive"][name] = evaluate(common, cols, "naive", ("mixed", "participants"), n_boot=n_boot, seed=seed)
        save(results)
    for name, cols in (("video", (VIDEO,)), (f"video+{largest}", (VIDEO, *sets[largest]))):
        results["video"][name] = evaluate(common, cols, schemes=("mixed", "participants", "participants_videos"),
                                          n_boot=n_boot, seed=seed)
        save(results)
    return results


def prepare(sessions: str, split_file: str, participants: str, no_extra: bool = False,
            subset: str = "confirmation") -> tuple[pd.DataFrame, dict | None]:
    """The trials of a subset (confirmation by default) with every signal and the target, and the counts of
    the extraction.extract merge."""
    folder = Path(sessions) / "sessions"
    split = json.loads(Path(split_file).read_text(encoding="utf-8"))
    trials = load_trials(folder, split, subset, participants)
    trials["ecg_ok"] = trials.session.map(hypotheses.session_ecg_ok(folder)).fillna(False).astype(bool)
    trials["rr_rejected_fraction"] = trials.session.map(hypotheses.session_rr_rejected(folder))
    trials, _ = add_signals(trials, load_peripheral(folder))
    counts = None
    if not no_extra:
        extra = load_extra(folder)
        trials, counts = add_extra(trials.drop(columns="trial_ix"), extra)
        regional = [c for c in (*BAND, *BAND_CORRECTED) if c in extra]
        trials = trials.merge(extra[["session", "trial_ix", *regional]], on=["session", "trial_ix"], how="left",
                              validate="one_to_one")
    eeg = [c for c in (*APERIODIC, *BAND, *BAND_CORRECTED) if c in trials]
    trials[eeg] = trials[eeg].where(trials.keep_eeg.astype(bool), np.nan)
    return add_target(trials), counts


def shift(proba: np.ndarray, participants: np.ndarray) -> np.ndarray:
    """Each probability minus the median probability of its group (participant or session), plus 0.5."""
    p = pd.Series(np.asarray(proba, float))
    return (p - p.groupby(np.asarray(participants)).transform("median") + 0.5).to_numpy()


def main_decode(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=DOC_DECODE.splitlines()[0])
    p.add_argument("--sessions", required=True, help="folder holding sessions/")
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-perm", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-extra", action="store_true", help="skip the extraction.extract tables (sets marked [extraction.extract])")
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    a = p.parse_args(argv)
    trials, counts = prepare(a.sessions, a.split, a.participants, a.no_extra)
    head = {"status": "partial", "exploratory": True, "code_version": hypotheses.code_version(), "k": K,
            "n_perm": a.n_perm, "seed": a.seed, "extra_counts": counts, "no_extra": a.no_extra}
    out = Path(a.out)

    def save(results, status="partial"):
        out.write_text(json.dumps(hypotheses._json_safe({**head, "status": status, **results}), indent=1,
                                  allow_nan=False), encoding="utf-8")

    save(run(trials, a.n_perm, seed=a.seed, save=save), "complete")
    print(f"wrote {out}")


COMMANDS = {"respiration": main_respiration, "multimodal": main_multimodal, "extras": main_extras,
            "decode": main_decode}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit(f"usage: python {sys.argv[0]} {{{'|'.join(COMMANDS)}}} [options]")
    command = sys.argv.pop(1)
    sys.argv[0] = f"{sys.argv[0]} {command}"
    COMMANDS[command]()
