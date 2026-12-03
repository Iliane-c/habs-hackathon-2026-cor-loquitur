"""Exploratory: does the EEG aperiodic exponent tell rated arousal apart beyond the body signals?

The rules below were written before any result was looked at.

Signals per trial (SIGNALS), each centred per participant and divided by its pooled within-person
standard deviation on the trials of the model, so that the slopes are comparable:
    exponent     exp_0_all_video, trials with keep_eeg
    eda          log(1 + eda_scr), trials with eda_ok
    dhr          hr_video - hr_pre, with the heart-rate rules of the confirmatory analysis
    d_resp_rate, d_resp_amp   as in analysis/measures/respiration.py

Models (random intercept per participant, video fixed effect, the H1 covariates):
    rating ~ signals + C(video) + emg_all_video + order + C(cohort)
1. `single`: one model per signal, on the trials where that signal is usable.
2. `joint`: the body signals together, then with the exponent added, on the trials where every
   signal is usable. The gain of the exponent is its slope, a likelihood-ratio test and BF01.
Both are run for arousal and for valence.

    python analysis/measures/multimodal.py --sessions out/confirmation --split analysis/config/split_v1.json
        --out out/confirmation/multimodal.json

Since 25 November 2026 the pupil is not one of the signals: the organisers announced that gaze and pupil are
aligned neither with the other signals nor with the video timestamps. `add_signals` still builds the `pupil`
column (pupil_dil, when at least MIN_PUPIL_VALID of the samples are valid before and during the video) for
stimulus/ alone, whose rule of 18 November 2026 names it; no model of this file reads it.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import confirm  # noqa: E402
from confirm import COVARIATES, hr_plausible, load_trials  # noqa: E402
from respiration import add_respiration, load_peripheral  # noqa: E402

BODY = ("eda", "dhr", "d_resp_rate", "d_resp_amp")
SIGNALS = ("exponent", *BODY)
RATINGS = ("arousal", "valence")
MIN_PUPIL_VALID = 0.5
PERIPH = ("pupil_dil", "pupil_valid_pre", "pupil_valid_video", "eda_scr", "eda_ok")


def add_signals(trials: pd.DataFrame, periph: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Trials with the SIGNALS columns and `pupil` for stimulus/ (NaN when not usable), and the usable counts."""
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
    cols = [rating, "video", *signals, *map(confirm._variable, covariates)]
    data = trials if rows is None else trials[rows]
    data = standardise(data.dropna(subset=cols), signals)
    formula = f"{rating} ~ " + " + ".join([*signals, "C(video)", *covariates])
    res, ok, msgs = confirm._fit(formula, data, "1", signals)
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
        gain["bf01"] = confirm._bf01(full["result"], body["result"], full["warnings"])
    return {"body": body, "full": full, "exponent_gain": gain}


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sessions", required=True, help="folder holding sessions/")
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    a = p.parse_args(argv)
    folder = Path(a.sessions) / "sessions"
    split = json.loads(Path(a.split).read_text(encoding="utf-8"))
    trials = load_trials(folder, split, "confirmation", a.participants)
    trials["ecg_ok"] = trials.session.map(confirm.session_ecg_ok(folder)).fillna(False).astype(bool)
    trials["rr_rejected_fraction"] = trials.session.map(confirm.session_rr_rejected(folder))
    trials, counts = add_signals(trials, load_peripheral(folder))
    results = {"status": "partial", "exploratory": True, "code_version": confirm.code_version(),
               "signals": list(SIGNALS), "min_pupil_valid": MIN_PUPIL_VALID, "counts": counts}
    out = Path(a.out)

    def save():
        out.write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")

    save()
    for rating in RATINGS:
        results[rating] = {"single": single(trials, rating)}
        save()
        results[rating]["joint"] = joint(trials, rating)
        save()
    results["status"] = "complete"
    save()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
