"""Exploratory: do oscillations or eye movements explain the links of H1 and H3?

Run after the one-shot confirmatory analysis, on the confirmation set: every number here is
exploratory. The rules below were written, and this file committed, before the measures of
extraction.extra existed for the confirmation set.

Covariate sets, all taken during the video, all electrodes:
  oscillations  power above the 1/f background in theta, alpha and beta (osc_*_all_video).
                The censored fit covers 3-30 Hz without 7-14 Hz: a change of theta or beta power
                can tilt the fitted line without any change of the background.
  eyes          blink-like events, number of saccades, their mean amplitude and the dispersion of
                the gaze (trials with at least MIN_GAZE_VALID of valid gaze and one saccade).
  both          the two sets together.
Each competing explanation predicts that the link vanishes or drops sharply once its covariates
are in the model. For each set, on the trials where its covariates exist:
  `h1`    H1 without and with the covariates
  `h3`    H3 without and with the covariates
  `gain`  the gain of the exponent over the body signals (analysis/measures/multimodal.py), without and with
Also:
  `follow`  does each covariate itself follow rated arousal within persons (the H1 model with the
            covariate as the outcome)? A covariate that does not cannot carry H1.
  `method`  H1 with the exponent of a fit that models the oscillation peaks (fooof, 3-30 Hz) in
            place of the frozen exponent, on the same trials, and the within-person correlation
            of the two exponents.

    python analysis/measures/extras.py --sessions out/confirmation --split analysis/config/split_v1.json
        --out out/confirmation/extras.json
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import confirm  # noqa: E402
from confirm import COVARIATES, fit_h1, fit_h3, load_trials  # noqa: E402
from multimodal import add_signals, joint  # noqa: E402
from respiration import load_peripheral  # noqa: E402

SUFFIX = ".extra.csv.gz"
VIDEO, FOOOF = "exp_0_all_video", "expf_all_video"
MIN_GAZE_VALID = 0.5
OSC = ("osc_theta_all_video", "osc_alpha_all_video", "osc_beta_all_video")
EYES = ("blink_n_video", "sacc_n_video", "sacc_amp_video", "gaze_disp_video")
SETS = {"oscillations": OSC, "eyes": EYES, "both": (*OSC, *EYES)}
RAW = (*OSC, *EYES, "gaze_valid_video", FOOOF)
BODY_COVARIATES = ("order", "C(cohort)")


def load_extra(sessions_dir: Path) -> pd.DataFrame:
    """All extra tables of a folder, with `session` (file stem) and `trial_ix` (row in the table)."""
    files = sorted(Path(sessions_dir).glob("*" + SUFFIX))
    if not files:
        raise ValueError(f"no extra tables in {sessions_dir}")
    return pd.concat([pd.read_csv(f).assign(session=f.name.removesuffix(SUFFIX)).rename_axis("trial_ix")
                      .reset_index() for f in files], ignore_index=True)


def add_extra(trials: pd.DataFrame, extra: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Trials with the RAW columns, and the usable counts.

    Tables are matched row by row within a session; a session whose extra table has another number
    of rows or other markers raises ValueError. The eye measures are NaN when less than
    MIN_GAZE_VALID of the gaze is valid during the video; a session without an extra table has NaN
    everywhere.
    """
    t = trials.reset_index(drop=True)
    t["trial_ix"] = t.groupby("session").cumcount()
    have = [c for c in RAW if c in extra]
    if missing := sorted(set(RAW) - set(have)):
        raise ValueError(f"extra tables without the columns {missing}")
    e = extra[["session", "trial_ix", "marker", *RAW]].rename(columns={"marker": "marker_extra"})
    n_t, n_e = t.groupby("session").size(), e.groupby("session").size()
    both = n_t.index.intersection(n_e.index)
    if bad := sorted(both[n_t[both].to_numpy() != n_e[both].to_numpy()]):
        raise ValueError(f"extra tables with another number of rows: {bad}")
    m = t.merge(e, on=["session", "trial_ix"], how="left", validate="one_to_one")
    has = m.marker_extra.notna()
    if "marker" in m and (wrong := sorted(m.session[has & (m.marker != m.marker_extra)].unique())):
        raise ValueError(f"extra tables with another marker order: {wrong}")
    seen = m.gaze_valid_video >= MIN_GAZE_VALID
    for c in EYES:
        m[c] = m[c].where(seen)
    counts = {"trials": int(len(m)), "no_extra_table": int((~has).sum()),
              "sessions_without_table": int(m.session[~has].nunique()),
              "gaze_not_valid": int((has & ~seen).sum()),
              "usable": {name: int(m[list(cols)].notna().all(axis=1).sum()) for name, cols in SETS.items()}
              | {"fooof": int(m[FOOOF].notna().sum())}}
    return m.drop(columns=["marker_extra", "gaze_valid_video"]), counts


def _change(pair: dict, value: Callable[[dict], float]) -> float:
    return float(100 * (1 - value(pair["with"]) / value(pair["without"])))


def with_without(trials: pd.DataFrame, covariates: Sequence[str]) -> dict:
    """H1, H3 and the gain of the exponent, without and with `covariates`, on the same trials."""
    data = trials.dropna(subset=list(covariates))
    both = (*COVARIATES, *covariates)
    h1 = {"without": fit_h1(data), "with": fit_h1(data, covariates=both)}
    h3 = {"without": fit_h3(data), "with": fit_h3(data, covariates=both)}
    gain = {"without": joint(data, "arousal")["exponent_gain"], "with": joint(data, "arousal", both)["exponent_gain"]}
    for name, pair in (("H1", h1), ("H3", h3)):
        if pair["without"]["n_trials"] != pair["with"]["n_trials"]:
            raise RuntimeError(f"the two {name} models do not use the same trials")
    h1["change_pct"] = _change(h1, lambda m: m["beta"]["arousal_w"])
    h3["change_pct"] = _change(h3, lambda m: m["beta"])
    gain["change_pct"] = _change(gain, lambda m: m["beta"])
    return {"n_trials_with_covariates": int(len(data)), "h1": h1, "h3": h3, "gain": gain}


def follow(trials: pd.DataFrame, columns: Sequence[str] = (*OSC, *EYES)) -> dict:
    """The H1 model with each covariate, in within-person SD units, as the outcome."""
    out = {}
    for c in columns:
        data = trials[trials.keep_eeg.astype(bool) | (c in EYES)].dropna(subset=[c, "arousal", "valence"])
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
    trials, signal_counts = add_signals(trials, load_peripheral(folder))
    trials, counts = add_extra(trials.drop(columns="trial_ix"), load_extra(folder))
    results = {"status": "partial", "exploratory": True, "code_version": confirm.code_version(),
               "min_gaze_valid": MIN_GAZE_VALID, "sets": {k: list(v) for k, v in SETS.items()},
               "counts": counts, "usable_signals": signal_counts["usable"]}
    out = Path(a.out)

    def save():
        out.write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")

    save()
    results["follow"] = follow(trials)
    save()
    results["method"] = method(trials)
    save()
    for name, cols in SETS.items():
        results[name] = with_without(trials, cols)
        save()
    results["status"] = "complete"
    save()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
