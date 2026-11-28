"""Exploratory: at which level do the signals follow rated arousal — the video, or the person?

Run after the one-shot confirmatory analysis, on the confirmation set: every number here is
exploratory. The rules below were written before any result was looked at.

A. Two levels, for each signal of analysis/measures/multimodal.py (in within-person SD units):
   `video_level`   one point per video: the mean over its viewers of the person-centred signal
                   against the mean person-centred arousal and valence (weighted least squares,
                   weights = number of trials; videos with fewer than MIN_VIEWERS trials are left
                   out). This is what a video does to everyone. For the exponent the mean
                   person-centred EMG is a covariate. The pupil is confounded with the luminance
                   of the video at this level.
   `person_level`  the H1 model with the signal as the outcome: video fixed effect, so only the
                   departure of a person from the other viewers of the video is left.
B. `variance_parts`: share of the rating variance due to the participant, the video and the rest
   (crossed random effects, Henderson's method 3).
C. `regions`: H1 and the gain of the exponent over the body signals, with the frontal, central
   and posterior exponents.

    python analysis/readout/levels.py --sessions out/confirmation --split analysis/config/split_v1.json
        --out out/confirmation/levels.json
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import confirm  # noqa: E402
from confirm import fit_h1, load_trials  # noqa: E402
from multimodal import RATINGS, SIGNALS, add_signals, joint  # noqa: E402
from respiration import load_peripheral  # noqa: E402

MIN_VIEWERS = 20
REGIONS = ("frontal", "central", "posterior")
BODY_COVARIATES = ("order", "C(cohort)")


def _centred(data: pd.DataFrame, col: str) -> pd.Series:
    return data[col] - data.groupby("participant_id")[col].transform("mean")


def video_level(trials: pd.DataFrame, signal: str, min_viewers: int = MIN_VIEWERS) -> dict:
    """Across videos: mean person-centred signal ~ mean person-centred arousal + valence (WLS)."""
    extra = ["emg_all_video"] if signal == "exponent" else []
    data = trials.dropna(subset=[signal, "video", *RATINGS, *extra])
    sd = float(_centred(data, signal).std())
    w = pd.DataFrame({"video": data.video, "signal": _centred(data, signal) / sd,
                      **{c: _centred(data, c) for c in (*RATINGS, *extra)}})
    v = w.groupby("video").mean().assign(n=w.groupby("video").size())
    v = v[v.n >= min_viewers]
    res = sm.WLS(v.signal, sm.add_constant(v[[*RATINGS, *extra]]), weights=v.n).fit()
    ci = res.conf_int()
    return {"n_videos": int(len(v)), "n_trials": int(v.n.sum()), "signal_sd": sd,
            "beta": {r: float(res.params[r]) for r in RATINGS},
            "ci": {r: (float(ci.loc[r, 0]), float(ci.loc[r, 1])) for r in RATINGS},
            "p": {r: float(res.pvalues[r]) for r in RATINGS},
            "r_arousal": float(np.corrcoef(v.signal, v.arousal)[0, 1]), "r2": float(res.rsquared)}


def person_level(trials: pd.DataFrame, signal: str) -> dict:
    """The H1 model with the signal (in within-person SD units) as the outcome, video fixed effect."""
    if signal == "exponent":
        data, covariates = trials, confirm.COVARIATES
    else:                                   # body signals do not need a usable EEG trial
        data, covariates = trials.assign(keep_eeg=True), BODY_COVARIATES
    data = data.dropna(subset=[signal, *RATINGS])
    sd = float(_centred(data, signal).std())
    return {**fit_h1(data.assign(**{signal: data[signal] / sd}), outcome=signal, covariates=covariates),
            "signal_sd": sd}


def variance_parts(trials: pd.DataFrame, rating: str = "arousal") -> dict:
    """Variance of a rating split into participant, video and residual (crossed random effects).

    Henderson's method 3: the residual variance comes from the fit with both sets of fixed
    effects; the video (participant) variance from what the participant-only (video-only) fit
    leaves over, using E[SSE] = (N - I) s2_e + (N - sum_i sum_j n_ij^2 / n_i.) s2_video.
    """
    d = trials.dropna(subset=[rating, "video"])
    y = d[rating].to_numpy(float)
    p, v = pd.factorize(d.participant_id)[0], pd.factorize(d.video)[0]
    n, n_p, n_v = len(y), p.max() + 1, v.max() + 1

    def sse(*codes):
        x = np.hstack([np.eye(c.max() + 1)[c] for c in codes])
        fitted = x @ np.linalg.lstsq(x, y, rcond=None)[0]
        return float(np.sum((y - fitted) ** 2)), int(np.linalg.matrix_rank(x))

    sse_pv, rank = sse(p, v)
    s2_e = sse_pv / (n - rank)
    cells = pd.crosstab(p, v).to_numpy(float)
    k_v = n - float(np.sum(cells ** 2 / cells.sum(axis=1, keepdims=True)))
    k_p = n - float(np.sum(cells ** 2 / cells.sum(axis=0, keepdims=True)))
    s2_v = max((sse(p)[0] - (n - n_p) * s2_e) / k_v, 0.0)
    s2_p = max((sse(v)[0] - (n - n_v) * s2_e) / k_p, 0.0)
    total = s2_p + s2_v + s2_e
    return {"n_trials": int(n), "n_participants": int(n_p), "n_videos": int(n_v),
            "variance": {"participant": s2_p, "video": s2_v, "residual": s2_e},
            "share": {"participant": s2_p / total, "video": s2_v / total, "residual": s2_e / total}}


def regions(trials: pd.DataFrame, names: Sequence[str] = REGIONS) -> dict:
    """H1 and the gain of the exponent over the body signals, for each regional exponent."""
    out = {}
    for r in names:
        col, cov = f"exp_0_{r}_video", (f"emg_{r}_video", "order", "C(cohort)")
        t = trials.assign(exponent=trials[col].where(trials.keep_eeg.astype(bool)))
        out[r] = {"h1": fit_h1(trials, outcome=col, covariates=cov),
                  "gain": {rating: joint(t, rating, cov)["exponent_gain"] for rating in RATINGS}}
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
    trials, counts = add_signals(trials, load_peripheral(folder))
    results = {"status": "partial", "exploratory": True, "code_version": confirm.code_version(),
               "min_viewers": MIN_VIEWERS, "counts": counts,
               "variance_parts": {r: variance_parts(trials, r) for r in RATINGS}}
    out = Path(a.out)

    def save():
        out.write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")

    save()
    results["video_level"] = {s: video_level(trials, s) for s in SIGNALS}
    save()
    results["person_level"] = {}
    for s in SIGNALS:
        results["person_level"][s] = person_level(trials, s)
        save()
    results["regions"] = regions(trials)
    results["status"] = "complete"
    save()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
