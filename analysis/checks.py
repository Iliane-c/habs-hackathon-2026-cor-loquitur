"""Exploratory checks of the person-level link between the EEG exponent and rated arousal.

Run after the one-shot confirmatory analysis, on the confirmation set: every number here is
exploratory. The rules below were written before any result was looked at.

1. `baseline`: is the link already there before the video? Four H1 models on the same trials
   (those with an exponent in the 5 s before the video):
     video     exponent during the video (H1 on these trials)
     pre       exponent before the video: a link here cannot be a reaction to the video
     change    exponent during the video minus before
     adjusted  exponent during the video, with the exponent before the video as a covariate
2. `eyes`: do blinks and eye movements carry the link? H1 for all electrodes and for the frontal
   ones, without and with the share of the video where the pupil was not measurable
   (1 - pupil_valid_video, a proxy of blinks and lost gaze) as a covariate, on the same trials.
3. `video_link`: is the EEG-heart link of H3 also there at the video level? One point per video:
   mean person-centred exponent against mean person-centred heart-rate change (weighted least
   squares, mean person-centred EMG as a covariate, videos with at least MIN_VIEWERS H3 trials).

    python analysis/checks.py --sessions out/confirmation --split config/split_v1.json
        --out out/confirmation/checks.json
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import confirm  # noqa: E402
from confirm import COVARIATES, fit_h1, load_trials  # noqa: E402
from levels import MIN_VIEWERS, _centred  # noqa: E402
from multimodal import add_signals  # noqa: E402
from respiration import load_peripheral  # noqa: E402

VIDEO, PRE = "exp_0_all_video", "exp_0_all_pre"


def baseline(trials: pd.DataFrame) -> dict:
    """H1 for the exponent during, before, during minus before, and during adjusted for before."""
    data = trials.dropna(subset=[VIDEO, PRE, "emg_all_pre"])
    data = data.assign(exp_change=data[VIDEO] - data[PRE])
    both = (*COVARIATES, "emg_all_pre")
    out = {"video": fit_h1(data), "pre": fit_h1(data, outcome=PRE, covariates=("emg_all_pre", "order", "C(cohort)")),
           "change": fit_h1(data, outcome="exp_change", covariates=both),
           "adjusted": fit_h1(data, covariates=(*both, PRE))}
    if len({m["n_trials"] for m in out.values()}) != 1:
        raise RuntimeError("the baseline models do not use the same trials")
    return out


def eyes(trials: pd.DataFrame) -> dict:
    """H1 (all and frontal electrodes) without and with the unmeasurable-pupil share as a covariate."""
    data = trials.dropna(subset=["blink"])
    out = {}
    for region in ("all", "frontal"):
        col, cov = f"exp_0_{region}_video", (f"emg_{region}_video", "order", "C(cohort)")
        pair = {"without": fit_h1(data, outcome=col, covariates=cov),
                "with": fit_h1(data, outcome=col, covariates=(*cov, "blink"))}
        if pair["without"]["n_trials"] != pair["with"]["n_trials"]:
            raise RuntimeError("the two eye models do not use the same trials")
        pair["change_pct"] = {e: float(100 * (1 - pair["with"]["beta"][e] / pair["without"]["beta"][e]))
                              for e in confirm.EFFECTS}
        out[region] = pair
    return out


def video_link(trials: pd.DataFrame, min_viewers: int = MIN_VIEWERS) -> dict:
    """Across videos: mean person-centred exponent ~ mean person-centred heart-rate change (WLS)."""
    data = confirm._h3_data(trials, VIDEO, COVARIATES)
    w = pd.DataFrame({"video": data.video, "exponent": _centred(data, VIDEO), "dhr": _centred(data, "dhr"),
                      "emg": _centred(data, "emg_all_video")})
    v = w.groupby("video").mean().assign(n=w.groupby("video").size())
    v = v[v.n >= min_viewers]
    res = sm.WLS(v.exponent, sm.add_constant(v[["dhr", "emg"]]), weights=v.n).fit()
    lo, hi = res.conf_int().loc["dhr"]
    return {"n_videos": int(len(v)), "n_trials": int(v.n.sum()), "beta": float(res.params["dhr"]),
            "ci": (float(lo), float(hi)), "p": float(res.pvalues["dhr"]),
            "r": float(np.corrcoef(v.exponent, v.dhr)[0, 1])}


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
    periph = load_peripheral(folder)
    trials, _ = add_signals(trials, periph)
    trials = trials.merge(periph[["session", "trial_ix", "pupil_valid_video"]], on=["session", "trial_ix"],
                          how="left", validate="one_to_one")
    trials["blink"] = 1 - trials.pupil_valid_video
    results = {"status": "partial", "exploratory": True, "code_version": confirm.code_version(),
               "min_viewers": MIN_VIEWERS}
    out = Path(a.out)

    def save():
        out.write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")

    for name, fn in (("video_link", video_link), ("baseline", baseline), ("eyes", eyes)):
        results[name] = fn(trials)
        save()
    results["status"] = "complete"
    save()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
