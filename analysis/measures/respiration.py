"""Exploratory: is respiration a confound of H1 (exponent ~ arousal) and H3 (exponent ~ heart-rate change)?

Run after the one-shot confirmatory analysis, on the confirmation set: every number here is
exploratory. The rules below were written before any respiration result was looked at.

1. Does breathing follow rated arousal? One H1-shaped model per respiration measure.
2. H1 and H3 refitted with and without the respiration measures as covariates, on exactly the
   same trials (those where respiration is measurable), plus the cross-pair null of H3.

Respiration measures per trial (RESP), from the <session>.periph.csv.gz tables:
    d_resp_rate      resp_rate_video - resp_rate_pre (breaths per minute)
    d_resp_amp       log(resp_amp_video / resp_amp_pre) (amplitude is in arbitrary units)
    resp_insp_video  fraction of the video spent inspiring
A trial is not used when any of them is missing, or when its breathing rate before or during the
video is outside RATE_RANGE.

    python analysis/measures/respiration.py --sessions out/confirmation --split analysis/config/split_v1.json
        --out out/confirmation/respiration.json [--n-perm 200]
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
import confirm  # noqa: E402
from confirm import COVARIATES, cross_pair_null, fit_h1, fit_h3, load_trials  # noqa: E402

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
    h1["change_pct"] = {e: _change(h1["without"]["beta"][e], h1["with"]["beta"][e]) for e in confirm.EFFECTS}
    h3 = {"without": fit_h3(data, covariates=covariates), "with": fit_h3(data, covariates=full)}
    h3["change_pct"] = _change(h3["without"]["beta"], h3["with"]["beta"])
    null = {"without": cross_pair_null(data, n_perm, seed, covariates=covariates),
            "with": cross_pair_null(data, n_perm, seed, covariates=full)}
    null["change_pct"] = _change(null["without"]["beta"], null["with"]["beta"])
    for name, pair in (("H1", h1), ("H3", h3), ("cross-pair null", null)):
        if pair["without"]["n_trials"] != pair["with"]["n_trials"]:
            raise RuntimeError(f"{name}: the two models do not use the same trials")
    return {"h1": h1, "h3": h3, "cross_pair_null": null}


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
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
    trials["ecg_ok"] = trials.session.map(confirm.session_ecg_ok(folder)).fillna(False).astype(bool)
    trials["rr_rejected_fraction"] = trials.session.map(confirm.session_rr_rejected(folder))
    trials, counts = add_respiration(trials, load_peripheral(folder))
    results = {"status": "partial", "exploratory": True, "code_version": confirm.code_version(),
               "measures": list(RESP), "rate_range": list(RATE_RANGE), "n_perm": a.n_perm, "seed": a.seed,
               "exclusions": counts}
    out = Path(a.out)

    def save():
        out.write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")

    save()
    results["resp_arousal"] = resp_arousal(trials)
    save()
    results.update(with_without(trials, a.n_perm, a.seed))
    results["status"] = "complete"
    save()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
