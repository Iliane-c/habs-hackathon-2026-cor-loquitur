"""Heart -> brain: does the heartbeat-evoked potential (HEP) follow rated arousal? EXPLORATORY.

    python analysis/archive/analysis/hep.py --sessions out/confirmation --split analysis/config/split_v1.json
        --out out/confirmation/hep.json

The HEP of each trial comes from extraction/hep.py (<session>.hep.csv.gz): EEG averaged on the R peaks
of the video, mean over 250-600 ms minus -150..-50 ms. hep_fc is the mean of the frontal and
central regions, where the HEP and its arousal effect are reported (Coll et al. 2021).
Every model is the H1 model of analysis/confirm.py (fit_h1: within- and between-person arousal
and valence, C(video), EMG, order, cohort, random slope of arousal), with another outcome:
  main         hep_fc
  surrogate    heps_fc: the same measure on random instants instead of the R peaks. A heartbeat
               effect must be absent here; an effect present in both comes from the EEG itself
  cardiac      hep_fc with the same measure on the ECG (hep_ecg: the T wave, which can leak into
               the EEG) and the heart rate during the video as covariates
  regions      hep_frontal, hep_central, hep_posterior
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "analysis"))
import confirm  # noqa: E402
from confirm import COVARIATES, fit_h1, load_trials  # noqa: E402

SUFFIX = ".hep.csv.gz"
REGIONS = ("frontal", "central", "posterior")


def load_hep(sessions_dir: Path) -> pd.DataFrame:
    files = sorted(Path(sessions_dir).glob("*" + SUFFIX))
    if not files:
        raise ValueError(f"no HEP tables in {sessions_dir}")
    return pd.concat([pd.read_csv(f).assign(session=f.name.removesuffix(SUFFIX)) for f in files], ignore_index=True)


def add_hep(trials: pd.DataFrame, hep: pd.DataFrame) -> pd.DataFrame:
    """Trials with the HEP columns, matched on (session, marker), plus hep_fc and heps_fc."""
    cols = [c for c in hep if c.startswith(("hep", "heps"))]
    t = trials.merge(hep[["session", "marker", *cols]], on=["session", "marker"], how="left", validate="one_to_one")
    for k in ("hep", "heps"):
        t[f"{k}_fc"] = t[[f"{k}_frontal", f"{k}_central"]].mean(axis=1, skipna=False)
    return t


def _brief(fit: dict) -> dict:
    return {k: v for k, v in fit.items() if k != "result"}


def run(trials: pd.DataFrame) -> dict:
    data = trials.dropna(subset=["hep_fc"])
    out = {"status": "complete", "exploratory": True, "n_trials_with_hep": int(len(data)),
           "n_participants": int(data.participant_id.nunique()), "beats_per_trial": float(data.hep_n.mean())}
    out["main"] = _brief(fit_h1(data, "hep_fc"))
    out["surrogate"] = _brief(fit_h1(data, "heps_fc"))
    out["cardiac"] = _brief(fit_h1(data, "hep_fc", (*COVARIATES, "hep_ecg", "hr_video")))
    out["regions"] = {r: _brief(fit_h1(data, f"hep_{r}")) for r in REGIONS}
    return out


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sessions", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    a = p.parse_args(argv)
    folder = Path(a.sessions) / "sessions"
    trials = load_trials(folder, json.loads(Path(a.split).read_text(encoding="utf-8")), "confirmation", a.participants)
    results = {"code_version": confirm.code_version(), **run(add_hep(trials, load_hep(folder)))}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
