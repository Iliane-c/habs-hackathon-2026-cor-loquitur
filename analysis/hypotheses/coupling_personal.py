"""Does the brain-heart co-movement carry the person's part of arousal? EXPLORATORY, rule written before
the run (25 November).

    python analysis/hypotheses/coupling_personal.py        # reads out/confirmation/sessions and data/labels_train.csv

H3 is the project's only personal link: within a person, the EEG exponent follows the heart-rate change,
and the link vanishes when one person's brain is paired with another viewer's heart. Yet no single
signal follows the person's part of arousal (Q3, figure 3). The question that joins the two: on the
trials where brain and heart move together, is the person's part higher?

Trials: the H3 trials (confirm._h3_data: keep_eeg, keep_hr, ecg_ok sessions, plausible heart rates) of
the confirmation participants, with a muscle measure (emg_all_video). Rating split as in Q3
(stimulus/personal.decompose, EXPLORATION clip part of analysis/config/stimulus_v1.json): clip_part and
personal_part, in rating points, centred within the person.
Within each person, z-score the whole-scalp exponent (exp_0_all_video) e, the heart-rate change dhr h and
the muscle m; the co-movement of a trial is e*h, centred within the person.

Models (least squares, one row per trial, every term centred within the person):
  A   personal_part ~ e + h + e*h
  B   personal_part ~ e + h + e*h + m + m*h        (muscle raises the heart rate and blurs the EEG)
and the same two for clip_part, as a comparison. Intervals: 2 000 draws of the pigeonhole bootstrap of
Q3 (participants and videos resampled together, stimulus/personal.slopes).

Rule. "The co-movement carries the person's part" only if the e*h coefficient on personal_part excludes
zero, on the same side, in A AND in B. Otherwise "not shown". The clip_part coefficients, and the
difference personal minus clip of e*h, are reported without a decision.
Interpretation notes, written before:
- the per-trial exponent is noisy (split-half reliability about 0.24), so a null here is weak evidence;
- the muscle covariate is a proxy from the EEG itself, so B removes only what it sees of the muscle;
- the person's part also holds the unreliable half of a rating (analysis/readout/ceiling.py).

The output holds no value of a single participant, session or clip.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXPONENT, MUSCLE = "exp_0_all_video", "emg_all_video"
TERMS = {"A": ("e", "h", "eh"), "B": ("e", "h", "eh", "m", "mh")}


def _within(v: pd.Series, who: pd.Series) -> pd.Series:
    return v - v.groupby(who).transform("mean")


def _z(v: pd.Series, who: pd.Series) -> pd.Series:
    sd = v.groupby(who).transform("std")
    return _within(v, who) / sd.where(sd > 0)


def design(d: pd.DataFrame) -> pd.DataFrame:
    """e, h, m (z-scored within the person) and the products eh, mh, centred within the person."""
    who = d.participant_id
    out = d.assign(e=_z(d[EXPONENT], who), h=_z(d.dhr, who), m=_z(d[MUSCLE], who)).dropna(subset=["e", "h", "m"])
    who = out.participant_id
    return out.assign(eh=_within(out.e * out.h, who), mh=_within(out.m * out.h, who))


def _wls(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    keep = w > 0
    sw = np.sqrt(w[keep])
    return np.linalg.lstsq(X[keep] * sw[:, None], y[keep] * sw, rcond=None)[0]


def fit(d: pd.DataFrame, outcomes: Sequence[str], terms: Sequence[str], n_boot: int = 2000, seed: int = 0) -> dict:
    """Coefficients of `terms` on each outcome, with pigeonhole-bootstrap intervals (same draws for all)."""
    X = np.column_stack([np.ones(len(d)), *[d[t].to_numpy(float) for t in terms]])
    ys = {o: d[o].to_numpy(float) for o in outcomes}
    est = {o: _wls(X, y, np.ones(len(d)))[1:] for o, y in ys.items()}
    p_idx, people = pd.factorize(d.participant_id)
    v_idx, videos = pd.factorize(d.video)
    rng = np.random.default_rng(seed)
    boot = {o: np.empty((n_boot, len(terms))) for o in outcomes}
    for b in range(n_boot):
        cp = np.bincount(rng.integers(0, len(people), len(people)), minlength=len(people))
        cv = np.bincount(rng.integers(0, len(videos), len(videos)), minlength=len(videos))
        w = (cp[p_idx] * cv[v_idx]).astype(float)
        for o, y in ys.items():
            boot[o][b] = _wls(X, y, w)[1:]

    def ci(v):
        return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]
    out = {o: {t: {"coef": float(est[o][k]), "ci": ci(boot[o][:, k])} for k, t in enumerate(terms)} for o in outcomes}
    if {"personal_part", "clip_part"} <= set(outcomes):
        k = list(terms).index("eh")
        out["eh_personal_minus_clip"] = {"difference": float(est["personal_part"][k] - est["clip_part"][k]),
                                         "ci": ci(boot["personal_part"][:, k] - boot["clip_part"][:, k])}
    out.update(n_trials=int(len(d)), n_participants=int(len(people)), n_videos=int(len(videos)))
    return out


def verdict(results: dict) -> str:
    cis = [results[m]["personal_part"]["eh"]["ci"] for m in ("A", "B")]
    if all(c[0] > 0 for c in cis):
        return "carries the person's part (positive)"
    if all(c[1] < 0 for c in cis):
        return "carries the person's part (negative)"
    return "not shown"


def load_design(sessions: str, split_path: str, data: str) -> pd.DataFrame:
    """The H3 trials of the confirmation participants with their two parts and the design terms."""
    sys.path.insert(0, str(ROOT / "analysis"))
    import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
    sys.path.insert(0, str(ROOT))
    import confirm
    from stimulus import personal, targets
    from stimulus.config import Config
    from stimulus.tables import load_labels, load_split, rated
    cfg = Config.load(ROOT / "analysis" / "config" / "stimulus_v1.json")
    split = load_split(Path(split_path))
    labels = rated(load_labels(Path(data)), cfg.rating)
    trials = personal.team_trials(Path(sessions), split, Path(data) / "participants_train.csv")
    trials = trials.rename(columns={"arousal": cfg.rating})
    trials = trials[trials.participant_id.isin(set(split["confirmation"]))]
    h3 = confirm._h3_data(trials, EXPONENT, ()).dropna(subset=[MUSCLE])
    clip = targets.clip_targets(labels, split[cfg.fit_subset], cfg.rating, cfg.center_ratings, cfg.min_raters).target
    return design(personal.decompose(h3, clip, cfg.rating))


def main(argv: Sequence[str] | None = None) -> None:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--sessions", default=str(ROOT / "out" / "confirmation"))
    a.add_argument("--split", default=str(ROOT / "analysis" / "config" / "split_v1.json"))
    a.add_argument("--data", default=str(ROOT / "data"))
    a.add_argument("--boot", type=int, default=2000)
    a.add_argument("--out", default=str(ROOT / "out" / "reproduce" / "coupling_personal.json"))
    o = a.parse_args(argv)
    d = load_design(o.sessions, o.split, o.data)
    import confirm

    results: dict = {"exploratory": True, "written": "25 November 2026, before the run"}
    for name, terms in TERMS.items():
        results[name] = fit(d, ["personal_part", "clip_part"], terms, o.boot)
    results["rule"] = {"text": "carries the person's part only if the e*h coefficient on personal_part excludes "
                               "zero on the same side in A and in B", "verdict": verdict(results)}
    out = Path(o.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print("wrote", out, f"({results['A']['n_trials']} trials, {results['A']['n_participants']} participants)")
    for m in TERMS:
        for part in ("personal_part", "clip_part"):
            r = results[m][part]
            print(m, part, "  ".join(f"{t} {r[t]['coef']:+.4f} [{r[t]['ci'][0]:+.4f} ; {r[t]['ci'][1]:+.4f}]"
                                     for t in TERMS[m]))
        print(m, "eh personal - clip", results[m]["eh_personal_minus_clip"])
    print("verdict", results["rule"]["verdict"])


if __name__ == "__main__":
    main()
