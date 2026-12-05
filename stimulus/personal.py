"""Q3: do brain and body follow the part of arousal that the clip sets, or the person's own part?

Each rating of an evaluation trial (cfg.eval_subset) is split into two parts, in rating points:
  clip part      what the clip makes people feel: its mean among other raters (cfg.fit_subset,
                 person-centred as in targets.clip_targets), or, with `clip_part="content"`, the
                 arousal predicted from the clip's content for themes never seen (Q1, out of fold);
  personal part  the trial's rating minus its clip part.
Both parts are centred within each person, so only within-person variation is used, as in H1.

For each signal, z-scored within person, ordinary least squares
    signal ~ clip part + personal part [+ trial order in the session]
gives two slopes, in standard deviations of the signal per rating point. Their 95 % intervals come
from a pigeonhole bootstrap: each draw resamples participants and videos together and weighs every
trial by how often its participant and its video were drawn, so that neither ~250 people nor ~250
videos are treated as 20 000 independent trials.

Decision rule, written on 18 November 2026 before any run:
  - the EEG exponent is the primary signal; other signals are secondary, and the personal slopes
    and the clip slopes are each Holm-corrected over all signals given;
  - a signal "follows the person" when the interval of its personal slope excludes 0 and its
    Holm-corrected bootstrap p is below 0.05; "follows the clip" likewise for the clip slope;
  - personal minus clip slope is reported with its interval, as a description.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from stimulus import models

KEYS = ["participant_id", "day", "start_marker"]
TEAM_SIGNALS = ("exponent", "dhr", "eda", "d_resp_rate", "d_resp_amp", "pupil")   # exponent first: primary
# Q3c: physical properties of each clip, fixed on 20 Nov 2026 before any code (stimulus/README.md)
LOWLEVEL = ("lum_mean", "lum_change", "contrast", "motion", "cuts_per_s", "loud_mean", "onset_rate")


def add_lowlevel(trials: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """The LOWLEVEL properties of each trial's clip, from clip_features.csv and clip_audio.csv."""
    clips = pd.read_csv(Path(out_dir) / "clip_features.csv").set_index("video").join(
        pd.read_csv(Path(out_dir) / "clip_audio.csv").set_index("video"), rsuffix="_audio")
    return trials.join(clips[list(LOWLEVEL)], on="video")


def team_trials(sessions: Path, split: dict, participants: Path) -> pd.DataFrame:
    """The team's confirmation trials with the signals of analysis/measures/multimodal.py, built by the team's own
    loaders (read only), so that Q3 uses exactly the trials and exclusions of H1, H3 and levels.py.

    `sessions` is the folder that holds `sessions/` (e.g. out/confirmation). Ratings are in `arousal`;
    the trial's order in the session, in `order`.
    """
    import sys
    from pathlib import Path as _P
    sys.path.insert(0, str(_P(__file__).resolve().parents[1] / "analysis"))
    import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
    import confirm
    from multimodal import add_signals
    from respiration import load_peripheral

    folder = _P(sessions) / "sessions"
    t = confirm.load_trials(folder, split, "confirmation", participants)
    t["ecg_ok"] = t.session.map(confirm.session_ecg_ok(folder)).fillna(False).astype(bool)
    t["rr_rejected_fraction"] = t.session.map(confirm.session_rr_rejected(folder))
    t, _ = add_signals(t, load_peripheral(folder))
    return t


def _within(x: pd.Series, person: pd.Series) -> pd.Series:
    return x - x.groupby(person).transform("mean")


def _zscore_within(x: pd.Series, person: pd.Series) -> pd.Series:
    sd = x.groupby(person).transform("std")
    return _within(x, person) / sd.where(sd > 0)


def decompose(trials: pd.DataFrame, clip_part: pd.Series, rating: str) -> pd.DataFrame:
    """Add `clip_part` and `personal_part` (both centred within person) to the trials.

    `clip_part` maps video -> clip value in rating points; trials of clips without a value are dropped.
    """
    d = trials.assign(_clip=trials.video.map(clip_part)).dropna(subset=["_clip", rating])
    d["clip_part"] = _within(d._clip, d.participant_id)
    d["personal_part"] = _within(d[rating] - d._clip, d.participant_id)
    return d.drop(columns="_clip")


def _wls(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    keep = w > 0
    sw = np.sqrt(w[keep])
    return np.linalg.lstsq(X[keep] * sw[:, None], y[keep] * sw, rcond=None)[0]


def slopes(d: pd.DataFrame, signal: str, order: str | None, n_boot: int, seed: int,
           covariates: tuple[str, ...] = ()) -> dict:
    """Clip and personal slopes of one signal, with pigeonhole-bootstrap intervals.

    `order` and `covariates` enter the regression centred within person."""
    extra = ([order] if order else []) + list(covariates)
    s = d.dropna(subset=[signal, "clip_part", "personal_part"] + extra).copy()
    s["_y"] = _zscore_within(s[signal], s.participant_id)
    s = s.dropna(subset=["_y"])
    X = np.column_stack([np.ones(len(s)), s.clip_part, s.personal_part]
                        + [_within(s[c].astype(float), s.participant_id) for c in extra])
    y = s._y.to_numpy()
    est = _wls(X, y, np.ones(len(s)))[1:3]

    p_idx, people = pd.factorize(s.participant_id)
    v_idx, videos = pd.factorize(s.video)
    rng = np.random.default_rng(seed)
    boot = np.empty((n_boot, 2))
    for b in range(n_boot):
        cp = np.bincount(rng.integers(0, len(people), len(people)), minlength=len(people))
        cv = np.bincount(rng.integers(0, len(videos), len(videos)), minlength=len(videos))
        boot[b] = _wls(X, y, (cp[p_idx] * cv[v_idx]).astype(float))[1:3]

    def summary(k: int, value: float) -> dict:
        draws = boot[:, k]
        p = 2 * min((draws <= 0).mean(), (draws >= 0).mean())
        return {"slope": float(value), "ci": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
                "p_boot": float(max(p, 1 / n_boot))}

    diff = boot[:, 1] - boot[:, 0]
    return {"n_trials": int(len(s)), "n_participants": int(len(people)), "n_videos": int(len(videos)),
            "clip": summary(0, est[0]), "personal": summary(1, est[1]),
            "personal_minus_clip": {"difference": float(est[1] - est[0]),
                                    "ci": [float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))]}}


def analyse(d: pd.DataFrame, signals: list[str], primary: str, order: str | None, n_boot: int, seed: int,
            covariates: tuple[str, ...] = ()) -> dict:
    """All signals, Holm correction over signals, and the verdicts of the decision rule."""
    out = {name: slopes(d, name, order, n_boot, seed, covariates) for name in signals}
    for part in ("clip", "personal"):
        adjusted = models.holm({name: r[part]["p_boot"] for name, r in out.items()})
        for name, r in out.items():
            r[part]["p_holm"] = adjusted[name]
    for name, r in out.items():
        r["role"] = "primary" if name == primary else "secondary"
        for part, key in (("personal", "follows_person"), ("clip", "follows_clip")):
            lo, hi = r[part]["ci"]
            r[key] = bool((lo > 0 or hi < 0) and r[part]["p_holm"] < 0.05)
    return out
