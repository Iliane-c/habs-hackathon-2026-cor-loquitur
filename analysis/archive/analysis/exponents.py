"""Do the 1/f exponents of the brain and the heart move together, and does it change with arousal? EXPLORATORY.

    python analysis/archive/analysis/exponents.py --sessions out/confirmation --split analysis/config/split_v1.json
        --out out/confirmation/exponents.json

Cardiac exponent: the plausible R-R intervals (extraction.signals RR_MIN..RR_MAX) of <session>.beats.npy,
placed at the second beat of each interval, interpolated at 4 Hz, Welch spectrum (Hann segments of
up to BLOCK_S, linear detrend), minus the slope of log10 power on log10 frequency over BAND
(0.02-0.15 Hz: below the respiratory peak, and reachable on 3 minutes). NaN when the plausible
intervals cover less than MIN_COVER of the window. EEG exponent: the per-trial exponent of the
frozen setting (exp_0_all_video, trials with keep_eeg), averaged.

  between       participant means over sessions: cardiac ~ EEG + EMG + cardiac leak, all z-scored
                (OLS); the EEG slope with a bootstrap over participants. The cardiac field in the
                EEG can tie the two exponents by itself (Schmidt et al. 2024), hence the leak
  within_days   participants with two sessions: day-2 minus day-1 change, same model; whatever
                is fixed in a person cancels
  blocks        whole BLOCK_S blocks of each session (about 7 videos): cardiac ~ eeg_w * arousal_w
                + eeg_b + arousal_b + EMG + leak, random intercept per participant (MixedLM),
                within-person (_w) and person-mean (_b) parts, z-scored. eeg_w:arousal_w asks
                whether the coupling changes with rated arousal
  cleaned       sessions with a cardiac-cleaned arm: correlation of the cardiac exponent with the
                EEG exponent before and after cleaning, same sessions
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT))
import confirm  # noqa: E402
from confirm import load_trials, session_leak  # noqa: E402
from extraction.signals import RR_MAX, RR_MIN  # noqa: E402

BAND = (0.02, 0.15)
FS_RR = 4.0
BLOCK_S = 180.0
MIN_COVER = 0.8
EEG = "exp_0_all_video"
TERMS = ("eeg_w", "arousal_w", "eeg_w:arousal_w")


def cardiac_exponent(t_peaks: np.ndarray, start: float, end: float) -> float:
    """Spectral exponent of the R-R intervals in [start, end] (see the module docstring)."""
    t = np.asarray(t_peaks, float)
    t = t[(t >= start) & (t <= end)]
    ibi, t_ibi = np.diff(t), t[1:]
    ok = (ibi >= RR_MIN) & (ibi <= RR_MAX)
    if ok.sum() < 3 or ibi[ok].sum() < MIN_COVER * (end - start):
        return float("nan")
    grid = np.arange(start, end, 1 / FS_RR)
    rr = np.interp(grid, t_ibi[ok], ibi[ok])
    f, p = welch(rr, fs=FS_RR, window="hann", nperseg=min(len(grid), int(BLOCK_S * FS_RR)), detrend="linear")
    sel = (f >= BAND[0]) & (f <= BAND[1]) & (p > 0)
    if sel.sum() < 3:
        return float("nan")
    return float(-np.polyfit(np.log10(f[sel]), np.log10(p[sel]), 1)[0])


def block_table(trials: pd.DataFrame, t_peaks: np.ndarray, duration: float) -> pd.DataFrame:
    """One row per whole BLOCK_S block: means of the keep_eeg trials starting in it, cardiac exponent."""
    rows = []
    keep = trials[trials.keep_eeg.astype(bool)]
    for k in range(int(duration // BLOCK_S)):
        a = k * BLOCK_S
        tr = keep[(keep.onset >= a) & (keep.onset < a + BLOCK_S)]
        rows.append({"block": k, "start": a, "n_trials": len(tr),
                     "arousal": tr.arousal.mean() if len(tr) else np.nan,
                     "eeg_exp": tr[EEG].mean() if len(tr) else np.nan,
                     "emg": tr.emg_all_video.mean() if len(tr) else np.nan,
                     "card_exp": cardiac_exponent(t_peaks, a, a + BLOCK_S)})
    return pd.DataFrame(rows)


def _z(x: pd.Series) -> pd.Series:
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else x * 0.0


def _ols_slope(d: pd.DataFrame, y: str, x: str, covs: Sequence[str]) -> float:
    covs = [c for c in covs if d[c].std() > 0]
    cols = [x, *covs]
    X = np.column_stack([np.ones(len(d)), *(_z(d[c]) for c in cols)])
    beta = np.linalg.lstsq(X, _z(d[y]).to_numpy(), rcond=None)[0]
    return float(beta[1])


def _boot_slope(d: pd.DataFrame, y: str, x: str, covs: Sequence[str], n_boot: int, seed: int) -> dict:
    d = d.dropna(subset=[y, x, *covs]).reset_index(drop=True)
    est = _ols_slope(d, y, x, covs)
    rng = np.random.default_rng(seed)
    boots = np.array([_ols_slope(d.iloc[rng.integers(0, len(d), len(d))], y, x, covs) for _ in range(n_boot)])
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    p = 2 * min(np.mean(boots <= 0), np.mean(boots >= 0))
    return {"beta": est, "ci": [float(lo), float(hi)], "p": float(min(1.0, p)),
            "r": float(d[[x, y]].corr().iloc[0, 1]), "n": int(len(d))}


def between(sessions: pd.DataFrame, n_boot: int, seed: int) -> dict:
    per = sessions.groupby("participant_id")[["eeg_exp", "card_exp", "emg", "leak"]].mean()
    return _boot_slope(per, "card_exp", "eeg_exp", ("emg", "leak"), n_boot, seed)


def within_days(sessions: pd.DataFrame, n_boot: int, seed: int) -> dict:
    cols = ["eeg_exp", "card_exp", "emg", "leak"]
    wide = sessions.dropna(subset=["eeg_exp", "card_exp"]).pivot_table(index="participant_id", columns="day",
                                                                       values=cols)
    both = [c for c in cols if (c, 1) in wide and (c, 2) in wide]
    diff = pd.DataFrame({c: wide[(c, 2)] - wide[(c, 1)] for c in both}).dropna()
    return _boot_slope(diff, "card_exp", "eeg_exp", ("emg", "leak"), n_boot, seed)


def block_model(blocks: pd.DataFrame) -> dict:
    d = blocks.dropna(subset=["card_exp", "eeg_exp", "arousal", "emg", "leak"]).copy()
    for v in ("eeg_exp", "arousal"):
        mean = d.groupby("participant_id")[v].transform("mean")
        short = v.split("_")[0]
        d[f"{short}_b"], d[f"{short}_w"] = _z(mean), (d[v] - mean) / (d[v] - mean).std()
    d["card"] = _z(d.card_exp)
    covs = [c for c in ("emg", "leak") if d[c].std() > 0]
    for c in covs:
        d[c] = _z(d[c])
    formula = "card ~ eeg_w * arousal_w + eeg_b + arousal_b" + "".join(f" + {c}" for c in covs)
    res = smf.mixedlm(formula, d, groups=d.participant_id).fit(reml=True)
    ci = res.conf_int()
    return {"formula": formula, "n_blocks": int(len(d)), "n_participants": int(d.participant_id.nunique()),
            "converged": bool(res.converged),
            "beta": {t: float(res.params[t]) for t in TERMS},
            "ci": {t: [float(ci.loc[t, 0]), float(ci.loc[t, 1])] for t in TERMS},
            "p": {t: float(res.pvalues[t]) for t in TERMS}}


def cleaned(sessions: pd.DataFrame, clean_eeg: pd.Series) -> dict:
    d = sessions.assign(eeg_clean=sessions.session.map(clean_eeg)).dropna(subset=["card_exp", "eeg_exp", "eeg_clean"])
    if len(d) < 5:
        return {"n_sessions": int(len(d))}
    return {"n_sessions": int(len(d)), "r_before": float(d.card_exp.corr(d.eeg_exp)),
            "r_after": float(d.card_exp.corr(d.eeg_clean))}


def run(sessions: pd.DataFrame, blocks: pd.DataFrame, clean_eeg: pd.Series | None = None,
        n_boot: int = 2000, seed: int = 0) -> dict:
    out = {"status": "complete", "exploratory": True, "band_hz": list(BAND), "block_s": BLOCK_S,
           "n_sessions": int(sessions.card_exp.notna().sum()),
           "between": between(sessions, n_boot, seed), "within_days": within_days(sessions, n_boot, seed),
           "blocks": block_model(blocks)}
    if clean_eeg is not None:
        out["cleaned"] = cleaned(sessions, clean_eeg)
    return out


def tables(trials: pd.DataFrame, folder: Path, leak: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Session and block tables of every session with beats and a plausible R-R series."""
    sessions, blocks = [], []
    for session, tr in trials.groupby("session"):
        js, bt = folder / f"{session}.json", folder / f"{session}.beats.npy"
        if not js.exists() or not bt.exists():
            continue
        meta = json.loads(js.read_text(encoding="utf-8"))
        if not meta.get("ecg_ok") or meta.get("rr_rejected_fraction", 1.0) > confirm.MAX_RR_REJECTED:
            continue
        t, dur = np.load(bt), float(meta["duration_s"])
        keep = tr[tr.keep_eeg.astype(bool)]
        ids = {"participant_id": tr.participant_id.iloc[0], "session": session, "day": int(tr.day.iloc[0]),
               "leak": float(leak.get(session, np.nan))}
        sessions.append({**ids, "eeg_exp": keep[EEG].mean(), "emg": keep.emg_all_video.mean(),
                         "arousal": keep.arousal.mean(), "card_exp": cardiac_exponent(t, 0.0, dur)})
        blocks.append(block_table(tr, t, dur).assign(**ids))
    return pd.DataFrame(sessions), pd.concat(blocks, ignore_index=True)


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sessions", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    a = p.parse_args(argv)
    split = json.loads(Path(a.split).read_text(encoding="utf-8"))
    folder = Path(a.sessions) / "sessions"
    trials = load_trials(folder, split, "confirmation", a.participants)
    sessions, blocks = tables(trials, folder, session_leak(folder))
    clean_eeg = None
    clean_dir = Path(a.sessions) / "sessions_clean"
    if clean_dir.is_dir() and any(clean_dir.glob("*.csv.gz")):
        ct = load_trials(clean_dir, split, "confirmation", a.participants)
        clean_eeg = ct[ct.keep_eeg.astype(bool)].groupby("session")[EEG].mean()
    results = {"code_version": confirm.code_version(), **run(sessions, blocks, clean_eeg)}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
