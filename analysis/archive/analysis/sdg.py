"""Brain <-> heart: does the coupling of the PSV-SDG model follow rated arousal? EXPLORATORY.

    python analysis/archive/analysis/sdg.py --sessions out/confirmation --split analysis/config/split_v1.json
        --out out/confirmation/sdg.json

The Poincare sympatho-vagal synthetic data generation model (PSV-SDG; Candia-Rivera et al. 2023,
MethodsX; used on emotional videos in Candia-Rivera et al. 2022, PNAS) is written here from the
published equations (the MATLAB code of the authors is under the GPL and is not copied). On a 1-s
grid, with windows of WIND = 15 s:
  heart   from the plausible R-R intervals (extraction.signals RR_MIN..RR_MAX) of <session>.beats.npy:
          CVI = 10 SD1 and CSI = 10 SD2 of the Poincare plot on the 15 s ending at each second,
          re-centred on their whole-session values (vagal and sympathetic indices); and Cs, Cp,
          the sympathetic and vagal coefficients of the heartbeat-generation model (oscillators at
          0.1 and 0.25 Hz), from the range L and the largest successive difference W of the
          intervals in the 15 s centred on each second
  brain   band power per second, whole-scalp mean (extraction/sdg.py, <session>.sdg.csv.gz)
  heart -> brain (csi2b, cvi2b): in each 15 s window, power(t) = -a power(t-1) + b index(t-1)
          (least squares, no constant, as the published ARX(1,1,1)); b at the window centre
  brain -> heart (b2csi, b2cvi): mean over 15 s of Cs (Cp) over the power averaged on the next
          15 s, at the centre of the 30 s used
One value per trial: the mean over the grid seconds in the video (0..10 s); the 15-s windows
reach into the rating screen, a limit of the method at 10-s videos. Each coefficient is turned
into normal scores within its session (rank-based: the ratios of the brain -> heart direction
have heavy tails and session-specific scales); only within-person effects are read.
Every model is the H1 model of analysis/confirm.py (fit_h1, EMG as a covariate), one per
coefficient and band (Holm over the 20), and the same on `shifted`: the cardiac series
circularly shifted by at least 60 s within the session, which keeps both signals but breaks
their alignment in time. A coupling effect must be absent there. `difference` tests it directly:
the H1 model on the real minus the shifted value of each trial (Holm over the 20). An effect of
arousal on the EEG level alone is shared by both and cancels; only an effect tied to the timing
of the two signals remains.
"""
import argparse
import json
import sys
import zlib
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT))
import confirm  # noqa: E402
from confirm import fit_h1, load_trials  # noqa: E402
from extraction.signals import RR_MAX, RR_MIN  # noqa: E402

SUFFIX = ".sdg.csv.gz"
WIND = 15                       # s, and samples on the 1-s grid
VIDEO_S = 10.0
F_LF, F_HF = 0.1, 0.25
MIN_IBI = 3
MIN_SHIFT_S = 60
BANDS = ("delta", "theta", "alpha", "beta", "gamma")
COEFS = ("csi2b", "cvi2b", "b2csi", "b2cvi")


def _ibi(t_peaks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(t_peaks, float)
    ibi, t_ibi = np.diff(t), t[:-1]
    ok = (ibi >= RR_MIN) & (ibi <= RR_MAX)
    return ibi[ok], t_ibi[ok]


def _sd(ibi: np.ndarray) -> tuple[float, float]:
    d = np.var(np.diff(ibi), ddof=1)
    with np.errstate(invalid="ignore"):
        return float(np.sqrt(0.5 * d)), float(np.sqrt(2 * np.var(ibi, ddof=1) - 0.5 * d))


def poincare(t_peaks: np.ndarray, grid: np.ndarray, wind: float = WIND) -> tuple[np.ndarray, np.ndarray]:
    """CSI (10 SD2) and CVI (10 SD1) on the grid, from the intervals of the `wind` s ending there."""
    ibi, t_ibi = _ibi(t_peaks)
    sd1, sd2 = np.full(len(grid), np.nan), np.full(len(grid), np.nan)
    for k, g in enumerate(grid):
        sel = (t_ibi >= g - wind) & (t_ibi <= g)
        if sel.sum() >= MIN_IBI:
            sd1[k], sd2[k] = _sd(ibi[sel])
    s01, s02 = _sd(ibi)
    return 10 * (sd2 - np.nanmean(sd2) + s02), 10 * (sd1 - np.nanmean(sd1) + s01)


def hrv_coefficients(t_peaks: np.ndarray, grid: np.ndarray, wind: float = WIND) -> tuple[np.ndarray, np.ndarray]:
    """Cs and Cp of the heartbeat-generation model on the grid (window of `wind` s centred there)."""
    ibi, t_ibi = _ibi(t_peaks)
    w_lf, w_hf = 2 * np.pi * F_LF, 2 * np.pi * F_HF
    cs, cp = np.full(len(grid), np.nan), np.full(len(grid), np.nan)
    for k, g in enumerate(grid):
        x = ibi[(t_ibi >= g - wind / 2) & (t_ibi <= g + wind / 2)]
        if len(x) < MIN_IBI:
            continue
        hr = 1 / x.mean()
        s_lf, s_hf = np.sin(w_lf / (2 * hr)), np.sin(w_hf / (2 * hr))
        m = np.array([[s_hf * w_lf * hr / (4 * s_lf), -np.sqrt(2) * w_lf * hr / (8 * s_lf)],
                      [-s_lf * w_hf * hr / (4 * s_hf), np.sqrt(2) * w_hf * hr / (8 * s_hf)]])
        lw = np.array([x.max() - x.min(), np.sqrt(2) * np.abs(np.diff(x)).max()])
        cs[k], cp[k] = m @ lw / (s_hf - s_lf)
    return cs, cp


def _window_sums(x: np.ndarray, n: int) -> np.ndarray:
    """Sum over each run of n consecutive values; NaN if the run holds a NaN."""
    x = np.asarray(x, float)
    bad = np.concatenate([[0], np.cumsum(~np.isfinite(x))])
    c = np.concatenate([[0.0], np.cumsum(np.where(np.isfinite(x), x, 0.0))])
    s = c[n:] - c[:-n]
    return np.where(bad[n:] - bad[:-n] > 0, np.nan, s)


def heart_to_brain(eeg: np.ndarray, hrv: np.ndarray, wind: int = WIND) -> np.ndarray:
    """b of eeg(t) = -a eeg(t-1) + b hrv(t-1) in each window of wind + 1 samples, at its centre."""
    eeg, hrv = np.asarray(eeg, float), np.asarray(hrv, float)
    y, y1, u1 = eeg[1:], eeg[:-1], hrv[:-1]
    s11, s12, s22 = (_window_sums(v, wind) for v in (y1 * y1, y1 * u1, u1 * u1))
    sy1, syu = _window_sums(y * y1, wind), _window_sums(y * u1, wind)
    with np.errstate(invalid="ignore", divide="ignore"):
        b = (s11 * syu - s12 * sy1) / (s11 * s22 - s12 ** 2)
    out = np.full(len(eeg), np.nan)
    out[wind // 2: wind // 2 + len(b)] = b
    return out


def brain_to_heart(eeg: np.ndarray, c: np.ndarray, wind: int = WIND) -> np.ndarray:
    """Mean over wind + 1 samples of c / (eeg averaged on the next wind + 1), at the centre of the span."""
    eeg, c = np.asarray(eeg, float), np.asarray(c, float)
    n = wind + 1
    pow_ahead = np.full(len(eeg), np.nan)
    pow_ahead[:len(eeg) - wind] = _window_sums(eeg, n) / n
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = c / pow_ahead
    m = _window_sums(ratio, n) / n
    out = np.full(len(eeg), np.nan)
    out[wind: wind + len(m)] = m
    out[len(eeg) - wind:] = np.nan
    return out


def trial_values(series: pd.DataFrame, onsets: np.ndarray, cols: Sequence[str]) -> pd.DataFrame:
    """Mean of each column over the grid seconds in [onset, onset + VIDEO_S)."""
    t = series.t.to_numpy()
    rows = [series.loc[(t >= o) & (t < o + VIDEO_S), list(cols)].mean() for o in onsets]
    return pd.DataFrame(rows, columns=list(cols)).reset_index(drop=True)


def session_coefficients(table: pd.DataFrame, t_peaks: np.ndarray, session: str,
                         bands: Sequence[str] = BANDS) -> pd.DataFrame:
    """Per grid second: sdg_<coef>_<band> and sdgs_<coef>_<band> (cardiac series shifted)."""
    grid = table.t.to_numpy()
    csi, cvi = poincare(t_peaks, grid)
    cs, cp = hrv_coefficients(t_peaks, grid)
    span = len(grid)
    shift = MIN_SHIFT_S + zlib.crc32(session.encode()) % max(span - 2 * MIN_SHIFT_S, 1)
    out = {"t": grid}
    for name, k in (("sdg", 0), ("sdgs", shift)):
        h = {key: np.roll(v, k) for key, v in (("csi", csi), ("cvi", cvi), ("cs", cs), ("cp", cp))}
        for band in bands:
            eeg = table[f"pow_{band}_all"].to_numpy(float)
            out[f"{name}_csi2b_{band}"] = heart_to_brain(eeg, h["csi"])
            out[f"{name}_cvi2b_{band}"] = heart_to_brain(eeg, h["cvi"])
            out[f"{name}_b2csi_{band}"] = brain_to_heart(eeg, h["cs"])
            out[f"{name}_b2cvi_{band}"] = brain_to_heart(eeg, h["cp"])
    return pd.DataFrame(out)


def _normal_scores(x: pd.Series) -> pd.Series:
    ok = x.notna()
    out = pd.Series(np.nan, index=x.index)
    if ok.sum() >= 2:
        out[ok] = norm.ppf((rankdata(x[ok]) - 0.5) / ok.sum())
    return out


def add_sdg(trials: pd.DataFrame, folder: Path, bands: Sequence[str] = BANDS) -> pd.DataFrame:
    """Trials with the per-trial coefficients, as normal scores within each session."""
    parts = []
    for session, tr in trials.groupby("session"):
        tab, beats = Path(folder) / f"{session}{SUFFIX}", Path(folder) / f"{session}.beats.npy"
        if not tab.exists() or not beats.exists() or len(np.load(beats)) < 2 * MIN_IBI:
            continue
        series = session_coefficients(pd.read_csv(tab), np.load(beats), session, bands)
        cols = [c for c in series if c != "t"]
        v = trial_values(series, tr.onset.to_numpy(float), cols)
        parts.append(pd.concat([tr[["session", "marker"]].reset_index(drop=True), v], axis=1))
    coef = pd.concat(parts, ignore_index=True)
    cols = [c for c in coef if c.startswith("sdg")]
    coef[cols] = coef.groupby("session")[cols].transform(_normal_scores)
    return trials.merge(coef, on=["session", "marker"], how="left", validate="one_to_one")


def _brief(fit: dict) -> dict:
    return {k: v for k, v in fit.items() if k != "result"}


def _holm(p: dict) -> dict:
    names = sorted(p, key=p.get)
    out, running = {}, 0.0
    for i, n in enumerate(names):
        running = max(running, min(1.0, (len(names) - i) * p[n]))
        out[n] = running
    return out


def run(trials: pd.DataFrame, bands: Sequence[str] = BANDS) -> dict:
    names = [f"{c}_{b}" for b in bands for c in COEFS]
    models = {n: _brief(fit_h1(trials.dropna(subset=[f"sdg_{n}"]), f"sdg_{n}")) for n in names}
    shifted = {n: _brief(fit_h1(trials.dropna(subset=[f"sdgs_{n}"]), f"sdgs_{n}")) for n in names}
    trials = trials.assign(**{f"sdgd_{n}": trials[f"sdg_{n}"] - trials[f"sdgs_{n}"] for n in names})
    difference = {n: _brief(fit_h1(trials.dropna(subset=[f"sdgd_{n}"]), f"sdgd_{n}")) for n in names}
    for family in (models, difference):
        holm = _holm({n: m["p"]["arousal_w"] for n, m in family.items()})
        for n in names:
            family[n]["p_holm"] = holm[n]
    used = trials.dropna(subset=[f"sdg_{n}" for n in names], how="all")
    return {"status": "complete", "exploratory": True, "n_tests": len(names),
            "n_trials": int(len(used)), "n_participants": int(used.participant_id.nunique()),
            "models": models, "shifted": shifted, "difference": difference}


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sessions", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    a = p.parse_args(argv)
    folder = Path(a.sessions) / "sessions"
    trials = load_trials(folder, json.loads(Path(a.split).read_text(encoding="utf-8")), "confirmation", a.participants)
    results = {"code_version": confirm.code_version(), **run(add_sdg(trials, folder))}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
