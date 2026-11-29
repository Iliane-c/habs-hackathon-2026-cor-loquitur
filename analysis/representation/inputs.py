"""Inputs of the alignment and fusion models, from the session files or from their tables. No torch.

Shared by analysis/representation/align.py, analysis/representation/fusion.py and the delivered model (model/fusion.py), so that
the windows given to the delivered encoders are built by the code that built the training windows.
See the docstrings of analysis/representation/align.py (signals) and analysis/representation/fusion.py (trial windows).
"""
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.signal import hilbert

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from extraction.series import BANDS, REGIONS  # noqa: E402
from extraction.series import BODY_FS  # noqa: E402
from extraction.signals import RR_MAX, RR_MIN  # noqa: E402

MIN_IBI = 100                   # plausible intervals needed in a session
LAGS = (-2, -1, 0, 1, 2)        # s, respiration regressors
CLIP = 5.0
SLOW_BANDS = [b for b in BANDS if b != "gamma"]
PRE, POST = 5, 10               # s before the onset, s of video (analysis/representation/fusion.py)
MODALITIES = ("brain", "heart", "resp", "eda")
SOURCE = {"heart": "h", "resp": "resp", "eda": "eda"}


def _z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    return np.clip((x - np.nanmean(x, 0)) / (np.nanstd(x, 0) + 1e-9), -CLIP, CLIP)


def heart_series(t_peaks: np.ndarray, seconds: int) -> tuple[np.ndarray, np.ndarray] | None:
    """R-R intervals at BODY_FS Hz (z-scored) over `seconds`, and the samples that cannot be used.

    A sample is unusable inside an implausible interval, before the first and after the last
    plausible one. None when the session has fewer than MIN_IBI plausible intervals.
    """
    t = np.asarray(t_peaks, float)
    ibi, start, end = np.diff(t), t[:-1], t[1:]
    ok = (ibi >= RR_MIN) & (ibi <= RR_MAX)
    if ok.sum() < MIN_IBI:
        return None
    grid = np.arange(seconds * BODY_FS) / BODY_FS
    h = _z(np.interp(grid, end[ok], ibi[ok]))
    bad = (grid < end[ok][0]) | (grid > end[ok][-1])
    for a, b in zip(start[~ok], end[~ok]):
        bad |= (grid >= a) & (grid <= b)
    return h.astype("float32"), bad


def _lagged(x: np.ndarray, lags: Sequence[int] = LAGS) -> np.ndarray:
    """Columns of x at each lag (rows shifted, the edges repeated)."""
    rows = np.arange(len(x))
    return np.column_stack([x[np.clip(rows + k, 0, len(x) - 1)] for k in lags])


def resp_regressors(resp: np.ndarray, n_rows: int) -> np.ndarray:
    """Level, slope and amplitude of respiration over the 2-s window of each series row, at LAGS.

    `resp` is at BODY_FS Hz; row j of the series is centred on j + 1 s and covers j .. j + 2 s.
    """
    r = np.zeros((n_rows + 1) * BODY_FS)
    n = min(len(r), len(resp))
    r[:n] = np.nan_to_num(_z(resp[:n]))
    feats = np.stack([r, np.gradient(r) * BODY_FS, np.abs(hilbert(r))], 1)
    per_s = feats.reshape(n_rows + 1, BODY_FS, 3).mean(1)
    return _lagged((per_s[:-1] + per_s[1:]) / 2)


def residualise(y: np.ndarray, regressors: np.ndarray) -> np.ndarray:
    """Columns of y minus their least-squares prediction from the regressors (and a constant), z-scored."""
    x = np.column_stack([np.ones(len(regressors)), regressors])
    return _z(y - x @ np.linalg.lstsq(x, y, rcond=None)[0])


def session_inputs(series: pd.DataFrame, body: pd.DataFrame, t_peaks: np.ndarray, stem: str,
                   onsets: np.ndarray, video: np.ndarray) -> dict | None:
    """Inputs of every model for one session, from its series and body tables (extraction.series) and its R peaks.

    None when the heart or the EEG cannot be used.
    """
    heart = heart_series(t_peaks, len(series) + 1)
    if heart is None:
        return None
    def power(kind: str, bands: Sequence[str]) -> np.ndarray:
        cols = [f"{kind}_{b}_{r}" for b in bands for r in REGIONS]
        return _z(np.log10(series[cols].to_numpy(float).clip(1e-12)))
    resp = np.full((len(series) + 1) * BODY_FS, np.nan)
    n = min(len(resp), len(body))
    resp[:n] = body.resp.to_numpy(float)[:n]
    eda = np.full(len(resp), np.nan)
    eda[:n] = body.eda.to_numpy(float)[:n]
    gamma = power("powc", ["gamma"])
    inputs = {"raw": power("pow", BANDS), "clean": power("powc", BANDS), "gamma": gamma,
              "residual": power("powc", SLOW_BANDS)}
    if not all(np.isfinite(v).all() for v in inputs.values()):
        return None
    inputs["residual"] = residualise(inputs["residual"], np.column_stack([gamma, resp_regressors(resp, len(series))]))
    return {"pid": stem.split("_")[0], "session": stem, "onset": np.asarray(onsets, float),
            "video": np.asarray(video), "h": heart[0], "bad": heart[1] | ~np.isfinite(resp),
            "resp": np.nan_to_num(_z(resp)).astype("float32"),
            "eda": np.nan_to_num(_z(eda)).astype("float32"), "eda_bad": ~np.isfinite(eda),     # analysis/representation/fusion.py
            **{k: v.astype("float32") for k, v in inputs.items()}}


def load_session(folder: Path, stem: str, trials: pd.DataFrame) -> dict | None:
    """session_inputs of the files of one session; None when a file is missing."""
    folder = Path(folder)
    files = [folder / f"{stem}{s}" for s in (".series.csv.gz", ".body.csv.gz", ".beats.npy")]
    if not all(f.exists() for f in files):
        return None
    return session_inputs(pd.read_csv(files[0]), pd.read_csv(files[1]), np.load(files[2]), stem,
                          trials.onset.to_numpy(float), trials.video.to_numpy())


def trial_windows(s: dict, onsets: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Per modality, trials x channels x time (zeros for an unusable trial), and the usable trials.

    Row j of the band-power series covers j .. j + 2 s: rows onset - PRE .. onset + POST - 2 stay
    inside the video.
    """
    starts = np.round(np.asarray(onsets, float)).astype(int)
    unusable = s["bad"] | s["eda_bad"]
    win = {"brain": np.zeros((len(starts), s["clean"].shape[1], PRE + POST - 1), "float32"),
           **{m: np.zeros((len(starts), 1, (PRE + POST) * BODY_FS), "float32") for m in SOURCE}}
    ok = np.zeros(len(starts), bool)
    for i, a in enumerate(starts):
        lo, hi = (a - PRE) * BODY_FS, (a + POST) * BODY_FS
        if a - PRE < 0 or a + POST - 1 > len(s["clean"]) or hi > len(unusable) or unusable[lo:hi].any():
            continue
        ok[i] = True
        win["brain"][i] = s["clean"][a - PRE:a + POST - 1].T
        for m, key in SOURCE.items():
            win[m][i, 0] = s[key][lo:hi]
    return win, ok


def lagged(s: dict, lag: int | dict[str, int]) -> dict:
    """The session with its body signals read `lag` s later: sample i of the body is the one of i + lag s.

    `lag` is one value for the heart, the breathing and the skin, or one per modality ({"heart": 2, ...}).
    The last `lag` s of each body signal do not exist and are marked unusable; the heart and the breathing
    share their mask, which takes both lags. The brain does not move. Used by analysis/representation/pretrain.py and by
    the JEPA of the delivered model (model/combined.py).
    """
    lags = lag if isinstance(lag, dict) else {m: lag for m in SOURCE}
    assert set(lags) == set(SOURCE), f"one lag per body modality: {sorted(SOURCE)}"
    out = dict(s)

    def shift(x, k, fill):
        return np.r_[x[k:], np.full(k, fill, x.dtype)]
    for m, key in SOURCE.items():
        out[key] = shift(s[key], lags[m] * BODY_FS, 0)
    out["bad"] = shift(s["bad"], lags["heart"] * BODY_FS, True) | shift(s["bad"], lags["resp"] * BODY_FS, True)
    out["eda_bad"] = shift(s["eda_bad"], lags["eda"] * BODY_FS, True)
    return out


def lagged_windows(s: dict, onsets: np.ndarray, lag: int | dict[str, int]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """trial_windows with the body read `lag` s after the brain; a trial whose later window cannot be used keeps
    its own window (analysis/pretrain.run), so the usable trials are those of trial_windows."""
    win, ok = trial_windows(s, onsets)
    if not lag:
        return win, ok
    later, ok_later = trial_windows(lagged(s, lag), onsets)
    return {m: np.where(ok_later.reshape(-1, *[1] * (v.ndim - 1)), later[m], v) for m, v in win.items()}, ok
