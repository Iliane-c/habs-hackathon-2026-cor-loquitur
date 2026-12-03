"""The members of the delivered model: inputs, alignment, encoders, pre-training, JEPA, flow and the combination.

    python analysis/representation.py COMMAND [options]      COMMAND: align, heart_raw, heart_encoder, fusion, pretrain_seeds, stack

Each command is documented, with its rule, in its DOC_<COMMAND> string.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Sequence, Callable

import numpy as np
import pandas as pd
import pyedflib
from scipy.signal import hilbert, decimate, butter, resample_poly, sosfiltfilt

try:
    import torch
    import torch.nn.functional as F
    from torch import nn
    no_grad = torch.no_grad
except ModuleNotFoundError:           # the delivered model runs without torch, leaving `body` out (model/predict.py)
    torch = F = None
    nn = types.SimpleNamespace(Module=object)
    no_grad = lambda: (lambda f: f)   # noqa: E731

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [p for p in (str(ROOT), str(ROOT / "analysis")) if p not in sys.path]

from extraction.extract import SERIES_BANDS as BANDS, REGIONS, BODY_FS, REPO  # noqa: E402
from extraction.signals import RR_MAX, RR_MIN, RAW_FS  # noqa: E402
import hypotheses  # noqa: E402
from hypotheses import load_trials, session_ecg_ok  # noqa: E402
from extraction import extract  # noqa: E402
import measures  # noqa: E402
from measures import shift  # noqa: E402


# ====================================================================================================
# inputs
# ====================================================================================================
DOC_INPUTS = """Inputs of the alignment and fusion models, from the session files or from their tables. No torch.

Shared by analysis/representation.py align, analysis/representation.py fusion and the delivered model (model/fusion.py), so that
the windows given to the delivered encoders are built by the code that built the training windows.
See the docstrings of analysis/representation.py align (signals) and analysis/representation.py fusion (trial windows).
"""


MIN_IBI = 100                   # plausible intervals needed in a session
LAGS = (-2, -1, 0, 1, 2)        # s, respiration regressors
CLIP = 5.0
SLOW_BANDS = [b for b in BANDS if b != "gamma"]
PRE, POST = 5, 10               # s before the onset, s of video (analysis/representation.py fusion)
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
    """Inputs of every model for one session, from its series and body tables (extraction.extract) and its R peaks.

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
            "eda": np.nan_to_num(_z(eda)).astype("float32"), "eda_bad": ~np.isfinite(eda),     # analysis/representation.py fusion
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
    share their mask, which takes both lags. The brain does not move. Used by analysis/representation.py and by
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


# ====================================================================================================
# align
# ====================================================================================================
DOC_ALIGN = """Brain <-> heart: can a contrastive model match the EEG of a moment to its heartbeat? EXPLORATORY.

    python analysis/representation.py align --sessions out/confirmation --split analysis/config/split_v1.json
        --out out/confirmation/align.json

The settings are
those of a throwaway prototype and are not tuned here; the rule below was written before the run.

Windows: W = 20 s from the onset of each video (the video and the 10 s after it), so that every
window has the same place in the rhythm of the task. Two small 1-D convolutional encoders, one per
side, are trained with a symmetric InfoNCE loss (learned temperature). The negatives of a window
are the other windows of the same session: the same person on the same day, so that recognising
the person or the recording earns nothing. Five groups of participants; every score is computed on
participants that the encoders never saw.

Heart side, always the same: the plausible R-R intervals (extraction.signals RR_MIN..RR_MAX) of
<session>.beats.npy, interpolated at BODY_FS Hz and z-scored within the session. A window that
touches an implausible interval is dropped.
Other side, one model per configuration (log10 band power of <session>.series.csv.gz, z-scored
within the session, one value per second; respiration of <session>.body.csv.gz at BODY_FS Hz):
  raw        the 20 band x region powers of the filtered EEG
  clean      the same after the heartbeat-locked template is subtracted (the field of the heart)
  gamma      the 4 gamma columns of `clean` alone: the only muscle index of these recordings
  resp       respiration alone, no EEG: what breathing shares with the heart (sinus arrhythmia)
  residual   delta to beta of `clean`, minus what a linear model fitted within the session predicts
             from gamma and from respiration (level, slope and amplitude over each 2-s window, at
             lags of -2 to 2 s). Linear only: a non-linear trace of muscle or breathing can remain.

Score: within each test session, the probability that a true pair is more similar than a wrong
pair of the same session (both directions; 0.5 is chance), averaged over sessions, with a 95 %
interval from resampling participants. `other_person`: the same score when the heart window comes
from ANOTHER participant watching the same video. It measures what the videos alone explain: both
signals react to what is on the screen, without any coupling inside a person.

Rule, written before the run: a brain-heart coupling beyond muscle and respiration is claimed only
if the interval of `residual` excludes 0.50. `clean` against `raw` says what the field of the heart
contributed, `residual` against `clean` what muscle and respiration contributed. Even then, a score
no higher than `other_person` is a common reaction to the video, not a coupling.
The output holds no value of a single participant or session.
"""


W = 20                          # s
K_FOLDS = 5
EPOCHS = 40
SESSIONS_PER_BATCH = 8
WINDOWS_PER_SESSION = 16
DIM = 32
MIN_WINDOWS = 8                 # windows needed to score a session
CONFIGS = ("raw", "clean", "gamma", "resp", "residual")
# where analysis/representation.py trains its encoders: the graphics card when torch
# sees one, unless COR_DEVICE=cpu. The encoders come back on the processor, where everything else runs.
DEVICE = "cpu" if torch is None else torch.device("cuda" if torch.cuda.is_available() and os.environ.get("COR_DEVICE", "cuda") != "cpu"
                      else "cpu")


def windows(s: dict, config: str) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Both sides of every usable video-locked window (channels x time), and the trial index of each."""
    starts = np.round(s["onset"]).astype(int)
    rows = len(s["h"]) // BODY_FS
    keep = [i for i, a in enumerate(starts)
            if a >= 0 and a + W <= rows - 1 and not s["bad"][a * BODY_FS:(a + W) * BODY_FS].any()]
    def fast(x, a):
        return x[a * BODY_FS:(a + W) * BODY_FS][None]
    if config == "resp":
        side = [fast(s["resp"], starts[i]) for i in keep]
    else:
        side = [s[config][starts[i]:starts[i] + W].T for i in keep]
    heart = [fast(s["h"], starts[i]) for i in keep]
    shape = (0, 1, W * BODY_FS)
    return (torch.from_numpy(np.stack(side) if keep else np.zeros(shape, "float32")),
            torch.from_numpy(np.stack(heart) if keep else np.zeros(shape, "float32")), np.array(keep, int))


class Encoder(nn.Module):
    """Three 1-D convolutions, mean and max over time, a linear layer, unit norm."""

    def __init__(self, channels: int, kernel: int, stride: int):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(channels, 48, kernel, stride, kernel // 2), nn.GELU(),
                                  nn.Conv1d(48, 64, kernel, stride, kernel // 2), nn.GELU(),
                                  nn.Conv1d(64, 64, 3, 1, 1), nn.GELU())
        self.out = nn.Linear(128, DIM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.conv(x)
        return F.normalize(self.out(torch.cat([z.mean(2), z.amax(2)], 1)), dim=1)


def _encoder(sample: torch.Tensor) -> Encoder:
    slow = sample.shape[2] == W                         # one value per second, or BODY_FS per second
    return Encoder(sample.shape[1], 3 if slow else 7, 1 if slow else 2)


def train(data: list[tuple[torch.Tensor, torch.Tensor]], epochs: int, rng: np.random.Generator) -> tuple[Encoder, Encoder]:
    """Fit both encoders on (side, heart) window tensors, one pair per session."""
    data = [d for d in data if len(d[0]) >= 4]
    enc_x, enc_h = _encoder(data[0][0]), _encoder(data[0][1])
    log_t = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32))
    opt = torch.optim.AdamW([*enc_x.parameters(), *enc_h.parameters(), log_t], 1e-3, weight_decay=1e-4)
    for _ in range(epochs):
        order = rng.permutation(len(data))
        for i in range(0, len(order), SESSIONS_PER_BATCH):
            xs, hs, group = [], [], []
            for j, k in enumerate(order[i:i + SESSIONS_PER_BATCH]):
                x, h = data[k]
                pick = torch.from_numpy(rng.choice(len(x), min(WINDOWS_PER_SESSION, len(x)), replace=False))
                xs.append(x[pick]), hs.append(h[pick]), group.extend([j] * len(pick))
            zx, zh, group = enc_x(torch.cat(xs)), enc_h(torch.cat(hs)), torch.tensor(group)
            logits = (zx @ zh.T * log_t.exp()).masked_fill(group[:, None] != group[None, :], -1e9)
            target = torch.arange(len(zx))
            loss = (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                log_t.clamp_(0, np.log(100.0))
    return enc_x.eval(), enc_h.eval()


def pair_auc(sim: np.ndarray) -> float:
    """P(true pair more similar than a wrong pair) of a square similarity matrix, both directions."""
    if len(sim) < MIN_WINDOWS:
        return float("nan")
    d, off = np.diag(sim), ~np.eye(len(sim), dtype=bool)
    return float(((d[:, None] > sim)[off].mean() + (d[None, :] > sim)[off].mean()) / 2)


def other_person_auc(emb: list[dict]) -> np.ndarray:
    """Per session: pair_auc-like score against the heart of other participants watching the same videos.

    emb: per session `pid`, `video`, `ze`, `zh` (windows x DIM). For each window, the true pair is the
    heart window of another participant on the same video, the wrong pairs the other windows of that
    participant's session. NaN for a session without anybody else.
    """
    out = np.full(len(emb), np.nan)
    for i, a in enumerate(emb):
        scores = []
        for b in emb:
            if b["pid"] == a["pid"]:
                continue
            where = {v: k for k, v in reversed(list(enumerate(b["video"])))}
            rows = [k for k, v in enumerate(a["video"]) if v in where]
            if not rows or len(b["video"]) < 2:
                continue
            sim = a["ze"][rows] @ b["zh"].T
            cols = np.array([where[a["video"][k]] for k in rows])
            true = sim[np.arange(len(rows)), cols]
            wrong = np.ones_like(sim, bool)
            wrong[np.arange(len(rows)), cols] = False
            scores.append((true[:, None] > sim)[wrong].mean())
        if scores:
            out[i] = float(np.mean(scores))
    return out


def _interval(values: pd.Series, pids: pd.Series, n_boot: int, seed: int = 1) -> list[float]:
    """95 % interval of the mean over sessions, participants resampled (their sessions together)."""
    ok = values.notna()
    groups = [g.to_numpy() for _, g in values[ok].groupby(pids[ok])]
    rng = np.random.default_rng(seed)
    means = [np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))]).mean()
             for _ in range(n_boot)]
    return [float(q) for q in np.percentile(means, [2.5, 97.5])]


def fit_config(sessions: list[dict], config: str, epochs: int = EPOCHS, n_boot: int = 2000, seed: int = 0) -> dict:
    """Cross-validated scores of one configuration; `per_session` is for summarise and is never written."""
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pids = sorted({s["pid"] for s in sessions})
    fold = {p: i % K_FOLDS for i, p in enumerate(np.random.default_rng(seed).permutation(pids))}
    wins = [windows(s, config) for s in sessions]
    rows = []
    for k in range(K_FOLDS):
        test = [i for i, s in enumerate(sessions) if fold[s["pid"]] == k]
        enc_x, enc_h = train([wins[i][:2] for i, s in enumerate(sessions) if fold[s["pid"]] != k], epochs, rng)
        emb = []
        with torch.no_grad():
            for i in test:
                x, h, keep = wins[i]
                emb.append({"pid": sessions[i]["pid"], "video": sessions[i]["video"][keep],
                            "ze": enc_x(x).numpy() if len(x) else np.zeros((0, DIM)),
                            "zh": enc_h(h).numpy() if len(h) else np.zeros((0, DIM))})
        other = other_person_auc(emb)
        rows += [{"session": sessions[i]["session"], "pid": e["pid"], "auc": pair_auc(e["ze"] @ e["zh"].T),
                  "other": o if len(e["ze"]) >= MIN_WINDOWS else np.nan} for i, e, o in zip(test, emb, other)]
    d = pd.DataFrame(rows).set_index("session")
    scored = d.auc.notna()
    return {"auc": float(d.auc.mean()), "ci": _interval(d.auc, d.pid, n_boot),
            "auc_other_person": float(d.other.mean()), "ci_other_person": _interval(d.other, d.pid, n_boot),
            "n_sessions": int(scored.sum()), "n_participants": int(d.pid[scored].nunique()),
            "n_windows": int(sum(len(w[2]) for w in wins)), "per_session": d.auc.to_dict()}


def summarise(configs: dict, pids: dict, n_boot: int = 2000) -> dict:
    """Paired differences between configurations and the rule written in advance."""
    diffs = {}
    for a, b in (("clean", "raw"), ("residual", "clean")):
        if a in configs and b in configs:
            d = (pd.Series(configs[a]["per_session"]) - pd.Series(configs[b]["per_session"])).dropna()
            diffs[f"{a}_minus_{b}"] = {"mean": float(d.mean()), "ci": _interval(d, d.index.to_series().map(pids), n_boot)}
    claim = bool(configs["residual"]["ci"][0] > 0.5) if "residual" in configs else None
    return {"differences": diffs,
            "rule": {"text": "coupling beyond muscle and respiration only if the interval of `residual` excludes 0.50",
                     "coupling_beyond_muscle_and_respiration": claim}}


def _job(args: tuple) -> tuple[str, dict]:
    sessions, config, epochs, n_boot = args
    return config, fit_config(sessions, config, epochs, n_boot)


def run(sessions: list[dict], configs: Sequence[str] = CONFIGS, epochs: int = EPOCHS, n_boot: int = 2000,
        workers: int = 1) -> dict:
    jobs = [(sessions, c, epochs, n_boot) for c in configs]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            fits = dict(pool.map(_job, jobs))
    else:
        fits = dict(_job(j) for j in jobs)
    summary = summarise(fits, {s["session"]: s["pid"] for s in sessions}, n_boot)
    for f in fits.values():
        del f["per_session"]
    return {"status": "complete", "exploratory": True, "window_s": W, "folds": K_FOLDS, "epochs": epochs,
            "n_sessions": len(sessions), "n_participants": len({s["pid"] for s in sessions}),
            "configs": fits, **summary}


def main_align(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=DOC_ALIGN.splitlines()[0])
    p.add_argument("--sessions", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args(argv)
    folder = Path(a.sessions) / "sessions"
    trials = load_trials(folder, json.loads(Path(a.split).read_text(encoding="utf-8")), "confirmation", a.participants)
    ecg_ok = session_ecg_ok(folder)
    sessions = [load_session(folder, stem, tr) for stem, tr in trials.groupby("session") if ecg_ok.get(stem, False)]
    sessions = [s for s in sessions if s is not None]
    print(f"{len(sessions)} sessions", flush=True)
    results = {"code_version": hypotheses.code_version(), **run(sessions, epochs=a.epochs, workers=a.workers)}
    Path(a.out).write_text(json.dumps(hypotheses._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


# ====================================================================================================
# heart_raw
# ====================================================================================================
DOC_HEART_RAW = """The heart trace of every session, kept at ECG_FS Hz for a pre-trained heart encoder. EXPLORATORY.

    python analysis/representation.py heart_raw --split analysis/config/split_v1.json --out out/ecg

The alignment models read the heart as a rate at 4 Hz, computed from the beats. A pre-trained
encoder of the electrocardiogram (analysis/representation.py heart_encoder) reads the trace itself, which the
session files do not keep. This script downloads the recordings again, batch by batch as
extraction/extract.py batch does, reads the ECG channel only, writes it at ECG_FS Hz to `<out>/<pid>_day-<d>.npz`
and deletes what the batch downloaded. Time zero is the first sample of the recording, as for the
other series of the session.

The traces are data of the participants: `out/` is never committed and is deleted with the data.
"""


ECG_FS = 500                    # Hz: above the rates the pre-trained encoders read (100 to 500 Hz)


def read_ecg(bdf: Path) -> np.ndarray:
    """The ECG channel of a BDF at RAW_FS, float32, trimmed to the TotalSamples of its record map."""
    bdf = Path(bdf)
    with pyedflib.EdfReader(str(bdf)) as r:
        i = r.getSignalLabels().index("ECG")
        if r.getSampleFrequency(i) != RAW_FS:
            raise ValueError(f"ECG sampled at {r.getSampleFrequency(i)} Hz, expected {RAW_FS} Hz.")
        x = r.readSignal(i).astype(np.float32)
    map_path = bdf.with_suffix(".record_map")
    if map_path.is_file():
        total = json.loads(map_path.read_text(encoding="utf-8")).get("TotalSamples")
        if isinstance(total, int) and total > 0:
            x = x[:total]
    return x


def to_rate(ecg: np.ndarray, raw_fs: int = RAW_FS, fs: int = ECG_FS) -> np.ndarray:
    """The trace at fs Hz (zero-phase decimation; missing samples count as zero)."""
    if raw_fs % fs:
        raise ValueError(f"{raw_fs} Hz is not a multiple of {fs} Hz")
    x = np.nan_to_num(np.asarray(ecg, float))
    return (x if raw_fs == fs else decimate(x, raw_fs // fs, zero_phase=True)).astype(np.float32)


def _write(path: Path, ecg: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as f:
            np.savez(f, ecg=ecg, fs=ECG_FS)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def main_heart_raw(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=DOC_HEART_RAW.splitlines()[0])
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--data", default=str(ROOT / "data"))
    p.add_argument("--batch", type=int, default=8, help="participants per batch")
    a = p.parse_args(argv)
    split = json.loads(Path(a.split).read_text())
    out, data = Path(a.out), Path(a.data)
    out.mkdir(parents=True, exist_ok=True)
    days = {pid: [d for d in split["sessions"][pid] if not (out / f"{pid}_day-{d}.npz").exists()]
            for pid in [*split["exploration"], *split["confirmation"]]}
    todo = [pid for pid in days if days[pid]]
    print(f"{len(todo)} participant(s) to read out of {len(days)}", flush=True)
    failed = 0
    for i in range(0, len(todo), a.batch):
        group = todo[i:i + a.batch]
        wanted = [f for pid in group for d in days[pid] for f in extract.session_files(pid, d)[:2]]
        fresh = [f for f in wanted if not (data / f).exists()]
        t0 = time.time()
        try:
            try:
                if fresh:
                    extract._download(repo_id=REPO, repo_type="dataset", local_dir=data, allow_patterns=fresh,
                                    max_workers=4)
            except Exception as err:
                print(f"batch {i // a.batch + 1} skipped, download failed: {type(err).__name__}: {err}", flush=True)
                failed += sum(len(days[pid]) for pid in group)
                continue
            for pid in group:
                for d in days[pid]:
                    try:
                        _write(out / f"{pid}_day-{d}.npz", to_rate(read_ecg(data / extract.session_files(pid, d)[0])))
                    except Exception as err:
                        failed += 1
                        print(f"{pid}_day-{d}: FAILED {type(err).__name__}: {err}", flush=True)
        finally:
            for f in fresh:                           # only what this batch downloaded
                (data / f).unlink(missing_ok=True)
            for pid in group:
                folder = data / "PREPROCESSED" / pid
                if folder.is_dir() and not any(folder.iterdir()):
                    folder.rmdir()
        print(f"batch {i // a.batch + 1}: {time.time() - t0:.0f} s", flush=True)
    print(f"done, {failed} session(s) failed", flush=True)


# ====================================================================================================
# heart_encoder
# ====================================================================================================
DOC_HEART_ENCODER = """The frozen pre-trained encoder of the electrocardiogram in the body member: HuBERT-ECG.

    python analysis/representation.py heart_raw --split analysis/config/split_v1.json --out out/ecg
    python analysis/representation.py heart_encoder --ecg out/ecg --weights out/hubert_ecg --out out/ecg_emb

The encoder is HuBERT-ECG base (Coppola et al. 2024, medRxiv, doi:10.1101/2024.11.14.24317328;
weights `Edoardo-BS/hubert-ecg-base` on Hugging Face, CC BY-NC 4.0: non-commercial, never
committed, cited at every use). Its weights are read into the HuBERT model of `transformers`:
no code of the authors is run.

What it reads. It was trained on clinical recordings of 12 leads, 5 s at 100 Hz, the leads one
after the other in one sequence. We have one lead: a segment of 5 s of our lead is given alone, as a
sequence of 500 samples. The band-pass (BAND) and the scaling of each segment to [-1, 1] are those we
read in the paper; the public code does not show them, so they are an assumption.

For every session and every second t, the mean over time of the last layer for the segment
t .. t + 5 s (768 values) is written to `<out>/<session>.npy`. In the model, the heart window of a trial
(-5 s to +10 s) becomes the three segments that cover it, 768 channels x 3 steps, each channel z-scored
within the session; a small trainable encoder maps it to the shared space, and the pre-trained encoder
is never trained.
"""


FS = 100                        # Hz, what the encoder reads
SEGMENT = 5                     # s, what the encoder reads
BAND = (0.05, 47.0)             # Hz
SIZE = 768                      # values per segment
OFFSETS = tuple(range(-PRE, POST, SEGMENT))     # s from the onset: the segments that cover the window
BATCH = 512
STEP = 5                        # s between two windows of the dense alignment (analysis/representation.py)


def prepare(ecg: np.ndarray, fs: int) -> np.ndarray:
    """The trace band-passed (BAND, zero-phase) and brought to FS Hz."""
    x = sosfiltfilt(butter(2, BAND, "bandpass", fs=fs, output="sos"), np.nan_to_num(np.asarray(ecg, float)))
    return resample_poly(x, FS, fs).astype(np.float32)


def segments(x: np.ndarray) -> np.ndarray:
    """One row per second t: the samples of t .. t + SEGMENT s, scaled to [-1, 1] (a flat segment: zeros)."""
    n = len(x) // FS - SEGMENT + 1
    if n < 1:
        return np.zeros((0, SEGMENT * FS), np.float32)
    seg = np.lib.stride_tricks.sliding_window_view(x, SEGMENT * FS)[::FS][:n]
    lo, hi = seg.min(1, keepdims=True), seg.max(1, keepdims=True)
    return np.where(hi > lo, 2 * (seg - lo) / np.where(hi > lo, hi - lo, 1) - 1, 0).astype(np.float32)


def load_model(folder: Path):
    """HuBERT-ECG read into the HuBERT model of transformers (its pre-training heads are left out), in eval mode."""
    from safetensors.torch import load_file
    from transformers import HubertConfig, HubertModel
    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    for key in ("auto_map", "architectures", "model_type", "transformers_version", "torch_dtype", "ensemble_length",
                "vocab_sizes"):
        config.pop(key, None)
    model = HubertModel(HubertConfig(**config))
    found = model.load_state_dict(load_file(str(folder / "model.safetensors")), strict=False)
    assert not found.missing_keys, found.missing_keys
    assert all(k.startswith(("final_proj", "label_embedding")) for k in found.unexpected_keys), found.unexpected_keys
    return model.eval()


@no_grad()
def embed_trace(model, x: np.ndarray, device: str | torch.device = "cpu") -> np.ndarray:
    """seconds x SIZE: for each second, the mean over time of the last layer for the segment that starts there."""
    seg = segments(x)
    out = [model(torch.from_numpy(seg[i:i + BATCH]).to(device)).last_hidden_state.mean(1).float().cpu().numpy()
           for i in range(0, len(seg), BATCH)]
    return np.concatenate(out).astype(np.float16) if out else np.zeros((0, SIZE), np.float16)


def session_embeddings(folder: Path, stem: str) -> np.ndarray | None:
    """The embeddings of a session, each of the SIZE values z-scored within the session; None without a file."""
    f = Path(folder) / f"{stem}.npy"
    if not f.exists():
        return None
    e = np.load(f).astype(np.float32)
    sd = e.std(0)
    return ((e - e.mean(0)) / np.where(sd > 0, sd, 1)).astype(np.float32)


def attach(sessions: list[dict], folder: Path) -> int:
    """Gives each session its embeddings under `hub` (None without a file); returns how many have them."""
    for s in sessions:
        s["hub"] = session_embeddings(folder, s["session"])
    return sum(s["hub"] is not None for s in sessions)


def heart_windows(s: dict, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """windows x SIZE x 3 for windows whose video starts at `starts` (s), zeros where the trace does not cover them."""
    starts = np.round(np.asarray(starts, float)).astype(int)
    out, ok = np.zeros((len(starts), SIZE, len(OFFSETS)), np.float32), np.zeros(len(starts), bool)
    hub = s.get("hub")
    if hub is not None and len(starts):
        rows = starts[:, None] + np.array(OFFSETS)[None, :]
        ok = (rows[:, 0] >= 0) & (rows[:, -1] < len(hub))
        out[ok] = hub[rows[ok]].transpose(0, 2, 1)
    return out, ok


def trial_heart(trials: pd.DataFrame, sessions: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """The heart windows of the trials (the table of fusion.all_windows) and the trials that have one."""
    win, has = np.zeros((len(trials), SIZE, len(OFFSETS)), np.float32), np.zeros(len(trials), bool)
    by_session = {s["session"]: s for s in sessions}
    for name, tr in trials.groupby("session", sort=False):
        idx = tr.index.to_numpy()
        win[idx], has[idx] = heart_windows(by_session[name], tr.onset.to_numpy(float))
    return win, has


def main_heart_encoder(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=DOC_HEART_ENCODER.splitlines()[0])
    p.add_argument("--ecg", required=True, help="folder of analysis/representation.py heart_raw")
    p.add_argument("--weights", required=True, help="folder with config.json and model.safetensors")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [f for f in sorted(Path(a.ecg).glob("*.npz")) if not (out / f"{f.stem}.npy").exists()]
    print(f"{len(todo)} session(s) to embed", flush=True)
    model = load_model(a.weights).to(DEVICE) if todo else None
    for f in todo:
        with np.load(f) as z:
            emb = embed_trace(model, prepare(z["ecg"], int(z["fs"])), DEVICE)
        tmp = out / f"{f.stem}.npy.tmp"
        with open(tmp, "wb") as h:
            np.save(h, emb)
        tmp.replace(out / f"{f.stem}.npy")
    print(f"embeddings in {out}")


# ====================================================================================================
# fusion
# ====================================================================================================
DOC_FUSION = """A multimodal model of rated arousal, compared trial by trial with the delivered one. EXPLORATORY.

    python analysis/representation.py fusion --sessions out/confirmation --split analysis/config/split_v1.json
        --out out/confirmation/fusion.json

Nothing is tuned:
the settings are those of analysis/representation.py align, and the rule below was written before the run.

Target and protocol: those of analysis/measures.py decode (`personal`): is the video rated above the
participant's own median arousal? Whole participants are left out, in five groups; every score is
computed on participants that no part of the model has seen.

Window: from PRE = 5 s before the onset of the video to its end (POST = 10 s). The seconds before
are a baseline, as in the delivered model; nothing after the video is read, so the rating screen
is never seen. Four modalities, each z-scored within its session (see analysis/representation.py align):
  brain   the 20 band x region powers of the EEG after the heartbeat template is subtracted
  heart   R-R intervals at BODY_FS Hz
  resp    respiration at BODY_FS Hz
  eda     skin conductance at BODY_FS Hz
A trial is used when its window is inside the recording and touches no unusable sample.

Step 1, without any rating: one convolutional encoder per modality (analysis/representation.py align), trained so
that the embedding of each modality matches the mean embedding of the three others at the same
moment (symmetric InfoNCE, `one against the others`, as SleepFM); the negatives are the other
windows of the same session. All the usable windows of the training participants are used.
Step 2, with the ratings of the training participants only: the embeddings, z-scored within each
participant (no rating used), go into the logistic regression of analysis/measures.py decode (C = 1,
balanced class weights).

Models, all scored on the same trials (usable window, every summary present, a rating):
  heart_eda          the delivered model: heart-rate change and skin conductance response
  summaries          the logistic regression on every hand-made summary (`all` of decode)
  brain, body        the embedding of the EEG alone; of the heart, respiration and skin together
  fusion             the four embeddings
  fusion_summaries   the four embeddings and the summaries: the candidate
Reported for each: what analysis/measures.py decode reports (balanced accuracy with a 95 % interval from
resampling participants, fold-wise AUC...). `differences`: balanced accuracy of one model minus
another on the same trials, with the interval of the difference (participants resampled).

Rule, written before the run: the delivered model is replaced only if `fusion_summaries` minus
`heart_eda` is positive and its interval excludes zero. `fusion_summaries` minus `summaries` says
whether the learned part adds anything to the hand-made summaries.
The output holds no value of a single participant or session.
"""


DELIVERED = ("dhr", "eda")
PROBES = {"brain": ("brain",), "body": ("heart", "resp", "eda"), "fusion": MODALITIES}
COMPARISONS = (("fusion_summaries", "heart_eda"), ("fusion_summaries", "summaries"), ("fusion", "heart_eda"))


def loo_loss(z: Sequence[torch.Tensor], group: torch.Tensor, log_t: torch.Tensor,
             video: torch.Tensor | None = None) -> torch.Tensor:
    """Mean over modalities of the symmetric InfoNCE between one embedding and the mean of the others.

    z: one windows x DIM tensor of unit rows per modality; windows of different groups (sessions)
    are never compared. `video` (an integer per window, -1 for none): windows of different groups are
    compared when both have a video and the videos differ, so the negatives come from several sessions;
    two people who saw the same video are never compared, since their responses are alike.
    """
    total, apart, target = sum(z), group[:, None] != group[None, :], torch.arange(len(group), device=group.device)
    if video is not None:
        known = (video[:, None] >= 0) & (video[None, :] >= 0)
        apart = apart & ~(known & (video[:, None] != video[None, :]))
    loss = 0.0
    for zm in z:
        logits = (zm @ F.normalize(total - zm, dim=1).T * log_t.exp()).masked_fill(apart, -1e9)
        loss = loss + (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
    return loss / len(z)


def train_encoders(data: list[dict[str, torch.Tensor]], epochs: int, rng: np.random.Generator,
                   cross_session: bool = False) -> dict[str, Encoder]:
    """One encoder per modality, fitted on the windows of the training sessions (one dict per session).
    `cross_session`: each dict also holds `v`, the video of its windows, and the negatives come from all
    the sessions of the batch (loo_loss)."""
    data = [d for d in data if len(d["brain"]) >= 4]
    # a body modality given with several channels (the pre-trained encoders) gets the encoder of the brain
    enc = {m: Encoder(data[0][m].shape[1], 3, 1) if m == "brain" or data[0][m].shape[1] > 1 else Encoder(1, 7, 2)
           for m in MODALITIES}
    enc = {m: e.to(DEVICE) for m, e in enc.items()}
    log_t = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32, device=DEVICE))
    opt = torch.optim.AdamW([*(p for e in enc.values() for p in e.parameters()), log_t], 1e-3, weight_decay=1e-4)
    for _ in range(epochs):
        order = rng.permutation(len(data))
        for i in range(0, len(order), SESSIONS_PER_BATCH):
            picks, group = [], []
            for j, k in enumerate(order[i:i + SESSIONS_PER_BATCH]):
                n = len(data[k]["brain"])
                pick = torch.from_numpy(rng.choice(n, min(WINDOWS_PER_SESSION, n), replace=False))
                picks.append((k, pick)), group.extend([j] * len(pick))
            z = [enc[m](torch.cat([data[k][m][pick] for k, pick in picks]).to(DEVICE)) for m in MODALITIES]
            video = torch.cat([data[k]["v"][pick] for k, pick in picks]).to(DEVICE) if cross_session else None
            loss = loo_loss(z, torch.tensor(group, device=DEVICE), log_t, video)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                log_t.clamp_(0, np.log(100.0))
    return {m: e.cpu().eval() for m, e in enc.items()}


@no_grad()
def embed(enc: dict[str, Encoder], win: dict[str, np.ndarray], batch: int = 2048) -> dict[str, np.ndarray]:
    return {m: np.concatenate([enc[m](torch.from_numpy(win[m][i:i + batch])).numpy()
                               for i in range(0, len(win[m]), batch)]) for m in MODALITIES}


def centre_rows(x: np.ndarray, participants: np.ndarray) -> np.ndarray:
    """Each column z-scored within its participant (sample sd); a constant column becomes 0."""
    d = pd.DataFrame(np.asarray(x, float)).assign(participant_id=np.asarray(participants))
    return measures.centre(d, [c for c in d if c != "participant_id"]).drop(columns="participant_id").to_numpy()


def _stats(y: np.ndarray, proba: np.ndarray, codes: np.ndarray, n: int) -> np.ndarray:
    hit = (proba > 0.5) == (y == 1)
    return np.stack([np.bincount(codes, (y == c) * w, n) for c in (1, 0) for w in (hit, 1.0)])


def paired_difference(y: np.ndarray, proba_a: np.ndarray, proba_b: np.ndarray, participants: np.ndarray,
                      n_boot: int = 2000, seed: int = 0) -> dict:
    """Balanced accuracy of a minus b on the same trials, with a 95 % interval (participants resampled)."""
    codes, ids = pd.factorize(participants)
    draws = np.random.default_rng(seed).integers(0, len(ids), (n_boot, len(ids)))

    def balanced(stats, rows):
        tp, pos, tn, neg = (stats[k][rows].sum(axis=-1) for k in range(4))
        with np.errstate(invalid="ignore", divide="ignore"):
            return 0.5 * (tp / pos + tn / neg)
    a, b, everybody = _stats(y, proba_a, codes, len(ids)), _stats(y, proba_b, codes, len(ids)), np.arange(len(ids))
    boot = balanced(a, draws) - balanced(b, draws)
    return {"difference": float(balanced(a, everybody) - balanced(b, everybody)),
            "ci": [float(q) for q in np.nanpercentile(boot, [2.5, 97.5])]}


def all_windows(trials: pd.DataFrame, sessions: list[dict]) -> tuple[pd.DataFrame, dict[str, np.ndarray], np.ndarray]:
    """The trials of the given sessions (index reset), their windows per modality and the usable ones."""
    by_session = {s["session"]: s for s in sessions}
    trials = trials[trials.session.isin(by_session)].reset_index(drop=True)
    win = {m: [] for m in MODALITIES}
    usable = np.zeros(len(trials), bool)
    order = []
    for name, tr in trials.groupby("session", sort=False):
        w, ok = trial_windows(by_session[name], tr.onset.to_numpy(float))
        usable[tr.index.to_numpy()] = ok
        order.append(tr.index.to_numpy())
        for m in MODALITIES:
            win[m].append(w[m])
    order = np.concatenate(order)
    return trials, {m: np.concatenate(v)[np.argsort(order)] for m, v in win.items()}, usable


def _logistic(x: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray) -> np.ndarray:
    if len(np.unique(y[train])) < 2 or np.ptp(x[train], axis=0).max() == 0:
        return np.full(len(test), 0.5)
    return measures._model("logistic").fit(x[train], y[train]).predict_proba(x[test])[:, 1]


def run_fusion(trials: pd.DataFrame, sessions: list[dict], summaries: Sequence[str] = measures.DECODE_SETS["all"],
        epochs: int = EPOCHS, n_boot: int = 2000, seed: int = 0) -> dict:
    """Cross-validated scores of every model and their paired differences (see the module docstring)."""
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    trials, win, usable = all_windows(trials, sessions)
    who, sess = trials.participant_id.to_numpy(), trials.session.to_numpy()
    pids = sorted(set(who))
    fold_of = dict(zip(np.random.default_rng(seed).permutation(pids), np.arange(len(pids)) % K_FOLDS))
    fold = np.array([fold_of[p] for p in who])
    summaries, y = list(summaries), trials.y.to_numpy(float)
    scored = usable & measures.scored_rows(trials, summaries, [*DELIVERED, "y", "arousal_c"])
    hand = {"heart_eda": list(DELIVERED), "summaries": summaries}
    hand = {k: centre_rows(np.where(scored[:, None], trials[c].to_numpy(float), np.nan), who) for k, c in hand.items()}
    names = [*hand, *PROBES, "fusion_summaries"]
    proba = {n: np.full(len(trials), np.nan) for n in names}
    for k in range(K_FOLDS):
        train, test = np.flatnonzero(scored & (fold != k)), np.flatnonzero(scored & (fold == k))
        pre = usable & (fold != k)
        data = [{m: torch.from_numpy(win[m][pre & (sess == s)]) for m in MODALITIES} for s in pd.unique(sess[pre])]
        emb = embed(train_encoders(data, epochs, rng), win)
        emb = {m: centre_rows(np.where(scored[:, None], v, np.nan), who) for m, v in emb.items()}
        x = {**hand, **{n: np.hstack([emb[m] for m in mods]) for n, mods in PROBES.items()}}
        x["fusion_summaries"] = np.hstack([x["fusion"], hand["summaries"]])
        for n in names:
            proba[n][test] = _logistic(x[n], y, train, test)
    rows = np.flatnonzero(scored)
    rating = trials.arousal_c.to_numpy(float)
    models = {n: measures.score(y[rows], proba[n][rows], who[rows], rating[rows], n_boot, seed, fold[rows]) for n in names}
    diffs = {f"{a}_minus_{b}": paired_difference(y[rows], proba[a][rows], proba[b][rows], who[rows], n_boot, seed)
             for a, b in COMPARISONS}
    return {"status": "complete", "exploratory": True, "window_s": [-PRE, POST], "folds": K_FOLDS, "epochs": epochs,
            "n_windows_step_1": int(usable.sum()), "summaries": summaries, "models": models, "differences": diffs,
            "rule": {"text": "replace the delivered model only if fusion_summaries minus heart_eda is positive "
                             "and its interval excludes zero",
                     "replace_the_delivered_model": bool(diffs["fusion_summaries_minus_heart_eda"]["ci"][0] > 0)}}


MEASURE_SETS = {"measures": measures.DECODE_SETS["all"], "heart_eda": DELIVERED}


def scored_measures(trials: pd.DataFrame, sessions: list[dict]) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Target, participant and centred measures of the scored trials of analysis/representation.py, in its order."""
    trials, _, usable = all_windows(trials, sessions)
    who = trials.participant_id.to_numpy()
    scored = usable & measures.scored_rows(trials, measures.DECODE_SETS["all"], [*DELIVERED, "y", "arousal_c"])
    hand = {n: centre_rows(np.where(scored[:, None], trials[list(c)].to_numpy(float), np.nan), who)[scored]
            for n, c in MEASURE_SETS.items()}
    return trials.y.to_numpy(float)[scored], who[scored], hand


def main_fusion(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=DOC_FUSION.splitlines()[0])
    p.add_argument("--sessions", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    p.add_argument("--epochs", type=int, default=EPOCHS)
    a = p.parse_args(argv)
    folder = Path(a.sessions) / "sessions"
    trials, _ = measures.prepare(a.sessions, a.split, a.participants)
    ecg_ok = hypotheses.session_ecg_ok(folder)
    sessions = [load_session(folder, stem, tr) for stem, tr in trials.groupby("session") if ecg_ok.get(stem, False)]
    sessions = [s for s in sessions if s is not None]
    print(f"{len(sessions)} sessions", flush=True)
    results = {"code_version": hypotheses.code_version(), **run_fusion(trials, sessions, epochs=a.epochs)}
    Path(a.out).write_text(json.dumps(hypotheses._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


# ====================================================================================================
# pretrain
# ====================================================================================================
DOC_PRETRAIN = """The alignment of the delivered members, trained on the whole recordings, and its cross-validated scores.

Library of analysis/representation.py pretrain_seeds. The alignment of analysis/representation.py fusion
only sees the windows of the rated videos of the training participants; `fusion_pre` sees windows taken
every STEP s through the whole recordings of the training participants and of the exploration
participants (no rating of theirs is read). The participants of the test group never enter an alignment.
`run(..., trainer=...)` trains the encoders with another function (the predictive member,
analysis/representation.py), `run(..., lag=...)` reads the body later than the brain, and
`run(..., body=True)` gives the heart, the respiration and the skin as the outputs of the frozen
pre-trained encoders (analysis/representation.py).
"""


PRETRAIN_STEP = 5                        # s between two windows of the dense alignment
NAMES = ("fusion", "fusion_pre")
NO_TRIALS = pd.DataFrame({"onset": [], "video": []})


def window_videos(s: dict, starts: np.ndarray) -> np.ndarray:
    """An integer per window: the video whose onset is within STEP / 2 s of the start of the window, -1
    when there is none (or no onset is known, as for the sessions without ratings)."""
    import zlib
    onset, video = np.asarray(s["onset"], float), np.asarray(s.get("video", []))
    if len(video) != len(onset):
        onset = onset[:0]
    out = np.full(len(starts), -1, np.int64)
    if len(onset):
        near = np.abs(starts[:, None] - onset[None, :])
        j = near.argmin(1)
        hit = near[np.arange(len(starts)), j] <= PRETRAIN_STEP / 2
        out[hit] = [zlib.crc32(str(video[k]).encode()) for k in j[hit]]
    return out


def dense_windows(s: dict, step: int = PRETRAIN_STEP, videos: bool = False) -> dict[str, torch.Tensor]:
    """Per modality, the usable windows of PRE + POST s taken every `step` s through the session; with
    `videos`, also `v`, the video of each window."""
    starts = np.arange(PRE, len(s["clean"]) - POST + 2, step)
    win, ok = trial_windows(s, starts)
    out = {m: torch.from_numpy(win[m][ok]) for m in MODALITIES}
    if videos:
        out["v"] = torch.from_numpy(window_videos(s, starts)[ok])
    return out


def folds_of(pids: Sequence[str], seed: int) -> dict[str, int]:
    """The group (0 .. K_FOLDS - 1) of each participant in `run` with this seed."""
    pids = sorted(set(pids))
    return dict(zip(np.random.default_rng(seed).permutation(pids), np.arange(len(pids)) % K_FOLDS))


def load_extra(folder: Path) -> list[dict]:
    """The sessions of a folder that have their series and a usable heart; no rating is read."""
    ecg_ok = hypotheses.session_ecg_ok(folder)
    sessions = [load_session(folder, stem, NO_TRIALS) for stem in ecg_ok.index[ecg_ok]]
    return [s for s in sessions if s is not None]


def load(sessions_folder: str, extra_folder: str, split: str, participants: str) -> tuple:
    """The trials, the sessions with a usable heart and the extra (exploration) sessions."""
    folder = Path(sessions_folder) / "sessions"
    trials, _ = measures.prepare(sessions_folder, split, participants)
    ecg_ok = hypotheses.session_ecg_ok(folder)
    sessions = [load_session(folder, stem, tr) for stem, tr in trials.groupby("session") if ecg_ok.get(stem, False)]
    allowed = set(json.loads(Path(split).read_text())["exploration"])
    extra = [s for s in load_extra(Path(extra_folder) / "sessions") if s["pid"] in allowed]
    return trials, [s for s in sessions if s is not None], extra


def labelled_extra(extra_folder: str, split: str, participants: str) -> tuple:
    """The rated trials and the sessions of the exploration participants: their ratings are read, for
    training only (analysis/representation.py stack)."""
    folder = Path(extra_folder) / "sessions"
    trials, _ = measures.prepare(extra_folder, split, participants, subset="exploration")
    ecg_ok = hypotheses.session_ecg_ok(folder)
    sessions = [load_session(folder, stem, tr) for stem, tr in trials.groupby("session") if ecg_ok.get(stem, False)]
    return trials, [s for s in sessions if s is not None]


def run_pretrain(trials: pd.DataFrame, sessions: list[dict], extra: list[dict],
        summaries: Sequence[str] = measures.DECODE_SETS["all"], epochs: int = EPOCHS, n_boot: int = 2000, seed: int = 0,
        names: Sequence[str] = NAMES, keep: dict | None = None, keep_embeddings: bool = False,
        trainer: Callable | None = None, lag: int = 0, body: bool = False, cross_session: bool = False,
        labelled: tuple | None = None, peak_end: bool = False) -> dict:
    """Cross-validated scores of `fusion` and `fusion_pre` and their paired difference.

    `names` restricts the models (each keeps the random draws it has in the full run); `keep`, a dict,
    receives the target, the participant and the probabilities of the scored trials.
    `keep_embeddings`: `keep` also receives, for each model, the input of the regression of every fold
    (`emb_<model>`, folds x scored trials x features), the fold and the rating of the scored trials.
    `trainer(data, epochs, rng)`: trains the encoders of `fusion_pre` instead of fusion.train_encoders.
    `lag`: the body windows start `lag` s after the brain window, in the alignment and for the scored
    trials; a trial whose later window cannot be used keeps its window without lag. `keep` then receives
    `n_without_lag`.
    `body`: the heart, the respiration and the skin are those of analysis/representation.py
    (each session carries them); a trial without a heart trace keeps a window of zeros. `keep` then
    receives `n_without_trace`. `cross_session` (with `body`): the negatives of a window come from every
    session of the batch, except windows of the same video (fusion.loo_loss).
    `labelled`: (trials, sessions) of the exploration participants; with `keep_embeddings`, `keep` also
    receives the input of every fold's regression for their scored trials (`emb_x_<model>`), their target,
    participant and rating (`x_y`, `x_who`, `x_rating`). The probabilities of the run do not use them.
    With `trainer`, `lag` or `body`, `names` must be `fusion_pre` alone; `lag` and `body` do not go together.
    `peak_end` (with `keep_embeddings`, test 61): `keep` also receives `emb_pe_<model>`, the same input made of
    the peak-end summary (model/fusion.peak_end) of the trial's window and of its windows moved by
    PEAK_END_SHIFTS (an unusable moved window replaced by the trial's own, read with the lag as the trial's).
    """
    names = [n for n in NAMES if n in names]
    assert not (trainer or lag or body) or names == ["fusion_pre"], "a variant is run for fusion_pre alone"
    assert not (lag and body), "the lag and the pre-trained body are run apart"
    assert not peak_end or (keep_embeddings and not body and labelled is None), "--peak-end goes with the embeddings alone"
    assert not cross_session or body, "the cross-session negatives go with the pre-trained body"
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    # the generators keep the seeds they had when four alignments were compared (fusion_dense was the second)
    rng = {n: np.random.default_rng(seed + i) for i, n in enumerate(("fusion", "fusion_dense", "fusion_pre"))}
    trials, win, usable = all_windows(trials, sessions)
    who, sess = trials.participant_id.to_numpy(), trials.session.to_numpy()
    pids = sorted(set(who))
    assert not {s["pid"] for s in extra} & set(pids), "an extra participant is in the scored set"
    fold_of = folds_of(pids, seed)
    fold = np.array([fold_of[p] for p in who])
    y = trials.y.to_numpy(float)
    scored = usable & measures.scored_rows(trials, summaries, [*DELIVERED, "y", "arousal_c"])   # as fusion.py
    n_without_lag = n_without_trace = 0
    dense_of = dense_windows
    plain = sessions
    if lag:
        sessions, extra = [lagged(s, lag) for s in sessions], [lagged(s, lag) for s in extra]
        _, later, usable_later = all_windows(trials, sessions)
        n_without_lag = int((scored & ~usable_later).sum())
        win = {m: np.where(usable_later[:, None, None], later[m], win[m]) for m in MODALITIES}
    if body:
        def dense_of(s):
            return dense_with(s, videos=cross_session)
        if cross_session:
            def trainer(data, epochs, rng):
                return train_encoders(data, epochs, rng, cross_session=True)
        pretrained, has = trial_body(trials, sessions, win)
        win, n_without_trace = {**win, **pretrained}, int((scored & ~has).sum())
    moved = []
    if peak_end:
        from model.fusion import PEAK_END_SHIFTS   # model/fusion.py imports this module
        for d in PEAK_END_SHIFTS:
            shifted = trials.assign(onset=trials.onset + d)
            _, w, ok = all_windows(shifted, plain)
            if lag:
                _, wl, okl = all_windows(shifted, sessions)
                w = {m: np.where(okl[:, None, None], wl[m], w[m]) for m in MODALITIES}
            moved.append({m: np.where(ok[:, None, None], w[m], win[m]) for m in MODALITIES})
        inputs_pe = {n: [] for n in names}
    if labelled is not None:
        assert not lag, "the exploration trials go without lag"
        tx, wx, ux = all_windows(*labelled)
        if body:
            wx = {**wx, **trial_body(tx, labelled[1], wx)[0]}
        scored_x = ux & measures.scored_rows(tx, summaries, [*DELIVERED, "y", "arousal_c"])
        who_x = tx.participant_id.to_numpy()
        inputs_x = {n: [] for n in names}
    dense = [(fold_of.get(s["pid"]), dense_of(s)) for s in sessions]
    more = [dense_of(s) for s in extra]
    proba = {n: np.full(len(trials), np.nan) for n in names}
    n_windows = {n: [] for n in names}
    inputs = {n: [] for n in names}
    for k in range(K_FOLDS):
        train, test = np.flatnonzero(scored & (fold != k)), np.flatnonzero(scored & (fold == k))
        pre = usable & (fold != k)
        own = [d for f, d in dense if f is not None and f != k]
        data = {"fusion": [{m: torch.from_numpy(win[m][pre & (sess == s)]) for m in MODALITIES}
                           for s in pd.unique(sess[pre])],
                "fusion_pre": own + more}
        for name in names:
            state = torch.get_rng_state()
            n_windows[name].append(sum(len(d["brain"]) for d in data[name]))
            enc = (trainer or train_encoders)(data[name], epochs, rng[name])
            emb = embed(enc, win)
            x = np.hstack([centre_rows(np.where(scored[:, None], emb[m], np.nan), who) for m in MODALITIES])
            proba[name][test] = _logistic(x, y, train, test)
            if keep_embeddings:
                inputs[name].append(x[scored].astype("float32"))
                if peak_end:
                    views = [emb, *(embed(enc, mv) for mv in moved)]
                    pe = {m: (np.max([v[m] for v in views], axis=0) + views[-1][m]) / 2 for m in MODALITIES}
                    inputs_pe[name].append(np.hstack([centre_rows(np.where(scored[:, None], pe[m], np.nan), who)
                                                      for m in MODALITIES])[scored].astype("float32"))
                if labelled is not None:
                    ex = embed(enc, wx)
                    inputs_x[name].append(np.hstack([centre_rows(np.where(scored_x[:, None], ex[m], np.nan), who_x)
                                                     for m in MODALITIES])[scored_x].astype("float32"))
            if name != "fusion":
                torch.set_rng_state(state)               # the alignment of the next fold stays that of fusion.py
    rows = np.flatnonzero(scored)
    rating = trials.arousal_c.to_numpy(float)
    models = {n: measures.score(y[rows], proba[n][rows], who[rows], rating[rows], n_boot, seed, fold[rows]) for n in names}
    diffs = ({"fusion_pre_minus_fusion": paired_difference(y[rows], proba["fusion_pre"][rows], proba["fusion"][rows],
                                                           who[rows], n_boot, seed)} if len(names) == 2 else {})
    if keep is not None:
        keep.update(y=y[rows], who=who[rows], **{n: proba[n][rows] for n in names})
        if lag:
            keep.update(n_without_lag=n_without_lag)
        if body:
            keep.update(n_without_trace=n_without_trace)
        if keep_embeddings:
            keep.update(fold=fold[rows], rating=trials.arousal.to_numpy(float)[rows],
                        **{f"emb_{n}": np.stack(v) for n, v in inputs.items()})
            if peak_end:
                keep.update(**{f"emb_pe_{n}": np.stack(v) for n, v in inputs_pe.items()})
            if labelled is not None:
                keep.update(x_y=tx.y.to_numpy(float)[scored_x], x_who=who_x[scored_x],
                            x_rating=tx.arousal.to_numpy(float)[scored_x],
                            **{f"emb_x_{n}": np.stack(v) for n, v in inputs_x.items()})
    return {"status": "complete", "exploratory": True, "window_s": [-PRE, POST], "step_s": PRETRAIN_STEP, "folds": K_FOLDS,
            "epochs": epochs, "n_sessions": len(sessions), "n_extra_sessions": len(extra),
            "n_extra_participants": len({s["pid"] for s in extra}),
            "mean_alignment_windows": {n: float(np.mean(v)) for n, v in n_windows.items()},
            "models": models, "differences": diffs}


# ====================================================================================================
# body_encoders
# ====================================================================================================
DOC_BODY_ENCODERS = """The frozen pre-trained encoders of the body member: heart, respiration and skin.

    python analysis/representation.py pretrain_seeds ... --heart-encoder out/ecg_emb --body-encoder out/mantis
        --cross-session --embeddings --out out/confirmation/pretrain_seeds_combined_emb.json

The heart is read by HuBERT-ECG (Coppola et al. 2024, medRxiv, doi:10.1101/2024.11.14.24317328; weights
`Edoardo-BS/hubert-ecg-base`, CC BY-NC 4.0; analysis/representation.py heart_encoder), the respiration and
the skin conductance by Mantis (Feofanov et al. 2025, arXiv:2502.15637; weights `paris-noah/Mantis-8M`,
Apache-2.0), a general encoder of time series. The weights are never committed and cited at every use.

What Mantis reads: the window of a trial (-5 s to +10 s, 60 samples at 4 Hz, z-scored within the session)
stretched to 512 samples, one channel. Its output (256 values) is z-scored within the session with the
windows taken every 5 s through it, and a small trainable encoder maps it to the shared space; Mantis and
HuBERT-ECG are never trained. A trial whose session has no heart trace keeps a heart window of zeros.
"""


GENERAL = ("resp", "eda")       # the modalities read by the general encoder
LENGTH = 512                    # samples the general encoder reads
BODY_ENCODERS_SIZE = 256                      # values it gives per window
BODY_ENCODERS_BATCH = 1024
BODY_ENCODERS_STEP = STEP


def load_model_body_encoders(folder: Path, device: str | torch.device = "cpu"):
    """Mantis with the weights of `folder`, in eval mode."""
    from mantis.architecture import MantisV1
    return MantisV1(device=str(device)).from_pretrained(str(folder)).to(device).eval()


def embedder(model, device: str | torch.device = "cpu") -> Callable[[np.ndarray], np.ndarray]:
    """windows x 1 x samples -> windows x SIZE: each window stretched to LENGTH and read by the frozen model."""
    @no_grad()
    def embed(x: np.ndarray) -> np.ndarray:
        out = [model(F.interpolate(torch.from_numpy(np.ascontiguousarray(x[i:i + BODY_ENCODERS_BATCH], np.float32)).to(device),
                                   size=LENGTH, mode="linear", align_corners=True)).float().cpu().numpy()
               for i in range(0, len(x), BODY_ENCODERS_BATCH)]
        return np.nan_to_num(np.concatenate(out)) if out else np.zeros((0, BODY_ENCODERS_SIZE), np.float32)
    return embed


def _dense(s: dict, step: int = BODY_ENCODERS_STEP) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    starts = np.arange(PRE, len(s["clean"]) - POST + 2, step)
    win, ok = trial_windows(s, starts)
    return starts, win, ok


def attach_body_encoders(sessions: list[dict], embed: Callable[[np.ndarray], np.ndarray]) -> None:
    """Gives each session, under `general`, the encoder, the embeddings of its windows taken every STEP s and
    their mean and deviation, per modality."""
    for s in sessions:
        _, win, ok = _dense(s)
        raw = {m: embed(win[m][ok]) for m in GENERAL}
        stats = {m: (e.mean(0), np.where(e.std(0) > 0, e.std(0), 1)) if len(e) else (np.zeros(BODY_ENCODERS_SIZE), np.ones(BODY_ENCODERS_SIZE))
                 for m, e in raw.items()}
        s["general"] = {"embed": embed, "stats": stats,
                        "dense": {m: ((raw[m] - stats[m][0]) / stats[m][1]).astype(np.float32) for m in GENERAL}}


def trial_body(trials: pd.DataFrame, sessions: list[dict], win: dict[str, np.ndarray]) -> tuple[dict, np.ndarray]:
    """The body windows of the trials (the table and the windows of fusion.all_windows) from the pre-trained
    encoders, and the trials that have a heart trace."""
    heart, has = trial_heart(trials, sessions)
    out = {m: np.zeros((len(trials), BODY_ENCODERS_SIZE, 1), np.float32) for m in GENERAL}
    by_session = {s["session"]: s for s in sessions}
    for name, tr in trials.groupby("session", sort=False):
        idx, g = tr.index.to_numpy(), by_session[name]["general"]
        for m in GENERAL:
            out[m][idx, :, 0] = (g["embed"](win[m][idx]) - g["stats"][m][0]) / g["stats"][m][1]
    return {"heart": heart, **out}, has


def dense_with(s: dict, step: int = BODY_ENCODERS_STEP, videos: bool = False) -> dict[str, torch.Tensor]:
    """pretrain.dense_windows with the body of the pre-trained encoders; a window without a heart trace is left out.
    With `videos`, also `v`, the video of each window (pretrain.window_videos), for the cross-session negatives."""
    assert step == BODY_ENCODERS_STEP, "the embeddings of the session are those of the windows taken every STEP s"
    starts, win, ok = _dense(s)
    heart, has = heart_windows(s, starts)
    out = {"brain": win["brain"][ok & has], "heart": heart[ok & has],
           **{m: s["general"]["dense"][m][has[ok]][:, :, None] for m in GENERAL}}
    res = {m: torch.from_numpy(out[m]) for m in MODALITIES}
    if videos:
        res["v"] = torch.from_numpy(window_videos(s, starts)[ok & has])
    return res


# ====================================================================================================
# jepa
# ====================================================================================================
DOC_JEPA = """The predictive member (inspired by JEPA): each signal predicted from the others.

Everything of fusion.train_encoders is kept (encoders, batches, AdamW 1e-3, weight decay 1e-4, epochs)
except the objective: each modality m has a target encoder, an exponential moving average of its encoder,
and a predictor that reads the mean of the other modalities' embeddings of the same window and predicts
the target embedding of m; the loss is the mean over m of 2 - 2 cos(prediction, target) (Assran et al.
2023, I-JEPA, CVPR). `trainer_jepa()` gives the hook of run_pretrain. The collapse statistic of each fold (mean
over dimensions of the standard deviation of the unit embeddings of up to COLLAPSE_WINDOWS training
windows, per modality) is appended to `COLLAPSE`; it uses no rating.
"""


MOMENTUM_BASE = 0.99
COLLAPSE_LEVEL = 0.1 / math.sqrt(DIM)
COLLAPSE_WINDOWS = 4096
COLLAPSE: list[dict[str, float]] = []


def predictor() -> nn.Module:
    """Two layers, as the predictor of BYOL and SimSiam."""
    return nn.Sequential(nn.Linear(DIM, 4 * DIM), nn.BatchNorm1d(4 * DIM), nn.ReLU(), nn.Linear(4 * DIM, DIM))


def momentum(step: int, total: int, base: float = MOMENTUM_BASE) -> float:
    """From `base` to 1 by a cosine over the steps (BYOL)."""
    return 1 - (1 - base) * (math.cos(math.pi * step / max(total, 1)) + 1) / 2


def jepa_loss(z: list[torch.Tensor], target: list[torch.Tensor], pred: list[nn.Module]) -> torch.Tensor:
    """Mean over the modalities of 2 - 2 cos(predictor of the mean of the others, target)."""
    total, n = sum(z), len(z)
    loss = 0.0
    for i in range(n):
        p = pred[i]((total - z[i]) / (n - 1))
        loss = loss + (2 - 2 * F.cosine_similarity(p, target[i].detach(), dim=1)).mean()
    return loss / n


@no_grad()
def spread(enc: dict[str, Encoder], data: list[dict[str, torch.Tensor]], rng: np.random.Generator) -> dict[str, float]:
    """Mean over dimensions of the standard deviation of the embeddings of up to COLLAPSE_WINDOWS windows."""
    rows = [(k, i) for k, d in enumerate(data) for i in range(len(d["brain"]))]
    pick = [rows[j] for j in rng.choice(len(rows), min(COLLAPSE_WINDOWS, len(rows)), replace=False)]
    out = {}
    for m in MODALITIES:
        x = torch.stack([data[k][m][i] for k, i in pick])
        out[m] = float(enc[m](x).std(0).mean())
    return out


def train_jepa(data: list[dict[str, torch.Tensor]], epochs: int, rng: np.random.Generator) -> dict[str, Encoder]:
    """fusion.train_encoders with the joint-embedding predictive objective (see the module docstring)."""
    data = [d for d in data if len(d["brain"]) >= 4]
    enc = {m: Encoder(data[0][m].shape[1], 3, 1) if m == "brain" or data[0][m].shape[1] > 1 else Encoder(1, 7, 2)
           for m in MODALITIES}
    enc = {m: e.to(DEVICE) for m, e in enc.items()}
    tgt = {m: copy.deepcopy(e) for m, e in enc.items()}
    for e in tgt.values():
        e.requires_grad_(False)
    pred = [predictor().to(DEVICE) for _ in MODALITIES]
    opt = torch.optim.AdamW([*(p for e in enc.values() for p in e.parameters()),
                             *(p for q in pred for p in q.parameters())], 1e-3, weight_decay=1e-4)
    total, step = epochs * -(-len(data) // SESSIONS_PER_BATCH), 0
    for _ in range(epochs):
        order = rng.permutation(len(data))
        for i in range(0, len(order), SESSIONS_PER_BATCH):
            picks = []
            for k in order[i:i + SESSIONS_PER_BATCH]:
                n = len(data[k]["brain"])
                picks.append((k, torch.from_numpy(rng.choice(n, min(WINDOWS_PER_SESSION, n), replace=False))))
            x = {m: torch.cat([data[k][m][pick] for k, pick in picks]).to(DEVICE) for m in MODALITIES}
            z = [enc[m](x[m]) for m in MODALITIES]
            with torch.no_grad():
                t = [tgt[m](x[m]) for m in MODALITIES]
            loss = jepa_loss(z, t, pred)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tau = momentum(step, total)
            with torch.no_grad():
                for m in MODALITIES:
                    for pt, po in zip(tgt[m].parameters(), enc[m].parameters()):
                        pt.mul_(tau).add_(po.detach(), alpha=1 - tau)
            step += 1
    enc = {m: e.cpu().eval() for m, e in enc.items()}
    COLLAPSE.append(spread(enc, data, np.random.default_rng(0)))
    return enc


def trainer_jepa():
    """The hook of run_pretrain(..., trainer=...)."""
    return train_jepa


def collapsed(stats: list[dict[str, float]]) -> bool:
    """Collapse: the spread is below COLLAPSE_LEVEL in any modality of any fold."""
    return any(v < COLLAPSE_LEVEL for s in stats for v in s.values())


# ====================================================================================================
# flow
# ====================================================================================================
DOC_FLOW = """The flow member: each signal's embedding generated from the others by conditional flow matching.

Everything of jepa.train_jepa is kept (encoders, batches, AdamW 1e-3, weight decay 1e-4, epochs, target
encoders as exponential moving averages) except the objective: for each modality m, a velocity network
reads a point x_t = (1 - t) x0 + t x1 between Gaussian noise x0 and the unit target embedding x1 of m, the
time t, and the mean c of the other modalities' embeddings of the same window, and is fitted to x1 - x0 by
mean squared error (Lipman et al. 2023, Flow matching for generative modeling, ICLR; Tong et al. 2024,
TMLR). The gradient reaches the encoders through c, so they learn what describes the distribution of the
other signals, not only its mean. The read-out variant of test 59 is at the git tag archive-2026-12-01. `trainer_flow()` gives the hook of run_pretrain; the collapse statistic of each
fold is appended to `COLLAPSE`, with the level of jepa; it uses no rating.

`contrast=True` (test 60, docs/ETAT_DE_L_ART_FLOW.md 2.3): the loss of the fusion member (fusion.loo_loss,
windows of one session against each other, learned temperature) is added to the flow loss with weight 1,
so the encoders get a direct gradient besides the one through the condition.
"""


TIME_FEATURES = 16
FLOW_COLLAPSE: list[dict[str, float]] = []


class Velocity(nn.Module):
    """v(x_t, c, t): three layers on [x_t, c, sin and cos of t at 8 frequencies]."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * DIM + TIME_FEATURES, 4 * DIM), nn.SiLU(),
                                 nn.Linear(4 * DIM, 4 * DIM), nn.SiLU(), nn.Linear(4 * DIM, DIM))
        self.register_buffer("freq", 2 * math.pi * 2.0 ** torch.arange(TIME_FEATURES // 2))

    def forward(self, xt: torch.Tensor, c: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.net[4](self.hidden(xt, c, t))

    def hidden(self, xt: torch.Tensor, c: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """The second hidden layer (4 DIM), after its activation."""
        a = t * self.freq
        return self.net[:4](torch.cat([xt, c, a.sin(), a.cos()], 1))


def velocity() -> nn.Module:
    return Velocity()


def flow_loss(z: list[torch.Tensor], target: list[torch.Tensor], vel: list[nn.Module],
              gen: torch.Generator) -> torch.Tensor:
    """Mean over the modalities of the conditional flow-matching loss (see the module docstring)."""
    total, n = sum(z), len(z)
    loss = 0.0
    for i in range(n):
        x1 = nn.functional.normalize(target[i].detach(), dim=1)
        x0 = torch.randn(x1.shape, generator=gen, device=x1.device) / math.sqrt(DIM)
        t = torch.rand(len(x1), 1, generator=gen, device=x1.device)
        xt = (1 - t) * x0 + t * x1
        c = (total - z[i]) / (n - 1)
        loss = loss + ((vel[i](xt, c, t) - (x1 - x0)) ** 2).mean()
    return loss / n


def train_flow(data: list[dict[str, torch.Tensor]], epochs: int, rng: np.random.Generator,
               contrast: bool = False) -> dict[str, nn.Module]:
    """jepa.train_jepa with the flow-matching objective (see the module docstring)."""
    data = [d for d in data if len(d["brain"]) >= 4]
    enc = {m: Encoder(data[0][m].shape[1], 3, 1) if m == "brain" or data[0][m].shape[1] > 1 else Encoder(1, 7, 2)
           for m in MODALITIES}
    enc = {m: e.to(DEVICE) for m, e in enc.items()}
    tgt = {m: copy.deepcopy(e) for m, e in enc.items()}
    for e in tgt.values():
        e.requires_grad_(False)
    vel = [velocity().to(DEVICE) for _ in MODALITIES]
    log_t = nn.Parameter(torch.tensor(math.log(10.0), device=DEVICE))
    opt = torch.optim.AdamW([*(p for e in enc.values() for p in e.parameters()),
                             *(p for v in vel for p in v.parameters()), *([log_t] if contrast else [])],
                            1e-3, weight_decay=1e-4)
    gen = torch.Generator(device=DEVICE).manual_seed(int(rng.integers(2 ** 31)))
    total, step = epochs * -(-len(data) // SESSIONS_PER_BATCH), 0
    for _ in range(epochs):
        order = rng.permutation(len(data))
        for i in range(0, len(order), SESSIONS_PER_BATCH):
            picks = []
            for k in order[i:i + SESSIONS_PER_BATCH]:
                n = len(data[k]["brain"])
                picks.append((k, torch.from_numpy(rng.choice(n, min(WINDOWS_PER_SESSION, n), replace=False))))
            x = {m: torch.cat([data[k][m][pick] for k, pick in picks]).to(DEVICE) for m in MODALITIES}
            z = [enc[m](x[m]) for m in MODALITIES]
            with torch.no_grad():
                t = [tgt[m](x[m]) for m in MODALITIES]
            loss = flow_loss(z, t, vel, gen)
            if contrast:
                group = torch.cat([torch.full((len(pick),), j) for j, (_, pick) in enumerate(picks)]).to(DEVICE)
                loss = loss + loo_loss(z, group, log_t)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                log_t.clamp_(0, math.log(100.0))
            tau = momentum(step, total)
            with torch.no_grad():
                for m in MODALITIES:
                    for pt, po in zip(tgt[m].parameters(), enc[m].parameters()):
                        pt.mul_(tau).add_(po.detach(), alpha=1 - tau)
            step += 1
    enc = {m: e.cpu().eval() for m, e in enc.items()}
    FLOW_COLLAPSE.append(spread(enc, data, np.random.default_rng(0)))
    return enc


def trainer_flow(contrast: bool = False):
    """The hook of run_pretrain(..., trainer=...)."""
    return lambda data, epochs, rng: train_flow(data, epochs, rng, contrast)


def collapsed_flow(stats: list[dict[str, float]]) -> bool:
    """Collapse: the spread is below COLLAPSE_LEVEL in any modality of any fold."""
    return any(v < COLLAPSE_LEVEL for s in stats for v in s.values())


# ====================================================================================================
# pretrain_seeds
# ====================================================================================================
DOC_PRETRAIN_SEEDS = """Trains the alignment of the delivered members on several seeds and keeps their out-of-fold outputs.

    C="--sessions out/confirmation --extra out/exploration_v2 --split analysis/config/split_v1.json"
    python analysis/representation.py pretrain_seeds $C --out out/confirmation/pretrain_seeds.json
    python analysis/representation.py pretrain_seeds $C --embeddings --out out/confirmation/pretrain_seeds_gpu.json
    python analysis/representation.py pretrain_seeds $C --embeddings --heart-encoder out/ecg_emb
        --body-encoder out/mantis --cross-session --out out/confirmation/pretrain_seeds_combined_emb.json
    python analysis/representation.py pretrain_seeds $C --embeddings --jepa --epochs 160 --jepa-lag 6
        --out out/confirmation/pretrain_seeds_jepa160_lag6.json
    python analysis/representation.py pretrain_seeds $C --embeddings --flow --epochs 160 --jepa-lag 6
        --out out/confirmation/pretrain_seeds_flow160_lag6.json
    python analysis/representation.py pretrain_seeds $C --embeddings --flow --flow-contrast --epochs 160 --jepa-lag 6
        --out out/confirmation/pretrain_seeds_flowcon160_lag6.json
    # test 61: the same jepa and flow runs with --peak-end, out *_pe (and --seeds 6 7 8 9 10, out *_pe_new)

Every number here is exploratory (after the one-shot confirmatory analysis). Without an option, `fusion`
and `fusion_pre` (analysis/representation.py) are trained with each seed and compared. Rule,
written before the run: the gain of `fusion_pre` holds only if the mean over the new seeds (1 to 5) of
`fusion_pre` minus `fusion` is positive and its interval excludes zero (participants resampled, the same
draw for every seed).

With an option, `fusion_pre` is trained alone and no summary is written: --embeddings keeps the input
of its regression in every fold (the fusion member of analysis/representation.py stack); --heart-encoder
and --body-encoder give the body as the outputs of the frozen pre-trained encoders, with --cross-session
negatives (the body member); --jepa trains the predictive member (analysis/representation.py), with
--flow trains the flow member (analysis/representation.py) the same way; --jepa-lag (with either) reads
its body windows that many seconds after the brain; --labelled-extra also keeps the
inputs of the exploration trials; --epochs changes the length of the alignment (40 by default).

One file per seed (target, participant and probabilities of the scored trials) is kept next to the
output, so that an interrupted run resumes; these files are never committed. The output holds no value
of a single participant or session.
"""


MODELS = ("fusion", "fusion_pre")
NEW_SEEDS = (1, 2, 3, 4, 5)


def _balanced(stats: np.ndarray, rows: np.ndarray) -> np.ndarray:
    tp, pos, tn, neg = (stats[k][rows].sum(axis=-1) for k in range(4))
    with np.errstate(invalid="ignore", divide="ignore"):
        return 0.5 * (tp / pos + tn / neg)


def summarise_pretrain_seeds(runs: dict[int, dict], n_boot: int = 2000, seed: int = 0) -> dict:
    """Per seed and over the seeds: balanced accuracy of both models and their difference (see the module docstring)."""
    ids = sorted(set().union(*(set(r["who"]) for r in runs.values())))
    code = {p: i for i, p in enumerate(ids)}
    draws = np.random.default_rng(seed).integers(0, len(ids), (n_boot, len(ids)))
    everybody = np.arange(len(ids))
    per_seed, boot, levels = {}, [], {m: [] for m in MODELS}
    for k, r in sorted(runs.items()):
        codes = np.array([code[p] for p in r["who"]])
        a, b = (_stats(r["y"], r[m], codes, len(ids)) for m in (MODELS[1], MODELS[0]))
        d = _balanced(a, draws) - _balanced(b, draws)
        boot.append(d)
        levels[MODELS[0]].append(_balanced(b, draws)), levels[MODELS[1]].append(_balanced(a, draws))
        per_seed[str(k)] = {MODELS[0]: float(_balanced(b, everybody)), MODELS[1]: float(_balanced(a, everybody)),
                            "difference": float(_balanced(a, everybody) - _balanced(b, everybody)),
                            "ci": [float(q) for q in np.nanpercentile(d, [2.5, 97.5])], "n_trials": int(len(r["y"]))}
    diffs = [v["difference"] for v in per_seed.values()]
    ci = [float(q) for q in np.nanpercentile(np.mean(boot, axis=0), [2.5, 97.5])]
    return {"seeds": sorted(runs), "per_seed": per_seed, "n_participants": len(ids),
            "mean": {m: float(np.mean([v[m] for v in per_seed.values()])) for m in MODELS},
            "mean_ci": {m: [float(q) for q in np.nanpercentile(np.mean(v, axis=0), [2.5, 97.5])] for m, v in levels.items()},
            "mean_difference": float(np.mean(diffs)), "ci": ci, "n_seeds_positive": int(np.sum(np.array(diffs) > 0)),
            "rule": {"text": "the gain holds only if the mean over the new seeds of fusion_pre minus fusion is "
                             "positive and its interval excludes zero",
                     "the_gain_holds": bool(ci[0] > 0)}}


def load_runs(folder: Path) -> dict[int, dict]:
    """The seed files of a run, by seed."""
    runs = {}
    for f in sorted(Path(folder).glob("seed*.npz")):
        with np.load(f, allow_pickle=False) as d:
            runs[int(f.stem.removeprefix("seed"))] = {n: d[n] for n in d.files}
    return runs


def options(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """The command line, checked."""
    p = argparse.ArgumentParser(description=DOC_PRETRAIN_SEEDS.splitlines()[0])
    p.add_argument("--sessions", required=True)
    p.add_argument("--extra", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=list(NEW_SEEDS))
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--embeddings", action="store_true", help="fusion_pre only, the inputs of its regression kept")
    p.add_argument("--heart-encoder", help="with --body-encoder: folder of the embeddings of analysis/representation.py heart_encoder")
    p.add_argument("--body-encoder", help="with --heart-encoder: folder of the weights of the general encoder (Mantis)")
    p.add_argument("--cross-session", action="store_true", help="with the encoders: negatives from all the sessions of the batch")
    p.add_argument("--labelled-extra", action="store_true", help="with --embeddings: keep the inputs of the exploration trials")
    p.add_argument("--jepa", action="store_true", help="with --embeddings: the predictive member (analysis/representation.py)")
    p.add_argument("--flow", action="store_true", help="with --embeddings: the flow member (analysis/representation.py)")
    p.add_argument("--flow-contrast", action="store_true", help="with --flow: the fusion loss added (test 60)")
    p.add_argument("--jepa-lag", type=int, default=0, help="with --jepa or --flow: the body read this many seconds after the brain")
    p.add_argument("--peak-end", action="store_true", help="with --embeddings: also the peak-end inputs (test 61)")
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    a = p.parse_args(argv)
    body = bool(a.heart_encoder or a.body_encoder)
    assert not body or (a.heart_encoder and a.body_encoder), "--heart-encoder and --body-encoder go together"
    assert not a.cross_session or body, "--cross-session goes with the encoders"
    assert not (a.jepa and a.flow), "--jepa and --flow are run apart"
    assert not (a.jepa or a.flow) or (a.embeddings and not body), "--jepa and --flow go with --embeddings alone"
    assert not a.flow_contrast or a.flow, "--flow-contrast needs --flow"
    assert not a.jepa_lag or a.jepa or a.flow, "--jepa-lag needs --jepa or --flow"
    assert not a.labelled_extra or a.embeddings, "--labelled-extra needs --embeddings"
    assert not a.peak_end or (a.embeddings and not body and not a.labelled_extra), "--peak-end goes with --embeddings alone"
    return a


def main_pretrain_seeds(argv: Sequence[str] | None = None) -> None:
    a = options(argv)
    body = bool(a.heart_encoder or a.body_encoder)
    alone = a.embeddings or body
    trainer = collapse = None
    if a.jepa or a.flow:
        trainer = trainer_flow(a.flow_contrast) if a.flow else trainer_jepa()
        collapse = FLOW_COLLAPSE if a.flow else COLLAPSE      # spread of the embeddings in each fold
    cache = Path(a.out).with_suffix("")
    cache.mkdir(parents=True, exist_ok=True)
    todo = [k for k in a.seeds if not (cache / f"seed{k}.npz").exists()]
    if todo:
        trials, sessions, extra = load(a.sessions, a.extra, a.split, a.participants)
        print(f"{len(sessions)} sessions, {len(extra)} extra sessions", flush=True)
        labelled = labelled_extra(a.extra, a.split, a.participants) if a.labelled_extra else None
        if body:
            embed = embedder(load_model_body_encoders(a.body_encoder, DEVICE), DEVICE)
            for group in (sessions, extra, *([labelled[1]] if labelled else [])):
                attach(group, a.heart_encoder)
                attach_body_encoders(group, embed)
            print("heart, respiration and skin embedded", flush=True)
        for k in todo:
            keep = {}
            run_pretrain(trials, sessions, extra, seed=k, names=MODELS[1:] if alone else MODELS, n_boot=200,
                         keep=keep, epochs=a.epochs, keep_embeddings=a.embeddings, trainer=trainer, lag=a.jepa_lag,
                         body=body, cross_session=a.cross_session, labelled=labelled,
                         peak_end=a.peak_end)
            with open(cache / f"seed{k}.npz.tmp", "wb") as f:
                np.savez_compressed(f, **{n: np.asarray(v, dtype=str if n in ("who", "x_who") else "float32" if n.startswith("emb_")
                                                          else float) for n, v in keep.items()})
            (cache / f"seed{k}.npz.tmp").replace(cache / f"seed{k}.npz")
            if collapse is not None:
                stats = collapse[-K_FOLDS:]
                (cache / f"seed{k}.collapse.json").write_text(json.dumps(
                    {"spread_per_fold": stats, "level": COLLAPSE_LEVEL, "collapsed": collapsed(stats)}, indent=1))
                print(f"seed {k} collapsed: {collapsed(stats)}", flush=True)
            print(f"seed {k} done", flush=True)
    if alone:
        print(f"seed files in {cache}")
        return
    runs = load_runs(cache)
    runs = {k: runs[k] for k in a.seeds}
    results = {"code_version": hypotheses.code_version(), "status": "complete", "exploratory": True, "models": list(MODELS),
               "epochs": a.epochs, **summarise_pretrain_seeds(runs)}
    Path(a.out).write_text(json.dumps(hypotheses._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


# ====================================================================================================
# stack
# ====================================================================================================
DOC_STACK = """The score of the delivered model on participants never seen, and of each of its members. EXPLORATORY.

    python analysis/representation.py stack --sessions out/confirmation --split analysis/config/split_v1.json \
        --fusion out/confirmation/pretrain_seeds_gpu --body out/confirmation/pretrain_seeds_combined_emb \
        --session-shift --trial-weights --position --jepa out/confirmation/pretrain_seeds_jepa160 \
        --out out/reproduce/score.json
    # the same with the seed files *_new for seeds 6 to 10 (analysis/reproduce.py model_findings runs both)
    # test 58: --jepa out/confirmation/pretrain_seeds_jepa160_lag6 --flow out/confirmation/pretrain_seeds_flow160_lag6
    #          --out out/confirmation/flow.json (flow in place of jepa, and flow as a sixth member)
    # test 61: --jepa out/confirmation/pretrain_seeds_jepa160_lag6_pe --flow out/confirmation/pretrain_seeds_flowcon160_lag6_pe
    #          --peak-end --out out/confirmation/peak_end.json (jepa and flow on the peak-end summary)

The cross-validation behind every score of the delivered model (model/MODEL_CARD.md). Each member is
fitted on groups of participants and predicts the others, with the groups of the seed files of
analysis/representation.py pretrain_seeds, so that no participant is ever in both training and test:
  fusion     mean over the seeds of `fusion_pre`: the alignment of EEG, heart, breathing and skin
  body       the same, heart, breathing and skin read by frozen pre-trained encoders (analysis/representation.py;
             HuBERT-ECG: Coppola et al. 2024, doi:10.1101/2024.11.14.24317328, CC BY-NC 4.0; Mantis:
             Feofanov et al. 2025, arXiv:2502.15637, Apache-2.0)
  logistic   logistic regression on the per-trial measures (`all` of analysis/measures.py decode, no eye data)
  boosting   gradient boosting on the same measures (scikit-learn defaults, as in decode)
  jepa       logistic regression on encoders trained by joint-embedding prediction (analysis/representation.py)
The inputs are centred within the participant; no rating of a test participant is read.

The models of the output, in the order the delivered model was built (each step met its rule or was
delivered by decision, see model/MODEL_CARD.md):
  reference       (fusion + logistic) / 2: the blend delivered before 19 November
  stack           (fusion + logistic + boosting + body) / 4
  combined        `stack`, each probability shifted by the median of its session, p - median + 0.5
                  (--session-shift; delivered on 19 November, the sixteenth test)
  trial_weighted  the four members refitted with each training trial weighted by |rating - median of the
                  participant|, scaled to a mean of 1, then the shift (--trial-weights; `unweighted`: the
                  same refit without weights)
  position        the same with the place of the trial in its session (rank of its onset over the number
                  of trials, centred within the participant) among the measures (--position)
  jepa            the mean of five, with `jepa` (--jepa); `jepa_member` and `fusion_member` are the
                  two members alone, before the shift
  flow_sixth      the mean of six, with `flow` (--flow, the seed files of --flow-contrast): the delivered
                  model since 30 November 2026
Each candidate is compared with the step before it ("<candidate>_minus_<reference>": paired difference of
balanced accuracy, participants resampled 2000 times), and the rule says whether the difference is positive
with an interval excluding zero on these seeds; a change was delivered by rule only if it was so on seeds
1 to 5 AND on seeds 6 to 10.

Every other change tested against these models (tests 15 to 44), each with its rule, is in
analysis/archive/analysis/stack_variants.py at the git tag archive-2026-11-28; results in docs/RESULTS.md.
The output holds no value of a single participant or session.
"""


MODEL = "fusion_pre"


def out_of_fold(x: np.ndarray, y: np.ndarray, fold: np.ndarray, kind: str) -> np.ndarray:
    """Probability of every trial from the model `kind` fitted without its group."""
    p = np.full(len(y), np.nan)
    for k in np.unique(fold):
        train, test = fold != k, fold == k
        p[test] = measures._model(kind).fit(x[train], y[train]).predict_proba(x[test])[:, 1]
    return p


def trial_weights(rating: np.ndarray, who: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """|rating - median of the participant| for `rows`, scaled to a mean of 1 (all ones if every weight is 0)."""
    w = np.zeros(len(rows))
    for p in np.unique(who[rows]):
        m = who[rows] == p
        w[m] = np.abs(rating[rows][m] - np.median(rating[rows][m]))
    return w / w.mean() if w.mean() > 0 else np.ones(len(rows))


def fit_proba(kind: str, x: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray,
              weight: np.ndarray | None = None) -> np.ndarray:
    """Probability of the test rows from `kind` of decode fitted on the train rows, optionally weighted."""
    if len(np.unique(y[train])) < 2 or np.ptp(x[train], axis=0).max() == 0:
        return np.full(len(test), 0.5)
    model = measures._model(kind)
    key = "logisticregression__sample_weight" if kind == "logistic" else "sample_weight"
    model.fit(x[train], y[train], **({key: weight} if weight is not None else {}))
    return model.predict_proba(x[test])[:, 1]


def refit(runs: dict[int, dict], emb: bool, kind: str, xm: np.ndarray, weighted: bool,
          y: np.ndarray, who: np.ndarray, rating: np.ndarray, key: str = "emb_") -> np.ndarray:
    """One member refitted in the groups of every seed of `runs`, averaged over the seeds: on the seed's
    embeddings of each group (emb; `key` "emb_pe_": the peak-end ones) or on the measures `xm`, with the
    trial weights if `weighted`."""
    ps = []
    for r in runs.values():
        p, fold = np.full(len(y), np.nan), r["fold"].astype(int)
        for k in np.unique(fold):
            train, test = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            xk = r[key + MODEL][k].astype(float) if emb else xm
            w = trial_weights(rating, who, train) if weighted else None
            p[test] = fit_proba(kind, xk, y, train, test, w)
        ps.append(p)
    return np.mean(ps, axis=0)


def summarise_stack(fusion: dict[int, dict], body: dict[int, dict], x: np.ndarray, n_boot: int = 2000,
              seed: int = 0, session: np.ndarray | None = None, weigh_trials: bool = False,
              position: np.ndarray | None = None, jepa: dict | None = None, keep: dict | None = None,
              flow: dict | None = None, peak_end: bool = False) -> dict:
    """The members, the steps of the delivered model and their comparison (see the module docstring).
    `keep`, if given, receives the probabilities of every model with y and who. `flow` (with `jepa`) adds
    `flow_sixth` (the five and flow). `peak_end`
    (with `flow`) adds `flow_sixth_pe`: `flow_sixth` with jepa and flow on their peak-end inputs (test 61),
    and those two members alone before the shift (`jepa_pe_member`, `flow_pe_member`)."""
    assert sorted(fusion) == sorted(body), "not the same seeds"
    first = next(iter(fusion.values()))
    y, who = np.asarray(first["y"], float), first["who"]
    for k in fusion:
        for r in (fusion[k], body[k]):
            assert np.array_equal(r["y"], first["y"]) and np.array_equal(r["who"], who), "not the same trials"
            assert "fold" not in r or np.array_equal(r["fold"], fusion[k]["fold"]), "not the same groups"
    proba = {"fusion": np.mean([r[MODEL] for r in fusion.values()], axis=0),
             "body": np.mean([r[MODEL] for r in body.values()], axis=0)}
    for kind in ("logistic", "boosting"):
        proba[kind] = np.mean([out_of_fold(x, y, fusion[k]["fold"].astype(int), kind) for k in fusion], axis=0)
    proba["reference"] = (proba["fusion"] + proba["logistic"]) / 2
    proba["stack"] = (proba["fusion"] + proba["logistic"] + proba["boosting"] + proba["body"]) / 4
    if session is not None:
        proba["combined"] = shift(proba["stack"], session)
    if jepa is not None:
        assert weigh_trials and position is not None, "the fifth member joins `position`"
    assert flow is None or jepa is not None, "flow is compared with jepa"
    if weigh_trials:
        assert session is not None, "the trial weights are compared after the session shift"
        rating = np.asarray(first["rating"], float)
        if jepa is not None:
            xm = np.column_stack([x, position])
            cases = (("position", True, xm), ("jepa", True, xm))
            if flow is not None:
                cases += (("flow_sixth", True, xm),)
                if peak_end:
                    cases += (("flow_sixth_pe", True, xm),)
            for runs in (jepa, *([flow] if flow is not None else [])):
                for k in fusion:
                    assert k in runs and np.array_equal(runs[k]["fold"], fusion[k]["fold"]), "not the groups of --fusion"
                    assert np.array_equal(runs[k]["y"], first["y"]) and np.array_equal(runs[k]["who"], who), "not the same trials"
        elif position is not None:
            cases = (("trial_weighted", True, x), ("position", True, np.column_stack([x, position])))
        else:
            cases = (("unweighted", False, x), ("trial_weighted", True, x))
        for name, weighted, xm in cases:
            members = [(fusion, True, "logistic", "emb_"), (body, True, "logistic", "emb_"),
                       (fusion, False, "logistic", "emb_"), (fusion, False, "boosting", "emb_")]
            if name in ("jepa", "flow_sixth"):
                members.append((jepa, True, "logistic", "emb_"))
            if name == "flow_sixth":
                members.append((flow, True, "logistic", "emb_"))
            if name == "flow_sixth_pe":
                members += [(jepa, True, "logistic", "emb_pe_"), (flow, True, "logistic", "emb_pe_")]
            parts = [refit(runs, emb, kind, xm, weighted, y, who, rating, key) for runs, emb, kind, key in members]
            if name == "jepa":
                proba["jepa_member"], proba["fusion_member"] = parts[4], parts[0]
                if keep is not None:      # the five members before the shift (analysis/experiments/members_loo.py, git tag archive-2026-11-28)
                    keep["parts"] = dict(zip(("fusion", "body", "logistic", "boosting", "jepa"), parts))
            if name == "flow_sixth_pe":
                proba["jepa_pe_member"], proba["flow_pe_member"] = parts[4], parts[5]
            proba[name] = shift(np.mean(parts, axis=0), session)
    ids, codes = np.unique(who, return_inverse=True)
    draws = np.random.default_rng(seed).integers(0, len(ids), (n_boot, len(ids)))
    models = {}
    for name, p in proba.items():
        s = _stats(y, p, codes, len(ids))
        models[name] = {"balanced_accuracy": float(_balanced(s, np.arange(len(ids)))),
                        "ci": [float(q) for q in np.nanpercentile(_balanced(s, draws), [2.5, 97.5])]}
    four = ("fusion", "logistic", "boosting", "body")
    cand, ref = (("jepa", "position") if jepa is not None else ("position", "trial_weighted") if position is not None
                 else ("trial_weighted", "unweighted") if weigh_trials else ("combined", "reference")
                 if session is not None else ("stack", "reference"))
    if keep is not None:
        keep.update(proba=proba, y=y, who=who)
    d = paired_difference(y, proba[cand], proba[ref], who, n_boot, seed)
    return {"seeds": sorted(fusion), "n_trials": int(len(y)), "n_participants": int(len(ids)), "models": models,
            "correlations": {f"{a}_{b}": float(np.corrcoef(proba[a], proba[b])[0, 1])
                             for i, a in enumerate(four) for b in four[i + 1:]},
            "candidate": cand, f"{cand}_minus_{ref}": d,
            "rule": {"text": f"deliver the {cand} only if {cand} minus {ref} is positive and its interval "
                             "excludes zero, on seeds 1 to 5 and again on seeds 6 to 10",
                     "passes_on_these_seeds": bool(d["ci"][0] > 0)}}


def _scored(trials, sessions):
    """The trial table, its windows and the scored rows (the order of fusion.scored_measures)."""
    import measures
    t, win, usable = all_windows(trials, sessions)
    return t, win, usable & measures.scored_rows(t, (), [*DELIVERED, "y", "arousal_c"])


def sessions_of(trials, sessions) -> np.ndarray:
    """The session of every scored trial, in the order of fusion.scored_measures."""
    t, _, scored = _scored(trials, sessions)
    return t.session.to_numpy()[scored]


def place(onset: np.ndarray, session: np.ndarray) -> np.ndarray:
    """Rank of each onset in its session divided by the number of trials minus one (0 first, 1 last)."""
    import pandas as pd
    r = pd.Series(onset).groupby(pd.Series(session)).rank(method="first").to_numpy() - 1
    n = pd.Series(onset).groupby(pd.Series(session)).transform("size").to_numpy()
    return np.where(n > 1, r / np.maximum(n - 1, 1), 0.5)


def position_of(trials, sessions) -> np.ndarray:
    """The place of every scored trial in its session (all its trials counted), centred within the participant."""
    t, _, scored = _scored(trials, sessions)
    v = place(t.onset.to_numpy(float), t.session.to_numpy())[:, None]
    return centre_rows(np.where(scored[:, None], v, np.nan), t.participant_id.to_numpy())[scored][:, 0]


def main_stack(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=DOC_STACK.splitlines()[0])
    p.add_argument("--sessions", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--fusion", required=True, help="seed files of the fusion member")
    p.add_argument("--body", required=True, help="seed files of the body member (pretrain_seeds --embeddings)")
    p.add_argument("--out", required=True)
    p.add_argument("--extra", default=str(ROOT / "out" / "exploration_v2"))
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    p.add_argument("--session-shift", action="store_true", help="each probability shifted by its session's median")
    p.add_argument("--trial-weights", action="store_true", help="trials weighted by |rating - median|")
    p.add_argument("--position", action="store_true", help="with --trial-weights: the place of the trial in its session")
    p.add_argument("--jepa", help="with --position: seed files of pretrain_seeds --jepa --embeddings, the fifth member")
    p.add_argument("--flow", help="with --jepa: seed files of pretrain_seeds --flow --embeddings, the candidate")
    p.add_argument("--peak-end", action="store_true", help="with --flow (seed files of --peak-end): test 61")
    a = p.parse_args(argv)
    trials, sessions, _ = load(a.sessions, a.extra, a.split, a.participants)
    y, who, hand = scored_measures(trials, sessions)
    fusion, body = load_runs(a.fusion), load_runs(a.body)
    first = next(iter(fusion.values()))
    assert np.array_equal(y, first["y"]) and np.array_equal(who, first["who"]), "not the trials of the seed files"
    session = sessions_of(trials, sessions) if a.session_shift else None
    position = position_of(trials, sessions) if a.position else None
    results = {"code_version": hypotheses.code_version(), "status": "complete", "exploratory": True,
               **summarise_stack(fusion, body, hand["measures"], session=session, weigh_trials=a.trial_weights,
                           position=position)}
    if a.jepa:
        stats = [json.loads(f.read_text()) for f in sorted(Path(a.jepa).glob("seed*.collapse.json"))]
        assert len(stats) == len(fusion), "a seed of the JEPA has no collapse statistic"
        if any(s["collapsed"] for s in stats):
            raise SystemExit("the JEPA collapsed (rule of the forty-second test)")
        mine = {}
        got = summarise_stack(fusion, body, hand["measures"], keep=mine, session=sessions_of(trials, sessions),
                        weigh_trials=True, position=position_of(trials, sessions), jepa=load_runs(a.jepa))
        d = paired_difference(y, mine["proba"]["jepa"], mine["proba"]["position"], who, 2000, 0)
        alone = paired_difference(y, mine["proba"]["jepa_member"], mine["proba"]["fusion_member"], who, 2000, 0)
        results = {**results, "candidate": "jepa", "jepa_models": got["models"], "jepa_minus_position": d,
                   "jepa_alone_minus_fusion_alone": alone,
                   "min_spread": min(v for s in stats for f in s["spread_per_fold"] for v in f.values()),
                   "collapse_level": COLLAPSE_LEVEL,
                   "rule": {"text": "deliver jepa only if jepa minus position is positive and its interval "
                                    "excludes zero, on seeds 1 to 5 and again on seeds 6 to 10",
                            "passes_on_these_seeds": bool(d["ci"][0] > 0)}}
    if a.flow:
        assert a.jepa, "--flow is compared with --jepa"
        stats = [json.loads(f.read_text()) for f in sorted(Path(a.flow).glob("seed*.collapse.json"))]
        assert len(stats) == len(fusion), "a seed of the flow member has no collapse statistic"
        if any(s["collapsed"] for s in stats):
            raise SystemExit("the flow member collapsed")
        mine = {}
        got = summarise_stack(fusion, body, hand["measures"], keep=mine, session=sessions_of(trials, sessions),
                        weigh_trials=True, position=position_of(trials, sessions), jepa=load_runs(a.jepa), flow=load_runs(a.flow),
                        peak_end=a.peak_end)
        diffs = {c: paired_difference(y, mine["proba"][c], mine["proba"]["jepa"], who, 2000, 0)
                 for c in ("flow_sixth",)}
        results = {**results, "candidate": "flow", "flow_models": got["models"],
                   **{f"{c}_minus_jepa": d for c, d in diffs.items()},
                   "min_spread": min(v for s in stats for f in s["spread_per_fold"] for v in f.values()),
                   "collapse_level": COLLAPSE_LEVEL,
                   "rule": {"text": "deliver flow only if the candidate minus jepa is positive and its interval "
                                    "excludes zero on seeds 1 to 5, and positive on seeds 6 to 10",
                            "passes_on_these_seeds": {c: bool(d["ci"][0] > 0) for c, d in diffs.items()}}}
        if a.peak_end:
            d = paired_difference(y, mine["proba"]["flow_sixth_pe"], mine["proba"]["flow_sixth"], who, 2000, 0)
            results = {**results, "candidate": "flow_sixth_pe", "flow_sixth_pe_minus_flow_sixth": d,
                       "rule": {"text": "keep the peak-end summary in jepa and flow only if flow_sixth_pe minus "
                                        "flow_sixth is positive and its interval excludes zero on seeds 1 to 5, "
                                        "and positive on seeds 6 to 10",
                                "passes_on_these_seeds": bool(d["ci"][0] > 0)}}
    Path(a.out).write_text(json.dumps(hypotheses._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


COMMANDS = {"align": main_align, "heart_raw": main_heart_raw, "heart_encoder": main_heart_encoder,
            "fusion": main_fusion, "pretrain_seeds": main_pretrain_seeds, "stack": main_stack}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit(f"usage: python {sys.argv[0]} {{{'|'.join(COMMANDS)}}} [options]")
    command = sys.argv.pop(1)
    sys.argv[0] = f"{sys.argv[0]} {command}"
    COMMANDS[command]()
