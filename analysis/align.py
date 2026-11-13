"""Brain <-> heart: can a contrastive model match the EEG of a moment to its heartbeat? EXPLORATORY.

    python analysis/align.py --sessions out/confirmation --split config/split_v1.json
        --out out/confirmation/align.json

Run after the one-shot confirmatory analysis: every number here is exploratory. The settings are
those of a throwaway prototype and are not tuned here; the rule below was written before the run.

Windows: W = 20 s from the onset of each video (the video and the 10 s after it), so that every
window has the same place in the rhythm of the task. Two small 1-D convolutional encoders, one per
side, are trained with a symmetric InfoNCE loss (learned temperature). The negatives of a window
are the other windows of the same session: the same person on the same day, so that recognising
the person or the recording earns nothing. Five groups of participants; every score is computed on
participants that the encoders never saw.

Heart side, always the same: the plausible R-R intervals (cor.signals RR_MIN..RR_MAX) of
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
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.signal import hilbert
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT))
import confirm  # noqa: E402
from confirm import load_trials, session_ecg_ok  # noqa: E402
from cor.sdg import BANDS, REGIONS  # noqa: E402
from cor.series import BODY_FS  # noqa: E402
from cor.signals import RR_MAX, RR_MIN  # noqa: E402

W = 20                          # s
K_FOLDS = 5
EPOCHS = 40
SESSIONS_PER_BATCH = 8
WINDOWS_PER_SESSION = 16
DIM = 32
MIN_IBI = 100                   # plausible intervals needed in a session
MIN_WINDOWS = 8                 # windows needed to score a session
LAGS = (-2, -1, 0, 1, 2)        # s, respiration regressors
CLIP = 5.0
CONFIGS = ("raw", "clean", "gamma", "resp", "residual")
SLOW_BANDS = [b for b in BANDS if b != "gamma"]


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


def load_session(folder: Path, stem: str, trials: pd.DataFrame) -> dict | None:
    """Inputs of every configuration for one session; None when the heart or the EEG cannot be used."""
    folder = Path(folder)
    files = [folder / f"{stem}{s}" for s in (".series.csv.gz", ".body.csv.gz", ".beats.npy")]
    if not all(f.exists() for f in files):
        return None
    series, body = pd.read_csv(files[0]), pd.read_csv(files[1])
    heart = heart_series(np.load(files[2]), len(series) + 1)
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
    return {"pid": stem.split("_")[0], "session": stem, "onset": trials.onset.to_numpy(float),
            "video": trials.video.to_numpy(), "h": heart[0], "bad": heart[1] | ~np.isfinite(resp),
            "resp": np.nan_to_num(_z(resp)).astype("float32"),
            "eda": np.nan_to_num(_z(eda)).astype("float32"), "eda_bad": ~np.isfinite(eda),     # analysis/fusion.py
            **{k: v.astype("float32") for k, v in inputs.items()}}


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


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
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
    results = {"code_version": confirm.code_version(), **run(sessions, epochs=a.epochs, workers=a.workers)}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
