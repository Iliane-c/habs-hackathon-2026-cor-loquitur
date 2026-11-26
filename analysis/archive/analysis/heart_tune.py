"""The pre-trained encoder of the heart with its last layers trained again (fine-tuning). EXPLORATORY.

    python analysis/archive/analysis/heart_tune.py cache --ecg out/ecg --weights out/hubert_ecg --out out/ecg_layers
    python analysis/pretrain_seeds.py ... --heart-encoder out/ecg_emb --heart-tuned out/ecg_layers
        --weights out/hubert_ecg --out out/confirmation/pretrain_seeds_tuned.json
    python analysis/archive/analysis/heart_tune.py compare --base out/confirmation/pretrain_seeds
        --with out/confirmation/pretrain_seeds_tuned --out out/confirmation/variant_tuned.json

Run after the one-shot confirmatory analysis: every number here is exploratory.
analysis/heart_encoder.py kept HuBERT-ECG frozen (Coppola et al. 2024, medRxiv,
doi:10.1101/2024.11.14.24317328; weights `Edoardo-BS/hubert-ecg-base`, CC BY-NC 4.0: non-commercial,
never committed, cited at every use). Part 13 of analysis/archive/journal/ETAT_DE_L_ART_MODELE_DETAIL.md: a frozen encoder is rarely
enough, and training all of it at once harms it. Here its last LAYERS layers are trained with the
alignment, after the head.

What is trained. The segments, their preparation and the three segments per window are those of
analysis/heart_encoder.py. The layers below the last LAYERS never change, so `cache` writes their
output once (`<out>/<session>.npy`, seconds x frames x 768) and the training starts from it: this
is the same model as training the last layers on the trace, without running the frozen layers again.
The mean over time of the last layer is centred and scaled with the mean and the deviation that the
frozen encoder gives in the session (the embeddings of analysis/heart_encoder.py), then read by the
small encoder of analysis/heart_encoder.py. At the start the model is therefore the frozen one.
Head first (Kumar et al. 2022): during the first HEAD_FIRST of the epochs only the small encoders
are trained; then the last layers are trained too, with a step of LR (the small encoders keep
theirs). The loss stays the alignment loss; the ratings never reach the encoder. Only `fusion_pre`
is run: same seeds (1 to 5), same groups of participants, same brain, respiration and skin, same
epochs, same regression, same scored trials.

Only this setting is tried: the last LAYERS layers, HEAD_FIRST, LR, written here before any run.
Rule, written before the runs, the same as analysis/variants.py: the change is delivered only if
the ensemble with it minus the ensemble without it is positive and its interval excludes zero
(participants resampled). It is the fifth change of the alignment tested this way.
The output of `compare` holds no value of a single participant or session.
"""
import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT))
import confirm  # noqa: E402
from align import DEVICE, SESSIONS_PER_BATCH, WINDOWS_PER_SESSION, Encoder  # noqa: E402
from fusion import loo_loss  # noqa: E402
from heart_encoder import BATCH, OFFSETS, SIZE, STEP, load_model, prepare, segments  # noqa: E402
from inputs import MODALITIES, POST, PRE, trial_windows  # noqa: E402

LAYERS = 2                      # last layers of the pre-trained encoder that are trained
LR = 1e-5                       # their step
HEAD_FIRST = 0.5                # share of the epochs where only the small encoders are trained
FRAMES = 7                      # frames of a segment at the output of the encoder


@torch.no_grad()
def cache(model, x: np.ndarray, device: str | torch.device = "cpu") -> np.ndarray:
    """seconds x frames x SIZE: for the segment that starts at each second, what the last LAYERS layers read."""
    seg, seen = segments(x), []
    hook = model.encoder.layers[-LAYERS].register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    try:
        for i in range(0, len(seg), BATCH):
            model(torch.from_numpy(seg[i:i + BATCH]).to(device))
    finally:
        hook.remove()
    out = [h.float().cpu().numpy() for h in seen]
    return np.concatenate(out).astype(np.float16) if out else np.zeros((0, FRAMES, SIZE), np.float16)


class TunedHeart(nn.Module):
    """The last layers of the pre-trained encoder, then the small encoder of the frozen run.

    Input: windows x 3 segments x (frames + 2) x SIZE; after the frames of a segment come the mean and
    the deviation of the session. A value whose deviation is zero (or a window without a trace) gives zero.
    """

    def __init__(self, layers: nn.ModuleList):
        super().__init__()
        self.layers = copy.deepcopy(layers)
        self.head = Encoder(SIZE, 3, 1)

    def pooled(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        h, mu, sd = x[:, :, :-2].reshape(-1, x.shape[2] - 2, x.shape[3]), x[:, :, -2], x[:, :, -1]
        for layer in self.layers:
            h = layer(h)
            h = h[0] if isinstance(h, tuple) else h
        e = h.mean(1).reshape(mu.shape)
        return torch.where(sd > 0, (e - mu) / torch.where(sd > 0, sd, torch.ones_like(sd)), torch.zeros_like(e))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pooled(x).transpose(1, 2))


def attach(sessions: list[dict], embeddings: Path, layers: Path) -> int:
    """Gives each session what `cache` wrote (`hub_feat`, read from the disk when used) and the mean and the
    deviation of its frozen embeddings (`hub_stats`); None without both files. Returns how many have them."""
    n = 0
    for s in sessions:
        e, f = Path(embeddings) / f"{s['session']}.npy", Path(layers) / f"{s['session']}.npy"
        s["hub_feat"] = s["hub_stats"] = None
        if e.exists() and f.exists():
            emb = np.load(e).astype(np.float32)
            s["hub_feat"], s["hub_stats"] = np.load(f, mmap_mode="r"), np.stack([emb.mean(0), emb.std(0)]).astype(np.float16)
            n += 1
    return n


def _rows(s: dict, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    starts = np.round(np.asarray(starts, float)).astype(int)
    rows = starts[:, None] + np.array(OFFSETS)[None, :]
    feat = s.get("hub_feat")
    ok = (rows[:, 0] >= 0) & (rows[:, -1] < len(feat)) if feat is not None else np.zeros(len(starts), bool)
    return rows, ok


def heart_windows(s: dict, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """windows x 3 x (FRAMES + 2) x SIZE (float16) for windows whose video starts at `starts` (s); zeros where
    the trace does not cover them."""
    rows, ok = _rows(s, starts)
    out = np.zeros((len(rows), len(OFFSETS), FRAMES + 2, SIZE), np.float16)
    if ok.any():
        out[ok, :, :FRAMES] = s["hub_feat"][rows[ok]]
        out[ok, :, FRAMES:] = s["hub_stats"]
    return out, ok


def trial_heart(trials: pd.DataFrame, sessions: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """The heart windows of the trials (the table of fusion.all_windows) and the trials that have one."""
    win = np.zeros((len(trials), len(OFFSETS), FRAMES + 2, SIZE), np.float16)
    has = np.zeros(len(trials), bool)
    by_session = {s["session"]: s for s in sessions}
    for name, tr in trials.groupby("session", sort=False):
        idx = tr.index.to_numpy()
        win[idx], has[idx] = heart_windows(by_session[name], tr.onset.to_numpy(float))
    return win, has


class Dense:
    """The heart windows of a session, built when they are picked: the segments are kept once, not per window."""

    def __init__(self, table: np.ndarray, rows: np.ndarray, stats: np.ndarray | None):
        self.table, self.rows = torch.from_numpy(table), torch.from_numpy(rows)
        self.stats = torch.from_numpy(stats) if stats is not None else torch.zeros((2, SIZE), dtype=torch.float16)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, pick: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.table[self.rows[pick]], self.stats.expand(len(pick), len(OFFSETS), 2, SIZE)], 2)


def dense_with(s: dict, step: int = STEP) -> dict:
    """pretrain.dense_windows with the heart as a `Dense`; a window without a trace is left out."""
    starts = np.arange(PRE, len(s["clean"]) - POST + 2, step)
    win, ok = trial_windows(s, starts)
    rows, has = _rows(s, starts)
    rows = rows[ok & has]
    seconds, index = np.unique(rows, return_inverse=True)
    table = (np.ascontiguousarray(s["hub_feat"][seconds]) if len(seconds)
             else np.zeros((0, FRAMES, SIZE), np.float16))
    out = {m: torch.from_numpy(win[m][ok & has]) for m in MODALITIES if m != "heart"}
    return {**out, "heart": Dense(table, index.reshape(rows.shape).astype(np.int64), s.get("hub_stats"))}


def trainer(layers: nn.ModuleList) -> Callable:
    """fusion.train_encoders with the heart of `TunedHeart`: its last layers start from `layers` in every fold."""
    def train(data: list[dict], epochs: int, rng: np.random.Generator) -> dict[str, nn.Module]:
        data = [d for d in data if len(d["brain"]) >= 4]
        enc = {m: TunedHeart(layers) if m == "heart" else
               Encoder(data[0][m].shape[1], 3, 1) if m == "brain" else Encoder(1, 7, 2) for m in MODALITIES}
        enc = {m: e.to(DEVICE) for m, e in enc.items()}
        tuned = enc["heart"].layers
        log_t = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32, device=DEVICE))
        small = [p for m, e in enc.items() for p in (e.head if m == "heart" else e).parameters()]
        opt = torch.optim.AdamW([{"params": [*small, log_t], "lr": 1e-3}, {"params": list(tuned.parameters()), "lr": LR}],
                                weight_decay=1e-4)
        for epoch in range(epochs):
            tune = epoch >= int(epochs * HEAD_FIRST)
            tuned.train(tune).requires_grad_(tune)
            order = rng.permutation(len(data))
            for i in range(0, len(order), SESSIONS_PER_BATCH):
                picks, group = [], []
                for j, k in enumerate(order[i:i + SESSIONS_PER_BATCH]):
                    n = len(data[k]["brain"])
                    pick = torch.from_numpy(rng.choice(n, min(WINDOWS_PER_SESSION, n), replace=False))
                    picks.append((k, pick)), group.extend([j] * len(pick))
                z = [enc[m](torch.cat([data[k][m][pick] for k, pick in picks]).to(DEVICE)) for m in MODALITIES]
                loss = loo_loss(z, torch.tensor(group, device=DEVICE), log_t)
                opt.zero_grad()
                loss.backward()
                opt.step()
                with torch.no_grad():
                    log_t.clamp_(0, np.log(100.0))
        return {m: e.cpu().eval().requires_grad_(False) for m, e in enc.items()}
    return train


def compare(base: dict[int, dict], changed: dict[int, dict], n_boot: int = 2000, seed: int = 0) -> dict:
    from variants import compare as rule
    return rule(base, changed, "heart_tuned", n_boot, seed)


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("cache")
    e.add_argument("--ecg", required=True, help="folder of analysis/heart_raw.py")
    e.add_argument("--weights", required=True, help="folder with config.json and model.safetensors")
    e.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--base", required=True, help="folder of the seed files of the delivered alignment")
    c.add_argument("--with", dest="changed", required=True, help="folder of the seed files with the change")
    c.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.command == "cache":
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        todo = [f for f in sorted(Path(a.ecg).glob("*.npz")) if not (out / f"{f.stem}.npy").exists()]
        print(f"{len(todo)} session(s) to read", flush=True)
        model = load_model(a.weights).to(DEVICE) if todo else None
        for f in todo:
            with np.load(f) as z:
                feat = cache(model, prepare(z["ecg"], int(z["fs"])), DEVICE)
            assert feat.shape[1:] == (FRAMES, SIZE), feat.shape
            tmp = out / f"{f.stem}.npy.tmp"
            with open(tmp, "wb") as h:
                np.save(h, feat)
            tmp.replace(out / f"{f.stem}.npy")
        print(f"layers in {out}")
        return
    from longer import load
    results = {"code_version": confirm.code_version(), "status": "complete", "exploratory": True,
               "settings": {"encoder": "HuBERT-ECG base (Edoardo-BS/hubert-ecg-base, CC BY-NC 4.0)",
                            "trained_layers": LAYERS, "lr": LR, "head_first": HEAD_FIRST},
               **compare(load(a.base), load(a.changed))}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
