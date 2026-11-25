"""A joint-embedding predictive objective for the alignment encoders (forty-second test). EXPLORATORY.

The rule, the choices and their sources are in the docstring of analysis/stack.py ("A joint-embedding
predictive member") and in part 17 of analysis/archive/journal/ETAT_DE_L_ART_MODELE_DETAIL.md. Everything of fusion.train_encoders is kept
(encoders, batches, AdamW 1e-3, weight decay 1e-4, epochs) except the objective: each modality m has a
target encoder, an exponential moving average of its encoder, and a predictor that reads the mean of the
other modalities' embeddings of the same window and predicts the target embedding of m; the loss is the
mean over m of 2 - 2 cos(prediction, target). `trainer(variance=...)` gives the hook of pretrain.run.
The collapse statistic of each fold (mean over dimensions of the standard deviation of the unit
embeddings of up to COLLAPSE_WINDOWS training windows, per modality) is appended to `COLLAPSE`; it uses
no rating.
"""
import copy
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from align import DEVICE, DIM, SESSIONS_PER_BATCH, WINDOWS_PER_SESSION, Encoder  # noqa: E402
from fusion import MODALITIES, loo_loss  # noqa: E402

MOMENTUM_BASE = 0.99
COLLAPSE_LEVEL = 0.1 / math.sqrt(DIM)
VARIANCE_TARGET = 1 / math.sqrt(DIM)     # the spread of each dimension of isotropic unit vectors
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


def variance_term(z: list[torch.Tensor]) -> torch.Tensor:
    """VICReg's hinge on the spread of each dimension, at the spread of isotropic unit vectors."""
    return sum(F.relu(VARIANCE_TARGET - zm.std(0)).mean() for zm in z) / len(z)


@torch.no_grad()
def spread(enc: dict[str, Encoder], data: list[dict[str, torch.Tensor]], rng: np.random.Generator) -> dict[str, float]:
    """Mean over dimensions of the standard deviation of the embeddings of up to COLLAPSE_WINDOWS windows."""
    rows = [(k, i) for k, d in enumerate(data) for i in range(len(d["brain"]))]
    pick = [rows[j] for j in rng.choice(len(rows), min(COLLAPSE_WINDOWS, len(rows)), replace=False)]
    out = {}
    for m in MODALITIES:
        x = torch.stack([data[k][m][i] for k, i in pick])
        out[m] = float(enc[m](x).std(0).mean())
    return out


def train_jepa(data: list[dict[str, torch.Tensor]], epochs: int, rng: np.random.Generator,
               variance: bool = False, hybrid: bool = False) -> dict[str, Encoder]:
    """fusion.train_encoders with the joint-embedding predictive objective (see the module docstring).
    `hybrid` (forty-fourth test): the contrastive loss of fusion.train_encoders is added, weight 1 each,
    with its learned temperature clamped as there."""
    data = [d for d in data if len(d["brain"]) >= 4]
    enc = {m: Encoder(data[0][m].shape[1], 3, 1) if m == "brain" or data[0][m].shape[1] > 1 else Encoder(1, 7, 2)
           for m in MODALITIES}
    enc = {m: e.to(DEVICE) for m, e in enc.items()}
    tgt = {m: copy.deepcopy(e) for m, e in enc.items()}
    for e in tgt.values():
        e.requires_grad_(False)
    pred = [predictor().to(DEVICE) for _ in MODALITIES]
    log_t = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32, device=DEVICE))
    opt = torch.optim.AdamW([*(p for e in enc.values() for p in e.parameters()),
                             *(p for q in pred for p in q.parameters()), *([log_t] if hybrid else [])],
                            1e-3, weight_decay=1e-4)
    total, step = epochs * -(-len(data) // SESSIONS_PER_BATCH), 0
    for _ in range(epochs):
        order = rng.permutation(len(data))
        for i in range(0, len(order), SESSIONS_PER_BATCH):
            picks, group = [], []
            for j, k in enumerate(order[i:i + SESSIONS_PER_BATCH]):
                n = len(data[k]["brain"])
                pick = torch.from_numpy(rng.choice(n, min(WINDOWS_PER_SESSION, n), replace=False))
                picks.append((k, pick)), group.extend([j] * len(pick))
            x = {m: torch.cat([data[k][m][pick] for k, pick in picks]).to(DEVICE) for m in MODALITIES}
            z = [enc[m](x[m]) for m in MODALITIES]
            with torch.no_grad():
                t = [tgt[m](x[m]) for m in MODALITIES]
            loss = jepa_loss(z, t, pred)
            if variance:
                loss = loss + variance_term(z)
            if hybrid:
                loss = loss + loo_loss(z, torch.tensor(group, device=DEVICE), log_t)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if hybrid:
                with torch.no_grad():
                    log_t.clamp_(0, np.log(100.0))
            tau = momentum(step, total)
            with torch.no_grad():
                for m in MODALITIES:
                    for pt, po in zip(tgt[m].parameters(), enc[m].parameters()):
                        pt.mul_(tau).add_(po.detach(), alpha=1 - tau)
            step += 1
    enc = {m: e.cpu().eval() for m, e in enc.items()}
    COLLAPSE.append(spread(enc, data, np.random.default_rng(0)))
    return enc


def trainer(variance: bool = False, hybrid: bool = False):
    """The hook of pretrain.run(..., trainer=...)."""
    def train(data, epochs, rng):
        return train_jepa(data, epochs, rng, variance=variance, hybrid=hybrid)
    return train


def collapsed(stats: list[dict[str, float]]) -> bool:
    """Collapse: the spread is below COLLAPSE_LEVEL in any modality of any fold."""
    return any(v < COLLAPSE_LEVEL for s in stats for v in s.values())
