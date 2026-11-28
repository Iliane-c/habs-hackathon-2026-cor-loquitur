"""A joint-embedding predictive objective for the alignment encoders (forty-second test). EXPLORATORY.

The rule, the choices and their sources are in the docstring of analysis/representation/stack.py ("A joint-embedding
predictive member") and in part 17 of analysis/archive/journal/ETAT_DE_L_ART_MODELE_DETAIL.md. Everything of fusion.train_encoders is kept
(encoders, batches, AdamW 1e-3, weight decay 1e-4, epochs) except the objective: each modality m has a
target encoder, an exponential moving average of its encoder, and a predictor that reads the mean of the
other modalities' embeddings of the same window and predicts the target embedding of m; the loss is the
mean over m of 2 - 2 cos(prediction, target). `trainer(variance=...)` gives the hook of pretrain.run.
The collapse statistic of each fold (mean over dimensions of the standard deviation of the unit
embeddings of up to COLLAPSE_WINDOWS training windows, per modality) is appended to `COLLAPSE`; it uses
no rating.

`regulariser` (forty-sixth test, analysis/archive/analysis/jepa_reg.py, rule there) keeps the embeddings from collapsing in
every step, not only as a fallback:
  vicreg  VICReg's variance and covariance terms (Bardes et al. 2022) on each modality's embeddings, the EMA
          target kept. The embeddings are scaled by sqrt(DIM) first, so that isotropic unit vectors have a
          standard deviation of 1 per dimension, VICReg's target, and 2 - 2 cos is then VICReg's mean squared
          invariance term; VICReg's weights 25 / 25 / 1 give 1 for the variance and 1/25 for the covariance.
  sigreg  LeJEPA (Balestriero and LeCun 2025, arXiv:2511.08544): no EMA target and no stop-gradient, the
          target of each modality is its own embedding; SIGReg (Epps-Pulley test of the sqrt(DIM)-scaled
          embeddings against a standard normal, along SIGREG_SLICES random directions drawn at every step,
          SIGREG_KNOTS points on [-5, 5]) keeps them spread; loss = (1 - SIGREG_LAMBDA) * prediction +
          SIGREG_LAMBDA * SIGReg, LeJEPA's default.
"""
import copy
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
from align import DEVICE, DIM, SESSIONS_PER_BATCH, WINDOWS_PER_SESSION, Encoder  # noqa: E402
from fusion import MODALITIES, loo_loss  # noqa: E402

MOMENTUM_BASE = 0.99
COLLAPSE_LEVEL = 0.1 / math.sqrt(DIM)
VARIANCE_TARGET = 1 / math.sqrt(DIM)     # the spread of each dimension of isotropic unit vectors
COLLAPSE_WINDOWS = 4096
REGULARISERS = ("vicreg", "sigreg")
VICREG_VARIANCE, VICREG_COVARIANCE = 1.0, 1 / 25
SIGREG_LAMBDA, SIGREG_SLICES, SIGREG_KNOTS = 0.05, 256, 17
COLLAPSE: list[dict[str, float]] = []


def predictor() -> nn.Module:
    """Two layers, as the predictor of BYOL and SimSiam."""
    return nn.Sequential(nn.Linear(DIM, 4 * DIM), nn.BatchNorm1d(4 * DIM), nn.ReLU(), nn.Linear(4 * DIM, DIM))


def momentum(step: int, total: int, base: float = MOMENTUM_BASE) -> float:
    """From `base` to 1 by a cosine over the steps (BYOL)."""
    return 1 - (1 - base) * (math.cos(math.pi * step / max(total, 1)) + 1) / 2


def jepa_loss(z: list[torch.Tensor], target: list[torch.Tensor], pred: list[nn.Module],
              stop_gradient: bool = True) -> torch.Tensor:
    """Mean over the modalities of 2 - 2 cos(predictor of the mean of the others, target)."""
    total, n = sum(z), len(z)
    loss = 0.0
    for i in range(n):
        p = pred[i]((total - z[i]) / (n - 1))
        t = target[i].detach() if stop_gradient else target[i]
        loss = loss + (2 - 2 * F.cosine_similarity(p, t, dim=1)).mean()
    return loss / n


def variance_term(z: list[torch.Tensor]) -> torch.Tensor:
    """VICReg's hinge on the spread of each dimension, at the spread of isotropic unit vectors."""
    return sum(F.relu(VARIANCE_TARGET - zm.std(0)).mean() for zm in z) / len(z)


def vicreg_term(z: list[torch.Tensor]) -> torch.Tensor:
    """VICReg's variance hinge and covariance penalty, weighted, averaged over the modalities (see the docstring)."""
    out = 0.0
    for zm in z:
        x = zm * math.sqrt(zm.shape[1])
        std = torch.sqrt(x.var(0) + 1e-4)
        x = x - x.mean(0)
        cov = (x.T @ x) / (len(x) - 1)
        off = cov - torch.diag(torch.diag(cov))
        out = out + VICREG_VARIANCE * F.relu(1 - std).mean() + VICREG_COVARIANCE * off.pow(2).sum() / x.shape[1]
    return out / len(z)


def sigreg_term(z: list[torch.Tensor], generator: torch.Generator | None = None) -> torch.Tensor:
    """SIGReg: the Epps-Pulley statistic of random 1-D projections of the scaled embeddings, against N(0, 1)."""
    t = torch.linspace(-5, 5, SIGREG_KNOTS, device=z[0].device)
    weight = torch.exp(-t ** 2 / 2)
    out = 0.0
    for zm in z:
        x = zm * math.sqrt(zm.shape[1])
        a = torch.randn(x.shape[1], SIGREG_SLICES, generator=generator).to(x.device)
        h = x @ (a / a.norm(dim=0))                              # windows x slices
        th = h.unsqueeze(-1) * t                                 # windows x slices x knots
        err = (th.cos().mean(0) - weight) ** 2 + th.sin().mean(0) ** 2
        out = out + torch.trapezoid(err * weight, t, dim=-1).mean() * len(x)
    return out / len(z)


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
               variance: bool = False, hybrid: bool = False, regulariser: str | None = None) -> dict[str, Encoder]:
    """fusion.train_encoders with the joint-embedding predictive objective (see the module docstring).
    `hybrid` (forty-fourth test): the contrastive loss of fusion.train_encoders is added, weight 1 each,
    with its learned temperature clamped as there."""
    assert regulariser in (None, *REGULARISERS), regulariser
    assert not regulariser or not (variance or hybrid), "the regularisers are tested alone"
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
            if regulariser == "sigreg":
                loss = (1 - SIGREG_LAMBDA) * jepa_loss(z, z, pred, stop_gradient=False) + SIGREG_LAMBDA * sigreg_term(z)
            else:
                with torch.no_grad():
                    t = [tgt[m](x[m]) for m in MODALITIES]
                loss = jepa_loss(z, t, pred)
            if regulariser == "vicreg":
                loss = loss + vicreg_term(z)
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
                for m in (MODALITIES if regulariser != "sigreg" else ()):
                    for pt, po in zip(tgt[m].parameters(), enc[m].parameters()):
                        pt.mul_(tau).add_(po.detach(), alpha=1 - tau)
            step += 1
    enc = {m: e.cpu().eval() for m, e in enc.items()}
    COLLAPSE.append(spread(enc, data, np.random.default_rng(0)))
    return enc


def trainer(variance: bool = False, hybrid: bool = False, regulariser: str | None = None):
    """The hook of pretrain.run(..., trainer=...)."""
    def train(data, epochs, rng):
        return train_jepa(data, epochs, rng, variance=variance, hybrid=hybrid, regulariser=regulariser)
    return train


def collapsed(stats: list[dict[str, float]]) -> bool:
    """Collapse: the spread is below COLLAPSE_LEVEL in any modality of any fold."""
    return any(v < COLLAPSE_LEVEL for s in stats for v in s.values())
