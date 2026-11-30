"""The flow member: each signal's embedding generated from the others by conditional flow matching.

Everything of jepa.train_jepa is kept (encoders, batches, AdamW 1e-3, weight decay 1e-4, epochs, target
encoders as exponential moving averages) except the objective: for each modality m, a velocity network
reads a point x_t = (1 - t) x0 + t x1 between Gaussian noise x0 and the unit target embedding x1 of m, the
time t, and the mean c of the other modalities' embeddings of the same window, and is fitted to x1 - x0 by
mean squared error (Lipman et al. 2023, Flow matching for generative modeling, ICLR; Tong et al. 2024,
TMLR). The gradient reaches the encoders through c, so they learn what describes the distribution of the
other signals, not only its mean. `trainer()` gives the hook of pretrain.run; the collapse statistic of each
fold is appended to `COLLAPSE`, with the level of jepa.py; it uses no rating.

`readout=True` (test 59, docs/ETAT_DE_L_ART_FLOW.md 2.1 and 2.2): t is drawn from a logit-normal law
centred on 0.5 (Esser et al. 2024) instead of uniformly; the condition is replaced by zero with
probability DROP, so that the velocity network also learns each signal alone; and each modality's encoder
returned gives, after its embedding, the hidden layer of its velocity network at t = 0.5 on its own target
embedding without noise and without condition (Chefer et al. 2026, Self-Flow: the features of the network
at an intermediate noise level). The read-out is per modality, as fusion.embed asks.

`contrast=True` (test 60, docs/ETAT_DE_L_ART_FLOW.md 2.3): the loss of the fusion member (fusion.loo_loss,
windows of one session against each other, learned temperature) is added to the flow loss with weight 1,
so the encoders get a direct gradient besides the one through the condition.
"""
import copy
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
from align import DEVICE, DIM, SESSIONS_PER_BATCH, WINDOWS_PER_SESSION, Encoder  # noqa: E402
from fusion import MODALITIES, loo_loss  # noqa: E402
from jepa import COLLAPSE_LEVEL, momentum, spread  # noqa: E402,F401

TIME_FEATURES = 16
DROP = 0.15
READ_T = 0.5
COLLAPSE: list[dict[str, float]] = []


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


class Readout(nn.Module):
    """One modality's read-out: its embedding, then the hidden layer of its velocity network at READ_T."""

    def __init__(self, enc: Encoder, tgt: Encoder, vel: Velocity):
        super().__init__()
        self.enc, self.tgt, self.vel = enc, tgt, vel

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z, x1 = self.enc(x), nn.functional.normalize(self.tgt(x), dim=1)
        t = torch.full((len(x), 1), READ_T)
        return torch.cat([z, self.vel.hidden(READ_T * x1, torch.zeros_like(z), t)], 1)


def times(n: int, gen: torch.Generator, law: str = "uniform", device=None) -> torch.Tensor:
    """n times in (0, 1): uniform, or the sigmoid of a standard normal ("logit_normal")."""
    if law == "logit_normal":
        return torch.sigmoid(torch.randn(n, 1, generator=gen, device=device))
    return torch.rand(n, 1, generator=gen, device=device)


def velocity() -> nn.Module:
    return Velocity()


def flow_loss(z: list[torch.Tensor], target: list[torch.Tensor], vel: list[nn.Module],
              gen: torch.Generator, law: str = "uniform", drop: float = 0.0) -> torch.Tensor:
    """Mean over the modalities of the conditional flow-matching loss (see the module docstring)."""
    total, n = sum(z), len(z)
    loss = 0.0
    for i in range(n):
        x1 = nn.functional.normalize(target[i].detach(), dim=1)
        x0 = torch.randn(x1.shape, generator=gen, device=x1.device) / math.sqrt(DIM)
        t = times(len(x1), gen, law, x1.device)
        xt = (1 - t) * x0 + t * x1
        c = (total - z[i]) / (n - 1)
        if drop:
            c = c * (torch.rand(len(c), 1, generator=gen, device=c.device) >= drop)
        loss = loss + ((vel[i](xt, c, t) - (x1 - x0)) ** 2).mean()
    return loss / n


def train_flow(data: list[dict[str, torch.Tensor]], epochs: int, rng: np.random.Generator,
               readout: bool = False, contrast: bool = False) -> dict[str, nn.Module]:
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
            loss = flow_loss(z, t, vel, gen, *(("logit_normal", DROP) if readout else ()))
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
    COLLAPSE.append(spread(enc, data, np.random.default_rng(0)))
    if readout:
        return {m: Readout(enc[m], tgt[m].cpu().eval(), vel[i].cpu().eval()) for i, m in enumerate(MODALITIES)}
    return enc


def trainer(readout: bool = False, contrast: bool = False):
    """The hook of pretrain.run(..., trainer=...)."""
    return lambda data, epochs, rng: train_flow(data, epochs, rng, readout, contrast)


def collapsed(stats: list[dict[str, float]]) -> bool:
    """Collapse: the spread is below COLLAPSE_LEVEL in any modality of any fold."""
    return any(v < COLLAPSE_LEVEL for s in stats for v in s.values())
