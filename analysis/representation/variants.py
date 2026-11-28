"""Three more changes of the alignment of the delivered model, each tested alone. EXPLORATORY.

    python analysis/representation/pretrain_seeds.py ... --variant own --out out/confirmation/pretrain_seeds_own.json
    python analysis/representation/variants.py --base out/confirmation/pretrain_seeds --with out/confirmation/pretrain_seeds_own
        --name own --out out/confirmation/variant_own.json

Run after the one-shot confirmatory analysis: every number here is exploratory. These are the
changes of analysis/archive/journal/ETAT_DE_L_ART_MODELE_DETAIL.md (parts 10.5 and 12.7) that had not been tried. Each one changes
the alignment of `fusion_pre` only: same seeds (1 to 5), same groups of participants, same
encoders, same number of epochs, same windows, same two-class regression, same scored trials.

  own     an objective of its own for each modality, added to the alignment between modalities.
          The alignment keeps what the modalities share (Liang et al. 2023, FactorCL); CoMM
          (Dufumier et al. 2025) and xMAE (2026) keep what one modality knows alone. Here, for
          each modality, the embedding of a window and the embedding of the same window with a
          part hidden (`augment`) are brought together, those of the other windows of the session
          apart. Both terms weigh the same. No reconstruction: the encoders have no decoder.
  robust  hidden parts and a dropped modality during the alignment. Every window is given with a
          part hidden (`augment`), and at one step out of two (P_DROP) one modality, drawn at
          random, is left out of the alignment. The prediction reads the full windows.
  lag     the body read later than the brain. The skin and the heart answer a few seconds after
          the event. The windows of the heart, of respiration and of the skin start LAG s after
          the window of the brain, in the alignment and at prediction. A trial whose later window
          cannot be used keeps its window without lag, so that the scored trials do not change.

Only these settings are tried: MASK, DROP_CHANNELS, P_DROP and LAG are written here before any run.

Compared, for `fusion_pre`, on the same trials: the ensemble of the five seeds with the change
against the ensemble of the five seeds without it (the alignment of the delivered model).
Rule, written before the runs, the same for each change: it is delivered only if the ensemble
with it minus the ensemble without it is positive and its interval excludes zero (participants
resampled). Three changes are tested: one interval that excludes zero by a hair would have to be
read with that in mind.
The output holds no value of a single participant or session.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
sys.path.insert(0, str(ROOT))
import confirm  # noqa: E402
from align import DEVICE, SESSIONS_PER_BATCH, WINDOWS_PER_SESSION, Encoder  # noqa: E402
from fusion import MODALITIES, loo_loss  # noqa: E402
import inputs  # noqa: E402
from inputs import BODY_FS, SOURCE  # noqa: E402,F401

NAMES = ("own", "robust", "lag")
MASK = 0.2                      # share of the time of a window that is hidden (one stretch)
DROP_CHANNELS = 0.2             # share of the channels of the brain window that are hidden
P_DROP = 0.5                    # share of the steps where one modality is left out (`robust`)
LAG = 2                         # s, the body after the brain (`lag`)


def augment(x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """A copy of windows x channels x time with one stretch of MASK of the time set to zero in each window,
    and, when there are several channels, each channel set to zero with probability DROP_CHANNELS.

    The inputs are z-scored: zero is the mean of the session.
    """
    n, c, t = x.shape
    span = max(1, round(MASK * t))
    start = torch.from_numpy(rng.integers(0, t - span + 1, n))[:, None].to(x.device)
    at = torch.arange(t, device=x.device)[None, :]
    out = x.masked_fill(((at >= start) & (at < start + span))[:, None, :], 0.0)
    if c > 1:
        out = out.masked_fill(torch.from_numpy(rng.random((n, c)) < DROP_CHANNELS)[:, :, None].to(x.device), 0.0)
    return out


def own_loss(z: torch.Tensor, z_hidden: torch.Tensor, group: torch.Tensor, log_t: torch.Tensor) -> torch.Tensor:
    """Symmetric InfoNCE between the embedding of a window and that of its hidden version, within a session."""
    logits = (z @ z_hidden.T * log_t.exp()).masked_fill(group[:, None] != group[None, :], -1e9)
    target = torch.arange(len(z), device=z.device)
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2


def train_variant(data: list[dict[str, torch.Tensor]], epochs: int, rng: np.random.Generator,
                  variant: str) -> dict[str, Encoder]:
    """fusion.train_encoders with the change `own` or `robust` (see the module docstring)."""
    if variant not in ("own", "robust"):
        raise ValueError(f"unknown variant {variant}")
    data = [d for d in data if len(d["brain"]) >= 4]
    enc = {m: Encoder(data[0][m].shape[1], 3, 1) if m == "brain" else Encoder(1, 7, 2) for m in MODALITIES}
    enc = {m: e.to(DEVICE) for m, e in enc.items()}
    log_t = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32, device=DEVICE))
    log_s = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32, device=DEVICE))
    opt = torch.optim.AdamW([*(p for e in enc.values() for p in e.parameters()), log_t, log_s], 1e-3, weight_decay=1e-4)
    for _ in range(epochs):
        order = rng.permutation(len(data))
        for i in range(0, len(order), SESSIONS_PER_BATCH):
            picks, group = [], []
            for j, k in enumerate(order[i:i + SESSIONS_PER_BATCH]):
                n = len(data[k]["brain"])
                pick = torch.from_numpy(rng.choice(n, min(WINDOWS_PER_SESSION, n), replace=False))
                picks.append((k, pick)), group.extend([j] * len(pick))
            group = torch.tensor(group, device=DEVICE)
            x = {m: torch.cat([data[k][m][pick] for k, pick in picks]).to(DEVICE) for m in MODALITIES}
            if variant == "own":
                z = {m: enc[m](x[m]) for m in MODALITIES}
                loss = loo_loss(list(z.values()), group, log_t) + sum(
                    own_loss(z[m], enc[m](augment(x[m], rng)), group, log_s) for m in MODALITIES) / len(MODALITIES)
            else:
                left_out = MODALITIES[rng.integers(len(MODALITIES))] if rng.random() < P_DROP else None
                loss = loo_loss([enc[m](augment(x[m], rng)) for m in MODALITIES if m != left_out], group, log_t)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                log_t.clamp_(0, np.log(100.0)), log_s.clamp_(0, np.log(100.0))
    return {m: e.cpu().eval() for m, e in enc.items()}


def lagged(s: dict, lag: int | dict[str, int] = LAG) -> dict:
    """The session with its body signals read `lag` s later (inputs.lagged, shared with the delivered model)."""
    return inputs.lagged(s, lag)


def compare(base: dict[int, dict], changed: dict[int, dict], name: str, n_boot: int = 2000, seed: int = 0) -> dict:
    """The ensemble with the change against the ensemble without it (analysis/longer.summarise), and the rule."""
    from longer import summarise
    r = summarise(base, changed, n_boot, seed)
    d = r["long_minus_short"]
    return {"variant": name, "seeds": r["seeds"], "n_trials": r["n_trials"], "n_participants": r["n_participants"],
            "model": r["model"], "without": r["short"], "with": r["long"], "with_minus_without": d,
            "rule": {"text": "deliver the change only if the ensemble with it minus the ensemble without it is "
                             "positive and its interval excludes zero", "deliver_the_change": bool(d["ci"][0] > 0)}}


def main(argv: Sequence[str] | None = None) -> None:
    from longer import load
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base", required=True, help="folder of the seed files of the delivered alignment")
    p.add_argument("--with", dest="changed", required=True, help="folder of the seed files with the change")
    p.add_argument("--name", required=True, choices=NAMES)
    p.add_argument("--out", required=True)
    p.add_argument("--lag", type=int, default=LAG, help="with --name lag: the lag the seed files were trained with "
                                                        "(--fusion-lag of analysis/representation/pretrain_seeds.py)")
    a = p.parse_args(argv)
    settings = {"own": {"mask": MASK, "drop_channels": DROP_CHANNELS},
                "robust": {"mask": MASK, "drop_channels": DROP_CHANNELS, "p_drop": P_DROP}, "lag": {"lag_s": a.lag}}
    results = {"code_version": confirm.code_version(), "status": "complete", "exploratory": True,
               "settings": settings[a.name], **compare(load(a.base), load(a.changed), a.name)}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
