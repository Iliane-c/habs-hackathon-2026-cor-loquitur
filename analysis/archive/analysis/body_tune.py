"""The pre-trained encoders of the whole body with their last layers trained again. EXPLORATORY.

    python analysis/pretrain_seeds.py ... --heart-encoder out/ecg_emb --heart-tuned out/ecg_layers
        --weights out/hubert_ecg --body-encoder out/mantis --out out/confirmation/pretrain_seeds_body_tuned.json
    python analysis/archive/analysis/body_tune.py --base out/confirmation/pretrain_seeds
        --with out/confirmation/pretrain_seeds_body_tuned --out out/confirmation/variant_body_tuned.json
    python analysis/pretrain_seeds.py ... (as above) --lora 4 --out out/confirmation/pretrain_seeds_body_lora.json
    python analysis/archive/analysis/body_tune.py --lora --base out/confirmation/pretrain_seeds
        --with out/confirmation/pretrain_seeds_body_lora --out out/confirmation/variant_body_lora.json

Run after the one-shot confirmatory analysis: every number here is exploratory.
analysis/body_encoders.py kept the three body encoders frozen: the heart by HuBERT-ECG (Coppola et
al. 2024, medRxiv, doi:10.1101/2024.11.14.24317328; weights `Edoardo-BS/hubert-ecg-base`, CC BY-NC
4.0), the respiration and the skin by Mantis (Feofanov et al. 2025, arXiv:2502.15637; weights
`paris-noah/Mantis-8M`, Apache-2.0). Here the last LAYERS layers of each are trained with the
alignment, after the head: the setting of analysis/archive/analysis/heart_tune.py (LAYERS, HEAD_FIRST, LR), applied
to the three. The weights are never committed and cited at every use.

What is trained. The inputs are those of analysis/body_encoders.py: the heart from the cached
output of its frozen layers (analysis/archive/analysis/heart_tune.py), the respiration and the skin from their
windows, stretched and read by Mantis (one copy per modality). Each output is centred and scaled
with the mean and the deviation that the frozen encoder gives in the session, so the model starts
as the frozen one. During the first HEAD_FIRST of the epochs only the small encoders are trained;
then the last layers too, with a step of LR. The loss stays the alignment loss; the ratings never
reach the encoders. Only `fusion_pre` is run: same seeds (1 to 5), same groups of participants,
same brain, same epochs, same regression, same scored trials.

Only this setting is tried, written here before any run.
Rule, written before the runs, the same as analysis/variants.py: the change is delivered only if
the ensemble with it minus the ensemble without it is positive and its interval excludes zero
(participants resampled). It is the eighth change of the alignment tested on the same trials: its
result is read with that in mind.

Second run (`--lora`), written after the first and before it is run: the same layers, but instead
of training their weights, low-rank adapters are added to their attention projections (LoRA, Hu et
al. 2022, arXiv:2106.09685): HuBERT-ECG q_proj, k_proj, v_proj, out_proj; Mantis to_qkv and
to_out.0. Rank LORA_RANK, scale LORA_ALPHA / LORA_RANK, step LORA_LR; the second matrix starts at
zero, so the model again starts as the frozen one. Only the adapters are trained, after the head as
before. Part 13.3 of analysis/archive/journal/ETAT_DE_L_ART_MODELE_DETAIL.md: fewer trained values, so less overfitting, with no
proven gain. Same rule. It is the ninth change tested on the same trials.
The output holds no value of a single participant or session.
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
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT))
import confirm  # noqa: E402
import heart_tune  # noqa: E402
from align import DEVICE, SESSIONS_PER_BATCH, WINDOWS_PER_SESSION, Encoder  # noqa: E402
from body_encoders import GENERAL, LENGTH, SIZE  # noqa: E402
from lora import add_lora  # noqa: E402
from fusion import loo_loss  # noqa: E402
from heart_tune import HEAD_FIRST, LAYERS, LR, TunedHeart  # noqa: E402
from inputs import MODALITIES  # noqa: E402


LORA_RANK = 4
LORA_ALPHA = 8
LORA_LR = 1e-4
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "out_proj", "to_qkv", "to_out.0")


def pack(win: np.ndarray, stats: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """windows x 1 x (samples + 2 SIZE): each window followed by the mean and the deviation of its session."""
    tail = np.concatenate(stats).astype(np.float32)
    return np.concatenate([win.astype(np.float32), np.broadcast_to(tail, (len(win), 1, len(tail)))], 2)


class TunedGeneral(nn.Module):
    """The general encoder, its last layers trainable, then the small encoder of the frozen run."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.head = Encoder(SIZE, 3, 1)

    @property
    def layers(self) -> nn.ModuleList:
        return self.model.transf_unit.transformer.layers[-LAYERS:]

    def tune(self, on: bool) -> None:
        self.layers.train(on).requires_grad_(on)

    def pooled(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        win, mu, sd = x[:, :, :-2 * SIZE], x[:, 0, -2 * SIZE:-SIZE], x[:, 0, -SIZE:]
        e = torch.nan_to_num(self.model(F.interpolate(win, size=LENGTH, mode="linear", align_corners=True)))
        return (e - mu) / sd

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pooled(x)[:, :, None])


def trial_body(trials: pd.DataFrame, sessions: list[dict], win: dict[str, np.ndarray]) -> tuple[dict, np.ndarray]:
    """The body windows of the trials for the trainable encoders, and the trials that have a heart trace."""
    heart, has = heart_tune.trial_heart(trials, sessions)
    out = {m: np.zeros((len(trials), 1, win[m].shape[2] + 2 * SIZE), np.float32) for m in GENERAL}
    by_session = {s["session"]: s for s in sessions}
    for name, tr in trials.groupby("session", sort=False):
        idx = tr.index.to_numpy()
        for m in GENERAL:
            out[m][idx] = pack(win[m][idx], by_session[name]["general"]["stats"][m])
    return {"heart": heart, **out}, has


def dense_with(s: dict, step: int = heart_tune.STEP) -> dict:
    """heart_tune.dense_with with the respiration and the skin packed with the statistics of the session."""
    dense = heart_tune.dense_with(s, step)
    return {**dense, **{m: torch.from_numpy(pack(dense[m].numpy(), s["general"]["stats"][m])) for m in GENERAL}}


def trainer(layers: nn.ModuleList, general: nn.Module, lora: int = 0) -> Callable:
    """heart_tune.trainer with the respiration and the skin read by a `TunedGeneral` each. With `lora` (a rank),
    adapters of that rank are trained in the last layers instead of their weights."""
    def train(data: list[dict], epochs: int, rng: np.random.Generator) -> dict[str, nn.Module]:
        data = [d for d in data if len(d["brain"]) >= 4]
        enc = {m: Encoder(data[0][m].shape[1], 3, 1) if m == "brain" else TunedHeart(layers) if m == "heart"
               else TunedGeneral(general) for m in MODALITIES}
        body = [m for m in MODALITIES if m != "brain"]
        for m in body:
            enc[m].layers.requires_grad_(False)
        tuned = [p for m in body for p in (add_lora(enc[m].layers, LORA_TARGETS, lora, LORA_ALPHA) if lora
                                           else enc[m].layers.parameters())]
        enc = {m: e.to(DEVICE) for m, e in enc.items()}
        log_t = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32, device=DEVICE))
        small = [p for m, e in enc.items() for p in (e if m == "brain" else e.head).parameters()]
        opt = torch.optim.AdamW([{"params": [*small, log_t], "lr": 1e-3},
                                 {"params": tuned, "lr": LORA_LR if lora else LR}], weight_decay=1e-4)
        for epoch in range(epochs):
            tune = epoch >= int(epochs * HEAD_FIRST)
            for m in body:
                enc[m].layers.train(tune)
            for p in tuned:
                p.requires_grad_(tune)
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


def compare(base: dict[int, dict], changed: dict[int, dict], n_boot: int = 2000, seed: int = 0,
            name: str = "body_tuned") -> dict:
    from variants import compare as rule
    return rule(base, changed, name, n_boot, seed)


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base", required=True, help="folder of the seed files of the delivered alignment")
    p.add_argument("--with", dest="changed", required=True, help="folder of the seed files with the change")
    p.add_argument("--out", required=True)
    p.add_argument("--lora", action="store_true", help="the run with the adapters")
    a = p.parse_args(argv)
    from longer import load
    results = {"code_version": confirm.code_version(), "status": "complete", "exploratory": True,
               "settings": {"heart": "HuBERT-ECG base (Edoardo-BS/hubert-ecg-base, CC BY-NC 4.0)",
                            "respiration_and_skin": "Mantis-8M (paris-noah/Mantis-8M, Apache-2.0)",
                            "trained_layers": LAYERS, "head_first": HEAD_FIRST,
                            **({"lora_rank": LORA_RANK, "lora_alpha": LORA_ALPHA, "lr": LORA_LR,
                                "lora_targets": list(LORA_TARGETS)} if a.lora else {"lr": LR})},
               **compare(load(a.base), load(a.changed), name="body_lora" if a.lora else "body_tuned")}
    Path(a.out).write_text(json.dumps(confirm._json_safe(results), indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
