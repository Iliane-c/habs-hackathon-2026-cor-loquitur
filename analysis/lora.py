"""Low-rank adapters (LoRA, Hu et al. 2022, arXiv:2106.09685) for the linear layers of a frozen model."""
import math
from typing import Sequence

import torch
from torch import nn


class LoRALinear(nn.Module):
    """base(x) + scale * x A^T B^T, with base frozen; B starts at zero, so the layer starts as base."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.a = nn.Parameter(torch.empty(rank, base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.a.T @ self.b.T) * self.scale


def add_lora(root: nn.Module, targets: Sequence[str], rank: int, alpha: float) -> list[nn.Parameter]:
    """Replaces every nn.Linear of `root` whose name is, or ends with, one of `targets` by a LoRALinear;
    returns the parameters of the adapters."""
    found = [(name, m) for name, m in root.named_modules() if isinstance(m, nn.Linear)
             and any(name == t or name.endswith("." + t) for t in targets)]
    assert found, "no layer to adapt"
    params = []
    for name, m in found:
        parent, _, leaf = name.rpartition(".")
        layer = LoRALinear(m, rank, alpha)
        setattr(root.get_submodule(parent) if parent else root, leaf, layer)
        params += [layer.a, layer.b]
    return params
