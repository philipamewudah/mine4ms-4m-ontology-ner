"""Multi-adapter LoRA linear layer: one frozen base weight, one low-rank adapter per M."""
from __future__ import annotations

import math

import torch
from torch import nn


class MultiLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, names: list[str], r: int = 8, alpha: float = 16, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scale = alpha / r
        self.dropout = nn.Dropout(dropout)
        self.lora_A = nn.ParameterDict()
        self.lora_B = nn.ParameterDict()
        for n in names:
            a = nn.Parameter(torch.empty(r, base.in_features))
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            self.lora_A[n] = a
            self.lora_B[n] = nn.Parameter(torch.zeros(base.out_features, r))   # starts as identity update
        self.active: str | None = None

    @property
    def weight(self):          # some HF code paths read .weight / .bias directly
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.active is not None:
            a, b = self.lora_A[self.active], self.lora_B[self.active]
            out = out + (self.dropout(x) @ a.t() @ b.t()) * self.scale
        return out


def set_active_adapter(module: nn.Module, name: str | None) -> None:
    for m in module.modules():
        if isinstance(m, MultiLoRALinear):
            m.active = name
