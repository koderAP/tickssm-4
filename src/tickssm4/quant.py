"""Symmetric per-channel INT8 Straight-Through Estimator (STE) QAT linear layer."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def fake_quant_int8_per_channel(w: torch.Tensor) -> torch.Tensor:
    """Symmetric per-output-channel INT8 fake quantization with STE gradient."""
    scale = w.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
    q = torch.clamp(torch.round(w / scale), -127.0, 127.0) * scale
    return w + (q - w).detach()


class QATLinear(nn.Linear):
    """Drop-in nn.Linear with toggleable symmetric per-channel INT8 STE QAT."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.qat_enabled: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = fake_quant_int8_per_channel(self.weight) if self.qat_enabled else self.weight
        return F.linear(x, w, self.bias)


def set_qat_mode(module: nn.Module, enabled: bool) -> int:
    """Enable or disable STE INT8 QAT across all QATLinear layers in a module."""
    count = 0
    for m in module.modules():
        if isinstance(m, QATLinear):
            m.qat_enabled = enabled
            count += 1
    return count
