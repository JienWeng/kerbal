"""RMSNorm and SubLN layers for Kerbal."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization computed in FP32."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: Tensor) -> Tensor:
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        y = x_f * inv_rms * self.weight.float()
        return y.to(x.dtype)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, eps={self.eps}"


class SubLN(RMSNorm):
    """Pre-quantization RMSNorm (BitNet b1.58 SubLN).

    Preserves exact zero elements (for example after ``ReLU^2`` gating) because
    scaling by ``inv_rms * weight`` maps ``0 -> 0`` with zero bias shift.
    """
