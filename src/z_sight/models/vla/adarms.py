"""Adaptive RMSNorm for the Z-sight action / vision experts.

Uses **Qwen** RMSNorm scaling (multiply by ``weight`` directly). We swap these modules into the expert stacks at build time so the
joint-attention loop (which drives q/k/v/o/mlp manually) gets time-conditioned norms
without patching transformers.

forward(x, cond) -> (out, gate):
  - cond is None  -> ``(weight * rmsnorm(x), None)``  (== stock Qwen2RMSNorm)
  - cond given    -> ``(weight * rmsnorm(x) * (1 + scale) + shift, gate)`` where
                     (scale, shift, gate) come from a LOW-RANK map of ``cond``.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn


class AdaRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, cond_dim: Optional[int] = None,
                 cond_rank: int = 64, centered: bool = False):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.cond_dim = cond_dim
        self.cond_rank = cond_rank
        # Scale convention of the SOURCE family: standard (Qwen2/Qwen3-VL) multiplies by
        # ``weight`` (ones-init); zero-centered (Gemma, Qwen3.5/Qwen3-Next) multiplies by
        # ``1 + weight`` (zeros-init). Copying a zero-centered weight into the standard
        # formula silently zeroes the whole stream — from_rmsnorm detects this.
        self.centered = centered
        self.weight = nn.Parameter(torch.zeros(dim) if centered else torch.ones(dim))
        if cond_dim is not None:
            if cond_rank <= 0:
                raise ValueError(f"cond_rank must be positive, got {cond_rank}")
            self.dense_down = nn.Linear(cond_dim, cond_rank, bias=False)
            self.dense_up = nn.Linear(cond_rank, dim * 3, bias=True)
            nn.init.trunc_normal_(self.dense_down.weight, std=cond_dim ** -0.5)
            # adaLN-zero lives on the up projection: identity norm + closed gate at init.
            nn.init.zeros_(self.dense_up.weight)
            nn.init.zeros_(self.dense_up.bias)
        else:
            self.dense_down = None
            self.dense_up = None

    @classmethod
    def from_rmsnorm(cls, src: nn.Module, cond_dim: int, cond_rank: int = 64) -> "AdaRMSNorm":
        """Copy ``src``'s scale + eps, detecting its scale convention functionally.

        rmsnorm(all-ones) == all-ones, so probing with ones yields ``weight``
        (standard) or ``1 + weight`` (zero-centered) — distinguishable for any
        weight value, trained or fresh.
        """
        eps = getattr(src, "variance_epsilon", getattr(src, "eps", 1e-6))
        dim = src.weight.shape[0]
        with torch.no_grad():
            w = src.weight.detach().float()
            probe = src(torch.ones(1, dim, dtype=src.weight.dtype, device=src.weight.device))
            centered = bool(
                torch.allclose(probe.float(), (1.0 + w)[None], atol=1e-4)
                and not torch.allclose(probe.float(), w[None], atol=1e-4)
            )
        norm = cls(dim, eps=eps, cond_dim=cond_dim, cond_rank=cond_rank, centered=centered)
        with torch.no_grad():
            norm.weight.copy_(src.weight.detach())
        return norm

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(-1, keepdim=True)
        return x.float() * torch.rsqrt(var + self.eps)

    def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None):
        dtype = x.dtype
        normed = self._norm(x)
        scale = (1.0 + self.weight.float()) if self.centered else self.weight.float()
        base = scale * normed
        if cond is None or self.dense_up is None:
            return base.to(dtype), None
        if cond.shape[-1] != self.cond_dim:
            raise ValueError(f"Expected cond dim {self.cond_dim}, got {cond.shape[-1]}")
        cond = cond.to(self.dense_down.weight.dtype)
        modulation = self.dense_up(self.dense_down(cond)).float()
        if x.dim() == 3:  # (B, S, D) -> broadcast (scale, shift, gate) over seq
            modulation = modulation.unsqueeze(1)
        scale, shift, gate = torch.chunk(modulation, 3, dim=-1)
        out = base * (1.0 + scale) + shift
        return out.to(dtype), gate.to(dtype)


def gated_residual(x: torch.Tensor, y: torch.Tensor, gate: Optional[torch.Tensor]) -> torch.Tensor:
    """``x + y`` (gate None) or ``x + y * gate`` (adaLN-zero gated residual)."""
    if gate is None:
        return x + y
    return x + y * gate
