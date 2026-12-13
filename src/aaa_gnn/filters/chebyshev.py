"""Chebyshev polynomial spectral filter — the demo's polynomial baseline (§5).

r(lam) = sum_{k=0}^{K-1} theta_k * T_k(t),  t = 2*lam/lam_max - 1 in [-1, 1],

with learnable real coefficients theta. Shares the `response(lam)` interface
of `PoleResidueFilter` so it plugs into the same S3 spectral convolution.
"""

from __future__ import annotations

import torch
from torch import nn


class ChebFilter(nn.Module):
    """Chebyshev filter with `num_coeffs` learnable coefficients.

    Parameters
    ----------
    num_coeffs:
        Number K of Chebyshev coefficients theta_0..theta_{K-1} (demo: 10).
    lam_max:
        Right end of the spectral interval; lam is affinely mapped onto [-1, 1].
    dtype:
        Real dtype of the coefficients.
    """

    def __init__(
        self, num_coeffs: int = 10, lam_max: float = 2.0, dtype: torch.dtype = torch.float64
    ) -> None:
        super().__init__()
        if num_coeffs < 1:
            raise ValueError(f"num_coeffs must be >= 1, got {num_coeffs}")
        self.lam_max = float(lam_max)
        self.theta = nn.Parameter(0.1 * torch.randn(num_coeffs, dtype=dtype))

    def response(self, lam: torch.Tensor) -> torch.Tensor:
        """Pointwise response sum_k theta_k T_k(2*lam/lam_max - 1) via the recurrence."""
        t = 2.0 * lam / self.lam_max - 1.0
        t_prev = torch.ones_like(t)  # T_0
        out = self.theta[0] * t_prev
        if self.theta.numel() == 1:
            return out
        t_cur = t  # T_1
        out = out + self.theta[1] * t_cur
        for k in range(2, self.theta.numel()):
            t_prev, t_cur = t_cur, 2.0 * t * t_cur - t_prev
            out = out + self.theta[k] * t_cur
        return out
