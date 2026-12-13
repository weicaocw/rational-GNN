"""S3 forward path: pointwise spectral evaluation on a precomputed full eigh (§3.2).

Given (Lambda, U) with L = U diag(Lambda) U^T and any filter exposing the
all-real `response(lam)` interface, the convolution is

    (S3 application)  Y = U @ (r(Lambda)[:, None] * (U^T @ X)).

The whole path is real-valued and natively differentiable; no complex tensors
and no custom autograd Function appear here.
"""

from __future__ import annotations

import torch
from torch import nn


class SpectralConvS3(nn.Module):
    """Spectral convolution by pointwise response on the full spectrum (S3).

    Parameters
    ----------
    filter_module:
        Any nn.Module with a real `response(lam: (n,)) -> (n,)` method
        (`PoleResidueFilter`, `ChebFilter`, ...). Registered as a submodule, so
        several S3/S4 wrappers may share one set of leaves.
    evals, evecs:
        Precomputed full eigendecomposition (Lambda, U) of the graph operator;
        stored as non-learnable buffers.
    """

    def __init__(self, filter_module: nn.Module, evals: torch.Tensor, evecs: torch.Tensor) -> None:
        super().__init__()
        self.filter = filter_module
        self.register_buffer("evals", evals)
        self.register_buffer("evecs", evecs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Y = U @ (r(Lambda) ⊙ (U^T X)), all-real (S3)."""
        response = self.filter.response(self.evals)
        return self.evecs @ (response.unsqueeze(-1) * (self.evecs.transpose(0, 1) @ x))
