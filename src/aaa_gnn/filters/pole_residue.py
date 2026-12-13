"""Learnable pole-residue rational spectral filter (formula groups F and S3).

The filter is the partial-fraction form (F1)

    r(lam) = c0 + sum_k 2*Re[rho_k / (lam - p_k)] + sum_j rho_j / (lam - p_j)

with K conjugate pole pairs and optional left-of-spectrum real poles. All
learnable leaves are real `nn.Parameter`s (F3); the poles are rebuilt at every
forward pass through the constructive map (F4), so the distance from every
pole to the spectral interval [0, lam_max] is >= eps for any parameter values
— stability is guaranteed by the parameterization, not by regularization.
"""

from __future__ import annotations

import torch
import torch.nn.functional as functional
from torch import nn

from aaa_gnn.init.aaa_init import PoleResidueInit


def softplus_inv(y: torch.Tensor) -> torch.Tensor:
    """Inverse of softplus on tensors: log(expm1(y)) for y > 0."""
    return torch.log(torch.expm1(y))


class PoleResidueFilter(nn.Module):
    """Pole-residue filter with constructive stability (F1)-(F4).

    Parameters
    ----------
    num_pairs, num_real:
        Number of conjugate pole pairs K and of real left-of-spectrum slots.
        Ignored (taken from `init`) when `init` is given.
    eps:
        Stability margin of (F4); must equal the eps used by `fit_target`.
    lam_max:
        Right end of the spectral interval [0, lam_max].
    init:
        Optional `PoleResidueInit` from `aaa_gnn.init.aaa_init.fit_target`.
        When omitted, leaves are randomly initialized (poles spread over the
        spectrum band with Im(p) in [0.2+eps, 1.2+eps], small random residues).
    dtype:
        Real dtype of all leaves (tests and demo use float64).
    """

    def __init__(
        self,
        num_pairs: int | None = None,
        num_real: int = 0,
        *,
        eps: float = 0.05,
        lam_max: float = 2.0,
        init: PoleResidueInit | None = None,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        self.eps = float(eps)
        self.lam_max = float(lam_max)

        if init is not None:
            c0 = torch.as_tensor(init.c0, dtype=dtype)
            a = torch.as_tensor(init.a, dtype=dtype)
            b = torch.as_tensor(init.b, dtype=dtype)
            rho_re = torch.as_tensor(init.rho_re, dtype=dtype)
            rho_im = torch.as_tensor(init.rho_im, dtype=dtype)
            a_real = torch.as_tensor(init.a_real, dtype=dtype)
            rho_real = torch.as_tensor(init.rho_real, dtype=dtype)
        else:
            if num_pairs is None:
                raise ValueError("either `init` or `num_pairs` must be given")
            c0 = torch.zeros((), dtype=dtype)
            a = torch.rand(num_pairs, dtype=dtype) * lam_max
            b = softplus_inv(0.2 + torch.rand(num_pairs, dtype=dtype))  # Im(p)-eps in [0.2, 1.2]
            rho_re = 0.1 * torch.randn(num_pairs, dtype=dtype)
            rho_im = 0.1 * torch.randn(num_pairs, dtype=dtype)
            a_real = softplus_inv(0.2 + torch.rand(num_real, dtype=dtype))
            rho_real = 0.1 * torch.randn(num_real, dtype=dtype)

        # (F3): every leaf is a real nn.Parameter; no complex parameters anywhere.
        self.c0 = nn.Parameter(c0)
        self.a = nn.Parameter(a)
        self.b = nn.Parameter(b)
        self.rho_re = nn.Parameter(rho_re)
        self.rho_im = nn.Parameter(rho_im)
        self.a_real = nn.Parameter(a_real)
        self.rho_real = nn.Parameter(rho_real)

    @property
    def num_pairs(self) -> int:
        return self.a.numel()

    @property
    def num_real(self) -> int:
        return self.a_real.numel()

    def beta(self) -> torch.Tensor:
        """Im(p_k) = eps + softplus(b_k) >= eps  (F4)."""
        return self.eps + functional.softplus(self.b)

    def poles(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Constructively constrained poles (F4).

        Returns
        -------
        (p, p_real):
            p: complex tensor (K,), upper-half-plane poles a + 1j*(eps+softplus(b));
            p_real: real tensor (num_real,), left-of-spectrum poles -eps-softplus(a_real).
        """
        p = torch.complex(self.a, self.beta())
        p_real = -(self.eps + functional.softplus(self.a_real))
        return p, p_real

    def response(self, lam: torch.Tensor) -> torch.Tensor:
        """Pointwise frequency response by the explicit all-real formula (S3).

        r(lam) = c0 + sum_k 2*[rho_re_k*(lam-a_k) - rho_im_k*beta_k] /
                 [(lam-a_k)^2 + beta_k^2] + sum_j rho_j/(lam - p_j);
        no complex tensors appear on this path.
        """
        beta = self.beta()
        delta = lam.unsqueeze(-1) - self.a  # (n, K)
        numer = self.rho_re * delta - self.rho_im * beta  # (S3) numerator
        denom = delta * delta + beta * beta
        out = self.c0 + 2.0 * (numer / denom).sum(-1)
        if self.num_real:
            p_real = -(self.eps + functional.softplus(self.a_real))  # (F4)
            out = out + (self.rho_real / (lam.unsqueeze(-1) - p_real)).sum(-1)
        return out
