"""S4 forward path: shifted resolvent solves with a custom adjoint (§3.5).

`PoleResidueApply` implements the operator form (F2), including the real
left-of-spectrum pole slots whose formulas degenerate per §3.5 item 8
(same pattern, no imaginary parts):

    Y = c0 X + sum_k 2 Re[rho_k (L - p_k I)^{-1} X] + sum_j rho_j (L - p_j I)^{-1} X,

    p_k = a_k + 1j*(eps + softplus(b_k)),   p_j = -eps - softplus(a_real_j)   (F4).

The forward is solved by the shared-Arnoldi multi-shift solver (§3.4) — one
call covers all complex *and* real shifts, since the Krylov basis is
shift-invariant — and the backward is given exactly by formula group G
(pair formulas validated against central differences to <= 3e-9; real-slot
degenerate forms covered by gradcheck).

Exact-real reductions on this path (extending the two documented in §3.6):
the resolvent of real symmetric L at a real shift outside sigma(L) applied to
a real block is analytically real, so `.real` on the real-slot solutions only
strips roundoff (documented exception #3).
"""

from __future__ import annotations

import torch
import torch.nn.functional as functional
from torch import nn
from torch.autograd.function import once_differentiable

from aaa_gnn.filters.pole_residue import PoleResidueFilter
from aaa_gnn.solvers.shifted_krylov import shifted_solve_family


class PoleResidueApply(torch.autograd.Function):
    """(F2/F4) forward via resolvent solves, formula-group-G backward.

    Inputs: (X, L_sparse, a, b, rho_re, rho_im, a_real, rho_real, c0, eps);
    all leaves real (F3), eps a python float, L gets no gradient. The W0 task
    sheet locked an 8-argument pairs-only signature; per its own §3.5 item 8
    the real-pole slots were completed in W1 by appending (a_real, rho_real)
    — see internal note for the deviation ledger.

    Krylov accuracy is controlled by the class attributes `max_iter`/`tol`
    (see `configure_solver`); tests use tol=1e-12, max_iter=N so solver error
    never pollutes gradient checks. After every forward/backward the solver
    statistics are stored in `PoleResidueApply.last_stats` ("forward"/
    "backward" -> {iterations, converged, max_rel_residual}) — the R3 risk
    dashboard (03 §5.3).

    TODO(W1): per-instance solver-option and stats plumbing instead of class
    attributes.
    """

    max_iter: int = 120
    tol: float = 1e-10
    last_stats: dict = {}

    @classmethod
    def configure_solver(cls, max_iter: int | None = None, tol: float | None = None) -> None:
        """Set the Krylov options used by every subsequent forward/backward."""
        if max_iter is not None:
            cls.max_iter = int(max_iter)
        if tol is not None:
            cls.tol = float(tol)

    @staticmethod
    def _poles(a, b, a_real, eps):
        """All shifts (upper-half-plane pairs then real slots) per (F4)."""
        pairs = torch.complex(a, eps + functional.softplus(b))
        real = -(eps + functional.softplus(a_real))
        return torch.cat([pairs, real.to(pairs.dtype)])

    @staticmethod
    def forward(ctx, X, L_sparse, a, b, rho_re, rho_im, a_real, rho_real, c0, eps):
        poles = PoleResidueApply._poles(a, b, a_real, eps)
        solutions, stats = shifted_solve_family(
            L_sparse, X, poles,
            max_iter=PoleResidueApply.max_iter, tol=PoleResidueApply.tol, return_stats=True,
        )
        PoleResidueApply.last_stats["forward"] = stats
        num_pairs = a.numel()
        s_pairs, s_real = solutions[:num_pairs], solutions[num_pairs:]

        rho = torch.complex(rho_re, rho_im)
        y = c0 * X + (2.0 * (rho.view(-1, 1, 1) * s_pairs).real).sum(0)  # (F2)
        if a_real.numel():
            # real-slot contribution; solution analytically real (exception #3)
            y = y + (rho_real.view(-1, 1, 1) * s_real.real).sum(0)

        ctx.save_for_backward(X, a, b, rho_re, rho_im, a_real, rho_real, c0)
        ctx.s_pairs = s_pairs
        ctx.s_real = s_real
        ctx.L_sparse = L_sparse
        ctx.eps = eps
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        X, a, b, rho_re, rho_im, a_real, rho_real, c0 = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        rho = torch.complex(rho_re, rho_im)

        # adjoint family, same shifts as the forward solve (L symmetric)
        poles = PoleResidueApply._poles(a, b, a_real, ctx.eps)
        adjoints, stats = shifted_solve_family(
            ctx.L_sparse, grad_out, poles,
            max_iter=PoleResidueApply.max_iter, tol=PoleResidueApply.tol, return_stats=True,
        )
        PoleResidueApply.last_stats["backward"] = stats
        num_pairs = a.numel()
        adj_pairs, adj_real = adjoints[:num_pairs], adjoints[num_pairs:]

        inner = (adj_pairs * ctx.s_pairs).sum(dim=(1, 2))  # (G1) bilinear, NO conjugation
        grad_c0 = (grad_out * X).sum()  # (G2)
        grad_rho_re = 2.0 * torch.einsum("nd,knd->k", grad_out, ctx.s_pairs.real)  # (G3)
        grad_rho_im = -2.0 * torch.einsum("nd,knd->k", grad_out, ctx.s_pairs.imag)  # (G4)
        grad_a = 2.0 * (rho * inner).real  # (G5)
        grad_b = -2.0 * (rho * inner).imag * torch.sigmoid(b)  # (G6) softplus chain factor
        grad_x = c0 * grad_out + (2.0 * (rho.view(-1, 1, 1) * adj_pairs).real).sum(0)  # (G7)

        if a_real.numel():
            # real-slot degenerate formulas (§3.5 item 8): same pattern, no
            # imaginary parts, no conjugate-pair folding (factor 2 / Re absent)
            s_r, a_r = ctx.s_real.real, adj_real.real
            inner_r = (a_r * s_r).sum(dim=(1, 2))  # (G1) degenerate
            grad_rho_real = torch.einsum("nd,knd->k", grad_out, s_r)  # (G3) degenerate
            # p_j = -eps - softplus(a_real_j) => dp/da_real = -sigmoid(a_real)  (F4)
            grad_a_real = -(rho_real * inner_r) * torch.sigmoid(a_real)  # (G5/G6) degenerate
            grad_x = grad_x + (rho_real.view(-1, 1, 1) * a_r).sum(0)  # (G7) degenerate
        else:
            grad_rho_real = torch.zeros_like(rho_real)
            grad_a_real = torch.zeros_like(a_real)

        return (
            grad_x, None, grad_a, grad_b, grad_rho_re, grad_rho_im,
            grad_a_real, grad_rho_real, grad_c0, None,
        )


class PoleResidueConvS4(nn.Module):
    """Module wrapper around `PoleResidueApply` sharing `PoleResidueFilter` leaves.

    Holds the same leaf-parameter semantics as the S3 path (one filter module
    may drive both); supports conjugate pairs and real left-of-spectrum slots.
    """

    def __init__(
        self,
        filter_module: PoleResidueFilter,
        L_sparse: torch.Tensor,
        *,
        max_iter: int = 120,
        tol: float = 1e-10,
    ) -> None:
        super().__init__()
        self.filter = filter_module
        self.L_sparse = L_sparse
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    @property
    def last_solver_stats(self) -> dict:
        """Krylov statistics of the most recent forward/backward (R3 dashboard)."""
        return PoleResidueApply.last_stats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(F2) via resolvent solves; output is real by construction."""
        # TODO(W1): per-call option plumbing instead of class-level configure.
        PoleResidueApply.configure_solver(max_iter=self.max_iter, tol=self.tol)
        filt = self.filter
        return PoleResidueApply.apply(
            x, self.L_sparse, filt.a, filt.b, filt.rho_re, filt.rho_im,
            filt.a_real, filt.rho_real, filt.c0, filt.eps,
        )
