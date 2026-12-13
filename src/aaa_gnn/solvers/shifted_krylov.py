"""Shared-Arnoldi multi-shift linear solver (formula group K), pure torch.

A single Arnoldi basis is built per right-hand-side column (the Krylov
subspace is shift-invariant), then every shift is solved by a small complex
least-squares problem:

    (K1)  (L - p I) V_k = V_{k+1} (H~_k - p E),   E = [I_k; 0]
    (K2)  y_p = argmin || beta e1 - (H~_k - p E) y ||_2,   x_p = V_k y_p

The caller passes only upper-half-plane and/or real poles; solutions for the
conjugate shifts are free via conj((L - p I)^{-1} X) = (L - conj(p) I)^{-1} X
for real L and X, which the 2*Re[...] combinations in (F2)/(G7) exploit
implicitly (no conjugate solve is ever needed explicitly).

TODO(W1+): no restart is implemented on purpose — restarted shifted GMRES
needs Frommer (2003)-style collinearity corrections, out of W0 scope (§3.4).
"""

from __future__ import annotations

import warnings

import torch

_BREAKDOWN_REL = 1e-13  # h_{j+1,j} below this (relative to ||column||) -> invariant subspace


def _small_lstsq(
    h_mat: torch.Tensor, k: int, poles: torch.Tensor, beta: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve the (K2) least-squares problems for all (shift, column) pairs.

    h_mat: (d, m+1, m) real Hessenberg stack; uses the leading (k+1, k) block.
    Returns (y, res): y (K, d, k) complex solutions, res (K, d) residual norms
    ||beta e1 - (H~ - pE) y||.
    """
    cdtype = torch.complex128 if h_mat.dtype == torch.float64 else torch.complex64
    num_shifts, d = poles.numel(), h_mat.shape[0]
    t_mat = h_mat[:, : k + 1, :k].to(cdtype).unsqueeze(0).repeat(num_shifts, 1, 1, 1)
    diag = torch.arange(k, device=h_mat.device)
    t_mat[:, :, diag, diag] -= poles.view(num_shifts, 1, 1)  # H~ - p E  (K1)
    rhs = torch.zeros(num_shifts, d, k + 1, 1, dtype=cdtype, device=h_mat.device)
    rhs[:, :, 0, 0] = beta.to(cdtype)
    y = torch.linalg.lstsq(t_mat, rhs).solution[..., 0]  # (K2)
    res = (rhs[..., 0] - torch.einsum("sdij,sdj->sdi", t_mat, y)).norm(dim=-1)
    return y, res


def shifted_solve_family(
    L_sparse: torch.Tensor,
    X: torch.Tensor,
    poles: torch.Tensor,
    max_iter: int = 120,
    tol: float = 1e-10,
    return_stats: bool = False,
) -> torch.Tensor:
    """Solve (L - p_k I) S_k = X for all shifts p_k with one shared Arnoldi basis.

    Parameters
    ----------
    L_sparse:
        Real symmetric (N, N) matrix, sparse COO (a dense tensor also works).
    X:
        Real (N, d) block of right-hand sides; each column gets its own basis.
    poles:
        Complex (K,) shifts, upper-half-plane and/or real away from sigma(L).
    max_iter, tol:
        Krylov dimension cap (additionally capped at N) and relative residual
        tolerance; convergence of all (shift, column) systems is checked every
        10 steps (§3.4).
    return_stats:
        If True, additionally return {"iterations", "converged",
        "max_rel_residual"} — the R3 condition-number dashboard (03 §5.3).

    Returns
    -------
    S: complex (K, N, d) with S[k] = (L - p_k I)^{-1} X; or (S, stats) when
    `return_stats` is True.
    """
    if X.dim() != 2:
        raise ValueError(f"X must be (N, d), got shape {tuple(X.shape)}")
    n, d = X.shape
    poles = poles.reshape(-1).to(device=X.device)
    rdtype = X.dtype
    cdtype = torch.complex128 if rdtype == torch.float64 else torch.complex64
    m_max = min(max_iter, n)

    beta = X.norm(dim=0)  # (d,)
    basis = torch.zeros(d, n, m_max + 1, dtype=rdtype, device=X.device)
    hess = torch.zeros(d, m_max + 1, m_max, dtype=rdtype, device=X.device)
    safe_beta = torch.where(beta > 0, beta, torch.ones_like(beta))
    basis[:, :, 0] = (X / safe_beta).transpose(0, 1)  # zero columns stay zero

    matmul = torch.sparse.mm if L_sparse.is_sparse else torch.mm
    k_used, y_sol, converged = 0, None, False
    for j in range(m_max):
        w = matmul(L_sparse, basis[:, :, j].transpose(0, 1).contiguous()).transpose(0, 1)
        prev = basis[:, :, : j + 1]  # (d, N, j+1)
        for _ in range(2):  # two MGS passes keep V orthonormal to machine precision
            proj = torch.einsum("dnk,dn->dk", prev, w)
            w = w - torch.einsum("dnk,dk->dn", prev, proj)
            hess[:, : j + 1, j] += proj
        h_next = w.norm(dim=1)  # (d,)
        hess[:, j + 1, j] = h_next
        alive = h_next > _BREAKDOWN_REL * safe_beta  # invariant subspace -> stop growing
        safe_h = torch.where(alive, h_next, torch.ones_like(h_next))
        basis[:, :, j + 1] = torch.where(alive.unsqueeze(1), w / safe_h.unsqueeze(1), 0.0)

        k_used = j + 1
        if (k_used % 10 == 0) or (k_used == m_max) or (not bool(alive.all())):
            y_sol, res = _small_lstsq(hess, k_used, poles.to(cdtype), beta)
            if bool((res <= tol * beta.unsqueeze(0)).all()):
                converged = True
                break
            if not bool(alive.any()):  # all columns hit an invariant subspace
                break

    if y_sol is None:  # defensive: the final loop iteration always runs a check
        y_sol, res = _small_lstsq(hess, k_used, poles.to(cdtype), beta)
        converged = bool((res <= tol * beta.unsqueeze(0)).all())
    max_rel = float((res / safe_beta.unsqueeze(0)).max()) if res.numel() else 0.0
    if not converged:
        warnings.warn(
            f"shifted_solve_family: not converged after {k_used} iterations "
            f"(max rel residual {max_rel:.3e} > tol {tol:g})",
            stacklevel=2,
        )

    solutions = torch.einsum("dnj,sdj->snd", basis[:, :, :k_used].to(cdtype), y_sol)
    if return_stats:
        return solutions, {
            "iterations": k_used,
            "converged": converged,
            "max_rel_residual": max_rel,
        }
    return solutions


def dense_solve_family(L_dense: torch.Tensor, X: torch.Tensor, poles: torch.Tensor) -> torch.Tensor:
    """Direct reference solver: S[k] = (L - p_k I)^{-1} X via `torch.linalg.solve`.

    Test reference and small-graph fallback for `shifted_solve_family` (§3.4).
    """
    n = L_dense.shape[0]
    cdtype = torch.complex128 if X.dtype == torch.float64 else torch.complex64
    poles = poles.reshape(-1).to(device=L_dense.device, dtype=cdtype)
    eye = torch.eye(n, dtype=cdtype, device=L_dense.device)
    systems = L_dense.to(cdtype).unsqueeze(0) - poles.view(-1, 1, 1) * eye
    rhs = X.to(cdtype).unsqueeze(0).expand(poles.numel(), n, X.shape[1])
    return torch.linalg.solve(systems, rhs)
