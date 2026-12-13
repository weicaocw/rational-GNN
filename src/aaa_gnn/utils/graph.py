"""Graph utilities: random graphs, symmetric normalized Laplacian, full eigh.

The normalized Laplacian L = I - D^{-1/2} A D^{-1/2} of an undirected graph is
real symmetric with spectrum contained in [0, 2], which is the interval the
constructive pole constraint (F4) keeps poles away from.
"""

from __future__ import annotations

import numpy as np
import torch


def erdos_renyi_adjacency(n: int, p: float, seed: int = 0) -> np.ndarray:
    """Symmetric 0/1 adjacency matrix of a G(n, p) Erdos-Renyi graph (no self loops)."""
    rng = np.random.default_rng(seed)
    upper = np.triu(rng.random((n, n)) < p, k=1)
    return (upper | upper.T).astype(np.float64)


def random_regular_adjacency(
    n: int, degree: int, seed: int = 0, max_sweeps: int = 1000
) -> np.ndarray:
    """Adjacency matrix of a random simple `degree`-regular graph on `n` nodes.

    Uses the configuration (stub-pairing) model followed by repeated random
    edge swaps that remove self loops and parallel edges while preserving all
    node degrees. Raises RuntimeError if a simple graph is not reached within
    `max_sweeps` repair sweeps.
    """
    if (n * degree) % 2 != 0:
        raise ValueError(f"n*degree must be even, got n={n}, degree={degree}")
    if not 0 < degree < n:
        raise ValueError(f"need 0 < degree < n, got n={n}, degree={degree}")
    rng = np.random.default_rng(seed)
    m = n * degree // 2
    stubs = np.repeat(np.arange(n), degree)
    rng.shuffle(stubs)
    u, v = stubs[:m].copy(), stubs[m:].copy()
    for _ in range(max_sweeps):
        lo, hi = np.minimum(u, v), np.maximum(u, v)
        key = lo.astype(np.int64) * n + hi
        order = np.argsort(key, kind="stable")
        sorted_key = key[order]
        dup = np.zeros(m, dtype=bool)
        dup[order[1:]] = sorted_key[1:] == sorted_key[:-1]
        bad = dup | (u == v)
        if not bad.any():
            adj = np.zeros((n, n), dtype=np.float64)
            adj[u, v] = 1.0
            adj[v, u] = 1.0
            return adj
        # One scalar swap at a time keeps the stub multiset (hence degrees) intact.
        for i in np.flatnonzero(bad):
            j = int(rng.integers(m))
            v[i], v[j] = v[j], v[i]
    raise RuntimeError(
        f"random_regular_adjacency(n={n}, degree={degree}) did not reach a simple "
        f"graph within {max_sweeps} repair sweeps"
    )


def normalized_laplacian(adj: np.ndarray) -> np.ndarray:
    """Symmetric normalized Laplacian L = I - D^{-1/2} A D^{-1/2}, sigma(L) in [0, 2]."""
    deg = adj.sum(axis=1)
    dinv = np.zeros_like(deg)
    np.divide(1.0, np.sqrt(deg), out=dinv, where=deg > 0)
    lap = np.eye(adj.shape[0]) - dinv[:, None] * adj * dinv[None, :]
    return (lap + lap.T) / 2.0


def random_laplacian(
    n: int, p: float = 0.15, seed: int = 0, dtype: torch.dtype = torch.float64
) -> torch.Tensor:
    """Dense normalized Laplacian of a random Erdos-Renyi graph, as a torch tensor."""
    return torch.as_tensor(normalized_laplacian(erdos_renyi_adjacency(n, p, seed)), dtype=dtype)


def full_eigh(lap: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Full eigendecomposition (Lambda, U) of a real symmetric L, L = U diag(Lambda) U^T."""
    evals, evecs = torch.linalg.eigh(lap)
    return evals, evecs


def to_sparse_coo(lap: torch.Tensor) -> torch.Tensor:
    """Coalesced sparse COO copy of a dense matrix (the format S4/Krylov consumes)."""
    return lap.to_sparse().coalesce()
