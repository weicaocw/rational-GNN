"""AAA-initialized learnable rational spectral filters for GNNs (W0 prototype)."""

from aaa_gnn.filters.chebyshev import ChebFilter
from aaa_gnn.filters.pole_residue import PoleResidueFilter
from aaa_gnn.init.aaa_init import PoleResidueInit, fit_target
from aaa_gnn.models.s3_spectral import SpectralConvS3
from aaa_gnn.models.s4_resolvent import PoleResidueApply, PoleResidueConvS4
from aaa_gnn.solvers.shifted_krylov import dense_solve_family, shifted_solve_family
from aaa_gnn.utils.graph import (
    erdos_renyi_adjacency,
    full_eigh,
    normalized_laplacian,
    random_laplacian,
    random_regular_adjacency,
    to_sparse_coo,
)
from aaa_gnn.utils.seed import set_seed

__all__ = [
    "ChebFilter",
    "PoleResidueApply",
    "PoleResidueConvS4",
    "PoleResidueFilter",
    "PoleResidueInit",
    "SpectralConvS3",
    "dense_solve_family",
    "erdos_renyi_adjacency",
    "fit_target",
    "full_eigh",
    "normalized_laplacian",
    "random_laplacian",
    "random_regular_adjacency",
    "set_seed",
    "shifted_solve_family",
    "to_sparse_coo",
]
