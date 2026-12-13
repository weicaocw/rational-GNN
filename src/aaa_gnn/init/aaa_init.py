"""AAA fitting and barycentric -> partial-fraction conversion (formula group A).

`fit_target` fits a target spectral response on [0, lam_max] with
`scipy.interpolate.AAA`, converts the barycentric rational interpolant into
pole-residue (partial-fraction) form (F1), canonicalizes conjugate pole pairs,
and inverts the constructive parameterization (F4) to produce initial values
for the real leaf parameters (F3) of `PoleResidueFilter`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import AAA

#: Default AAA relative tolerance. The §3.3 anchors (m = 7 support points,
#: 3 conjugate pairs, AAA error 1.9e-13, min Im(pole) ~ 0.857 for the heat
#: kernel) reproduce exactly with scipy 1.15.x at this value; the nominally
#: tighter 1e-13 makes scipy 1.15.3 take one extra step (m = 8, and a spurious
#: far-field real pole that degrades the conversion error past 1e-6).
DEFAULT_RTOL = 2e-13

_PAIR_TOL_IM = 1e-8  # |Im p| below this -> classified as a real pole (§3.3 step 4)
_PAIR_MATCH_TOL = 1e-6  # conjugate partner must match this closely (§3.3 step 4)
_CLAMP_FLOOR = 1e-3  # smallest softplus argument we invert without clamping (§3.3 step 5)


def softplus_inv(y: np.ndarray | float) -> np.ndarray | float:
    """Inverse of softplus: softplus_inv(y) = log(expm1(y)) for y > 0 (§3.3 step 5)."""
    return np.log(np.expm1(y))


@dataclass
class PoleResidueInit:
    """Initial leaf values for `PoleResidueFilter`, in the (F3) parameterization.

    Attributes
    ----------
    c0:
        Constant term, c0 = sum(wj*fj) / sum(wj) = lim_{lam->inf} r(lam)  (A1).
    a, b:
        Per conjugate pair: pole = a + 1j*(eps + softplus(b))  (F4).
    rho_re, rho_im:
        Real/imaginary parts of the residue of each upper-half-plane pole (F1).
    a_real, rho_real:
        Left-of-spectrum real-pole slots: pole = -eps - softplus(a_real)  (F4).
    aaa_max_err:
        max |r(Z) - target(Z)| of the underlying AAA fit on the grid.
    """

    c0: float
    a: np.ndarray
    b: np.ndarray
    rho_re: np.ndarray
    rho_im: np.ndarray
    a_real: np.ndarray
    rho_real: np.ndarray
    aaa_max_err: float

    @property
    def num_pairs(self) -> int:
        return len(self.a)

    @property
    def num_real(self) -> int:
        return len(self.a_real)


def _canonicalize_conjugate_pairs(
    poles: np.ndarray, residues: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split poles into canonical conjugate pairs and real poles (§3.3 step 4).

    scipy's AAA does not guarantee exactly conjugate pole pairs for real data,
    so each upper-half-plane pole is matched to its nearest lower-half-plane
    candidate and the pair is averaged: p <- (p + conj(q))/2, rho <- (rho_p +
    conj(rho_q))/2. Raises ValueError with diagnostics if a pole has no
    conjugate partner within tolerance.

    Returns (pair_poles, pair_residues, real_poles, real_residues); pair_poles
    all lie in the open upper half plane, real arrays are float.
    """
    im = poles.imag
    real_mask = np.abs(im) < _PAIR_TOL_IM
    real_poles = poles[real_mask].real.astype(np.float64)
    real_residues = residues[real_mask].real.astype(np.float64)  # §3.3: take real part

    upper = list(np.flatnonzero(im >= _PAIR_TOL_IM))
    lower = list(np.flatnonzero(im <= -_PAIR_TOL_IM))
    if len(upper) != len(lower):
        raise ValueError(
            f"unpaired complex poles: {len(upper)} upper vs {len(lower)} lower "
            f"half-plane poles; poles = {poles}"
        )

    pair_poles, pair_residues = [], []
    for i in upper:
        p = poles[i]
        dists = np.abs(poles[lower] - np.conj(p))
        jpos = int(np.argmin(dists))
        if dists[jpos] >= _PAIR_MATCH_TOL:
            raise ValueError(
                f"pole {p} has no conjugate partner within {_PAIR_MATCH_TOL:g}: "
                f"nearest candidate {poles[lower[jpos]]} at distance {dists[jpos]:.3e}; "
                f"all poles = {poles}"
            )
        j = lower.pop(jpos)
        pair_poles.append((p + np.conj(poles[j])) / 2.0)
        pair_residues.append((residues[i] + np.conj(residues[j])) / 2.0)

    pair_poles = np.asarray(pair_poles, dtype=np.complex128)
    pair_residues = np.asarray(pair_residues, dtype=np.complex128)
    if len(pair_poles) > 0:  # deterministic ordering
        order = np.lexsort((pair_poles.imag, pair_poles.real))
        pair_poles, pair_residues = pair_poles[order], pair_residues[order]
    if len(real_poles) > 0:
        order = np.argsort(real_poles)
        real_poles, real_residues = real_poles[order], real_residues[order]
    return pair_poles, pair_residues, real_poles, real_residues


def fit_target(
    target_fn,
    lam_max: float = 2.0,
    n_grid: int = 2000,
    rtol: float = DEFAULT_RTOL,
    eps: float = 0.05,
    max_pairs: int | None = None,
) -> PoleResidueInit:
    """Fit `target_fn` on [0, lam_max] with AAA and return filter leaf initials.

    Steps (§3.3): AAA fit on a uniform grid; extract support points/values,
    weights, poles and residues; c0 by (A1); canonicalize conjugate pairs;
    invert the constructive map (F4) to leaf initial values, warning whenever
    a pole violates the eps-margin and must be clamped.

    Parameters
    ----------
    target_fn:
        Vectorized real function of the spectral variable lam.
    lam_max, n_grid, rtol:
        Fitting grid [0, lam_max] with n_grid points; AAA relative tolerance.
    eps:
        Stability margin of (F4); must match the filter's eps.
    max_pairs:
        If given, re-fit with fewer AAA terms until at most this many
        conjugate pairs result.
    """
    grid = np.linspace(0.0, lam_max, n_grid)
    fvals = np.asarray(target_fn(grid), dtype=np.float64)

    max_terms = None
    while True:
        if max_terms is None:
            r = AAA(grid, fvals, rtol=rtol)
        else:
            r = AAA(grid, fvals, rtol=rtol, max_terms=max_terms)
        poles, residues = r.poles(), r.residues()
        pair_p, pair_rho, real_p, real_rho = _canonicalize_conjugate_pairs(poles, residues)
        if max_pairs is None or len(pair_p) <= max_pairs:
            break
        max_terms = len(r.support_points) - 1
        if max_terms < 2:
            raise RuntimeError(
                f"could not reduce AAA fit below {max_pairs} conjugate pairs"
            )

    weights, support_values = r.weights, r.support_values
    wsum = np.sum(weights)
    if np.abs(wsum) < 1e-12 * np.sum(np.abs(weights)):
        raise ValueError(
            "sum of AAA weights is (numerically) zero: the interpolant is degree-"
            "deficient and c0 = sum(wj*fj)/sum(wj) (A1) is undefined"
        )
    c0 = float(np.real(np.sum(weights * support_values) / wsum))  # (A1)
    aaa_max_err = float(np.max(np.abs(r(grid) - fvals)))

    # invert p = a + 1j*(eps + softplus(b))  (F4) -> a, b  (§3.3 step 5)
    a = pair_p.real.astype(np.float64)
    margin = pair_p.imag - eps
    if np.any(margin < _CLAMP_FLOOR):
        warnings.warn(
            f"{int(np.sum(margin < _CLAMP_FLOOR))} pole(s) have Im(p) within {_CLAMP_FLOOR:g} "
            f"of the eps={eps:g} stability margin (min Im = {pair_p.imag.min():.3e}); "
            "clamping their softplus argument — the initialization will not reproduce "
            "the AAA fit exactly there.",
            stacklevel=2,
        )
    b = softplus_inv(np.maximum(margin, _CLAMP_FLOOR))

    # invert p_real = -eps - softplus(a_real)  (F4, left-of-spectrum slot)
    shift = -real_p - eps
    if np.any(shift < _CLAMP_FLOOR):
        warnings.warn(
            f"{int(np.sum(shift < _CLAMP_FLOOR))} real pole(s) lie right of -eps-"
            f"{_CLAMP_FLOOR:g} (poles = {real_p}); clamping to the left-of-spectrum "
            "slot — the initialization will not reproduce the AAA fit exactly there.",
            stacklevel=2,
        )
    a_real = softplus_inv(np.maximum(shift, _CLAMP_FLOOR))

    return PoleResidueInit(
        c0=c0,
        a=a,
        b=np.asarray(b, dtype=np.float64),
        rho_re=pair_rho.real.astype(np.float64),
        rho_im=pair_rho.imag.astype(np.float64),
        a_real=np.asarray(a_real, dtype=np.float64),
        rho_real=real_rho,
        aaa_max_err=aaa_max_err,
    )
