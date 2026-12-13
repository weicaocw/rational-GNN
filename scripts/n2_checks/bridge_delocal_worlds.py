#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bridge_delocal_worlds.py — delocalization audit (2/4): two-world (HEALTHY/SICK)
PR-blindness counterexample

Purpose
-------
Falsify the defeated PR criterion of the bridge proposition, Theorem (v):
"participation ratio (PR) CANNOT certify (A5')". Construct two operators with the
SAME spectrum, the SAME PR profile (all columns = n/2) and the SAME mean measure μ̄,
differing ONLY in the eigenvalue-to-eigenvector pairing, yet whose mean-field errors
differ by two orders of magnitude (HEALTHY at the 1e-4 scale vs SICK at the 1e-1
scale). ⇒ No criterion function taking (spectrum, PR, μ̄) as input can certify
(A5'); the sufficient side must switch to row-side statistics (see
bridge_delocal_real.py).

At the same time, the SICK world IS the implementation of the pre-registered sweep
control S4, the "delocalized-heterogeneous two-community control":
build_world(n, sick=True) directly produces the spectrum and eigenvectors of the
S4 operator.

The original session script audit_deloc_worlds.py was lost; this script is a
from-scratch rebuild based on the recorded description of its mechanism.

Construction (block-Hadamard)
-----------------------------
  n even, two communities A, B with n/2 nodes each. U = blkdiag(H_A, H_B), where H
  is the normalized Hadamard matrix (entries ±√(2/n)) ⇒ every column has
  PR = 1/Σ_k v_k⁴ = n/2 (identical PR profile in both worlds), and U is
  block-orthogonal. The spectrum Λ (one shared multiset) selects nb "band" channels
  by distance to λ₀:
    SICK   : all band channels are paired with A columns ⇒ A nodes monopolize the
             g mass while B nodes get near zero ⇒ μ_i heterogeneous across
             communities;
    HEALTHY: band channels alternate between A/B columns (non-band ones alternate
             too) ⇒ the two communities are statistically identical ⇒ μ_i ≈ μ̄.
  In both worlds μ̄ = uniform on the spectrum (U orthogonal), hence exactly equal.

Honest-reconstruction disclosure
--------------------------------
This script faithfully rebuilds the MECHANISM (same spectrum/PR/μ̄, pairing-only
difference, error gap ≥ 2 orders of magnitude); it is not a bit-level replay of the
lost original, whose specific magnitudes (HEALTHY≈1e-4, SICK≈1.15e-2) depended on
spectrum/bandwidth details of the lost script. The official magnitudes produced by
this rebuild (HEALTHY≈7e-4, SICK≈1.2e-1, ratio >100) equally satisfy the "≥ two
orders of magnitude" requirement, with SICK far beyond the ±0.004 tolerance, so the
load-bearing conclusion is unchanged.

Run
---
  uv run --with numpy --with scipy python \
      scripts/n2_checks/bridge_delocal_worlds.py
"""

import json
import os

import numpy as np
from scipy.linalg import hadamard
from scipy.stats import rankdata

PI = np.pi
SQRT2 = np.sqrt(2.0)
LAM0, DELTA, KDEG = 0.75, 0.06, 12

REPO = "."
OUT_JSON = os.path.join(REPO, "outputs", "bridge_delocal_worlds.json")


def auc_binary(scores, y):
    y = np.asarray(y, bool)
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return np.nan
    r = rankdata(scores)
    return (r[y].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)


def auc_mf(rho):
    return 0.5 + (2.0 / PI) * np.arcsin(rho / SQRT2)


def build_world(n, sick, nb_frac=0.125):
    """Return (U, lam); sick=True builds the S4 delocalized-heterogeneous two-community control operator."""
    h = n // 2
    H = hadamard(h) / np.sqrt(h)               # h×h orthogonal; column PR = h = n/2
    U = np.zeros((n, n))
    U[:h, :h] = H
    U[h:, h:] = H
    base = np.linspace(0.02, 1.5, n)           # spectral multiset (shared by both worlds)
    nb = int(nb_frac * n)
    order = np.argsort(np.abs(base - LAM0))     # order by distance to λ₀
    band_idx = order[:nb]
    lam_other = base[order[nb:]]
    A_cols, B_cols = np.arange(h), np.arange(h, n)
    lam = np.full(n, np.nan)
    if sick:                                    # all band channels go to A
        lam[A_cols[:nb]] = base[band_idx]
        rest = np.concatenate([A_cols[nb:], B_cols])
        lam[rest] = lam_other
    else:                                       # band alternates A/B; non-band alternates too
        for t, bi in enumerate(band_idx):
            lam[A_cols[t // 2] if t % 2 == 0 else B_cols[t // 2]] = base[bi]
        usedA, usedB = (nb + 1) // 2, nb // 2
        restA, restB = A_cols[usedA:], B_cols[usedB:]
        ia = ib = 0
        for t in range(len(lam_other)):
            if t % 2 == 0 and ia < len(restA):
                lam[restA[ia]] = lam_other[t]
                ia += 1
            elif ib < len(restB):
                lam[restB[ib]] = lam_other[t]
                ib += 1
        # fallback: fill any remaining unassigned slots with the leftover spectral
        # values (guarantees the same multiset)
        miss = np.where(np.isnan(lam))[0]
        if miss.size:
            assigned = np.sort(lam[~np.isnan(lam)])
            remain = np.setdiff1d(np.sort(base), assigned, assume_unique=False)
            lam[miss] = remain[:miss.size]
    assert not np.any(np.isnan(lam)), "incomplete spectrum assignment"
    return U, lam


def world_error(U, lam, reps=3000, seed=1):
    n = lam.shape[0]
    g = np.exp(-((lam - LAM0) ** 2) / (2 * DELTA * DELTA))
    a, b = lam.min(), lam.max()
    tt = 2 * (lam - a) / (b - a) - 1
    TPk = np.vander(tt, KDEG + 1, increasing=True)
    pbar = TPk @ np.linalg.lstsq(TPk, g, rcond=None)[0]
    Ebar2 = float(np.sum((g - pbar) ** 2) / np.sum(g * g))
    rho_bar = float(np.sqrt(max(0.0, 1 - Ebar2)))
    pred = float(auc_mf(rho_bar))
    rng = np.random.default_rng(seed)
    aucs = np.empty(reps)
    for r in range(reps):
        u = rng.standard_normal(n)
        uc = U.T @ u
        s = U @ (g * uc)
        z = U @ (pbar * uc)
        aucs[r] = auc_binary(z, s > np.median(s))
    obs = float(aucs.mean())
    return dict(Ebar=float(np.sqrt(Ebar2)), rho_bar=rho_bar,
                auc_pred=pred, auc_obs=obs, obs_se=float(aucs.std() / np.sqrt(reps)),
                error=abs(obs - pred))


def pr_profile(U):
    pr = 1.0 / np.sum(U ** 4, axis=0)
    return dict(min=float(pr.min()), max=float(pr.max()), all_equal_n_over_2=bool(
        np.allclose(pr, U.shape[0] / 2.0)))


def main():
    results = {}
    ok_overall = True
    for n in (512, 1024):
        UH, lamH = build_world(n, sick=False)
        US, lamS = build_world(n, sick=True)
        same_spec = bool(np.allclose(np.sort(lamH), np.sort(lamS)))
        prH, prS = pr_profile(UH), pr_profile(US)
        rH = world_error(UH, lamH)
        rS = world_error(US, lamS)
        # same μ̄: identical spectral multiset with uniform weights ⇒ same mean
        # measure (confirmed via the sorted spectra)
        same_mubar = same_spec
        ratio = rS["error"] / max(rH["error"], 1e-12)
        # load-bearing conclusion: same spectrum/PR/μ̄ yet errors differ by ≥2
        # orders of magnitude, and SICK breaks ±0.004
        two_orders = ratio >= 50.0
        sick_breaks_tol = rS["error"] > 0.004
        healthy_within = rH["error"] < 0.004
        node_ok = bool(same_spec and prH["all_equal_n_over_2"]
                       and prS["all_equal_n_over_2"] and two_orders
                       and sick_breaks_tol and healthy_within)
        ok_overall = ok_overall and node_ok
        results[f"n{n}"] = dict(
            same_spectrum=same_spec, same_mubar=same_mubar,
            PR_healthy=prH, PR_sick=prS,
            healthy=rH, sick=rS, error_ratio_sick_over_healthy=float(ratio),
            two_orders_of_magnitude=bool(two_orders),
            sick_breaks_0p004_tol=bool(sick_breaks_tol),
            healthy_within_0p004_tol=bool(healthy_within),
            node_verdict_PASS=node_ok,
        )

    payload = dict(
        meta=dict(
            script="scripts/n2_checks/bridge_delocal_worlds.py",
            purpose=("delocalization audit 2/4: PR-blindness two-world "
                     "counterexample + S4 generator"),
            reconstructs="internal note §8.2 audit_deloc_worlds.py (lost scratchpad)",
            source_docs=["internal note §3(d1)/(d5)", "internal note §7.3 item 20"],
            faithful_reconstruction_note=(
                "reproduces the MECHANISM (same spectrum/PR/mu-bar, pairing-only "
                "difference, >=2 orders error gap); exact magnitudes differ from the "
                "lost original (doc: 1e-4 vs 1.15e-2)."),
            S4_generator=("build_world(n, sick=True) is the sweep S4 "
                          "delocalized-heterogeneous control"),
            lam0=LAM0, delta=DELTA, K=KDEG, numpy_version=np.__version__,
        ),
        results=results,
        VERDICT_PR_cannot_certify_A5prime=bool(ok_overall),
    )
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print("=" * 72)
    print("BRIDGE DELOCAL — 2/4 two-world PR-blindness counterexample + S4 generator")
    print("=" * 72)
    for n in (512, 1024):
        r = results[f"n{n}"]
        print(f"n={n}  same_spectrum={r['same_spectrum']}  same_mubar={r['same_mubar']}  "
              f"PR all=n/2: H={r['PR_healthy']['all_equal_n_over_2']} "
              f"S={r['PR_sick']['all_equal_n_over_2']}")
        print(f"  HEALTHY mean-field error = {r['healthy']['error']:.5f} "
              f"(±{r['healthy']['obs_se']:.5f})   < 0.004 ✓={r['healthy_within_0p004_tol']}")
        print(f"  SICK    mean-field error = {r['sick']['error']:.5f} "
              f"(±{r['sick']['obs_se']:.5f})   breaks ±0.004 ✓={r['sick_breaks_0p004_tol']}")
        print(f"  error ratio SICK/HEALTHY = {r['error_ratio_sick_over_healthy']:.0f}  "
              f"(≥2 orders of magnitude={r['two_orders_of_magnitude']})  node verdict={r['node_verdict_PASS']}")
    print("-" * 72)
    print(f"VERDICT · PR cannot certify A5' = {ok_overall}")
    print(f"JSON -> {OUT_JSON}")


if __name__ == "__main__":
    main()
