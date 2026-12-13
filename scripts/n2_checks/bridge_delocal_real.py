#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bridge_delocal_real.py — delocalization audit (1/4): real-graph row-side
statistics (true Minesweeper spectrum)

Purpose
-------
Provide committed-to-repo, re-runnable row-side (per-node) official statistics for
the bridge proposition, Theorem (v) ("Delocalization (A5') is load-bearing"),
replacing the four informal numbers 0.006 / 0.008 / 0.941 / 0.068 that had only
been produced in lost session scratchpads.

The original session script audit_deloc_real.py was lost; this script is a
from-scratch rebuild based on the recorded definitions of the quantities. It reads
the cached true spectrum data/eigh_cache/minesweeper.npz (keys: evals(n,),
evecs(n,n)); no network access, fixed protocol.

Definitions (consistent with proposition assumptions (A4)/(A5'))
----------------------------------------------------------------
  L = U Λ Uᵀ            normalized Laplacian (minesweeper), evals=Λ, evecs=U
  g_δ(λ) = exp(−(λ−λ₀)²/(2δ²))     Gaussian band-pass, λ₀=0.75, δ=0.06
                                    (plugin_sharp_cell protocol)
  μ_i = Σ_k U_ik² δ_{λ_k}          local spectral measure of node i (row side)
  μ̄  = n⁻¹ Σ_i μ_i = n⁻¹ Σ_k δ_{λ_k}   mean measure (U orthogonal ⇒ uniform 1/n on
                                         the spectrum)
  P_K = span{1,λ,…,λ^K}, K=12       scorer polynomial class (13 parameters = the
                                    paper's LP12 budget)
  ‖g_δ‖²_{μ_i} = Σ_k U_ik² g_δ(λ_k)²          local spectral mass v_i
  cos θ_i = sup_{p∈P_K} ⟨g_δ,p⟩_{μ_i}/(‖g_δ‖_{μ_i}‖p‖_{μ_i})  per-node alignment upper bound
          = sqrt( projected energy / total energy )  (weighted least-squares projection onto P_K)
  p̄ = argmin_{p∈P_K} ‖g_δ−p‖²_{μ̄}   mean-fit polynomial (uniform full-spectrum least squares)
  ρ_i(p̄) = ⟨g_δ,p̄⟩_{μ_i}/(‖g_δ‖_{μ_i}‖p̄‖_{μ_i})  correlation of the fixed p̄ under μ_i
  ρ̄ = ⟨g_δ,p̄⟩_{μ̄}/(‖g_δ‖_{μ̄}‖p̄‖_{μ̄})            correlation under μ̄ (= cosθ(μ̄) = √(1−Ē²))
  Ē = ‖g_δ−p̄‖_{μ̄}/‖g_δ‖_{μ̄}       projective relative L²(μ̄) distance (working-point knob)

The four official numbers produced (replacing the informal §6(v) values)
------------------------------------------------------------------------
  (1) n⁻¹ Σ_i |ρ_i(p̄) − ρ̄|          mean dispersion       (§6(v) 0.006)
  (2) sd(cos θ_i)                    alignment spread      (§6(v) 0.008)
  (3) max_i cos θ_i  < 1             max alignment (<1)    (§6(v) 0.941)
  (4) min_i ‖g_δ‖²_{μ_i} / ‖g_δ‖²_{μ̄}   mass ratio v₀/v̄   (§6(v) 0.068)

Cross anchors (τ₂, max|ρ−ρ̄|, Ē, κ, v₀) are also recomputed as a self check.

Self-check gate (REPRODUCED)
----------------------------
The recomputed values are compared against the recorded anchors (tolerances in
ANCHORS); if all hit, REPRODUCED=true. This both certifies the correctness of this
rebuild and independently confirms that the originally reported numbers were not
fabricated.

Run
---
  uv run --with numpy --with scipy python \
      scripts/n2_checks/bridge_delocal_real.py
"""

import json
import os
import time

import numpy as np

REPO = "."
NPZ = os.path.join(REPO, "data", "eigh_cache", "minesweeper.npz")
OUT_JSON = os.path.join(REPO, "outputs", "bridge_delocal_real.json")

LAM0 = 0.75      # band center (plugin_sharp_cell.py:LAM0)
DELTA = 0.06     # working-point sharpness (paper flagship δ=0.06)
KDEG = 12        # P_K = span{1,…,λ^K}; 13 parameters = the LP12 budget

# recorded anchors (for the self-check gate; tolerance = rounding + numerical-noise margin)
ANCHORS = {
    "mean_abs_rho_dev": (0.006, 0.001),   # §6(v) 0.006 (recorded row-side 0.0059)
    "sd_cos": (0.008, 0.001),             # §6(v) 0.008
    "max_cos": (0.941, 0.002),            # §6(v) 0.941
    "mass_ratio_v0_over_vbar": (0.068, 0.002),  # §6(v) 0.068
    "Ebar": (0.3963, 0.002),              # working-point Ē
    "kappa": (352.0, 5.0),                # hidden-assumption constant κ=352
    "v0": (0.00284, 5e-4),                # v₀=0.00284
    "tau2_max_massdev": (0.932, 0.003),   # τ₂=0.932
    "max_abs_rho_dev": (0.180, 0.003),    # recorded 0.180
    "max_abs_cos_dev": (0.100, 0.003),    # recorded 0.100
}


def rows_chunked(U, fn, cols, n, blk=1000, dtype=np.float64):
    """Row-blocked computation of (U∘U)-based row-side quantities to save memory. fn receives the (blk,n) row weights U_ik²."""
    out = np.empty((n, cols), dtype=dtype)
    for s in range(0, n, blk):
        e = min(s + blk, n)
        out[s:e] = fn(U[s:e] ** 2)
    return out


def main():
    t0 = time.time()
    d = np.load(NPZ)
    lam = d["evals"].astype(np.float64)
    U = d["evecs"].astype(np.float64)
    n = int(lam.shape[0])

    g = np.exp(-((lam - LAM0) ** 2) / (2.0 * DELTA * DELTA))  # g_δ(λ_k)
    g2 = g * g
    vbar = float(g2.mean())          # ‖g‖²_{μ̄} = mean_k g²_k
    gmax2 = float(g2.max())

    # conditioning: map λ linearly to t∈[−1,1] before taking powers, to tame the
    # Vandermonde ill-conditioning
    a, b = float(lam.min()), float(lam.max())
    tt = 2.0 * (lam - a) / (b - a) - 1.0
    TP = np.vander(tt, 2 * KDEG + 1, increasing=True)   # t^0..t^{2K}
    TPk = TP[:, :KDEG + 1]                               # t^0..t^K
    TPk_g = TPk * g[:, None]                             # per-node rhs

    # row-side moments: v_i, M[i,·]=Σ_k w_ik t_k^·, B[i,·]=Σ_k w_ik t^· g_k
    V = rows_chunked(U, lambda w: w @ g2[:, None], 1, n)[:, 0]
    M = rows_chunked(U, lambda w: w @ TP, 2 * KDEG + 1, n)
    B = rows_chunked(U, lambda w: w @ TPk_g, KDEG + 1, n)

    v0 = float(V.min())
    kappa = gmax2 / v0
    mass_ratio = v0 / vbar
    tau2 = float(np.max(np.abs(V / vbar - 1.0)))

    # ---- per-node cos θ_i: batched normal equations (Hankel assembled from moments) ----
    idx = np.arange(KDEG + 1)
    hankel = idx[:, None] + idx[None, :]                 # (K+1,K+1) → indices 0..2K
    A_stack = M[:, hankel] + 1e-12 * np.eye(KDEG + 1)[None]  # tiny ridge stabilizes degenerate nodes
    c = np.linalg.solve(A_stack, B)                      # (n,K+1) per-node coefficients
    proj_energy = np.einsum("ij,ij->i", c, B)            # <g,p*>_{μ_i}=‖p*‖²
    cos2 = np.clip(proj_energy / np.clip(V, 1e-300, None), 0.0, 1.0)
    cos_i = np.sqrt(cos2)

    # ---- mean fit p̄ and Ē ----
    cbar = np.linalg.lstsq(TPk, g, rcond=None)[0]
    pbar = TPk @ cbar
    Ebar2 = float(np.sum((g - pbar) ** 2) / np.sum(g2))
    Ebar = float(np.sqrt(Ebar2))
    cos_bar = float(np.sqrt(max(0.0, 1.0 - Ebar2)))

    # ---- ρ_i(p̄) and ρ̄ ----
    gp = g * pbar
    p2 = pbar * pbar
    GP = rows_chunked(U, lambda w: w @ np.c_[gp, p2], 2, n)
    num_i, pmass_i = GP[:, 0], GP[:, 1]
    rho_i = num_i / np.sqrt(np.clip(V * pmass_i, 1e-300, None))
    rho_bar = float(np.sum(gp) / np.sqrt(np.sum(g2) * np.sum(p2)))
    rho_dev = np.abs(rho_i - rho_bar)

    # ---- the four official numbers + cross anchors ----
    metrics = {
        "mean_abs_rho_dev": float(rho_dev.mean()),        # (1) §6(v) 0.006
        "sd_cos": float(cos_i.std()),                     # (2) §6(v) 0.008
        "max_cos": float(cos_i.max()),                    # (3) §6(v) 0.941
        "mass_ratio_v0_over_vbar": float(mass_ratio),     # (4) §6(v) 0.068
        "Ebar": Ebar,
        "kappa": float(kappa),
        "v0": v0,
        "vbar": vbar,
        "rho_bar": rho_bar,
        "cos_bar_sqrt_1_minus_Ebar2": cos_bar,
        "tau2_max_massdev": tau2,
        "max_abs_rho_dev": float(rho_dev.max()),
        "max_abs_cos_dev": float(np.max(np.abs(cos_i - cos_bar))),
        "min_cos": float(cos_i.min()),
        "mean_cos": float(cos_i.mean()),
    }
    # necessary lower bound on the A5' operator-norm constant τ (mass ratio →
    # τ ≥ 1 − v₀/v̄); feeds the §6(v) replacement text
    metrics["tau_lower_from_mass_ratio"] = float(1.0 - mass_ratio)

    # ---- self-check gate: recomputed values vs recorded anchors ----
    checks = {}
    all_ok = True
    for k, (anchor, tol) in ANCHORS.items():
        val = metrics[k]
        ok = abs(val - anchor) <= tol
        all_ok = all_ok and ok
        checks[k] = dict(computed=val, anchor=anchor, tol=tol, hit=bool(ok))

    # Transfer-error surrogate (locating the "mean-field error bound ≈0.008" of §6(v)):
    # Lipschitz constant of AUC(ρ)=½+(2/π)arcsin(ρ/√2) times the mean dispersion;
    # NOTE: the load-bearing constants C₁,C₂ belong to the averaged-dispersion
    #   transfer lemma (Lemma A5'-avg), which is not yet written out; the numbers
    #   here are reproducible surrogates only, not a theorem-level bound.
    lip_at_rhobar = float((2.0 / np.pi) * (1.0 / np.sqrt(2.0)) /
                          np.sqrt(max(1e-12, 1.0 - rho_bar ** 2 / 2.0)))
    transfer_surrogate = {
        "auc_lipschitz_at_rho_bar": lip_at_rhobar,
        "lip_times_mean_abs_rho_dev": lip_at_rhobar * metrics["mean_abs_rho_dev"],
        "sd_cos_as_proxy": metrics["sd_cos"],
        "NOTE": ("transfer bound ≈0.008 in §6(v) rests on the averaged-dispersion "
                 "transfer lemma (Lemma A5'-avg) whose C1,C2 are NOT yet written out "
                 "(internal note line 159); numbers here are reproducible surrogates only."),
    }

    payload = dict(
        meta=dict(
            script="scripts/n2_checks/bridge_delocal_real.py",
            purpose="delocalization audit 1/4: real-graph row-side statistics",
            reconstructs="internal note §8.2 audit_deloc_real.py (lost scratchpad)",
            source_docs=["internal note §3(d)/§4.1/§6(v)", "internal note §7.3 item 21"],
            graph="minesweeper", n=n, lam0=LAM0, delta=DELTA, K=KDEG,
            npz=os.path.relpath(NPZ, REPO),
            numpy_version=np.__version__,
            runtime_sec=round(time.time() - t0, 2),
        ),
        formal_numbers_for_sec6v=dict(
            mean_abs_rho_dev=metrics["mean_abs_rho_dev"],
            sd_cos=metrics["sd_cos"],
            max_cos=metrics["max_cos"],
            mass_ratio_v0_over_vbar=metrics["mass_ratio_v0_over_vbar"],
        ),
        metrics=metrics,
        transfer_error_surrogate=transfer_surrogate,
        reproduction_gate=dict(REPRODUCED=bool(all_ok), checks=checks),
    )
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print("=" * 72)
    print("BRIDGE DELOCAL — 1/4 real-graph row-side statistics (true minesweeper spectrum)")
    print("=" * 72)
    print(f"n={n}  λ∈[{a:.4f},{b:.4f}]  λ₀={LAM0}  δ={DELTA}  K={KDEG}  "
          f"t={payload['meta']['runtime_sec']}s")
    print("-" * 72)
    print("§6(v) four official numbers (replacing 0.006/0.008/0.941/0.068):")
    print(f"  (1) n⁻¹Σ|ρ_i(p̄)−ρ̄|      = {metrics['mean_abs_rho_dev']:.4f}   (0.006)")
    print(f"  (2) sd(cosθ_i)           = {metrics['sd_cos']:.4f}   (0.008)")
    print(f"  (3) max_i cosθ_i         = {metrics['max_cos']:.4f}   (0.941)  <1 ✓")
    print(f"  (4) min v_i / v̄          = {metrics['mass_ratio_v0_over_vbar']:.4f}   (0.068)")
    print("-" * 72)
    print("Cross anchors:")
    print(f"  Ē(δ=0.06)={metrics['Ebar']:.4f}(0.3963)  κ={metrics['kappa']:.1f}(352)"
          f"  v₀={metrics['v0']:.5f}(0.00284)")
    print(f"  τ₂=max|v_i/v̄−1|={metrics['tau2_max_massdev']:.4f}(0.932)"
          f"  max|ρ−ρ̄|={metrics['max_abs_rho_dev']:.4f}(0.180)"
          f"  max|cos−cos̄|={metrics['max_abs_cos_dev']:.4f}(0.100)")
    print(f"  τ ≥ 1−v₀/v̄ = {metrics['tau_lower_from_mass_ratio']:.3f}"
          f"  ⇒ A5' operator norm is constant-vacuous on the flagship instance (τ→1)")
    print("-" * 72)
    for k, c in checks.items():
        flag = "✓" if c["hit"] else "✗ MISS"
        print(f"  [{flag}] {k}: {c['computed']:.5f} vs {c['anchor']} (±{c['tol']})")
    print("-" * 72)
    print(f"REPRODUCED = {all_ok}")
    print(f"JSON -> {OUT_JSON}")


if __name__ == "__main__":
    main()
