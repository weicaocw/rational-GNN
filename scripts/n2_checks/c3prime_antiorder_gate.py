#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
c3prime_antiorder_gate.py — numerical gate for the C3' anti-order construction
(intra-class reversal between sup error and AUC)

Purpose
----
Provides deterministic, re-runnable constructive evidence for the bridge
proposition (v2): at the paper's own operating point (Minesweeper true spectrum,
λ₀=0.75, δ=0.06, K=12), the same polynomial scorer class P_K contains two
members A, B satisfying

    sup error:  sup(A) < sup(B)        (A is better in sup norm)
    AUC      :  AUC(A) < AUC(B)        (yet A has the lower AUC)

i.e. an **intra-class anti-order between sup error and AUC** — a member with the
smaller sup error attains the lower AUC. This is the route-C counterexample C3';
this script rebuilds the construction from scratch within the proposition-v2
framework so that it is fully reproducible in the appendix.

Construction (canonical: minimax member vs least-squares projection member)
--------------------------------------------------
  Target band-pass:  g_δ(λ) = exp(−(λ−λ₀)²/(2δ²)),  λ₀=0.75, δ=0.06
  Scorer class:      P_K = span{1, λ, …, λ^K},  K=12 (13 params = the paper's LP12 budget)
  μ̄:                uniform measure on the eigenvalues (U orthogonal =>
                     ⟨f,h⟩_{μ̄} = n⁻¹ Σ_k f(λ_k)h(λ_k))

  Member A = p_minimax = argmin_{p∈P_K} max_{λ∈spec} |g_δ(λ) − p(λ)|   (LP / discrete Chebyshev)
  Member B = p_LS      = argmin_{p∈P_K} ‖g_δ − p‖²_{μ̄}                  (L²(μ̄) orthogonal projection)

  Why the anti-order is forced (proposition-level, not a numerical coincidence):
    • AUC is monotonically determined by the mean-field formula
      AUC(p) = ½ + (2/π)arcsin(ρ(p)/√2), with
      ρ(p) = ⟨g_δ,p⟩_{μ̄}/(‖g_δ‖_{μ̄}‖p‖_{μ̄}) = cosine of the angle between g_δ and p in L²(μ̄);
    • the ray in the subspace with the smallest angle to g_δ passes exactly through
      the **orthogonal projection** p_LS => p_LS maximizes ρ over the whole class
      => AUC(p_LS) is the intra-class ceiling (proposition (i) alignment ceiling /
      (iv) exact mean-field version);
    • p_minimax has the smallest sup error by definition, but p_minimax != p_LS
      (equioscillation vs projection, different rays)
      => ρ(p_minimax) < ρ(p_LS) => AUC(p_minimax) < AUC(p_LS).
  Hence the sup order (A<B) and the AUC order (A<B) hold simultaneously for the same
  pair (A,B), contradicting the intuition "smaller sup => higher AUC".

Gate (ANTI_ORDER_CONFIRMED)
-------------------------
  On the primary spectrum (the Minesweeper true spectrum if cached, otherwise the
  self-contained synthetic spectrum) both strict inequalities must hold:
    (1) sup(A) < sup(B) − margin
    (2) AUC(A) < AUC(B) − margin
  Additionally:
    • paper anchor self-check: sup(A)~0.186, Ebar(B)~0.3963, AUC(B)~0.9498;
    • deterministic MC corroboration: draw i.i.d. bivariate Gaussian pairs at each
      member's ρ; the empirical AUC agrees with the arcsin formula and shows the
      same anti-order (no reliance on trusting the formula);
    • the self-contained synthetic spectrum (uniform grid) independently witnesses
      the same anti-order — reproducible even without the ~800MB true-spectrum cache.

Determinism
------
  LP (scipy HiGHS), lstsq, and the arcsin formula are deterministic; MC uses a fixed
  seed. No network access; only reads the cached true spectrum.

Run
----
  uv run --with numpy --with 'scipy<1.16' python \
      scripts/n2_checks/c3prime_antiorder_gate.py
  or (repo .venv, which already has numpy 1.26 / scipy 1.15):
  ./.venv/bin/python scripts/n2_checks/c3prime_antiorder_gate.py
"""

import json
import os
import time

import numpy as np
from scipy.optimize import linprog

REPO = "."  # repository root (run this script from the repo root)
NPZ = os.path.join(REPO, "data", "eigh_cache", "minesweeper.npz")
OUT_JSON = os.path.join(REPO, "outputs", "c3prime_antiorder_gate.json")

LAM0 = 0.75      # band center (plugin_sharp_cell.py:LAM0)
DELTA = 0.06     # operating-point sharpness (paper's main setting δ=0.06)
KDEG = 12        # P_K = span{1,…,λ^K}; 13 params = LP12 budget
MARGIN = 1e-6    # numerical margin for the strict inequalities

# paper anchors (self-check gate on the minesweeper true-spectrum path)
ANCHORS = {
    "minimax_sup_err": (0.186, 0.004),   # deg-12 class ceiling 0.186 @ δ=0.06
    "ls_Ebar": (0.3963, 0.003),          # operating-point Ebar
    "ls_auc": (0.9498, 0.003),           # predicted ceiling AUC_max
}


def gd(lam):
    return np.exp(-((lam - LAM0) ** 2) / (2.0 * DELTA * DELTA))


def cheb_design(t, K):
    """Design matrix (len(t), K+1) of the Chebyshev basis T_0..T_K at nodes t∈[−1,1] (tames Vandermonde ill-conditioning)."""
    Tprev = np.ones_like(t)
    Tcur = np.asarray(t, dtype=np.float64).copy()
    cols = [Tprev, Tcur]
    for _ in range(2, K + 1):
        Tnext = 2.0 * t * Tcur - Tprev
        cols.append(Tnext)
        Tprev, Tcur = Tcur, Tnext
    return np.stack(cols[: K + 1], axis=1)


def fit_members(lam):
    """Build members A=minimax and B=LS on the spectrum lam; return coefficients and mapping helpers."""
    a, b = float(lam.min()), float(lam.max())
    tt = 2.0 * (lam - a) / (b - a) - 1.0
    g = gd(lam)
    Phi = cheb_design(tt, KDEG)                       # (n, K+1)

    # B = LS: least squares under uniform μ̄ = orthogonal projection in L²(μ̄)
    c_ls, *_ = np.linalg.lstsq(Phi, g, rcond=None)

    # A = minimax: LP  min t  s.t.  −t ≤ g − Φc ≤ t  (per eigenvalue)
    n = lam.shape[0]
    nc = KDEG + 1
    cobj = np.zeros(nc + 1)
    cobj[-1] = 1.0
    A_ub = np.vstack([
        np.hstack([Phi, -np.ones((n, 1))]),
        np.hstack([-Phi, -np.ones((n, 1))]),
    ])
    b_ub = np.concatenate([g, -g])
    bounds = [(None, None)] * nc + [(0.0, None)]
    res = linprog(cobj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"minimax LP failed: {res.message}")
    c_mm = res.x[:nc]
    return dict(a=a, b=b, tt=tt, g=g, Phi=Phi, c_ls=c_ls, c_mm=c_mm, lp_status=int(res.status))


def member_stats(lam, spec, coef, a, b):
    """Given member coefficients, compute the sup error (on the spectrum + dense grid), ρ, Ebar, AUC (arcsin mean-field formula)."""
    g = spec["g"]
    p = spec["Phi"] @ coef
    sup_spec = float(np.max(np.abs(g - p)))
    # dense-grid sup (continuous sup over the hull [a,b], standard minimax convention)
    tg = np.linspace(-1.0, 1.0, 20001)
    lamg = (tg + 1.0) * (b - a) / 2.0 + a
    pg = cheb_design(tg, KDEG) @ coef
    sup_grid = float(np.max(np.abs(gd(lamg) - pg)))
    # ρ = cosine in L²(μ̄) (uniform μ̄ => inner product = mean); the class is closed under sign flips => take |·|
    num = float(np.mean(g * p))
    gn = float(np.sqrt(np.mean(g * g)))
    pn = float(np.sqrt(np.mean(p * p)))
    rho = abs(num) / (gn * pn)
    Ebar = float(np.sqrt(max(0.0, 1.0 - rho * rho)))
    auc = float(0.5 + (2.0 / np.pi) * np.arcsin(rho / np.sqrt(2.0)))
    return dict(sup_spec=sup_spec, sup_grid=sup_grid, rho=rho, Ebar=Ebar, auc=auc)


def mc_auc(rho, n=20000, reps=8, seed=12345):
    """Deterministic MC: draw i.i.d. bivariate Gaussian pairs (s*,w) with correlation ρ, y=1[s*>0], empirical AUC (rank formula)."""
    rng = np.random.default_rng(seed)
    L = np.array([[1.0, 0.0], [rho, np.sqrt(max(0.0, 1.0 - rho * rho))]])
    aucs = []
    for _ in range(reps):
        z = rng.standard_normal((n, 2)) @ L.T          # columns: s*, w, corr=ρ
        s, w = z[:, 0], z[:, 1]
        y = s > 0
        order = np.argsort(w, kind="mergesort")
        r = np.empty(n)
        r[order] = np.arange(1, n + 1)
        npos = int(y.sum())
        nneg = n - npos
        aucs.append((r[y].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))
    return float(np.mean(aucs)), float(np.std(aucs))


def build_synthetic(n=4096):
    """Self-contained synthetic spectrum: uniform grid on [0, 1.53] (independent witness without the ~800MB true-spectrum cache)."""
    return np.linspace(0.0, 1.53, n)


def run_on_spectrum(lam, label, with_mc=True):
    spec = fit_members(lam)
    A = member_stats(lam, spec, spec["c_mm"], spec["a"], spec["b"])  # minimax
    B = member_stats(lam, spec, spec["c_ls"], spec["a"], spec["b"])  # LS
    sup_ok = A["sup_spec"] < B["sup_spec"] - MARGIN
    auc_ok = A["auc"] < B["auc"] - MARGIN
    rec = dict(
        label=label, n=int(lam.shape[0]),
        lam_min=float(lam.min()), lam_max=float(lam.max()),
        lp_status=spec["lp_status"],
        member_A_minimax=A, member_B_LS=B,
        antiorder=dict(
            sup_A_lt_sup_B=bool(sup_ok),
            auc_A_lt_auc_B=bool(auc_ok),
            sup_gap=B["sup_spec"] - A["sup_spec"],
            auc_gap=B["auc"] - A["auc"],
            CONFIRMED=bool(sup_ok and auc_ok),
        ),
    )
    if with_mc:
        mcA = mc_auc(A["rho"])
        mcB = mc_auc(B["rho"])
        rec["mc_corroboration"] = dict(
            A_mc_auc=mcA[0], A_mc_sd=mcA[1], A_formula=A["auc"],
            B_mc_auc=mcB[0], B_mc_sd=mcB[1], B_formula=B["auc"],
            mc_antiorder_A_lt_B=bool(mcA[0] < mcB[0]),
            max_abs_formula_minus_mc=max(abs(mcA[0] - A["auc"]), abs(mcB[0] - B["auc"])),
        )
    return rec


def main():
    t0 = time.time()
    results = {}

    # Primary spectrum: prefer the Minesweeper true spectrum (inside the paper's universe); fall back to synthetic
    have_real = os.path.exists(NPZ)
    if have_real:
        lam_real = np.load(NPZ)["evals"].astype(np.float64)
        results["minesweeper"] = run_on_spectrum(lam_real, "minesweeper (true spectrum)")
        primary = results["minesweeper"]
        primary_key = "minesweeper"
    # Self-contained synthetic spectrum: always run (independent witness + primary gate when no true spectrum)
    results["synthetic_uniform"] = run_on_spectrum(build_synthetic(), "synthetic (uniform grid)")
    if not have_real:
        primary = results["synthetic_uniform"]
        primary_key = "synthetic_uniform"

    # paper anchor self-check (meaningful only on the true-spectrum path)
    anchor_checks = {}
    if have_real:
        got = {
            "minimax_sup_err": primary["member_A_minimax"]["sup_spec"],
            "ls_Ebar": primary["member_B_LS"]["Ebar"],
            "ls_auc": primary["member_B_LS"]["auc"],
        }
        for k, (anchor, tol) in ANCHORS.items():
            hit = abs(got[k] - anchor) <= tol
            anchor_checks[k] = dict(computed=got[k], anchor=anchor, tol=tol, hit=bool(hit))
    anchors_ok = all(c["hit"] for c in anchor_checks.values()) if anchor_checks else None

    gate = dict(
        ANTI_ORDER_CONFIRMED=bool(primary["antiorder"]["CONFIRMED"]),
        also_on_synthetic=bool(results["synthetic_uniform"]["antiorder"]["CONFIRMED"]),
        anchors_reproduced=anchors_ok,
        primary_spectrum=primary_key,
    )

    payload = dict(
        meta=dict(
            script="scripts/n2_checks/c3prime_antiorder_gate.py",
            purpose="C3' anti-order (sup vs AUC intra-class) construction gate",
            reconstructs="route-C counterexample C3' (rebuilt from scratch)",
            closes="C3' anti-order construction reproduced for the appendix",
            construction="A=minimax(LP over spectrum), B=LS-projection(L2(mu_bar)); AUC=1/2+(2/pi)arcsin(rho/sqrt2)",
            lam0=LAM0, delta=DELTA, K=KDEG, margin=MARGIN,
            has_minesweeper_cache=bool(have_real),
            npz=os.path.relpath(NPZ, REPO) if have_real else None,
            numpy_version=np.__version__,
        ),
        results=results,
        anchor_self_check=anchor_checks,
        gate=gate,
    )
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    # ---- print ----
    print("=" * 74)
    print("C3' anti-order construction gate — intra-class reversal of sup vs AUC (minimax A vs LS B)")
    print("=" * 74)
    print(f"λ₀={LAM0}  δ={DELTA}  K={KDEG}  true-spectrum cache={have_real}  t={time.time() - t0:.2f}s")
    for key in ("minesweeper", "synthetic_uniform"):
        if key not in results:
            continue
        r = results[key]
        A, B, ao = r["member_A_minimax"], r["member_B_LS"], r["antiorder"]
        print("-" * 74)
        print(f"[{r['label']}]  n={r['n']}  λ∈[{r['lam_min']:.4f},{r['lam_max']:.4f}]")
        print(f"  A=minimax : sup_spec={A['sup_spec']:.4f}  sup_grid={A['sup_grid']:.4f}"
              f"  ρ={A['rho']:.4f}  Ē={A['Ebar']:.4f}  AUC={A['auc']:.4f}")
        print(f"  B=LS      : sup_spec={B['sup_spec']:.4f}  sup_grid={B['sup_grid']:.4f}"
              f"  ρ={B['rho']:.4f}  Ē={B['Ebar']:.4f}  AUC={B['auc']:.4f}")
        print(f"  anti-order: sup(A)<sup(B)={ao['sup_A_lt_sup_B']} (Δ={ao['sup_gap']:+.4f}) ; "
              f"AUC(A)<AUC(B)={ao['auc_A_lt_auc_B']} (Δ={ao['auc_gap']:+.4f}) ; "
              f"CONFIRMED={ao['CONFIRMED']}")
        if "mc_corroboration" in r:
            mc = r["mc_corroboration"]
            print(f"  MC check: A_AUC={mc['A_mc_auc']:.4f}±{mc['A_mc_sd']:.4f} (formula {mc['A_formula']:.4f}) ; "
                  f"B_AUC={mc['B_mc_auc']:.4f}±{mc['B_mc_sd']:.4f} (formula {mc['B_formula']:.4f}) ; "
                  f"MC anti-order={mc['mc_antiorder_A_lt_B']}")
    if anchor_checks:
        print("-" * 74)
        print("Paper anchor self-check (true spectrum):")
        for k, c in anchor_checks.items():
            flag = "✓" if c["hit"] else "✗ MISS"
            print(f"  [{flag}] {k}: {c['computed']:.4f} vs {c['anchor']} (±{c['tol']})")
    print("-" * 74)
    print(f"GATE  ANTI_ORDER_CONFIRMED = {gate['ANTI_ORDER_CONFIRMED']}"
          f"  (primary={gate['primary_spectrum']})")
    print(f"      also_on_synthetic  = {gate['also_on_synthetic']}"
          f"   anchors_reproduced = {gate['anchors_reproduced']}")
    print(f"JSON -> {OUT_JSON}")


if __name__ == "__main__":
    main()
