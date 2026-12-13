#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
newman_variant_gate.py
=======================
High-precision numerical gate for the *Newman-variant lemma* used in the proof
of Theorem 2 (rational upper bound) of paper/sec_separation.tex.

Paper construction (lines 256-267 of sec_separation.tex), with x = lambda - 1
so the target is |x| on [-1, 1]:

    xi   = exp(-1/sqrt(m))
    p(x) = prod_{k=1}^{m-1} (x + xi^k)          (degree m-1; NO k=0 factor,
                                                 i.e. no (x+1) -- the DIFFERENCE
                                                 from Newman 1964)
    r_m(x) = x * (p(x) - p(-x)) / (p(x) + p(-x))

Claim:  sup_{[-1,1]} | r_m(x) - |x| | <= 3 e^{-sqrt(m)}   for m > 4.

Even/odd decomposition:
    E(x) = (p(x)+p(-x))/2   (even part of p)
    O(x) = (p(x)-p(-x))/2   (odd  part of p)
    r_m  = x O / E ,  which is an EVEN function of x.

Error identity (for x >= 0, where |x| = x):
    |x| - r_m(x) = x*(1 - O/E) = x*(E-O)/E = x*p(-x)/E
                 = 2 x p(-x) / (p(x)+p(-x)).

Ratio lemma quantity:  rho(x) = |p(-x)/p(x)|  on [xi^{m-1}, 1].
Per-block skeleton bound on [xi^{j+1}, xi^j]:
    rho(x) <= exp( -2 (S_j + S_{m-1-j}) ),   S_j = sum_{i=1}^{j} xi^i (S_0 = 0).
Because min_j (S_j + S_{m-1-j}) = S_{m-1} (the full sum), and 2 S_{m-1} >= sqrt(m),
we get max rho <= exp(-sqrt(m)) on [xi^{m-1}, 1].

Gates (m = 5..48, all integers; extra m for gate 4):
  1. sup_{[0,1]} | |x| - r(x) | <= 3 e^{-sqrt m}, on a per-block densified grid,
     plus an evenness spot-check on 5 negative points.
  2. Ratio lemma: max_{[xi^{m-1},1]} rho * e^{sqrt m} <= 1, AND the per-block
     theoretical bound exp(-2(S_j+S_{m-1-j})) really upper-bounds measured rho.
  3. Small branch: sup_{[0,xi^{m-1}]} |r - x| <= xi^{m-1}.
  4. Key inequality 2 S_{m-1} >= sqrt m (m=5..48 numeric; m=1e2,1e3,1e4,1e6 analytic).
  5. Slope of log(sup err) vs sqrt(m): should sit in (-pi, -1) (diagnostic).

Run:
  ~/.local/bin/uv run --with mpmath --with numpy --with scipy python \
     scripts/n2_checks/newman_variant_gate.py
"""

import json
import os
from mpmath import mp, mpf, exp, sqrt, cos, log, pi, fabs

mp.dps = 60  # >= 50 as required

REPO = "."  # repository root; run this script from the repo root
OUT = os.path.join(REPO, "outputs", "newman_variant_gate.json")

N_CHEB = 220           # Chebyshev nodes per block (>= 200 required)
N_SMALL = 220          # nodes on the [0, xi^{m-1}] small branch (>= 200 required)
M_MIN, M_MAX = 5, 48   # inclusive
PIVAL = pi


def cheb_nodes(a, b, n):
    """n interior Chebyshev nodes on [a, b] (a < b)."""
    a = mpf(a); b = mpf(b)
    mid = (a + b) / 2
    half = (b - a) / 2
    out = []
    for i in range(1, n + 1):
        # cos((2i-1)pi/(2n)) in (-1,1)
        c = cos((2 * i - 1) * PIVAL / (2 * n))
        out.append(mid + half * c)
    return out


def build_products(x, xis):
    """Return (p(x), p(-x)) = (prod (x+xi^k), prod (xi^k - x))."""
    px = mpf(1)
    pnx = mpf(1)
    for xk in xis:
        px *= (x + xk)
        pnx *= (xk - x)
    return px, pnx


def r_and_err(x, xis):
    """Return (r_m(x), |x| - r_m(x), rho=|p(-x)/p(x)|) for a given x (any sign)."""
    px, pnx = build_products(x, xis)
    E = (px + pnx) / 2
    O = (px - pnx) / 2
    r = x * O / E
    err = fabs(x) - r  # signed |x| - r; caller takes abs
    if px == 0:
        rho = mpf(0)
    else:
        rho = fabs(pnx / px)
    return r, err, rho


def run_m(m):
    """Return per-m result dict."""
    sm = sqrt(mpf(m))
    xi = exp(-1 / sm)
    xis = [xi ** k for k in range(1, m)]           # k = 1 .. m-1
    Sfull = mpf(0)
    for v in xis:
        Sfull += v                                  # S_{m-1} = sum_{k=1}^{m-1} xi^k
    # partial sums S_j = sum_{i=1}^{j} xi^i, j = 0 .. m-1
    Spart = [mpf(0)] * m
    acc = mpf(0)
    for j in range(1, m):
        acc += xis[j - 1]
        Spart[j] = acc

    bound_err = 3 * exp(-sm)

    # breakpoints xi^j, j = 0 .. m-1  (decreasing: 1, xi, ..., xi^{m-1})
    bp = [xi ** j for j in range(0, m)]

    # ---- Gate 1: sup_{[0,1]} | |x| - r | ------------------------------------
    sup_err = mpf(0)
    argmax_err = None
    # blocks [xi^{j+1}, xi^j], j = 0 .. m-2
    for j in range(0, m - 1):
        a = bp[j + 1]
        b = bp[j]
        nodes = cheb_nodes(a, b, N_CHEB)
        for x in nodes:
            _, err, _ = r_and_err(x, xis)
            ae = fabs(err)
            if ae > sup_err:
                sup_err = ae
                argmax_err = x
    # small branch [0, xi^{m-1}]
    small_a = mpf(0)
    small_b = bp[m - 1]
    for x in cheb_nodes(small_a, small_b, N_SMALL):
        _, err, _ = r_and_err(x, xis)
        ae = fabs(err)
        if ae > sup_err:
            sup_err = ae
            argmax_err = x
    # breakpoints themselves
    for x in bp:
        _, err, _ = r_and_err(x, xis)
        ae = fabs(err)
        if ae > sup_err:
            sup_err = ae
            argmax_err = x

    margin1 = bound_err / sup_err if sup_err > 0 else mpf('inf')
    gate1 = bool(sup_err <= bound_err)

    # evenness spot check: err(-x) == err(x) for 5 sample x
    even_max_dev = mpf(0)
    sample_xs = [bp[0] * mpf(1), bp[0] * mpf('0.73'), bp[1], bp[m // 2],
                 bp[m - 1]]
    for x in sample_xs:
        _, ep, _ = r_and_err(x, xis)
        _, en, _ = r_and_err(-x, xis)
        dev = fabs(fabs(ep) - fabs(en))
        if dev > even_max_dev:
            even_max_dev = dev
    gate1_even = bool(even_max_dev < mpf('1e-40'))

    # ---- Gate 2: ratio lemma ------------------------------------------------
    max_rho = mpf(0)
    argmax_rho = None
    block_bound_ok = True
    worst_block_ratio = mpf(0)   # max over blocks of (measured max rho / block bound)
    worst_block_j = None
    for j in range(0, m - 1):
        a = bp[j + 1]
        b = bp[j]
        block_bound = exp(-2 * (Spart[j] + Spart[m - 1 - j]))
        # sample block including endpoints
        xs = [a, b] + cheb_nodes(a, b, N_CHEB)
        block_max_rho = mpf(0)
        for x in xs:
            _, _, rho = r_and_err(x, xis)
            if rho > block_max_rho:
                block_max_rho = rho
            if rho > max_rho:
                max_rho = rho
                argmax_rho = x
        # theoretical bound must upper-bound measured rho on this block
        ratio = block_max_rho / block_bound if block_bound > 0 else mpf('inf')
        if ratio > worst_block_ratio:
            worst_block_ratio = ratio
            worst_block_j = j
        if block_max_rho > block_bound * (1 + mpf('1e-30')):
            block_bound_ok = False

    max_rho_scaled = max_rho * exp(sm)      # should be <= 1
    gate2_global = bool(max_rho_scaled <= 1)
    gate2_blocks = bool(block_bound_ok and worst_block_ratio <= 1)
    gate2 = bool(gate2_global and gate2_blocks)

    # ---- Gate 3: small branch sup |r - x| <= xi^{m-1} -----------------------
    xi_pow = bp[m - 1]
    sup_small = mpf(0)
    argmax_small = None
    xs_small = [small_a, small_b] + cheb_nodes(small_a, small_b, N_SMALL)
    for x in xs_small:
        r, err, _ = r_and_err(x, xis)
        d = fabs(r - x)
        if d > sup_small:
            sup_small = d
            argmax_small = x
    gate3 = bool(sup_small <= xi_pow)
    margin3 = xi_pow / sup_small if sup_small > 0 else mpf('inf')

    # ---- Gate 4: 2 S_{m-1} >= sqrt m ---------------------------------------
    lhs4 = 2 * Sfull
    gate4 = bool(lhs4 >= sm)
    margin4 = lhs4 / sm

    return {
        "m": m,
        "xi": float(xi),
        "sm": float(sm),
        "S_full": float(Sfull),
        "bound_err_3exp": float(bound_err),
        # gate 1
        "sup_err": mp.nstr(sup_err, 12),
        "sup_err_float": float(sup_err),
        "argmax_err": float(argmax_err) if argmax_err is not None else None,
        "margin1_bound_over_sup": float(margin1),
        "gate1_sup_le_bound": gate1,
        "even_max_dev": mp.nstr(even_max_dev, 6),
        "gate1_evenness": gate1_even,
        # gate 2
        "max_rho": mp.nstr(max_rho, 12),
        "argmax_rho": float(argmax_rho) if argmax_rho is not None else None,
        "max_rho_times_exp_sqrtm": float(max_rho_scaled),
        "gate2_global_rho": gate2_global,
        "worst_block_measured_over_bound": float(worst_block_ratio),
        "worst_block_j": worst_block_j,
        "gate2_block_bound_holds": gate2_blocks,
        "gate2": gate2,
        # gate 3
        "xi_pow_m_minus_1": float(xi_pow),
        "sup_small_branch": mp.nstr(sup_small, 12),
        "argmax_small": float(argmax_small) if argmax_small is not None else None,
        "gate3_small_branch": gate3,
        "margin3_xipow_over_sup": float(margin3),
        # gate 4
        "two_S_full": float(lhs4),
        "gate4_2S_ge_sqrtm": gate4,
        "margin4_lhs_over_sqrtm": float(margin4),
        # bookkeeping
        "all_gates_pass": bool(gate1 and gate1_even and gate2 and gate3 and gate4),
    }


def analytic_Sfull(m):
    """S_{m-1} = xi (1 - xi^{m-1}) / (1 - xi) for arbitrary (large) m, analytic."""
    sm = sqrt(mpf(m))
    xi = exp(-1 / sm)
    return xi * (1 - xi ** (m - 1)) / (1 - xi), sm, xi


def main():
    results = []
    hard_fail_ms = []
    for m in range(M_MIN, M_MAX + 1):
        res = run_m(m)
        results.append(res)
        if not res["all_gates_pass"]:
            hard_fail_ms.append(m)

    # ---- Gate 4 extra large-m spot checks (analytic) ------------------------
    gate4_large = []
    gate4_large_pass = True
    for m in [10 ** 2, 10 ** 3, 10 ** 4, 10 ** 6]:
        Sf, sm, xi = analytic_Sfull(m)
        lhs = 2 * Sf
        ok = bool(lhs >= sm)
        gate4_large.append({
            "m": m,
            "two_S_full": mp.nstr(lhs, 12),
            "sqrt_m": mp.nstr(sm, 12),
            "ratio": float(lhs / sm),
            "pass": ok,
        })
        if not ok:
            gate4_large_pass = False

    # ---- Gate 5: slope of log(sup err) vs sqrt(m) ---------------------------
    import numpy as np
    xs = np.array([float(sqrt(mpf(r["m"]))) for r in results])
    ys = np.array([float(log(mpf(r["sup_err_float"]))) for r in results])
    A = np.vstack([xs, np.ones_like(xs)]).T
    slope, intercept = np.linalg.lstsq(A, ys, rcond=None)[0]
    # residual R^2
    yhat = A @ np.array([slope, intercept])
    ss_res = float(np.sum((ys - yhat) ** 2))
    ss_tot = float(np.sum((ys - ys.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float('nan')
    gate5_slope_in_range = bool(-float(PIVAL) <= slope <= -1.0)

    # ---- aggregate ----------------------------------------------------------
    per_gate = {
        "gate1_sup_le_bound": all(r["gate1_sup_le_bound"] for r in results),
        "gate1_evenness": all(r["gate1_evenness"] for r in results),
        "gate2_ratio_lemma": all(r["gate2"] for r in results),
        "gate3_small_branch": all(r["gate3_small_branch"] for r in results),
        "gate4_2S_ge_sqrtm_scan": all(r["gate4_2S_ge_sqrtm"] for r in results),
        "gate4_large_m_analytic": gate4_large_pass,
    }
    # Hard gates for overall pass: 1,2,3,4 (gate 5 is diagnostic).
    hard_pass = all(per_gate.values())

    summary = {
        "meta": {
            "script": os.path.abspath(__file__),
            "mp_dps": mp.dps,
            "n_cheb_per_block": N_CHEB,
            "n_small_branch": N_SMALL,
            "m_range": [M_MIN, M_MAX],
            "construction": "xi=exp(-1/sqrt m); p=prod_{k=1}^{m-1}(x+xi^k); r=x(p(x)-p(-x))/(p(x)+p(-x))",
            "target_bound": "3*exp(-sqrt m)",
        },
        "per_gate_pass": per_gate,
        "hard_gates_pass": bool(hard_pass),
        "hard_fail_ms": hard_fail_ms,
        "gate4_large_m": gate4_large,
        "gate5_slope_fit": {
            "slope_log_sup_vs_sqrtm": float(slope),
            "intercept": float(intercept),
            "r2": r2,
            "expected_range": [float(-PIVAL), -1.0],
            "slope_in_range": gate5_slope_in_range,
        },
        "worst_case": {
            "min_margin1_bound_over_sup": min(r["margin1_bound_over_sup"] for r in results),
            "min_margin1_at_m": min(results, key=lambda r: r["margin1_bound_over_sup"])["m"],
            "max_rho_times_exp_sqrtm_over_all_m": max(r["max_rho_times_exp_sqrtm"] for r in results),
            "max_worst_block_ratio": max(r["worst_block_measured_over_bound"] for r in results),
            "min_margin3_over_all_m": min(r["margin3_xipow_over_sup"] for r in results),
            "min_margin4_over_all_m": min(r["margin4_lhs_over_sqrtm"] for r in results),
        },
        "per_m": results,
    }

    with open(OUT, "w") as f:
        json.dump(summary, f, indent=2)

    # console summary
    print("=" * 68)
    print("Newman-variant lemma numerical gate")
    print("=" * 68)
    print(f"mp.dps={mp.dps}  m={M_MIN}..{M_MAX}  cheb/block={N_CHEB}")
    for k, v in per_gate.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print(f"HARD GATES PASS: {hard_pass}")
    if hard_fail_ms:
        print(f"  FAILING m: {hard_fail_ms}")
    print(f"gate5 slope(log sup vs sqrt m) = {slope:.4f} "
          f"(in [-pi,-1]? {gate5_slope_in_range}, R^2={r2:.4f})")
    wc = summary["worst_case"]
    print(f"worst-case: min margin1={wc['min_margin1_bound_over_sup']:.4f} "
          f"(at m={wc['min_margin1_at_m']}); "
          f"max rho*e^sqrtm={wc['max_rho_times_exp_sqrtm_over_all_m']:.4e}; "
          f"max block ratio={wc['max_worst_block_ratio']:.4f}")
    print(f"          min margin3={wc['min_margin3_over_all_m']:.4f}; "
          f"min margin4={wc['min_margin4_over_all_m']:.4f}")
    print("gate4 large-m:")
    for g in gate4_large:
        print(f"    m={g['m']:>8}  2S={g['two_S_full']}  sqrt m={g['sqrt_m']}  "
              f"ratio={g['ratio']:.4f}  {'PASS' if g['pass'] else 'FAIL'}")
    print(f"JSON -> {OUT}")
    return summary


if __name__ == "__main__":
    main()
