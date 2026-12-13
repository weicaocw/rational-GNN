"""D1 numerical check: polynomial lower bound vs rational upper bound on a discrete spectrum (cycle graph family).

Numerical counterpart of the theorem (minimal provable version):
  Graph family = unweighted cycle C_N, normalized Laplacian spectrum lambda_k = 1 - cos(2 pi k / N) in [0,2].
  Target = h(lam) = |lam - 1| (interior kink), window I = [1-r, 1+r], r = 0.5.
  Polynomial side: *exact discrete minimax* over the eigenvalues inside the window (LP, HiGHS) -- rules out
    the "it was not trained well enough" objection.
  Rational side: constructive AAA witness (capped at max_terms = m, i.e. type (m-1, m-1)).
  Budget convention: poly dof = K+1; rational dof = 2m-1.

Experiments:
  E-A budget sweep (N fixed and >> K^3): e_poly(K)*K -> beta*r (Bernstein constant), e_rat ~ exp(-c sqrt(B)).
  E-B interpolation collapse (K fixed, sweep N): small N -> discrete error ~ 0 (the polynomial cheats by
      interpolating through the gaps of a finite graph); large N -> climbs to the continuous plateau.
      Gives the empirical curve for how dense the spectrum must be before the lower bound bites.
  E-C transfer threshold N*(K): smallest N with e_disc >= 0.9 * e_cont, compared against K^2 / K^3 scaling.

Artifacts: outputs/discrete_sep_check.json + .png
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from numpy.polynomial import chebyshev as C
from scipy.interpolate import AAA
from scipy.optimize import linprog

R = 0.5          # window radius
LAM0 = 1.0       # kink location (interior point of the spectrum)
I_LO, I_HI = LAM0 - R, LAM0 + R
BETA = 0.2801694  # Bernstein constant (asymptote, Varga-Carpenter 1985; NOT a per-K lower bound!)
C0 = (2 ** 0.5 - 1) / 4  # ~0.1036: proven per-K lower-bound constant K*E_K >= C0 (Bernstein 1914 eq.(10) + sec.13)

OUT = Path(__file__).resolve().parent.parent / "outputs"
OUT.mkdir(exist_ok=True)


def target(lam: np.ndarray) -> np.ndarray:
    return np.abs(lam - LAM0)


def cycle_eigs_in_window(n: int) -> np.ndarray:
    """Eigenvalues of the normalized Laplacian of C_N inside the window (unique values suffice: the sup norm does not depend on multiplicity)."""
    k = np.arange(n // 2 + 1)
    lam = 1.0 - np.cos(2.0 * np.pi * k / n)
    return lam[(lam >= I_LO) & (lam <= I_HI)]


def poly_minimax_error(x: np.ndarray, y: np.ndarray, deg: int) -> float:
    """Exact minimax error of a degree-deg polynomial fit to y on the point set x (LP; Chebyshev basis for conditioning)."""
    t = (x - LAM0) / R  # map to [-1,1]
    V = C.chebvander(t, deg)                      # [n, deg+1]
    n, m = V.shape
    # variables z = [c (m), t (1)]; min t  s.t.  Vc - t <= y, -Vc - t <= -y
    A = np.block([[V, -np.ones((n, 1))], [-V, -np.ones((n, 1))]])
    b = np.concatenate([y, -y])
    cost = np.zeros(m + 1)
    cost[-1] = 1.0
    res = linprog(cost, A_ub=A, b_ub=b, bounds=[(None, None)] * m + [(0, None)],
                  method="highs")
    if not res.success:
        raise RuntimeError(f"LP failed: deg={deg}, n={n}: {res.message}")
    return float(res.x[-1])


def continuous_reference(deg: int, n_grid: int = 60_000) -> float:
    """Dense-grid proxy for the minimax over the continuous interval (grid far denser than K^2 => gap to the true value is negligible)."""
    x = np.linspace(I_LO, I_HI, n_grid)
    return poly_minimax_error(x, target(x), deg)


def rational_witness(x: np.ndarray, y: np.ndarray, m_terms: int) -> tuple[float, float, int]:
    """Constructive rational witness from AAA capped at m_terms. Returns (discrete error, error on a dense grid over the window, actual terms)."""
    r = AAA(x, y, rtol=0.0, max_terms=m_terms)
    e_disc = float(np.max(np.abs(r(x) - y)))
    xd = np.linspace(I_LO, I_HI, 40_000)
    e_cont = float(np.max(np.abs(r(xd) - target(xd))))
    return e_disc, e_cont, int(len(r.support_points))


def rational_witness_composite(x: np.ndarray, y: np.ndarray, budget: int) -> dict:
    """Composite constructive witness: min discrete error over every rational function reachable within budget B.

    Candidates: (1) AAA(max_terms=m'), dof 2m'-1 <= B (greedy interpolation, built on the discrete set);
                (2) BRASIL (type (d,d)), dof 2d+1 <= B (near-minimax on the continuous window, evaluated on
                    the discrete set; high orders break down numerically at the kink, skipped via try/except).
    Validity of the witness: the error of any concrete rational function is an upper bound on the optimal
    rational error, and the min over such upper bounds is still an upper bound.
    """
    cands: list[tuple[str, int, float]] = []
    for mp in range(2, (budget + 1) // 2 + 1):          # AAA: dof = 2mp-1
        try:
            r = AAA(x, y, rtol=0.0, max_terms=mp)
            cands.append((f"aaa{mp}", 2 * mp - 1, float(np.max(np.abs(r(x) - y)))))
        except Exception:
            pass
    try:
        import baryrat  # only available under uv run --with baryrat; absence is not blocking
        for d in range(1, (budget - 1) // 2 + 1):        # BRASIL: dof = 2d+1
            try:
                rb = baryrat.brasil(target, (I_LO, I_HI), d, tol=1e-4)
                cands.append((f"brasil{d}", 2 * d + 1, float(np.max(np.abs(rb(x) - y)))))
            except Exception:
                continue                                  # a failure at one order does not imply failure at higher orders (same convention as the money figure)
    except ImportError:
        pass
    best = min(cands, key=lambda c: c[2])
    return {"err": best[2], "witness": best[0], "dof": best[1],
            "n_candidates": len(cands)}


def main() -> None:
    rng_info: dict = {"r": R, "lam0": LAM0, "beta": BETA}
    results: dict = {"meta": rng_info, "EA": [], "EB": [], "EC": []}

    # ---------- E-A: budget sweep, N fixed and large ----------
    N_BIG = 300_000
    x_big = cycle_eigs_in_window(N_BIG)
    y_big = target(x_big)
    print(f"[E-A] N={N_BIG}, eigs in window = {len(x_big)}")
    for B in (5, 9, 13, 17, 21, 25, 29):
        K = B - 1                       # poly dof K+1 = B
        m = (B + 1) // 2                # rational dof 2m-1 = B
        e_pd = poly_minimax_error(x_big, y_big, K)
        e_pc = continuous_reference(K)
        wit = rational_witness_composite(x_big, y_big, B)
        # monotone envelope: a larger budget must not be worse (a small-budget witness stays legal at a larger budget)
        if results["EA"] and results["EA"][-1]["rat_disc"] < wit["err"]:
            wit = {**wit, "err": results["EA"][-1]["rat_disc"],
                   "witness": results["EA"][-1]["rat_witness"] + "(envelope)"}
        row = {"budget": B, "K": K, "m": m,
               "poly_disc": e_pd, "poly_cont": e_pc,
               "poly_disc_times_K": e_pd * K,
               "rat_disc": wit["err"], "rat_witness": wit["witness"],
               "beta_asymptote": BETA * R / K,
               "proven_floor": C0 * R / K,
               "ratio_disc_over_cont": e_pd / e_pc if e_pc > 0 else None,
               "sep_factor": e_pd / wit["err"] if wit["err"] > 0 else None}
        results["EA"].append(row)
        print(f"  B={B:2d} K={K:2d} m={m}  poly_disc={e_pd:.4e} (K*e={e_pd*K:.4f}, "
              f"floor(proven)={C0*R/K:.4f}, disc/cont={row['ratio_disc_over_cont']:.3f})  "
              f"rat={wit['err']:.3e} [{wit['witness']}]  sep x={row['sep_factor']:.3g}")

    # ---------- E-B: interpolation collapse, K fixed, sweep N ----------
    K_FIX = 12
    e_cont_ref = continuous_reference(K_FIX)
    print(f"[E-B] K={K_FIX}, continuous ref = {e_cont_ref:.4e}")
    for N in (16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1024, 2048,
              4096, 16384, 65536, 262144):
        x = cycle_eigs_in_window(N)
        if len(x) == 0:
            continue
        e_pd = poly_minimax_error(x, target(x), K_FIX) if len(x) > 1 else 0.0
        results["EB"].append({"N": N, "eigs_in_window": len(x),
                              "poly_disc": e_pd, "frac_of_cont": e_pd / e_cont_ref})
        print(f"  N={N:6d} (#eig={len(x):5d})  e_disc={e_pd:.4e}  "
              f"({100*e_pd/e_cont_ref:.1f}% of continuous)")

    # ---------- E-C: transfer threshold N*(K) vs K^2 / K^3 ----------
    for K in (4, 8, 16, 24):
        e_ref = continuous_reference(K)
        lo, hi = K + 2, 2_000_000
        # monotonicity holds approximately; bisect for the smallest N with e_disc >= 0.9 e_ref
        while lo < hi:
            mid = (lo + hi) // 2
            x = cycle_eigs_in_window(mid)
            e = poly_minimax_error(x, target(x), K) if len(x) > K + 1 else 0.0
            if e >= 0.9 * e_ref:
                hi = mid
            else:
                lo = mid + 1
        results["EC"].append({"K": K, "N_star": lo, "N_star_over_K2": lo / K**2,
                              "N_star_over_K3": lo / K**3})
        print(f"[E-C] K={K:2d}  N*={lo}  N*/K^2={lo/K**2:.2f}  N*/K^3={lo/K**3:.3f}")

    with open(OUT / "discrete_sep_check.json", "w") as f:
        json.dump(results, f, indent=1, ensure_ascii=False)
    print(f"saved {OUT/'discrete_sep_check.json'}")

    # ---------- figure ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        ea = results["EA"]
        Bs = [r["budget"] for r in ea]
        axes[0].semilogy(Bs, [r["poly_disc"] for r in ea], "o-", label="poly (discrete minimax, LP)")
        axes[0].semilogy(Bs, [r["beta_asymptote"] for r in ea], "k:", label=r"asymptote $\beta r/K$ (V–C 1985)")
        axes[0].semilogy(Bs, [r["proven_floor"] for r in ea], "k--", label=r"proven floor $\frac{\sqrt2-1}{4}\,r/K$ (Bernstein 1914)")
        axes[0].semilogy(Bs, [r["rat_disc"] for r in ea], "s-", label="rational (AAA/BRASIL witness)")
        axes[0].set_xlabel("parameter budget B"); axes[0].set_ylabel("sup error on spectrum")
        axes[0].set_title(f"E-A: budget scaling on $C_N$, N={N_BIG:,}")
        axes[0].legend(fontsize=8)

        eb = results["EB"]
        axes[1].semilogx([r["N"] for r in eb], [r["frac_of_cont"] for r in eb], "o-")
        axes[1].axhline(1.0, color="k", ls=":", lw=1)
        axes[1].axhline(0.9, color="r", ls="--", lw=1, label="0.9 transfer threshold")
        axes[1].set_xlabel("cycle size N"); axes[1].set_ylabel("discrete / continuous error")
        axes[1].set_title(f"E-B: interpolation collapse → plateau (K={K_FIX})")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / "discrete_sep_check.png", dpi=150)
        print(f"saved {OUT/'discrete_sep_check.png'}")
    except Exception as e:  # a missing matplotlib must not block the numerical conclusions
        print(f"[warn] plot skipped: {e}")


if __name__ == "__main__":
    main()
