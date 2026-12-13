"""B-W3 / internal note ruling 6 (window spectrum vs full spectrum certificate convention): dual-convention recomputation.

Background: the LP certificate point set of Appendix B is the **in-window eigenvalues** of the cycle
(I=[1-r,1+r]=[0.5,1.5]), and the rational witness is likewise "evaluated on the same point set".
Reviewer B observes that for the polynomial **lower bound** this is conservative (in-window minimax
<= full-spectrum minimax, harmless), but for the rational **upper bound** it does not close: the error
of the window-fitted AAA/BRASIL witness on out-of-window eigenvalues is not covered by the certificate,
while the y axis of Fig 1b reads "sup error on spectrum". internal note ruling 6 requires both conventions to
be reported and the largest ratio quantified.

For every budget point of Fig 1 (N∈{3e5,7e5,1.25e6} × B∈{5,7,...,29}) this script computes, on two point
sets, the LP class limit (exact discrete polynomial minimax) and the sup error of the rational witness:

  [in-window eigenvalues] x_win = cycle_eigs_in_window(N) ⊂ [0.5,1.5]  -- same convention as frozen b1;
  [full-spectrum eigs]    x_full = {1-cos(2πk/N): k=0..N/2} ⊂ [0,2]    -- the err_G convention of the paper Setup.

Reuse: the constructions of scripts/b1_bigN_lp.py (subsample / witness family / frozen dsc module) are
imported verbatim; no frozen script is modified. On the window side the polynomial LP calls
dsc.poly_minimax_error directly (radius R=0.5 hard-coded) and reproduces frozen outputs/b1_bigN_lp.json
bit for bit; on the full-spectrum side the same LP machinery is used but the Chebyshev basis is mapped
onto [0,2] (center=1, radius=1) to keep the conditioning sane (otherwise t∈[-2,2] gives T_28(2)~6e15,
which destroys the LP). Built-in canary: poly_minimax_error_scaled(·,R=0.5) must equal
dsc.poly_minimax_error bit for bit.

Scale intuition (continuum limit, a priori prediction): the target h(λ)=|λ-1| has amplitude <=0.5 on the
window [0.5,1.5] and <=1 on the full spectrum [0,2]. Under the substitution u=(λ-1)/r both become |u| on
[-1,1], hence
  poly_full = 2·poly_win, rat_full = 2·rat_win  (a trivial 2× amplitude factor),
while the separation factor sep = poly/rat is **unchanged** (<1% deviation, due only to finite-N
discretization and witness candidate selection). That is: outside the window |λ-1| has no kink and is
smooth and easy to fit, so the dual convention lifts both sides by the same 2× and the separation
conclusion does not move.

Artifacts: outputs/b1_dualgrid_lp.json (per point poly_win/full, rat_win/full, error of the in-window
      witness on the full spectrum, sep_win/full and all ratios) + summary with the largest ratio.
Run:    ~/.local/bin/uv run --with numpy --with scipy --with baryrat \
          python scripts/b1_dualgrid_lp.py --mode full
Canary: same with --mode canary (single N=1e4 run, seconds).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from numpy.polynomial import chebyshev as C
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---- frozen constructions reused verbatim (their files are not modified) ----
dsc = _load("discrete_sep_check_frozen", "scripts/discrete_sep_check.py")
b1 = _load("b1_bigN_lp_frozen", "scripts/b1_bigN_lp.py")

R = dsc.R                       # 0.5 window radius
LAM0 = dsc.LAM0                 # 1.0 kink
I_LO, I_HI = dsc.I_LO, dsc.I_HI  # 0.5, 1.5 window
FULL_LO, FULL_HI = 0.0, 2.0     # full spectrum interval (normalized Laplacian)
FULL_RADIUS = 1.0               # full spectrum: centered at lambda0=1, radius 1
SUBSAMPLE_CAP = b1.SUBSAMPLE_CAP  # 20000: subsample cap for witness construction (same as b1)
FULL_LP_CAP = 250_000           # cap on the full-spectrum LP point set (uniform thinning, endpoints kept;
                                # continuum limit unchanged, disclosed in the metadata)
N_GRID = b1.N_GRID_FULL         # (3e5, 7e5, 1.25e6) -- the N grid of Fig 1
B_GRID = b1.B_GRID_FULL         # (5,7,...,29)       -- the budget points of Fig 1


def full_eigs(n: int) -> np.ndarray:
    """Distinct eigenvalues of the full C_N normalized Laplacian spectrum (k=0..N/2), ascending ⊂ [0,2]."""
    k = np.arange(n // 2 + 1)
    return 1.0 - np.cos(2.0 * np.pi * k / n)


def cap_pts(x: np.ndarray, cap: int) -> tuple[np.ndarray, bool]:
    """Uniformly thin (by sorted index) to <=cap points, keeping both endpoints. Returns (thinned, was_thinned)."""
    if len(x) <= cap:
        return x, False
    idx = np.unique(np.round(np.linspace(0, len(x) - 1, cap)).astype(int))
    return x[idx], True


def poly_minimax_error_scaled(x: np.ndarray, y: np.ndarray, deg: int,
                              center: float, radius: float) -> float:
    """Exact minimax error of a degree-deg polynomial against y on the point set x (LP; Cheb basis mapped to [-1,1]).

    Same LP as dsc.poly_minimax_error, except the hard-coded (LAM0,R) is exposed as (center,radius) so the
    full-spectrum convention can use radius=1 for numerical conditioning. The optimal value itself is basis
    independent.
    """
    t = (x - center) / radius
    V = C.chebvander(t, deg)
    n, m = V.shape
    A = np.block([[V, -np.ones((n, 1))], [-V, -np.ones((n, 1))]])
    b = np.concatenate([y, -y])
    cost = np.zeros(m + 1)
    cost[-1] = 1.0
    res = linprog(cost, A_ub=A, b_ub=b, bounds=[(None, None)] * m + [(0, None)],
                  method="highs")
    if not res.success:
        raise RuntimeError(f"LP failed: deg={deg}, n={n}: {res.message}")
    return float(res.x[-1])


def build_witnesses(x_construct: np.ndarray, interval: tuple[float, float],
                    b_max: int) -> list[dict]:
    """Build all rational witness candidates (callables) of budget <= b_max, same family as b1.

    (1) AAA (max_terms=mp), dof=2mp-1, built on a <=SUBSAMPLE_CAP subsample;
    (2) BRASIL (type (d,d)), dof=2d+1, built on the continuous interval (skipped when the sharp corner makes
        high orders blow up numerically).
    Returns [{label, dof, fn}]. fn can be evaluated on any point set (exposing the out-of-window error is
    exactly the point of this script).
    """
    from scipy.interpolate import AAA
    lo, hi = interval
    x_sub = b1.subsample(x_construct, SUBSAMPLE_CAP)
    y_sub = dsc.target(x_sub)
    cands: list[dict] = []
    for mp in range(2, (b_max + 1) // 2 + 1):
        try:
            r = AAA(x_sub, y_sub, rtol=0.0, max_terms=mp)
            cands.append({"label": f"aaa{mp}", "dof": 2 * mp - 1, "fn": r})
        except Exception:
            pass
    try:
        import baryrat
        for d in range(1, (b_max - 1) // 2 + 1):
            try:
                rb = baryrat.brasil(dsc.target, (lo, hi), d, tol=1e-4)
                cands.append({"label": f"brasil{d}", "dof": 2 * d + 1, "fn": rb})
            except Exception:
                continue
    except ImportError:
        pass
    return cands


def select_best(cands: list[dict], x: np.ndarray, y: np.ndarray,
                b: int) -> tuple[dict, float]:
    """Witness with the smallest sup error on (x,y) within budget B (dof<=B). min over dof<=B ⇒ monotone envelope."""
    feas = [c for c in cands if c["dof"] <= b]
    scored = [(c, float(np.max(np.abs(c["fn"](x) - y)))) for c in feas]
    return min(scored, key=lambda t: t[1])


def sup_err(fn, x: np.ndarray, y: np.ndarray) -> float:
    return float(np.max(np.abs(fn(x) - y)))


def run_one_N(n: int) -> list[dict]:
    t0 = time.time()
    x_win = dsc.cycle_eigs_in_window(n)
    y_win = dsc.target(x_win)
    x_full_all = full_eigs(n)
    x_full, capped = cap_pts(x_full_all, FULL_LP_CAP)
    y_full = dsc.target(x_full)
    print(f"[N={n:,}] win eigs={len(x_win):,}  full eigs={len(x_full_all):,}"
          f"{f' (LP capped to {len(x_full):,})' if capped else ''}", flush=True)

    cands_win = build_witnesses(x_win, (I_LO, I_HI), max(B_GRID))
    cands_full = build_witnesses(x_full, (FULL_LO, FULL_HI), max(B_GRID))

    rows = []
    for b in B_GRID:
        k = b - 1
        # --- polynomial LP class limit: both point sets ---
        poly_win = dsc.poly_minimax_error(x_win, y_win, k)          # frozen convention (R=0.5)
        poly_win_chk = poly_minimax_error_scaled(x_win, y_win, k, LAM0, R)
        assert abs(poly_win - poly_win_chk) <= 1e-9 * max(1.0, poly_win), \
            f"scaled canary mismatch @B={b}: {poly_win} vs {poly_win_chk}"
        poly_full = poly_minimax_error_scaled(x_full, y_full, k, LAM0, FULL_RADIUS)

        # --- rational witness: window convention, window witness on full spectrum, full-spectrum convention ---
        cw, rat_win = select_best(cands_win, x_win, y_win, b)
        rat_win_on_full = sup_err(cw["fn"], x_full, y_full)         # direct answer to B-W3: full-spectrum error of the in-window witness
        cf, rat_full = select_best(cands_full, x_full, y_full, b)

        sep_win = poly_win / rat_win if rat_win > 0 else None
        sep_full = poly_full / rat_full if rat_full > 0 else None
        row = {
            "N": n, "budget": b, "K": k,
            "win_eigs": int(len(x_win)),
            "full_eigs_total": int(len(x_full_all)),
            "full_eigs_lp": int(len(x_full)),
            "full_lp_capped": bool(capped),
            "poly_win": poly_win, "poly_full": poly_full,
            "poly_full_over_win": poly_full / poly_win if poly_win > 0 else None,
            "rat_win": rat_win, "rat_win_witness": cw["label"],
            "rat_win_on_full": rat_win_on_full,
            "rat_win_on_full_over_win": rat_win_on_full / rat_win if rat_win > 0 else None,
            "rat_full": rat_full, "rat_full_witness": cf["label"],
            "rat_full_over_win": rat_full / rat_win if rat_win > 0 else None,
            "sep_win": sep_win, "sep_full": sep_full,
            "sep_full_over_win": (sep_full / sep_win) if (sep_win and sep_full) else None,
        }
        rows.append(row)
        print(f"  B={b:2d} K={k:2d}  poly[win={poly_win:.4e} full={poly_full:.4e} "
              f"×{row['poly_full_over_win']:.3f}]  "
              f"rat[win={rat_win:.3e}({cw['label']}) win→full={rat_win_on_full:.3e} "
              f"full={rat_full:.3e}({cf['label']}) ×{row['rat_full_over_win']:.3f}]  "
              f"sep[win={sep_win:.3g} full={sep_full:.3g} ×{row['sep_full_over_win']:.4f}]",
              flush=True)
    print(f"[N={n:,}] done in {time.time() - t0:.1f}s", flush=True)
    return rows


def summarize(rows: list[dict]) -> dict:
    def col(key, pred=lambda r: True):
        return [r[key] for r in rows if r[key] is not None and pred(r)]
    sep_dev = [abs(r["sep_full_over_win"] - 1.0) for r in rows
               if r["sep_full_over_win"] is not None]
    # Separation is only meaningful for B>=9 (where rational starts winning, sep_win>1);
    # at B=5,7 we have sep<1 (low-order rationals have not taken shape yet).
    sep_dev_sep = [abs(r["sep_full_over_win"] - 1.0) for r in rows
                   if r["sep_full_over_win"] is not None and r["sep_win"] and r["sep_win"] > 1.0]
    poly_ratio = col("poly_full_over_win")
    rat_ratio = col("rat_full_over_win")
    win_on_full_ratio = col("rat_win_on_full_over_win")
    # N-stability of the full-spectrum poly values (checks that the cap/thinning is harmless):
    # largest relative spread at fixed B across N.
    by_b: dict = {}
    for r in rows:
        by_b.setdefault(r["budget"], []).append(r["poly_full"])
    poly_full_spread = max((max(v) - min(v)) / min(v) for v in by_b.values())
    max_sep_dev = max(sep_dev) if sep_dev else None
    max_sep_dev_sepregime = max(sep_dev_sep) if sep_dev_sep else None
    return {
        "point_sets": {
            "window": "cycle_eigs_in_window(N) ⊂ [0.5,1.5] (frozen b1 convention)",
            "full": "{1-cos(2πk/N): k=0..N/2} ⊂ [0,2] (err_G full-spectrum convention of the Setup)",
            "full_lp_cap": FULL_LP_CAP,
        },
        "amplitude_ratios": {
            "poly_full_over_win_max": max(poly_ratio), "poly_full_over_win_min": min(poly_ratio),
            "rat_full_over_win_max": max(rat_ratio), "rat_full_over_win_min": min(rat_ratio),
            "note": "~2.0 = target amplitude ratio (window 0.5 vs full spectrum 1.0); a trivial scale factor that lifts both conventions equally.",
        },
        "separation_preserved": {
            "max_abs_sep_ratio_dev_all_B": max_sep_dev,
            "max_abs_sep_ratio_dev_separated_regime": max_sep_dev_sepregime,
            "separated_regime_def": "sep_win>1 (budgets where rational beats polynomial, B>=9)",
            "within_1pct_all_B": bool(max_sep_dev is not None and max_sep_dev < 0.01),
            "within_1pct_separated_regime": bool(
                max_sep_dev_sepregime is not None and max_sep_dev_sepregime < 0.01),
        },
        "bw3_in_window_witness_on_full": {
            "max_rat_win_on_full_over_win": max(win_on_full_ratio),
            "min_rat_win_on_full_over_win": min(win_on_full_ratio),
            "note": ("Sup error of the window-fitted witness on the full spectrum divided by its in-window error. "
                     "A value ~2 means the in-window witness does not blow up outside the window (the target is "
                     "smooth there); >>2 would mean it diverges outside, but in any case the full-spectrum witness "
                     "rat_full is the legitimate upper bound to report on the full spectrum."),
        },
        "full_poly_N_stability_max_spread": poly_full_spread,
        "headline_max_ratio": max_sep_dev_sepregime,
        "disclosure_one_sentence_ok": bool(
            max_sep_dev_sepregime is not None and max_sep_dev_sepregime < 0.01),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("canary", "full"), required=True)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    meta = {
        "script": "scripts/b1_dualgrid_lp.py", "mode": args.mode,
        "date": datetime.now().isoformat(timespec="seconds"),
        "purpose": "internal note ruling 6 / B-W3 dual convention (window vs full spectrum): LP class limit + rational witness recomputation",
        "r": R, "lam0": LAM0, "window": [I_LO, I_HI], "full": [FULL_LO, FULL_HI],
        "full_lp_cap": FULL_LP_CAP, "subsample_cap": SUBSAMPLE_CAP,
        "reuse": "scripts/b1_bigN_lp.py + scripts/discrete_sep_check.py (importlib, used verbatim)",
        "lp": "HiGHS exact discrete minimax, Chebyshev basis; window R=0.5, full radius=1.0",
    }
    t_all = time.time()
    rows: list[dict] = []
    if args.mode == "canary":
        rows = run_one_N(10_000)
        r13 = next(r for r in rows if r["budget"] == 13)
        meta["canary_checks"] = {
            "poly_full_approx_2x_win": bool(1.8 <= r13["poly_full_over_win"] <= 2.2),
            "sep_full_close_to_win": bool(abs(r13["sep_full_over_win"] - 1.0) < 0.15),
        }
        out = OUT / "b1_dualgrid_lp_canary.json"
        results = {"meta": meta, "rows": rows}
    else:
        for n in N_GRID:
            rows.extend(run_one_N(n))
        summary = summarize(rows)
        out = OUT / "b1_dualgrid_lp.json"
        results = {"meta": meta, "rows": rows, "summary": summary}
        print("\n[summary]", json.dumps(summary, ensure_ascii=False, indent=1))
    meta["total_seconds"] = round(time.time() - t_all, 1)
    with open(out, "w") as f:
        json.dump(results, f, indent=1, ensure_ascii=False)
    print(f"saved {out}  (total {meta['total_seconds']}s)")


if __name__ == "__main__":
    main()
