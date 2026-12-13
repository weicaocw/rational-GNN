#!/usr/bin/env python3
"""Independent LP certification of the explicit Bernstein-type bound used in
Step 4 of Theorem 1:  E_{2n}(|x|; [-1,1]) > [4(1+sqrt2)(2n-1)]^{-1}.

Method: exact discrete-minimax LP (same protocol as App B) on a dense Chebyshev
grid.  The grid minimax E_grid = min_p max_{grid} |p - |x|| lower-bounds the
continuous minimax (same polynomial, fewer points), so E_grid > bound certifies
the continuous inequality.  Chebyshev basis for conditioning; HiGHS solver.

Covers every even degree 2n in {2,...,224} (every degree at which the
inequality is invoked anywhere in the paper, through the B*~224 crossover of
Remark 1).  Output: outputs/bernstein_lp_check.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial import chebyshev as C
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parent.parent
GRID = 20001  # Chebyshev points on [-1,1]


def discrete_minimax_error(K: int, x: np.ndarray, y: np.ndarray) -> float:
    """Exact minimax error of degree-K polynomials on the grid (LP, HiGHS)."""
    V = C.chebvander(x, K)  # (n, K+1), well-conditioned
    n = len(x)
    # variables: c (K+1), t;  minimize t  s.t.  +-(V c - y) <= t
    A = np.hstack([np.vstack([V, -V]), -np.ones((2 * n, 1))])
    b = np.concatenate([y, -y])
    cost = np.zeros(K + 2)
    cost[-1] = 1.0
    res = linprog(cost, A_ub=A, b_ub=b, bounds=[(None, None)] * (K + 2),
                  method="highs")
    assert res.status == 0, f"LP failed at K={K}: {res.message}"
    return float(res.x[-1])


def main() -> None:
    j = np.arange(GRID)
    x = np.cos(np.pi * j / (GRID - 1))  # Chebyshev-extrema grid, includes 0,+-1
    y = np.abs(x)
    rows = []
    for two_n in range(2, 225, 2):
        e_grid = discrete_minimax_error(two_n, x, y)
        bound = 1.0 / (4.0 * (1.0 + math.sqrt(2.0)) * (two_n - 1))
        rows.append({
            "degree_2n": two_n,
            "E_grid": e_grid,
            "bound": bound,
            "ratio": e_grid / bound,
            "certified": bool(e_grid > bound),
        })
        print(f"2n={two_n:3d}  E_grid={e_grid:.6e}  bound={bound:.6e}  "
              f"ratio={e_grid/bound:.4f}  {'OK' if e_grid > bound else 'FAIL'}")
    min_row = min(rows, key=lambda r: r["ratio"])
    out = {
        "what": "LP certification of E_{2n}(|x|) > [4(1+sqrt2)(2n-1)]^{-1}",
        "grid": f"{GRID}-point Chebyshev-extrema grid on [-1,1]",
        "direction": "grid minimax <= continuous minimax, so grid>bound certifies",
        "rows": rows,
        "all_certified": all(r["certified"] for r in rows),
        "min_ratio": min_row["ratio"],
        "min_ratio_at_degree": min_row["degree_2n"],
    }
    dest = ROOT / "outputs" / "bernstein_lp_check.json"
    dest.write_text(json.dumps(out, indent=1))
    print(f"\nall certified: {out['all_certified']}; "
          f"min ratio {out['min_ratio']:.4f} at 2n={out['min_ratio_at_degree']}")
    print(f"saved {dest}")


if __name__ == "__main__":
    main()
