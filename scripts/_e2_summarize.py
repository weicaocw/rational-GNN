#!/usr/bin/env python
"""Summarize the E2 (graph_filter) results: per graph x family x delta, the error ratio
= (1-R^2 of the best polynomial) / (1-R^2 of the rational head).

Error = 1-R^2. The best polynomial is the largest R^2 among cheb/bernnet/gpr/jacobi (under
the closed-form optimum these should agree bit for bit).
Usage: uv run python scripts/_e2_summarize.py minesweeper chameleon squirrel
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POLY = ["cheb", "bernnet", "gpr", "jacobi"]


def err(r2):
    return max(1.0 - r2, 1e-12)


def main():
    graphs = sys.argv[1:] or ["minesweeper", "chameleon", "squirrel"]
    for g in graphs:
        p = ROOT / "outputs" / f"graph_filter_{g}.json"
        if not p.exists():
            print(f"[{g}] missing artifact {p}")
            continue
        d = json.loads(p.read_text())
        agg, deltas = d["agg"], [str(x) for x in d["deltas"]]
        print(f"\n===== {g}  (n={d['n']}, {d['coeffs']} params, seeds={d['seeds']}) =====")
        # basis-independence self-check: are the four polynomial R^2 values bit-identical?
        maxdiff = 0.0
        for fam in agg:
            for dl in agg[fam]:
                vals = [agg[fam][dl][m][0] for m in POLY]
                maxdiff = max(maxdiff, max(vals) - min(vals))
        print(f"  [basis independence] max spread of R² across the four bases = {maxdiff:.2e}")
        hdr = "  family\\δ  " + "".join(f"{dl:>10s}" for dl in deltas)
        print(hdr)
        for fam in ["band", "multiband", "reso"]:
            if fam not in agg:
                continue
            cells = []
            for dl in deltas:
                e = agg[fam][dl]
                ra = err(e["aaa_pr"][0])
                rp = min(err(e[m][0]) for m in POLY)  # best polynomial = smallest error
                cells.append(f"{rp/ra:>9.1f}x")
            print(f"  {fam:10s}" + "".join(cells))
        # Gate B (the δ <= 0.05 segment): take each family's ratio at δ = 0.05; >= 10x counts as a hit
        print("  [Gate B] δ=0.05 error ratio: ", end="")
        for fam in ["band", "multiband", "reso"]:
            if fam not in agg:
                continue
            e = agg[fam]["0.05"]
            ra = err(e["aaa_pr"][0])
            rp = min(err(e[m][0]) for m in POLY)
            r = rp / ra
            print(f"{fam}={r:.1f}x{'✓' if r >= 10 else '✗'} ", end="")
        print(f"-> passed={d['gate_b']['passed']}/3")


if __name__ == "__main__":
    main()
