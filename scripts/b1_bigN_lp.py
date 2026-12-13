"""B1 (internal note §3): large-N LP solid line.

Spec (internal note pre-registration): N grid {3e5, 7e5, 1.25e6}; for every odd budget B∈{5,7,...,29} output
  - the exact discrete minimax class limit (HiGHS LP, Chebyshev basis; ~4.2e5 rows × <=30 columns at N=1.25e6);
  - the constructive rational witness: **built on a <=2e4 subsample (AAA) / on the continuous interval
    (BRASIL), with the sup evaluated on all in-window eigenvalues** (the all-point sup of any concrete
    rational function is a valid upper bound on the class infimum);
  - per-B density decision fields (Example 1 / ex:cycle): the C_N spectrum is (2π/N)-dense, so the Thm 1
    hypothesis reads η <= c0·r/(40K²) ⟺ N >= 80πK²/(c0·r) = 4854.06...K² (integer-safe: N >= 4855K²).

Gate (internal note B1 gate): the LP floors of the three N tiers differ by <5% at every B, and N=7e5 covers K=12
while N=1.25e6 covers K=16 (⇒ the solid region of Fig 1b reaches the experiment budget B=13, up to B=17).
Claim cap (mandatory fix 14): only "the non-vacuous region of the theorem is swallowed by measurement on an
explicit graph family" may be written; "theory covers the (real-graph) experiments" is strictly forbidden.

Frozen guard: this script **does not modify** scripts/discrete_sep_check.py; its LP/spectrum constructions
are reused verbatim via importlib (guaranteeing the same convention as outputs/discrete_sep_check.json),
and no existing artifact is touched.

Modes:
  --mode canary : end-to-end single budget B=13 at N=1e4 (field/magnitude canary)
  --mode repro  : N=3e5, B∈{5,9,...,29}, compared row by row against the existing EA (per-item diffs printed)
  --mode full   : full 3×N × 13×B run + gate decision + Fig 1b candidate plot

Artifacts: outputs/b1_bigN_lp_canary.json / b1_bigN_lp_repro3e5.json /
      b1_bigN_lp.json + b1_bigN_lp.png (all new files; no existing artifact is overwritten)
Run: ./.venv/bin/python scripts/b1_bigN_lp.py --mode canary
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

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"

# ---- constructions of the frozen script reused (its file and its defaults are left untouched) ----
_spec = importlib.util.spec_from_file_location(
    "discrete_sep_check_frozen", ROOT / "scripts" / "discrete_sep_check.py")
dsc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dsc)

HYP_COEF = 80.0 * math.pi / (dsc.C0 * dsc.R)   # = 4854.0616... (Example 1)
HYP_COEF_INT = 4855                            # integer-safe constant used in the paper
SUBSAMPLE_CAP = 20_000                         # internal note: witness built on a <=2e4 subsample
N_GRID_FULL = (300_000, 700_000, 1_250_000)
B_GRID_FULL = tuple(range(5, 30, 2))           # every odd B ∈ {5..29}
B_GRID_EA = (5, 9, 13, 17, 21, 25, 29)         # old EA grid (used for cross-checking)


def subsample(x: np.ndarray, cap: int = SUBSAMPLE_CAP) -> np.ndarray:
    """Uniformly thin to <=cap points, keeping both endpoints (construction grid; the sup is always taken over all points)."""
    if len(x) <= cap:
        return x
    idx = np.unique(np.round(np.linspace(0, len(x) - 1, cap)).astype(int))
    return x[idx]


def candidate_witnesses(x_full: np.ndarray, y_full: np.ndarray,
                        b_max: int) -> list[dict]:
    """Build, once, all rational witness candidates of budget <= b_max; the sup is evaluated on all points.

    Same candidate family as rational_witness_composite in the frozen script:
      AAA(max_terms=mp), dof=2mp-1 -- built on a <=2e4 subsample (large-N convention, internal note);
      BRASIL(type (d,d)), dof=2d+1 -- built on the continuous window (N independent), skipped when high orders break down.
    """
    from scipy.interpolate import AAA
    x_sub = subsample(x_full)
    y_sub = dsc.target(x_sub)
    cands: list[dict] = []
    for mp in range(2, (b_max + 1) // 2 + 1):
        try:
            r = AAA(x_sub, y_sub, rtol=0.0, max_terms=mp)
            cands.append({"witness": f"aaa{mp}", "dof": 2 * mp - 1,
                          "err": float(np.max(np.abs(r(x_full) - y_full)))})
        except Exception:
            pass
    try:
        import baryrat
        for d in range(1, (b_max - 1) // 2 + 1):
            try:
                rb = baryrat.brasil(dsc.target, (dsc.I_LO, dsc.I_HI), d, tol=1e-4)
                cands.append({"witness": f"brasil{d}", "dof": 2 * d + 1,
                              "err": float(np.max(np.abs(rb(x_full) - y_full)))})
            except Exception:
                continue
    except ImportError:
        pass
    return cands


def density_fields(n: int, k: int) -> dict:
    """Per-B density decision fields of Example 1."""
    eta = 2.0 * math.pi / n                       # (2π/N)-density of the C_N spectrum
    eta_req = dsc.C0 * dsc.R / (40.0 * k * k)      # Thm 1: η <= c0 r / (40 K²)
    n_req = HYP_COEF * k * k
    return {
        "eta": eta,
        "eta_required": eta_req,
        "N_required_exact": n_req,
        "N_required_int": HYP_COEF_INT * k * k,
        "hypothesis_holds": bool(n >= n_req),
    }


def run_one_N(n: int, budgets: tuple[int, ...], poly_cont_cache: dict) -> list[dict]:
    t0 = time.time()
    x = dsc.cycle_eigs_in_window(n)
    y = dsc.target(x)
    print(f"[N={n:,}] eigs in window = {len(x):,} (LP rows = {2 * len(x):,})",
          flush=True)
    tw = time.time()
    cands = candidate_witnesses(x, y, max(budgets))
    t_wit = time.time() - tw
    n_sub = min(len(x), SUBSAMPLE_CAP)
    rows = []
    for b in budgets:
        k = b - 1
        m = (b + 1) // 2
        t1 = time.time()
        e_pd = dsc.poly_minimax_error(x, y, k)
        t_lp = time.time() - t1
        if k not in poly_cont_cache:
            poly_cont_cache[k] = dsc.continuous_reference(k)
        e_pc = poly_cont_cache[k]
        feas = [c for c in cands if c["dof"] <= b]
        best = min(feas, key=lambda c: c["err"])  # min over dof<=B ⇒ automatically a monotone envelope
        dens = density_fields(n, k)
        floor = dsc.C0 * dsc.R / (3.0 * k)
        row = {"N": n, "budget": b, "K": k, "m": m,
               "eigs_in_window": int(len(x)),
               "poly_disc": e_pd, "poly_cont": e_pc,
               "poly_disc_times_K": e_pd * k,
               "rat_disc": best["err"], "rat_witness": best["witness"],
               "rat_dof": best["dof"],
               "witness_constructed_on": int(n_sub),
               "witness_evaluated_on": int(len(x)),
               "beta_asymptote": dsc.BETA * dsc.R / k,
               "proven_floor": floor,
               "floor_certified_by_LP": bool(e_pd >= floor),
               "ratio_disc_over_cont": e_pd / e_pc if e_pc > 0 else None,
               "sep_factor": e_pd / best["err"] if best["err"] > 0 else None,
               "lp_seconds": round(t_lp, 3),
               **dens}
        rows.append(row)
        print(f"  B={b:2d} K={k:2d}  poly_disc={e_pd:.6e} (K·e={e_pd * k:.4f}, "
              f"disc/cont={row['ratio_disc_over_cont']:.6f})  "
              f"rat={best['err']:.3e} [{best['witness']}]  "
              f"sep×={row['sep_factor']:.3g}  hyp={'Y' if dens['hypothesis_holds'] else 'n'}"
              f"  lp={t_lp:.1f}s", flush=True)
    print(f"[N={n:,}] done in {time.time() - t0:.1f}s "
          f"(witness set: {len(cands)} cands, {t_wit:.1f}s)", flush=True)
    return rows


def evaluate_gate(rows: list[dict], n_grid, budgets) -> dict:
    by_b = {b: [r for r in rows if r["budget"] == b] for b in budgets}
    spread = {}
    for b, rs in by_b.items():
        vals = [r["poly_disc"] for r in rs]
        spread[b] = (max(vals) - min(vals)) / min(vals)
    max_spread = max(spread.values())
    holds = {(r["N"], r["K"]): r["hypothesis_holds"] for r in rows}
    covers_k12 = bool(holds.get((700_000, 12), False))
    covers_k16 = bool(holds.get((1_250_000, 16), False))
    k_max = {n: int(math.floor(math.sqrt(n / HYP_COEF))) for n in n_grid}
    all_certified = all(r["floor_certified_by_LP"] for r in rows
                        if r["hypothesis_holds"])
    gate_pass = (max_spread < 0.05) and covers_k12 and covers_k16
    return {
        "criterion": "internal note B1: the floors of the three N tiers differ by <5%, and N=7e5 covers K=12, N=1.25e6 covers K=16",
        "floor_spread_by_B": {str(b): spread[b] for b in budgets},
        "max_floor_spread": max_spread,
        "floors_within_5pct": bool(max_spread < 0.05),
        "covers_K12_at_N7e5": covers_k12,
        "covers_K16_at_N1p25e6": covers_k16,
        "K_max_hypothesis_by_N": {str(n): k_max[n] for n in n_grid},
        "solid_region_B_max_by_N": {str(n): 1 + k_max[n] for n in n_grid},
        "thm_floor_leq_LP_wherever_hypothesis_holds": bool(all_certified),
        "gate_pass": bool(gate_pass),
        "capped_claim_zh": ("The non-vacuous region of the theorem is swallowed by measurement on an explicit "
                            "graph family (the C_N of Example 1): the solid line (region where the hypothesis "
                            "holds) reaches the experiment budget B=13 (N=7e5, K<=12) and extends to B=17 "
                            "(N=1.25e6, K<=16); writing it as 'theory covers the (real-graph) experiments' is "
                            "strictly forbidden."),
    }


def make_fig(rows: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    colors = {300_000: "#d62728", 700_000: "#ff7f0e", 1_250_000: "#8c564b"}
    marks = {300_000: "o", 700_000: "^", 1_250_000: "D"}
    for n in N_GRID_FULL:
        rs = [r for r in rows if r["N"] == n]
        bs = [r["budget"] for r in rs]
        ax.semilogy(bs, [r["poly_disc"] for r in rs], marks[n] + "-",
                    color=colors[n], ms=4, lw=1.1,
                    label=f"poly LP class limit, $N={n:,}$")
    rs_big = [r for r in rows if r["N"] == 1_250_000]
    bs = np.array([r["budget"] for r in rs_big], float)
    ax.semilogy(bs, [r["rat_disc"] for r in rs_big], "s--", color="#1f77b4",
                ms=4, lw=1.1, label="rational witness (AAA/BRASIL)")
    bs_d = np.linspace(bs.min(), bs.max(), 200)
    floor_d = dsc.C0 * dsc.R / (3 * (bs_d - 1))
    solid = bs_d <= 17.0
    ax.semilogy(bs_d[solid], floor_d[solid], "-", color="k", lw=1.8,
                label=r"Thm 1 floor $c_0 r/(3K)$, hypothesis holds ($B\leq 17$ at $N{=}1.25{\times}10^6$)")
    ax.semilogy(bs_d[~solid], floor_d[~solid], "-.", color="k", lw=0.8, alpha=0.4,
                label=r"$1/B$ extrapolation beyond $B=17$")
    for bmax, nlab in ((8, r"$N{=}3{\times}10^5$"), (13, r"$N{=}7{\times}10^5$"),
                       (17, r"$N{=}1.25{\times}10^6$")):
        fl = dsc.C0 * dsc.R / (3 * (bmax - 1))
        ax.plot([bmax], [fl], "kv", ms=5)
        ax.annotate(f"{nlab}\n$\\Rightarrow B\\leq{bmax}$", (bmax, fl),
                    textcoords="offset points", xytext=(2, -26), fontsize=6.5)
    ax.semilogy(bs, 8 * np.exp(-np.pi * np.sqrt((bs - 1) / 2)), "k:", lw=1,
                label=r"sharp rate $8e^{-\pi\sqrt{(B-1)/2}}$ (Stahl)")
    ax.axvline(13, color="g", lw=0.9, ls=":", alpha=0.9)
    ax.text(12.7, 1.3e-1, "experiment budget $B{=}13$", color="g",
            fontsize=7.5, ha="right", va="top", rotation=90)
    ax.set_xlabel("parameter budget $B$")
    ax.set_ylabel("sup error on spectrum")
    ax.set_title("B1: Fig 1b candidate — solid (hypothesis-holds) region\n"
                 r"extended to $B\leq 13$ ($N{=}7{\times}10^5$) and $B\leq 17$ ($N{=}1.25{\times}10^6$)",
                 fontsize=9.5)
    ax.set_ylim(bottom=5e-7)
    ax.legend(fontsize=6.4, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    print(f"saved {path}")


def compare_with_frozen(rows: list[dict]) -> dict:
    """repro mode: row-by-row comparison against the EA (N=3e5) block of outputs/discrete_sep_check.json."""
    ea = json.load(open(OUT / "discrete_sep_check.json"))["EA"]
    ea_by_b = {r["budget"]: r for r in ea}
    new_by_b = {r["budget"]: r for r in rows if r["N"] == 300_000}
    cmp: dict = {}
    worst_poly = 0.0
    for b in B_GRID_EA:
        o, nw = ea_by_b[b], new_by_b[b]
        dp = abs(nw["poly_disc"] - o["poly_disc"]) / o["poly_disc"]
        dr = abs(nw["rat_disc"] - o["rat_disc"]) / o["rat_disc"]
        worst_poly = max(worst_poly, dp)
        cmp[str(b)] = {
            "poly_old": o["poly_disc"], "poly_new": nw["poly_disc"],
            "poly_rel_diff": dp,
            "rat_old": o["rat_disc"], "rat_new": nw["rat_disc"],
            "rat_rel_diff": dr,
            "witness_old": o["rat_witness"], "witness_new": nw["rat_witness"],
        }
        print(f"  [repro B={b:2d}] poly rel diff {dp:.2e}  "
              f"rat rel diff {dr:.2e}  witness {o['rat_witness']} -> {nw['rat_witness']}")
    cmp["_summary"] = {
        "max_poly_rel_diff": worst_poly,
        "poly_match_1e-9": bool(worst_poly < 1e-9),
        "note": ("the poly LP must reproduce to machine precision on the same eigenvalue set; a rat difference "
                 "can only come from the construction-grid convention (the new protocol builds AAA on a <=2e4 "
                 "subsample, while BRASIL is built on the continuous interval and should match bit for bit)."),
    }
    return cmp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("canary", "repro", "full"), required=True)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    meta = {"script": "scripts/b1_bigN_lp.py", "mode": args.mode,
            "date": datetime.now().isoformat(timespec="seconds"),
            "r": dsc.R, "lam0": dsc.LAM0, "c0": dsc.C0, "beta": dsc.BETA,
            "hyp_coef_exact": HYP_COEF, "hyp_coef_int": HYP_COEF_INT,
            "witness_protocol": f"construct on <= {SUBSAMPLE_CAP} subsample (AAA) / "
                                "continuous interval (BRASIL); sup evaluated on ALL "
                                "in-window eigenvalues",
            "lp": "HiGHS exact discrete minimax, Chebyshev basis "
                  "(reused verbatim from frozen scripts/discrete_sep_check.py)"}
    results: dict = {"meta": meta, "rows": []}
    cache: dict = {}
    t_all = time.time()

    if args.mode == "canary":
        results["rows"] = run_one_N(10_000, (13,), cache)
        r = results["rows"][0]
        results["canary_checks"] = {
            "expected_eigs_in_window_~N/6": 10_000 // 6,
            "poly_disc_expected_band": [0.0110, 0.0117],
            "poly_disc_in_band": bool(0.0110 <= r["poly_disc"] <= 0.0117),
            "rat_disc_expected_band": [1e-4, 1e-2],
            "rat_disc_in_band": bool(1e-4 <= r["rat_disc"] <= 1e-2),
            "hypothesis_should_be_false_at_N1e4_K12":
                bool(not r["hypothesis_holds"]),
        }
        out = OUT / "b1_bigN_lp_canary.json"
    elif args.mode == "repro":
        results["rows"] = run_one_N(300_000, B_GRID_EA, cache)
        results["repro_vs_frozen_EA"] = compare_with_frozen(results["rows"])
        out = OUT / "b1_bigN_lp_repro3e5.json"
    else:
        for n in N_GRID_FULL:
            results["rows"].extend(run_one_N(n, B_GRID_FULL, cache))
        results["gate"] = evaluate_gate(results["rows"], N_GRID_FULL, B_GRID_FULL)
        out = OUT / "b1_bigN_lp.json"
        print("\n[gate]", json.dumps(results["gate"], ensure_ascii=False, indent=1))

    results["meta"]["total_seconds"] = round(time.time() - t_all, 1)
    with open(out, "w") as f:
        json.dump(results, f, indent=1, ensure_ascii=False)
    print(f"saved {out}  (total {results['meta']['total_seconds']}s)")

    if args.mode == "full":
        try:
            make_fig(results["rows"], OUT / "b1_bigN_lp.png")
        except Exception as e:  # a plotting failure must not block the numerical conclusion
            print(f"[warn] plot skipped: {e}")


if __name__ == "__main__":
    main()
