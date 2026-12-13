"""B2 (internal note sec.3): threshold sweep across K + density-exponent fit + E-B collapse curve family.

Specification (pre-registered in internal note, no go/no-go: exponent ~1 substantiates the
"conservative but same-class" wording of Remark 1; ~2 supports tightness of the K^2
hypothesis; either outcome goes into the appendix):
  E-C extension: K in {4,8,...,48} x threshold theta in {0.5, 0.75, 0.9} (three
      sensitivity levels of the criterion),
      N*(K,theta) = min{N: e_disc(N,K) >= theta*e_cont(K)}, by bisection, semantics
      identical to the frozen script (lo=K+2, hi=2e6; e=0 when len(x) <= K+1; the
      "monotonicity approximately holds" caveat is kept verbatim, and known pathological
      non-monotone points are recorded faithfully in the JSON notes);
  Fit: log N* = alpha*log K + c; report alpha and R^2 per theta, with a bootstrap 95% CI
      (2000 resamples, numpy default_rng(0), resampling the (K,N*) pairs); also report a
      sub-fit on the unsaturated segment (K <= 24);
  E-B collapse curve family: K in {4,8,12,16,24} x N ladder (16..262144, the same ladder
      as the frozen script) -> reconstruction of the fig_collapse curve family (paper Fig 2).

Frozen guard: scripts/discrete_sep_check.py is not modified; the LP / spectral construction
is reused verbatim via importlib; e_disc(N,K) is memoized throughout (bisections for the
three thetas share LP solutions in the large-N regime, saving more than half the time).

Modes:
  --mode canary : (i) bisection at K=4, theta=0.9 -> must exactly reproduce the frozen
                  E-C value N*=279;
                  (ii) K=12 at N in {96, 262144} -> must reproduce the frozen E-B rows bit
                  for bit.
  --mode full   : full sweep (overnight scale); writes the completion marker
                  outputs/b2_threshold_sweep.done when finished.

Artifacts: outputs/b2_threshold_sweep_canary.json / b2_threshold_sweep.json + .png + .done
Run: ./.venv/bin/python scripts/b2_threshold_sweep.py --mode canary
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

_spec = importlib.util.spec_from_file_location(
    "discrete_sep_check_frozen", ROOT / "scripts" / "discrete_sep_check.py")
dsc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dsc)

K_GRID = tuple(range(4, 49, 4))          # {4,8,...,48}
THETAS = (0.5, 0.75, 0.9)                # three criterion-sensitivity levels (0.9 = frozen script's criterion)
K_FAMILY = (4, 8, 12, 16, 24)            # E-B collapse curve family
N_LADDER = (16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1024, 2048,
            4096, 16384, 65536, 262144)  # same ladder as the frozen script
HI = 2_000_000                           # same bisection upper bound as the frozen script

_edisc_cache: dict = {}
_econt_cache: dict = {}
_lp_calls = {"n": 0, "seconds": 0.0}


def e_cont(k: int) -> float:
    if k not in _econt_cache:
        _econt_cache[k] = dsc.continuous_reference(k)
    return _econt_cache[k]


def e_disc(n: int, k: int) -> float:
    """Verbatim semantics of the frozen E-C predicate: error is 0 when len(x) <= K+1. Memoized."""
    key = (n, k)
    if key not in _edisc_cache:
        x = dsc.cycle_eigs_in_window(n)
        t0 = time.time()
        if len(x) > k + 1:
            v = dsc.poly_minimax_error(x, dsc.target(x), k)
        else:
            v = 0.0
        _lp_calls["n"] += 1
        _lp_calls["seconds"] += time.time() - t0
        _edisc_cache[key] = v
    return _edisc_cache[key]


def n_star(k: int, theta: float) -> tuple[int, int]:
    """Bisection for min N with e_disc >= theta*e_cont (line-for-line same semantics as the
    frozen script). Returns (N*, number of LP evaluations)."""
    ref = e_cont(k)
    lo, hi = k + 2, HI
    calls0 = _lp_calls["n"]
    while lo < hi:
        mid = (lo + hi) // 2
        if e_disc(mid, k) >= theta * ref:
            hi = mid
        else:
            lo = mid + 1
    return lo, _lp_calls["n"] - calls0


def fit_exponent(ks: list[int], nstars: list[int], n_boot: int = 2000,
                 seed: int = 0) -> dict:
    lx = np.log(np.asarray(ks, float))
    ly = np.log(np.asarray(nstars, float))
    A = np.vstack([lx, np.ones_like(lx)]).T
    coef, res, *_ = np.linalg.lstsq(A, ly, rcond=None)
    alpha, c = float(coef[0]), float(coef[1])
    pred = A @ coef
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - ly.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    rng = np.random.default_rng(seed)
    boots = []
    idx_all = np.arange(len(ks))
    for _ in range(n_boot):
        idx = rng.choice(idx_all, size=len(ks), replace=True)
        if len(np.unique(lx[idx])) < 2:
            continue
        b, *_ = np.linalg.lstsq(A[idx], ly[idx], rcond=None)
        boots.append(float(b[0]))
    lo_ci, hi_ci = (float(np.percentile(boots, 2.5)),
                    float(np.percentile(boots, 97.5)))
    return {"alpha": alpha, "intercept": c, "r2": r2,
            "alpha_ci95": [lo_ci, hi_ci], "n_boot_effective": len(boots),
            "bootstrap": "pairs resampling, default_rng(0)"}


def run_ec(ks, thetas) -> tuple[list[dict], dict]:
    rows = []
    for k in ks:
        ref = e_cont(k)
        for th in sorted(thetas, reverse=True):   # run 0.9 first; smaller theta reuses the cache
            t0 = time.time()
            ns, calls = n_star(k, th)
            rows.append({"K": k, "theta": th, "e_cont": ref, "N_star": ns,
                         "N_star_over_K2": ns / k ** 2,
                         "N_star_over_K3": ns / k ** 3,
                         "lp_evals_new": calls,
                         "seconds": round(time.time() - t0, 2)})
            print(f"[E-C] K={k:2d} θ={th:.2f}  N*={ns:>6d}  N*/K²={ns / k**2:8.3f}  "
                  f"N*/K³={ns / k**3:7.4f}  (new LP evals {calls}, "
                  f"{rows[-1]['seconds']}s)", flush=True)
    fits = {}
    for th in thetas:
        sub = [r for r in rows if r["theta"] == th]
        ks_ = [r["K"] for r in sub]
        ns_ = [r["N_star"] for r in sub]
        fits[str(th)] = fit_exponent(ks_, ns_)
        sat = [(k_, n_) for k_, n_ in zip(ks_, ns_) if k_ <= 24]
        fits[str(th)]["fit_K_le_24"] = fit_exponent([a for a, _ in sat],
                                                    [b for _, b in sat])
        print(f"[fit θ={th}] α={fits[str(th)]['alpha']:.3f} "
              f"CI95={fits[str(th)]['alpha_ci95']}  R²={fits[str(th)]['r2']:.3f}  "
              f"| K≤24: α={fits[str(th)]['fit_K_le_24']['alpha']:.3f}", flush=True)
    return rows, fits


def run_eb_family(ks) -> list[dict]:
    rows = []
    for k in ks:
        ref = e_cont(k)
        for n in N_LADDER:
            x = dsc.cycle_eigs_in_window(n)
            if len(x) == 0:
                continue
            e = dsc.poly_minimax_error(x, dsc.target(x), k) if len(x) > 1 else 0.0
            rows.append({"K": k, "N": n, "eigs_in_window": int(len(x)),
                         "poly_disc": e, "frac_of_cont": e / ref})
        print(f"[E-B family] K={k:2d} done ({len(N_LADDER)} N pts)", flush=True)
    return rows


def canary() -> dict:
    frozen = json.load(open(OUT / "discrete_sep_check.json"))
    out: dict = {}
    ns, calls = n_star(4, 0.9)
    frozen_ec = {r["K"]: r["N_star"] for r in frozen["EC"]}
    out["EC_K4_theta0.9"] = {"N_star_new": ns, "N_star_frozen": frozen_ec[4],
                             "match": bool(ns == frozen_ec[4]),
                             "lp_evals": calls}
    print(f"[canary E-C] K=4 θ=0.9: N*={ns} vs frozen {frozen_ec[4]} "
          f"-> {'MATCH' if ns == frozen_ec[4] else 'MISMATCH'}", flush=True)
    eb_frozen = {r["N"]: r for r in frozen["EB"]}
    checks = []
    ref12 = e_cont(12)
    for n in (96, 262144):
        x = dsc.cycle_eigs_in_window(n)
        e = dsc.poly_minimax_error(x, dsc.target(x), 12)
        old = eb_frozen[n]["poly_disc"]
        checks.append({"N": n, "poly_disc_new": e, "poly_disc_frozen": old,
                       "rel_diff": abs(e - old) / old,
                       "frac_of_cont_new": e / ref12,
                       "frac_of_cont_frozen": eb_frozen[n]["frac_of_cont"]})
        print(f"[canary E-B] K=12 N={n}: e={e:.12e} vs frozen {old:.12e} "
              f"(rel diff {abs(e - old) / old:.2e})", flush=True)
    out["EB_K12_spot"] = checks
    out["pass"] = bool(out["EC_K4_theta0.9"]["match"]
                       and all(c["rel_diff"] < 1e-9 for c in checks))
    return out


def make_fig(ec_rows, fits, eb_rows, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    colors = {0.5: "#2ca02c", 0.75: "#ff7f0e", 0.9: "#d62728"}
    for th in THETAS:
        sub = [r for r in ec_rows if r["theta"] == th]
        ks = np.array([r["K"] for r in sub], float)
        ns = np.array([r["N_star"] for r in sub], float)
        f = fits[str(th)]
        ax.loglog(ks, ns, "o-", ms=4, color=colors[th],
                  label=(rf"$\theta={th}$: $\alpha$={f['alpha']:.2f} "
                         rf"[{f['alpha_ci95'][0]:.2f},{f['alpha_ci95'][1]:.2f}]"))
        kk = np.linspace(ks.min(), ks.max(), 50)
        ax.loglog(kk, np.exp(f["intercept"]) * kk ** f["alpha"], "--", lw=0.8,
                  color=colors[th], alpha=0.6)
    kk = np.array(K_GRID, float)
    ax.loglog(kk, 20 * kk, "k:", lw=0.8, label=r"$\propto K$ guide")
    ax.loglog(kk, 4854.06 * kk ** 2, "k-.", lw=0.8,
              label=r"Thm 1 hypothesis $4854\,K^2$")
    ax.set_xlabel("$K$"); ax.set_ylabel(r"$N^*(K,\theta)$")
    ax.set_title("B2 E-C: transfer threshold vs $K$, three criteria")
    ax.legend(fontsize=7)

    ax = axes[1]
    cmap = plt.get_cmap("viridis")
    for i, k in enumerate(K_FAMILY):
        sub = [r for r in eb_rows if r["K"] == k]
        ax.semilogx([r["N"] for r in sub], [r["frac_of_cont"] for r in sub],
                    "o-", ms=3, lw=1.1, color=cmap(i / (len(K_FAMILY) - 1)),
                    label=f"$K={k}$")
    for th in THETAS:
        ax.axhline(th, color=colors[th], ls="--", lw=0.7, alpha=0.7)
    ax.set_xlabel("cycle size $N$"); ax.set_ylabel("discrete / continuous error")
    ax.set_title("B2 E-B: collapse-to-plateau curve family (Fig 2 candidate)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    print(f"saved {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("canary", "full"), required=True)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    meta = {"script": "scripts/b2_threshold_sweep.py", "mode": args.mode,
            "date": datetime.now().isoformat(timespec="seconds"),
            "r": dsc.R, "lam0": dsc.LAM0, "c0": dsc.C0,
            "binary_search": f"lo=K+2, hi={HI}, semantics identical to frozen E-C; "
                             "monotonicity approximately holds (frozen-script caveat "
                             "kept as-is; known non-monotone dips, e.g. N=512 at K=12, "
                             "mean N* is the binary-search fixed point, not a certified "
                             "global minimum)",
            "lp": "HiGHS exact discrete minimax (reused verbatim from frozen "
                  "scripts/discrete_sep_check.py)"}
    if args.mode == "canary":
        res = {"meta": meta, "canary": canary()}
        out = OUT / "b2_threshold_sweep_canary.json"
    else:
        ec_rows, fits = run_ec(K_GRID, THETAS)
        eb_rows = run_eb_family(K_FAMILY)
        res = {"meta": meta, "EC": ec_rows, "fits": fits, "EB_family": eb_rows,
               "lp_stats": dict(_lp_calls)}
        out = OUT / "b2_threshold_sweep.json"
    res["meta"]["total_seconds"] = round(time.time() - t0, 1)
    with open(out, "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print(f"saved {out}  (total {res['meta']['total_seconds']}s, "
          f"LP calls {_lp_calls['n']}, {_lp_calls['seconds']:.0f}s in LP)")
    if args.mode == "full":
        try:
            make_fig(ec_rows, fits, eb_rows, OUT / "b2_threshold_sweep.png")
        except Exception as e:
            print(f"[warn] plot skipped: {e}")
        marker = OUT / "b2_threshold_sweep.done"
        marker.write_text(f"done {datetime.now().isoformat(timespec='seconds')} "
                          f"total={res['meta']['total_seconds']}s\n")
        print(f"wrote completion marker {marker}")


if __name__ == "__main__":
    main()
