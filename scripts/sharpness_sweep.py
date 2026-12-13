#!/usr/bin/env python
"""Controlled sharpness sweep (the "killer" experiment for the repositioning).

Claim being made empirical: rational spectral filters beat polynomial ones
*exponentially* as the optimal response gets sharper (Zolotarev / Newman-Stahl),
while tying on smooth responses. We hold the parameter budget FIXED (~13 params)
and sweep a target's transition sharpness delta; the polynomial (Chebyshev) error
should plateau (Gibbs / Theta(1/K) wall) as delta -> 0 while the rational filter
keeps fitting.

Models, all matched at ~13 parameters, trained identically (Adam/MSE):
  - AAA-PR (AAA-init)     : pole-residue, K pairs, AAA-compiled init  -> 1+4K params
  - AAA-PR (random-init)  : same architecture, random init           -> 1+4K params
                            (isolates "rational FORM wins", not just the AAA init)
  - Cheb-(1+4K)           : Chebyshev polynomial, matched coeff count -> 1+4K params

Target families, each with a sharpness knob delta (smaller = sharper):
  - step  : low-pass with a tanh cutoff at lam_c, transition width delta (Zolotarev)
  - band  : Gaussian band-pass centered at lam_c, std delta
  - reso  : Lorentzian resonance at lam_c, half-width delta (near-pole; labeled as
            the rational-favoring case, reported separately)

Usage:
  uv run --with matplotlib python scripts/sharpness_sweep.py            # full
  uv run --with matplotlib python scripts/sharpness_sweep.py --quick    # canary
Outputs: outputs/sharpness_sweep.json (+ .png).  (PDF copied into paper/figs only
after the result is audited.)
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from aaa_gnn.filters.chebyshev import ChebFilter  # noqa: E402
from aaa_gnn.filters.pole_residue import PoleResidueFilter  # noqa: E402
from aaa_gnn.init.aaa_init import fit_target  # noqa: E402
from aaa_gnn.utils.graph import (  # noqa: E402
    full_eigh,
    normalized_laplacian,
    random_regular_adjacency,
)
from aaa_gnn.utils.seed import set_seed  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
N_NODES = 500
DEGREE = 6
N_SIGNALS = 60          # split 30 train / 30 test
LR = 5e-2
EPS = 0.05
LAM_MAX = 2.0
LAM_C = 1.0             # all targets centered in the bulk of the spectrum


def target_fns(delta: float):
    """Return {family: lam->value} at sharpness `delta` (smaller = sharper).

    All three concentrate the signal energy in the *sharp* feature(s), so test R²
    actually reflects how well the sharp region is fit (a centered low-pass step
    fails this: its energy sits on the two flat plateaus, hiding the transition).
    """
    return {
        "band": lambda lam: np.exp(-((lam - LAM_C) ** 2) / (2.0 * delta * delta)),
        "multiband": lambda lam: (np.exp(-((lam - 0.5) ** 2) / (2.0 * delta * delta))
                                  + np.exp(-((lam - 1.5) ** 2) / (2.0 * delta * delta))),
        "reso": lambda lam: delta * delta / ((lam - LAM_C) ** 2 + delta * delta),
    }


def r2(pred: torch.Tensor, target: torch.Tensor) -> float:
    sse = ((pred - target) ** 2).sum()
    sst = ((target - target.mean()) ** 2).sum()
    return float(1.0 - sse / sst)


def train_eval(filt, lam, xh_tr, yh_tr, xh_te, h, evecs, steps: int) -> float:
    """Spectral-domain training: with x̂ = Uᵀx, the node-domain MSE equals
    ‖g(Λ)⊙x̂ − h(Λ)⊙x̂‖² (Parseval), so each step is O(n·s) instead of the
    O(n²·s) node-domain conv — identical loss/gradients/R², ~1000× cheaper/step.
    Test R² is evaluated back in the node domain (one Uᵀ→U round-trip)."""
    opt = torch.optim.Adam(filt.parameters(), lr=LR)
    for _ in range(steps):
        opt.zero_grad()
        loss = ((filt.response(lam).unsqueeze(-1) * xh_tr - yh_tr) ** 2).mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        g = filt.response(lam)
        y_te = evecs @ (h.unsqueeze(-1) * xh_te)
        pred = evecs @ (g.unsqueeze(-1) * xh_te)
        return r2(pred, y_te)


def n_params(m) -> int:
    return sum(p.numel() for p in m.parameters())


def run_one(family, fn, evals, evecs, xh_tr, xh_te, K, steps):
    """Train the 3 matched-budget filters on one (family, delta) target; return R²s.

    Spectral domain: x̂ = Uᵀx is precomputed once per seed; targets/preds live in
    the eigenbasis. The filter modules expose response(lam) directly (no S3 wrapper)."""
    h = torch.as_tensor(fn(evals.numpy()), dtype=torch.float64)
    yh_tr = h.unsqueeze(-1) * xh_tr  # spectral target on the train signals

    cheb_coeffs = 1 + 4 * K  # match PoleResidueFilter(K, R=0) = 1+4K params
    init = fit_target(fn, lam_max=LAM_MAX, eps=EPS, max_pairs=K)
    filters = {
        "aaa_init": PoleResidueFilter(init=init, eps=EPS, lam_max=LAM_MAX),
        "rand_init": PoleResidueFilter(num_pairs=K, num_real=0, eps=EPS, lam_max=LAM_MAX),
        "cheb": ChebFilter(cheb_coeffs, LAM_MAX),
    }
    out = {}
    for name, filt in filters.items():
        out[name] = {"r2": train_eval(filt, evals, xh_tr, yh_tr, xh_te, h, evecs, steps),
                     "params": n_params(filt)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="canary: fewer seeds/deltas/steps")
    ap.add_argument("--K", type=int, default=3, help="pole pairs (budget = 1+4K)")
    ap.add_argument("--n-nodes", type=int, default=N_NODES, help=f"graph size (default {N_NODES})")
    args = ap.parse_args()

    seeds = [0, 1, 2] if args.quick else [0, 1, 2, 3, 4]
    deltas = [0.4, 0.1, 0.025] if args.quick else [0.4, 0.2, 0.1, 0.05, 0.025, 0.0125]
    steps = 800 if args.quick else 2000
    families = ["band", "multiband", "reso"]

    # results[family][delta][model] = [r2 per seed]
    results = {f: {d: {m: [] for m in ("aaa_init", "rand_init", "cheb")}
                   for d in deltas} for f in families}
    params_seen = {}
    for seed in seeds:
        set_seed(seed)
        adj = random_regular_adjacency(args.n_nodes, DEGREE, seed=seed)
        lap = torch.as_tensor(normalized_laplacian(adj), dtype=torch.float64)
        evals, evecs = full_eigh(lap)
        x = torch.randn(args.n_nodes, N_SIGNALS, dtype=torch.float64)
        x_tr, x_te = x[:, : N_SIGNALS // 2], x[:, N_SIGNALS // 2:]
        ut = evecs.transpose(0, 1)
        xh_tr, xh_te = ut @ x_tr, ut @ x_te  # spectral coeffs, once per seed
        for delta in deltas:
            fns = target_fns(delta)
            for fam in families:
                o = run_one(fam, fns[fam], evals, evecs, xh_tr, xh_te, args.K, steps)
                for m in o:
                    results[fam][delta][m].append(o[m]["r2"])
                    params_seen[m] = o[m]["params"]
        print(f"  seed {seed} done")

    # ---- aggregate + print table ----
    agg = {}
    print(f"\nparams: {params_seen}  (matched budget; K={args.K})")
    for fam in families:
        print(f"\n=== {fam} (R^2 test, mean over {len(seeds)} seeds; sharper -> right) ===")
        hdr = "model        " + "".join(f"  d={d:<7}" for d in deltas)
        print(hdr)
        agg[fam] = {}
        for m in ("aaa_init", "rand_init", "cheb"):
            row, agg[fam][m] = [], {}
            for d in deltas:
                vals = results[fam][d][m]
                mu, sd = statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)
                agg[fam][m][d] = [mu, sd]
                row.append(f"  {mu:+.3f}")
            print(f"{m:12s}" + "".join(row))

    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    tag = "" if args.n_nodes == N_NODES else f"_n{args.n_nodes}"
    (out / f"sharpness_sweep{tag}.json").write_text(json.dumps(
        {"params": params_seen, "seeds": seeds, "deltas": deltas, "K": args.K,
         "n_nodes": args.n_nodes, "degree": DEGREE,
         "agg": {f: {str(d): {m: agg[f][m][d] for m in agg[f]} for d in deltas}
                 for f in families}},
        indent=1))

    # ---- figure: R^2 vs sharpness (1/delta), one panel per family ----
    fig, axes = plt.subplots(1, len(families), figsize=(4.2 * len(families), 3.6))
    style = {"aaa_init": ("AAA-PR (AAA-init)", "crimson", "-", "*"),
             "rand_init": ("AAA-PR (rand-init)", "darkorange", "--", "o"),
             "cheb": (f"Cheb-{1 + 4 * args.K}", "steelblue", ":", "s")}
    sharp = [1.0 / d for d in deltas]
    for ax, fam in zip(axes, families):
        for m, (lab, col, ls, mk) in style.items():
            mu = [agg[fam][m][d][0] for d in deltas]
            sd = [agg[fam][m][d][1] for d in deltas]
            ax.errorbar(sharp, mu, yerr=sd, label=lab, color=col, ls=ls, marker=mk,
                        ms=6, lw=1.8, capsize=2)
        ax.set_xscale("log")
        ax.set_xlabel(r"sharpness $1/\delta$ (log)")
        ax.set_ylabel(r"test $R^2$")
        ax.set_title({"band": "narrow band-pass",
                      "multiband": "two narrow bands",
                      "reso": "resonance (near-pole)"}[fam])
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower left")
    fig.suptitle("Rational vs polynomial at matched 13-param budget: "
                 "polynomial collapses as the response sharpens", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / f"sharpness_sweep{tag}.png", dpi=150)
    print(f"\n-> {out / f'sharpness_sweep{tag}.json'} + sharpness_sweep{tag}.png")


if __name__ == "__main__":
    main()
