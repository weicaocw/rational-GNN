#!/usr/bin/env python
"""A1 make-or-break ablation (corrected protocol): AAA initialization vs random
initialization (document 04, sec.7-A1).

Fixes three measurement defects of the W0 demo protocol (internal note sec.2 notes):
  1. log R^2 every 10 steps starting from step 0 -- the demo's first observation was at
     step 200, and that blind spot covered exactly the whole interval where AAA
     initialization could have an advantage;
  2. metrics changed to "steps to threshold (R^2 >= 0.9 / 0.99) + mean AUC of the curve +
     endpoint at a fixed budget", which answers A1's real question ("who gets there first,
     who is cheaper") rather than "who ends higher";
  3. added a K-starved regime (max_pairs=2, below the order AAA needs) -- the value of
     initialization is only a non-trivial question when the target cannot be represented
     exactly (with sufficient K, AAA already sits near the optimum at step 0).

Default (core): N=500 random 6-regular graph (seed 0 fixed), 50 signals resampled per
seed; Adam lr=5e-3 (the demo's 5e-2 kicks a perfect initialization out of the optimum);
2000 steps; 5 seeds (0-4); float64; S3 path -> `outputs/a1_results.json`,
`outputs/a1_<target>.png`.

`--regimes all` adds three hardening arms (internal note sec.4, item 06-11):
  masking  -- lr=5e-2 reproduces the demo's masking effect (a high learning rate erases
              initialization differences; appendix material);
  fewsig   -- weak-supervision regime with 5 signals;
  variants -- strengthened random baselines random_c0_1 (c0=1, identity-filter start) and
              random_rho3 (residue magnitude x3), to pre-empt "straw-man baseline"
              objections
-> `outputs/a1_grid_results.json`, `outputs/a1_masking_<target>.png`,
  `outputs/a1_fewsig_<target>.png`. The core arms are re-run at the same time; comparing
  them bit for bit against the historical JSON is the determinism audit.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from aaa_gnn.filters.pole_residue import PoleResidueFilter
from aaa_gnn.init.aaa_init import fit_target
from aaa_gnn.models.s3_spectral import SpectralConvS3
from aaa_gnn.utils.graph import full_eigh, normalized_laplacian, random_regular_adjacency
from aaa_gnn.utils.seed import set_seed

N_NODES = 500
DEGREE = 6
STEPS = 2000
LOG_EVERY = 10
EPS = 0.05
LAM_MAX = 2.0
SEEDS = range(5)
THRESHOLDS = (0.9, 0.99)

TARGETS = {
    "reject_narrow": lambda lam: 1.0 - np.exp(-200.0 * (lam - 1.0) ** 2),
    "comb": lambda lam: np.abs(np.sin(np.pi * lam)),
}
K_CONFIGS = (("K=AAA(cap8)", 8), ("K=2(starved)", 2))


def r2_score(pred: torch.Tensor, target: torch.Tensor) -> float:
    sse = ((pred - target) ** 2).sum()
    sst = ((target - target.mean()) ** 2).sum()
    return float(1.0 - sse / sst)


def train_logged(model, x, y, lr) -> list[tuple[int, float]]:
    """Adam/MSE training; R² logged at step 0 (pre-update) and every LOG_EVERY steps."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    with torch.no_grad():
        curve = [(0, r2_score(model(x), y))]
    for step in range(1, STEPS + 1):
        opt.zero_grad()
        loss = ((model(x) - y) ** 2).mean()
        loss.backward()
        opt.step()
        if step % LOG_EVERY == 0:
            with torch.no_grad():
                curve.append((step, r2_score(model(x), y)))
    return curve


def metrics_of(curve: list[tuple[int, float]]) -> dict:
    steps = np.array([s for s, _ in curve])
    r2 = np.array([v for _, v in curve])
    out = {"init_r2": float(r2[0]), "final_r2": float(r2[-1]), "best_r2": float(r2.max()),
           "auc": float(np.clip(r2, 0.0, None).mean())}
    for tau in THRESHOLDS:
        hit = np.flatnonzero(r2 >= tau)
        out[f"steps_to_{tau}"] = int(steps[hit[0]]) if hit.size else None
    return out


def aggregate(per_seed: list[dict]) -> dict:
    agg = {}
    for key in per_seed[0]:
        vals = [m[key] for m in per_seed]
        if key.startswith("steps_to"):
            ok = [v for v in vals if v is not None]
            agg[key] = {
                "mean": float(np.mean(ok)) if ok else None,
                "std": float(np.std(ok)) if ok else None,
                "fail": len(vals) - len(ok),
            }
        else:
            agg[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    return agg


def fmt_steps(entry: dict) -> str:
    if entry["mean"] is None:
        return f">{STEPS} ({entry['fail']}/{len(list(SEEDS))} miss)"
    txt = f"{entry['mean']:.0f}±{entry['std']:.0f}"
    if entry["fail"]:
        txt += f" ({entry['fail']} fail)"
    return txt


def make_filter(kind: str, init) -> PoleResidueFilter:
    """Build the per-run filter; random variants mutate deterministically after draw."""
    if kind == "aaa":
        return PoleResidueFilter(init=init, eps=EPS, lam_max=LAM_MAX)
    filt = PoleResidueFilter(num_pairs=init.num_pairs, num_real=init.num_real,
                             eps=EPS, lam_max=LAM_MAX)
    with torch.no_grad():
        if kind == "random_c0_1":
            filt.c0.fill_(1.0)  # identity-filter start: r(lam) ~ 1
        elif kind == "random_rho3":
            filt.rho_re.mul_(3.0)
            filt.rho_im.mul_(3.0)
            if filt.num_real:
                filt.rho_real.mul_(3.0)
    return filt


def build_specs(all_regimes: bool) -> list[tuple]:
    """(regime, target, kname, max_pairs, kind, lr, n_signals) run groups."""
    specs = []
    for tname in TARGETS:
        for kname, mp in K_CONFIGS:
            for kind in ("aaa", "random"):
                specs.append(("core", tname, kname, mp, kind, 5e-3, 50))
    if all_regimes:
        for tname in TARGETS:
            for kind in ("aaa", "random"):
                specs.append(("masking", tname, "K=AAA(cap8)", 8, kind, 5e-2, 50))
            for kname, mp in K_CONFIGS:
                for kind in ("aaa", "random"):
                    specs.append(("fewsig", tname, kname, mp, kind, 5e-3, 5))
                for kind in ("random_c0_1", "random_rho3"):
                    specs.append(("variants", tname, kname, mp, kind, 5e-3, 50))
    return specs


def plot_panels(panels, outpath, title_fmt):
    """panels: list of (panel_title, {label: (color, curves_array)})."""
    steps_axis = np.array([0] + list(range(LOG_EVERY, STEPS + 1, LOG_EVERY))) + 1
    fig, axes = plt.subplots(1, len(panels), figsize=(5.6 * len(panels), 4.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (ptitle, series) in zip(axes, panels):
        for label, (color, arr) in series.items():
            arr = np.clip(arr, -0.05, None)
            mean, std = arr.mean(0), arr.std(0)
            ax.plot(steps_axis, mean, color=color, label=label)
            ax.fill_between(steps_axis, mean - std, mean + std, color=color, alpha=0.2)
        for tau, ls in zip(THRESHOLDS, (":", "--")):
            ax.axhline(tau, color="gray", ls=ls, lw=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("step + 1")
        ax.set_title(title_fmt(ptitle))
        ax.set_ylim(-0.05, 1.02)
    axes[0].set_ylabel(r"$R^2$")
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regimes", choices=("core", "all"), default="core")
    args = parser.parse_args()
    all_regimes = args.regimes == "all"

    outdir = Path(__file__).resolve().parent.parent / "outputs"
    outdir.mkdir(exist_ok=True)

    adj = random_regular_adjacency(N_NODES, DEGREE, seed=0)  # graph fixed across all runs
    lap = torch.as_tensor(normalized_laplacian(adj), dtype=torch.float64)
    evals, evecs = full_eigh(lap)
    probe_grid = torch.linspace(0.0, LAM_MAX, 2000, dtype=torch.float64)

    inits: dict = {}
    for tname, tfn in TARGETS.items():
        for kname, mp in K_CONFIGS:
            init = fit_target(tfn, lam_max=LAM_MAX, eps=EPS, max_pairs=mp)
            # aaa_max_err measures the (possibly truncated) AAA interpolant; the
            # instantiated filter differs through canonicalization and pole
            # clamping, so report its sup response error too (internal note §3.2 item 4).
            with torch.no_grad():
                target_curve = torch.as_tensor(tfn(probe_grid.numpy()), dtype=torch.float64)
                resp = PoleResidueFilter(init=init, eps=EPS, lam_max=LAM_MAX).response(probe_grid)
                sup_err = float((resp - target_curve).abs().max())
            inits[(tname, kname)] = init
            print(f"[fit {tname} | {kname}] {init.num_pairs} pairs + {init.num_real} real, "
                  f"aaa_max_err={init.aaa_max_err:.2e}, filter_sup_err={sup_err:.2e}", flush=True)

    results: dict = {}
    curves: dict = {}
    for regime, tname, kname, _mp, kind, lr, n_sig in build_specs(all_regimes):
        init = inits[(tname, kname)]
        h = torch.as_tensor(TARGETS[tname](evals.numpy()), dtype=torch.float64)
        per_seed, seed_curves = [], []
        for seed in SEEDS:
            set_seed(seed)
            x = torch.randn(N_NODES, n_sig, dtype=torch.float64)
            y = evecs @ (h.unsqueeze(-1) * (evecs.transpose(0, 1) @ x))
            filt = make_filter(kind, init)
            curve = train_logged(SpectralConvS3(filt, evals, evecs), x, y, lr)
            per_seed.append(metrics_of(curve))
            seed_curves.append([v for _, v in curve])
        key = f"{regime}|{tname}|{kname}|{kind}|lr={lr:g}|sig={n_sig}"
        results[key] = aggregate(per_seed)
        curves[key] = np.array(seed_curves)
        print(f"  done {key}", flush=True)

    # ---- stdout summary table, grouped by regime ----
    print(f"\nA1 grid ({STEPS} steps, {len(list(SEEDS))} seeds, N={N_NODES})")
    header = (f"{'regime':9s} {'target':14s} {'K config':13s} {'init':13s} {'lr':>6s} {'sig':>4s} "
              f"{'R²@0':>8s} {'steps->0.99':>16s} {'AUC':>7s} {'final R²':>8s}")
    print(header)
    print("-" * len(header))
    for key, agg in results.items():
        regime, tname, kname, kind, lr_s, sig_s = key.split("|")
        print(f"{regime:9s} {tname:14s} {kname:13s} {kind:13s} {lr_s[3:]:>6s} {sig_s[4:]:>4s} "
              f"{agg['init_r2']['mean']:8.4f} {fmt_steps(agg['steps_to_0.99']):>16s} "
              f"{agg['auc']['mean']:7.4f} {agg['final_r2']['mean']:8.4f}")

    json_name = "a1_grid_results.json" if all_regimes else "a1_results.json"
    with open(outdir / json_name, "w") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    # persist per-step mean curves so figures are regenerable without retraining
    npz_name = "a1_grid_curves.npz" if all_regimes else "a1_curves.npz"
    np.savez_compressed(outdir / npz_name, **curves)

    # ---- figures ----
    for tname in TARGETS:
        core_panels = []
        for kname, _ in K_CONFIGS:
            core_panels.append((kname, {
                "aaa-init": ("C3", curves[f"core|{tname}|{kname}|aaa|lr=0.005|sig=50"]),
                "random-init": ("C0", curves[f"core|{tname}|{kname}|random|lr=0.005|sig=50"]),
            }))
        plot_panels(core_panels, outdir / f"a1_{tname}.png", lambda p: f"{tname} — {p}")

        if all_regimes:
            def _k8(regime, kind, lr):
                return curves[f"{regime}|{tname}|K=AAA(cap8)|{kind}|lr={lr}|sig=50"]

            mask_panels = [
                ("lr=5e-3", {
                    "aaa-init": ("C3", _k8("core", "aaa", "0.005")),
                    "random-init": ("C0", _k8("core", "random", "0.005")),
                }),
                ("lr=5e-2 (demo protocol)", {
                    "aaa-init": ("C3", _k8("masking", "aaa", "0.05")),
                    "random-init": ("C0", _k8("masking", "random", "0.05")),
                }),
            ]
            plot_panels(mask_panels, outdir / f"a1_masking_{tname}.png",
                        lambda p: f"{tname} — {p}")

            few_panels = []
            for kname, _ in K_CONFIGS:
                few_panels.append((kname, {
                    "aaa-init": ("C3", curves[f"fewsig|{tname}|{kname}|aaa|lr=0.005|sig=5"]),
                    "random-init": ("C0", curves[f"fewsig|{tname}|{kname}|random|lr=0.005|sig=5"]),
                }))
            plot_panels(few_panels, outdir / f"a1_fewsig_{tname}.png",
                        lambda p: f"{tname} (5 signals) — {p}")

    print(f"\nfigures + JSON written to {outdir}/")


if __name__ == "__main__":
    main()
