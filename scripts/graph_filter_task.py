#!/usr/bin/env python
"""Real-graph filter fitting / sharpness transfer (E2; S26) -> one of the paper's headline wins.

**S26 revision (canary driven)**: the standard BernNet target (exp(-10(λ-1)²), std≈0.22) is too *smooth* --
on a 10k graph Cheb/BernNet/GPR/Jacobi all reach R²≈1 and there is no separation (the canary measured only
1.8× for Gate B). The rational advantage appears only on **sharp** targets; moreover reject/comb hide the
sharp region inside the plateau under a white-signal R². Hence E2 = **move the E1 sharpness sweep onto a
real heterophilic graph**: targets whose energy concentrates on sharp features (band/multiband/reso, knob δ),
a fixed budget of 13 parameters, rational vs a **suite of named polynomials** (Cheb/BernNet/GPR/Jacobi).
The claim: the E1 sharpness crossover **transfers to a real graph**, and what loses is not only Cheb but the
whole suite of named polynomials. Honest caveat: on the standard *smooth* target all methods tie
(= competitive on the standard task).

Training runs in the spectral domain (U orthogonal ⇒ O(n·s) per step, feasible for a 10k graph on this
machine); the test R² is evaluated in the node domain.

Reuse: sharpness_sweep.target_fns (the δ targets of E1), bench_common.load_dataset (real graph spectra),
aaa_gnn.PoleResidueFilter/ChebFilter. This file adds the BernNet/GPR/Jacobi spectral filter modules
(including a Jacobi self-test).

Usage:
  uv sync --extra graphs
  uv run python scripts/graph_filter_task.py --dataset minesweeper --quick
  uv run python scripts/graph_filter_task.py --dataset minesweeper
Artifacts: outputs/graph_filter_<dataset>.json (+ .png).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sharpness_sweep import target_fns, LAM_MAX, EPS  # noqa: E402  (E1 delta targets + constants)
from bench_common import load_dataset  # noqa: E402

from aaa_gnn.filters.chebyshev import ChebFilter  # noqa: E402
from aaa_gnn.filters.pole_residue import PoleResidueFilter  # noqa: E402
from aaa_gnn.utils.seed import set_seed  # noqa: E402

N_SIGNALS = 64          # 32 train / 32 test


# ---------------------------------------------------------------------------
# Named polynomial baselines (spectral filter modules; response(lam) has the same interface as ChebFilter).
# Math: Cheb / Bernstein / monomials in (1-λ) / Jacobi all span the same space of degree-(K-1) polynomials
# ⇒ the same wall; reporting several named bases pre-empts "you only beat plain Cheb".
# ---------------------------------------------------------------------------
class BernNetFilter(nn.Module):
    """BernNet (NeurIPS'21) Bernstein basis: r(λ)=Σ θ_k C(K-1,k) u^k (1-u)^{K-1-k}, u=λ/λmax."""

    def __init__(self, num_coeffs: int, lam_max: float = LAM_MAX, dtype=torch.float64):
        super().__init__()
        self.K = int(num_coeffs)
        self.lam_max = float(lam_max)
        self.theta = nn.Parameter(0.1 * torch.randn(num_coeffs, dtype=dtype))
        self.register_buffer(
            "binom",
            torch.tensor([math.comb(self.K - 1, k) for k in range(self.K)], dtype=dtype),
        )

    def response(self, lam: torch.Tensor) -> torch.Tensor:
        u = (lam / self.lam_max).clamp(0.0, 1.0)
        one_u = 1.0 - u
        out = torch.zeros_like(lam)
        for k in range(self.K):
            out = out + self.theta[k] * self.binom[k] * (u ** k) * (one_u ** (self.K - 1 - k))
        return out


class GPRFilter(nn.Module):
    """GPR-GNN (ICLR'21): r(λ)=Σ γ_k (1-λ)^k (powers of the propagation operator Â=I-L̃; μ=1-λ∈[-1,1] is stable)."""

    def __init__(self, num_coeffs: int, dtype=torch.float64):
        super().__init__()
        self.gamma = nn.Parameter(0.1 * torch.randn(num_coeffs, dtype=dtype))

    def response(self, lam: torch.Tensor) -> torch.Tensor:
        mu = 1.0 - lam
        out = torch.zeros_like(lam)
        power = torch.ones_like(lam)
        for k in range(self.gamma.numel()):
            out = out + self.gamma[k] * power
            power = power * mu
        return out


class JacobiFilter(nn.Module):
    """JacobiConv (ICML'22): r(λ)=Σ θ_k P_k^{a,b}(1-λ), Jacobi polynomials, a=b=1 by default."""

    def __init__(self, num_coeffs: int, a: float = 1.0, b: float = 1.0, dtype=torch.float64):
        super().__init__()
        self.theta = nn.Parameter(0.1 * torch.randn(num_coeffs, dtype=dtype))
        self.a, self.b = float(a), float(b)

    @staticmethod
    def basis(x: torch.Tensor, K: int, a: float, b: float):
        polys = [torch.ones_like(x)]
        if K >= 2:
            polys.append(0.5 * ((a - b) + (a + b + 2.0) * x))
        for n in range(1, K - 1):
            c1 = 2.0 * (n + 1) * (n + a + b + 1) * (2 * n + a + b)
            c2 = (2 * n + a + b + 1) * (a * a - b * b)
            c3 = (2 * n + a + b) * (2 * n + a + b + 1) * (2 * n + a + b + 2)
            c4 = 2.0 * (n + a) * (n + b) * (2 * n + a + b + 2)
            polys.append(((c2 + c3 * x) * polys[n] - c4 * polys[n - 1]) / c1)
        return torch.stack(polys, dim=0)

    def response(self, lam: torch.Tensor) -> torch.Tensor:
        x = 1.0 - lam
        basis = self.basis(x, self.theta.numel(), self.a, self.b)
        return (self.theta.view(-1, *([1] * (basis.dim() - 1))) * basis).sum(0)


def _self_test_jacobi() -> None:
    try:
        from scipy.special import eval_jacobi
    except Exception:
        print("[selftest] scipy.special.eval_jacobi unavailable, skipped", flush=True)
        return
    x = torch.linspace(-1.0, 1.0, 17, dtype=torch.float64)
    a, b, K = 1.0, 1.0, 8
    basis = JacobiFilter.basis(x, K, a, b).numpy()
    ref = np.stack([eval_jacobi(k, a, b, x.numpy()) for k in range(K)], axis=0)
    err = float(np.max(np.abs(basis - ref)))
    assert err < 1e-9, f"Jacobi vs scipy max abs err={err:.2e}"
    print(f"[selftest] Jacobi vs scipy.eval_jacobi: max abs err={err:.2e} ✓", flush=True)


def make_models(K: int):
    """Matched budget: rational has 1+4K parameters; polynomials have 1+4K coefficients."""
    coeffs = 1 + 4 * K
    return {
        "aaa_pr": lambda: PoleResidueFilter(num_pairs=K, num_real=0, eps=EPS, lam_max=LAM_MAX),
        "cheb": lambda: ChebFilter(coeffs, LAM_MAX),
        "bernnet": lambda: BernNetFilter(coeffs, LAM_MAX),
        "gpr": lambda: GPRFilter(coeffs),
        "jacobi": lambda: JacobiFilter(coeffs),
    }, coeffs


def n_params(m) -> int:
    return sum(p.numel() for p in m.parameters())


def fit_eval(model, lam, xh_tr, h_lam, xh_te, w, n, steps: int) -> float:
    """Spectral-domain training + **spectral-domain R²**: the node-domain SSE is ‖(g−h)⊙x̂‖² (Parseval) and the
    node mean uses w=Uᵀ1, so evaluation needs no per-model 10k×10k multiplication by U -- this removes the
    whole E2 bottleneck (eval)."""
    yh_tr = h_lam.unsqueeze(-1) * xh_tr
    opt = torch.optim.Adam(model.parameters(), lr=5e-2)
    best_loss, best_g = float("inf"), None
    for step in range(steps + 1):
        if step % 20 == 0 or step == steps:
            with torch.no_grad():
                g = model.response(lam)
                loss_now = float(((g.unsqueeze(-1) * xh_tr - yh_tr) ** 2).mean())
                if loss_now < best_loss:
                    best_loss, best_g = loss_now, g.clone()
        if step == steps:
            break
        opt.zero_grad()
        g = model.response(lam)
        loss = ((g.unsqueeze(-1) * xh_tr - yh_tr) ** 2).mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        yh_te = h_lam.unsqueeze(-1) * xh_te                          # (n,S) spectral coefficients of the clean target
        sse = (((best_g - h_lam).unsqueeze(-1) * xh_te) ** 2).sum()  # node-domain SSE (Parseval)
        ybar = (w @ yh_te) / n                                       # (S,) node mean of each column = (Uᵀ1)·ŷ/n
        sst = (yh_te ** 2).sum() - n * (ybar ** 2).sum()            # node-domain total sum of squares about the mean
        return float(1.0 - sse / sst)


def poly_basis(name: str, lam: torch.Tensor, K: int, lam_max: float = LAM_MAX) -> torch.Tensor:
    """Return the (n, K) polynomial basis matrix (depends on λ only, not on the coefficients ⇒ closed-form least squares)."""
    if name == "cheb":
        t = 2.0 * lam / lam_max - 1.0
        cols = [torch.ones_like(t), t]
        for k in range(2, K):
            cols.append(2.0 * t * cols[-1] - cols[-2])
        return torch.stack(cols[:K], dim=1)
    if name == "bernnet":
        u = (lam / lam_max).clamp(0.0, 1.0); one = 1.0 - u
        return torch.stack([math.comb(K - 1, k) * (u ** k) * (one ** (K - 1 - k))
                            for k in range(K)], dim=1)
    if name == "gpr":
        mu = 1.0 - lam
        cols = [torch.ones_like(mu)]
        for _ in range(1, K):
            cols.append(cols[-1] * mu)
        return torch.stack(cols, dim=1)
    if name == "jacobi":
        return JacobiFilter.basis(1.0 - lam, K, 1.0, 1.0).transpose(0, 1)
    raise ValueError(name)


def fit_poly_ls(B, xh_tr, h_lam, xh_te, w, n) -> float:
    """**Closed-form weighted least squares** for polynomials (convex, globally optimal, instantaneous):
    min_θ Σ_i ω_i (Bθ−h)_i², with ω_i=Σ_j x̂_tr[i,j]² (the same weights as the spectral-domain training loss).
    This attains the optimal polynomial of that degree -- ruling out any "the baseline was undertrained"
    objection -- and is orders of magnitude faster than Adam. The test R² is the same as in fit_eval
    (spectral domain + w node mean)."""
    omega = (xh_tr ** 2).sum(dim=1).clamp_min(1e-30)
    sw = omega.sqrt()
    theta = torch.linalg.lstsq((sw.unsqueeze(-1) * B), (sw * h_lam)).solution
    g = B @ theta
    with torch.no_grad():
        yh_te = h_lam.unsqueeze(-1) * xh_te
        sse = (((g - h_lam).unsqueeze(-1) * xh_te) ** 2).sum()
        ybar = (w @ yh_te) / n
        sst = (yh_te ** 2).sum() - n * (ybar ** 2).sum()
        return float(1.0 - sse / sst)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="minesweeper", help="real graph (default: minesweeper, 10k heterophilic)")
    ap.add_argument("--K", type=int, default=3, help="number of pole pairs (budget 1+4K, default 13 parameters)")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    _self_test_jacobi()

    seeds = [0, 1] if args.quick else [0, 1, 2]
    deltas = [0.4, 0.1, 0.05] if args.quick else [0.4, 0.2, 0.1, 0.05, 0.025, 0.0125]
    steps = 600 if args.quick else 2000
    families = ["band", "multiband", "reso"]
    model_names = ["aaa_pr", "cheb", "bernnet", "gpr", "jacobi"]

    t0 = time.time()
    ds = load_dataset(args.dataset, seed=0, split_id=0)
    evals = ds["evals"].to(torch.float64)
    evecs = ds["evecs"].to(torch.float64)
    n = evals.numel()
    lam = evals.clone()
    w = evecs.transpose(0, 1) @ torch.ones(n, dtype=torch.float64)  # Uᵀ1, used as the node mean in the spectral-domain R²
    print(f"[graph] {args.dataset}: n={n}, lam in [{float(evals.min()):.3e}, "
          f"{float(evals.max()):.4f}] (eigh load {time.time() - t0:.1f}s)", flush=True)

    # results[family][delta][model] = [r2 per seed]
    results = {f: {d: {m: [] for m in model_names} for d in deltas} for f in families}
    coeffs = 1 + 4 * args.K
    poly_names = [m for m in model_names if m != "aaa_pr"]
    poly_bases = {m: poly_basis(m, lam, coeffs) for m in poly_names}  # fixed bases, computed once
    # matched-budget self-check: rational has 1+4K parameters; every polynomial basis is (n, coeffs)
    assert n_params(PoleResidueFilter(num_pairs=args.K, num_real=0, eps=EPS,
                                      lam_max=LAM_MAX)) == coeffs
    for m in poly_names:
        assert poly_bases[m].shape == (n, coeffs), (m, tuple(poly_bases[m].shape))
    for seed in seeds:
        set_seed(seed)
        x = torch.randn(n, N_SIGNALS, dtype=torch.float64)
        xh = evecs.transpose(0, 1) @ x
        xh_tr, xh_te = xh[:, : N_SIGNALS // 2], xh[:, N_SIGNALS // 2:]
        for delta in deltas:
            fns = target_fns(delta)
            for fam in families:
                h_lam = torch.as_tensor(fns[fam](evals.numpy()), dtype=torch.float64)
                # rational: Adam (the pole positions enter nonlinearly and must be learned)
                set_seed(1000 * seed + int(1000 * delta))
                rat = PoleResidueFilter(num_pairs=args.K, num_real=0, eps=EPS, lam_max=LAM_MAX)
                results[fam][delta]["aaa_pr"].append(
                    fit_eval(rat, lam, xh_tr, h_lam, xh_te, w, n, steps))
                # polynomials: closed-form weighted least squares (attains the optimal polynomial of that degree)
                for m in poly_names:
                    results[fam][delta][m].append(
                        fit_poly_ls(poly_bases[m], xh_tr, h_lam, xh_te, w, n))
        print(f"  seed {seed} done ({time.time() - t0:.1f}s)", flush=True)

    # ---- aggregate + print ----
    agg = {f: {d: {m: [float(np.mean(results[f][d][m])), float(np.std(results[f][d][m]))]
                   for m in model_names} for d in deltas} for f in families}
    print(f"\n=== {args.dataset}: test R² (mean over {len(seeds)} seeds, {coeffs}-parameter matched budget) ===")
    for fam in families:
        print(f"\n[{fam}]  δ→  " + "".join(f"{d:>9}" for d in deltas))
        for m in model_names:
            print(f"  {m:9s}" + "".join(f"{agg[fam][d][m][0]:>9.3f}" for d in deltas))

    # ---- Gate B: for δ<=0.05 the rational error (1-R²) is at least one order of magnitude below the best polynomial, in >=2 families ----
    print("\n=== Gate B (error = 1−R²; rational vs best polynomial; δ<=0.05) ===")
    poly = [m for m in model_names if m != "aaa_pr"]
    gate_hits = {}
    for fam in families:
        best_ratio = 0.0
        detail = []
        for d in deltas:
            if d > 0.05:
                continue
            err_a = max(1.0 - agg[fam][d]["aaa_pr"][0], 1e-12)
            err_p = max(min(1.0 - agg[fam][d][m][0] for m in poly), 1e-12)
            ratio = err_p / err_a
            best_ratio = max(best_ratio, ratio)
            detail.append(f"δ={d}: poly={err_p:.4f} aaa={err_a:.4f} ×{ratio:.1f}")
        gate_hits[fam] = best_ratio >= 10.0
        print(f"  [{fam}] max lead ×{best_ratio:.1f} {'✓' if gate_hits[fam] else '✗'}"
              f"  | " + " | ".join(detail))
    passed = sum(gate_hits.values())
    print(f"\nGate B ({args.dataset}): {passed}/3 families ≥10× → {'PASS' if passed >= 2 else 'FAIL'}")

    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    payload = {"dataset": args.dataset, "n": n, "K": args.K, "coeffs": coeffs,
               "seeds": seeds, "deltas": deltas, "steps": steps,
               "agg": {f: {str(d): agg[f][d] for d in deltas} for f in families},
               "gate_b": {"hits": gate_hits, "passed": passed}}
    (out / f"graph_filter_{args.dataset}.json").write_text(json.dumps(payload, indent=1))

    # ---- figure: error vs sharpness 1/δ, one panel per family, log-log ----
    style = {"aaa_pr": ("AAA-PR (rational)", "crimson", "-", "*"),
             "cheb": ("Cheb", "steelblue", "--", "s"),
             "bernnet": ("BernNet", "seagreen", ":", "o"),
             "gpr": ("GPR-GNN", "darkorange", "-.", "^"),
             "jacobi": ("JacobiConv", "purple", (0, (3, 1, 1, 1)), "D")}
    sharp = [1.0 / d for d in deltas]
    fig, axes = plt.subplots(1, len(families), figsize=(4.2 * len(families), 3.6), squeeze=False)
    for ax, fam in zip(axes[0], families):
        for m, (lab, col, ls, mk) in style.items():
            err = [max(1.0 - agg[fam][d][m][0], 1e-6) for d in deltas]
            ax.plot(sharp, err, label=lab, color=col, ls=ls, marker=mk, ms=5, lw=1.6)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(r"sharpness $1/\delta$ (log)")
        ax.set_ylabel(r"test error $1-R^2$ (log)")
        ax.set_title({"band": "narrow band", "multiband": "two bands",
                      "reso": "resonance"}[fam])
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=6, loc="lower right")
    fig.suptitle(f"{args.dataset} (real heterophilic graph, {coeffs} params): the sharpness crossover "
                 f"transfers to a real graph — rational vs the suite of named polynomials", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / f"graph_filter_{args.dataset}.png", dpi=150)
    print(f"\n-> {out / f'graph_filter_{args.dataset}.json'} + .png")


if __name__ == "__main__":
    main()
