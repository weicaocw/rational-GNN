"""The "win" cell of the plug-in matrix (theorem-instantiating cell): Rat-host vs native on
a sharp synthetic task.

Task design (spectral-domain Path-X; anti-circularity):
  real-graph host (minesweeper graph and spectrum, 10k nodes, eigh cached) + synthetic
  labels:
    latent variable u ~ N(0,I); Bayes filter = **Gaussian band-pass**
    g*(lambda) = exp(-(lambda-lambda_0)^2 / (2*delta^2))
    (an entire function: neither rational nor a low-order polynomial -- both function
    classes have to approximate it, so neither is favoured by construction);
    logits* = U g*(Lambda) U^T u, y = 1[logits* > median] (balanced classes);
    input features X = [u, 3 columns of pure noise] (the model must pick out u and make
    its response sharp).
  delta = the sharpness dial: large delta -> smooth (a tie is expected, hard evidence a);
  small delta -> sharp (the theorem's regime, rational expected to win).
  Host / response / budget follow exactly the same convention as plugin_host_smoke
  (13 spectral parameters, configuration untouched).

Pre-registered expectation: Δ(rational−native) increases monotonically as delta decreases;
a tie at delta=0.5 and a clear win at delta <= 0.06.
Run: uv run python -W ignore scripts/plugin_sharp_cell.py [--quick]
Artifacts: outputs/plugin_sharp_cell.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from anomaly_filter_task import load_any  # noqa: E402
from plugin_host_smoke import HOSTS, train_eval  # noqa: E402

LAM0 = 0.75  # band centre (minesweeper lam_max ~ 1.526; a point inside the spectrum)


def gen_task(lam: torch.Tensor, evecs: torch.Tensor, delta: float, seed: int):
    """Synthetic sharp band-pass task -> (X, y)."""
    g = torch.Generator().manual_seed(seed)
    n = lam.shape[0]
    u = torch.randn(n, generator=g, dtype=torch.float64)
    gstar = torch.exp(-((lam - LAM0) ** 2) / (2.0 * delta * delta))
    s = evecs @ (gstar * (evecs.T @ u))
    y = (s > s.median()).to(torch.float64)
    X = torch.cat([u.unsqueeze(1), torch.randn(n, 3, generator=g, dtype=torch.float64)], dim=1)
    X = (X - X.mean(0)) / X.std(0).clamp_min(1e-12)
    return X, y


def rand_split(n: int, seed: int):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    a, b = int(0.4 * n), int(0.6 * n)
    return idx[:a], idx[a:b], idx[b:]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--deltas", default="0.5,0.25,0.12,0.06")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.deltas, args.seeds, args.steps = "0.06", 1, 150

    lam, evecs, _, _, _ = load_any("minesweeper")
    n = lam.shape[0]
    results = {"meta": {**vars(args), "lam0": LAM0, "graph": "minesweeper", "n": int(n)},
               "rows": []}
    for delta in [float(d) for d in args.deltas.split(",")]:
        for host, cfg in HOSTS.items():
            for tag, fname in (("native", cfg["native"]), ("rational", "aaa_pr")):
                aucs = []
                for s in range(args.seeds):
                    X, y = gen_task(lam, evecs, delta, seed=1000 + s)
                    tr, va, te = rand_split(n, seed=s)
                    t0 = time.time()
                    auc, sp, bad = train_eval(fname, args.K, cfg, lam, evecs, X,
                                              y, tr, va, te, args.steps)
                    if bad:
                        print(f"  !! δ={delta} {host}/{tag} seed{s}: numerically unstable", flush=True)
                    aucs.append(auc)
                mu, sd = float(np.mean(aucs)), float(np.std(aucs))
                results["rows"].append({"delta": delta, "host": host, "response": tag,
                                        "auc_mean": mu, "auc_std": sd, "aucs": aucs})
                print(f"δ={delta:<5} {host:8s}+{tag:8s}: AUC {mu:.4f}±{sd:.4f}", flush=True)

    print("\n=== Δ(rational − native) vs sharpness ===")
    for delta in [float(d) for d in args.deltas.split(",")]:
        for host in HOSTS:
            r = {row["response"]: row["auc_mean"] for row in results["rows"]
                 if row["delta"] == delta and row["host"] == host}
            if len(r) == 2:
                print(f"  δ={delta:<5} {host:8s}: {r['rational']-r['native']:+.4f}")

    out = ROOT / "outputs" / "plugin_sharp_cell.json"
    json.dump(results, open(out, "w"), indent=1, ensure_ascii=False)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
