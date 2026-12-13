"""Host plug-in smoke test (first cell of the plug-and-play matrix): Rat-GPR / Rat-Bern.

Faithful decoupled host architecture (the decoupled form of GPR-GNN/BernNet):
    H = MLP(X)  ->  Z = U . diag(g(lambda)) . U^T H   (exact spectral propagation, acting
    on 1-dimensional logits)
The only change = the spectral response g is swapped for a pole-residue rational head
(aaa_pr, 13 spectral parameters); every other training setting of the host is untouched
("all settings same as base model, we only swap the response" -- internal note tactic 8).

Budget convention (consistent with E1/E2): native = 13 coefficients (1+4K, K=3);
rational = 13 (1+4*3).
Data: the official Platonov 10 splits, ROC-AUC (eigh for minesweeper/tolokers is cached
locally).
Expectation (hard evidence a, pre-registered as is): roughly a tie on real smooth tasks;
smoke-test success criterion = pipeline runs end to end + rational training is stable +
AUC gap |Δ| <= ~2pt (no win expected here; the plug-in matrix's win is on the sharp
synthetic side).

Run: uv run python -W ignore scripts/plugin_host_smoke.py [--quick]
Artifacts: outputs/plugin_host_smoke.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from anomaly_filter_task import FILTERS, auc_score, load_any  # noqa: E402

torch.manual_seed(0)


class DecoupledHost(nn.Module):
    """MLP(X) -> spectral propagation with a pluggable response. Hosts differ only in the
    response family and the hyper-parameter configuration."""

    def __init__(self, fname: str, K: int, d_in: int, hidden: int, dropout: float):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_in, hidden, dtype=torch.float64), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1, dtype=torch.float64),
        )
        self.resp = FILTERS[fname](K)

    def spectral_params(self) -> int:
        return sum(p.numel() for p in self.resp.parameters())

    def forward(self, lam, evecs, X):
        h = self.mlp(X)                                   # (n,1)
        g = self.resp.response(lam)                       # (n,)
        return (evecs @ (g.unsqueeze(-1) * (evecs.T @ h))).squeeze(-1)


def train_eval(fname, K, cfg, lam, evecs, X, y, tr, va, te, steps):
    model = DecoupledHost(fname, K, X.shape[1], cfg["hidden"], cfg["dropout"])
    pos_w = torch.tensor([(y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1)], dtype=torch.float64)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    best_va, best_te, unstable = -1.0, float("nan"), False
    yt_va, yt_te = y[va].numpy(), y[te].numpy()
    for step in range(steps + 1):
        model.train(); opt.zero_grad()
        out = model(lam, evecs, X)
        loss = lossf(out[tr], y[tr])
        if not torch.isfinite(loss):
            unstable = True
            break
        loss.backward(); opt.step()
        if step % 10 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                s = model(lam, evecs, X).numpy()
            va_auc = auc_score(yt_va, s[va])
            if va_auc > best_va:
                best_va, best_te = va_auc, auc_score(yt_te, s[te])
    return best_te, model.spectral_params(), unstable


HOSTS = {
    # host configuration (training hyper-parameters belong to the host; response is the slot)
    "GPR-GNN": {"native": "gpr", "hidden": 64, "dropout": 0.5, "lr": 5e-2, "wd": 5e-4},
    "BernNet": {"native": "bernnet", "hidden": 64, "dropout": 0.5, "lr": 5e-2, "wd": 5e-4},
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", default="minesweeper,tolokers")
    ap.add_argument("--splits", type=int, default=3)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--K", type=int, default=3, help="number of pole pairs (1+4K=13 spectral params; native uses the same budget of 13 coefficients)")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.datasets, args.splits, args.steps = "minesweeper", 1, 60

    results = {"meta": vars(args), "rows": []}
    for ds in args.datasets.split(","):
        t0 = time.time()
        lam, evecs, X, y, get_split = load_any(ds)
        print(f"[{ds}] loaded n={len(lam)} d={X.shape[1]} ({time.time()-t0:.1f}s)", flush=True)
        for host, cfg in HOSTS.items():
            for tag, fname in (("native", cfg["native"]), ("rational", "aaa_pr")):
                aucs, sp = [], None
                for s in range(args.splits):
                    tr, va, te = get_split(s)
                    auc, sp, bad = train_eval(fname, args.K, cfg, lam, evecs, X,
                                              y, tr, va, te, args.steps)
                    if bad:
                        print(f"  !! {host}/{tag} split{s}: numerically unstable (non-finite loss)", flush=True)
                    aucs.append(auc)
                mu, sd = float(np.mean(aucs)), float(np.std(aucs))
                results["rows"].append({"dataset": ds, "host": host, "response": tag,
                                        "fname": fname, "spectral_params": sp,
                                        "auc_mean": mu, "auc_std": sd, "aucs": aucs})
                print(f"  {host:8s} + {tag:8s} ({fname:8s}, {sp} params): "
                      f"AUC {mu:.4f}±{sd:.4f}  {['%.4f' % a for a in aucs]}", flush=True)

    # summary of Δ(rational − native)
    print("\n=== Δ(rational − native) ===")
    for ds in args.datasets.split(","):
        for host in HOSTS:
            r = {row["response"]: row["auc_mean"] for row in results["rows"]
                 if row["dataset"] == ds and row["host"] == host}
            if len(r) == 2:
                print(f"  {ds:12s} {host:8s}: {r['rational']-r['native']:+.4f}")

    out = ROOT / "outputs" / "plugin_host_smoke.json"
    out.parent.mkdir(exist_ok=True)
    json.dump(results, open(out, "w"), indent=1, ensure_ascii=False)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
