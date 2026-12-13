#!/usr/bin/env python
"""Fraud / anomaly detection: rational band-pass vs polynomial suite vs BWGNN
Beta wavelets, scored by AUC/AP on natural labels.

Why this task: BWGNN (Tang et al., ICML'22, "Rethinking GNN for Anomaly
Detection") showed that anomalous nodes push energy toward high frequencies,
so low-pass GNNs fail and band-pass/high-pass responses are required. The
premise that the optimal filter is sharp is therefore a known property of
this task, not an assumption of ours. This script is the rational upgrade of
BWGNN: its fixed Beta wavelet bands are replaced by learnable rational
band-passes.

Two pipelines (both minimal, both budget-matched):
1. Single filter + linear head (`--bank 1 --head linear`, default): 13
   parameters, rational (AAA-PR) vs named polynomial bases
   (Cheb/BernNet/GPR/Jacobi). Isolates the effect of the filter family.
   Known outcome: Amazon is near-saturated (AUC ~0.97), all methods tie and
   the rational head leads only on AP; a single filter hides any multi-band
   advantage.
2. Filter BANK + MLP head (`--bank B --head mlp`, faithful to BWGNN): B
   band-passes per family, concatenated in the node domain, then an MLP. The
   `beta` family is BWGNN's fixed Beta wavelet bank, the real competitor.

Efficiency note: with bank + MLP the eigenvector product is hoisted out of
the band loop, since the first layer of the logit is linear:
$U\\,[\\sum_b (g_b\\odot\\hat X)\\,W_b]$. Each forward pass therefore costs a
single $O(n^2 h)$ matrix product regardless of bank size. (The ReLU acts in
the node domain after $U(\\cdot)$, which is bit-identical to
filter-per-band -> concatenate -> MLP.)

Data: Amazon (11944 nodes, homogeneous, labeled set starts at index 3305)
runs a full-spectrum eigh locally with caching; YelpChi (45954 nodes,
homogeneous, fully labeled) needs a large-memory node for its eigh.

Usage:
  python scripts/anomaly_filter_task.py --dataset amazon                     # single filter (default)
  python scripts/anomaly_filter_task.py --dataset amazon --bank 5 --K 1 --head mlp --hidden 16
  python scripts/anomaly_filter_task.py --dataset yelp   --bank 5 --K 1 --head mlp
Artifact: outputs/anomaly_<dataset>[_bank<B>_<head>].json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io
import scipy.sparse as sp
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from graph_filter_task import BernNetFilter, GPRFilter, JacobiFilter  # noqa: E402
from aaa_gnn.filters.chebyshev import ChebFilter  # noqa: E402
from aaa_gnn.filters.pole_residue import PoleResidueFilter  # noqa: E402
from aaa_gnn.utils.seed import set_seed  # noqa: E402

LAM_MAX = 2.0
EPS = 0.05

# Fraud .mat datasets -> (mat file, adjacency key, first labeled index). CARE-GNN/BWGNN convention: the first 3305 Amazon nodes carry no true label.
DATASETS = {
    "amazon": ("Amazon.mat", "homo", 3305),
    "yelp": ("YelpChi.mat", "homo", 0),
    "yelpchi": ("YelpChi.mat", "homo", 0),
}
# Platonov binary ROC-AUC benchmarks (anomaly-like, official 10 splits, no leakage): minesweeper/tolokers/questions.
# Heterophily does not imply sharpness: these graphs discriminate smooth high-pass from sharp high-pass.
# A tie confirms the predicted boundary (polynomials match a smooth high-pass); sharper high-frequency data (GAD: Reddit/Weibo) is the next probe.
PYG_BINARY = {"minesweeper", "tolokers", "questions"}
# GAD (graph anomaly detection, PyGOD/BWGNN lineage): genuinely high-frequency anomalies.
# reddit (10984, hard, headroom at AUC ~0.6) / weibo (8405, easy ~0.97). .pt (PyG Data), stratified random splits.
GAD_DATASETS = {"reddit", "weibo"}
ALL_DATASETS = list(DATASETS) + sorted(PYG_BINARY) + sorted(GAD_DATASETS)


def load_fraud(name: str):
    """Fraud graph -> (full-spectrum evals/evecs of L, standardized X, y, labeled idx). Cached full eigh of the symmetric normalized Laplacian."""
    matfile, adj_key, lab_start = DATASETS[name]
    cache = ROOT / "data" / "fraud" / f"{name}_eigh.npz"
    m = scipy.io.loadmat(str(ROOT / "data" / "fraud" / matfile))
    X = m["features"]
    X = np.asarray(X.todense() if sp.issparse(X) else X, dtype=np.float64)
    y = np.asarray(m["label"]).ravel().astype(np.int64)
    n = y.size
    head_pos = int(y[:lab_start].sum()) if lab_start else 0
    labeled = np.arange(lab_start, n)
    print(f"[{name}] n={n}, positives among first {lab_start}={head_pos} (expected ~0, confirms the unlabeled convention), labeled set |{lab_start}:|={labeled.size}, "
          f"positive rate on labeled set={y[labeled].mean():.3f}", flush=True)

    if cache.exists():
        d = np.load(cache)
        evals, evecs = d["evals"], d["evecs"]
        print(f"[{name}] eigh cache hit {cache.name}", flush=True)
    else:
        if n > 20000:
            print(f"[{name}] WARNING: no cached eigh and n={n}>20000; a dense eigh needs ~{n*n*8/1e9*3:.0f}GB of memory, "
                  f"which requires a large-memory node. Attempting anyway...", flush=True)
        t0 = time.time()
        A = m[adj_key].astype(np.float64)
        A = A.maximum(A.T)               # symmetrize
        A.setdiag(0.0); A.eliminate_zeros()
        deg = np.asarray(A.sum(1)).ravel()
        dinv = 1.0 / np.sqrt(np.clip(deg, 1e-12, None))
        Dinv = sp.diags(dinv)
        L = sp.eye(A.shape[0]) - Dinv @ A @ Dinv
        L = np.asarray(L.todense(), dtype=np.float64)
        L = 0.5 * (L + L.T)
        evals, evecs = np.linalg.eigh(L)
        np.savez(cache, evals=evals, evecs=evecs)
        print(f"[{name}] full eigh done in {time.time()-t0:.1f}s, lam in [{evals.min():.3e},{evals.max():.3f}], "
              f"cached to {cache.name}", flush=True)
    mu, sd = X.mean(0, keepdims=True), X.std(0, keepdims=True) + 1e-8
    X = (X - mu) / sd
    return (torch.as_tensor(evals, dtype=torch.float64),
            torch.as_tensor(evecs, dtype=torch.float64),
            torch.as_tensor(X, dtype=torch.float64),
            torch.as_tensor(y, dtype=torch.float64), labeled)


def load_pyg(name: str):
    """Platonov binary graph -> (lam, evecs, standardized X, y, get_split). Official 10 splits; full eigh cached via bench_common."""
    from torch_geometric.datasets import HeterophilousGraphDataset  # noqa: E402
    from bench_common import _eigh_cached  # noqa: E402
    data = HeterophilousGraphDataset(root=str(ROOT / "data" / "Heterophilous"),
                                     name=name.replace("-", "_").title())[0]
    n = data.num_nodes
    nc = int(data.y.max()) + 1
    if nc != 2:
        raise ValueError(f"{name} is not binary (classes={nc}); the AUC task requires a binary dataset")
    if n > 20000:
        print(f"[{name}] WARNING: n={n}>20000; a dense eigh needs ~{n*n*8/1e9*3:.0f}GB and requires a large-memory node.", flush=True)
    t0 = time.time()
    evals, evecs = _eigh_cached(name, data.edge_index, n)
    X = np.asarray(data.x.numpy(), dtype=np.float64)
    mu, sd = X.mean(0, keepdims=True), X.std(0, keepdims=True) + 1e-8
    X = (X - mu) / sd
    y = data.y.to(torch.float64)
    nsp = data.train_mask.shape[1]
    print(f"[{name}] n={n}, positive rate={float(y.mean()):.3f}, official splits={nsp}, "
          f"eigh {time.time()-t0:.1f}s, lam_max={float(evals.max()):.3f}", flush=True)

    def get_split(seed):
        s = seed % nsp
        idx = lambda m: torch.where(m[:, s])[0].numpy()
        return idx(data.train_mask), idx(data.val_mask), idx(data.test_mask)

    return (evals.to(torch.float64), evecs.to(torch.float64),
            torch.as_tensor(X, dtype=torch.float64), y, get_split)


def load_gad(name: str):
    """GAD .pt (PyG Data) -> (lam, evecs, standardized X, y, get_split). Cached full eigh of the symmetric normalized Laplacian."""
    import torch as _t
    d = _t.load(str(ROOT / "data" / "gad" / f"{name}.pt"), weights_only=False)
    n = int(d.num_nodes)
    y = d.y.to(torch.float64).ravel()
    cache = ROOT / "data" / "gad" / f"{name}_eigh.npz"
    if cache.exists():
        z = np.load(cache); evals, evecs = z["evals"], z["evecs"]
        print(f"[{name}] eigh cache hit {cache.name}", flush=True)
    else:
        t0 = time.time()
        src, dst = d.edge_index.numpy()
        A = sp.coo_matrix((np.ones(src.size), (src, dst)), shape=(n, n)).tocsr()
        A = A.maximum(A.T); A.setdiag(0.0); A.eliminate_zeros()
        deg = np.asarray(A.sum(1)).ravel()
        dinv = 1.0 / np.sqrt(np.clip(deg, 1e-12, None))
        L = sp.eye(n) - sp.diags(dinv) @ A @ sp.diags(dinv)
        L = 0.5 * (np.asarray(L.todense(), dtype=np.float64) + np.asarray(L.todense(), dtype=np.float64).T)
        evals, evecs = np.linalg.eigh(L)
        np.savez(cache, evals=evals, evecs=evecs)
        print(f"[{name}] full eigh {time.time()-t0:.1f}s, lam_max={evals.max():.3f} -> {cache.name}", flush=True)
    X = np.asarray(d.x.numpy(), dtype=np.float64)
    mu, sd = X.mean(0, keepdims=True), X.std(0, keepdims=True) + 1e-8
    X = (X - mu) / sd
    labeled = np.arange(n)
    print(f"[{name}] n={n}, anomaly rate={float(y.mean()):.4f}, feat={X.shape[1]}", flush=True)
    y_lab = y.numpy()
    return (torch.as_tensor(evals, dtype=torch.float64), torch.as_tensor(evecs, dtype=torch.float64),
            torch.as_tensor(X, dtype=torch.float64), y, (lambda seed: stratified_split(y_lab, labeled, seed)))


def load_any(name: str):
    """Unified loader -> (lam, evecs, X, y, get_split). Fraud .mat and GAD .pt use stratified random splits; Platonov uses its official splits."""
    if name in PYG_BINARY:
        return load_pyg(name)
    if name in GAD_DATASETS:
        return load_gad(name)
    lam, evecs, X, y, labeled = load_fraud(name)
    y_lab = y[labeled].numpy()
    return lam, evecs, X, y, (lambda seed: stratified_split(y_lab, labeled, seed))


def auc_score(y_true: np.ndarray, score: np.ndarray) -> float:
    """Mann-Whitney AUC (no sklearn dependency; ties take the average rank)."""
    _, inv, cnt = np.unique(score, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnt)
    avg = {i: (csum[i] - (cnt[i] - 1) / 2.0) for i in range(len(cnt))}
    ranks = np.array([avg[i] for i in inv])
    pos = y_true == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def ap_score(y_true: np.ndarray, score: np.ndarray) -> float:
    """Average precision (area under the PR curve, scores sorted descending)."""
    order = np.argsort(-score)
    yt = y_true[order]
    tp = np.cumsum(yt)
    prec = tp / np.arange(1, len(yt) + 1)
    P = int(yt.sum())
    return float((prec[yt == 1].sum() / P) if P else float("nan"))


FILTERS = {
    "aaa_pr": lambda K: PoleResidueFilter(num_pairs=K, num_real=0, eps=EPS, lam_max=LAM_MAX),
    "cheb": lambda K: ChebFilter(1 + 4 * K, LAM_MAX),
    "bernnet": lambda K: BernNetFilter(1 + 4 * K, LAM_MAX),
    "gpr": lambda K: GPRFilter(1 + 4 * K),
    "jacobi": lambda K: JacobiFilter(1 + 4 * K),
}


def beta_bank_responses(lam: torch.Tensor, bank: int) -> torch.Tensor:
    """BWGNN Beta wavelet bands (fixed, parameter-free): g_{p,q}(lam)=(lam/2)^p (1-lam/2)^q,
    p+q=bank-1, p=0..bank-1. Sweeps smoothly from low-pass (p=0) to high-pass (p=bank-1);
    each band is normalized by its spectral peak. Returns shape (bank, n)."""
    C = bank - 1
    half = (lam / LAM_MAX).clamp(0.0, 1.0)
    one_m = (1.0 - half).clamp(min=0.0)
    rows = []
    for p in range(bank):
        g = (half ** p) * (one_m ** (C - p))
        rows.append(g / (g.max() + 1e-12))
    return torch.stack(rows, 0)


class BankClf(nn.Module):
    """Spectral GNN: B band-passes (learnable rational/polynomial, or fixed Beta) ->
    node-domain concatenation -> linear/MLP head. Efficient forward: the first layer of the
    logit is linear, so U[sum_b (g_b * Xhat) W_b] needs a single O(n^2 * out1) matmul."""

    def __init__(self, fname, K, bank, d, hidden, head, lam):
        super().__init__()
        self.fname, self.bank, self.head = fname, bank, head
        self.is_beta = fname == "beta"
        if self.is_beta:
            self.register_buffer("G", beta_bank_responses(lam, bank))
            self.filts = None
        else:
            self.filts = nn.ModuleList([FILTERS[fname](K) for _ in range(bank)])
        out1 = hidden if head == "mlp" else 1
        self.W1 = nn.Parameter(torch.empty(bank, d, out1, dtype=torch.float64))
        nn.init.kaiming_uniform_(self.W1, a=math.sqrt(5))
        self.b1 = nn.Parameter(torch.zeros(out1, dtype=torch.float64))
        if head == "mlp":
            self.W2 = nn.Parameter(torch.empty(hidden, 1, dtype=torch.float64))
            nn.init.kaiming_uniform_(self.W2, a=math.sqrt(5))
            self.b2 = nn.Parameter(torch.zeros(1, dtype=torch.float64))

    def spectral_params(self) -> int:
        return 0 if self.is_beta else sum(p.numel() for f in self.filts for p in f.parameters())

    def responses(self, lam):
        if self.is_beta:
            return self.G
        return torch.stack([f.response(lam) for f in self.filts], 0)  # (bank, n)

    def forward(self, lam, evecs, xh):
        G = self.responses(lam)                            # (bank, n)
        GX = G.unsqueeze(-1) * xh.unsqueeze(0)             # (bank, n, d)
        inner = torch.einsum("bnd,bdo->no", GX, self.W1)   # (n, out1) -- the whole band loop, cheap
        node = evecs @ inner + self.b1                     # (n, out1) -- the only O(n^2) matmul
        if self.head == "mlp":
            return (torch.relu(node) @ self.W2 + self.b2).squeeze(-1)
        return node.squeeze(-1)


def train_eval(fname, K, bank, head, hidden, lam, evecs, xh, y, tr, va, te, steps, lr=1e-2):
    model = BankClf(fname, K, bank, xh.shape[1], hidden, head, lam)
    pos_w = torch.tensor([(y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1)], dtype=torch.float64)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    best_va, best_te = -1.0, (float("nan"), float("nan"))
    yt_va, yt_te = y[va].numpy(), y[te].numpy()
    ev_every = max(steps // 25, 5)
    for step in range(steps + 1):
        model.train(); opt.zero_grad()
        loss = lossf(model(lam, evecs, xh)[tr], y[tr])
        loss.backward(); opt.step()
        if step % ev_every == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                s = model(lam, evecs, xh).numpy()
            va_auc = auc_score(yt_va, s[va])
            if va_auc > best_va:
                best_va = va_auc
                best_te = (auc_score(yt_te, s[te]), ap_score(yt_te, s[te]))
    return best_te, model.spectral_params()


def stratified_split(y_lab, idx, seed, r_tr=0.4, r_va=0.2):
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for c in (0, 1):
        ic = idx[y_lab == c]; rng.shuffle(ic)
        a, b = int(r_tr * len(ic)), int((r_tr + r_va) * len(ic))
        tr += list(ic[:a]); va += list(ic[a:b]); te += list(ic[b:])
    return np.array(tr), np.array(va), np.array(te)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="amazon", choices=ALL_DATASETS)
    ap.add_argument("--K", type=int, default=3, help="pole pairs / coefficient budget per band-pass (1+4K)")
    ap.add_argument("--bank", type=int, default=1, help="filter bank size (1 = single filter; >1 enables BWGNN-style multi-band)")
    ap.add_argument("--head", default="linear", choices=["linear", "mlp"])
    ap.add_argument("--hidden", type=int, default=16, help="MLP hidden width (used when --head mlp)")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    seeds = [0, 1] if args.quick else [0, 1, 2, 3, 4]
    steps = 150 if args.quick else 400
    fams = ["aaa_pr", "cheb", "bernnet", "gpr", "jacobi"]
    if args.bank > 1:
        fams.append("beta")            # BWGNN's real competitor; with a single filter beta degenerates to a constant and is skipped

    t0 = time.time()
    lam, evecs, X, y, get_split = load_any(args.dataset)
    xh = evecs.transpose(0, 1) @ X
    setup = (f"bank={args.bank} head={args.head}" + (f"(h={args.hidden})" if args.head == "mlp" else "")
             + f" K={args.K} per band")
    print(f"[setup] {setup}; eigh+features {time.time()-t0:.1f}s", flush=True)

    res = {f: {"auc": [], "ap": []} for f in fams}
    spar = {}
    for seed in seeds:
        set_seed(seed)
        tr, va, te = get_split(seed)
        for f in fams:
            set_seed(1000 + seed)
            (auc, apv), sp_n = train_eval(f, args.K, args.bank, args.head, args.hidden,
                                          lam, evecs, xh, y, tr, va, te, steps)
            res[f]["auc"].append(auc); res[f]["ap"].append(apv); spar[f] = sp_n
        line = " | ".join(f"{f}:AUC={np.mean(res[f]['auc']):.4f}" for f in fams)
        print(f"  seed {seed} done ({time.time()-t0:.1f}s)  {line}", flush=True)

    agg = {f: {"auc": [float(np.mean(res[f]["auc"])), float(np.std(res[f]["auc"]))],
               "ap": [float(np.mean(res[f]["ap"])), float(np.std(res[f]["ap"]))],
               "spectral_params": spar[f]} for f in fams}
    print(f"\n=== {args.dataset} fraud ({len(seeds)} seeds, {setup}) ===")
    print(f"  {'filter':9s}{'test AUC':>16s}{'test AP':>16s}{'params':>7s}")
    for f in fams:
        a, p = agg[f]["auc"], agg[f]["ap"]
        print(f"  {f:9s}{a[0]:>10.4f}±{a[1]:.4f}{p[0]:>10.4f}±{p[1]:.4f}{spar[f]:>7d}")
    # Rational vs the best competitor (including beta), reported on both AUC and AP
    rivals = [f for f in fams if f != "aaa_pr"]
    bp_auc = max((agg[f]["auc"][0], f) for f in rivals)
    bp_ap = max((agg[f]["ap"][0], f) for f in rivals)
    d_auc = agg["aaa_pr"]["auc"][0] - bp_auc[0]
    d_ap = agg["aaa_pr"]["ap"][0] - bp_ap[0]
    print(f"\n=== rational vs best competitor ===")
    print(f"  AUC: delta vs {bp_auc[1]:8s} = {d_auc:+.4f} ({'rational ahead' if d_auc > 0 else 'not ahead'})")
    print(f"  AP : delta vs {bp_ap[1]:8s} = {d_ap:+.4f} ({'rational ahead' if d_ap > 0 else 'not ahead'})")

    tag = args.dataset + (f"_bank{args.bank}_{args.head}" if args.bank > 1 else "")
    out = ROOT / "outputs"; out.mkdir(exist_ok=True)
    (out / f"anomaly_{tag}.json").write_text(json.dumps(
        {"dataset": args.dataset, "K": args.K, "bank": args.bank, "head": args.head,
         "hidden": args.hidden, "seeds": seeds, "agg": agg,
         "delta_auc_vs_best_rival": d_auc, "best_auc_rival": bp_auc[1],
         "delta_ap_vs_best_rival": d_ap, "best_ap_rival": bp_ap[1]}, indent=1))
    print(f"-> {out / f'anomaly_{tag}.json'}")


if __name__ == "__main__":
    main()
