"""Shared components of the W1 benchmark sweep (small step S7): dataset registry, models,
training protocol, JSON artifact writing.

Protocol (internal note §4 + §12.2): hidden=64, epochs=1000, early stopping (patience 200, the best
checkpoint by val acc is the one whose test acc is reported); a single hyperparameter budget
lr in {0.01,0.05}, wd in {0,5e-4}, dropout in {0.5,0.7}; our filter parameters get their own
lr x {1,0.1}.
Splits: Planetoid = public split; geom-gcn family / Platonov family = the official 10 splits
(split_id); Amazon = a seed-dependent random 60/20/20 split.
Results always go to `results/{exp}/{dataset}/{method}-s{seed}-sp{split}.json`, carrying the git
commit, the environment fingerprint and every hyperparameter (material for the AAAI
reproducibility checklist, internal note §11).
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from aaa_gnn.filters.pole_residue import PoleResidueFilter
from aaa_gnn.init.aaa_init import fit_target
from aaa_gnn.models.s3_spectral import SpectralConvS3
from aaa_gnn.utils.graph import full_eigh, normalized_laplacian
from aaa_gnn.utils.seed import set_seed

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
EPS = 0.05

#: Dataset decision of internal note §2.2: 10+1 in the main table and 3 in the appendix
MAIN_DATASETS = ["cora", "citeseer", "pubmed", "computers", "photo",
                 "chameleon", "squirrel", "actor", "texas", "cornell"]
LARGE_DATASETS = ["ogbn-arxiv"]  # S4 path, W2
APPENDIX_DATASETS = ["roman-empire", "minesweeper", "tolokers"]


def load_dataset(name: str, seed: int = 0, split_id: int = 0):
    """Returns dict(x f64, y, train/val/test masks, evals, evecs, meta)."""
    name = name.lower()
    if name in ("cora", "citeseer", "pubmed"):
        from torch_geometric.datasets import Planetoid
        data = Planetoid(root=str(DATA / "Planetoid"), name=name.capitalize())[0]
        tr, va, te = data.train_mask, data.val_mask, data.test_mask
    elif name in ("computers", "photo"):
        from torch_geometric.datasets import Amazon
        data = Amazon(root=str(DATA / "Amazon"), name=name.capitalize())[0]
        tr, va, te = _random_split(data.num_nodes, seed)  # 60/20/20 per protocol
    elif name in ("chameleon", "squirrel"):
        from torch_geometric.datasets import WikipediaNetwork
        data = WikipediaNetwork(root=str(DATA / "WikipediaNetwork"), name=name,
                                geom_gcn_preprocess=True)[0]
        tr, va, te = (m[:, split_id] for m in (data.train_mask, data.val_mask,
                                               data.test_mask))
    elif name in ("texas", "cornell"):
        from torch_geometric.datasets import WebKB
        data = WebKB(root=str(DATA / "WebKB"), name=name.capitalize())[0]
        tr, va, te = (m[:, split_id] for m in (data.train_mask, data.val_mask,
                                               data.test_mask))
    elif name == "actor":
        from torch_geometric.datasets import Actor
        data = Actor(root=str(DATA / "Actor"))[0]
        tr, va, te = (m[:, split_id] for m in (data.train_mask, data.val_mask,
                                               data.test_mask))
    elif name in ("roman-empire", "minesweeper", "tolokers"):
        from torch_geometric.datasets import HeterophilousGraphDataset
        data = HeterophilousGraphDataset(root=str(DATA / "Heterophilous"),
                                         name=name.replace("-", "_").title())[0]
        tr, va, te = (m[:, split_id] for m in (data.train_mask, data.val_mask,
                                               data.test_mask))
    else:
        raise ValueError(f"unknown dataset {name}")

    n = data.num_nodes
    evals, evecs = _eigh_cached(name, data.edge_index, n)
    return {"x": data.x.to(torch.float64), "y": data.y,
            "train": tr, "val": va, "test": te,
            "evals": evals, "evecs": evecs, "edge_index": data.edge_index,
            "meta": {"n": n, "classes": int(data.y.max()) + 1}}


def _eigh_cached(name: str, edge_index, n: int):
    """Per-dataset full-eigh cache under data/eigh_cache (graph is seed/split
    independent). Atomic publish via pid-temp + os.replace so concurrent array
    tasks race benignly (identical content, last writer wins)."""
    cache_dir = DATA / "eigh_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{name}.npz"
    if path.exists():
        z = np.load(path)
        return torch.from_numpy(z["evals"]), torch.from_numpy(z["evecs"])
    adj = np.zeros((n, n), dtype=np.float64)
    src, dst = edge_index.numpy()
    adj[src, dst] = 1.0
    adj[dst, src] = 1.0
    evals, evecs = full_eigh(torch.as_tensor(normalized_laplacian(adj),
                                             dtype=torch.float64))
    tmp = cache_dir / f"{name}.{os.getpid()}.tmp.npz"
    np.savez(tmp, evals=evals.numpy(), evecs=evecs.numpy())
    os.replace(tmp, path)
    return evals, evecs


def _random_split(n: int, seed: int, frac=(0.6, 0.2)):
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    n_tr, n_va = int(frac[0] * n), int(frac[1] * n)
    masks = []
    for sl in (order[:n_tr], order[n_tr:n_tr + n_va], order[n_tr + n_va:]):
        m = torch.zeros(n, dtype=torch.bool)
        m[sl] = True
        masks.append(m)
    return tuple(masks)


class DecoupledS3(nn.Module):
    """Main model of internal note §3.3: Dropout -> Linear -> ReLU -> Linear -> S3 filtering
    (shared across channels)."""

    def __init__(self, in_dim, hidden, out_dim, filt, evals, evecs, dropout):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.lin1 = nn.Linear(in_dim, hidden, dtype=torch.float64)
        self.lin2 = nn.Linear(hidden, out_dim, dtype=torch.float64)
        self.conv = SpectralConvS3(filt, evals, evecs)

    def forward(self, ds):
        x = self.dropout(ds["x"])
        x = torch.relu(self.lin1(x))
        return self.conv(self.lin2(self.dropout(x)))


class MLPBaselineGCN(nn.Module):
    """GCN (PyG GCNConv x2, f64) -- the classic anchor baseline."""

    def __init__(self, in_dim, hidden, out_dim, edge_index, dropout):
        super().__init__()
        from torch_geometric.nn import GCNConv
        self.c1 = GCNConv(in_dim, hidden).double()
        self.c2 = GCNConv(hidden, out_dim).double()
        self.edge_index = edge_index
        self.dropout = nn.Dropout(dropout)

    def forward(self, ds):
        x = self.dropout(ds["x"])
        x = torch.relu(self.c1(x, self.edge_index))
        return self.c2(self.dropout(x), self.edge_index)


class APPNPNet(nn.Module):
    """APPNP (fixed PPR rational filter, iterative implementation) -- the fixed-pole control."""

    def __init__(self, in_dim, hidden, out_dim, edge_index, dropout,
                 k: int = 10, alpha: float = 0.1):
        super().__init__()
        from torch_geometric.nn import APPNP as APPNPProp
        self.lin1 = nn.Linear(in_dim, hidden, dtype=torch.float64)
        self.lin2 = nn.Linear(hidden, out_dim, dtype=torch.float64)
        self.prop = APPNPProp(K=k, alpha=alpha)
        self.edge_index = edge_index
        self.dropout = nn.Dropout(dropout)

    def forward(self, ds):
        x = self.dropout(ds["x"])
        x = torch.relu(self.lin1(x))
        return self.prop(self.lin2(self.dropout(x)), self.edge_index)


def build_model(method: str, ds, hp: dict, seed: int):
    """Method registry (internal note §1.2 main table); unimplemented entries raise
    NotImplementedError as a placeholder."""
    set_seed(seed)
    in_dim, classes = ds["x"].shape[1], ds["meta"]["classes"]
    if method == "aaa_pr":
        heat = fit_target(lambda lam: np.exp(-2.0 * lam), eps=EPS)
        filt = PoleResidueFilter(init=heat, eps=EPS)
        return DecoupledS3(in_dim, hp["hidden"], classes, filt,
                           ds["evals"], ds["evecs"], hp["dropout"])
    if method == "aaa_pr_random":  # A1 ablation arm (same architecture, random init)
        heat = fit_target(lambda lam: np.exp(-2.0 * lam), eps=EPS)
        # Pole-count m axis (S16 improvement, the empirical counterpart of the internal note rate
        # theorem): hp['num_pairs'] overrides it; the default is heat's pole count (keeps the
        # original 13-parameter behaviour, backward compatible)
        npairs = hp.get("num_pairs", heat.num_pairs)
        filt = PoleResidueFilter(num_pairs=npairs,
                                 num_real=heat.num_real, eps=EPS)
        return DecoupledS3(in_dim, hp["hidden"], classes, filt,
                           ds["evals"], ds["evecs"], hp["dropout"])
    edge_index, n = ds["edge_index"], ds["meta"]["n"]
    if method == "gcn":
        return MLPBaselineGCN(in_dim, hp["hidden"], classes, edge_index, hp["dropout"])
    if method == "appnp":
        return APPNPNet(in_dim, hp["hidden"], classes, edge_index, hp["dropout"])
    if method == "gprgnn":
        return GPRGNNNet(in_dim, hp["hidden"], classes, edge_index, n, hp["dropout"])
    if method == "bernnet":
        return BernNetNet(in_dim, hp["hidden"], classes, edge_index, n, hp["dropout"])
    if method == "chebnetii":
        return ChebNetIINet(in_dim, hp["hidden"], classes, edge_index, n, hp["dropout"])
    if method == "jacobiconv":
        return JacobiConvNet(in_dim, hp["hidden"], classes, edge_index, n, hp["dropout"])
    if method == "ergnn":
        return ERGNNNet(in_dim, hp["hidden"], classes, edge_index, n, hp["dropout"])
    if method == "optbasis":
        return OptBasisNet(in_dim, hp["hidden"], classes, edge_index, n, hp["dropout"])
    if method == "specformer":
        return SpecformerNet(in_dim, hp["hidden"], classes, hp["dropout"])
    if method == "arma":
        return ARMANet(in_dim, hp["hidden"], classes, edge_index, hp["dropout"])
    if method in ("jacobiconv", "optbasis", "specformer", "ergnn"):
        raise NotImplementedError(f"{method}: registered for W1, adapter pending "
                                  "(official/PyG implementation per internal note §1.2)")
    raise ValueError(f"unknown method {method}")


def train_eval(model, ds, hp: dict, filter_lr_factor: float = 1.0) -> dict:
    """Uniform protocol: Adam, epochs=hp['epochs'], patience=hp['patience'] (on val acc);
    reports the test acc of the best-val checkpoint and the epoch that reached it."""
    filter_param_names = {n for n, _ in model.named_parameters() if ".filter." in n}
    filt_params = [p for n, p in model.named_parameters() if n in filter_param_names]
    rest = [p for n, p in model.named_parameters() if n not in filter_param_names]
    groups = [{"params": rest, "lr": hp["lr"]}]
    if filt_params:
        groups.append({"params": filt_params, "lr": hp["lr"] * filter_lr_factor})
    opt = torch.optim.Adam(groups, weight_decay=hp["wd"])

    y = ds["y"]
    best_val, best_test, best_epoch, bad = -1.0, -1.0, -1, 0
    epoch_ran = -1
    t0 = time.time()
    for epoch in range(hp["epochs"]):
        epoch_ran = epoch
        model.train()
        opt.zero_grad()
        out = model(ds)
        loss = torch.nn.functional.cross_entropy(out[ds["train"]], y[ds["train"]])
        if hasattr(model, "extra_loss"):
            # Method-specific auxiliary objective (e.g. ERGNN's numerator supervision +
            # denominator consistency regularizer)
            loss = loss + model.extra_loss(ds)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            logits = model(ds)
            val = float((logits[ds["val"]].argmax(-1) == y[ds["val"]]).double().mean())
            test = float((logits[ds["test"]].argmax(-1) == y[ds["test"]]).double().mean())
        if val > best_val:
            best_val, best_test, best_epoch, bad = val, test, epoch, 0
        else:
            bad += 1
            if bad >= hp["patience"]:
                break
    return {"best_val": best_val, "test_at_best_val": best_test,
            "best_epoch": best_epoch, "epochs_ran": epoch_ran + 1,
            "seconds": round(time.time() - t0, 2)}


def env_fingerprint() -> dict:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip()
    return {"commit": commit, "python": sys.version.split()[0],
            "torch": torch.__version__, "platform": platform.platform(),
            "device": "cpu" if not torch.cuda.is_available() else
                      torch.cuda.get_device_name(0)}


def write_result(exp: str, dataset: str, method: str, seed: int, split_id: int,
                 hp: dict, metrics: dict) -> Path:
    out = ROOT / "results" / exp / dataset
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{method}-s{seed}-sp{split_id}.json"
    payload = {"exp": exp, "dataset": dataset, "method": method, "seed": seed,
               "split_id": split_id, "hyperparams": hp, "metrics": metrics,
               "env": env_fingerprint()}
    with open(path, "w") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    return path


def _norm_adj_sparse(edge_index, n: int) -> torch.Tensor:
    """Sym-normalized adjacency with self-loops, sparse COO f64 (GPR/Bern/Cheb prop)."""
    from torch_geometric.utils import add_self_loops, degree
    ei, _ = add_self_loops(edge_index, num_nodes=n)
    row, col = ei
    deg = degree(row, n, dtype=torch.float64)
    dinv = deg.pow(-0.5)
    vals = dinv[row] * dinv[col]
    return torch.sparse_coo_tensor(ei, vals, (n, n)).coalesce()


def _laplacian_sparse(edge_index, n: int) -> torch.Tensor:
    """I - D^{-1/2} A D^{-1/2} (no self-loops), sparse COO f64 -- BernNet/ChebNetII convention."""
    from torch_geometric.utils import degree
    row, col = edge_index
    dev = edge_index.device
    deg = degree(row, n, dtype=torch.float64).clamp_min(1.0)
    dinv = deg.pow(-0.5)
    vals = -dinv[row] * dinv[col]
    self_idx = torch.arange(n, device=dev).repeat(2, 1)  # device-aware (W2 GPU)
    idx = torch.cat([edge_index, self_idx], dim=1)
    v = torch.cat([vals, torch.ones(n, dtype=torch.float64, device=dev)])
    return torch.sparse_coo_tensor(idx, v, (n, n)).coalesce()


class GPRGNNNet(nn.Module):
    """GPR-GNN (ICLR'21): K-hop propagation after an MLP, one learnable coefficient per hop,
    PPR initialization (official convention)."""

    def __init__(self, in_dim, hidden, out_dim, edge_index, n, dropout,
                 k_hops: int = 10, alpha: float = 0.1):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden, dtype=torch.float64)
        self.lin2 = nn.Linear(hidden, out_dim, dtype=torch.float64)
        gamma = alpha * (1.0 - alpha) ** np.arange(k_hops + 1)
        gamma[-1] = (1.0 - alpha) ** k_hops
        self.gamma = nn.Parameter(torch.as_tensor(gamma, dtype=torch.float64))
        self.prop = _norm_adj_sparse(edge_index, n)
        self.dropout = nn.Dropout(dropout)

    def forward(self, ds):
        x = self.dropout(ds["x"])
        x = torch.relu(self.lin1(x))
        x = self.lin2(self.dropout(x))
        out = self.gamma[0] * x
        for k in range(1, self.gamma.numel()):
            x = torch.sparse.mm(self.prop, x)
            out = out + self.gamma[k] * x
        return out


class BernNetNet(nn.Module):
    """BernNet (NeurIPS'21): Bernstein-basis propagation, ReLU constraining the coefficients to
    be non-negative (official convention)."""

    def __init__(self, in_dim, hidden, out_dim, edge_index, n, dropout, order: int = 10):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden, dtype=torch.float64)
        self.lin2 = nn.Linear(hidden, out_dim, dtype=torch.float64)
        self.theta = nn.Parameter(torch.ones(order + 1, dtype=torch.float64))
        self.lap = _laplacian_sparse(edge_index, n)
        self.order = order
        self.dropout = nn.Dropout(dropout)

    def forward(self, ds):
        from math import comb
        x = self.dropout(ds["x"])
        x = torch.relu(self.lin1(x))
        x = self.lin2(self.dropout(x))
        coef = torch.relu(self.theta)
        k_order = self.order
        lx = [x]  # L^k x
        for _ in range(k_order):
            lx.append(torch.sparse.mm(self.lap, lx[-1]))
        out = 0.0
        for k in range(k_order + 1):
            term = lx[k]  # now apply (2I - L)^{K-k}
            for _ in range(k_order - k):
                term = 2.0 * term - torch.sparse.mm(self.lap, term)
            out = out + (coef[k] * comb(k_order, k) / (2.0 ** k_order)) * term
        return out


class ChebNetIINet(nn.Module):
    """ChebNetII (NeurIPS'22): Chebyshev interpolation reparameterization (coefficients = an
    interpolatory combination of values at the Chebyshev nodes)."""

    def __init__(self, in_dim, hidden, out_dim, edge_index, n, dropout, order: int = 10):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden, dtype=torch.float64)
        self.lin2 = nn.Linear(hidden, out_dim, dtype=torch.float64)
        self.gamma = nn.Parameter(torch.ones(order + 1, dtype=torch.float64))
        self.lap = _laplacian_sparse(edge_index, n)
        self.order = order
        self.dropout = nn.Dropout(dropout)
        nodes = np.cos((np.arange(order + 1) + 0.5) * np.pi / (order + 1))
        cheb_at_nodes = np.cos(np.outer(np.arange(order + 1),
                                        np.arccos(nodes)))  # T_k(x_j)
        self.register_buffer("interp", torch.as_tensor(cheb_at_nodes))

    def forward(self, ds):
        x = self.dropout(ds["x"])
        x = torch.relu(self.lin1(x))
        x = self.lin2(self.dropout(x))
        # w_k = (2 - 1[k=0])/(K+1) * sum_j gamma_j T_k(x_j)
        w = (self.interp @ self.gamma) * (2.0 / (self.order + 1))
        w[0] = w[0] / 2.0
        # L~ = L - I  (lam_max = 2), Chebyshev recurrence
        t_prev = x
        t_cur = torch.sparse.mm(self.lap, x) - x
        out = w[0] * t_prev + w[1] * t_cur
        for k in range(2, self.order + 1):
            t_next = 2.0 * (torch.sparse.mm(self.lap, t_cur) - t_cur) - t_prev
            t_prev, t_cur = t_cur, t_next
            out = out + w[k] * t_cur
        return out


class JacobiConvNet(nn.Module):
    """JacobiConv (ICML'22): Jacobi basis (a=b=1 by default) + PCD coefficient decomposition
    (a running product of tanh-bounded alphas inside the recurrence, official PolyConv.py
    convention, domain map (l,r)=(-1,1), i.e. the identity); propagation matrix = normalized
    adjacency with self-loops (spectrum contained in (-1,1]). As for every other baseline in
    this table, the backbone is a two-layer MLP plus per-order combination coefficients (basis
    and PCD faithful, backbone under the shared protocol)."""

    def __init__(self, in_dim, hidden, out_dim, edge_index, n, dropout,
                 order: int = 10, a: float = 1.0, b: float = 1.0,
                 basealpha: float = 1.0):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden, dtype=torch.float64)
        self.lin2 = nn.Linear(hidden, out_dim, dtype=torch.float64)
        self.raw_alphas = nn.Parameter(torch.ones(order, dtype=torch.float64))
        self.gammas = nn.Parameter(torch.ones(order + 1, dtype=torch.float64))
        self.adj = _norm_adj_sparse(edge_index, n)
        self.order, self.a, self.b = order, a, b
        self.basealpha = basealpha
        self.dropout = nn.Dropout(dropout)

    def _jacobi_next(self, ell, xs, alphas):
        a, b, adj = self.a, self.b, self.adj
        if ell == 1:
            # (l,r)=(-1,1): coef1=(a-b)/2, coef2=(a+b+2)/2
            return alphas[0] * ((a - b) / 2.0 * xs[-1]
                                + (a + b + 2) / 2.0 * torch.sparse.mm(adj, xs[-1]))
        coef_l = 2 * ell * (ell + a + b) * (2 * ell - 2 + a + b)
        coef_lm1_1 = (2 * ell + a + b - 1) * (2 * ell + a + b) * (2 * ell + a + b - 2)
        coef_lm1_2 = (2 * ell + a + b - 1) * (a ** 2 - b ** 2)
        coef_lm2 = 2 * (ell - 1 + a) * (ell - 1 + b) * (2 * ell + a + b)
        tmp1 = alphas[ell - 1] * (coef_lm1_1 / coef_l)
        tmp2 = alphas[ell - 1] * (coef_lm1_2 / coef_l)
        tmp3 = alphas[ell - 1] * alphas[ell - 2] * (coef_lm2 / coef_l)
        nx = tmp1 * torch.sparse.mm(self.adj, xs[-1]) - tmp2 * xs[-1]
        return nx - tmp3 * xs[-2]

    def forward(self, ds):
        x = self.dropout(ds["x"])
        x = torch.relu(self.lin1(x))
        x = self.lin2(self.dropout(x))
        alphas = [self.basealpha * torch.tanh(r) for r in self.raw_alphas]
        xs = [x]
        for ell in range(1, self.order + 1):
            xs.append(self._jacobi_next(ell, xs, alphas))
        out = self.gammas[0] * xs[0]
        for k in range(1, self.order + 1):
            out = out + self.gammas[k] * xs[k]
        return out


class SpecformerNet(nn.Module):
    """Specformer (ICLR'23, official DSL-Lab/Specformer Node convention):
    sinusoidal encoding of the eigenvalue set ($\\lambda \\times 100$ into the standard
    sinusoidal encoding, concatenated with the raw value) -> self-attention over the eigenvalue
    sequence (LN -> MHA -> residual -> FFN -> residual) -> linear decoding of a per-head "new
    spectral response" $g_i(\\lambda)$ -> the multi-head spectral bases
    $U\\,\\mathrm{diag}(g_i)\\,U^\\top h$ concatenated with $h$ and aggregated linearly
    (SpecLayer), nlayer layers in total. The eigendecomposition reuses the pre-warmed eigh cache
    (ds['evals'/'evecs'], same source as S3).
    The architecture is fixed to the mode of the official Node configs: nlayer=2, hidden=32,
    heads=2, tran_dropout=0.2 (the official code tunes 1-4 heads and three dropout rates per
    dataset; under the shared protocol we take the mode and declare it in the table note);
    optimization hyperparameters (lr/wd/dropout) use the same 8-point grid as every other
    method, and the grid dropout acts as both feat_dropout and prop_dropout."""

    def __init__(self, in_dim, hidden_unused, out_dim, dropout,
                 d: int = 32, heads: int = 2, nlayer: int = 2,
                 tran_dropout: float = 0.2):
        super().__init__()
        self.d, self.heads, self.nlayer = d, heads, nlayer
        self.feat_enc = nn.Linear(in_dim, d, dtype=torch.float64)
        # SineEncoding: div_term as in the official code (half as many frequencies as hidden
        # dims), with the raw value concatenated to the input
        half = d // 2
        div = torch.exp(torch.arange(0, d, 2, dtype=torch.float64)
                        * (-np.log(10000.0) / d))[:half]
        self.register_buffer("div", div)
        self.eig_in = nn.Linear(d + 1, d, dtype=torch.float64)
        self.ln1 = nn.LayerNorm(d, dtype=torch.float64)
        self.ln2 = nn.LayerNorm(d, dtype=torch.float64)
        self.mha = nn.MultiheadAttention(d, heads, dropout=tran_dropout).double()
        self.ffn = nn.Sequential(nn.Linear(d, d, dtype=torch.float64), nn.ReLU(),
                                 nn.Linear(d, d, dtype=torch.float64))
        self.decoder = nn.Linear(d, heads, dtype=torch.float64)
        self.combines = nn.ModuleList(
            nn.Linear(d * (heads + 1), d, dtype=torch.float64)
            for _ in range(nlayer))
        self.classifier = nn.Linear(d, out_dim, dtype=torch.float64)
        self.dropout = nn.Dropout(dropout)

    def _new_eigs(self, e):
        # (N,) -> (N, heads): encode + self-attention + decode
        pos = e.unsqueeze(1) * 100.0 * self.div  # (N, d/2)
        z = torch.cat([e.unsqueeze(1), torch.sin(pos), torch.cos(pos)], dim=1)
        z = self.eig_in(z).unsqueeze(1)          # (N, 1, d) sequence x batch 1
        a, _ = self.mha(self.ln1(z), self.ln1(z), self.ln1(z))
        z = z + a
        z = z + self.ffn(self.ln2(z))
        return self.decoder(z.squeeze(1))        # (N, heads)

    def forward(self, ds):
        e, u = ds["evals"], ds["evecs"]
        g = self._new_eigs(e)                    # (N, heads)
        h = self.feat_enc(self.dropout(ds["x"]))
        for lin in self.combines:
            utx = u.T @ h                        # (N, d)
            bases = [u @ (g[:, i:i + 1] * utx) for i in range(self.heads)]
            h = torch.relu(lin(self.dropout(torch.cat([h, *bases], dim=1))))
        return self.classifier(self.dropout(h))


class OptBasisNet(nn.Module):
    """OptBasisGNN (ICML'23, NormalBasis convention of the official FarOptBasis): a
    signal-adaptive orthonormal basis -- per-channel three-term recurrence + on-the-fly
    Gram-Schmidt ($h_{k+1} \\propto A h_k$ minus its projections onto $h_k$ and $h_{k-1}$, then
    column-normalized), with per-channel learnable combination coefficients of shape (C, K+1).
    The backbone matches the official one: a two-layer MLP into class space, then the basis
    recurrence. alphas use a neutral initialization (only order 0 is 1 -> the output starts from
    normalized logits; the official initialization could not be confirmed from the source
    excerpt, so this is declared as a reproduction choice, as for ERGNN). Propagation matrix =
    normalized adjacency with self-loops."""

    def __init__(self, in_dim, hidden, out_dim, edge_index, n, dropout,
                 order: int = 10):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden, dtype=torch.float64)
        self.lin2 = nn.Linear(hidden, out_dim, dtype=torch.float64)
        # Official init: only order 0 is 1 (confirmed from the NormalBasisNN.__init__ excerpt);
        # channels = hidden dim
        a0 = torch.zeros(hidden, order + 1, dtype=torch.float64)
        a0[:, 0] = 1.0
        self.alphas = nn.Parameter(a0)
        self.adj = _norm_adj_sparse(edge_index, n)
        self.order = order
        self.dropout = nn.Dropout(dropout)

    def forward(self, ds):
        # Official order: fc1 -> act -> dropout -> (+1e-5 white noise to avoid degenerate
        # columns) -> column normalization -> basis recurrence and combination in hidden space
        # -> dropout -> fc2 (the last layer restores the scale)
        x = self.dropout(ds["x"])
        x = torch.relu(self.lin1(x))
        x = self.dropout(x)
        x = x + torch.randn_like(x) * 1e-5
        h_last = x / torch.clamp(torch.norm(x, dim=0), min=1e-8)
        h_second = torch.zeros_like(h_last)
        out = self.alphas[:, 0] * h_last
        for k in range(1, self.order + 1):
            v = torch.sparse.mm(self.adj, h_last)
            v = v - torch.einsum("nh,nh->h", v, h_last) * h_last
            v = v - torch.einsum("nh,nh->h", v, h_second) * h_second
            v = v / torch.clamp(torch.norm(v, dim=0), min=1e-8)
            out = out + self.alphas[:, k] * v
            h_second, h_last = h_last, v
        return self.lin2(self.dropout(out))


class ERGNNNet(nn.Module):
    """ERGNN (ICASSP'25, arXiv:2412.19106): an explicitly optimized rational filter --
    numerator = Chebyshev filtering (in class space, directly supervised by CE), denominator =
    a 2x64 MLP surrogate that implicitly approximates $Q(L)^{-1}$ through the soft-label
    consistency regularizer $CE(Z^{(1)}, Q(L)Z^{(2)})$.
    Total loss $\\eta CE(Z^{(1)},Y)+\\xi CE(Z^{(2)},Y)+L_r$; the paper gives no values for
    $\\eta,\\xi$, so we take 1.0 and declare it in the docs. **No pole / denominator stability
    constraint** (the contrast point against our stable-by-construction design).
    No official code exists, so this follows the method section of the paper faithfully; the CE
    in $L_r$ is the soft-label cross entropy (the standard reading of a CE between
    representations) and is applied to all nodes."""

    def __init__(self, in_dim, hidden, out_dim, edge_index, n, dropout,
                 order: int = 10, eta: float = 1.0, xi: float = 1.0):
        super().__init__()
        self.lin_in = nn.Linear(in_dim, out_dim, dtype=torch.float64)
        # Neutral initialization: P=Q=1 (only the T_0 coefficient is 1) -- the rational filter
        # starts from the identity response; all-ones raw Chebyshev coefficients would start
        # from a wildly oscillating response (cora smoke test collapsed to 0.34)
        a0 = torch.zeros(order + 1, dtype=torch.float64)
        a0[0] = 1.0
        self.alphas = nn.Parameter(a0.clone())
        self.betas = nn.Parameter(a0.clone())
        self.mlp_g = nn.Sequential(
            nn.Linear(out_dim, hidden, dtype=torch.float64), nn.ReLU(),
            nn.Linear(hidden, out_dim, dtype=torch.float64))
        self.lap = _laplacian_sparse(edge_index, n)
        self.order = order
        self.eta, self.xi = eta, xi
        self.dropout = nn.Dropout(dropout)
        self._z1 = None

    def _cheb_apply(self, coefs, x):
        # T_k(L~) with L~ = L - I (lambda_max = 2 normalization), same convention as ChebNetII
        t_prev = x
        t_cur = torch.sparse.mm(self.lap, x) - x
        out = coefs[0] * t_prev + coefs[1] * t_cur
        for _ in range(2, self.order + 1):
            t_next = 2.0 * (torch.sparse.mm(self.lap, t_cur) - t_cur) - t_prev
            t_prev, t_cur = t_cur, t_next
            out = out + coefs[_] * t_cur
        return out

    def forward(self, ds):
        z0 = self.lin_in(self.dropout(ds["x"]))
        z1 = self._cheb_apply(self.alphas, z0)
        z2 = self.mlp_g(self.dropout(z1))
        self._z1 = z1
        self._z2 = z2
        return z2

    def extra_loss(self, ds):
        y, mask = ds["y"], ds["train"]
        ce = torch.nn.functional.cross_entropy
        l_nume = ce(self._z1[mask], y[mask])
        qz2 = self._cheb_apply(self.betas, self._z2)
        # Soft-label CE: target = softmax(Z1), input = log_softmax(Q(L)Z2), over all nodes
        l_r = -(torch.softmax(self._z1, dim=1)
                * torch.log_softmax(qz2, dim=1)).sum(dim=1).mean()
        # The main loop already accounts for CE(Z2,Y) (xi term = 1); add the eta numerator term + L_r here
        return self.eta * l_nume + l_r


class ARMANet(nn.Module):
    """ARMA (TPAMI'21, PyG ARMAConv): rational in form, realized by a truncated polynomial iteration."""

    def __init__(self, in_dim, hidden, out_dim, edge_index, dropout):
        super().__init__()
        from torch_geometric.nn import ARMAConv
        self.c1 = ARMAConv(in_dim, hidden, num_stacks=2, num_layers=1,
                           dropout=dropout).double()
        self.c2 = ARMAConv(hidden, out_dim, num_stacks=2, num_layers=1,
                           dropout=dropout).double()
        self.edge_index = edge_index
        self.dropout = nn.Dropout(dropout)

    def forward(self, ds):
        x = self.dropout(ds["x"])
        x = torch.relu(self.c1(x, self.edge_index))
        return self.c2(self.dropout(x), self.edge_index)
