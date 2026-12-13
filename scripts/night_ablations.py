"""Local ablation suite (CPU only; each mode runs on its own and writes its own JSON).

modes:
  eps          stability margin eps in {0.01,0.05,0.1,0.2} x sharp cells delta in {0.12,0.06}
  poles        pole-pair count P in {1,2,3,5,8}: saturation curve at delta=0.06
  init         AAA init (generic band-pass prototype delta_proto=0.2, blind to the true delta)
               vs random init at delta in {0.12,0.06}
  targets      target-family variants on Minesweeper: boxcar band-reject (discontinuous) and
               two-band comb at delta in {0.12,0.06}
  graphs       sharp cells on further graphs: Tolokers (real) and the cycle C_10000
               (analytic eigenpairs) at delta in {0.12,0.06}
  noise        label noise 10%/20% at delta=0.06, flips applied to all nodes (test labels too)
  noise_clean  the same flips, but test labels stay clean (only training/validation labels
               are flipped); this is the protocol reported in the paper
  negctl       negative control: random labels, so every method should sit at AUC ~0.5

Run:    python -W ignore scripts/night_ablations.py --mode noise_clean
Output: outputs/night_<mode>.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from anomaly_filter_task import auc_score, load_any  # noqa: E402
from aaa_gnn.filters.pole_residue import PoleResidueFilter  # noqa: E402
from graph_filter_task import BernNetFilter, GPRFilter, JacobiFilter  # noqa: E402
from plugin_sharp_cell import LAM0, gen_task, rand_split  # noqa: E402

torch.manual_seed(0)
HOSTCFG = {"hidden": 64, "dropout": 0.5, "lr": 5e-2, "wd": 5e-4}


def cycle_graph(n=10000):
    """Analytic spectrum and real eigenvectors (Fourier modes) of the cycle C_n."""
    k = np.arange(n)
    lam = 1.0 - np.cos(2 * np.pi * k / n)
    t = np.arange(n)[:, None] * k[None, :] * (2 * np.pi / n)
    V = np.cos(t)
    V[:, 1:(n + 1) // 2] = np.sqrt(2) * np.cos(t[:, 1:(n + 1) // 2])
    if n % 2 == 0:
        half = n // 2
        V[:, half + 1:] = np.sqrt(2) * np.sin(t[:, half + 1:])
    else:
        V[:, (n + 1) // 2:] = np.sqrt(2) * np.sin(t[:, (n + 1) // 2:])
    V /= np.sqrt(n)
    return torch.as_tensor(lam, dtype=torch.float64), torch.as_tensor(V, dtype=torch.float64)


class Host(nn.Module):
    def __init__(self, resp: nn.Module, d_in: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d_in, HOSTCFG["hidden"], dtype=torch.float64),
                                 nn.ReLU(), nn.Dropout(HOSTCFG["dropout"]),
                                 nn.Linear(HOSTCFG["hidden"], 1, dtype=torch.float64))
        self.resp = resp

    def forward(self, lam, evecs, X):
        h = self.mlp(X)
        return (evecs @ (self.resp.response(lam).unsqueeze(-1) * (evecs.T @ h))).squeeze(-1)


def train(resp_fn, lam, evecs, X, y, tr, va, te, steps=300, lr=None, dropout=None):
    global HOSTCFG
    cfg = dict(HOSTCFG)
    if lr is not None: cfg["lr"] = lr
    if dropout is not None: cfg["dropout"] = dropout
    _saved = HOSTCFG; HOSTCFG = cfg
    try:
        model = Host(resp_fn(), X.shape[1])
    finally:
        HOSTCFG = _saved
    # the optimizer uses the overridden cfg
    _cfg = cfg
    pos_w = torch.tensor([(y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1)], dtype=torch.float64)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.Adam(model.parameters(), lr=_cfg["lr"], weight_decay=_cfg["wd"])
    best_va, best_te = -1.0, float("nan")
    yv, yt = y[va].numpy(), y[te].numpy()
    for step in range(steps + 1):
        model.train(); opt.zero_grad()
        loss = lossf(model(lam, evecs, X)[tr], y[tr])
        if not torch.isfinite(loss):
            return float("nan"), True
        loss.backward(); opt.step()
        if step % 10 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                s = model(lam, evecs, X).numpy()
            v = auc_score(yv, s[va])
            if v > best_va:
                best_va, best_te = v, auc_score(yt, s[te])
    return best_te, False


class ARMAFilter(nn.Module):
    """Spectral response of ARMA_S truncated after T iterations (Bianchi et al. style):
    g(λ)=Σ_s b_s(1−(a_s m)^T)/(1−a_s m), m=1−λ, |a|<1 (tanh constraint).
    As T→∞ this tends to the true rational b/(1−a m); a finite T gives a constrained
    polynomial of degree T·S."""

    def __init__(self, stacks=6, T=8):
        super().__init__()
        self.a_raw = nn.Parameter(0.5 * torch.randn(stacks, dtype=torch.float64))
        self.b = nn.Parameter(0.1 * torch.randn(stacks, dtype=torch.float64))
        self.c0 = nn.Parameter(torch.zeros((), dtype=torch.float64))
        self.T = T

    def spectral_params(self):
        return 2 * self.a_raw.numel() + 1

    def response(self, lam):
        m = (1.0 - lam).unsqueeze(-1)                    # (n,1)
        a = torch.tanh(self.a_raw)                       # |a|<1 => |am|<1, stable
        am = a * m                                       # (n,S)
        geo = (1.0 - am ** self.T) / (1.0 - am + 1e-12)  # truncated geometric sum
        return self.c0 + (self.b * geo).sum(-1)


class CayleyFilter(nn.Module):
    """CayleyNet spectral response: g(λ)=c0+2Σ_j Re[c_j ((hλ−i)/(hλ+i))^j]; the poles are
    confined to a one-parameter family set by h."""

    def __init__(self, r=5):
        super().__init__()
        self.c0 = nn.Parameter(torch.zeros((), dtype=torch.float64))
        self.cre = nn.Parameter(0.1 * torch.randn(r, dtype=torch.float64))
        self.cim = nn.Parameter(0.1 * torch.randn(r, dtype=torch.float64))
        self.h_raw = nn.Parameter(torch.zeros((), dtype=torch.float64))

    def spectral_params(self):
        return 2 + 2 * self.cre.numel()

    def response(self, lam):
        h = torch.nn.functional.softplus(self.h_raw) + 0.1
        z = torch.complex(h * lam, -torch.ones_like(lam)) / torch.complex(h * lam, torch.ones_like(lam))
        out = self.c0 * torch.ones_like(lam)
        zp = torch.ones_like(z)
        for j in range(self.cre.numel()):
            zp = zp * z
            out = out + 2.0 * (torch.complex(self.cre[j], self.cim[j]) * zp).real
        return out


class ERGNNStyleFilter(nn.Module):
    """ERGNN-style filter: polynomial numerator over an MLP surrogate denominator
    (softplus+1 keeps it positive). Exact parameter count = 7 (Chebyshev numerator)
    + 25 (MLP 1->8->1 with biases) = 32, i.e. not budget-matched to 13."""

    def __init__(self, num_deg=7, hidden=8):
        super().__init__()
        self.num = ChebFilterLike(num_deg)
        self.mlp = nn.Sequential(nn.Linear(1, hidden, dtype=torch.float64), nn.Tanh(),
                                 nn.Linear(hidden, 1, dtype=torch.float64))

    def spectral_params(self):
        return self.num.theta.numel() + sum(p.numel() for p in self.mlp.parameters())

    def response(self, lam):
        den = torch.nn.functional.softplus(self.mlp(lam.unsqueeze(-1)).squeeze(-1)) + 1.0
        return self.num.response(lam) / den


class ChebFilterLike(nn.Module):
    def __init__(self, K):
        super().__init__()
        self.theta = nn.Parameter(0.1 * torch.randn(K, dtype=torch.float64))

    def response(self, lam):
        x = lam - 1.0
        t_prev, t_cur = torch.ones_like(x), x
        out = self.theta[0] * t_prev + self.theta[1] * t_cur
        for k in range(2, self.theta.numel()):
            t_prev, t_cur = t_cur, 2.0 * x * t_cur - t_prev
            out = out + self.theta[k] * t_cur
        return out


class ChebNetIIFilter(nn.Module):
    """ChebNetII (He, Wei, Xu, Wang; NeurIPS'22): Chebyshev-interpolation reparameterization.

    Minimal faithful implementation:
      instead of Chebyshev coefficients, learn the filter values γ_j at the K+1
      Chebyshev nodes x_j = cos((j+1/2)π/(K+1)), j=0..K (the zeros of T_{K+1});
      the coefficients follow from the discrete Chebyshev transform (Gauss-Chebyshev quadrature)
        w_k = (2/(K+1)) Σ_{j=0}^{K} γ_j T_k(x_j),
      and the response is h(λ̃) = w_0/2 · T_0(λ̃) + Σ_{k=1}^{K} w_k T_k(λ̃),
      with λ̃ = 2λ/λ_max − 1 ∈ [−1,1] (λ_max=2.0, the same scaling as the
      Cheb/GPR/BernNet filters here). By discrete orthogonality h interpolates γ at the
      nodes: h(x_i)=γ_i (self-check to ~1e-12).

      Faithful constraint: γ_j = ReLU(temp_j) (the paper's non-negative node values);
      temp is initialized to 1.0, so γ≡1 and h≡1 at the start (all-pass, as in the
      official reset_parameters).
      Note: the synthetic target g*(λ)=exp(−(λ−λ0)²/(2δ²)) is non-negative everywhere, so
      ReLU at the nodes is no unfair handicap on this target; without the ReLU the filter
      reduces to a linear reparameterization of Chebyshev coefficients (the same function
      class), so the faithful ReLU version is used as a separate arm.

      Budget: budget = K+1 node values = budget spectral parameters (budget=13 => K=12,
      degree 12, the same degree-12 polynomial span as gpr/bernnet/jacobi/cheb).
    """

    def __init__(self, budget: int = 13, lam_max: float = 2.0, dtype=torch.float64):
        super().__init__()
        self.K = int(budget) - 1                      # polynomial degree = budget-1 (budget=13 => K=12)
        self.lam_max = float(lam_max)
        self.temp = nn.Parameter(torch.ones(self.K + 1, dtype=dtype))   # paper init = 1.0
        j = torch.arange(self.K + 1, dtype=dtype)
        x = torch.cos((j + 0.5) * math.pi / (self.K + 1))               # Chebyshev nodes x_j
        Tk = [torch.ones_like(x), x.clone()]                            # T_0, T_1
        for k in range(2, self.K + 1):
            Tk.append(2.0 * x * Tk[-1] - Tk[-2])
        self.register_buffer("Tnode", torch.stack(Tk[: self.K + 1], dim=0))  # (K+1,K+1): T_k(x_j)

    def spectral_params(self) -> int:
        return self.temp.numel()

    def response(self, lam: torch.Tensor) -> torch.Tensor:
        gamma = torch.relu(self.temp)                                   # non-negative node values
        w = (2.0 / (self.K + 1)) * (self.Tnode * gamma.unsqueeze(0)).sum(dim=1)  # (K+1,) coefficients
        t = 2.0 * lam / self.lam_max - 1.0
        t_prev = torch.ones_like(t)
        out = 0.5 * w[0] * t_prev                                       # Σ' convention: k=0 term halved
        if self.K >= 1:
            t_cur = t
            out = out + w[1] * t_cur
            for k in range(2, self.K + 1):
                t_prev, t_cur = t_cur, 2.0 * t * t_cur - t_prev
                out = out + w[k] * t_cur
        return out


RESP = {
    "gpr": lambda budget=13, **kw: GPRFilter(budget),
    "bernnet": lambda budget=13, **kw: BernNetFilter(budget, 2.0),
    "jacobi": lambda budget=13, **kw: JacobiFilter(budget),            # JacobiConv arm
    "chebnetii": lambda budget=13, **kw: ChebNetIIFilter(budget),      # ChebNetII arm
    "rational": lambda eps=0.05, P=3, init=None, **kw: PoleResidueFilter(
        num_pairs=P, num_real=0, eps=eps, lam_max=2.0, init=init),
    "arma": lambda T=8, **kw: ARMAFilter(stacks=6, T=T),
    "armaT2": lambda **kw: ARMAFilter(stacks=6, T=2),
    "cayley": lambda **kw: CayleyFilter(r=5),
    "ergnn": lambda **kw: ERGNNStyleFilter(),
}


def gen_custom(lam, evecs, kind, delta, seed):
    """Synthetic task for the boxcar/comb target families (same structure as gen_task;
    only g* changes)."""
    g = torch.Generator().manual_seed(seed)
    n = lam.shape[0]
    u = torch.randn(n, generator=g, dtype=torch.float64)
    if kind == "polyrand":
        gg = torch.Generator().manual_seed(7)             # fixed random degree-12 polynomial (class limit 0)
        coef = 0.5 * torch.randn(13, generator=gg, dtype=torch.float64)
        x = lam - 1.0
        tp, tc = torch.ones_like(x), x
        gstar = coef[0] * tp + coef[1] * tc
        for k in range(2, 13):
            tp, tc = tc, 2.0 * x * tc - tp
            gstar = gstar + coef[k] * tc
        gstar = (gstar - gstar.mean()) / gstar.std()
    elif kind == "boxcar":
        gstar = 1.0 - ((lam - LAM0).abs() <= delta).to(torch.float64)   # band-reject (discontinuous)
    elif kind == "comb":
        gstar = (torch.exp(-((lam - 0.6) ** 2) / (2 * delta ** 2))
                 + torch.exp(-((lam - 0.95) ** 2) / (2 * delta ** 2)))  # two-band comb
    elif kind == "twoband":
        # sign-type two-band target (transition half-width delta; the transition band is a don't-care zero)
        gstar = torch.sign(lam - LAM0) * ((lam - LAM0).abs() >= delta).to(torch.float64)
    else:
        raise ValueError(kind)
    s = evecs @ (gstar * (evecs.T @ u))
    y = (s > s.median()).to(torch.float64)
    X = torch.cat([u.unsqueeze(1), torch.randn(n, 3, generator=g, dtype=torch.float64)], 1)
    X = (X - X.mean(0)) / X.std(0).clamp_min(1e-12)
    return X, y


def run(mode: str, seeds: int, steps: int):
    rows = []
    add = lambda **kw: (rows.append(kw), print("  " + " ".join(f"{k}={v}" for k, v in kw.items()
          if k != "aucs"), flush=True))

    if mode in ("eps", "poles", "init", "noise", "noise_clean", "negctl", "targets"):
        lam, evecs, _, _, _ = load_any("minesweeper")

    if mode == "eps":
        for delta in (0.12, 0.06):
            for eps in (0.01, 0.05, 0.1, 0.2):
                aucs = []
                for s in range(seeds):
                    X, y = gen_task(lam, evecs, delta, 1000 + s)
                    tr, va, te = rand_split(len(lam), s)
                    a, _ = train(lambda: RESP["rational"](eps=eps), lam, evecs, X, y,
                                 tr, va, te, steps)
                    aucs.append(a)
                add(delta=delta, eps=eps, auc=float(np.mean(aucs)), sd=float(np.std(aucs)), aucs=aucs)

    elif mode == "poles":
        for P in (1, 2, 3, 5, 8):
            aucs = []
            for s in range(seeds):
                X, y = gen_task(lam, evecs, 0.06, 1000 + s)
                tr, va, te = rand_split(len(lam), s)
                a, _ = train(lambda: RESP["rational"](P=P), lam, evecs, X, y, tr, va, te, steps)
                aucs.append(a)
            add(P=P, params=1 + 4 * P, auc=float(np.mean(aucs)), sd=float(np.std(aucs)), aucs=aucs)

    elif mode == "init":
        from aaa_gnn.init.aaa_init import fit_target
        proto = fit_target(lambda l: np.exp(-((l - LAM0) ** 2) / (2 * 0.2 ** 2)),
                           lam_max=2.0, eps=0.05, max_pairs=3)
        for delta in (0.12, 0.06):
            for tag, mk in (("rand", lambda: RESP["rational"]()),
                            ("aaa", lambda: RESP["rational"](init=proto))):
                aucs = []
                for s in range(seeds):
                    X, y = gen_task(lam, evecs, delta, 1000 + s)
                    tr, va, te = rand_split(len(lam), s)
                    a, _ = train(mk, lam, evecs, X, y, tr, va, te, steps)
                    aucs.append(a)
                add(delta=delta, init=tag, auc=float(np.mean(aucs)), sd=float(np.std(aucs)), aucs=aucs)

    elif mode == "targets":
        for kind in ("boxcar", "comb"):
            for delta in (0.12, 0.06):
                for tag in ("gpr", "bernnet", "rational"):
                    aucs = []
                    for s in range(seeds):
                        X, y = gen_custom(lam, evecs, kind, delta, 1000 + s)
                        tr, va, te = rand_split(len(lam), s)
                        a, _ = train(lambda: RESP[tag](), lam, evecs, X, y, tr, va, te, steps)
                        aucs.append(a)
                    add(kind=kind, delta=delta, resp=tag, auc=float(np.mean(aucs)),
                        sd=float(np.std(aucs)), aucs=aucs)

    elif mode == "graphs":
        for gname in ("tolokers", "cycle"):
            if gname == "cycle":
                lam, evecs = cycle_graph(10000)
            else:
                lam, evecs, _, _, _ = load_any(gname)
            for delta in (0.12, 0.06):
                for tag in ("gpr", "bernnet", "rational"):
                    aucs = []
                    for s in range(seeds):
                        X, y = gen_task(lam, evecs, delta, 1000 + s)
                        tr, va, te = rand_split(len(lam), s)
                        a, _ = train(lambda: RESP[tag](), lam, evecs, X, y, tr, va, te, steps)
                        aucs.append(a)
                    add(graph=gname, delta=delta, resp=tag, auc=float(np.mean(aucs)),
                        sd=float(np.std(aucs)), aucs=aucs)

    elif mode in ("noise", "noise_clean"):
        for flip in (0.1, 0.2):
            for tag in ("gpr", "rational"):
                aucs = []
                for s in range(seeds):
                    X, y = gen_task(lam, evecs, 0.06, 1000 + s)
                    g = torch.Generator().manual_seed(500 + s)
                    mask = torch.rand(len(y), generator=g) < flip
                    tr, va, te = rand_split(len(lam), s)
                    if mode == "noise_clean":
                        mask[torch.as_tensor(te)] = False
                    y = y.clone(); y[mask] = 1.0 - y[mask]
                    a, _ = train(lambda: RESP[tag](), lam, evecs, X, y, tr, va, te, steps)
                    aucs.append(a)
                add(flip=flip, resp=tag, auc=float(np.mean(aucs)), sd=float(np.std(aucs)), aucs=aucs)

    elif mode == "negctl":
        for tag in ("gpr", "bernnet", "rational"):
            aucs = []
            for s in range(seeds):
                X, _ = gen_task(lam, evecs, 0.06, 1000 + s)
                g = torch.Generator().manual_seed(900 + s)
                y = (torch.rand(len(lam), generator=g) < 0.5).to(torch.float64)
                tr, va, te = rand_split(len(lam), s)
                a, _ = train(lambda: RESP[tag](), lam, evecs, X, y, tr, va, te, steps)
                aucs.append(a)
            add(resp=tag, auc=float(np.mean(aucs)), sd=float(np.std(aucs)), aucs=aucs)

    out = ROOT / "outputs" / f"night_{mode}.json"
    json.dump({"mode": mode, "seeds": seeds, "steps": steps, "rows": rows},
              open(out, "w"), indent=1, ensure_ascii=False)
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True,
                    choices=["eps", "poles", "init", "targets", "graphs", "noise", "noise_clean",
                             "negctl"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=300)
    args = ap.parse_args()
    t0 = time.time()
    run(args.mode, args.seeds, args.steps)
    print(f"[{args.mode}] total {time.time()-t0:.0f}s")
