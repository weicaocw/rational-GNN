"""GPU microbenchmark (upgrades the Limitations section's "GPU untested" into a
measurement; torch-only, no cupy dependency).

Measured on a single GPU (roman-empire n=22,662 + tolokers n=11,758, both fp32
and fp64):
  1) SpMV chain (degree-12 polynomial forward = the GPR main kernel; also the
     dominant kernel of the GMRES arm), GPU vs CPU;
  2) hand-written GMRES (restart 80, rtol 1e-9 fp64 / 1e-6 fp32) solving one full
     column, GPU vs CPU;
  3) triangular solve: torch CUDA has no sparse triangular-solve kernel (a
     structural fact, recorded as such); as a counterpoint, feasibility and
     timing of GPU dense LU (torch.linalg.lu_factor/solve, n=22,662 complex).
Artifact: outputs/microbench_gpu.json
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import plugin_host_matvec as M  # noqa: E402


def t_sync(fn, repeat=5, cuda=False):
    if cuda:
        torch.cuda.synchronize()
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return min(ts)


def gmres_torch(A_mm, b, rtol, restart=80, maxiter=400):
    """Minimal restarted GMRES; A_mm: v -> A v. Returns the iteration count."""
    n = b.shape[0]
    x = torch.zeros_like(b)
    r = b - A_mm(x)
    bnorm = torch.linalg.norm(b)
    it = 0
    while it < maxiter:
        beta = torch.linalg.norm(r)
        if beta / bnorm < rtol:
            break
        V = [r / beta]
        H = torch.zeros(restart + 1, restart, dtype=b.dtype, device=b.device)
        g = torch.zeros(restart + 1, dtype=b.dtype, device=b.device)
        g[0] = beta
        k = 0
        for k in range(restart):
            w = A_mm(V[k])
            for i in range(k + 1):
                H[i, k] = torch.dot(V[i].conj(), w)
                w = w - H[i, k] * V[i]
            H[k + 1, k] = torch.linalg.norm(w)
            it += 1
            if H[k + 1, k].abs() < 1e-14:
                break
            V.append(w / H[k + 1, k])
            y = torch.linalg.lstsq(H[:k + 2, :k + 1], g[:k + 2]).solution
            res = torch.linalg.norm(g[:k + 2] - H[:k + 2, :k + 1] @ y)
            if res / bnorm < rtol:
                break
        y = torch.linalg.lstsq(H[:k + 2, :k + 1], g[:k + 2]).solution
        x = x + torch.stack(V[:k + 1], 1) @ y
        r = b - A_mm(x)
    return x, it


def run(ds_name: str, dev: str, dt):
    from torch_geometric.datasets import HeterophilousGraphDataset
    HET = {"roman-empire": "Roman-empire", "tolokers": "Tolokers"}
    data = HeterophilousGraphDataset(root=str(ROOT / "data" / "Heterophilous"),
                                     name=HET[ds_name])[0]
    n = data.num_nodes
    _, Lcsc = M.norm_lap(data.edge_index, n)
    coo = Lcsc.tocoo()
    idx = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long)
    val = torch.tensor(coo.data, dtype=dt)
    L = torch.sparse_coo_tensor(idx, val, (n, n)).coalesce().to(dev).to_sparse_csr()
    cols = 18 if ds_name == "roman-empire" else 2
    B = torch.randn(n, cols, dtype=dt, device=dev)

    out = {"dataset": ds_name, "device": dev, "dtype": str(dt), "n": n,
           "nnz": int(Lcsc.nnz), "cols": cols}

    def chain():
        X = B
        acc = B.clone()
        for _ in range(12):
            X = L @ X
            acc = acc + X
        return acc
    out["poly12_chain_s"] = t_sync(chain, cuda=(dev == "cuda"))

    # GMRES arm: complex shift (L - z I), z=0.9+0.5i (same shape as the real
    # pipeline: complex pole, system far from singular)
    cdt = torch.complex128 if dt == torch.float64 else torch.complex64
    Lc = torch.sparse_csr_tensor(L.crow_indices(), L.col_indices(),
                                 L.values().to(cdt), (n, n), device=dev)
    shift = complex(0.9, 0.5)
    A_mm = lambda v: (Lc @ v.unsqueeze(1)).squeeze(1) - shift * v
    b = B[:, 0].contiguous().to(cdt)
    rtol = 1e-9 if dt == torch.float64 else 1e-6
    t0 = time.perf_counter()
    if dev == "cuda":
        torch.cuda.synchronize()
        t0 = time.perf_counter()
    x, iters = gmres_torch(A_mm, b, rtol)
    if dev == "cuda":
        torch.cuda.synchronize()
    out["gmres_1col_s"] = time.perf_counter() - t0
    out["gmres_iters"] = int(iters)
    res = torch.linalg.norm(b - A_mm(x)) / torch.linalg.norm(b)
    out["gmres_relres"] = float(res)
    return out


def dense_lu_gpu(nmax=22662):
    """GPU dense-LU feasibility (n=22,662 complex = 8.2GB): time factor + solve."""
    from torch_geometric.datasets import HeterophilousGraphDataset
    data = HeterophilousGraphDataset(root=str(ROOT / "data" / "Heterophilous"),
                                     name="Roman-empire")[0]
    n = data.num_nodes
    _, Lcsc = M.norm_lap(data.edge_index, n)
    try:
        A = torch.tensor(Lcsc.toarray(), dtype=torch.complex64, device="cuda")
        A.diagonal().sub_(0.5 + 0.1j)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        LUf, piv = torch.linalg.lu_factor(A)
        torch.cuda.synchronize()
        t_f = time.perf_counter() - t0
        Bc = torch.randn(n, 18, dtype=torch.complex64, device="cuda")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = torch.linalg.lu_solve(LUf, piv, Bc)
        torch.cuda.synchronize()
        t_s = time.perf_counter() - t0
        return {"ok": True, "n": n, "dtype": "complex64",
                "factor_s": t_f, "solve18_s": t_s,
                "mem_gb": n * n * 8 / 1e9}
    except Exception as e:  # e.g. OOM
        return {"ok": False, "err": str(e)[:200]}


if __name__ == "__main__":
    res = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "torch": torch.__version__, "runs": [], "notes": [
        "torch CUDA has no sparse triangular-solve kernel: the LU path's "
        "2P solve batches have no standard-stack GPU implementation "
        "(cuSPARSE csrsm is the specialist route, not deployed here)."]}
    assert torch.cuda.is_available(), "no CUDA device"
    for ds in ("roman-empire", "tolokers"):
        for dev in ("cuda", "cpu"):
            for dt in (torch.float32, torch.float64):
                r = run(ds, dev, dt)
                res["runs"].append(r)
                print(f"[{ds} {dev} {dt}] chain={r['poly12_chain_s']:.4f}s "
                      f"gmres1col={r['gmres_1col_s']:.3f}s ({r['gmres_iters']} it, "
                      f"relres {r['gmres_relres']:.1e})", flush=True)
    res["dense_lu_gpu"] = dense_lu_gpu()
    print("dense LU:", res["dense_lu_gpu"], flush=True)
    json.dump(res, open(ROOT / "outputs" / "microbench_gpu.json", "w"), indent=1)
    print("saved outputs/microbench_gpu.json")
