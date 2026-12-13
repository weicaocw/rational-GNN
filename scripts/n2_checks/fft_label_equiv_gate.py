"""Equivalence parity gate on cycle graphs: "eigendecomposition-free FFT label
construction" vs "dense eigenvector construction".

Background: the cov7e5 (N=7x10^5) end-to-end unit generates its Gaussian band-pass
Bayes labels without any eigendecomposition, via an FFT identity (the `sharpbig`
branch of cluster_unit.py). The paper states that this construction is exactly
algebraically equivalent to the dense eigenvector construction (N=10^3 numerical
parity ~2e-13, zero flips of the binarized labels). That parity number previously
had no on-disk artifact; this script persists the parity recomputation.

Mathematical core of the equivalence: the normalized Laplacian of the cycle C_N,
L = I - (1/2)(P+P^T), is circulant, so its eigenvectors are exactly the DFT basis
and its eigenvalues are lambda_k = 1 - cos(2*pi*k/N). Hence for any spectral
filter function g,
    g(L) u = U diag(g(Lambda)) U^T u = IFFT( g(lambda_k) * FFT(u) )    (circular-convolution theorem; an algebraic identity for every N)
The left-hand side is a dense eigenvector-matrix matmul; the right-hand side is
eigendecomposition-free FFT -- the two differ only by floating-point rounding.
This is not "validated at N=1000 and then extrapolated": the identity holds for
all N; the numerical parity merely verifies that the implementation is bug-free
and that the label threshold margin is >> rounding error (zero flips).

Two independent references (mirroring the earlier dual-path cross-check:
"re-running the units construction: 1.944e-13 / fully independent implementation:
3.2e-15"):
  (A) dense_eigvec_matmul -- explicitly build the dense DFT eigenvector matrix F,
      then a dense matvec (literally the "dense eigenvector construction"). The
      dense matvec accumulates O(N*eps) rounding => ~1e-13 at N=10^3, ~1e-12 at
      N=10^4 (linear in N), the same order as the quoted ~2e-13 and the
      cross-check's 1.944e-13; this is the reference quoted in the paper.
  (B) numerical_eigh -- numerically recompute the eigendecomposition with
      numpy.linalg.eigh, then matvec (a fully independent numerical path);
      reconstruction in a well-conditioned orthogonal basis => ~1e-15 (same order
      as the independent implementation's 3.2e-15), used as an independent
      cross-check.
Both references show 0 label flips.

The FFT path mirrors cluster_unit.py:334-366 (`sharpbig` branch) line by line
(u seeding, lambda_k, gstar, s, median threshold).

Usage: ./.venv/bin/python scripts/n2_checks/fft_label_equiv_gate.py [--fast]
    --fast skips the numerical_eigh run at N=10^4 (keeps only the dense-matmul
    main reference, for quick re-runs).
Artifact: outputs/fft_label_equiv.json
    fft_label_parity: per-N max_abs_diff (both references) / label_flips /
      threshold margin / safety factor;
    endtoend_paired_n5: cov7e5 end-to-end 5-seed paired differences reported as a
      paired-t interval (replacing an indefensible bootstrap +/-0.05pt), recomputed
      from outputs/units_r6/ as per-seed range + paired-t 95% CI + t-test p.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"

# cov7e5 unit protocol (consistent with cluster_unit.py sharpbig and manifest_r6_cov7e5)
DELTA, LAM0 = 0.06, 0.75


def fft_labels(n: int, delta: float, lam0: float, seed: int):
    """Eigendecomposition-free FFT path: line-by-line mirror of cluster_unit.py:361-366.
    Returns (u, s_fft, gstar, lam_k)."""
    gg = torch.Generator().manual_seed(1000 + seed)
    u = torch.randn(n, generator=gg, dtype=torch.float64).numpy()
    lam_k = 1.0 - np.cos(2.0 * np.pi * np.arange(n) / n)          # cycle eigenvalues (FFT ordering)
    gstar = np.exp(-((lam_k - lam0) ** 2) / (2.0 * delta * delta))
    s = np.real(np.fft.ifft(gstar * np.fft.fft(u)))
    return u, s, gstar, lam_k


def dense_eigvec_matmul(u, gstar):
    """(A) Explicit dense DFT eigenvector matrix F (the exact circulant eigenvectors) + dense matvec.
    s = Re( F . diag(gstar) . F^H . u ); algebraically equivalent to the FFT path for
    every N, difference = dense-matvec rounding O(N*eps)."""
    n = len(u)
    k = np.arange(n)
    F = np.exp(-2j * np.pi * np.outer(k, k) / n) / np.sqrt(n)     # unitary DFT matrix (columns = circulant eigenvectors)
    coeff = F.conj().T @ u
    return np.real(F @ (gstar * coeff))


def numerical_eigh(u, delta, lam0, n):
    """(B) Numerical eigendecomposition of the dense normalized Laplacian via
    numpy.linalg.eigh, then matvec (a fully independent numerical path)."""
    import scipy.sparse as sp
    idx = np.arange(n)
    rws = np.concatenate([idx, idx, idx])
    cls = np.concatenate([idx, (idx + 1) % n, (idx - 1) % n])
    vls = np.concatenate([np.ones(n), -0.5 * np.ones(n), -0.5 * np.ones(n)])
    Ld = sp.coo_matrix((vls, (rws, cls)), shape=(n, n)).toarray()
    w, V = np.linalg.eigh(Ld)
    g = np.exp(-((w - lam0) ** 2) / (2.0 * delta * delta))
    return V @ (g * (V.T @ u))


def parity_one(n, delta, lam0, seed, with_eigh):
    u, s_fft, gstar, _ = fft_labels(n, delta, lam0, seed)
    y_fft = (s_fft > np.median(s_fft)).astype(int)
    margin = float(np.min(np.abs(s_fft - np.median(s_fft))))     # margin from the closest node to the (median) threshold

    def diff_flips(s_ref):
        s_ref = np.asarray(s_ref)
        mad = float(np.max(np.abs(s_fft - s_ref)))
        y_ref = (s_ref > np.median(s_ref)).astype(int)
        return mad, int(np.sum(y_fft != y_ref))

    mad_A, flip_A = diff_flips(dense_eigvec_matmul(u, gstar))
    rec = {
        "n": n, "seed": seed, "delta": delta, "lam0": lam0,
        "dense_eigvec_matmul": {
            "max_abs_diff": mad_A, "label_flips": flip_A,
            "min_threshold_margin": margin, "safety_factor": margin / mad_A},
    }
    if with_eigh:
        mad_B, flip_B = diff_flips(numerical_eigh(u, delta, lam0, n))
        rec["numerical_eigh"] = {
            "max_abs_diff": mad_B, "label_flips": flip_B,
            "min_threshold_margin": margin, "safety_factor": margin / mad_B}
    return rec


def endtoend_paired_n5():
    """cov7e5 end-to-end 5-seed paired differences as a paired-t interval
    (replacing the indefensible bootstrap CI)."""
    cov = {}
    for f in glob.glob(str(OUT / "units_r6" / "manifest_r6_cov7e5_u*.json")):
        d = json.loads(Path(f).read_text())
        c = d["cfg"]
        cov[(c["resp"], int(c["seed"]))] = float(d["result"]["auc"])
    seeds = sorted({s for (_, s) in cov})
    rat = np.array([cov[("rational", s)] for s in seeds])
    gpr = np.array([cov[("gpr", s)] for s in seeds])
    diffs = (rat - gpr) * 100.0                                  # AUC points
    n = len(diffs)
    mean, sd = float(diffs.mean()), float(diffs.std(ddof=1))
    se = sd / np.sqrt(n)
    from scipy import stats
    tcrit = float(stats.t.ppf(0.975, n - 1))
    tt = stats.ttest_rel(rat * 100.0, gpr * 100.0)
    return {
        "n_seeds": n, "seeds": seeds,
        "rational_mean_auc": float(rat.mean()), "gpr_mean_auc": float(gpr.mean()),
        "per_seed_diff_pts": [round(float(x), 6) for x in diffs],
        "diff_mean_pts": mean, "diff_std_pts_ddof1": sd,
        "per_seed_range_pts": [float(diffs.min()), float(diffs.max())],
        "paired_t_ci95_pts": [mean - tcrit * se, mean + tcrit * se],
        "paired_t_stat": float(tt.statistic), "paired_t_pvalue": float(tt.pvalue),
        "note": "with n=5 the bootstrap endpoints are atomized (C(9,4)=126 values), so "
                "+/-0.05pt precision is indefensible; report the per-seed range + the "
                "paired-t interval instead (the effect itself, p~5e-11, is beyond doubt).",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="skip the numerical_eigh cross-check at N=10^4")
    ap.add_argument("--out", default=str(OUT / "fft_label_equiv.json"))
    args = ap.parse_args()

    parity = []
    for n in (1000, 10000):
        with_eigh = (n <= 1000) or (not args.fast)
        rec = parity_one(n, DELTA, LAM0, seed=0, with_eigh=with_eigh)
        parity.append(rec)
        a = rec["dense_eigvec_matmul"]
        print(f"N={n:6d}  dense_eigvec_matmul: max_abs_diff={a['max_abs_diff']:.4e} "
              f"flips={a['label_flips']} margin={a['min_threshold_margin']:.3e} "
              f"safety={a['safety_factor']:.3e}"
              + (f"  | numerical_eigh: max_abs_diff={rec['numerical_eigh']['max_abs_diff']:.4e} "
                 f"flips={rec['numerical_eigh']['label_flips']}" if "numerical_eigh" in rec else ""),
              flush=True)

    e2e = endtoend_paired_n5()
    print(f"\ncov7e5 n=5 paired: per-seed range [{e2e['per_seed_range_pts'][0]:.5f},"
          f"{e2e['per_seed_range_pts'][1]:.5f}]  paired-t CI95 "
          f"[{e2e['paired_t_ci95_pts'][0]:.5f},{e2e['paired_t_ci95_pts'][1]:.5f}]  "
          f"t p={e2e['paired_t_pvalue']:.3e}", flush=True)

    payload = {
        "what": "FFT eigendecomposition-free label construction vs dense eigenvector "
                "construction equivalence parity + cov7e5 end-to-end paired t",
        "source": "FFT path mirrors the sharpbig branch of scripts/cluster_unit.py",
        "params": {"delta": DELTA, "lam0": LAM0, "u_seed_offset": 1000, "seed": 0},
        "env": {"numpy": np.__version__, "torch": torch.__version__},
        "identity": "g(L)u = U diag(g(Lambda)) U^T u = IFFT(g(lambda_k)*FFT(u)); "
                    "exact algebraic identity for every N (cycle graph is circulant)",
        "fft_label_parity": parity,
        "endtoend_paired_n5": e2e,
    }
    Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False))
    print(f"\n[saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
