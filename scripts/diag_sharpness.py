"""Sharpness diagnostic (T0, closed form, training-free).

Method: given (graph, features X, labels y), compute the per-eigenvalue optimal free
response:
  1) h = X w_ridge (closed-form ridge channel X -> y_c);
  2) s = U^T h, z = U^T y_c (spectral projection);
  3) g*_i = z_i s_i / (s_i^2 + alpha) -- per-frequency Wiener/ridge response (closed form);
  4) bin over lambda and smooth with signal-energy weights s_i^2 to get g*(lambda);
  5) delta_est = 10-90% rise width of the dominant transition (after energy-weighted
     kernel smoothing, outer 3% of the spectrum excluded; no dominant transition = inf);
     transition spectral-density ratio = eigenvalue count density inside the transition
     window / mean density over the whole spectrum (guards against "spectral-gap
     pseudo-sharpness", the T4 pitfall);
  Calibration (minesweeper): natural labels 0.29*lam_max -> SMOOTH (correct);
  synth delta=0.06 -> 0.079*lam_max SHARP (correct); delta=0.12 -> SMOOTH;
  delta=0.5 -> SMOOTH -- the decision boundary coincides with where the main-line
  dial gain appears.
  6) Verdict: SHARP iff delta_est <= 0.1*lam_max and density ratio >= 0.5.

Usage:
  ./.venv/bin/python scripts/diag_sharpness.py --dataset minesweeper            # natural labels
  ./.venv/bin/python scripts/diag_sharpness.py --dataset minesweeper --synth 0.06  # positive control
Artifacts: outputs/diag_<ds>[_synth<delta>].json
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


def diagnose(lam: np.ndarray, evecs: np.ndarray, X: np.ndarray, y: np.ndarray,
             alpha_ratio: float = 1e-3, nbins: int = 80):
    n = len(lam)
    lam_max = float(lam.max())
    yc = y - y.mean()
    # 1) closed-form ridge feature channel X -> yc
    d = X.shape[1]
    A = X.T @ X + 1e-2 * np.trace(X.T @ X) / d * np.eye(d)
    w = np.linalg.solve(A, X.T @ yc)
    h = X @ w
    # 2) spectral projection
    s = evecs.T @ h
    z = evecs.T @ yc
    # 3) per-frequency Wiener response
    alpha = alpha_ratio * float(np.mean(s ** 2))
    g = (z * s) / (s ** 2 + alpha)
    energy = s ** 2
    # 4) energy-weighted binned smoothing
    bins = np.linspace(0, lam_max, nbins + 1)
    idx = np.clip(np.digitize(lam, bins) - 1, 0, nbins - 1)
    gs, es, cnt = np.zeros(nbins), np.zeros(nbins), np.zeros(nbins)
    for i in range(n):
        gs[idx[i]] += g[i] * energy[i]
        es[idx[i]] += energy[i]
        cnt[idx[i]] += 1
    # energy gate: g is unreliable in low-energy bins (noise dominated), so mask by bin energy
    valid = es > 1e-3 * es.max()
    gb = np.where(valid, gs / np.maximum(es, 1e-30), np.nan)
    centers = 0.5 * (bins[:-1] + bins[1:])
    ok = ~np.isnan(gb)
    gb = np.interp(centers, centers[ok], gb[ok])
    # kernel smoothing (bandwidth 2.5 bins, energy weighted) to suppress bin-to-bin noise gradients
    bw = 2.5 * (bins[1] - bins[0])
    W = np.exp(-0.5 * ((centers[:, None] - centers[None, :]) / bw) ** 2)
    W = W * np.maximum(es, 1e-30)[None, :]
    gb = (W @ gb) / W.sum(1)
    # 5) edge width: drop spurious edges in the outer 3% of the spectrum; measure the
    #    10-90% rise width along the monotone segment around the steepest slope
    dg = np.gradient(gb, centers)
    edge = max(2, int(0.03 * nbins))
    interior = slice(edge, nbins - edge)
    k = edge + int(np.argmax(np.abs(dg[interior])))
    lam_star = float(centers[k])
    sgn = np.sign(dg[k])
    lo_k = k
    while lo_k > 0 and np.sign(dg[lo_k - 1]) == sgn and abs(dg[lo_k - 1]) > 0.05 * abs(dg[k]):
        lo_k -= 1
    hi_k = k
    while hi_k < nbins - 1 and np.sign(dg[hi_k + 1]) == sgn and abs(dg[hi_k + 1]) > 0.05 * abs(dg[k]):
        hi_k += 1
    seg_g = gb[lo_k:hi_k + 1]; seg_l = centers[lo_k:hi_k + 1]
    jump = float(seg_g[-1] - seg_g[0])
    rng = float(gb.max() - gb.min())
    if abs(jump) < 0.3 * rng or len(seg_l) < 2:
        delta_est = np.inf  # no dominant transition = smooth
        slope = 0.0
    else:
        q10 = seg_g[0] + 0.1 * jump; q90 = seg_g[0] + 0.9 * jump
        l10 = float(np.interp(q10, seg_g, seg_l)) if jump > 0 else float(np.interp(q10, seg_g[::-1], seg_l[::-1]))
        l90 = float(np.interp(q90, seg_g, seg_l)) if jump > 0 else float(np.interp(q90, seg_g[::-1], seg_l[::-1]))
        delta_est = abs(l90 - l10)
    # 6) transition-window spectral density ratio
    lo, hi = lam_star - delta_est, lam_star + delta_est
    in_win = int(((lam >= lo) & (lam <= hi)).sum())
    win_len = min(hi, lam_max) - max(lo, 0.0)
    density_ratio = (in_win / max(win_len, 1e-12)) / (n / lam_max)
    sharp = (delta_est <= 0.1 * lam_max) and (density_ratio >= 0.5)
    return {
        "n": n, "lam_max": lam_max,
        "delta_est": float(delta_est), "delta_over_lammax": float(delta_est / lam_max),
        "lambda_star": lam_star, "transition_density_ratio": float(density_ratio),
        "gain_range": rng,
        "verdict": "SHARP" if sharp else "SMOOTH",
        "curve": {"lambda": centers.tolist(), "g": gb.tolist()},
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--synth", type=float, default=None,
                    help="replace natural labels with synthetic sharp labels at this delta (positive control)")
    ap.add_argument("--alpha-ratio", type=float, default=1e-3)
    args = ap.parse_args()

    from anomaly_filter_task import load_any
    lam_t, evecs_t, X_t, y_t, _ = load_any(args.dataset)
    lam, evecs = lam_t.numpy(), evecs_t.numpy()
    X = X_t.numpy().astype(np.float64)

    tag = args.dataset
    if args.synth is not None:
        from night_ablations import gen_task
        Xs, ys = gen_task(lam_t, evecs_t, args.synth, 1000)
        X, y = Xs.numpy().astype(np.float64), ys.numpy().astype(np.float64)
        tag = f"{args.dataset}_synth{args.synth}"
    else:
        y = y_t.numpy().astype(np.float64)
        if y.ndim > 1 or len(np.unique(y)) > 2:
            # multi-class: one-vs-rest, keep the sharpest class
            best = None
            for c in np.unique(y):
                r = diagnose(lam, evecs, X, (y == c).astype(np.float64), args.alpha_ratio)
                if best is None or r["delta_over_lammax"] < best[1]["delta_over_lammax"]:
                    best = (int(c), r)
            res = best[1]; res["class_onevsrest"] = best[0]
            res["dataset"] = tag
            out = ROOT / "outputs" / f"diag_{tag}.json"
            json.dump(res, open(out, "w"), indent=1)
            print(f"[{tag}] cls={best[0]} δ_est={res['delta_est']:.4f} "
                  f"(={res['delta_over_lammax']:.3f}·λmax) density={res['transition_density_ratio']:.2f} "
                  f"-> {res['verdict']}")
            sys.exit(0)

    res = diagnose(lam, evecs, X, y, args.alpha_ratio)
    res["dataset"] = tag
    out = ROOT / "outputs" / f"diag_{tag}.json"
    json.dump(res, open(out, "w"), indent=1)
    print(f"[{tag}] δ_est={res['delta_est']:.4f} (={res['delta_over_lammax']:.3f}·λmax) "
          f"λ*={res['lambda_star']:.3f} density={res['transition_density_ratio']:.2f} "
          f"-> {res['verdict']}")
