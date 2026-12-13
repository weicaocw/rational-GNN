#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bridge_delocal_ceiling_real.py — delocalization audit (3/4): real-graph "soft
ceiling" test

Purpose
-------
Support the load-bearing claim that the mean-field ceiling
AUC_max = ½+(2/π)arcsin(√(1−Ē²)/√2) is, on real graphs, a MEAN-FIELD PREDICTION
and not a hard upper bound — the realized per-node equal-weight AUC crosses it
with a transfer/realization error of ~±0.004–0.006. This is exactly why the R3
ratio gate must carry a minimum-gap threshold (F(Ē²)≥0.02, Ē≳0.25): any ratio
criterion operating close to the ceiling is dominated by this noise layer at the
small-gap end.

MC on the true Minesweeper spectrum: latent u~N(0,I), Bayes score s*=g_δ(L)u,
oracle scorer z=p̄(L)u (mean least-squares fit within P_K), labels
y=1[s*>median]; collect the empirical AUC distribution, compare it against the
mean-field ceiling 0.9498, and report the crossing frequency and magnitude.

The original session script audit_ceiling_breach.py was lost; this script is a
from-scratch rebuild based on the recorded description. It reads
data/eigh_cache/minesweeper.npz.

Anchors: AUC_max=0.9498; oracle AUC≈0.9492±0.0024; individual measured
realizations 0.9527/0.9538 crossed the ceiling.

Run
---
  uv run --with numpy --with scipy python \
      scripts/n2_checks/bridge_delocal_ceiling_real.py
"""

import json
import os
import time

import numpy as np
from scipy.stats import rankdata

PI = np.pi
SQRT2 = np.sqrt(2.0)
LAM0, DELTA, KDEG = 0.75, 0.06, 12

REPO = "."
NPZ = os.path.join(REPO, "data", "eigh_cache", "minesweeper.npz")
OUT_JSON = os.path.join(REPO, "outputs", "bridge_delocal_ceiling_real.json")

REPS = 120
SEEDS = (11, 22, 33)


def auc_binary(scores, y):
    y = np.asarray(y, bool)
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return np.nan
    r = rankdata(scores)
    return (r[y].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)


def main():
    t0 = time.time()
    d = np.load(NPZ)
    lam = d["evals"].astype(np.float64)
    U = d["evecs"].astype(np.float64)
    n = int(lam.shape[0])
    g = np.exp(-((lam - LAM0) ** 2) / (2 * DELTA * DELTA))
    a, b = float(lam.min()), float(lam.max())
    tt = 2 * (lam - a) / (b - a) - 1
    TPk = np.vander(tt, KDEG + 1, increasing=True)
    pbar = TPk @ np.linalg.lstsq(TPk, g, rcond=None)[0]
    Ebar2 = float(np.sum((g - pbar) ** 2) / np.sum(g * g))
    Ebar = float(np.sqrt(Ebar2))
    auc_ceiling = float(0.5 + (2 / PI) * np.arcsin(np.sqrt(max(0.0, 1 - Ebar2)) / SQRT2))

    per_seed = []
    all_aucs = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        aucs = np.empty(REPS)
        for r in range(REPS):
            u = rng.standard_normal(n)
            uc = U.T @ u
            s = U @ (g * uc)
            z = U @ (pbar * uc)
            aucs[r] = auc_binary(z, s > np.median(s))
        all_aucs.append(aucs)
        per_seed.append(dict(
            seed=seed, mean=float(aucs.mean()), se=float(aucs.std() / np.sqrt(REPS)),
            sd=float(aucs.std()), max=float(aucs.max()), min=float(aucs.min()),
            frac_exceed_ceiling=float(np.mean(aucs > auc_ceiling)),
            mean_overshoot=float(aucs.mean() - auc_ceiling),
            max_overshoot=float(aucs.max() - auc_ceiling),
        ))
    A = np.concatenate(all_aucs)
    pooled = dict(
        mean=float(A.mean()), sd=float(A.std()),
        frac_exceed_ceiling=float(np.mean(A > auc_ceiling)),
        max_overshoot=float(A.max() - auc_ceiling),
        q95_overshoot=float(np.quantile(A, 0.95) - auc_ceiling),
    )
    # load-bearing conclusion: the ceiling is not a hard upper bound (a sizable
    # fraction of realizations cross it, by ~0.004–0.006)
    ceiling_is_soft = bool(pooled["frac_exceed_ceiling"] > 0.05
                           and pooled["max_overshoot"] > 0.004)

    payload = dict(
        meta=dict(
            script="scripts/n2_checks/bridge_delocal_ceiling_real.py",
            purpose=("delocalization audit 3/4: real-graph ceiling is soft "
                     "(mean-field prediction, not a hard bound)"),
            reconstructs="internal note §8.2 audit_ceiling_breach.py (lost scratchpad)",
            source_docs=["internal note §3(c)/§3(d3)/§6(v)"],
            graph="minesweeper", n=n, lam0=LAM0, delta=DELTA, K=KDEG,
            reps=REPS, seeds=list(SEEDS), numpy_version=np.__version__,
            runtime_sec=round(time.time() - t0, 1),
        ),
        Ebar=Ebar,
        mean_field_ceiling_AUC_max=auc_ceiling,
        per_seed=per_seed,
        pooled=pooled,
        VERDICT_ceiling_is_soft_not_hard_bound=ceiling_is_soft,
        implication=("R3 ratio gate needs a minimum-gap threshold F(Ē²)≥0.02 (Ē≳0.25); "
                     "near the ceiling the ±0.004–0.006 transfer/realization error dominates."),
    )
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print("=" * 72)
    print("BRIDGE DELOCAL — 3/4 real-graph ceiling softness test (true minesweeper spectrum)")
    print("=" * 72)
    print(f"n={n}  Ē={Ebar:.4f}  mean-field ceiling AUC_max={auc_ceiling:.4f} (anchor 0.9498)  "
          f"t={payload['meta']['runtime_sec']}s")
    print("-" * 72)
    for s in per_seed:
        print(f"  seed{s['seed']}: oracle AUC={s['mean']:.4f}±{s['se']:.4f} "
              f"(sd={s['sd']:.4f}) max={s['max']:.4f} "
              f"frac_exceed={s['frac_exceed_ceiling']:.2f} max_overshoot={s['max_overshoot']:+.4f}")
    print("-" * 72)
    print(f"  pooled {len(A)} runs: mean {pooled['mean']:.4f}  frac_exceed "
          f"{pooled['frac_exceed_ceiling']:.2f}  max_overshoot {pooled['max_overshoot']:+.4f}")
    print(f"VERDICT · ceiling is a soft prediction, not a hard bound = {ceiling_is_soft}")
    print(f"JSON -> {OUT_JSON}")


if __name__ == "__main__":
    main()
