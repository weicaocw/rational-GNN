"""L2 gate: numerical thresholds for the "dependent concentration lemma under class imbalance".

Adversarial-audit target: the class-imbalance remainder term (b). Checks:
  G1 deterministic imbalance counting lemma (randomized exhaustive trials, incl.
       ties / degenerate labels / arbitrary thresholds):
       1-AUC >= kappa^2 - ((Delta+m)/n)^2   for every realization;
  G2 elementary inequality arcsin(x) <= x + (pi/2-1) x^2 on a grid over [-1,1];
  G3 MC cross-check of Sheppard's quadrant covariance Cov(1[X>0],1[Y>0]) = arcsin(r)/(2pi);
  G4 Frobenius identity sum_{i!=j} G_ij^2 = sum_k g^4(lambda_k) - sum_i G_ii^2
       (G = g(L)^2; small explicit matrix + blocked true-spectrum double check);
  G5 Minesweeper true spectrum (n=10^4, lam0=0.75, delta=0.06):
       exact identity Var(Delta) = n/4 + sum_{i!=j} arcsin(r_ij)/(2pi) (blocked exact
       computation) vs three-level upper bounds (linear+quadratic arcsin bound /
       explicit v_0 version) vs Monte-Carlo Var(Delta);
       also reports the ratio of r_n^{(b)} = Var(Delta)/n^2 to the anchor
       (E kappa)^2 ~ 0.1302^2.

Run: uv run --with numpy --with scipy python scripts/n2_checks/l2_imbalance_lemma_gate.py
Output: outputs/l2_imbalance_lemma_gate.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
CACHE = ROOT / "data" / "eigh_cache" / "minesweeper.npz"
LAM0 = 0.75
DELTA = 0.06
BAND_THR = 1e-10  # keep columns with g >= thr; the tail contributes <= n*thr^2*g_max^2 per G_ij, negligible

out: dict = {"meta": {"lam0": LAM0, "delta": DELTA, "band_thr": BAND_THR}}


def auc_avg_rank(y: np.ndarray, z: np.ndarray) -> float:
    """Mann-Whitney AUC with average ranks for ties (same convention as scripts/anomaly_filter_task.py:auc_score)."""
    _, inv, cnt = np.unique(z, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnt)
    avg = csum - (cnt - 1) / 2.0
    ranks = avg[inv]
    pos = y == 1
    npos, nneg = int(pos.sum()), int((~pos).sum())
    if npos == 0 or nneg == 0:
        return 0.5  # degenerate convention: AUC := 1/2 (the lemma only needs AUC <= 1)
    return float((ranks[pos].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


# ---------------- G1 deterministic counting lemma ----------------
def g1() -> dict:
    rng = np.random.default_rng(20260710)
    trials, viol, worst_slack = 0, 0, np.inf
    for _ in range(60000):
        n = 2 * int(rng.integers(1, 15))  # even 2..28
        # force many ties: z on a small integer grid; tau also on grid points (may equal some z_i)
        z = rng.integers(-3, 4, size=n).astype(float)
        if rng.random() < 0.5:
            z = rng.normal(size=n)  # half the trials have no ties
        y = (rng.random(n) < rng.random()).astype(int)  # arbitrary imbalance, incl. all-0 / all-1
        tau = float(rng.choice(np.concatenate([z, rng.normal(size=3)])))
        npos = int(y.sum())
        Delta = npos - n / 2
        a = int(((y == 1) & (z <= tau)).sum())
        b = int(((y == 0) & (z > tau)).sum())
        kap = (a + b) / n
        m = int((z <= tau).sum()) - n / 2
        lhs = 1.0 - auc_avg_rank(y, z)
        rhs = kap * kap - ((Delta + m) / n) ** 2
        # also verify the identity 4ab/n^2 == rhs and kappa*n >= |Delta+m|
        assert abs(rhs - 4 * a * b / n**2) < 1e-12
        assert a + b >= abs(Delta + m) - 1e-12
        if npos not in (0, n):
            mid = a * b / (npos * (n - npos))  # tighter intermediate form
            if lhs + 1e-12 < mid:
                viol += 1
        if lhs + 1e-12 < rhs:
            viol += 1
        worst_slack = min(worst_slack, lhs - rhs)
        trials += 1
    return {"trials": trials, "violations": viol, "min_slack(lhs-rhs)": worst_slack}


# ---------------- G2 elementary arcsin bound ----------------
def g2() -> dict:
    x = np.linspace(-1, 1, 2_000_001)
    gap = (x + (np.pi / 2 - 1) * x * x) - np.arcsin(x)
    return {"grid": len(x), "min_gap": float(gap.min()), "violations": int((gap < -1e-12).sum())}


# ---------------- G3 Sheppard covariance ----------------
def g3() -> dict:
    rng = np.random.default_rng(7)
    rows = []
    N = 4_000_000
    for r in (-0.9, -0.5, -0.1, 0.0, 0.3, 0.7, 0.99):
        xg = rng.normal(size=N)
        yg = r * xg + np.sqrt(1 - r * r) * rng.normal(size=N)
        cov = np.mean((xg > 0) & (yg > 0)) - 0.25
        rows.append({"r": r, "mc_cov": float(cov), "arcsin/(2pi)": float(np.arcsin(r) / (2 * np.pi)),
                     "abs_err": float(abs(cov - np.arcsin(r) / (2 * np.pi)))})
    return {"N": N, "rows": rows, "max_abs_err": max(x["abs_err"] for x in rows)}


# ---------------- G4 Frobenius identity (small explicit matrix) ----------------
def g4() -> dict:
    rng = np.random.default_rng(11)
    n = 300
    A = rng.normal(size=(n, n))
    Q, _ = np.linalg.qr(A)
    lam = np.sort(rng.uniform(0, 1.5, size=n))
    g = np.exp(-((lam - LAM0) ** 2) / (2 * 0.1 ** 2))
    G = (Q * g**2) @ Q.T
    lhs = float((G**2).sum() - (np.diag(G) ** 2).sum())
    rhs = float((g**4).sum() - (np.diag(G) ** 2).sum())
    return {"n": n, "offdiag_frob_sq": lhs, "identity_rhs": rhs, "abs_err": abs(lhs - rhs),
            "C4": float((g**4).sum())}


# ---------------- G5 main check on the true spectrum ----------------
def g5() -> dict:
    t0 = time.time()
    d = np.load(CACHE)
    lam, U = d["evals"], d["evecs"]
    n = lam.shape[0]
    g = np.exp(-((lam - LAM0) ** 2) / (2 * DELTA * DELTA))
    mask = g >= BAND_THR
    K = int(mask.sum())
    Ub = np.ascontiguousarray(U[:, mask])
    gb = g[mask]
    g2b, g4 = gb**2, float((g**4).sum())
    diag = (Ub**2) @ g2b  # G_ii (out-of-band tail <= n*thr^2, negligible)
    v0, gbar2 = float(diag.min()), float(diag.mean())
    gmax2 = float((g**2).max())
    inv_sum = float((1.0 / diag).sum())

    # Blocked exact sums: S_lin = sum_{i!=j} r_ij, S_quad = sum r_ij^2, S_arc = sum arcsin(r_ij)/(2pi)
    # also a blocked re-check of the Frobenius sum: sum_{i!=j} G_ij^2
    sd = np.sqrt(diag)
    S_lin = S_quad = S_arc = frob_off = 0.0
    B = 500
    for i0 in range(0, n, B):
        blk = slice(i0, i0 + B)
        Gblk = (Ub[blk] * g2b) @ Ub.T  # (B, n)
        Rblk = Gblk / sd[blk][:, None] / sd[None, :]
        # subtract the diagonal contributions
        idx = np.arange(i0, min(i0 + B, n))
        rd = Rblk[np.arange(len(idx)), idx]
        gd = Gblk[np.arange(len(idx)), idx]
        np.clip(Rblk, -1.0, 1.0, out=Rblk)
        S_lin += float(Rblk.sum()) - float(rd.sum())
        S_quad += float((Rblk**2).sum()) - float((rd**2).sum())
        S_arc += float(np.arcsin(Rblk).sum()) - float(np.arcsin(np.clip(rd, -1, 1)).sum())
        frob_off += float((Gblk**2).sum()) - float((gd**2).sum())
    S_arc /= 2 * np.pi
    var_exact = n / 4 + S_arc

    # three-level upper bounds
    ub1 = n / 4 + (S_lin + (np.pi / 2 - 1) * S_quad) / (2 * np.pi)  # elementary arcsin bound with exact S_lin/S_quad
    ub2 = n / 4 + (gmax2 * inv_sum - n + (np.pi / 2 - 1) * (g4 - float((diag**2).sum())) / v0**2) / (2 * np.pi)  # harmonic refinement
    ub3 = n / 4 + (n * (gmax2 / v0 - 1) + (np.pi / 2 - 1) * g4 / v0**2) / (2 * np.pi)  # coarsest explicit v_0 version

    # MC Var(Delta): variance of the threshold-0 label count n_+
    rng = np.random.default_rng(2026)
    reps = 600
    deltas = np.empty(reps)
    for t in range(reps):
        u = rng.normal(size=n)
        s = Ub @ (gb * (Ub.T @ u))
        deltas[t] = (s > 0).sum() - n / 2
    var_mc = float(deltas.var(ddof=1))
    se_var = var_mc * np.sqrt(2.0 / (reps - 1))  # standard error of the sample variance under Gaussian approximation

    frob_id_rhs = g4 - float((diag**2).sum())
    anchor_Ek2 = 0.1302**2  # anchor for the predicted wrong-side rate
    return {
        "n": n, "K_band": K, "elapsed_s": round(time.time() - t0, 1),
        "v0_min_Gii": v0, "mean_Gii": gbar2, "max_Gii": float(diag.max()),
        "gmax2": gmax2, "C4": g4, "sum_Gii2": float((diag**2).sum()),
        "harmonic_sum_invGii": inv_sum,
        "frobenius_offdiag_blocked": frob_off, "frobenius_identity_rhs": frob_id_rhs,
        "frobenius_rel_err": abs(frob_off - frob_id_rhs) / frob_id_rhs,
        "S_lin_sum_r": S_lin, "S_quad_sum_r2": S_quad, "S_arc_over_2pi": S_arc,
        "VarDelta_exact_identity": var_exact,
        "VarDelta_bound_arcsin_exactS": ub1,
        "VarDelta_bound_harmonic": ub2,
        "VarDelta_bound_v0_coarse": ub3,
        "VarDelta_mc": var_mc, "VarDelta_mc_se": se_var, "mc_reps": reps,
        "EDelta_mc_mean": float(deltas.mean()),
        "r_nb_median_route_exact": var_exact / n**2,
        "r_nb_median_route_v0bound": ub3 / n**2,
        "anchor_Ekappa_sq": anchor_Ek2,
        "ratio_rnb_exact_over_Ek2": var_exact / n**2 / anchor_Ek2,
        "ratio_rnb_v0bound_over_Ek2": ub3 / n**2 / anchor_Ek2,
    }


if __name__ == "__main__":
    for name, fn in (("G1_counting", g1), ("G2_arcsin", g2), ("G3_sheppard", g3),
                     ("G4_frobenius_small", g4), ("G5_real_spectrum", g5)):
        t = time.time()
        out[name] = fn()
        print(f"{name}: {round(time.time()-t,1)}s", flush=True)
        print(json.dumps(out[name], indent=1, ensure_ascii=False)[:1500], flush=True)
    dst = ROOT / "outputs" / "l2_imbalance_lemma_gate.json"
    json.dump(out, open(dst, "w"), indent=1, ensure_ascii=False)
    print("saved", dst)
