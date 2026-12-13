"""Numerical check of the L1 lemma: empirical-median O(n^{-1/2}) AUC perturbation lemma.

Checked items (one-to-one with the final lemma statement):
  D1  Deterministic path lemma: |AUC(z;y) - AUC(z;y')| <= 2k/m, m = minimum class
      count along the flip path.
  D2  k identity: k = |W - n_+^emp|, n_+^emp in {floor(n/2)-1, floor(n/2)}; all
      flips go in one direction.
  D3  Variance bound: Var(W) <= n*kappa^2/2, kappa = sup g^2 / min_i (g^2(L))_{ii}.
      (exact pairwise arcsin summation, double-checked by MC)
  D4  End-to-end: E|AUC(emp)-AUC(pop)| <= 16*kappa*n^{-1/2} (n>=12), including
      adversarial z.
  D5  n^{-1/2} rate of E|Delta| under adversarial z (shows the rate cannot be
      improved at this level of generality).
  M1  Minesweeper working point (n=1e4, delta=0.06, lam0=0.75): v0/kappa/Q,
      numerical values of the provable bounds, MC-measured Ek and E|Delta| under
      oracle z, against the recorded "MC < 4e-4" anchor.

Run: uv run --with numpy --with scipy python scripts/n2_checks/l1_median_flip_lemma_check.py [--quick] [--skip-minesweeper]
Output: outputs/l1_median_flip_lemma_check.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
LAM0 = 0.75


# ---------- AUC (mean-rank = 1/2 tie convention; empty class -> 0.5 convention) ----------
def auc_score(y: np.ndarray, z: np.ndarray) -> float:
    pos = y == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(z, kind="mergesort")
    ranks = np.empty(len(z))
    ranks[order] = np.arange(1, len(z) + 1)
    # average ranks over tied groups
    zs = z[order]
    i = 0
    while i < len(zs):
        j = i
        while j + 1 < len(zs) and zs[j + 1] == zs[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def labels_and_k(s: np.ndarray):
    """Return y_pop, y_emp (numpy midpoint-median convention), k, W, n_plus_emp."""
    n = len(s)
    M = np.median(s)
    y_pop = (s > 0).astype(int)
    y_emp = (s > M).astype(int)
    W = int(y_pop.sum())
    npe = int(y_emp.sum())
    k = int((y_pop != y_emp).sum())
    return y_pop, y_emp, k, W, npe


def make_graph_g(n: int, delta: float, seed: int = 0):
    """Full spectrum of the normalized Laplacian of a 1D ring plus a few random edges; g = Gaussian band-pass (LAM0, delta)."""
    rng = np.random.default_rng(seed)
    A = np.zeros((n, n))
    idx = np.arange(n)
    A[idx, (idx + 1) % n] = 1
    A[(idx + 1) % n, idx] = 1
    extra = max(4, n // 10)
    for _ in range(extra):
        i, j = rng.integers(0, n, 2)
        if i != j:
            A[i, j] = A[j, i] = 1
    d = A.sum(1)
    Dm = 1.0 / np.sqrt(np.clip(d, 1e-12, None))
    Lap = np.eye(n) - (Dm[:, None] * A) * Dm[None, :]
    lam, U = np.linalg.eigh(0.5 * (Lap + Lap.T))
    g = np.exp(-((lam - LAM0) ** 2) / (2 * delta * delta))
    return lam, U, g


def run_small(quick: bool):
    out = {}
    rng = np.random.default_rng(2026)

    # ---- D1: brute-force check of the deterministic path lemma (random small instances + extreme z) ----
    viol_D1 = 0
    trials = 200 if quick else 2000
    for _ in range(trials):
        n = int(rng.integers(12, 40))
        z = rng.normal(size=n)
        if rng.random() < 0.3:  # z with many ties
            z = np.round(z)
        y = (rng.random(n) < 0.5).astype(int)
        # randomly flip k labels, all in one direction
        k = int(rng.integers(0, max(1, n // 4)))
        y2 = y.copy()
        direc = int(rng.random() < 0.5)
        cand = np.where(y == direc)[0]
        rng.shuffle(cand)
        flip = cand[:k]
        y2[flip] = 1 - direc
        k_eff = len(flip)
        # minimum class count along the path
        m = n + 1
        yc = y.copy()
        for t in range(k_eff + 1):
            npl = int(yc.sum())
            m = min(m, npl, n - npl)
            if t < k_eff:
                yc[flip[t]] = 1 - direc
        if m >= 1:
            lhs = abs(auc_score(y, z) - auc_score(y2, z))
            if lhs > 2 * k_eff / m + 1e-12:
                viol_D1 += 1
    out["D1_path_lemma"] = {"trials": trials, "violations": viol_D1}

    # ---- D2/D3/D4: end-to-end (including adversarial z) ----
    n = 60 if quick else 200
    delta = 0.35
    lam, U, g = make_graph_g(n, delta, seed=1)
    G2diag = (U ** 2) @ (g ** 2)
    v0 = float(G2diag.min())
    kappa = float((g ** 2).max() / v0)
    # exact Var(W): pairwise arcsin
    Gm = (U * (g ** 2)) @ U.T
    dd = np.sqrt(np.diag(Gm))
    R = Gm / np.outer(dd, dd)
    np.fill_diagonal(R, 0.0)
    R = np.clip(R, -1, 1)
    varW_exact = n / 4 + np.arcsin(R).sum() / (2 * np.pi)
    varW_bound = n * kappa ** 2 / 2
    reps = 2000 if quick else 20000
    gU = U * g  # fast path: s = (U*g)@w with w~N(0,I) is equivalent to s = g(L)u
    ks, Ws, d_orc, d_ind, d_adv = [], [], [], [], []
    for _ in range(reps):
        w = rng.normal(size=n)
        s = gU @ w
        y_pop, y_emp, k, W, npe = labels_and_k(s)
        assert k == abs(W - npe), "k identity failed"
        assert npe in (n // 2 - 1, n // 2), f"n_+^emp={npe} out of range"
        ks.append(k)
        Ws.append(W)
        # oracle-type z: degree-12 polynomial LS fit of g, then applied (correlated scorer)
        # independent z
        # adversarial z: push the disagreeing nodes to the top ranks
        coef = np.polynomial.chebyshev.chebfit(lam, g, 12)
        z_orc = (U * np.polynomial.chebyshev.chebval(lam, coef)) @ w
        z_ind = rng.normal(size=n)
        z_adv = rng.normal(size=n) + 1e3 * (y_pop != y_emp)
        d_orc.append(abs(auc_score(y_emp, z_orc) - auc_score(y_pop, z_orc)))
        d_ind.append(abs(auc_score(y_emp, z_ind) - auc_score(y_pop, z_ind)))
        d_adv.append(abs(auc_score(y_emp, z_adv) - auc_score(y_pop, z_adv)))
    varW_mc = float(np.var(Ws))
    bound_final = 16 * kappa / np.sqrt(n)
    out["D2_identity"] = "PASS (all asserts held)"
    out["D3_varW"] = {"n": n, "kappa": kappa, "v0": v0,
                      "varW_exact_arcsin": float(varW_exact),
                      "varW_mc": varW_mc, "bound_n_kappa2_over_2": float(varW_bound),
                      "pass": bool(varW_exact <= varW_bound and varW_mc <= varW_bound * 1.1)}
    out["D4_end_to_end"] = {
        "reps": reps, "Ek_mc": float(np.mean(ks)),
        "Ek_bound_kappa_sqrt_n_over_2_plus_1": float(kappa * np.sqrt(n / 2) + 1),
        "Edelta_oracle_z": float(np.mean(d_orc)),
        "Edelta_indep_z": float(np.mean(d_ind)),
        "Edelta_adversarial_z": float(np.mean(d_adv)),
        "bound_16kappa_sqrtn": float(bound_final),
        "pass": bool(max(np.mean(d_orc), np.mean(d_ind), np.mean(d_adv)) <= bound_final),
    }

    # ---- D5: adversarial-z rate ~ n^{-1/2} ----
    rates = []
    for nn in ([24, 48, 96] if quick else [24, 48, 96, 192, 384]):
        lam2, U2, g2 = make_graph_g(nn, 0.35, seed=2)
        gU2 = U2 * g2
        dd2 = []
        rep2 = 500 if quick else 3000
        for _ in range(rep2):
            w = rng.normal(size=nn)
            s = gU2 @ w
            y_pop, y_emp, k, W, npe = labels_and_k(s)
            z_adv = rng.normal(size=nn) + 1e3 * (y_pop != y_emp)
            dd2.append(abs(auc_score(y_emp, z_adv) - auc_score(y_pop, z_adv)))
        rates.append({"n": nn, "Edelta_adv": float(np.mean(dd2)),
                      "Edelta_adv_times_sqrt_n": float(np.mean(dd2) * np.sqrt(nn))})
    out["D5_adversarial_rate"] = rates
    return out


def run_minesweeper(quick: bool):
    t0 = time.time()
    d = np.load(ROOT / "data" / "eigh_cache" / "minesweeper.npz")
    lam, U = d["evals"], d["evecs"]
    n = len(lam)
    delta = 0.06
    g = np.exp(-((lam - LAM0) ** 2) / (2 * delta * delta))
    g2 = g ** 2
    v_diag = (U ** 2) @ g2          # (g^2(L))_{ii}
    v0 = float(v_diag.min())
    vbar = float(v_diag.mean())
    kappa = float(g2.max() / v0)
    Q = float((g ** 4).sum() / v0 ** 2)
    # provable bounds
    varW_bound_sharp = n / 4 + n * (kappa - 1) / (2 * np.pi) + (np.pi - 2) / (4 * np.pi) * Q
    Ek_bound = np.sqrt(varW_bound_sharp) + 1
    bound_sharp = 16 * Ek_bound / n
    bound_coarse = 16 * kappa / np.sqrt(n)
    # Frobenius-route bound for comparison (alternative bounding route)
    frob = float(np.sqrt((g ** 4).sum()))
    varW_frob = n / 4 + n * frob / (4 * v0)
    bound_frob = 16 * (np.sqrt(varW_frob) + 1) / n
    # MC: Ek and E|Delta| under oracle z
    rng = np.random.default_rng(7)
    coef = np.polynomial.chebyshev.chebfit(lam, g, 12)
    pz = np.polynomial.chebyshev.chebval(lam, coef)
    reps = 8 if quick else 64
    ks, dels, Ws = [], [], []
    for _ in range(reps):
        u = rng.normal(size=n)
        w = U.T @ u
        s = U @ (g * w)
        z = U @ (pz * w)
        y_pop, y_emp, k, W, npe = labels_and_k(s)
        ks.append(k)
        Ws.append(W)
        dels.append(abs(auc_score(y_emp, z) - auc_score(y_pop, z)))
    return {
        "n": n, "delta": delta, "lam0": LAM0,
        "v0": v0, "vbar": vbar, "kappa": kappa, "Q": Q,
        "n_eff_band=(sum g2)": float(g2.sum()),
        "varW_bound_sharp": float(varW_bound_sharp),
        "varW_mc(reps)": float(np.var(Ws)),
        "Ek_mc": float(np.mean(ks)), "Ek_bound": float(Ek_bound),
        "provable_bound_sharp_16(EkB)/n": float(bound_sharp),
        "provable_bound_coarse_16kappa/sqrt(n)": float(bound_coarse),
        "frobenius_route_bound": float(bound_frob),
        "Edelta_oracle_z_mc": float(np.mean(dels)),
        "docs94_anchor": 4e-4,
        "reps": reps, "wall_s": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-minesweeper", action="store_true")
    args = ap.parse_args()
    res = {"small": run_small(args.quick)}
    if not args.skip_minesweeper:
        res["minesweeper"] = run_minesweeper(args.quick)
    out = ROOT / "outputs" / "l1_median_flip_lemma_check.json"
    json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
