"""eps-constrained class rate theorem: high-precision numerical gate (mpmath, adaptive dps>=60).

Verifies all numerical claims about the Newman-variant construction in the paper's
Separation section (paper/sec_separation.tex, Theorem 2 / Proposition 2).
Construction (proof of Thm 2):
    xi = exp(-1/sqrt(m)),  p(x) = prod_{k=1}^{m-1} (x + xi^k)   (degree m-1, no k=0 factor)
    r_m(x) = x (p(x)-p(-x)) / (p(x)+p(-x)) = x O(x)/E(x)
where E=(p(x)+p(-x))/2 (even part) and O=(p(x)-p(-x))/2 (odd part).
After the substitution x=lambda-1, r_m approximates |x| on [-1,1]
(i.e. h_1(lambda)=|lambda-1| on [0,2]).
Head parametrization: g(lambda)=S_1 + sum_j 2Re(rho_j/(lambda-1-i y_j)), S_1=sum_{k=1}^{m-1} xi^k.

Item-by-item gates (one boolean + data each):
  1. w-roots of tilde-E(w), i.e. the even part E under the substitution w=y^2: all
     real, positive, distinct (min relative gap > 1e-30) => poles purely imaginary and simple.
  2. y_1 >= (pi/2) e^{-sqrt m}/(sqrt m +1); record the trajectory of
     y_1/(m^{-1/2}e^{-sqrt m}) (-> ~pi/2); locate the smallest m with
     y_1 < e^{-sqrt m}/3 (crossover point where the original schedule fails).
  3. y_max <= (2/pi) S_1, and S_1 <= sqrt m.
  4. Residues via two routes: A rho_j=i y_j/Theta'(y_j), Theta'(y)=sum_k xi^k/(xi^{2k}+y^2);
     B rho_j=(i y_j)O(i y_j)/E'(i y_j). Per-j relative difference < 1e-40; residues
     purely imaginary and of the same sign.
  5. Identity sum_j 1/Theta'(y_j) = S_1/2 (from r_m(0)=0), relative error < 1e-40.
  6. R_m=sum_j|rho_j| <= m/pi; fit the slope of log R_m vs log m.
  7. Head-parametrized reconstruction of g vs direct r_m: pointwise difference < 1e-40
     on a refined grid over [0,2]; and sup|g-|lambda-1|| <= 3 e^{-sqrt m}.
  8. Prop 2 floor floor=(1/4)min(d_0, eps^3/(4R)) (eps=y_1, R=R_m, d_0=1) vs the
     actual error: the ratio is << 1.

Output: outputs/eps_class_gate.json (per-m records + overall gate).
"""
from __future__ import annotations
import json
import time
from pathlib import Path

import numpy as np
import mpmath as mp

ROOT = Path(__file__).resolve().parents[2]

# Scan: odd m = 5,7,...,41, plus 51 and 61
M_SCAN = list(range(5, 42, 2)) + [51, 61]

# Thresholds
TOL_STRICT = mp.mpf("1e-40")    # two-route / identity / reconstruction: high-precision gate
TOL_GAP = mp.mpf("1e-30")       # pole realness / distinctness
TOL_IM = mp.mpf("1e-30")        # imaginary-part ratio for polyroots


def dps_for(m: int) -> int:
    """Adaptive precision: constant term ~ e^{-(m-1)sqrt(m)/2}; dps must cover its dynamic range plus headroom."""
    return max(60, int((m - 1) * float(mp.sqrt(m)) / 2 / 2.302585) + 55)


def build_p(m: int, xi):
    """Ascending-power coefficients of p(x)=prod_{k=1}^{m-1}(x+xi^k) (p[i] = coefficient of x^i, exact mpf)."""
    p = [mp.mpf(1)]
    for k in range(1, m):
        r = xi ** k
        new = [mp.mpf(0)] * (len(p) + 1)
        for i, c in enumerate(p):
            new[i] += c * r
            new[i + 1] += c
        p = new
    return p


def horner_asc(coeffs_asc, x):
    """Horner evaluation of ascending-power coefficients (supports complex x)."""
    r = mp.mpc(0)
    for c in reversed(coeffs_asc):
        r = r * x + c
    return r


def theta(y, xi, m):
    return mp.fsum(mp.atan(y / xi ** k) for k in range(1, m))


def theta_prime(y, xi, m):
    return mp.fsum(xi ** k / (xi ** (2 * k) + y ** 2) for k in range(1, m))


def S(v, n: int = 14) -> str:
    """mpf/mpc -> short string (JSON-friendly, n significant digits)."""
    return mp.nstr(v, n)


def analyze_m(m: int, want_grid: bool = True):
    """Full analysis for a single m; returns (record dict, exports) for the global gate."""
    dps = dps_for(m)
    mp.mp.dps = dps
    xi = mp.e ** (-1 / mp.sqrt(m))
    Mdeg = (m - 1) // 2                      # degree of E's w-polynomial = number of pole pairs
    p = build_p(m, xi)
    E = [p[i] if i % 2 == 0 else mp.mpf(0) for i in range(len(p))]
    O = [p[i] if i % 2 == 1 else mp.mpf(0) for i in range(len(p))]
    Ederiv = [(i + 1) * E[i + 1] for i in range(len(E) - 1)]
    S1 = mp.fsum(xi ** k for k in range(1, m))

    rec = {"m": m, "dps": dps, "M_pairs": Mdeg, "xi": S(xi), "S1": S(S1)}

    # ---------- check 1: roots of tilde-E(w) real / positive / distinct ----------
    # E(iy)=sum_j p[2j](-1)^j y^{2j}; substituting w=y^2: tildeE(w)=sum_j p[2j](-1)^j w^j
    tE_desc = [p[2 * j] * ((-1) ** j) for j in range(Mdeg + 1)][::-1]
    roots = mp.polyroots(tE_desc, maxsteps=500 + 12 * Mdeg, extraprec=6 * dps)
    im_ratio = max(abs(mp.im(r)) / (abs(r) + mp.mpf("1e-300")) for r in roots)
    all_pos = all(mp.re(r) > 0 for r in roots)
    ws = sorted(mp.re(r) for r in roots)
    ys = [mp.sqrt(w) for w in ws]           # y_j = sqrt(w_j), ascending
    scaleE = max(abs(c) for c in tE_desc)
    max_res = max(abs(mp.polyval(tE_desc, w)) / scaleE for w in ws)   # root residual (certifies genuine roots)
    gaps = [(ws[i + 1] - ws[i]) / ws[i + 1] for i in range(Mdeg - 1)]
    min_gap = min(gaps) if gaps else mp.mpf(1)
    # cross-check theta(y_j) = (2j-1)pi/2 (poles = solutions of phi(iy)=-1)
    theta_err = max(abs(theta(ys[j], xi, m) - (2 * (j + 1) - 1) * mp.pi / 2)
                    for j in range(Mdeg))
    c1 = (len(roots) == Mdeg and all_pos and im_ratio < TOL_IM
          and min_gap > TOL_GAP and max_res < mp.mpf("1e-25"))
    rec["c1_poles_pure_imag_simple"] = {
        "pass": bool(c1), "n_roots": len(roots), "expected_M": Mdeg,
        "all_positive": bool(all_pos), "max_im_over_abs": S(im_ratio),
        "min_rel_gap_w": S(min_gap), "max_root_residual": S(max_res),
        "theta_eq_err": S(theta_err), "y1": S(ys[0]), "ymax": S(ys[-1])}

    # ---------- check 2: lower bound for y_1 + trajectory ----------
    y1 = ys[0]
    lb = (mp.pi / 2) * mp.e ** (-mp.sqrt(m)) / (mp.sqrt(m) + 1)
    traj = y1 / (mp.power(m, mp.mpf("-0.5")) * mp.e ** (-mp.sqrt(m)))
    thr3 = mp.e ** (-mp.sqrt(m)) / 3
    c2 = y1 >= lb
    rec["c2_y1_lower_bound"] = {
        "pass": bool(c2), "y1": S(y1), "lower_bound": S(lb),
        "traj_y1_over_scale": S(traj), "traj_limit_pi_over_2": S(mp.pi / 2),
        "thr_e^-sqrtm/3": S(thr3), "y1_below_thr": bool(y1 < thr3)}

    # ---------- check 3: upper bounds for y_max and S_1 ----------
    ub_ymax = (2 / mp.pi) * S1
    c3 = (ys[-1] <= ub_ymax) and (S1 <= mp.sqrt(m))
    rec["c3_ymax_S1_bounds"] = {
        "pass": bool(c3), "ymax": S(ys[-1]), "2/pi*S1": S(ub_ymax),
        "ymax_le_bound": bool(ys[-1] <= ub_ymax),
        "S1": S(S1), "sqrt_m": S(mp.sqrt(m)), "S1_le_sqrtm": bool(S1 <= mp.sqrt(m))}

    # ---------- check 4: residues via two routes ----------
    rhos = []
    max_reldiff = mp.mpf(0)
    all_pure_imag = True
    signs = set()
    for y in ys:
        z = mp.mpc(0, y)
        rA = z / theta_prime(y, xi, m)                       # route A
        rB = z * horner_asc(O, z) / horner_asc(Ederiv, z)    # route B
        max_reldiff = max(max_reldiff, abs(rA - rB) / abs(rA))
        if abs(mp.re(rA)) / abs(rA) > TOL_GAP:
            all_pure_imag = False
        signs.add(1 if mp.im(rA) > 0 else -1)
        rhos.append(rA)
    Rm = mp.fsum(abs(r) for r in rhos)
    c4 = (max_reldiff < TOL_STRICT) and all_pure_imag and (len(signs) == 1)
    rec["c4_residue_two_routes"] = {
        "pass": bool(c4), "max_rel_diff_AB": S(max_reldiff),
        "all_pure_imaginary": bool(all_pure_imag),
        "residue_signs": sorted(signs), "same_sign": len(signs) == 1}

    # ---------- check 5: sum 1/Theta'(y_j) = S_1/2 ----------
    sum_inv = mp.fsum(1 / theta_prime(y, xi, m) for y in ys)
    id_rel = abs(sum_inv - S1 / 2) / (S1 / 2)
    c5 = id_rel < TOL_STRICT
    rec["c5_sum_rule"] = {
        "pass": bool(c5), "sum_inv_theta_prime": S(sum_inv),
        "S1_over_2": S(S1 / 2), "rel_error": S(id_rel)}

    # ---------- check 6: R_m <= m/pi ----------
    c6 = Rm <= m / mp.pi
    rec["c6_residue_mass"] = {
        "pass": bool(c6), "Rm": S(Rm), "m_over_pi": S(m / mp.pi),
        "Rm_le_bound": bool(c6)}

    # ---------- check 7: head-parametrized reconstruction + sup error ----------
    if want_grid:
        # Grid: 4000 uniform points on [0,2] + points near each pole at |lambda-1|~y_j + refinement near 1
        grid = [mp.mpf(2) * i / 4000 for i in range(4001)]
        for y in ys:
            for t in (mp.mpf("0.5"), mp.mpf(1), mp.mpf(2)):
                grid += [1 + t * y, 1 - t * y]
        max_recon_diff = mp.mpf(0)
        sup_err = mp.mpf(0)
        for lam in grid:
            if lam < 0 or lam > 2:
                continue
            x = lam - 1
            xm = mp.mpf(x)
            # direct r_m(x) = x (p(x)-p(-x))/(p(x)+p(-x))
            pp = horner_asc(p, xm)
            pm = horner_asc(p, -xm)
            direct = xm * (pp - pm) / (pp + pm)
            # head reconstruction g(lambda) = S1 + sum_j 2Re(rho_j/(x - i y_j))
            g = S1
            for j, y in enumerate(ys):
                g += 2 * mp.re(rhos[j] / (mp.mpc(xm, 0) - mp.mpc(0, y)))
            max_recon_diff = max(max_recon_diff, abs(mp.re(direct) - g))
            sup_err = max(sup_err, abs(g - abs(xm)))
        bound = 3 * mp.e ** (-mp.sqrt(m))
        c7 = (max_recon_diff < TOL_STRICT) and (sup_err <= bound)
        rec["c7_head_reconstruction"] = {
            "pass": bool(c7), "n_grid": len(grid),
            "max_recon_diff": S(max_recon_diff),
            "sup_err": S(sup_err), "bound_3e^-sqrtm": S(bound),
            "sup_err_le_bound": bool(sup_err <= bound)}
    else:
        sup_err = None
        c7 = None

    # ---------- check 8: Prop 2 floor reconciliation ----------
    if want_grid:
        eps = y1
        d0 = mp.mpf(1)                              # lambda_0=1 => d_0=min(1,1)=1
        floor = (mp.mpf(1) / 4) * min(d0, eps ** 3 / (4 * Rm))
        ratio = floor / sup_err
        c8 = ratio < 1                              # the floor is a valid but very loose lower bound => <<1
        rec["c8_prop2_floor"] = {
            "pass": bool(c8), "eps_y1": S(eps), "R": S(Rm),
            "d0": "1", "floor": S(floor), "actual_sup_err": S(sup_err),
            "floor_over_actual": S(ratio), "much_less_than_1": bool(ratio < mp.mpf("1e-3"))}
    else:
        c8 = None

    exports = {"m": m, "y1": y1, "traj": traj, "thr3": thr3, "Rm": Rm,
               "checks": {"c1": bool(c1), "c2": bool(c2), "c3": bool(c3),
                          "c4": bool(c4), "c5": bool(c5), "c6": bool(c6),
                          "c7": None if c7 is None else bool(c7),
                          "c8": None if c8 is None else bool(c8)}}
    return rec, exports


def main():
    t0 = time.time()
    per_m = []
    exports = []
    for m in M_SCAN:
        rec, ex = analyze_m(m, want_grid=True)
        per_m.append(rec)
        exports.append(ex)
        cs = ex["checks"]
        print(f"m={m:>2} dps={rec['dps']:>3}: "
              + " ".join(f"{k}={'.' if v is None else ('P' if v else 'X')}"
                         for k, v in cs.items())
              + f"  y1={S(ex['y1'],5)} Rm={S(ex['Rm'],5)}", flush=True)

    # ---- check 2 global: crossover point ----
    crossover_m = None
    for ex in exports:
        if ex["y1"] < ex["thr3"]:
            crossover_m = ex["m"]
            break

    # ---- check 6 global: slope of log Rm vs log m ----
    logm = np.array([float(mp.log(ex["m"])) for ex in exports])
    logR = np.array([float(mp.log(ex["Rm"])) for ex in exports])
    slope, intercept = np.polyfit(logm, logR, 1)

    # ---- aggregate overall gate ----
    def all_pass(key):
        return all(
            (r[key]["pass"] is True)
            for r in per_m if key in r and r[key]["pass"] is not None)

    gate = {
        "c1_poles_pure_imag_simple": all_pass("c1_poles_pure_imag_simple"),
        "c2_y1_lower_bound": all_pass("c2_y1_lower_bound"),
        "c3_ymax_S1_bounds": all_pass("c3_ymax_S1_bounds"),
        "c4_residue_two_routes": all_pass("c4_residue_two_routes"),
        "c5_sum_rule": all_pass("c5_sum_rule"),
        "c6_residue_mass": all_pass("c6_residue_mass"),
        "c7_head_reconstruction": all_pass("c7_head_reconstruction"),
        "c8_prop2_floor": all_pass("c8_prop2_floor"),
    }
    gate_pass = all(gate.values())

    out = {
        "meta": {
            "script": "scripts/n2_checks/eps_class_gate.py",
            "paper_ref": "paper/sec_separation.tex (Theorem 2 / Proposition 2)",
            "construction": "xi=exp(-1/sqrt(m)); p=prod_{k=1}^{m-1}(x+xi^k); r_m=x(p(x)-p(-x))/(p(x)+p(-x))",
            "m_scan": M_SCAN,
            "tol_strict": S(TOL_STRICT), "tol_gap": S(TOL_GAP),
            "dps_policy": "max(60, ceil((m-1)sqrt(m)/2/ln10)+55)",
            "runtime_sec": round(time.time() - t0, 1),
        },
        "gate": gate,
        "gate_pass": bool(gate_pass),
        "check2_crossover_m": crossover_m,
        "check2_crossover_note": "first odd m with y_1 < e^{-sqrt m}/3 (where the original schedule fails)",
        "check6_logRm_vs_logm": {"slope": float(slope), "intercept": float(intercept),
                                 "note": "R_m grows roughly like m^slope, capped by the linear bound m/pi"},
        "per_m": per_m,
    }
    outpath = ROOT / "outputs" / "eps_class_gate.json"
    json.dump(out, open(outpath, "w"), indent=1, ensure_ascii=False)

    print("\n== overall gate ==")
    for k, v in gate.items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}")
    print(f"  crossover_m (y1<e^-sqrtm/3): {crossover_m}")
    print(f"  logRm vs logm slope: {slope:.4f}")
    print(f"  GATE_PASS = {gate_pass}")
    print(f"saved {outpath} ({out['meta']['runtime_sec']}s)")
    return gate_pass


if __name__ == "__main__":
    main()
