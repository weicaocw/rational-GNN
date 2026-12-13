#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eps_class_gate_margin.py  —  supplementary gate (strong margin + schedule dichotomy)

Purpose: closes two gate-coverage gaps identified by an adversarial audit, without
modifying the existing gate. Complementary to scripts/n2_checks/eps_class_gate.py,
it follows an independent Θ-Newton route (no polyroots) and provides the following
independent certifications for the ε-constrained class rate theorem:

  G1  Strong lower bound: ε_m* = (π/2) m^{-1/2} e^{-√m} ≤ y_1    (the marginal lower
      bound claimed in Theorem (a); note that c2 of the existing eps_class_gate.py
      only tests the weaker bound (π/2)e^{-√m}/(√m+1).)
      Equivalent criterion: traj := y_1 /(m^{-1/2}e^{-√m}) ≥ π/2.
  G2  Upper bound: y_1 ≤ (4/√m) e^{-√m}                          (Theorem (a))
  G3  Schedule dichotomy under the "e^{-√m}/3" reading (= (1/3)·e^{-√m}): a full
      scan over odd m confirms last contained = 27, first excluded = 29, and no
      rebound on [29, upper limit].
  G4  Under the schedule e^{-√m/3} actually written in the paper's main text
      (i.e. c=1/3, back-derived from internal consistency with the paper's own
      floor statement floor=e^{-√m}/(16R)): g_m misses for every scanned m
      (y_1 < e^{-√m/3}), i.e. that schedule cannot carry the Newman attainability —
      one must use e^{-c√m} with c>1.

Θ(y) = Σ_{k=1}^{m-1} arctan(y/ξ^k), ξ = e^{-1/√m}; y_1 is the unique positive root
of Θ(y)=π/2. Odd m only. High-precision mpmath. Run:
  uv run --with mpmath python scripts/n2_checks/eps_class_gate_margin.py
"""
import json
import os
import time
import mpmath as mp

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(REPO, "outputs", "eps_class_gate_margin.json")


def y1_of(m, dps):
    """Odd m: solve for the unique positive root y_1 of Θ(y)=π/2 (Newton; Θ is strictly increasing and concave for y>0, so Newton converges monotonically)."""
    mp.mp.dps = dps
    xi = mp.e ** (-1 / mp.sqrt(m))
    xik = [xi ** k for k in range(1, m)]
    half = mp.pi / 2

    def Th(y):
        return mp.fsum(mp.atan(y / a) for a in xik)

    def Thp(y):
        return mp.fsum(a / (a * a + y * y) for a in xik)

    # asymptotic initial guess y0 = (π/2)/Σξ^{-k} (uses arctan t ≤ t); approaches from below
    y = half / mp.fsum(1 / a for a in xik)
    for _ in range(120):
        f = Th(y) - half
        y_new = y - f / Thp(y)
        if abs(y_new - y) <= mp.mpf(10) ** (-dps + 8) * (abs(y_new) + 1):
            y = y_new
            break
        y = y_new
    return y


def run(m_max_scan=201, big_ms=(1000, 2931)):
    t0 = time.time()
    scan = list(range(5, m_max_scan + 1, 2))  # odd m
    per_m = []
    g1_all = g2_all = g4_all = True
    third_flag = {}   # m -> (y1 < e^{-√m}/3 ?)  used for the G3 dichotomy
    # Θ-Newton needs no polynomial expansion: precision demand ~ O(√m·log10 e) + headroom, far below the polyroots route
    for m in scan:
        dps = max(60, int(0.5 * (m ** 0.5)) + 45)
        y1 = y1_of(m, dps)
        sm = mp.sqrt(m)
        e_sm = mp.e ** (-sm)
        scale = e_sm / sm  # m^{-1/2} e^{-√m}
        eps_star = (mp.pi / 2) * scale
        ub = 4 * scale
        third = e_sm / 3          # (1/3) · e^{-√m}   (the proof/gate/reviewer reading)
        paper = mp.e ** (-sm / 3)  # e^{-√m/3}  (as literally written in the paper, c=1/3)
        traj = y1 / scale
        g1 = bool(y1 >= eps_star)
        g2 = bool(y1 <= ub)
        g4 = bool(y1 < paper)      # the paper's schedule misses throughout
        below_third = bool(y1 < third)
        third_flag[m] = below_third
        g1_all &= g1
        g2_all &= g2
        g4_all &= g4
        per_m.append({
            "m": m, "dps": dps,
            "y1": mp.nstr(y1, 18),
            "eps_star": mp.nstr(eps_star, 12),
            "ub_4_over_sqrtm": mp.nstr(ub, 12),
            "traj_y1_over_scale": mp.nstr(traj, 12),
            "third_e_negsqrtm": mp.nstr(third, 12),
            "paper_e_negsqrtm_over3": mp.nstr(paper, 12),
            "G1_strong_lb_ok": g1,
            "G2_ub_ok": g2,
            "y1_below_third": below_third,   # G3 raw
            "G4_paper_schedule_out": g4,
        })

    # G3: dichotomy under the e^{-√m}/3 reading — last contained / first excluded + no rebound after exit
    contained = [m for m in scan if not third_flag[m]]
    excluded = [m for m in scan if third_flag[m]]
    last_contained = max(contained) if contained else None
    first_excluded = min(excluded) if excluded else None
    # Monotonicity: the excluded set should be an upper tail (every odd m ≥ first_excluded is excluded)
    no_rebound = all(third_flag[m] for m in scan if first_excluded is not None and m >= first_excluded)
    g3_ok = (last_contained == 27 and first_excluded == 29 and no_rebound)

    # Large-m stress: strong lower bound + paper-schedule mismatch
    big = []
    for m in big_ms:
        dps = max(80, int(0.5 * (m ** 0.5)) + 55)
        y1 = y1_of(m, dps)
        sm = mp.sqrt(m)
        scale = mp.e ** (-sm) / sm
        eps_star = (mp.pi / 2) * scale
        paper = mp.e ** (-sm / 3)
        big.append({
            "m": m, "dps": dps,
            "y1": mp.nstr(y1, 14),
            "eps_star": mp.nstr(eps_star, 10),
            "y1_over_eps_star": mp.nstr(y1 / eps_star, 10),
            "G1_strong_lb_ok": bool(y1 >= eps_star),
            "paper_e_negsqrtm_over3": mp.nstr(paper, 10),
            "G4_paper_schedule_out": bool(y1 < paper),
        })
        g1_all &= bool(y1 >= eps_star)
        g4_all &= bool(y1 < paper)

    gate = {
        "G1_strong_lower_bound_eps_star": g1_all,
        "G2_upper_bound_4_over_sqrtm": g2_all,
        "G3_third_schedule_crossover_27_29": g3_ok,
        "G4_paper_schedule_e_negsqrtm_over3_always_out": g4_all,
    }
    gate_pass = all(gate.values())
    result = {
        "meta": {
            "script": "scripts/n2_checks/eps_class_gate_margin.py",
            "purpose": "Supplementary tests: strong marginal lower bound + schedule dichotomy under two readings",
            "route": "independent Theta-Newton (Theta(y)=sum atan(y/xi^k)); NOT polyroots",
            "odd_m_scan": [scan[0], scan[-1]],
            "big_ms": list(big_ms),
            "schedule_note": ("the gate/proof read the schedule as e^{-sqrt m}/3 (=third); "
                              "the paper's main text actually writes e^{-sqrt m/3} (c=1/3), "
                              "disambiguated by the paper's own floor claim floor=e^{-sqrt m}/(16R) "
                              "which forces eps^3=e^{-sqrt m} i.e. eps=e^{-sqrt m/3}."),
        },
        "gate": gate,
        "gate_pass": gate_pass,
        "crossover_third_reading": {"last_contained_odd_m": last_contained,
                                    "first_excluded_odd_m": first_excluded,
                                    "no_rebound": no_rebound},
        "runtime_s": round(time.time() - t0, 1),
        "per_m": per_m,
        "big_m": big,
    }
    with open(OUT, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print("GATE_PASS =", gate_pass)
    print(json.dumps(gate, ensure_ascii=False, indent=1))
    print("crossover (e^{-sqrt m}/3 reading): last_contained=%s first_excluded=%s no_rebound=%s"
          % (last_contained, first_excluded, no_rebound))
    print("wrote", OUT, "in", result["runtime_s"], "s")
    return result


if __name__ == "__main__":
    run()
