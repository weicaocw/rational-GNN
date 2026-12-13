"""R1 GAD duel aggregation + G2 verdict (internal note sec.2 A2 G2 criterion x internal note sec.1 R1).

Reads outputs/units_duel/*.json (one unit = all arms of a single (dataset, pipeline, seed)),
groups per-seed pairs by (dataset, pipeline), and reports:
  - mean +/- std AUC/AP and spectral params per arm;
  - rational_aaa vs the strongest polynomial rival: per-seed paired Wilcoxon (two-sided) + dAUC/dAP + direction consistency;
  - Bonferroni correction (family = the m SHARP datasets that entered the duel);
  - **G2 verdict sentence**: SHARP set = p < 0.05 after Bonferroni and dAUC > +0.01 -> PASS;
    SMOOTH set = parity is predicted, report whether it lands inside the |dAUC| <= 0.01 tie band (closes the loop);
  - rational_aaa vs rational_rand (AAA-init attribution / leakage control; not part of the gate).

Criterion fixed by the spec (internal note, mandatory fix 7): paired Wilcoxon; family = SHARP set; p_raw*m < 0.05 and dAUC > +0.01.
With 10 seeds the smallest two-sided p is 2/2^10 ~ 0.002, so p < 0.05 is reachable at m = 1.

Usage: ./.venv/bin/python scripts/duel_stats.py [--dir outputs/units_duel]
Artifacts: outputs/duel_summary.json + terminal table.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
POLY_RIVALS = ["cheb", "bernnet", "gpr", "jacobi"]          # named single-filter polynomial rivals
BANK_EXTRA = ["beta"]                                       # extra BWGNN anchor for bank5
GATE_DELTA = 0.01                                           # internal note: dAUC > +0.01
PARITY_BAND = 0.01                                          # SMOOTH tie band |dAUC| <= 0.01


def _finite(xs):
    return [x for x in xs if isinstance(x, float) and math.isfinite(x)]


def paired_wilcoxon(a: list[float], b: list[float]):
    """Two-sided paired Wilcoxon signed-rank. Returns (p, n_pairs, n_a_gt_b). Returns p=nan for too few samples or all-zero differences."""
    pairs = [(x, y) for x, y in zip(a, b)
             if math.isfinite(x) and math.isfinite(y)]
    if len(pairs) < 1:
        return float("nan"), 0, 0
    da = np.array([x for x, _ in pairs]); db = np.array([y for _, y in pairs])
    n_gt = int((da > db).sum())
    diff = da - db
    if np.allclose(diff, 0):
        return float("nan"), len(pairs), n_gt
    try:
        from scipy.stats import wilcoxon
        # zero_method='wilcox' discards zero differences; scipy switches to the exact mode automatically for tiny samples
        p = float(wilcoxon(da, db, alternative="two-sided", zero_method="wilcox").pvalue)
    except Exception:
        p = float("nan")
    return p, len(pairs), n_gt


def collect(unit_dir: Path) -> dict:
    """-> {(dataset,pipeline): {arm: {seed: {auc,ap,sp}}}}."""
    cells: dict = defaultdict(lambda: defaultdict(dict))
    meta: dict = {}
    n_err = 0
    for f in sorted(unit_dir.glob("*.json")):
        d = json.load(open(f))
        if d.get("kind") != "duel" or d.get("status") != "ok" or "result" not in d:
            if d.get("status") == "error":
                n_err += 1
            continue
        r = d["result"]
        key = (r["dataset"], r["pipeline"])
        meta.setdefault(key, {"verdict": d["cfg"].get("verdict"), "n": r.get("n"),
                              "lam_star": r.get("lam_star")})
        for arm, v in r["arms"].items():
            cells[key][arm][r["seed"]] = v
    return {"cells": cells, "meta": meta, "n_error_units": n_err}


def analyze_cell(arms: dict) -> dict:
    """One (dataset,pipeline) cell: per-arm aggregate + rational_aaa vs best rival + attribution."""
    def series(arm, field):
        seeds = sorted(arms.get(arm, {}))
        return [arms[arm][s].get(field, float("nan")) for s in seeds], seeds

    agg = {}
    present_rivals = [a for a in POLY_RIVALS + BANK_EXTRA if a in arms]
    for arm in list(arms):
        au, _ = series(arm, "auc"); apv, _ = series(arm, "ap")
        fa, fp = _finite(au), _finite(apv)
        sp = next((arms[arm][s].get("spectral_params") for s in sorted(arms[arm])
                   if "spectral_params" in arms[arm][s]), None)
        agg[arm] = {"auc_mean": float(np.mean(fa)) if fa else None,
                    "auc_std": float(np.std(fa)) if fa else None,
                    "ap_mean": float(np.mean(fp)) if fp else None,
                    "ap_std": float(np.std(fp)) if fp else None,
                    "spectral_params": sp, "n_seeds": len(fa)}

    r_auc, seeds_r = series("rational_aaa", "auc")
    r_ap, _ = series("rational_aaa", "ap")
    # best rival = highest mean AUC among the named polynomials (+beta)
    ranked = sorted((agg[a]["auc_mean"], a) for a in present_rivals
                    if agg[a]["auc_mean"] is not None)
    out = {"arms": agg, "present_rivals": present_rivals}
    if not ranked or not _finite(r_auc):
        out["gate"] = {"status": "incomplete"}
        return out
    best_rival = ranked[-1][1]
    b_auc, _ = series(best_rival, "auc"); b_ap, _ = series(best_rival, "ap")
    p_auc, n_pairs, n_gt = paired_wilcoxon(r_auc, b_auc)
    p_ap, _, _ = paired_wilcoxon(r_ap, b_ap)
    d_auc = float(np.mean(_finite(r_auc)) - np.mean(_finite(b_auc)))
    d_ap = float(np.mean(_finite(r_ap)) - np.mean(_finite(b_ap)))
    # AAA-init attribution (rational_aaa vs rational_rand)
    attr = None
    if "rational_rand" in arms:
        rr_auc, _ = series("rational_rand", "auc")
        if _finite(rr_auc):
            attr = {"delta_auc_aaa_vs_rand":
                    float(np.mean(_finite(r_auc)) - np.mean(_finite(rr_auc))),
                    "rand_auc_mean": float(np.mean(_finite(rr_auc)))}
    out["gate"] = {
        "best_rival": best_rival, "n_pairs": n_pairs,
        "delta_auc": d_auc, "delta_ap": d_ap,
        "wilcoxon_p_auc": p_auc, "wilcoxon_p_ap": p_ap,
        "direction_consistency": f"{n_gt}/{n_pairs}",
        "rational_aaa_auc_mean": agg["rational_aaa"]["auc_mean"],
        "best_rival_auc_mean": agg[best_rival]["auc_mean"],
        "aaa_init_attribution": attr,
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs/units_duel")
    args = ap.parse_args()
    col = collect(ROOT / args.dir)
    cells, meta = col["cells"], col["meta"]

    results = {}
    for key in sorted(cells):
        results[key] = analyze_cell(cells[key])
        results[key]["meta"] = meta[key]

    # Bonferroni family = datasets that entered the duel and were judged SHARP (deduplicated; the single pipeline is the gate)
    sharp_ds = sorted({ds for (ds, pipe), m in meta.items()
                       if m.get("verdict") == "SHARP" and pipe == "single"})
    m_family = max(len(sharp_ds), 1)

    verdicts = {}
    for (ds, pipe), res in results.items():
        g = res.get("gate", {})
        if g.get("status") == "incomplete" or "delta_auc" not in g:
            continue
        vd = res["meta"].get("verdict")
        p_raw = g["wilcoxon_p_auc"]
        if vd == "SHARP" and pipe == "single":
            p_bonf = (p_raw * m_family) if (isinstance(p_raw, float) and math.isfinite(p_raw)) else float("nan")
            passed = (math.isfinite(p_bonf) and p_bonf < 0.05 and g["delta_auc"] > GATE_DELTA)
            verdicts[f"{ds}/{pipe}"] = {
                "role": "G2 gate (SHARP)", "p_raw": p_raw, "m_family": m_family,
                "p_bonferroni": p_bonf, "delta_auc": g["delta_auc"],
                "delta_ap": g["delta_ap"], "pass": bool(passed),
                "sentence": (
                    f"G2 {'PASS' if passed else 'FAIL'}: {ds} single tier, rational (AAA-init) "
                    f"vs best rival {g['best_rival']}, dAUC={g['delta_auc']:+.4f}"
                    f" (AP {g['delta_ap']:+.4f}), paired Wilcoxon p_raw={p_raw:.4g}"
                    f", Bonferroni(m={m_family}) p={p_bonf:.4g}, direction {g['direction_consistency']}"
                    f". Criterion = p < 0.05 after Bonferroni and dAUC > +{GATE_DELTA}.")}
        elif vd == "SMOOTH":
            in_band = abs(g["delta_auc"]) <= PARITY_BAND
            verdicts[f"{ds}/{pipe}"] = {
                "role": "parity confirm (SMOOTH)", "delta_auc": g["delta_auc"],
                "in_parity_band": bool(in_band), "p_raw": p_raw,
                "sentence": (
                    f"SMOOTH confirmation: {ds} predicts parity, measured dAUC={g['delta_auc']:+.4f}"
                    f" (inside the |d| <= {PARITY_BAND} tie band = {in_band}), paired p={p_raw:.4g}"
                    f". Closes the diagnose -> predict -> verify loop.")}

    out = {"results": {f"{k[0]}/{k[1]}": v for k, v in results.items()},
           "bonferroni_family_sharp": sharp_ds, "m_family": m_family,
           "verdicts": verdicts, "n_error_units": col["n_error_units"]}
    (ROOT / "outputs").mkdir(exist_ok=True)
    json.dump(out, open(ROOT / "outputs" / "duel_summary.json", "w"),
              ensure_ascii=False, indent=1)

    # terminal table
    print(f"# R1 GAD duel aggregation (error units {col['n_error_units']}; Bonferroni family SHARP={sharp_ds} m={m_family})\n")
    for (ds, pipe), res in sorted(results.items()):
        vd = res["meta"].get("verdict")
        print(f"## {ds} / {pipe}  [{vd}]  n={res['meta'].get('n')}")
        for arm, a in res["arms"].items():
            if a["auc_mean"] is None:
                print(f"   {arm:14s}  (no valid seed)"); continue
            print(f"   {arm:14s}  AUC {a['auc_mean']:.4f}±{a['auc_std']:.4f}  "
                  f"AP {a['ap_mean']:.4f}±{a['ap_std']:.4f}  spectral params={a['spectral_params']}  "
                  f"(n={a['n_seeds']})")
        g = res.get("gate", {})
        if "delta_auc" in g:
            print(f"   -> rational vs {g['best_rival']}: dAUC={g['delta_auc']:+.4f} "
                  f"dAP={g['delta_ap']:+.4f} Wilcoxon p={g['wilcoxon_p_auc']:.4g} "
                  f"direction {g['direction_consistency']}")
            if g.get("aaa_init_attribution"):
                print(f"     AAA-init attribution: dAUC(aaa-rand)="
                      f"{g['aaa_init_attribution']['delta_auc_aaa_vs_rand']:+.4f}")
        print()
    print("# ===== G2 verdict sentences =====")
    for k, v in verdicts.items():
        print(f"[{v['role']}] {v['sentence']}")


if __name__ == "__main__":
    main()
