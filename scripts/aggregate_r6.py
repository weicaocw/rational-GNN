"""Aggregate the R6 blocker-clearing artifacts outputs/units_r6/*.json -> three subtask summaries + Fig4 plot data + LP reference.

Usage: ./.venv/bin/python scripts/aggregate_r6.py [--dir outputs/units_r6]
Outputs:
  outputs/r6_summary.json            full table of the three subtasks (mean/std/bootstrap 95%CI/collapse delta/cross-check)
  outputs/plugin_sharp_cell_r6.json  schema compatible with make_sharp_cell_fig.py (10-seed Fig4)
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
RNG = np.random.default_rng(0)


def boot_ci(vals, B=10000, lo=2.5, hi=97.5):
    """Bootstrap percentile CI of the mean."""
    vals = np.asarray([v for v in vals if v is not None and np.isfinite(v)], float)
    if len(vals) == 0:
        return (None, None)
    idx = RNG.integers(0, len(vals), size=(B, len(vals)))
    means = vals[idx].mean(1)
    return (float(np.percentile(means, lo)), float(np.percentile(means, hi)))


def paired_boot_ci(a, b, B=10000, lo=2.5, hi=97.5):
    """Bootstrap CI of the mean paired difference (a-b) (a, b aligned by seed)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    idx = RNG.integers(0, len(d), size=(B, len(d)))
    md = d[idx].mean(1)
    return float(d.mean()), (float(np.percentile(md, lo)), float(np.percentile(md, hi)))


def load_units(d: Path):
    recs = []
    for f in sorted(d.glob("*.json")):
        r = json.load(open(f))
        if "cfg" not in r or r.get("status") != "ok":
            continue
        recs.append(r)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs/units_r6")
    args = ap.parse_args()
    recs = load_units(ROOT / args.dir)
    summary = {"source_dir": args.dir, "n_units_ok": len(recs)}

    # ============ subtask 1: Fig4 delta-sweep, 10 seeds ============
    # (delta, resp) -> {seed: auc}. Isolated by the manifest field (fig4 and ablinit overlap on the
    # delta=0.06 x rational no-init config; double counting would inflate n -- accept manifest_r6_fig4 only).
    fig = defaultdict(dict)
    for r in recs:
        c = r["cfg"]
        if r.get("manifest") == "manifest_r6_fig4" and c.get("kind") == "sharp" \
                and c.get("delta") in (0.5, 0.25, 0.12, 0.06):
            fig[(c["delta"], c["resp"])][c["seed"]] = r["result"].get("auc")
    fig4_rows, plot_rows = [], []
    HOSTMAP = [("GPR-GNN", "native", "gpr"), ("GPR-GNN", "rational", "rational"),
               ("BernNet", "native", "bernnet"), ("BernNet", "rational", "rational")]
    deltas = sorted({d for d, _ in fig}, reverse=True)
    for d in deltas:
        per = {}
        for resp in ("gpr", "bernnet", "rational"):
            seeds = fig.get((d, resp), {})
            aucs = [seeds[s] for s in sorted(seeds)]
            per[resp] = aucs
            if aucs:
                ci = boot_ci(aucs)
                fig4_rows.append({"delta": d, "resp": resp, "n_seeds": len(aucs),
                                  "auc_mean": float(np.mean(aucs)), "auc_std": float(np.std(aucs)),
                                  "ci95": ci})
        # collapse delta (paired): rational - native host, 10-seed bootstrap CI
        for host_resp, native in (("gpr", "gpr"), ("bernnet", "bernnet")):
            if per.get("rational") and per.get(native) and len(per["rational"]) == len(per[native]):
                md, ci = paired_boot_ci(per["rational"], per[native])
                fig4_rows.append({"delta": d, "collapse": f"rational-{native}",
                                  "delta_mean_pt": md * 100, "ci95_pt": [ci[0] * 100, ci[1] * 100],
                                  "n_seeds": len(per["rational"])})
        # plot schema (compatible with plugin_sharp_cell.json: host x response)
        for host, response, resp in HOSTMAP:
            aucs = per.get(resp, [])
            if aucs:
                plot_rows.append({"delta": d, "host": host, "response": response,
                                  "auc_mean": float(np.mean(aucs)), "auc_std": float(np.std(aucs)),
                                  "aucs": aucs})
    summary["subtask1_fig4"] = fig4_rows

    # cross-check against the frozen anchor (seed0-2 vs outputs/plugin_sharp_cell.json)
    frozen_path = OUT / "plugin_sharp_cell.json"
    if frozen_path.exists():
        fr = json.load(open(frozen_path))
        fmap = {}  # (delta, host, response) -> aucs (3)
        for row in fr["rows"]:
            fmap[(row["delta"], row["host"], row["response"])] = row["aucs"]
        checks = []
        respmap = {"gpr": ("GPR-GNN", "native"), "bernnet": ("BernNet", "native"),
                   "rational": ("GPR-GNN", "rational")}
        for d in deltas:
            for resp in ("gpr", "bernnet", "rational"):
                new = [fig.get((d, resp), {}).get(s) for s in (0, 1, 2)]
                host, response = respmap[resp]
                old = fmap.get((d, host, response))
                if old and all(x is not None for x in new):
                    dif = [abs(a - b) for a, b in zip(new, old)]
                    checks.append({"delta": d, "resp": resp, "new_seed0-2": [round(x, 5) for x in new],
                                   "frozen_seed0-2": [round(x, 5) for x in old],
                                   "max_abs_diff": round(max(dif), 5)})
        summary["subtask1_repro_vs_frozen"] = checks

    # ============ subtask 2: AAA-init ablation (accept manifest_r6_ablinit only, to avoid double counting with fig4) ============
    ab = defaultdict(dict)  # (delta, tag) -> {seed: auc}
    for r in recs:
        c = r["cfg"]
        if r.get("manifest") == "manifest_r6_ablinit" and c.get("kind") == "sharp" \
                and c.get("resp") == "rational" and c.get("delta") in (0.06, 0.10, 0.20):
            tag = "aaa" if c.get("init") == "aaa" else "rand"
            ab[(c["delta"], tag)][c["seed"]] = r["result"].get("auc")
    abl_rows = []
    for d in sorted({dd for dd, _ in ab}):
        rec = {"delta": d}
        arms = {}
        for tag in ("rand", "aaa"):
            seeds = ab.get((d, tag), {})
            aucs = [seeds[s] for s in sorted(seeds)]
            arms[tag] = aucs
            if aucs:
                rec[tag] = {"n_seeds": len(aucs), "auc_mean": float(np.mean(aucs)),
                            "auc_std": float(np.std(aucs)), "ci95": boot_ci(aucs)}
        if arms.get("aaa") and arms.get("rand") and len(arms["aaa"]) == len(arms["rand"]):
            md, ci = paired_boot_ci(arms["aaa"], arms["rand"])
            rec["delta_aaa_minus_rand_pt"] = md * 100
            rec["ci95_pt"] = [ci[0] * 100, ci[1] * 100]
        abl_rows.append(rec)
    summary["subtask2_ablinit"] = abl_rows

    # ============ subtask 3: end-to-end at 7e5 inside the theorem coverage + LP reference ============
    cov = defaultdict(dict)  # (n, resp) -> {seed: result}
    for r in recs:
        c = r["cfg"]
        if c.get("kind") == "sharpbig":
            cov[(c["n"], c["resp"])][c["seed"]] = r["result"]
    cov_rows = []
    for (n, resp) in sorted(cov):
        res = cov[(n, resp)]
        aucs = [res[s]["auc"] for s in sorted(res)]
        sps = [res[s].get("sec_per_step") for s in sorted(res)]
        cov_rows.append({"n": n, "resp": resp, "n_seeds": len(aucs),
                         "auc_mean": float(np.mean(aucs)), "auc_std": float(np.std(aucs)),
                         "ci95": boot_ci(aucs), "budget": 13,
                         "median_sec_per_step": float(np.median([x for x in sps if x])) if sps else None})
    # end-to-end collapse delta @ 7e5 (rational - gpr, paired)
    for n in sorted({nn for nn, _ in cov}):
        rat = cov.get((n, "rational"), {}); gpr = cov.get((n, "gpr"), {})
        common = sorted(set(rat) & set(gpr))
        if common:
            md, ci = paired_boot_ci([rat[s]["auc"] for s in common], [gpr[s]["auc"] for s in common])
            cov_rows.append({"n": n, "collapse": "rational-gpr", "delta_mean_pt": md * 100,
                             "ci95_pt": [ci[0] * 100, ci[1] * 100], "n_seeds": len(common)})
    # LP certificate reference (the N=7e5, K=12 row of b1_bigN_lp.json -- the theorem floor instantiated)
    b1 = OUT / "b1_bigN_lp.json"
    lp_ref = None
    if b1.exists():
        for row in json.load(open(b1)).get("rows", []):
            if row["N"] == 700000 and row["budget"] == 13:
                lp_ref = {k: row[k] for k in ("N", "budget", "K", "poly_disc", "proven_floor",
                          "rat_disc", "rat_witness", "hypothesis_holds", "floor_certified_by_LP",
                          "beta_asymptote") if k in row}
                lp_ref["note"] = ("LP certificate target = |lambda-1| (the canonical kink of the theorem, window [0.5,1.5]); "
                                  "end-to-end target = Gaussian band-pass lam0=0.75 delta=0.06 (Fig4 / plugin_sharp_cell "
                                  "protocol). Both are sharp features on C_N; the LP row reports the K=12 polynomial class "
                                  "limit poly_disc, the proven floor proven_floor (=c0*r/3K), the rational witness rat_disc, "
                                  "and the density hypothesis hypothesis_holds.")
    summary["subtask3_cov7e5"] = {"rows": cov_rows, "lp_certificate_ref": lp_ref}

    json.dump(summary, open(OUT / "r6_summary.json", "w"), indent=1, ensure_ascii=False)
    if plot_rows:
        json.dump({"meta": {"seeds": 10, "graph": "minesweeper", "lam0": 0.75,
                            "source": "R6 aggregate_r6.py (10-seed)"}, "rows": plot_rows},
                  open(OUT / "plugin_sharp_cell_r6.json", "w"), indent=1, ensure_ascii=False)

    # ---- terminal summary ----
    print(f"units ok = {len(recs)}\n")
    print("## subtask 1: Fig4 delta-sweep (10-seed)")
    for row in fig4_rows:
        if "auc_mean" in row:
            ci = row["ci95"]
            print(f"  delta={row['delta']:<5} {row['resp']:8s}: {row['auc_mean']:.4f}±{row['auc_std']:.4f} "
                  f"(n={row['n_seeds']}, CI[{ci[0]:.4f},{ci[1]:.4f}])")
        elif "collapse" in row:
            print(f"  delta={row['delta']:<5} collapse {row['collapse']:16s}: {row['delta_mean_pt']:+.2f}pt "
                  f"CI[{row['ci95_pt'][0]:+.2f},{row['ci95_pt'][1]:+.2f}]pt")
    if summary.get("subtask1_repro_vs_frozen"):
        print("\n## subtask 1: cross-check vs frozen anchor (seed0-2)")
        for c in summary["subtask1_repro_vs_frozen"]:
            print(f"  delta={c['delta']:<5} {c['resp']:8s}: max|diff|={c['max_abs_diff']:.5f}  "
                  f"new={c['new_seed0-2']} frozen={c['frozen_seed0-2']}")
    print("\n## subtask 2: AAA-init ablation")
    for row in abl_rows:
        s = f"  delta={row['delta']:<5}"
        for tag in ("rand", "aaa"):
            if tag in row:
                s += f"  {tag}={row[tag]['auc_mean']:.4f}±{row[tag]['auc_std']:.4f}(n={row[tag]['n_seeds']})"
        if "delta_aaa_minus_rand_pt" in row:
            s += f"  diff(aaa-rand)={row['delta_aaa_minus_rand_pt']:+.3f}pt CI[{row['ci95_pt'][0]:+.3f},{row['ci95_pt'][1]:+.3f}]"
        print(s)
    print("\n## subtask 3: end-to-end at 7e5 inside theorem coverage")
    for row in cov_rows:
        if "auc_mean" in row:
            ci = row["ci95"]
            print(f"  n={row['n']:>7} {row['resp']:8s}: AUC {row['auc_mean']:.4f}±{row['auc_std']:.4f} "
                  f"(n={row['n_seeds']}, CI[{ci[0]:.4f},{ci[1]:.4f}], {row['median_sec_per_step']}s/step)")
        elif "collapse" in row:
            print(f"  n={row['n']:>7} collapse {row['collapse']}: {row['delta_mean_pt']:+.2f}pt "
                  f"CI[{row['ci95_pt'][0]:+.2f},{row['ci95_pt'][1]:+.2f}]pt")
    if lp_ref:
        print(f"\n  LP certificate @N=7e5 K=12: poly_disc(class limit)={lp_ref['poly_disc']:.5f}  "
              f"proven_floor(proven floor)={lp_ref['proven_floor']:.5f}  "
              f"rat_witness={lp_ref['rat_disc']:.5f}[{lp_ref['rat_witness']}]  "
              f"hypothesis_holds={lp_ref['hypothesis_holds']}")
    print(f"\nsaved {OUT/'r6_summary.json'} + {OUT/'plugin_sharp_cell_r6.json'}")


if __name__ == "__main__":
    main()
