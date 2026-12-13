"""R5 aggregation: Specformer empirical upper bound vs the rational head (13 params) vs polynomial hosts @ minesweeper sharp cell.

Merges outputs/units_r5/specformer_sharp_cell_*.json (local grid + cluster array units),
outputs/plugin_sharp_cell_r6.json (10-seed reference, cited without rerunning) and
outputs/units_r5/rational_head_timing.json (same-machine wall clock),
and emits the A-supplement-3 acceptance verdict (does the head reach the Specformer within 1 AUC point, plus the cost comparison).

Run: uv run python scripts/aggregate_r5.py
Artifacts: outputs/units_r5/r5_summary.json + terminal table
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
R5 = ROOT / "outputs" / "units_r5"


def _env_label(meta: dict) -> str:
    """Machine grouping label: cluster (hpc1) units run torch 2.9.x, the local Intel mac runs torch 2.2.x."""
    tv = meta.get("torch", "?")
    lab = "hpc1" if tv.startswith("2.9") else "local"
    return f"{lab}(torch{tv},thr{meta.get('threads') or 'def'})"


def load_specformer():
    """Merge every specformer unit JSON -> {(config, delta): {seed: auc}} + metadata."""
    by_key: dict = {}
    metas = []
    for f in sorted(glob.glob(str(R5 / "specformer_sharp_cell_*.json"))):
        d = json.load(open(f))
        meta = d["meta"]
        metas.append({"file": Path(f).name, "env": _env_label(meta),
                      **{k: meta.get(k) for k in
                         ("config", "device", "threads", "torch", "host",
                          "seed_range", "eigh_cost")}})
        seeds = meta.get("seed_range") or list(range(meta.get("seeds", 0)))
        env = _env_label(meta)
        for row in d["rows"]:
            key = (row["config"], row["delta"])
            slot = by_key.setdefault(key, {"aucs": {}, "params": row["params"],
                                           "sec_per_epoch": {}, "epochs": {}})
            for i, s in enumerate(seeds):
                if i < len(row["aucs"]):
                    slot["aucs"][s] = row["aucs"][i]     # a later write overwrites the same (config,delta,seed) (idempotent)
            slot["sec_per_epoch"].setdefault(env, []).extend(row.get("sec_per_epoch", []))
            slot["epochs"].setdefault(env, []).extend(row.get("epochs", []))
    return by_key, metas


def main():
    ref = json.load(open(ROOT / "outputs" / "plugin_sharp_cell_r6.json"))
    ref_rows = {}   # (delta, host, response) -> row
    for r in ref["rows"]:
        ref_rows[(r["delta"], r["host"], r["response"])] = r

    spec, metas = load_specformer()
    timing = None
    tf = R5 / "rational_head_timing.json"
    if tf.exists():
        timing = json.load(open(tf))

    deltas = [0.5, 0.12, 0.06]
    configs = sorted({c for (c, _) in spec})
    print("=" * 100)
    print("R5: empirical upper bound from a function-class-unrestricted model (Specformer) @ minesweeper sharp cell (Gaussian band-pass, lam0=0.75)")
    print("=" * 100)
    hdr = f"{'delta':>5} | {'GPR native':>12} {'Bern native':>12} | {'rational(13p)':>14} |"
    for c in configs:
        hdr += f" {'Spec[' + c + ']':>14}"
    hdr += " | d(Spec-rat)"
    print(hdr)
    print("-" * len(hdr))

    summary_rows = []
    for d in deltas:
        gn = ref_rows.get((d, "GPR-GNN", "native"))
        bn = ref_rows.get((d, "BernNet", "native"))
        ra = ref_rows.get((d, "GPR-GNN", "rational"))
        line = (f"{d:>5} | {gn['auc_mean']:>12.4f} {bn['auc_mean']:>12.4f} | "
                f"{ra['auc_mean']:>8.4f}±{ra['auc_std']:.4f} |")
        srow = {"delta": d,
                "gpr_native": [gn["auc_mean"], gn["auc_std"]],
                "bern_native": [bn["auc_mean"], bn["auc_std"]],
                "rational": [ra["auc_mean"], ra["auc_std"], 13],
                "specformer": {}}
        gap_main = None
        for c in configs:
            slot = spec.get((c, d))
            if slot and slot["aucs"]:
                vals = [slot["aucs"][s] for s in sorted(slot["aucs"])]
                mu, sd = float(np.mean(vals)), float(np.std(vals))
                line += f" {mu:>7.4f}±{sd:.4f}"
                srow["specformer"][c] = {"auc_mean": mu, "auc_std": sd,
                                         "n_seeds": len(vals), "aucs_by_seed": {str(k): v for k, v in sorted(slot['aucs'].items())},
                                         "params": slot["params"],
                                         "sec_per_epoch_by_env": {e: float(np.mean(v)) for e, v in slot["sec_per_epoch"].items() if v},
                                         "epochs_by_env": {e: float(np.mean(v)) for e, v in slot["epochs"].items() if v}}
                if c == "small":
                    gap_main = mu - ra["auc_mean"]
            else:
                line += f" {'—':>14}"
        line += f" | {gap_main:+.4f}" if gap_main is not None else " |    —"
        srow["gap_spec_small_minus_rational"] = gap_main
        summary_rows.append(srow)
        print(line)

    # ---- A-supplement-3 acceptance verdict ----
    print("\n---- A-supplement-3 acceptance verdict (sharp region delta in {0.12,0.06}, main config small) ----")
    verdicts = []
    for srow in summary_rows:
        d = srow["delta"]
        if d not in (0.12, 0.06):
            continue
        sp = srow["specformer"].get("small")
        if not sp:
            verdicts.append({"delta": d, "verdict": "PENDING (no Specformer data)"})
            continue
        ra_mu = srow["rational"][0]
        gap = sp["auc_mean"] - ra_mu
        within = abs(gap) <= 0.01
        ceiling = sp["auc_mean"] >= 0.995 and ra_mu >= 0.995
        v = {"delta": d, "spec_auc": sp["auc_mean"], "rational_auc": ra_mu,
             "gap_auc_pts": gap * 100, "head_within_1pt": bool(within),
             "both_at_ceiling": bool(ceiling)}
        if ceiling:
            v["verdict"] = "upper bound = ceiling: Specformer and the head both reach ~0.999; the head gets there with 13 spectral params"
        elif within:
            v["verdict"] = "the head reaches the Specformer within 1 AUC point"
        elif gap > 0.01:
            v["verdict"] = "Specformer exceeds the head by >1 point (the upper bound is not matched by the head)"
        else:
            v["verdict"] = "Specformer falls below the head by >1 point (re-judge after tuning on the preregistered grid)"
        verdicts.append(v)
        print(f"  delta={d}: Spec={sp['auc_mean']:.4f} rational={ra_mu:.4f} "
              f"gap={gap*100:+.2f}pt -> {v['verdict']}")

    # ---- cost comparison (grouped by machine; Specformer also pays a one-time O(N^3) eigh) ----
    print("\n---- cost comparison (Specformer also pays a one-time O(N^3) eigh; the rational head is eig-free) ----")
    cost = {}
    eigh_by_env = {}
    for m in metas:
        if m.get("eigh_cost"):
            eigh_by_env[m["env"]] = m["eigh_cost"]["eigh_sec"]
    # Specformer: sec/epoch and epochs aggregated per env (all deltas merged)
    env_spe, env_eps = {}, {}
    for srow in summary_rows:
        sp = srow["specformer"].get("small")
        if not sp:
            continue
        for e, v in sp["sec_per_epoch_by_env"].items():
            env_spe.setdefault(e, []).append(v)
        for e, v in sp["epochs_by_env"].items():
            env_eps.setdefault(e, []).append(v)
    for e in sorted(env_spe):
        spe, eps = float(np.mean(env_spe[e])), float(np.mean(env_eps[e]))
        cost[f"specformer_small@{e}"] = {
            "params": 2233, "sec_per_epoch": spe, "epochs_mean": eps,
            "train_wall_sec_per_seed": spe * eps,
            "one_time_eigh_sec": eigh_by_env.get(e)}
    if timing:
        rt = timing["rows"]
        cost["rational_head@local"] = {
            "params": rt[0]["params"],
            "sec_per_step_mean": float(np.mean([r["sec_per_step"] for r in rt])),
            "steps": rt[0]["steps"],
            "one_time_eigh_sec": 0.0,
            "train_wall_sec_per_seed": float(np.mean([r["sec_per_step"] for r in rt])) * rt[0]["steps"],
            "note": "eig-free: training/inference only needs sparse LU/GMRES, no eigendecomposition; spectral propagation in this table reuses cached evecs, same pipeline as the host"}
    # rational head @ hpc1: cite the wall clock of the r6 fig4 manifest units (300 steps, loading included)
    r6_secs = []
    for f in glob.glob(str(ROOT / "outputs" / "units_r6" / "manifest_r6_fig4_u*.json")):
        d = json.load(open(f))
        if d.get("cfg", {}).get("resp") == "rational" and isinstance(d.get("seconds"), (int, float)):
            r6_secs.append(d["seconds"])
    if r6_secs:
        cost["rational_head@hpc1"] = {
            "params": 13, "steps": 300,
            "unit_wall_sec_mean_incl_load": float(np.mean(r6_secs)),
            "n_units": len(r6_secs),
            "source": "outputs/units_r6/manifest_r6_fig4_u*.json (resp=rational)"}
    for k, v in cost.items():
        print(f"  {k}: {json.dumps(v, ensure_ascii=False)}")

    # ---- optional value-add cell: yelpchi_rur (real fraud labels, n=45954) ----
    yelp = None
    yfiles = sorted(glob.glob(str(R5 / "specformer_yelpchi_rur_s*.json")))
    if yfiles:
        recs = [json.load(open(f)) for f in yfiles]
        aucs = [r["row"]["test_auc"] for r in recs]
        aps = [r["row"]["test_ap"] for r in recs]
        duel = json.load(open(ROOT / "outputs" / "duel_summary.json"))
        single = duel["results"]["yelpchi_rur/single"]["arms"]
        bank5 = duel["results"]["yelpchi_rur/bank5"]["arms"]
        yelp = {"specformer_penn": {
                    "auc_mean": float(np.mean(aucs)), "auc_std": float(np.std(aucs)),
                    "ap_mean": float(np.mean(aps)), "n_seeds": len(aucs),
                    "params": recs[0]["row"]["params"],
                    "sec_per_epoch": float(np.mean([r["row"]["sec_per_epoch"] for r in recs])),
                    "epochs_mean": float(np.mean([r["row"]["epochs"] for r in recs])),
                    "one_time_eigh_sec_cluster": recs[0]["meta"]["one_time_eigh_sec_cluster"],
                    "spectrum": recs[0]["meta"]["spectrum"]},
                "duel_reference": {
                    "single13_rational": single["rational_aaa"]["auc_mean"],
                    "single13_best_poly": max(single[a]["auc_mean"] for a in
                                              ("cheb", "bernnet", "gpr", "jacobi")),
                    "bank5_25p_rational": bank5["rational_aaa"]["auc_mean"],
                    "bank5_beta_bwgnn": bank5["beta"]["auc_mean"]}}
        print("\n---- optional cell: yelpchi_rur real labels (the SHARP cell of the R1 duel; cites duel_summary) ----")
        print(f"  Specformer[official penn impl, truncated spectrum sm3000+lm3000]: AUC {yelp['specformer_penn']['auc_mean']:.4f}"
              f"±{yelp['specformer_penn']['auc_std']:.4f} ({len(aucs)} seeds, {recs[0]['row']['params']} params, "
              f"one-time eigh {recs[0]['meta']['one_time_eigh_sec_cluster']:.0f}s@cluster)")
        print(f"  reference (13-param single filter): rational {yelp['duel_reference']['single13_rational']:.4f}, "
              f"best-poly {yelp['duel_reference']['single13_best_poly']:.4f}")
        print(f"  reference (25-param bank5+MLP): rational {yelp['duel_reference']['bank5_25p_rational']:.4f}, "
              f"BWGNN-beta {yelp['duel_reference']['bank5_beta_bwgnn']:.4f}")

    out = {"reference": "outputs/plugin_sharp_cell_r6.json (10-seed)",
           "specformer_meta": metas, "rows": summary_rows,
           "verdicts": verdicts, "cost": cost, "yelpchi_rur_optional": yelp}
    of = R5 / "r5_summary.json"
    json.dump(out, open(of, "w"), indent=1, ensure_ascii=False)
    print(f"\nsaved {of}")


if __name__ == "__main__":
    main()
