"""Aggregate the cluster unit artifacts outputs/units/*.json -> summary table (markdown + JSON).
Usage: uv run python scripts/aggregate_units.py [--dir outputs/units]
Output: outputs/campaign_summary.json + a markdown table on the terminal
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def key_of(cfg: dict) -> tuple:
    k = cfg["kind"]
    if k == "real":
        return ("real", cfg["dataset"], cfg["host"], cfg["resp"], cfg.get("budget", 13))
    if k in ("roman", "matvec"):
        return ("matvec", cfg.get("dataset", "roman-empire"), cfg["host"], cfg["resp"],
                cfg.get("eps", 0.05))
    if k == "sharp":
        tag = "negctl" if cfg.get("negctl") else (
            f"noise{cfg['noise']}" if cfg.get("noise") else (
            f"init-{cfg['init']}" if cfg.get("init") else (
            f"P{cfg['P']}" if cfg.get("P") else (
            f"eps{cfg['eps']}" if "eps" in cfg else (
            f"B{cfg['budget']}" if "budget" in cfg else "std")))))
        return ("sharp", cfg.get("graph", "minesweeper"), cfg.get("target", "gauss"),
                cfg["delta"], cfg["resp"], tag)
    if k == "scaletime":
        return ("scaletime", cfg["n"])
    return (k,)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs/units")
    args = ap.parse_args()
    groups, errors, times = defaultdict(list), [], []
    # Duplicate-record guard (erratum, 2026-07-10): the canary u0.json and manifest_u0.json
    # are two dumps of the same record and were once double-counted in the GPR x Minesweeper
    # cell (0.8978; the clean value is 0.8983, internal note).
    # Fingerprint = full text of cfg + result; legitimate repeated splits from different
    # seeds are kept because their result differs.
    seen_fp, dup_files, n_foreign = set(), [], 0
    for f in sorted((ROOT / args.dir).glob("*.json")):
        d = json.load(open(f))
        if "cfg" not in d:            # foreign schema (e.g. N2 EN-4 units), not handled by this collector
            n_foreign += 1
            continue
        if d["status"] != "ok":
            errors.append({"file": f.name, "cfg": d["cfg"], "err": d.get("error", "")[-200:]})
            continue
        if "result" not in d:
            n_foreign += 1
            continue
        r = d["result"]
        fp = (json.dumps(d["cfg"], sort_keys=True), json.dumps(r, sort_keys=True))
        if fp in seen_fp:
            dup_files.append(f.name)
            continue
        seen_fp.add(fp)
        times.append(d["seconds"])
        metric = r.get("auc", r.get("acc"))
        groups[key_of(d["cfg"])].append((metric, r))
    summary = {}
    for k, vals in sorted(groups.items()):
        ms = [v[0] for v in vals if v[0] is not None and not (isinstance(v[0], float) and np.isnan(v[0]))]
        summary[str(k)] = {"n": len(vals), "mean": float(np.mean(ms)) if ms else None,
                           "std": float(np.std(ms)) if ms else None}
        if k[0] == "scaletime":
            summary[str(k)] = vals[0][1]
    out = {"groups": summary, "errors": errors,
           "n_units": sum(len(v) for v in groups.values()), "n_errors": len(errors),
           "n_exact_duplicates_skipped": len(dup_files), "duplicate_files": dup_files,
           "n_foreign_schema_skipped": n_foreign,
           "median_unit_seconds": float(np.median(times)) if times else None}
    json.dump(out, open(ROOT / "outputs" / "campaign_summary.json", "w"),
              indent=1, ensure_ascii=False)

    print(f"units ok={out['n_units']} errors={out['n_errors']} "
          f"dups_skipped={len(dup_files)}{' ' + str(dup_files) if dup_files else ''} "
          f"median {out['median_unit_seconds']}s\n")
    # real-data matrix table
    print("## real matrix (AUC)")
    for k, v in sorted(summary.items()):
        if k.startswith("('real'") or k.startswith("('matvec'"):
            print(f"{k}: {v['mean']:.4f}±{v['std']:.4f} (n={v['n']})" if v.get("mean") else k)
    print("\n## sharp / ablations (AUC)")
    for k, v in sorted(summary.items()):
        if k.startswith("('sharp'"):
            print(f"{k}: {v['mean']:.4f}±{v['std']:.4f} (n={v['n']})" if v.get("mean") else k)
    print("\n## scaletime")
    for k, v in sorted(summary.items()):
        if k.startswith("('scaletime'"):
            print(f"{k}: {v}")
    if errors:
        print(f"\n## ERRORS ({len(errors)}) — first 5")
        for e in errors[:5]:
            print(e["file"], e["cfg"], e["err"][:120])


if __name__ == "__main__":
    main()
