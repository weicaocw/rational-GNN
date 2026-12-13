#!/usr/bin/env python
"""Summarize outputs/anomaly_*.json -> master table (dataset x filter -> AUC/AP + rank of
the rational head + Δ against the best rival).

Verdict console for the "decisive win across many graphs" question: see at a glance whether
the rational head wins/ties/loses on each real binary-classification graph, and whether a
pattern emerges (heterophily = smooth high-pass -> tie/loss; GAD high-frequency sharp -> a
win there redeems the sharpness claim).

Usage: uv run python scripts/_anomaly_summarize.py
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FAMS = ["aaa_pr", "cheb", "bernnet", "gpr", "jacobi", "beta"]
LABEL = {"aaa_pr": "AAA-PR (rat.)", "cheb": "Cheb", "bernnet": "BernNet",
         "gpr": "GPR", "jacobi": "Jacobi", "beta": "Beta(BWGNN)"}


def rank_of(agg, metric, fam):
    """Rank of fam under this metric (1 = best). Ranked only among the families present."""
    vals = [(agg[f][metric][0], f) for f in agg]
    vals.sort(reverse=True)
    for i, (_, f) in enumerate(vals, 1):
        if f == fam:
            return i
    return None


def main():
    files = sorted((ROOT / "outputs").glob("anomaly_*.json"))
    if not files:
        print("no outputs/anomaly_*.json found"); return
    rows = []
    for fp in files:
        d = json.loads(fp.read_text())
        agg = d["agg"]
        ds = d["dataset"]
        setup = f"bank{d.get('bank',1)}/{d.get('head','linear')}"
        a_auc = agg.get("aaa_pr", {}).get("auc", [float('nan')])[0]
        a_ap = agg.get("aaa_pr", {}).get("ap", [float('nan')])[0]
        r_auc = rank_of(agg, "auc", "aaa_pr")
        r_ap = rank_of(agg, "ap", "aaa_pr")
        nfam = len(agg)
        verdict = ("decisive win" if (r_auc == 1 and d.get("delta_auc_vs_best_rival", 0) > 0.01)
                   else "win" if r_auc == 1
                   else "tie" if r_auc and r_auc <= 2
                   else "loss")
        rows.append((ds, setup, a_auc, r_auc, a_ap, r_ap, nfam,
                     d.get("delta_auc_vs_best_rival"), d.get("delta_ap_vs_best_rival"), verdict, agg))

    print(f"\n{'='*92}\nReal binary-classification graphs: rational vs polynomial/Beta suite "
          f"-- master table for hunting decisive wins\n{'='*92}")
    print(f"{'dataset':12s}{'setup':14s}{'AUC':>8s}{'rk':>4s}{'AP':>8s}{'rk':>4s}"
          f"{'ΔAUC':>9s}{'ΔAP':>9s}  verdict")
    print("-" * 92)
    for ds, setup, a_auc, r_auc, a_ap, r_ap, nfam, dauc, dap, verdict, _ in rows:
        da = f"{dauc:+.3f}" if dauc is not None else "  —  "
        dp = f"{dap:+.3f}" if dap is not None else "  —  "
        print(f"{ds:12s}{setup:14s}{a_auc:>8.4f}{str(r_auc)+'/'+str(nfam):>4s}"
              f"{a_ap:>8.4f}{str(r_ap)+'/'+str(nfam):>4s}{da:>9s}{dp:>9s}  {verdict}")

    # per-dataset detail
    for ds, setup, *_rest, agg in rows:
        print(f"\n--- {ds} ({setup}) detail ---")
        for f in [x for x in FAMS if x in agg]:
            au, ap = agg[f]["auc"], agg[f]["ap"]
            sp = agg[f].get("spectral_params", "?")
            star = " ◀ rational" if f == "aaa_pr" else ""
            print(f"   {LABEL[f]:14s} AUC {au[0]:.4f}±{au[1]:.4f}  AP {ap[0]:.4f}±{ap[1]:.4f}  spec.params {sp}{star}")

    wins = [r for r in rows if r[9] in ("win", "decisive win")]
    print(f"\n{'='*92}")
    print(f"Summary: of {len(rows)} (dataset x setup) cells, rational ranks first by AUC "
          f"in {len(wins)}; decisive (Δ>0.01) in "
          f"{sum(1 for r in rows if r[9]=='decisive win')}.")
    print(f"{'='*92}\n")


if __name__ == "__main__":
    main()
