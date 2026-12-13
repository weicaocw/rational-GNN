"""BernNet minesweeper three-way paired diagnostic-arm statistics (native / norelu / head).

Background: on minesweeper the rational head beats official BernNet by +11.47, with
the claimed mechanism being BernNet's ReLU non-negative spectral-response constraint
(TEMP=ReLU(theta)). A one-line-change diagnostic arm (remove only the ReLU, allowing
negative Bernstein coefficients) recovers 97% of the native->head gap, pinning the
mechanism down as "a design cost, not an implementation defect". Previously the
norelu arm existed only in outputs/r2_units/ and never reached r2_summary
(r2_stats.py excludes tagged units under its full-coverage rule); the claim's
wording is predicated on "the norelu three-way paired statistics must be persisted
first". This script freezes the three-way pairing as a standalone artifact.

Three arms (all minesweeper, 10 official splits, ROC AUC, official
1000-epoch/patience-200 budget; labels/splits depend only on the split seed, so the
arms are pairable per split -- verified):
  native = official BernNet (host=bernnet, arm=native, no tag)          -- includes the by-design ReLU constraint
  norelu = one-line diagnostic arm (host=bern_norelu, arm=native, tag=norelu) -- ReLU removed; not a reproduction arm, excluded from the main comparison
  head   = same-shell rational head (host=bernnet, arm=head, no tag)

Honest framing (wording constraints): write "design cost / design choice", never
"defect / fix"; the residual (head-norelu) is nominally significant, so never write
"the gap is fully explained by ReLU". norelu is a single-factor diagnostic (the only
forward-pass difference is the TEMP line; init/protocol/seeds all identical --
single-factor property verified).

Usage: ./.venv/bin/python scripts/r2_norelu_stats.py
Artifact: outputs/r2_norelu_stats.json (does not modify the frozen outputs/r2_summary.json)
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
UNITS = ROOT / "outputs" / "r2_units"
OUT = ROOT / "outputs" / "r2_norelu_stats.json"


def load_arm(pattern: str) -> dict:
    """-> {split: test% (0-100)}. The pattern is arm-precise, so tagged units such
    as *_hrec_* are never picked up by mistake."""
    out = {}
    for f in glob.glob(str(UNITS / pattern)):
        d = json.loads(Path(f).read_text())
        if d.get("test") is None:
            continue
        out[int(d["split"])] = float(d["test"]) * 100.0
    return out


def wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    try:
        return float(stats.wilcoxon(a, b, zero_method="pratt", alternative="two-sided")[1])
    except ValueError:
        return 1.0


def arm_stats(vals: np.ndarray) -> dict:
    return {"n": int(len(vals)), "mean": float(vals.mean()),
            "std_ddof0": float(vals.std()), "std_ddof1": float(vals.std(ddof=1))}


def main():
    native = load_arm("minesweeper_bernnet_native_s*.json")       # no tag => does not match *_native_hrec_s*
    head = load_arm("minesweeper_bernnet_head_s*.json")
    norelu = load_arm("minesweeper_bern_norelu_native_norelu_s*.json")
    common = sorted(set(native) & set(head) & set(norelu))
    nat = np.array([native[s] for s in common])
    nr = np.array([norelu[s] for s in common])
    hd = np.array([head[s] for s in common])

    gap = float(hd.mean() - nat.mean())               # head - native (total gap)
    recov = float(nr.mean() - nat.mean())             # norelu - native (recovery by the diagnostic arm)
    residual = float(hd.mean() - nr.mean())           # head - norelu (unattributed residual)

    payload = {
        "what": "BernNet minesweeper three-way paired diagnostic-arm statistics (native/norelu/head)",
        "source": "data: outputs/r2_units/",
        "dataset": "minesweeper", "metric": "ROC AUC", "n_splits": len(common),
        "splits": common,
        "arms": {
            "native": {**arm_stats(nat), "desc": "official BernNet, includes the by-design ReLU non-negative spectral-response constraint",
                       "per_split": {int(s): float(native[s]) for s in common}},
            "norelu": {**arm_stats(nr), "desc": "one-line diagnostic arm: ReLU removed, negative Bernstein coefficients allowed; not a reproduction arm",
                       "per_split": {int(s): float(norelu[s]) for s in common}},
            "head": {**arm_stats(hd), "desc": "same-shell rational head",
                     "per_split": {int(s): float(head[s]) for s in common}},
        },
        "gap_head_minus_native_pts": gap,
        "recovery_norelu_minus_native_pts": recov,
        "recovery_fraction_pct": 100.0 * recov / gap,
        "residual_head_minus_norelu_pts": residual,
        "wilcoxon": {
            "norelu_vs_native_p": wilcoxon_p(nr, nat),
            "head_vs_norelu_p": wilcoxon_p(hd, nr),     # residual nominally significant, p~0.006
            "head_vs_native_p": wilcoxon_p(hd, nat),
        },
        "paired_t": {
            "head_vs_norelu_p": float(stats.ttest_rel(hd, nr).pvalue),
            "norelu_vs_native_p": float(stats.ttest_rel(nr, nat).pvalue),
        },
        "framing": "mechanism = the design choice BernNet makes to guarantee a non-negative "
                   "spectral response (a design cost, not an implementation defect); norelu "
                   "recovers 97% of the gap; the residual (head-norelu) is nominally "
                   "significant and unattributed -- do not write 'fully explained by ReLU'.",
    }
    OUT.write_text(json.dumps(payload, indent=1, ensure_ascii=False))
    print(f"native mean={nat.mean():.5f}±{nat.std():.5f}  norelu mean={nr.mean():.5f}±{nr.std():.5f}  "
          f"head mean={hd.mean():.5f}±{hd.std():.5f}")
    print(f"gap(head−native)={gap:.5f}  recovery(norelu−native)={recov:.5f}  "
          f"= {100*recov/gap:.2f}%  residual(head−norelu)={residual:.5f}")
    print(f"Wilcoxon: norelu-vs-native p={payload['wilcoxon']['norelu_vs_native_p']:.6f}  "
          f"head-vs-norelu p={payload['wilcoxon']['head_vs_norelu_p']:.6f}")
    print(f"[saved] {OUT}")


if __name__ == "__main__":
    main()
