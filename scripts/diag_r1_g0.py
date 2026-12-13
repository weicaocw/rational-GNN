"""R1-G0: sharpness diagnosis first + pre-registered two-sided prediction table.

Spec sources: internal note §2 A2 (diagnostic gate, criterion frozen 07-11) x internal note §1 R1 row
and §2 (11+GAD full sweep, pre-registered two-sided prediction, drawer negatives turned into
parity-side evidence) x internal note reviews A/C/D (LP degree-12 polynomial-class limit of the
fitted optimal response evaluated on the true spectrum; Spearman rank correlation between the
diagnostic and the (rational - poly) gain).

Instrument = scripts/diag_sharpness.py::diagnose (imported frozen; this script changes none of
its behaviour):
  delta_est (10-90% transition width of the empirical optimal response) + transition-band
  spectral density ratio.
Pre-registered criterion (internal note §2 A2/§5-8, frozen at commit 5d88306; calibration =
minesweeper natural labels + synth delta in {0.06,0.12,0.5}, recorded in the header of
diag_sharpness.py):
  SHARP <=> delta_est <= 0.1*lam_max and density ratio >= 0.5.
Two-sided prediction rule (internal note §1 R1): SHARP -> rational should win; SMOOTH -> parity.
LP degree-12 class limit = companion diagnostic (internal note style): the smooth optimal response
g*(lambda) fitted by diagnose is interpolated onto every true-spectrum eigenvalue, then a
discrete minimax LP in the Chebyshev basis is solved (HiGHS). internal note/96 pre-register no
numeric threshold for it (internal note only states qualitatively "large class limit => win,
approx 0 => parity"), so this script invents none: the SHARP/SMOOTH verdict is driven solely
by the frozen criterion above, and the LP value is reported as-is and fed into the rank
correlation.

Anti cherry-picking: compute first, compare afterwards -- the diagnostic computation reads no
drawer/main-table result; known outcomes enter the artifact only as a post-hoc comparison
column (parity-side evidence, internal note §1 R1 item 1).

Usage:
  ./.venv/bin/python scripts/diag_r1_g0.py --datasets cora        # canary
  ./.venv/bin/python scripts/diag_r1_g0.py                        # full sweep
Artifact: outputs/r1_g0_diagnosis.json (subset runs write outputs/r1_g0_diagnosis_canary.json)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from numpy.polynomial import chebyshev as C
from scipy.optimize import linprog
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from diag_sharpness import diagnose  # noqa: E402  frozen instrument

# ---------------- Pre-registered constants (referenced only; no new criterion) ----------------
DELTA_THRESH = 0.1      # internal note: delta_est <= 0.1*lam_max
DENSITY_THRESH = 0.5    # internal note: density ratio >= 0.5
LP_DEG = 12             # internal note review A: degree-12 (= experiment budget K=12)
LOCAL_N_LIMIT = 15000   # task rule: no cache and n<=15k -> compute now; n>15k without cache -> defer to cluster

REAL11 = ["minesweeper", "tolokers", "roman-empire", "amazon-ratings",
          "questions", "actor", "chameleon-f", "squirrel-f",
          "cora", "citeseer", "pubmed"]
GAD = ["amazon", "yelpchi", "reddit", "weibo", "t-finance"]

#: Known node counts (from loader printouts / papers; used only by the local feasibility gate,
#: never affects diagnostic values)
N_NODES = {
    "minesweeper": 10000, "tolokers": 11758, "roman-empire": 22662,
    "amazon-ratings": 24492, "questions": 48921, "actor": 7600,
    "chameleon-f": 890, "squirrel-f": 2223, "cora": 2708,
    "citeseer": 3327, "pubmed": 19717,
    "amazon": 11944, "yelpchi": 45954, "reddit": 10984, "weibo": 8405,
    "t-finance": 39357,
}

#: post-hoc comparison (enters no computation; internal note §1.3 drawer inventory + main-table
#: convention; exact deltas taken from outputs/anomaly_<ds>.json and the outputs/units aggregate)
KNOWN_PRIOR = {
    "amazon": "drawer parity/negative: dAUC vs best_poly(jacobi)=-0.0010 (internal note §1.3)",
    "reddit": "drawer parity/negative: dAUC vs best rival(jacobi)=-0.0047 (internal note §1.3)",
    "weibo": "drawer negative: dAUC vs best rival(gpr)=-0.0323, +/-0.049 high variance, old run "
             "had no AAA init (internal note §1.3)",
    "minesweeper": "main-table Table 1 parity (units gain +0.0013; drawer anomaly run +0.0007)",
    "tolokers": "main-table Table 1 parity (units gain -0.0001)",
}


def _eig_cache(ds: str) -> Path | None:
    """Path of an already available local spectral cache for this dataset (returned only if it exists)."""
    cands = {
        "amazon": ROOT / "data" / "fraud" / "amazon_eigh.npz",
        "yelpchi": ROOT / "data" / "fraud" / "yelp_eigh.npz",
        "reddit": ROOT / "data" / "gad" / "reddit_eigh.npz",
        "weibo": ROOT / "data" / "gad" / "weibo_eigh.npz",
    }
    p = cands.get(ds, ROOT / "data" / "eigh_cache" / f"{ds}.npz")
    return p if p.exists() else None


def mem_estimate(n: int) -> dict:
    """Memory scale of a float64 dense eigh (matrix n^2*8B; LAPACK peak approx 3x)."""
    gb = n * n * 8 / 1e9
    return {"n": n, "matrix_gb": round(gb, 1), "eigh_peak_gb": round(3 * gb, 1),
            "cache_file_gb": round(gb, 1)}


def feasible_local(ds: str) -> tuple[bool, str]:
    if _eig_cache(ds) is not None:
        return True, "eigh cache hit"
    n = N_NODES[ds]
    if ds == "t-finance":
        return False, "data not downloaded and loader not implemented (internal note A2 item 3)"
    if ds in ("amazon-ratings", "questions"):
        if n > LOCAL_N_LIMIT:
            return False, f"n={n}>15k and no cache (raw data not prefetched either)"
    if n > LOCAL_N_LIMIT:
        return False, f"n={n}>15k and no cache"
    return True, f"n={n}<=15k, computing eigh now"


# ---------------- Loading (mirrors the existing loader conventions; spectrum = full spectrum
# ---------------- of the symmetrically normalized Laplacian) ----------------

def load_for_diag(ds: str):
    """-> (lam, evecs, standardized X as f64, y) as numpy arrays.

    minesweeper/tolokers/amazon/reddit/weibo go through anomaly_filter_task.load_any
    (= the same path used when calibrating the diagnostic instrument);
    cora/citeseer/pubmed/actor/roman-empire go through bench_common.load_dataset
    (data/eigh_cache cache); chameleon-f/squirrel-f go through the data/filtered npz
    (same source as cluster_unit.py kind=matvec), with a separately named new eigh cache to
    avoid clashing with the unfiltered chameleon/squirrel caches.
    """
    if ds in ("minesweeper", "tolokers", "amazon", "reddit", "weibo", "yelpchi"):
        from anomaly_filter_task import load_any
        lam_t, evecs_t, X_t, y_t, _ = load_any(ds if ds != "yelpchi" else "yelp")
        return (lam_t.numpy(), evecs_t.numpy(),
                X_t.numpy().astype(np.float64), y_t.numpy().astype(np.float64))
    if ds in ("cora", "citeseer", "pubmed", "actor", "roman-empire"):
        from bench_common import load_dataset
        d = load_dataset(ds)
        X = d["x"].numpy().astype(np.float64)
        mu, sd = X.mean(0, keepdims=True), X.std(0, keepdims=True) + 1e-8
        X = (X - mu) / sd
        return (d["evals"].numpy(), d["evecs"].numpy(), X,
                d["y"].numpy().astype(np.float64))
    if ds in ("chameleon-f", "squirrel-f"):
        z = np.load(ROOT / "data" / "filtered" / f"{ds.split('-')[0]}_filtered.npz")
        X = np.asarray(z["node_features"], dtype=np.float64)
        y = np.asarray(z["node_labels"], dtype=np.float64)
        n = len(y)
        cache = ROOT / "data" / "eigh_cache" / f"{ds}.npz"
        if cache.exists():
            zz = np.load(cache)
            lam, evecs = zz["evals"], zz["evecs"]
        else:
            ei = np.asarray(z["edges"]).T  # [2, E]
            adj = np.zeros((n, n), dtype=np.float64)
            adj[ei[0], ei[1]] = 1.0
            adj[ei[1], ei[0]] = 1.0
            from aaa_gnn.utils.graph import normalized_laplacian
            lam, evecs = np.linalg.eigh(normalized_laplacian(adj))
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, evals=lam, evecs=evecs)
        mu, sd = X.mean(0, keepdims=True), X.std(0, keepdims=True) + 1e-8
        return lam, evecs, (X - mu) / sd, y
    raise ValueError(ds)


def diagnose_ovr(lam, evecs, X, y, alpha_ratio=1e-3):
    """Mirrors the multi-class convention of diag_sharpness.__main__: one-vs-rest, keep the sharpest class."""
    if y.ndim > 1 or len(np.unique(y)) > 2:
        best = None
        for c in np.unique(y):
            r = diagnose(lam, evecs, X, (y == c).astype(np.float64), alpha_ratio)
            if best is None or r["delta_over_lammax"] < best[1]["delta_over_lammax"]:
                best = (int(c), r)
        res = best[1]
        res["class_onevsrest"] = best[0]
        return res
    return diagnose(lam, evecs, X, y, alpha_ratio)


# ---------------- LP degree-12 class limit (companion diagnostic, internal note style) ----------------

def lp12_class_limit(lam: np.ndarray, curve_lam, curve_g, deg: int = LP_DEG) -> float:
    """Exact discrete minimax error of a degree-deg polynomial against the fitted optimal
    response g*(lambda) (the smooth diagnose curve) interpolated onto the true-spectrum
    eigenvalues (LP, Chebyshev basis; same protocol as discrete_sep_check / paper Appendix B,
    with the point set = the full spectrum of this graph)."""
    yv = np.interp(lam, np.asarray(curve_lam), np.asarray(curve_g))
    lo, hi = float(lam.min()), float(lam.max())
    t = 2.0 * (lam - lo) / max(hi - lo, 1e-12) - 1.0
    V = C.chebvander(t, deg)
    n, m = V.shape
    A = np.block([[V, -np.ones((n, 1))], [-V, -np.ones((n, 1))]])
    b = np.concatenate([yv, -yv])
    cost = np.zeros(m + 1)
    cost[-1] = 1.0
    res = linprog(cost, A_ub=A, b_ub=b,
                  bounds=[(None, None)] * m + [(0, None)], method="highs")
    if not res.success:
        raise RuntimeError(f"LP failed (deg={deg}, n={n}): {res.message}")
    return float(res.x[-1])


# ---------------- Aggregation of existing gains (outputs/units, convention = harvest_v08.cell) ----------------

def gains_from_units() -> dict:
    import statistics

    import harvest_v08 as H
    rows = H.load_units()
    rows_base = [r for r in rows if "lr" not in r["cfg"]]

    def cell(ds, host, resp):
        m, n, _ = H.agg(rows_base, kind="matvec", dataset=ds, host=host, resp=resp)
        if n:
            return m, n
        if ds in ("minesweeper", "tolokers"):
            m, n, _ = H.agg(rows, kind="real", dataset=ds, host=host, resp=resp,
                            budget=13)
            if n:
                return m, n
        if ds == "roman-empire":
            per = {r["cfg"].get("split"): r["metric"] for r in rows
                   if r["cfg"].get("kind") == "roman" and r["cfg"].get("host") == host
                   and r["cfg"].get("resp") == resp and "eps" not in r["cfg"]}
            if per:
                return statistics.mean(per.values()), len(per)
        return None, 0

    out = {}
    for ds in REAL11:
        polys = {}
        for host in ("GPR-GNN", "BernNet", "ChebNet"):
            m, n = cell(ds, host, "native")
            if m is not None:
                polys[host] = {"mean": round(m, 4), "n": n}
        m_rat, n_rat = cell(ds, "GPR-GNN", "rational")
        if not polys or m_rat is None:
            out[ds] = {"gain": None, "note": "missing cell in the units artifact"}
            continue
        best_host = max(polys, key=lambda h: polys[h]["mean"])
        out[ds] = {
            "rational": round(m_rat, 4), "rational_n": n_rat,
            "best_poly": polys[best_host]["mean"], "best_poly_host": best_host,
            "per_host": polys,
            "gain": round(m_rat - polys[best_host]["mean"], 4),
            "metric": "AUC" if ds in ("minesweeper", "tolokers", "questions")
                      else "ACC",
        }
    return out


# ---------------- Main flow ----------------

def run_dataset(ds: str) -> dict:
    group = "real11" if ds in REAL11 else "gad"
    ok, why = feasible_local(ds)
    base = {"dataset": ds, "group": group, "n": N_NODES[ds]}
    if not ok:
        return {**base, "status": "pending_cluster", "reason": why,
                "mem_estimate": mem_estimate(N_NODES[ds])}
    t0 = time.time()
    lam, evecs, X, y = load_for_diag(ds)
    res = diagnose_ovr(lam, evecs, X, y)
    curve = res.pop("curve")
    finite = np.isfinite(res["delta_est"])
    lp_raw = lp12_class_limit(lam, curve["lambda"], curve["g"])
    rng = float(res["gain_range"])
    lp_rel = lp_raw / rng if rng > 1e-12 else 0.0
    rec = {
        **base, "status": "done", "seconds": round(time.time() - t0, 1),
        "delta_est": float(res["delta_est"]) if finite else None,
        "delta_over_lammax": float(res["delta_over_lammax"]) if finite else None,
        "no_dominant_transition": not finite,
        "lambda_star": res["lambda_star"], "lam_max": res["lam_max"],
        "transition_density_ratio": res["transition_density_ratio"],
        "gain_range": rng,
        "lp12_class_limit_raw": lp_raw,
        "lp12_class_limit_rel": lp_rel,
        "verdict": res["verdict"],
        "prediction": ("rational_should_win" if res["verdict"] == "SHARP"
                       else "parity"),
        "curve": curve,
    }
    if "class_onevsrest" in res:
        rec["class_onevsrest"] = res["class_onevsrest"]
    if ds in KNOWN_PRIOR:
        rec["post_hoc_prior_outcome"] = KNOWN_PRIOR[ds]
    # Canary discipline: cross-check against the instrument's previously saved artifact (if any)
    old = ROOT / "outputs" / f"diag_{ds}.json"
    if old.exists():
        try:
            od = json.load(open(old))
            dd = (abs(od["delta_est"] - res["delta_est"])
                  if np.isfinite(od["delta_est"]) and finite else 0.0)
            rec["regression_vs_saved"] = {
                "delta_abs_diff": float(dd),
                "density_abs_diff": float(abs(od["transition_density_ratio"]
                                              - res["transition_density_ratio"])),
                "verdict_match": od["verdict"] == res["verdict"],
            }
        except Exception as e:  # record faithfully when the old file holds non-strict JSON (e.g. Infinity)
            rec["regression_vs_saved"] = {"error": str(e)}
    # Positive-control anchors: also compute the LP class limit on minesweeper's synth curves
    # (existing calibration artifacts)
    if ds == "minesweeper":
        anchors = {}
        for dv in ("0.06", "0.12", "0.5"):
            p = ROOT / "outputs" / f"diag_minesweeper_synth{dv}.json"
            if p.exists():
                sd = json.load(open(p))
                a_raw = lp12_class_limit(lam, sd["curve"]["lambda"], sd["curve"]["g"])
                a_rng = float(sd["gain_range"])
                anchors[f"synth{dv}"] = {
                    "verdict_saved": sd["verdict"],
                    "delta_over_lammax": sd["delta_over_lammax"],
                    "lp12_raw": a_raw,
                    "lp12_rel": a_raw / a_rng if a_rng > 1e-12 else 0.0,
                }
        rec["calibration_anchors"] = anchors
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="*", default=None,
                    help="subset (canary); default = full REAL11+GAD sweep")
    args = ap.parse_args()
    todo = args.datasets or (REAL11 + GAD)
    canary = args.datasets is not None

    results = {}
    for ds in todo:
        print(f"== {ds} ==", flush=True)
        results[ds] = run_dataset(ds)
        r = results[ds]
        if r["status"] == "done":
            d = r["delta_over_lammax"]
            print(f"  δ/λmax={'inf' if d is None else f'{d:.3f}'} "
                  f"density={r['transition_density_ratio']:.2f} "
                  f"LP12(rel)={r['lp12_class_limit_rel']:.4f} "
                  f"-> {r['verdict']} / prediction: {r['prediction']}", flush=True)
        else:
            print(f"  pending cluster: {r['reason']} mem~{r['mem_estimate']['eigh_peak_gb']}GB",
                  flush=True)

    # Rank correlation (internal note Top5 / review C): diagnostic vs existing (rational - best_poly) gain
    gains = gains_from_units()
    scatter, xs_lp, xs_sharp, ys = [], [], [], []
    for ds in REAL11:
        g = gains.get(ds, {}).get("gain")
        r = results.get(ds)
        if g is None or r is None or r["status"] != "done":
            continue
        d = r["delta_over_lammax"]
        sharpness = -(d if d is not None else 10.0)  # larger = sharper (smaller delta); no transition = extremely blunt
        scatter.append({"dataset": ds, "lp12_rel": r["lp12_class_limit_rel"],
                        "neg_delta_over_lammax": sharpness,
                        "density_ratio": r["transition_density_ratio"],
                        "gain": g, "metric": gains[ds]["metric"]})
        xs_lp.append(r["lp12_class_limit_rel"])
        xs_sharp.append(sharpness)
        ys.append(g)
    rank = {"n_points": len(ys), "gains_all11": gains, "scatter": scatter}
    if len(ys) >= 3:
        rho1, p1 = spearmanr(xs_lp, ys)
        rho2, p2 = spearmanr(xs_sharp, ys)
        rank["spearman_lp12_rel_vs_gain"] = {"rho": float(rho1), "p": float(p1)}
        rank["spearman_neg_delta_vs_gain"] = {"rho": float(rho2), "p": float(p2)}

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip()
    inst = ROOT / "scripts" / "diag_sharpness.py"
    payload = {
        "meta": {
            "task": "R1-G0 sharpness diagnosis first + pre-registered two-sided prediction table",
            "spec": "internal note §2 A2 (diagnostic gate) + internal note §1 R1 row/§2 + internal note A/C/D-style LP class limit",
            "preregistered_criterion":
                "SHARP <=> delta_est <= 0.1*lam_max and transition_density_ratio >= 0.5"
                " (internal note, frozen 07-11 at commit 5d88306; calibration = minesweeper+synth,"
                " see the header of scripts/diag_sharpness.py)",
            "prediction_rule": "SHARP -> rational_should_win; SMOOTH -> parity"
                               " (internal note §1 R1 two-sided prediction)",
            "lp12_note":
                "LP degree-12 class limit = companion diagnostic (internal note style: solve the"
                " Chebyshev-basis minimax LP for the fitted optimal response on the true"
                " spectrum). internal note/96 pre-register no numeric threshold for it, so it does not"
                " drive the SHARP/SMOOTH verdict; it is only reported and fed into the rank"
                " correlation.",
            "anti_cherry_picking":
                "the diagnostic computation reads no drawer/main-table result;"
                " post_hoc_prior_outcome is a post-computation comparison column.",
            "git_commit": commit,
            "instrument_md5": hashlib.md5(inst.read_bytes()).hexdigest(),
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "canary_subset": todo if canary else None,
        },
        "datasets": results,
        "pending_cluster": [
            {"dataset": ds, **results[ds]["mem_estimate"],
             "reason": results[ds]["reason"]}
            for ds in todo if results[ds]["status"] == "pending_cluster"
        ] + ([{
            "dataset": "yelpchi-hetero(net_rur/net_rtr/net_rsr)",
            **mem_estimate(N_NODES["yelpchi"]),
            "reason": "internal note A2-G0: the 3 hetero relations each need their own full-spectrum"
                      " eigh (x3 jobs; disk budget ~50GB+, check the scratch quota before"
                      " submitting)",
        }] if (not canary or "yelpchi" in todo) else []),
        "rank_correlation": rank,
    }
    out = ROOT / "outputs" / ("r1_g0_diagnosis_canary.json" if canary
                              else "r1_g0_diagnosis.json")
    json.dump(payload, open(out, "w"), indent=1, ensure_ascii=False)
    print(f"\nartifact -> {out}")

    # Compact table
    print("\ndataset                 n  d/lmax   dens  LP12(rel)  verdict  prediction")
    for ds in todo:
        r = results[ds]
        if r["status"] != "done":
            print(f"{ds:<18} {r['n']:>6}  -- pending cluster ({r['reason']})")
            continue
        d = r["delta_over_lammax"]
        print(f"{ds:<18} {r['n']:>6}  {('inf' if d is None else f'{d:.3f}'):>6}  "
              f"{r['transition_density_ratio']:>5.2f}  {r['lp12_class_limit_rel']:>8.4f}  "
              f"{r['verdict']:<6}  {r['prediction']}")
    if "spearman_lp12_rel_vs_gain" in rank:
        s1, s2 = rank["spearman_lp12_rel_vs_gain"], rank["spearman_neg_delta_vs_gain"]
        print(f"\nSpearman(LP12_rel, gain): rho={s1['rho']:.3f} p={s1['p']:.3f} "
              f"| Spearman(−δ/λmax, gain): rho={s2['rho']:.3f} p={s2['p']:.3f} "
              f"(n={rank['n_points']})")


if __name__ == "__main__":
    main()
