#!/usr/bin/env python
"""GAD duel unit executor -- one unit = one (dataset, pipeline, seed); on that
split it trains **every duel arm once** and writes a single JSON artifact.

**Why a separate script (instead of touching the frozen anomaly_filter_task.py)**:
the frozen script's main() hard-codes seeds[0..4], has no --split/--seed/--unit-json,
and its rational arm takes no AAA-init argument (identified as the root cause of
the net score loss in the earlier shelved pilot runs). This script **reuses** every
entity of the frozen artifact (FILTERS/BankClf/train_eval/auc_score/ap_score/
stratified_split/beta_bank_responses/constants EPS/LAM_MAX) and adds only the three
things the frozen script lacks: (1) a cluster GAD loader (spectral caches of the
**relation graphs** such as net_rur, line-by-line identical to the diagnostic
diag_g0_cluster.py, not the homo graph); (2) AAA initialization for the rational
arm (+ a randomly initialized attribution arm); (3) unit-level (dataset,pipeline,
seed) granularity + JSON persistence. The training loop train_model is a
line-by-line mirror of the frozen train_eval (only difference = the model is
constructed outside so an init can be injected).

Duel arms (duel spec; the lesson from the shelved pilots: "a single filter under a
small budget is what exposes the rational filter's sharpness advantage"):
  single (**main event**, linear head, 13 spectral params, K=3):
      rational_aaa (rational + AAA init; enters the confirmatory gate)
      rational_rand (rational + random poles, the attribution arm for AAA-init,
          **not gated**; = the old shelved setting)
      cheb / bernnet / gpr / jacobi (named polynomials, 1+4K=13 params each)
  bank5 (faithful BWGNN variant, MLP head, 25 spectral params, K=1): the above +
      beta (BWGNN's fixed Beta wavelets, 0 spectral params = external anchor)

AAA-init (same recipe as scripts/night_ablations.py::run("init") and plugin_sharp_cell):
  proto = fit_target(exp(-((lam-lam*)^2)/(2 sigma^2)), lam_max=2, eps=0.05, max_pairs=K);
  lam* = lambda_star from the frozen diagnostics (a structural scalar, locked by a
  pre-registered commit, baked into cfg via the manifest; unit runs do not depend
  on the diagnostics JSON). Placing poles near the sharp transition at lam* is the
  canonical way a rational approximant fits sharp spectral features.
  When an init is given, PoleResidueFilter's num_pairs is ignored and the structure
  comes from AAA (param count <= 13, reported truthfully).
  Leakage defense: lam* is a globally frozen structural scalar, one value shared by
  all seeds/splits, used only as a warm start; the rational_rand arm verifies the
  win is not "handed over by the initialization" (if random init also wins, the
  leakage concern is falsified).

Data-loading conventions (mirror diag_g0_cluster.py; X standardized (X-mu)/(sigma+1e-8)):
  amazon (**local canary**) -> frozen load_any('amazon') (homo graph,
      data/fraud/amazon_eigh.npz);
  yelpchi_rur/yelpchi_rtr -> X/y from features/label of $SCRATCH/aaa_gnn_data/YelpChi.mat,
      spectra from $SCRATCH/aaa_gnn_eigcache/<name>.npz (net_rur/net_rtr relation
      graphs; the .done marker must be present);
  tfinance -> x/y embedded in $SCRATCH/aaa_gnn_data/tfinance_edges.npz, spectra from
      the same <name>.npz.

Usage:
  # canary (local machine, direct-arg mode):
  ./.venv/bin/python scripts/anomaly_duel_unit.py --dataset amazon --pipeline single --seed 0 \
        --outdir outputs/units_duel --steps 400
  # cluster array (manifest mode, SLURM_ARRAY_TASK_ID -> --line):
  python scripts/anomaly_duel_unit.py --manifest manifest_duel_gad.jsonl --line 0 --outdir outputs/units_duel
Artifact: outputs/units_duel/<manifest_stem or direct>_u<line/tag>.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

# --- Reuse the frozen artifact wholesale (this script changes none of its behavior) ---
from anomaly_filter_task import (  # noqa: E402
    EPS, LAM_MAX, BankClf, auc_score, ap_score, load_any, stratified_split,
)

# Tiers of the two pipelines: single filter (K=3 -> 13 params) and bank5 (K=1 x 5 bands = 25 params + MLP).
PIPELINES = {
    "single": {"K": 3, "bank": 1, "head": "linear", "hidden": 16,
               "arms": ["rational_aaa", "rational_rand", "cheb", "bernnet",
                        "gpr", "jacobi"]},
    "bank5": {"K": 1, "bank": 5, "head": "mlp", "hidden": 16,
              "arms": ["rational_aaa", "rational_rand", "cheb", "bernnet",
                       "gpr", "jacobi", "beta"]},
}
ARM_FNAME = {"rational_aaa": "aaa_pr", "rational_rand": "aaa_pr", "cheb": "cheb",
             "bernnet": "bernnet", "gpr": "gpr", "jacobi": "jacobi", "beta": "beta"}


def _scratch_dirs() -> tuple[Path, Path]:
    scratch = Path(os.environ.get("SCRATCH", ROOT / "data" / "_scratch_stub"))
    return scratch / "aaa_gnn_data", scratch / "aaa_gnn_eigcache"


def load_xy_cluster(name: str, data_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Mirror of diag_g0_cluster.load_xy: yelpchi* reads YelpChi.mat; tfinance reads the edges npz."""
    import scipy.io
    import scipy.sparse as sp
    if name.startswith("yelpchi"):
        m = scipy.io.loadmat(str(data_dir / "YelpChi.mat"))
        X = m["features"]
        X = np.asarray(X.todense() if sp.issparse(X) else X, dtype=np.float64)
        y = np.asarray(m["label"]).ravel().astype(np.float64)
    else:
        z = np.load(data_dir / f"{name}_edges.npz")
        X = np.asarray(z["x"], dtype=np.float64)
        y = np.asarray(z["y"]).ravel().astype(np.float64)
    mu, sd = X.mean(0, keepdims=True), X.std(0, keepdims=True) + 1e-8
    return (X - mu) / sd, y


def load_duel(name: str, data_dir: Path, eig_dir: Path):
    """-> (lam, evecs, X, y, get_split) as torch tensors. amazon uses the frozen
    load_any; the others use the cluster spectral cache."""
    import torch
    if name == "amazon":                       # local canary: frozen path (homo graph, cache present)
        return load_any(name)
    done = eig_dir / f"{name}.done"
    if not done.exists():
        raise FileNotFoundError(f"[{name}] spectral cache has no .done marker ({done}); refusing to run on a half-built cache")
    spec = np.load(eig_dir / f"{name}.npz")
    lam = np.asarray(spec["evals"], dtype=np.float64)
    evecs = np.asarray(spec["evecs"], dtype=np.float64)
    X, y = load_xy_cluster(name, data_dir)
    assert len(y) == len(lam) == evecs.shape[0] == X.shape[0], \
        f"dimension mismatch y={len(y)} lam={len(lam)} U={evecs.shape} X={X.shape}"
    y_np = y.copy()
    idx_all = np.arange(len(y))                # yelpchi/tfinance are fully labeled (lab_start=0)
    return (torch.as_tensor(lam, dtype=torch.float64),
            torch.as_tensor(evecs, dtype=torch.float64),
            torch.as_tensor(X, dtype=torch.float64),
            torch.as_tensor(y, dtype=torch.float64),
            (lambda seed: stratified_split(y_np, idx_all, seed)))


def build_aaa_init(lam_star: float, max_pairs: int, sigma: float = 0.2):
    """Warm-start prototype: Gaussian band centered at lam* (same recipe as the night_ablations init mode)."""
    from aaa_gnn.init.aaa_init import fit_target
    return fit_target(lambda l: np.exp(-((l - lam_star) ** 2) / (2.0 * sigma ** 2)),
                      lam_max=LAM_MAX, eps=EPS, max_pairs=max_pairs)


def _apply_aaa_pairs(filt, init, K: int) -> None:
    """**Overwrite** the first min(num_pairs, K) pole/residue pairs of the AAA
    prototype into the leaf parameters of a frozen-structure filter with
    num_pairs=K, num_real=0 (remaining pairs keep their random init; real poles
    are always discarded).

    Why overwrite instead of PoleResidueFilter(init=...): the latter's parameter
    count follows the AAA fit structure (possibly 3 pairs + 1 real = 15 params),
    which would break the **equal-budget** fairness of the duel against the
    13-param polynomial rivals (symmetric budgets). Overwriting guarantees
    rational_aaa is parameter-for-parameter isomorphic to the frozen
    FILTERS['aaa_pr'](K) (K=3 -> 13, K=1 -> 5) while the warm-start values still
    come from AAA -- budget alignment takes priority over init fidelity (the
    discarded real poles are AAA's far-field correction, not the main band feature).
    """
    import torch
    k = min(int(init.num_pairs), K)
    with torch.no_grad():
        filt.c0.copy_(torch.as_tensor(float(init.c0), dtype=filt.c0.dtype))
        if k > 0:
            filt.a[:k] = torch.as_tensor(init.a[:k], dtype=filt.a.dtype)
            filt.b[:k] = torch.as_tensor(init.b[:k], dtype=filt.b.dtype)
            filt.rho_re[:k] = torch.as_tensor(init.rho_re[:k], dtype=filt.rho_re.dtype)
            filt.rho_im[:k] = torch.as_tensor(init.rho_im[:k], dtype=filt.rho_im.dtype)


def build_model(arm: str, K: int, bank: int, head: str, hidden: int, d: int,
                lam, aaa_init):
    """Build the model for one arm (reuses the frozen BankClf; the rational+AAA arm
    overwrites the pole leaves of each band's filter)."""
    model = BankClf(ARM_FNAME[arm], K, bank, d, hidden, head, lam)
    if arm == "rational_aaa":
        for filt in model.filts:              # every band gets the same AAA prototype (they differentiate during training)
            _apply_aaa_pairs(filt, aaa_init, K)
    return model


def train_model(model, lam, evecs, xh, y, tr, va, te, steps, lr=1e-2):
    """Line-by-line mirror of the frozen anomaly_filter_task.train_eval (only
    difference: the model is constructed outside so an init can be injected)."""
    import torch
    from torch import nn
    pos_w = torch.tensor([(y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1)], dtype=torch.float64)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    best_va, best_te = -1.0, (float("nan"), float("nan"))
    yt_va, yt_te = y[va].numpy(), y[te].numpy()
    ev_every = max(steps // 25, 5)
    unstable = False
    for step in range(steps + 1):
        model.train(); opt.zero_grad()
        loss = lossf(model(lam, evecs, xh)[tr], y[tr])
        if not torch.isfinite(loss):
            unstable = True
            break
        loss.backward(); opt.step()
        if step % ev_every == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                s = model(lam, evecs, xh).numpy()
            va_auc = auc_score(yt_va, s[va])
            if va_auc > best_va:
                best_va = va_auc
                best_te = (auc_score(yt_te, s[te]), ap_score(yt_te, s[te]))
    return best_te, model.spectral_params(), unstable


def run_unit(cfg: dict) -> dict:
    """cfg: {dataset, pipeline, seed[, lam_star, steps]} -> result record over all arms."""
    import torch
    from aaa_gnn.utils.seed import set_seed
    ds, pipe, seed = cfg["dataset"], cfg["pipeline"], int(cfg["seed"])
    spec = PIPELINES[pipe]
    steps = int(cfg.get("steps", 400))
    data_dir, eig_dir = _scratch_dirs()

    t0 = time.time()
    lam, evecs, X, y, get_split = load_duel(ds, data_dir, eig_dir)
    xh = evecs.transpose(0, 1) @ X             # hoisted once out of the arm loop (amortizes the O(n^2 d) cost)
    d = X.shape[1]
    load_s = time.time() - t0

    # AAA prototype: lam* prefers cfg (the frozen diagnostic value baked in via the
    # manifest), otherwise falls back to the spectrum midpoint.
    lam_star = float(cfg.get("lam_star", LAM_MAX / 2.0))
    aaa_init = build_aaa_init(lam_star, max_pairs=spec["K"])

    set_seed(seed)
    tr, va, te = get_split(seed)               # one 40/20/40 stratified split per seed (frozen convention)
    arms = {}
    for arm in spec["arms"]:
        set_seed(1000 + seed)                  # arms within a seed share the init RNG (frozen convention)
        try:
            model = build_model(arm, spec["K"], spec["bank"], spec["head"],
                                spec["hidden"], d, lam, aaa_init)
            (auc, apv), sp_n, bad = train_model(
                model, lam, evecs, xh, y, tr, va, te, steps)
            arms[arm] = {"auc": auc, "ap": apv, "spectral_params": int(sp_n),
                         "unstable": bool(bad)}
        except Exception:
            arms[arm] = {"auc": float("nan"), "ap": float("nan"),
                         "error": traceback.format_exc()[-800:]}

    rivals = [a for a in spec["arms"] if a not in ("rational_aaa", "rational_rand")]
    r_auc = arms.get("rational_aaa", {}).get("auc", float("nan"))
    r_ap = arms.get("rational_aaa", {}).get("ap", float("nan"))
    valid_auc = [(arms[a]["auc"], a) for a in rivals
                 if isinstance(arms[a].get("auc"), float) and math.isfinite(arms[a]["auc"])]
    valid_ap = [(arms[a]["ap"], a) for a in rivals
                if isinstance(arms[a].get("ap"), float) and math.isfinite(arms[a]["ap"])]
    best_auc = max(valid_auc) if valid_auc else (float("nan"), None)
    best_ap = max(valid_ap) if valid_ap else (float("nan"), None)
    return {
        "dataset": ds, "pipeline": pipe, "seed": seed, "steps": steps,
        "n": int(len(y)), "d": int(d), "pos_rate": float(y.numpy().mean()),
        "lam_star": lam_star, "load_seconds": round(load_s, 1),
        "split_sizes": {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te))},
        "arms": arms,
        # convenience fields (the real criterion is the per-seed pairing in
        # duel_stats.py; this is only a single-seed snapshot)
        "delta_auc_vs_best_rival": (r_auc - best_auc[0]) if best_auc[1] else None,
        "best_auc_rival": best_auc[1],
        "delta_ap_vs_best_rival": (r_ap - best_ap[0]) if best_ap[1] else None,
        "best_ap_rival": best_ap[1],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", help="jsonl; when given, read line --line as the cfg")
    ap.add_argument("--line", type=int, default=0)
    ap.add_argument("--dataset")
    ap.add_argument("--pipeline", choices=list(PIPELINES))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--lam-star", type=float, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--outdir", default="outputs/units_duel")
    args = ap.parse_args()

    if args.manifest:
        cfg = json.loads(open(ROOT / args.manifest).readlines()[args.line])
        stem, tag = Path(args.manifest).stem, f"u{args.line}"
    else:
        if not (args.dataset and args.pipeline and args.seed is not None):
            ap.error("non-manifest mode requires --dataset --pipeline --seed")
        cfg = {"dataset": args.dataset, "pipeline": args.pipeline, "seed": args.seed}
        if args.lam_star is not None:
            cfg["lam_star"] = args.lam_star
        stem = f"direct_{args.dataset}_{args.pipeline}"
        tag = f"s{args.seed}"
    if args.steps is not None:
        cfg["steps"] = args.steps

    out = ROOT / args.outdir
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rec = {"line": args.line, "manifest": stem, "cfg": cfg, "kind": "duel"}
    try:
        import scipy
        import torch
        rec["env"] = {"torch": torch.__version__, "scipy": scipy.__version__,
                      "host": platform.node()}
        rec["result"] = run_unit(cfg)
        rec["status"] = "ok"
    except Exception:
        rec["status"] = "error"
        rec["error"] = traceback.format_exc()[-1500:]
    rec["seconds"] = round(time.time() - t0, 1)
    fn = out / f"{stem}_{tag}.json"
    json.dump(rec, open(fn, "w"), ensure_ascii=False, indent=1)
    print(f"[duel {stem} {tag}] {rec['status']} {rec['seconds']}s → {fn}", flush=True)
    if rec["status"] == "ok":
        r = rec["result"]
        for a, v in r["arms"].items():
            au = v.get("auc"); apv = v.get("ap")
            line = (f"  {a:14s} AUC={au:.4f} AP={apv:.4f} spectral_params={v.get('spectral_params','?')}"
                    if isinstance(au, float) and math.isfinite(au) else f"  {a:14s} FAILED")
            print(line, flush=True)
        print(f"  ΔAUC(rational_aaa − best rival {r['best_auc_rival']}) = "
              f"{r['delta_auc_vs_best_rival']}", flush=True)
    else:
        print(rec["error"][-400:], flush=True)


if __name__ == "__main__":
    main()
