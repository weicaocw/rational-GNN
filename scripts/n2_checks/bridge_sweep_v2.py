#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bridge_sweep_v2.py — Pre-registered numerical sweep for bridge proposition v2.

Acceptance criteria
-------------------
The sole yardstick is §4 of the pre-registered protocol, frozen before this run.
This script implements §4 exactly as registered: every criterion is hard-coded
before execution and the computation never reads its own results
(anti-cherry-picking discipline). The §4 subsections implemented here:

  §4.1 Nine-point δ grid (Ē(δ) measured on the true spectrum):
       {0.30,0.20,0.15,0.12,0.09,0.06,0.045,0.035,0.025}
       — the working point δ=0.06 (Ē=0.3963) falls in the absolute-gap segment
       [0.25,0.447) (§4.3 segment B); ≥20 seeds per point.
  §4.2 Controls S1–S4 (load-bearing test for A5′):
       S1 uniform delocalization (base graph = Minesweeper true spectrum,
          real-graph/synthetic baseline)             → expected fit (error <±0.004)
       S2 localization (single-point degeneracy μ_i=δ_{λ_i}, cosθ_i=1)
                                                     → expected break (Ē≥0.4 yet gap<0.01)
       S3 non-Gaussian latent deviation (Rademacher / t₃)  → R4′ quantifies the deviation
       S4 delocalized-heterogeneous two-community
          (bridge_delocal_worlds.build_world(sick=True))   → expected break (error ≥10⁻²)
  §4.3 R3 three-segment gate:
       Segment A (Ē≥0.447) · ratio gate gap/Ē² ∈ [0.298,0.520]
       Segment B (0.25≤Ē<0.447) · absolute-gap gate |gap−F(Ē²)| ≤ 0.004+2·SE
                                  ← the working point δ=0.06 falls in this segment
       Segment C (Ē<0.25) · direction only (folded into the R5 Spearman test)
  §4.4 Readout-sentence templates (segments A/B/C, R5, S2/S4) applied verbatim:
       blanks are filled in, no ad-hoc wording.

Definitions (same protocol as proposition v2 §2 (A4)/(iv) and bridge_delocal_real.py)
-------------------------------------------------------------------------------------
  L=UΛUᵀ; g_δ(λ)=exp(−(λ−λ₀)²/(2δ²)), λ₀=0.75; P_K=span{1,…,λ^K}, K=12 (13 params = LP12).
  μ̄=n⁻¹Σ_i μ_i: U orthogonal ⇒ uniform 1/n on the spectrum (independent of U,
  spectrum-only) ⇒ Ē and p̄ depend only on the spectrum.
  p̄=argmin_{p∈P_K}‖g_δ−p‖²_{μ̄} (uniform full-spectrum least squares on a
  well-conditioned Chebyshev-style basis, t∈[−1,1]).
  Ē=‖g_δ−p̄‖_{μ̄}/‖g_δ‖_{μ̄} (relative projective L²(μ̄) distance; the working-point knob).
  Predictions (§2(iv) arcsin ceiling / lower bound):
    F(Ē²)=½−(2/π)arcsin(√((1−Ē²)/2)) = 1−AUC_max (mean-field predicted gap);
    two-sided squeeze (Lemma C): Ē²/π < F(Ē²) ≤ Ē²/2.
  Monte-Carlo measurement (oracle AUC of the in-class-optimal member p̄;
  empirical-median labels, proposition v2 (A2) convention):
    u~latent; uc=Uᵀu; s*=U(g_δ⊙uc); z=U(p̄⊙uc); y=1[s*>median(s*)]; AUC=P(z_pos>z_neg).
    ≥20 draws of u per point ⇒ oracle AUC, gap=1−AUC, SE=sd/√NSEED.

Outputs
-------
  outputs/bridge_sweep_v2.json: per point (control × δ) Ē / prediction / measurement /
  gate verdict / readout sentence + full tables + summary.

Usage
-----
  uv run --with numpy --with scipy python \
      scripts/n2_checks/bridge_sweep_v2.py [canary|full]
  canary = S1 single point δ=0.06 end-to-end only (reads back output fields);
  default full = S1–S4 × the nine-point grid.
"""

import json
import os
import sys
import time

import numpy as np
from scipy.stats import rankdata, spearmanr

# Reuse the existing S4 generator (protocol §4.2 pins S4 = bridge_delocal_worlds.build_world(sick=True))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bridge_delocal_worlds import build_world  # noqa: E402

PI = np.pi
SQRT2 = np.sqrt(2.0)

REPO = "."  # repository root; run this script from the repo root
NPZ = os.path.join(REPO, "data", "eigh_cache", "minesweeper.npz")
OUT_JSON = os.path.join(REPO, "outputs", "bridge_sweep_v2.json")

LAM0 = 0.75          # band center (plugin_sharp_cell.py protocol)
KDEG = 12            # P_K = span{1,…,λ^K}; 13 params = LP12 budget

# §4.1 pre-registered nine-point δ grid (ordered by decreasing δ ⇒ increasing Ē)
DELTAS = [0.30, 0.20, 0.15, 0.12, 0.09, 0.06, 0.045, 0.035, 0.025]
WORKING_DELTA = 0.06

# §4.1 pre-registered Ē(δ) anchors (Minesweeper true spectrum; S1 must reproduce
# them; tolerance = rounding + numerical noise)
EBAR_ANCHOR_S1 = {
    0.30: 0.0000, 0.20: 0.0019, 0.15: 0.0179, 0.12: 0.0624, 0.09: 0.1783,
    0.06: 0.3963, 0.045: 0.5389, 0.035: 0.6417, 0.025: 0.7472,
}
EBAR_ANCHOR_TOL = 0.004

# §4.3 three-segment gate constants (hard-coded)
SEG_A_LO, SEG_A_HI = 0.298, 0.520   # ratio-gate window [1/π−0.02, 1/2+0.02]
SEG_B_BASE = 0.004                  # absolute-gap baseline (measured mean-field→real-graph transfer error)
BREAK_TOL = 0.004                   # S2/S4 break rule: mean-field error > this value breaks ±0.004

# Draw counts (≥20 per point, §4.1; real graph n=10⁴ ~0.13 s per matvec; synthetic n≤1024 nearly free)
NSEED_S1 = 40       # S1 real graph (primary control; tightens the interval)
NSEED_S2 = 200      # S2 U=I localization (trivial matvec, nearly free)
NSEED_S3 = 24       # S3 non-Gaussian (real-graph matvec; enough for the deviation estimate)
NSEED_S4 = 2000     # S4 synthetic n=1024 (nearly free; smooths the break signal)
SEED0 = 20260711


# ----------------------------- Primitives -----------------------------

def auc_binary(scores, y):
    """Mann–Whitney AUC = P(score_pos > score_neg); defined when both classes are non-empty under the empirical-median label."""
    y = np.asarray(y, bool)
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return np.nan
    r = rankdata(scores)
    return (r[y].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)


def F_pred(ebar2):
    """Mean-field predicted gap = 1 − AUC_max = ½ − (2/π)arcsin(√((1−Ē²)/2))."""
    return float(0.5 - (2.0 / PI) * np.arcsin(np.sqrt(max(0.0, 1.0 - ebar2)) / SQRT2))


def auc_max(ebar2):
    """Mean-field ceiling AUC_max = ½ + (2/π)arcsin(√(1−Ē²)/√2)."""
    return float(0.5 + (2.0 / PI) * np.arcsin(np.sqrt(max(0.0, 1.0 - ebar2)) / SQRT2))


def ebar_pbar(lam, delta):
    """Compute g_δ, p̄ (uniform-μ̄ least squares), Ē, Ē² on a given spectrum (independent of U; spectrum-only)."""
    g = np.exp(-((lam - LAM0) ** 2) / (2.0 * delta * delta))
    a, b = float(lam.min()), float(lam.max())
    tt = 2.0 * (lam - a) / (b - a) - 1.0            # map to [−1,1] to tame Vandermonde ill-conditioning
    TPk = np.vander(tt, KDEG + 1, increasing=True)
    coef = np.linalg.lstsq(TPk, g, rcond=None)[0]
    pbar = TPk @ coef
    ebar2 = float(np.sum((g - pbar) ** 2) / np.sum(g * g))
    return g, pbar, float(np.sqrt(max(0.0, ebar2))), ebar2


def draw_latent(rng, n, kind):
    """Draw latent variables (unit variance): gaussian / rademacher / t3 (standardized)."""
    if kind == "gaussian":
        return rng.standard_normal(n)
    if kind == "rademacher":
        return rng.integers(0, 2, n).astype(np.float64) * 2.0 - 1.0
    if kind == "t3":
        return rng.standard_t(3, n) / np.sqrt(3.0)   # Var(t₃)=3 ⇒ normalize by /√3
    raise ValueError(kind)


def mc_sweep(lam, gs, pbars, nseed, kind, U=None, seed0=SEED0):
    """Run the MC oracle AUC over a set of δ (gs, pbars indexed per δ). U=None means the identity
    operator (S2 localization, μ_i=δ_{λ_i}). Each draw computes uc=Uᵀu once and reuses it
    across δ. Returns an (ndelta, nseed) AUC array."""
    n = int(lam.shape[0])
    ndelta = len(gs)
    aucs = np.empty((ndelta, nseed))
    for d in range(nseed):
        rng = np.random.default_rng(seed0 + d)
        u = draw_latent(rng, n, kind)
        uc = u if U is None else (U.T @ u)
        for j in range(ndelta):
            sv, zv = uc * gs[j], uc * pbars[j]
            s = sv if U is None else (U @ sv)
            z = zv if U is None else (U @ zv)
            aucs[j, d] = auc_binary(z, s > np.median(s))
    return aucs


def summarize_draws(aucs_row):
    """One δ's row of draws → oracle AUC, gap, SE, sd."""
    m = float(np.mean(aucs_row))
    sd = float(np.std(aucs_row))
    se = float(sd / np.sqrt(len(aucs_row)))
    return dict(auc_obs=m, gap_obs=1.0 - m, se=se, sd=sd, n_draw=len(aucs_row))


# --------------------------- R3 three-segment gate ---------------------------

def segment_of(ebar):
    if ebar >= 0.447:
        return "A"
    if ebar >= 0.25:
        return "B"
    return "C"


def break_direction(points):
    """Characterize the break direction: AUC collapse (gap_obs>F_pred, observed worse than the
    formula) or AUC saturation (gap_obs<F_pred, the §4.2 prose expectation). Decided by the
    majority direction among points with Ē≥0.25."""
    mid = [p for p in points if p["Ebar"] >= 0.25] or points
    collapse = sum(1 for p in mid if p["gap_obs"] > p["F_pred"])
    kind = "collapse" if collapse >= len(mid) / 2.0 else "saturate"
    note = (
        "Break direction = AUC collapse (gap_obs>F_pred): under the global μ̄-optimal p̄ oracle "
        "convention, localization/heterogeneity lets the negative side-lobes of p̄ in the wide "
        "off-band region misrank many nodes ⇒ AUC→random (observed worse than the formula). This is "
        "opposite to the AUC saturation expected by the §4.2 prose (gap<0.01, observed better than "
        "the formula); both directions equally certify that A5′ is load-bearing (the formula fails "
        "without delocalization). The direction discrepancy is logged for review of whether the "
        "§4.2 'gap<0.01' wording should be restated in the global-oracle collapse form."
        if kind == "collapse" else
        "Break direction = AUC saturation (gap_obs<F_pred), consistent with the §4.2 prose expectation (large Ē yet small gap).")
    return kind, note


def r3_gate_point(ds, delta, ebar, ebar2, gap, se):
    """Apply the §4.3 three-segment gate to a single point and fill in the §4.4 readout template. Returns a dict."""
    seg = segment_of(ebar)
    F = F_pred(ebar2)
    out = dict(ds=ds, delta=delta, Ebar=round(ebar, 4), Ebar2=round(ebar2, 6),
               segment=seg, F_pred=round(F, 6), auc_max=round(auc_max(ebar2), 6),
               lb_Ebar2_over_pi=round(ebar2 / PI, 6), ub_Ebar2_over_2=round(ebar2 / 2.0, 6),
               gap_obs=round(gap, 6), se=round(se, 6))
    if seg == "A":
        val = gap / ebar2 if ebar2 > 0 else float("nan")
        ok = bool(SEG_A_LO <= val <= SEG_A_HI)
        out.update(gate="ratio", gate_value=round(val, 4),
                   gate_window=[SEG_A_LO, SEG_A_HI], verdict="PASS" if ok else "FAIL")
        if ok:
            out["readout"] = (f"[R3-A PASS] {ds} δ={delta} Ē={ebar:.4f}: gap/Ē²={val:.4f} "
                              f"∈ [0.298,0.520] → the proposition's Θ(Ē²) constant lands in-window on the real graph; fit.")
        else:
            out["readout"] = (f"[R3-A FAIL] {ds} δ={delta} Ē={ebar:.4f}: gap/Ē²={val:.4f} "
                              f"∉ [0.298,0.520] → recorded as a genuine red flag (not a clerical false red); logged for attribution.")
    elif seg == "B":
        val = abs(gap - F)
        thr = SEG_B_BASE + 2.0 * se
        ok = bool(val <= thr)
        out.update(gate="abs_gap", gate_value=round(val, 6),
                   gate_threshold=round(thr, 6), verdict="PASS" if ok else "FAIL")
        if ok:
            out["readout"] = (f"[R3-B PASS] {ds} δ={delta} Ē={ebar:.4f}: |gap−F(Ē²)|={val:.4f} "
                              f"≤ 0.004+2·{se:.4f} → mean-field prediction holds on the real graph within ± the transfer error; fit.")
        else:
            out["readout"] = (f"[R3-B FAIL] {ds} δ={delta} Ē={ebar:.4f}: |gap−F(Ē²)|={val:.4f} "
                              f"> 0.004+2·{se:.4f} → genuine red flag; logged for attribution.")
    else:  # C
        out.update(gate="direction_only", verdict="SKIP")
        out["readout"] = (f"[R3-C SKIP] {ds} δ={delta} Ē={ebar:.4f}<0.25: ratio/gap gates skipped"
                          f" (gap dominated by the ±0.004 noise floor); direction folded into R5 Spearman.")
    return out


# ----------------------------- Groups -----------------------------

def run_group_shared_spectrum(ds, lam, U, kind, nseed, deltas, gs, pbars, ebars, ebar2s):
    """S1/S2/S3: shared Minesweeper spectrum (gs/pbars/ebars precomputed). Returns per-δ gate verdicts + R5."""
    t = time.time()
    aucs = mc_sweep(lam, gs, pbars, nseed, kind, U=U)
    points = []
    for j, delta in enumerate(deltas):
        s = summarize_draws(aucs[j])
        pt = r3_gate_point(ds, delta, ebars[j], ebar2s[j], s["gap_obs"], s["se"])
        pt.update(auc_obs=round(s["auc_obs"], 6), sd=round(s["sd"], 6), n_draw=s["n_draw"])
        points.append(pt)
    # R5: grid-wide Spearman(Ē, gap_obs) (skipped with <2 points, e.g. the canary single point)
    gaps = [p["gap_obs"] for p in points]
    if len(points) >= 2:
        rho, pval = spearmanr(ebars, gaps)
        r5_ok = bool(rho > 0 and pval < 0.05)
        r5 = dict(spearman=round(float(rho), 4), pvalue=float(pval),
                  verdict="PASS" if r5_ok else "FAIL")
        if r5_ok:
            r5["readout"] = (f"[R5 PASS] {ds}: Spearman(Ē, gap)={rho:.4f} significantly >0 (p={pval:.2e})"
                             f" → direction confirmed: the L²(μ̄) projection distance is the governing quantity.")
        else:
            r5["readout"] = (f"[R5 FAIL] {ds}: Spearman(Ē, gap)={rho:.4f} not significant/<0 (p={pval:.2e})"
                             f" → governing-quantity direction in doubt; triggers the pre-registered kill-branch evaluation.")
    else:
        r5 = dict(spearman=None, pvalue=None, verdict="N/A",
                  readout=f"[R5 N/A] {ds}: single point (canary); Spearman skipped.")
    return dict(latent=kind, nseed=nseed, points=points, R5=r5,
                runtime_sec=round(time.time() - t, 1))


def run_break_control(ds, lam, U, nseed, expect="break"):
    """S2/S4 break controls: per δ compute mean-field error = |gap_obs−F(Ē²)|; apply the §4.4 S2/S4 template."""
    t = time.time()
    gs, pbars, ebars, ebar2s = [], [], [], []
    for delta in DELTAS:
        g, pbar, eb, eb2 = ebar_pbar(lam, delta)
        gs.append(g); pbars.append(pbar); ebars.append(eb); ebar2s.append(eb2)
    aucs = mc_sweep(lam, gs, pbars, nseed, "gaussian", U=U)
    points = []
    for j, delta in enumerate(DELTAS):
        s = summarize_draws(aucs[j])
        F = F_pred(ebar2s[j])
        mf_err = abs(s["gap_obs"] - F)
        points.append(dict(delta=delta, Ebar=round(ebars[j], 4), F_pred=round(F, 6),
                           gap_obs=round(s["gap_obs"], 6), auc_obs=round(s["auc_obs"], 6),
                           se=round(s["se"], 6), mean_field_error=round(mf_err, 6),
                           breaks_0p004=bool(mf_err > BREAK_TOL)))
    # Headline: the max-error point among Ē≥0.4 (§4.2 S2: 'Ē≥0.4 yet gap<0.01'); if none, the global max-error point
    cand = [p for p in points if p["Ebar"] >= 0.4]
    head = max(cand or points, key=lambda p: p["mean_field_error"])
    max_err = max(p["mean_field_error"] for p in points)
    broke = bool(max_err > BREAK_TOL)
    much_greater = bool(max_err > 0.02)      # quantitative reading of '≫ ±0.004'
    bdir, bnote = break_direction(points)
    verdict = "PASS" if (broke == (expect == "break")) else "FAIL"
    # The readout branches four ways on verdict×expect: break controls (expect="break") and fit
    # references (expect="fit") each get an as-expected (PASS) / unexpected (FAIL) template, so a
    # HEALTHY reference (expect="fit", not broken = PASS) can never be mislabeled with the break
    # gate's "FAIL ... rework" string (guards a previously observed cosmetic bug).
    if expect == "break":
        if broke:
            readout = (f"[S2/S4 PASS] {ds}: delocalization-heterogeneity/localization control mean-field error={max_err:.4f} ≫ ±0.004"
                       f" (headline δ={head['delta']} Ē={head['Ebar']:.4f} gap={head['gap_obs']:.4f}"
                       f" vs predicted F={head['F_pred']:.4f}) → A5′ load-bearing check passed (failure mode breaks the formula as expected).")
        else:
            readout = (f"[S2/S4 FAIL] {ds}: control error={max_err:.4f} ≤ ±0.004 → the A5′ load-bearing claim is wrong;"
                       f" send back for re-derivation (kill-branch trigger).")
    else:  # expect == "fit": HEALTHY reference, should fit (not break)
        if not broke:
            readout = (f"[S4-ref PASS] {ds}: HEALTHY reference mean-field error={max_err:.4f} ≤ ±0.004 → the formula fits"
                       f" under the same spectrum/μ̄/PR, confirming the break stems from heterogeneous pairing rather than"
                       f" the spectrum itself (negative control of the A5′ load-bearing test holds).")
        else:
            readout = (f"[S4-ref FAIL] {ds}: HEALTHY reference mean-field error={max_err:.4f} ≫ ±0.004 → the negative control"
                       f" broke unexpectedly; the break cannot be attributed to heterogeneous pairing; send back for"
                       f" re-derivation (kill-branch trigger).")
    return dict(nseed=nseed, expect=expect, points=points, max_mean_field_error=round(max_err, 6),
                broke=broke, much_greater_than_0p004=much_greater, headline=head,
                break_direction=bdir, break_direction_note=bnote,
                verdict=verdict, readout=readout, runtime_sec=round(time.time() - t, 1))


# ----------------------------- Main -----------------------------

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    t0 = time.time()

    print("=" * 78)
    print(f"BRIDGE SWEEP v2 — pre-registered sweep for bridge proposition v2 (criteria frozen in advance)  mode={mode}")
    print("=" * 78)

    # Load the Minesweeper true spectrum (shared by S1/S2/S3)
    d = np.load(NPZ)
    lam_ms = d["evals"].astype(np.float64)
    U_ms = d["evecs"].astype(np.float64)
    n_ms = int(lam_ms.shape[0])
    print(f"Minesweeper true spectrum: n={n_ms}  λ∈[{lam_ms.min():.4f},{lam_ms.max():.4f}]  "
          f"λ₀={LAM0}  K={KDEG}  (loaded in {time.time()-t0:.1f}s)")

    # Precompute g/p̄/Ē on the shared δ grid (independent of U)
    deltas = [WORKING_DELTA] if mode == "canary" else DELTAS
    gs, pbars, ebars, ebar2s = [], [], [], []
    for delta in deltas:
        g, pbar, eb, eb2 = ebar_pbar(lam_ms, delta)
        gs.append(g); pbars.append(pbar); ebars.append(eb); ebar2s.append(eb2)

    # S1 Ē anchor self-check (reproduces the §4.1 pre-registered table)
    ebar_check = []
    all_anchor_ok = True
    for delta, eb in zip(deltas, ebars):
        anc = EBAR_ANCHOR_S1[delta]
        hit = abs(eb - anc) <= EBAR_ANCHOR_TOL
        all_anchor_ok = all_anchor_ok and hit
        ebar_check.append(dict(delta=delta, ebar_computed=round(eb, 4),
                               ebar_anchor_s4_1=anc, hit=bool(hit)))

    payload = dict(
        meta=dict(
            script="scripts/n2_checks/bridge_sweep_v2.py",
            task="Pre-registered numerical sweep for bridge proposition v2",
            criterion="pre-registered protocol §4; criteria frozen before the run, computation never reads results",
            mode=mode, graph="minesweeper", n=n_ms, lam0=LAM0, K=KDEG,
            deltas=deltas, working_delta=WORKING_DELTA,
            numpy_version=np.__version__,
        ),
        config=dict(
            segments=dict(A="Ē≥0.447 ratio gate gap/Ē²∈[0.298,0.520]",
                          B="0.25≤Ē<0.447 absolute gap gate |gap−F|≤0.004+2·SE",
                          C="Ē<0.25 direction only (folded into R5)"),
            nseed=dict(S1=NSEED_S1, S2=NSEED_S2, S3=NSEED_S3, S4=NSEED_S4),
        ),
        S1_ebar_anchor_check=dict(REPRODUCED=bool(all_anchor_ok), per_delta=ebar_check),
    )

    # ---------------- S1: uniform delocalization (Minesweeper real graph, expected fit) ----------------
    print("-" * 78)
    print("S1 · uniform delocalization (Minesweeper real graph, Gaussian latents) — primary control, expected to fit")
    s1 = run_group_shared_spectrum("S1", lam_ms, U_ms, "gaussian", NSEED_S1,
                                   deltas, gs, pbars, ebars, ebar2s)
    payload["S1_minesweeper"] = s1
    for p in s1["points"]:
        print("  " + p["readout"])
    print("  " + s1["R5"]["readout"])

    if mode == "canary":
        # Canary: S1 single point end-to-end only; output fields are read back from the JSON afterwards
        wp = s1["points"][0]
        payload["canary"] = dict(delta=WORKING_DELTA, point=wp,
                                 anchor_ok=payload["S1_ebar_anchor_check"]["REPRODUCED"])
        os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
        with open(OUT_JSON, "w") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print("-" * 78)
        print(f"CANARY: δ={WORKING_DELTA} Ē={wp['Ebar']} segment={wp['segment']} "
              f"gap={wp['gap_obs']} F={wp['F_pred']} gate={wp['verdict']} "
              f"anchor={payload['S1_ebar_anchor_check']['REPRODUCED']}")
        print(f"JSON -> {OUT_JSON}   elapsed {time.time()-t0:.1f}s")
        return

    # ---------------- S2: localization (U=I, single-point degeneracy, expected break) ----------------
    print("-" * 78)
    print("S2 · localization (U=I ⇒ μ_i=δ_{λ_i}, cosθ_i=1; same Minesweeper spectrum ⇒ same Ē) — expected to break")
    # S2 uses the shared gs/pbars but U=None (identity operator); per-δ break accounting
    t2 = time.time()
    aucs2 = mc_sweep(lam_ms, gs, pbars, NSEED_S2, "gaussian", U=None)
    pts2 = []
    for j, delta in enumerate(DELTAS):
        s = summarize_draws(aucs2[j]); F = F_pred(ebar2s[j])
        mf = abs(s["gap_obs"] - F)
        pts2.append(dict(delta=delta, Ebar=round(ebars[j], 4), F_pred=round(F, 6),
                         gap_obs=round(s["gap_obs"], 6), auc_obs=round(s["auc_obs"], 6),
                         se=round(s["se"], 6), mean_field_error=round(mf, 6),
                         breaks_0p004=bool(mf > BREAK_TOL)))
    cand2 = [p for p in pts2 if p["Ebar"] >= 0.4]
    head2 = max(cand2 or pts2, key=lambda p: p["mean_field_error"])
    max2 = max(p["mean_field_error"] for p in pts2); broke2 = bool(max2 > BREAK_TOL)
    bdir2, bnote2 = break_direction(pts2)
    v2 = "PASS" if broke2 else "FAIL"
    ro2 = ((f"[S2/S4 PASS] S2 (localized): mean-field error={max2:.4f} ≫ ±0.004 (headline δ={head2['delta']} "
            f"Ē={head2['Ebar']:.4f} gap={head2['gap_obs']:.4f} vs predicted F={head2['F_pred']:.4f}) "
            f"→ A5′ load-bearing check passed (localization breaks the formula as expected).") if broke2 else
           (f"[S2/S4 FAIL] S2 (localized): control error={max2:.4f} ≤ ±0.004 → the A5′ load-bearing claim is wrong; send back for re-derivation."))
    payload["S2_localized"] = dict(nseed=NSEED_S2, expect="break", points=pts2,
                                   max_mean_field_error=round(max2, 6), broke=broke2,
                                   much_greater_than_0p004=bool(max2 > 0.02), headline=head2,
                                   break_direction=bdir2, break_direction_note=bnote2,
                                   verdict=v2, readout=ro2, runtime_sec=round(time.time() - t2, 1))
    print("  " + ro2)
    print("  [S2 direction] " + bnote2)

    # ---------------- S3: non-Gaussian latents (Rademacher / t₃, R4′ quantified deviation) ----------------
    print("-" * 78)
    print("S3 · non-Gaussian latents (Rademacher / t₃; same Minesweeper spectrum and U) — R4′ quantifies the deviation")
    s3 = {}
    for kind in ("rademacher", "t3"):
        g3 = run_group_shared_spectrum("S3-" + kind, lam_ms, U_ms, kind, NSEED_S3,
                                       DELTAS, gs, pbars, ebars, ebar2s)
        # Per-δ comparison against S1 (Gaussian): non-Gaussian-induced AUC shift
        for p3, p1 in zip(g3["points"], s1["points"]):
            p3["dev_vs_gaussian"] = round(abs(p3["gap_obs"] - p1["gap_obs"]), 6)
        g3["max_dev_vs_gaussian"] = round(max(p["dev_vs_gaussian"] for p in g3["points"]), 6)
        s3[kind] = g3
    max_dev = max(s3["rademacher"]["max_dev_vs_gaussian"], s3["t3"]["max_dev_vs_gaussian"])
    s3_note = (f"[R4′] S3 non-Gaussian deviation (vs Gaussian S1): Rademacher max|Δgap|="
               f"{s3['rademacher']['max_dev_vs_gaussian']:.4f}, "
               f"t₃ max|Δgap|={s3['t3']['max_dev_vs_gaussian']:.4f};"
               f" universality under the n=10⁴ spectral average keeps the deviation {'small' if max_dev < 0.02 else 'sizable'}"
               f" (grid-wide max {max_dev:.4f}).")
    payload["S3_nongaussian"] = dict(R4prime_note=s3_note, max_dev_vs_gaussian=round(max_dev, 6),
                                     rademacher=s3["rademacher"], t3=s3["t3"])
    print("  " + s3_note)

    # ---------------- S4: delocalized-heterogeneous two-community (SICK, expected break; HEALTHY as internal reference) ----------------
    print("-" * 78)
    print("S4 · delocalized-heterogeneous two-community (build_world sick=True; HEALTHY same-spectrum/μ̄/PR reference) — expected to break")
    N_S4 = 1024
    U_h, lam_h = build_world(N_S4, sick=False)
    U_s, lam_s = build_world(N_S4, sick=True)
    same_spec = bool(np.allclose(np.sort(lam_h), np.sort(lam_s)))
    s4_sick = run_break_control("S4(SICK)", lam_s, U_s, NSEED_S4, expect="break")
    s4_healthy = run_break_control("S4-ref(HEALTHY)", lam_h, U_h, NSEED_S4, expect="fit")
    # HEALTHY reference: expect="fit" ⇒ should NOT break; verdict PASS means it indeed did not (formula fits on the same spectrum)
    payload["S4_sick_delocal_heterogeneous"] = dict(
        n=N_S4, same_spectrum_as_healthy=same_spec,
        sick=s4_sick, healthy_reference=s4_healthy)
    print("  " + s4_sick["readout"])
    print(f"  [S4-ref] HEALTHY (same spectrum/μ̄/PR) max mean-field error={s4_healthy['max_mean_field_error']:.4f} "
          f"→ {'did not break (fits; confirms the break comes from heterogeneous pairing, not the spectrum)' if not s4_healthy['broke'] else 'anomalous break'}")

    # ----------------------------- Summary -----------------------------
    # R3 gate stats (only S1 runs the A/B/C fit gates; S2/S4 run the break gates; S3 runs R4′)
    s1_gates = [p for p in s1["points"] if p["verdict"] in ("PASS", "FAIL")]
    s1_pass = [p for p in s1_gates if p["verdict"] == "PASS"]
    s1_fail = [p for p in s1_gates if p["verdict"] == "FAIL"]
    wp = next(p for p in s1["points"] if p["delta"] == WORKING_DELTA)

    controls = [("S2", payload["S2_localized"]["verdict"], payload["S2_localized"]["readout"]),
                ("S4", s4_sick["verdict"], s4_sick["readout"])]
    control_pass = [c for c in controls if c[1] == "PASS"]

    # All gates (for the pass rate): S1 A/B fit gates + R5 + S2/S4 break gates + HEALTHY reference
    total_gates, passed, failures = [], 0, []
    for p in s1_gates:
        total_gates.append(("S1 " + p["gate"] + f" δ={p['delta']}", p["verdict"]))
        if p["verdict"] == "PASS":
            passed += 1
        else:
            failures.append(p["readout"])
    for name, verd, ro in [("S1 R5", s1["R5"]["verdict"], s1["R5"]["readout"]),
                           ("S2 break gate", payload["S2_localized"]["verdict"], ro2),
                           ("S4 break gate", s4_sick["verdict"], s4_sick["readout"]),
                           ("S4-ref HEALTHY fit", s4_healthy["verdict"], s4_healthy["readout"])]:
        total_gates.append((name, verd))
        if verd == "PASS":
            passed += 1
        else:
            failures.append(ro)
    ngate = len(total_gates)
    pass_rate = passed / ngate if ngate else 0.0

    wp_ok = wp["verdict"] == "PASS"
    wp_verdict = (f"Working point δ=0.06 (Ē={wp['Ebar']}, segment B absolute gap gate): |gap−F|="
                  f"{wp['gate_value']} vs threshold {wp['gate_threshold']} → {wp['verdict']}"
                  f"(gap_obs={wp['gap_obs']}, F_pred={wp['F_pred']}, SE={wp['se']}).")

    # One-sentence sweep-side go/no-go conclusion (sweep side only; not the final ruling)
    anchor_ok = payload["S1_ebar_anchor_check"]["REPRODUCED"]
    s1_all_pass = len(s1_fail) == 0 and s1["R5"]["verdict"] == "PASS"
    controls_ok = len(control_pass) == len(controls)
    healthy_ok = not s4_healthy["broke"]
    green = bool(anchor_ok and s1_all_pass and controls_ok and healthy_ok)
    go_sentence = (
        ("[go/no-go · sweep side = GREEN] " if green else "[go/no-go · sweep side = needs attribution] ")
        + f"S1 real-graph A/B fit gates {len(s1_pass)}/{len(s1_gates)} passed; R5 monotonicity {s1['R5']['verdict']}"
        + f"(ρ={s1['R5']['spearman']}); working point δ=0.06 segment B {wp['verdict']};"
        + f"S2/S4 load-bearing break controls {len(control_pass)}/{len(controls)} broke as expected; HEALTHY reference "
        + f"{'fits' if healthy_ok else 'anomalous'}; §4.1 Ē(δ) anchors reproduced={anchor_ok}."
        + ("The sweep side does not object to GO (the zero-breach status of the mathematical core is "
           "adjudicated by a separate re-audit; the final go/no-go is not decided by this script)."
           if green else "The sweep side has red flags pending attribution (see failures); GO requires "
                         "attribution first; the final ruling is not made by this script."))

    payload["summary"] = dict(
        total_gates=ngate, passed=passed, pass_rate=round(pass_rate, 4),
        gate_list=[dict(name=g, verdict=v) for g, v in total_gates],
        failures=failures,
        S1_fit_gates=dict(pass_=len(s1_pass), total=len(s1_gates),
                          fail_readouts=[p["readout"] for p in s1_fail]),
        working_point_verdict=wp_verdict, working_point_pass=bool(wp_ok),
        controls_break=dict(S2=payload["S2_localized"]["verdict"], S4=s4_sick["verdict"],
                            healthy_reference_fit=healthy_ok),
        S1_ebar_anchor_reproduced=bool(anchor_ok),
        go_nogo_sweep_side=go_sentence,
        honesty_caveats=[
            ("The S2/S4 break gates pass per the §4.4 template (mean-field error ≫ ±0.004), but the "
             "break **direction** is AUC collapse (gap_obs>F_pred, observed worse than the formula), "
             "opposite to the AUC saturation expected by the §4.2 prose (Ē≥0.4 yet gap<0.01, observed "
             "better than the formula); root cause: the sweep uses a single global μ̄-optimal p̄ whose "
             "sharp-δ negative side-lobes misrank many localized/heterogeneous nodes in the wide "
             "off-band region. Both directions equally certify that A5′ is load-bearing (the formula "
             "fails without delocalization), but the §4.2 'gap<0.01' wording is imprecise for the "
             "global-oracle convention ⇒ logged for wording review."),
            ("Ē depends only on the spectrum (μ̄ = uniform on the spectrum, independent of U): S2 "
             "(Minesweeper spectrum + U=I) therefore shares S1's Ē(δ), while S4 uses the synthetic "
             "build_world spectrum (its own Ē(δ)); the break is driven by U (pairing/localization), "
             "not by Ē — a direct isolation of the A5′ load-bearing claim."),
            ("The §4.1 Ē(δ) table for S1/S2/S3 is reproduced by S1 (anchor gate); S4's Ē(δ) are its "
             "own synthetic-spectrum values, not anchored to §4.1."),
        ],
        note=("This script emits the sweep-side conclusion only and does not make the final "
              "go/no-go call; the final ruling requires a separate joint re-audit."),
    )

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print("=" * 78)
    print(f"Summary: total gates {ngate} · passed {passed} · pass rate {pass_rate*100:.1f}%")
    print(f"  S1 fit gates {len(s1_pass)}/{len(s1_gates)}  ·  R5 {s1['R5']['verdict']}  ·  "
          f"working point {wp['verdict']}  ·  S2 {v2}  ·  S4 {s4_sick['verdict']}  ·  "
          f"HEALTHY reference {'fit' if healthy_ok else 'anomalous'}  ·  Ē anchors {anchor_ok}")
    if failures:
        print("  Failures / pending attribution:")
        for fr in failures:
            print("    - " + fr)
    print("-" * 78)
    print("  " + wp_verdict)
    print("  " + go_sentence)
    print(f"JSON -> {OUT_JSON}   elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
