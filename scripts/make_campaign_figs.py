"""Three cluster-campaign figures: fig_targets (3x3 graphs x targets), fig_ablations (P saturation + eps trade-off),
fig_budget_scale (end-to-end budget axis + scaling timings). Reads outputs/units/*.json (per-seed, with error bars).
Run: uv run --with matplotlib python scripts/make_campaign_figs.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# P0 camera-ready font-size fix (internal note sec.1, replaces the rcParams upscaling of internal note item 1-10):
# designed natively at camera-ready size -- fig_ablations is single-column (figsize width = \columnwidth =
# 3.3125in, the two panels restacked vertically); fig_targets and fig_budget_scale are full-width figure*
# (figsize width = \textwidth = 7.0in, placed in the technical appendix). LaTeX includes both at
# width=\columnwidth / \textwidth => scale factor 1.0, so the nominal font size is the printed size, all
# >=9pt (AAAI hard minimum). Log-axis ticks use FixedLocator + literal labels to avoid mathtext
# superscripts (a 0.7x superscript would drop below 9pt). Style only, data never touched
# (before the style change, rerunning this script verbatim was verified bit-identical to the frozen PNGs, 2026-07-10).
plt.rcParams.update({
    'pdf.fonttype': 42, 'ps.fonttype': 42,  # AAAI forbids Type3: embed TrueType (desk-reject FAIL-1, internal note)
    "font.size": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.labelsize": 10, "axes.titlesize": 10,
    "legend.fontsize": 9, "axes.linewidth": 0.8,
    "lines.markeredgecolor": "none",  # AAAI requires every line width >=0.5pt: filled markers, no zero-width black edges (internal note)
})
_COL_W, _FULL_W = 3.3125, 7.0  # \columnwidth / \textwidth (AAAI letterpaper)

ROOT = Path(__file__).resolve().parent.parent
FIGS = ROOT / "paper" / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

# Frozen-snapshot guard for the paper (v1.0 frozen 2026-07-03): main-text figures only read units that
# already existed at the freeze point. Units added later (manifest_p5/p6/p7/p8, en4, armaTn and other
# follow-up campaigns; some lack cfg keys, and the p5/p6 lr/dropout sweeps would leak into this figure's
# selection) must not enter an already frozen figure.
# Guard semantics: prefer the frozen manifest shipped with the code, scripts/units_frozen_manifest.txt
# (content-based, still correct after a fresh clone / re-checkout); if the manifest is missing, fall back to
# the mtime < freeze-point criterion (only valid on the original machine -- after a fresh clone every mtime
# is later than the freeze point, which would select the empty set).
# The manifest was frozen once on the original machine from the mtime criterion; both criteria select the
# same file set at that point (asserted).
# Verification: re-rendering with only this guard added and no style change is bit-identical to the frozen
# PNGs (verified during the item 1-10 fix).
import os
import time
_FREEZE = time.mktime(time.strptime("2026-07-03 08:10:00", "%Y-%m-%d %H:%M:%S"))
_MANIFEST = ROOT / "scripts" / "units_frozen_manifest.txt"
if _MANIFEST.exists():
    _frozen_names = set(_MANIFEST.read_text().split())
    _keep = lambda f: f.name in _frozen_names
else:
    _keep = lambda f: os.path.getmtime(f) < _FREEZE
rows = []
for f in (ROOT / "outputs" / "units").glob("*.json"):
    if not _keep(f):
        continue
    d = json.load(open(f))
    if d["status"] == "ok" and "cfg" in d:
        rows.append(d)

def sel(**kw):
    out = []
    for d in rows:
        c = d["cfg"]
        if all(c.get(k) == v for k, v in kw.items()):
            out.append(d)
    return out

def mstd(ds, key="auc"):
    v = [d["result"][key] for d in ds if d["result"].get(key) is not None]
    return (float(np.mean(v)), float(np.std(v)), len(v)) if v else (np.nan, np.nan, 0)

C = {"gpr": "#d62728", "bernnet": "#ff9896", "rational": "#1f77b4"}
LBL = {"gpr": "GPR (poly)", "bernnet": "Bern (poly)", "rational": "rational (ours)"}
DELTAS = [0.5, 0.25, 0.12, 0.06]

# ---------- fig 1: 3x3 targets × graphs ----------
graphs = ["minesweeper", "tolokers", "cycle"]
targets = ["gauss", "boxcar", "comb"]
# Camera-ready layout: full-width figure* (7.0in, technical appendix), 9/10pt fonts; suptitle dropped (the
# information lives in the caption); literal delta tick labels; y ticks fixed to 3 levels. Data selection
# and numbers are unchanged.
fig, axes = plt.subplots(3, 3, figsize=(_FULL_W, 3.55), sharex=True)
# P2 grayscale / color-blind separability fix (internal note): on top of color, the three series carry orthogonal
# marker shapes and line styles, so ours (rational) and GPR stay distinguishable in grayscale print and under
# CVD -- previously all three used circles and solid lines, and GPR (dark red, gray level 89) vs rational
# (blue, gray level 98) differed by only 3.5% in gray, i.e. essentially indistinguishable. Style only, data untouched.
MK = {"gpr": "o", "bernnet": "^", "rational": "s"}   # circle / up triangle / square
LS = {"gpr": "--", "bernnet": ":", "rational": "-"}  # dashed / dotted / solid
for i, g in enumerate(graphs):
    for j, t in enumerate(targets):
        ax = axes[i][j]
        for resp in ("gpr", "bernnet", "rational"):
            mus, sds = [], []
            for dl in DELTAS:
                base = dict(kind="sharp", graph=g, target=t, delta=dl, resp=resp)
                ds = [d for d in sel(**base)
                      if not any(k in d["cfg"] for k in ("P", "eps", "init", "noise", "negctl", "budget"))]
                m, s, _ = mstd(ds)
                mus.append(m); sds.append(s)
            ax.errorbar(DELTAS, mus, yerr=sds, color=C[resp], marker=MK[resp], ms=3.5,
                        ls=LS[resp], lw=1.3, capsize=2,
                        label=LBL[resp] if (i == 0 and j == 0) else None)
        ax.set_xscale("log"); ax.invert_xaxis(); ax.set_ylim(0.78, 1.005)
        ax.set_xticks(DELTAS); ax.set_xticklabels([str(d) for d in DELTAS])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_yticks([0.8, 0.9, 1.0])
        if i == 0: ax.set_title({"gauss": "Gaussian band", "boxcar": "band-reject (discont.)",
                                 "comb": "two-band comb"}[t], fontsize=10)
        if j == 0: ax.set_ylabel(f"{g}\ntest AUC", fontsize=9.5)
        if i == 2: ax.set_xlabel(r"$\delta$ ($\rightarrow$ sharper)", fontsize=10)
fig.legend(loc="lower center", ncol=3, fontsize=9.5, frameon=False)
fig.tight_layout(rect=[0, 0.075, 1, 1], pad=0.4)
for e in ("pdf", "png"): fig.savefig(FIGS / f"fig_targets.{e}", dpi=170)
print("fig_targets saved")

# ---------- fig 2: ablations ----------
# Camera-ready layout: single column 3.3125in, the two panels restacked vertically; titles trimmed (full text in the body/caption).
fig, axes = plt.subplots(2, 1, figsize=(_COL_W, 4.15))
ax = axes[0]
Ps, params, mus, sds = [1, 2, 3, 5, 8], [], [], []
for P in Ps:
    ds = sel(kind="sharp", graph="minesweeper", target="gauss", delta=0.06, resp="rational", P=P)
    m, s, _ = mstd(ds); params.append(1 + 4 * P); mus.append(m); sds.append(s)
ax.errorbar(params, mus, yerr=sds, color=C["rational"], marker="o", lw=1.6, capsize=2,
            label="rational, P pole pairs")
for resp in ("gpr", "bernnet"):
    ds = [d for d in sel(kind="sharp", graph="minesweeper", target="gauss", delta=0.06, resp=resp)
          if not any(k in d["cfg"] for k in ("P", "eps", "init", "noise", "negctl", "budget"))]
    m, _, _ = mstd(ds)
    ax.axhline(m, color=C[resp], ls="--", lw=1.2, label=f"{LBL[resp]}, 13 params")
ax.set_xlabel("spectral parameters"); ax.set_ylabel("test AUC")
ax.set_title(r"(a) pole saturation at $\delta{=}0.06$")
ax.legend(loc="center right", handlelength=1.6, labelspacing=0.3, borderpad=0.3)
ax = axes[1]
for dl, mk in ((0.12, "o"), (0.06, "s")):
    es, mus, sds = [0.01, 0.05, 0.1, 0.2], [], []
    for e_ in es:
        ds = sel(kind="sharp", graph="minesweeper", target="gauss", delta=dl,
                 resp="rational", eps=e_)
        m, s, _ = mstd(ds); mus.append(m); sds.append(s)
    ax.errorbar(es, mus, yerr=sds, marker=mk, lw=1.5, capsize=2,
                label=rf"$\delta={dl}$", color="#1f77b4" if dl == 0.06 else "#9ecae1")
ax.set_xscale("log"); ax.set_xlabel(r"stability margin $\varepsilon$")
ax.set_ylabel("test AUC")
# Camera-ready layout: literal eps tick labels (replacing the 10^{-2}/10^{-1} superscript ticks).
ax.set_xticks([0.01, 0.05, 0.1, 0.2]); ax.set_xticklabels(["0.01", "0.05", "0.1", "0.2"])
ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax.set_title(r"(b) floor bites when $\varepsilon \gtrsim \delta$ (Prop. 2)")
ax.legend(loc="lower left", handlelength=1.6, labelspacing=0.3, borderpad=0.3)
fig.tight_layout(pad=0.4)
for e in ("pdf", "png"): fig.savefig(FIGS / f"fig_ablations.{e}", dpi=170)
print("fig_ablations saved")

# ---------- fig 3: end-to-end budget + scaletime ----------
# Camera-ready layout: full-width figure* (7.0in, technical appendix), two panels side by side, 9/10pt fonts.
fig, axes = plt.subplots(1, 2, figsize=(_FULL_W, 2.2))
ax = axes[0]
Bs, mus, sds = [5, 9, 13, 17, 25], [], []
for B in Bs:
    ds = sel(kind="sharp", graph="minesweeper", target="gauss", delta=0.06, resp="gpr", budget=B)
    m, s, _ = mstd(ds); mus.append(m); sds.append(s)
ax.errorbar(Bs, mus, yerr=sds, color=C["gpr"], marker="o", lw=1.6, capsize=2,
            label="GPR (poly), budget B")
Ps_params = [1 + 4 * P for P in Ps]
mus_r, sds_r = [], []
for P in Ps:
    ds = sel(kind="sharp", graph="minesweeper", target="gauss", delta=0.06, resp="rational", P=P)
    m, s, _ = mstd(ds); mus_r.append(m); sds_r.append(s)
ax.errorbar(Ps_params, mus_r, yerr=sds_r, color=C["rational"], marker="s", lw=1.6, capsize=2,
            label="rational, budget 1+4P")
ax.set_xlabel("spectral parameter budget"); ax.set_ylabel("test AUC")
ax.set_title(r"(a) end-to-end budget axis at $\delta{=}0.06$")
ax.legend(handlelength=1.6, labelspacing=0.3, borderpad=0.3)
ax = axes[1]
seen = {}
for d in sel(kind="scaletime"):
    if d.get("manifest") == "manifest_p2" or d["cfg"]["n"] not in seen:   # cluster runs win, deduplicate the older local units
        if d.get("manifest") == "manifest_p2" or seen.get(d["cfg"]["n"]) is None:
            seen[d["cfg"]["n"]] = d
ns = sorted(seen); rat_t = [seen[n]["result"]["rational"] for n in ns]
gpr_t = [seen[n]["result"]["gpr"] for n in ns]
ax.loglog(ns, rat_t, "s-", color=C["rational"], label="rational (3 shifted LU solves)")
ax.loglog(ns, gpr_t, "o-", color=C["gpr"], label="GPR (12 matvecs)")
ax.set_xlabel("graph size $n$ (cycle)"); ax.set_ylabel("fwd+bwd seconds (CPU)")
# Camera-ready layout: drop the 10^6 superscript from the title; both log axes use literal ticks (a 0.7x superscript would drop below 9pt).
ax.set_title("(b) eig-free scaling to a million nodes")
ax.set_xticks([1e4, 1e5, 1e6]); ax.set_xticklabels(["10k", "100k", "1M"])
ax.set_yticks([0.1, 1]); ax.set_yticklabels(["0.1", "1"])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
# Item-1 legend-occlusion fix (internal note final review V3): the curves run diagonally from lower left to upper
# right, so a lower-right legend would cross both lines; move it to the upper left and raise the y limit to
# leave a blank band. Style only, data selection untouched.
ax.set_ylim(0.013, 8)
ax.legend(loc="upper left", handlelength=1.6, labelspacing=0.3, borderpad=0.3)
fig.tight_layout(pad=0.4)
for e in ("pdf", "png"): fig.savefig(FIGS / f"fig_budget_scale.{e}", dpi=170)
print("fig_budget_scale saved; scaletime:", list(zip(ns, rat_t, gpr_t)))
