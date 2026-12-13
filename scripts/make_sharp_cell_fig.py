"""Knob figure for the winning cell of the plug-in matrix: (a) AUC vs delta (rational plateau vs polynomial collapse);
(b) the gain aligned with the function-class limit.
Reads outputs/plugin_sharp_cell.json; the class limit is recomputed on the fly (LP). Artifacts: paper/figs/fig_sharp_cell.{pdf,png}.
Run: uv run --with matplotlib python -W ignore scripts/make_sharp_cell_fig.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from anomaly_filter_task import load_any  # noqa: E402
from discrete_sep_check import poly_minimax_error  # noqa: E402
from plugin_sharp_cell import LAM0  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# P0 camera-ready font-size fix (internal note sec.1, replaces the rcParams upscaling of internal note item 1-10):
# designed natively at camera-ready size -- this figure is promoted to a full-width figure*, figsize width =
# \textwidth = 7.0in, LaTeX includes it at width=\textwidth => scale factor 1.0, so the nominal font size is
# the printed size, all >=9pt (AAAI hard minimum).
# Log-axis ticks use FixedLocator + literal labels to avoid mathtext superscripts (0.7x would drop below 9pt).
# Style only; the class limit is still recomputed on the fly, and before the style change rerunning this
# script verbatim was verified bit-identical to the frozen PNGs
# (2026-07-10, class_limit 0/0.0002/0.0307/0.1857 unchanged).
plt.rcParams.update({
    'pdf.fonttype': 42, 'ps.fonttype': 42,  # AAAI forbids Type3: embed TrueType (desk-reject FAIL-1, internal note)
    "font.size": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.labelsize": 10, "axes.titlesize": 9.5,
    "legend.fontsize": 9, "axes.linewidth": 0.8,
    "lines.markeredgecolor": "none",  # AAAI requires every line width >=0.5pt: filled markers, no zero-width black edges (internal note)
})

data = json.load(open(ROOT / "outputs" / "plugin_sharp_cell.json"))
rows = data["rows"]
deltas = sorted({r["delta"] for r in rows}, reverse=True)

lam_t, _, _, _, _ = load_any("minesweeper")
lam = lam_t.numpy()
from discrete_sep_check import rational_witness_composite
import torch as _th
class_limit, rat_limit = [], []
for d in deltas:
    g = np.exp(-((lam - LAM0) ** 2) / (2 * d * d))
    class_limit.append(poly_minimax_error(lam_t, g, 12))
    rat_limit.append(rational_witness_composite(_th.as_tensor(lam), g, 13)["err"])

STYLE = {("GPR-GNN", "native"): ("#d62728", "-", "o", "GPR-GNN (poly)"),
         ("GPR-GNN", "rational"): ("#1f77b4", "-", "o", "Rat-GPR (ours)"),
         ("BernNet", "native"): ("#ff9896", "--", "s", "BernNet (poly)"),
         ("BernNet", "rational"): ("#9ecae1", "--", "s", "Rat-Bern (ours)")}

fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.8))
ax = axes[0]
for (host, resp), (c, ls, mk, lab) in STYLE.items():
    mu = [next(r["auc_mean"] for r in rows if r["delta"] == d and r["host"] == host
               and r["response"] == resp) for d in deltas]
    sd = [next(r["auc_std"] for r in rows if r["delta"] == d and r["host"] == host
               and r["response"] == resp) for d in deltas]
    ax.errorbar(deltas, mu, yerr=sd, color=c, ls=ls, marker=mk, ms=4.5, lw=1.6,
                capsize=2.5, label=lab)
ax.set_xscale("log"); ax.invert_xaxis()
# Camera-ready layout: literal delta tick labels (replacing the 10^{-1} superscript ticks).
ax.set_xticks(deltas); ax.set_xticklabels([str(d) for d in deltas])
ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax.set_xlabel(r"band width $\delta$  ($\rightarrow$ sharper)")
ax.set_ylabel("test AUC (3 seeds)")
ax.set_title("(a) end-to-end: poles keep the ceiling")
ax.legend(loc="lower left", handlelength=1.6, labelspacing=0.25, borderpad=0.3)

ax = axes[1]
for host, c in (("GPR-GNN", "#d62728"), ("BernNet", "#ff9896")):
    dd = [next(r["auc_mean"] for r in rows if r["delta"] == d and r["host"] == host
               and r["response"] == "rational")
          - next(r["auc_mean"] for r in rows if r["delta"] == d and r["host"] == host
                 and r["response"] == "native") for d in deltas]
    ax.plot(deltas, dd, "o-", color=c, lw=1.6, ms=4.5, label=f"gain on {host}")
ax.set_xscale("log"); ax.invert_xaxis()
# Camera-ready layout: literal delta tick labels (replacing the 10^{-1} superscript ticks).
ax.set_xticks(deltas); ax.set_xticklabels([str(d) for d in deltas])
ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax.set_xlabel(r"band width $\delta$  ($\rightarrow$ sharper)")
# Camera-ready layout: this y label is nearly as tall as the panel, and the default axis-centered placement
# pushes the trailing ")" past the top edge of the figure (internal note item 3: the topmost black pixel sits in
# the axis-label column and the ")" gets clipped). Shifting the label anchor slightly down (y=0.455) leaves
# headroom inside the fixed figsize so the ")" fits; font size / figsize untouched.
# (tight_layout re-flows a rotated near-full-height label, so the clean window is narrow: y=0.455 was
#  measured to leave ~10px of top margin with no clipping at either end, hence this value.)
ax.set_ylabel(r"$\Delta$AUC (rational $-$ native)", y=0.455)
ax2 = ax.twinx()
# Item-1 legend-occlusion fix (internal note final review V3): shorten the two dashed-line labels (the deg-12 /
# AAA / BRASIL details are kept in full in the caption) so the legend width fits back into the blank upper-left area.
ax2.plot(deltas, class_limit, "k--", lw=1.2, label="class limit (LP)")
ax2.plot(deltas, rat_limit, "--", color="#1f77b4", lw=1.2,
         label="rational witness")
ax2.set_yscale("log")
# Camera-ready layout: right-axis label trimmed (full name in the caption); literal log ticks, minor ticks unlabeled.
ax2.set_ylabel("class limit (sup error)", fontsize=9.5)
ax2.set_yticks([1e-4, 1e-2, 1]); ax2.set_yticklabels(["1e-4", "1e-2", "1"])
ax2.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
lines1, lab1 = ax.get_legend_handles_labels()
lines2, lab2 = ax2.get_legend_handles_labels()
# Item-1 legend-occlusion fix (internal note final review V3): raise the left-axis limit and pin the right log-axis
# range so the upper-left legend gets a blank area and stops covering the middle of the black class-limit
# dashed line and the red point in the upper right. Style only, data never touched.
ax.set_ylim(top=0.25)
# Camera-ready layout: right log-axis upper limit 2.0 -> 30 to clear headroom for the 2x2 legend -- the
# upper-right segment of the black class-limit dashed line (rising to 0.186 as delta goes 0.12 -> 0.06) no
# longer crosses the bottom edge of the legend box. Style only, data never touched.
ax2.set_ylim(3e-5, 30.0)
# Camera-ready layout (internal note items 1 and 2): the original 2x2 two-column legend spanned the whole panel
# and its right edge crossed the right y axis -- the black vertical axis line cut through "class limit (LP)"
# / "rational witness", the top tick "1" of the right axis overlapped the text, and the bottom edge of the
# legend box covered the delta=0.06 peak data (BernNet pink marker, red solid line + LP endpoint).
# The data runs diagonally lower-left -> upper-right, so the blank area is the upper-left triangle; switch to
# a single column (ncol=1) pinned there, which avoids both the right y axis and the "1" tick and fully clears
# the peak data on the right. Labels trimmed, full names in the caption
# ("AUC gain" / "13 params" / "degree-12 (LP)"). Data / font size / figsize never touched.
ax.legend(lines1 + lines2, lab1 + lab2, loc="upper left", ncol=1,
          handlelength=1.3, labelspacing=0.25, borderpad=0.3)
ax.set_title("(b) the gap tracks the class limit")
fig.tight_layout(pad=0.4)
for ext in ("pdf", "png"):
    (ROOT / "paper" / "figs").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "paper" / "figs" / f"fig_sharp_cell.{ext}", dpi=180)
print("saved paper/figs/fig_sharp_cell.{pdf,png}")
print("deltas:", deltas, "\nclass_limit:", [f"{e:.4f}" for e in class_limit])
