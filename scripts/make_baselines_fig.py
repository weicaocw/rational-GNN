"""Required fix #1: full δ-dial figure for the rational-family baselines
(ARMA/ARMA-T2/Cayley/ERGNN vs GPR/Bern/rational)."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
# P0 camera-ready font-size root fix (internal note sec.1, replaces the rcParams enlargement of
# internal note item 1-10): design natively at the final print size -- figsize width =
# \columnwidth = 3.3125in with width=\columnwidth on the LaTeX side => scale factor 1.0, so
# nominal font sizes are the printed sizes, all >= 9pt (AAAI hard minimum). Log-axis ticks
# switched to FixedLocator + plain-text labels to avoid mathtext superscripts (a superscript
# at 0.7x would fall below 9pt). Style only; the data is untouched (before the style change
# this script was verified to re-run byte-identical to the frozen PNG, 2026-07-10).
plt.rcParams.update({
    'pdf.fonttype': 42, 'ps.fonttype': 42,  # AAAI forbids Type3: embed TrueType (desk-reject FAIL-1, internal note)
    "font.size": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.labelsize": 10, "axes.titlesize": 10,
    "legend.fontsize": 9, "axes.linewidth": 0.8,
    "lines.markeredgecolor": "none",  # AAAI requires all line widths >= 0.5pt: filled markers, no 0-width black edge (internal note)
})
ROOT=Path(__file__).resolve().parent.parent
# Frozen-snapshot guard for the paper (frozen v1.0, 2026-07-03): read only the units that
# already existed at the freeze point; later campaigns (p5/p6/p7/p8, en4, armaTn, some
# without a cfg key) must not enter the frozen figure.
# Guard semantics: prefer the frozen manifest shipped with the code,
# scripts/units_frozen_manifest.txt (a content-based criterion, still correct after a fresh
# clone); if the manifest is missing, fall back to the mtime criterion (valid only on the
# original machine; on a fresh clone it selects the empty set). The manifest was frozen once
# from the mtime criterion on the original machine, so both criteria select the same file set.
# Verified: re-rendering with only this guard added is byte-identical to the frozen PNG
# (checked during the item 1-10 fix).
import os, time
_FREEZE=time.mktime(time.strptime("2026-07-03 08:10:00","%Y-%m-%d %H:%M:%S"))
_MANIFEST=ROOT/"scripts/units_frozen_manifest.txt"
if _MANIFEST.exists():
    _frozen=set(_MANIFEST.read_text().split())
    _keep=lambda f: f.name in _frozen
else:
    _keep=lambda f: os.path.getmtime(f)<_FREEZE
rows=[json.load(open(f)) for f in (ROOT/"outputs/units").glob("*.json") if _keep(f)]
rows=[d for d in rows if d["status"]=="ok" and "cfg" in d]
def dial(resp):
    g=defaultdict(list)
    for d in rows:
        c=d["cfg"]
        if c["kind"]=="sharp" and c.get("graph")=="minesweeper" and c.get("target","gauss")=="gauss" \
           and c.get("resp")==resp and not any(k in c for k in ("P","eps","init","noise","negctl","budget")):
            g[c["delta"]].append(d["result"]["auc"])
    return g
D=[0.5,0.25,0.12,0.06]
SPEC={"rational":("#1f77b4","o","rational (ours, 13)"),
      "ergnn":("#9467bd","D","ERGNN-style (32)"),
      "cayley":("#2ca02c","v","CayleyNet (12)"),
      "bernnet":("#ff9896","s","BernNet (13)"),
      "gpr":("#d62728","P","GPR-GNN (13)"),  # filled plus: distinguishable from rational's filled circle (o) in grayscale / for color-blind readers
      "arma":("#ff7f0e","^","ARMA T=8 (13)"),
      "armaT2":("#8c564b","x","ARMA T=2 (13)")}
fig,ax=plt.subplots(figsize=(3.3125,2.2))
for resp,(c,mk,lab) in SPEC.items():
    g=dial(resp); mu=[np.mean(g[d]) for d in D]; sd=[np.std(g[d]) for d in D]
    ax.errorbar(D,mu,yerr=sd,color=c,marker=mk,ms=4.5,lw=1.5,capsize=2.5,label=lab)
ax.set_xscale("log"); ax.invert_xaxis(); ax.set_xlabel(r"band width $\delta$  ($\rightarrow$ sharper)")
# Shift the ylabel down (y=0.42<0.5): the top ")" of the rotated label used to hit the upper
# figure boundary and lose ~5.6pt to clipping; shifting it down brings it inside the figure.
# figsize / font size / axes size are unchanged -- the text is only translated.
ax.set_ylabel("test AUC (5 seeds)", y=0.42)
# Camera-ready design: plain-text ticks at the δ levels (instead of 10^{-1} superscript
# ticks); the in-axes title is dropped (that information lives in the caption).
ax.set_xticks(D); ax.set_xticklabels([str(d) for d in D])
ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
# Legend moved out of the axes to the bottom (7 entries at 9pt do not fit in-axes within a
# 3.31in column), so the blank band at the lower y limit is no longer needed.
handles,labels=ax.get_legend_handles_labels()
fig.legend(handles,labels,loc="lower center",ncol=2,frameon=False,
           columnspacing=0.8,handletextpad=0.4,handlelength=1.6,labelspacing=0.3)
fig.tight_layout(rect=[0,0.285,1,1],pad=0.4)
(ROOT/"paper"/"figs").mkdir(parents=True, exist_ok=True)
for e in ("pdf","png"): fig.savefig(ROOT/"paper"/"figs"/f"fig_baselines.{e}",dpi=170)
print("saved fig_baselines")
# print the δ=0.06 ranking for use in the main text
g06={r:np.mean(dial(r)[0.06]) for r in SPEC}
print("δ=0.06:", {k:round(v,3) for k,v in sorted(g06.items(),key=lambda x:x[1])})
