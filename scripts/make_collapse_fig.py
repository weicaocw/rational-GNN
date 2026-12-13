r"""Rebuild script for paper Fig 2 (fig_collapse) -- P0 camera-ready font-size root fix (internal note sec.1).

Background: the frozen fig_collapse.{pdf,png} (the K=12 E-B collapse-to-plateau curve) was
produced by one-off code and no generating script was kept in the repo, so the previous
rcParams enlargement pass (internal note item 1-10) missed this figure. This script rebuilds the
single-curve K=12 version from the E-B curve family in outputs/b2_threshold_sweep.json
(B2 campaign, internal note sec.3); the default is the zero-risk option: same layout and same
data as the frozen Fig 2.

Data guard (bit-identity proof, asserted at run time):
  the 17 rows with K=12 in b2_threshold_sweep.json["EB_family"] must be bit-for-bit
  (IEEE-754 bit) equal to the frozen source discrete_sep_check.json["EB"] (the data behind
  the frozen Fig 2, K_FIX=12) on all four fields N / eigs_in_window / poly_disc /
  frac_of_cont. The b2 canary mode already verified "reproduces the frozen E-B rows bit for
  bit" when it was run; this re-asserts it on every plot, so the regenerated figure can
  never silently drift from the frozen artifact.

Camera-ready design: single-column figsize width = \columnwidth = 3.3125in, and
width=\columnwidth on the LaTeX side => scale factor 1.0, so nominal font sizes are the
final printed sizes, all >= 9pt (AAAI hard minimum); the log x axis uses plain-text ticks
(10/100/1k/10k/100k) to avoid mathtext superscripts (0.7x would drop them below 9pt); all
line widths >= 0.5pt.

Artifacts: paper/figs/fig_collapse.{pdf,png}
Run: uv run python scripts/make_collapse_fig.py
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    'pdf.fonttype': 42, 'ps.fonttype': 42,  # AAAI forbids Type3: embed TrueType (desk-reject FAIL-1, internal note)
    "font.size": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.labelsize": 10, "axes.titlesize": 10,
    "legend.fontsize": 9, "axes.linewidth": 0.8,
    "lines.markeredgecolor": "none",  # AAAI requires all line widths >= 0.5pt: filled markers, no 0-width black edge (internal note)
})

ROOT = Path(__file__).resolve().parent.parent
K_FIX = 12
FIELDS = ("N", "eigs_in_window", "poly_disc", "frac_of_cont")


def bits(x: float) -> bytes:
    return struct.pack("<d", float(x))


def main() -> None:
    fam = json.load(open(ROOT / "outputs" / "b2_threshold_sweep.json"))["EB_family"]
    rows = sorted((r for r in fam if r["K"] == K_FIX), key=lambda r: r["N"])
    frozen = sorted(json.load(open(ROOT / "outputs" / "discrete_sep_check.json"))["EB"],
                    key=lambda r: r["N"])
    # ---- frozen guard: refuse to emit the figure unless the data is bit-for-bit
    #      identical to the frozen Fig 2 data ----
    assert len(rows) == len(frozen) == 17, (len(rows), len(frozen))
    for a, b in zip(rows, frozen):
        for f in FIELDS:
            assert bits(a[f]) == bits(b[f]), (f, a["N"], a[f], b[f])
    print(f"[guard] EB_family K={K_FIX}: {len(rows)} rows are bit-for-bit identical to the "
          f"frozen discrete_sep_check.json[EB] on {FIELDS} (IEEE-754 bit-equal)")

    N = [r["N"] for r in rows]
    pct = [100.0 * r["frac_of_cont"] for r in rows]

    fig, ax = plt.subplots(figsize=(3.3125, 1.62))
    ax.semilogx(N, pct, "o-", color="#1f77b4", ms=4, lw=1.6)
    ax.axhline(100.0, color="k", ls=":", lw=0.8)
    ax.set_xlabel("cycle size $N$")
    # Wrapped onto three lines: a single-line "discrete / continuous" is ~1.67in once
    # rotated, exceeding the 1.62in figure height, so the top edge clips off the "us".
    # Three lines keep the longest at "continuous" (well under the height); font size and
    # figsize are unchanged.
    ax.set_ylabel("discrete /\ncontinuous\nerror (%)")
    # plain-text log ticks (instead of 10^{k} superscript ticks); minor ticks unlabelled
    ax.set_xticks([10, 100, 1_000, 10_000, 100_000])
    ax.set_xticklabels(["10", "100", "1k", "10k", "100k"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks([0, 50, 100])
    # annotation text copied verbatim from the frozen version (position nudged for the new
    # layout; two lines, 9pt)
    ax.annotate("$\\leq K{+}1$ eigenvalues:\nexact interpolation (0%)",
                xy=(78, 6), fontsize=9)
    fig.tight_layout(pad=0.4)
    (ROOT / "paper" / "figs").mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "paper" / "figs" / f"fig_collapse.{ext}", dpi=180)
    print("saved paper/figs/fig_collapse.{pdf,png}")
    print("curve (N, %):", [(n, round(p, 2)) for n, p in zip(N, pct)])


if __name__ == "__main__":
    main()
