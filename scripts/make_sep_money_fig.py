"""Fig. 1 money figure: left = polynomials fail vs rational fits at equal budget (qualitative);
right = error-vs-budget curves + theory lines (quantitative).
Data: recomputed directly (exact LP minimax + BRASIL/AAA witnesses); the right panel overlays
outputs/discrete_sep_check.json.
Artifacts: paper/figs/fig_separation.{pdf,png}
Run: uv run --with baryrat --with matplotlib python -W ignore scripts/make_sep_money_fig.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from numpy.polynomial import chebyshev as C
from scipy.optimize import linprog

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# P0 publication-size font fix (internal note §1, replacing the rcParams upscaling of internal note item (1)-10):
# designed natively at publication size -- this figure is promoted to a full-width figure*, so the
# figsize width = \textwidth = 7.0in and the LaTeX side uses width=\textwidth ⇒ scale factor 1.0, i.e.
# nominal font size = published font size, everything >=9pt (AAAI hard lower bound).
# No mathtext inside the figure may carry super/subscripts (0.7× would drop below 9pt): log ticks are
# written in plain text, the Stahl rate is written in exp(...) form, and items such as C_N/10^5 move
# into the caption. Style only; all data is recomputed as before, and before the style change this
# script was verified to reproduce the frozen PNG byte for byte when rerun unchanged (2026-07-10,
# legend error values 8.73e-03/4.20e-04 unchanged).
plt.rcParams.update({
    'pdf.fonttype': 42, 'ps.fonttype': 42,  # AAAI forbids Type 3: embed TrueType (desk-reject FAIL-1, internal note)
    "font.size": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.labelsize": 10, "axes.titlesize": 9.5,
    "legend.fontsize": 9, "axes.linewidth": 0.8,
    "lines.markeredgecolor": "none",  # AAAI requires every line width >=0.5pt: filled markers, killing the zero-width black marker edge (internal note)
})

ROOT = Path(__file__).resolve().parent.parent
R, LAM0 = 0.5, 1.0
I_LO, I_HI = LAM0 - R, LAM0 + R
C0 = (2 ** 0.5 - 1) / 4


def target(lam):
    return np.abs(lam - LAM0)


def poly_minimax_coeffs(x, y, deg):
    t = (x - LAM0) / R
    V = C.chebvander(t, deg)
    n, m = V.shape
    A = np.block([[V, -np.ones((n, 1))], [-V, -np.ones((n, 1))]])
    b = np.concatenate([y, -y])
    cost = np.zeros(m + 1); cost[-1] = 1.0
    res = linprog(cost, A_ub=A, b_ub=b, bounds=[(None, None)] * m + [(0, None)], method="highs")
    return res.x[:-1], float(res.x[-1])


def cycle_eigs(n):
    k = np.arange(n // 2 + 1)
    lam = 1.0 - np.cos(2.0 * np.pi * k / n)
    return lam[(lam >= I_LO) & (lam <= I_HI)]


def main():
    x = cycle_eigs(300_000)
    y = target(x)
    B_SHOW = 17                       # left panel budget: poly K=16 vs rational (m,m)=(8,8)
    K = B_SHOW - 1
    coeffs, e_poly = poly_minimax_coeffs(x, y, K)
    import baryrat
    d = (B_SHOW - 1) // 2
    rat, e_rat = None, None
    for dd in range(d, 1, -1):        # high-order BRASIL may break down; walk down to the best feasible order
        try:
            cand = baryrat.brasil(target, (I_LO, I_HI), dd, tol=1e-4)
            e = float(np.max(np.abs(cand(x) - y)))
            if e_rat is None or e < e_rat:
                rat, e_rat = cand, e
        except Exception:
            continue
    lam_d = np.linspace(I_LO, I_HI, 4000)
    p_d = C.chebvander((lam_d - LAM0) / R, K) @ coeffs

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.9))
    ax = axes[0]
    ax.plot(lam_d, target(lam_d), "k-", lw=2.2, label=r"target $|\lambda-1|$")
    ax.plot(lam_d, p_d, color="#d62728", lw=1.6,
            label=f"best degree-{K} poly (err {e_poly:.2e})")
    ax.plot(lam_d, rat(lam_d), color="#1f77b4", lw=1.6, ls="--",
            label=f"same-budget rational (err {e_rat:.2e})")
    # (1) legend occlusion fix (internal note final review V3): raise the y limit so a blank band is left for the
    # legend, preventing the upper-center legend from covering the left arm of the curve; for the 9pt
    # publication version the limit is raised to 0.80 and the inset pushed down, so the legend does not
    # collide with the inset title. Style only; data untouched.
    ax.set_xlim(I_LO, I_HI); ax.set_ylim(-0.05, 0.80)
    ax.set_xlabel(r"$\lambda$"); ax.set_ylabel("filter response")
    # Publication title, trimmed: the full "equal budget / B=17" wording lives in the caption.
    ax.set_title(f"(a) the kink defeats polynomials ($B{{=}}{B_SHOW}$)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), handlelength=1.4,
              labelspacing=0.15, borderpad=0.2, handletextpad=0.4)  # internal note: raised and tightened, clear of the inset title
    axins = ax.inset_axes([0.36, 0.075, 0.33, 0.26])  # internal note: moved down and flattened so "pointwise error" falls below the lower edge of the legend box
    axins.plot(lam_d, target(lam_d) - p_d, color="#d62728", lw=1)
    axins.plot(lam_d, target(lam_d) - rat(lam_d), color="#1f77b4", lw=1, ls="--")
    axins.axhline(0, color="k", lw=0.6)  # line-width guard: every line in the figure is >=0.5pt
    axins.set_title("pointwise error", fontsize=9, pad=2)  # internal note: font size >=9 and closer to the inset
    # Publication design: inset ticks at 9pt with short plain-text labels (so -0.005 does not eat the 1in-wide
    # inset); the y axis is labelled only at ±5e-3 (0 is conveyed by the baseline), preventing three labels
    # from stacking inside the 0.45in-tall inset.
    axins.set_xticks([0.6, 1.0, 1.4])
    axins.set_yticks([-0.005, 0.005]); axins.set_yticklabels(["-5e-3", "5e-3"])
    axins.tick_params(labelsize=9)

    # === panel (b): overlay of the LP curves for the three N tiers (W3). Data is read strictly from
    # outputs/b1_bigN_lp.json; recomputing the LP here is forbidden (gate PASS, internal note §B1 pre-registered
    # authorization for submission). The exact polynomial LP minimax of the three tiers N∈{3e5,7e5,1.25e6}
    # visually coincides into a single curve (B1 gate: max_floor_spread=6.1e-6 < the 5% line);
    # the solid part of the Thm 1 floor is upgraded to the union of the three tiers, B<=17
    # (gate solid_region_B_max_by_N: 8@3e5 / 13@7e5 / 17@1.25e6); only B>17 stays dashed extrapolation.
    # Following the P0 publication design: 9pt in-place text + plain-text ticks, mathtext without
    # super/subscripts. C_N, the full N values and the origin of 6e-6 remain in the caption.
    b1 = json.load(open(ROOT / "outputs" / "b1_bigN_lp.json"))["rows"]
    N_TIERS = [300_000, 700_000, 1_250_000]
    by_N = {N: sorted((r for r in b1 if r["N"] == N), key=lambda r: r["budget"])
            for N in N_TIERS}
    ax = axes[1]
    for i, N in enumerate(N_TIERS):                    # three tiers overlaid (they coincide into one curve)
        rows = by_N[N]
        Bt = np.array([r["budget"] for r in rows], float)
        ax.semilogy(Bt, [r["poly_disc"] for r in rows], "o-", color="#d62728", ms=4.0,
                    lw=1.4, zorder=4,
                    label="polynomial (exact LP minimax)" if i == 0 else None)
        ax.semilogy(Bt, [r["rat_disc"] for r in rows], "s--", color="#1f77b4", ms=4.0,
                    lw=1.4, zorder=4,
                    label="rational (constructive witness)" if i == 0 else None)
    Bs = np.array([r["budget"] for r in by_N[N_TIERS[0]]], float)   # the budget grid is identical for the three tiers
    floor = C0 * R / (3 * (Bs - 1))
    reg = Bs <= 17.5   # union of the three tiers: N=1.25e6 makes the density hypothesis hold up to K<=16 ⇒ B<=17
    # Post-hoc correction per internal note: the line styles now match the caption / Remark 2 wording
    # "solid where density holds, dashed beyond" (solid/dashed convention) word for word -- the certified
    # segment is truly solid and the extrapolated segment truly dashed (previously both were "k-." dash-dot,
    # distinguished only by shade, contradicting the text). Style only.
    ax.semilogy(Bs[reg], floor[reg], "k-", lw=1.4, zorder=2)
    ax.semilogy(Bs[~reg], floor[~reg], "k--", lw=0.8, alpha=0.45, zorder=2)
    # Publication design: the Stahl rate annotation is written in exp(...) form, killing the e^{...} superscript (0.7× would fall below 9pt).
    ax.semilogy(Bs, 8 * np.exp(-np.pi * np.sqrt((Bs - 1) / 2)), "k:", lw=1, zorder=1)
    # Publication design: reference lines and the three-tier agreement are annotated with 9pt in-place text
    # (a 9pt legend would cover the curves in such a short panel); the two data curves keep the two-line
    # legend at the top right. The coincidence of the three N tiers and their 6e-6 mutual difference are
    # noted faithfully. Data untouched.
    # internal note P0 annotation re-layout. The panel is short and the curves are dense; the only full-width
    # marker-free band is y∈(4.2e-4,3.2e-3).
    # Key trick: annotation zorder is raised above the curves (markers are at zorder 4), otherwise the text
    # is covered by markers and looks smeared/faded; it was verified annotation by annotation that no data
    # marker sits under the white bbox (only thin reference lines cross), so the white background hides
    # lines but never points. Layout: two annotations side by side at y=1e-3 inside the band (their x ranges
    # do not overlap, so they do not cover each other) -- left in black = floor-line label, right in red =
    # tier consistency; below the plateau markers (y<=3.4e-4) two further lines carry the Stahl rate and the
    # density note (0.85 dec spacing, loose). The former "Thm 1 floor solid..." / "1/B extrapolation..."
    # pair overlapped, so per the internal note authorization the redundancy was removed and they were merged
    # into the single short label "Thm 1 1/B floor" -- the solid<=17 / dashed-extrapolation detail is
    # carried by the caption and by the line style (solid -> faded).
    # figsize and font sizes (all 9pt) are unchanged; caption numbers untouched.
    _wbb = dict(facecolor="white", alpha=0.9, edgecolor="none", pad=1)
    _Z = 6
    # (1) floor line label (black), left of the band, x≈4.6→13.6: blue markers at x=9/11/13 above and plateau markers below, neither touches the text
    ax.annotate("Thm 1 $1/B$ floor", xy=(4.6, 1.0e-3), fontsize=9, color="k",
                bbox=_wbb, zorder=_Z)
    # (2) tier consistency (red), right of the band, x≈15→28, same height as (1) but non-overlapping x range; red text on white with zorder above the lines = legible
    ax.annotate("3 $N$ tiers agree to 6e-6", xy=(15.0, 1.0e-3), fontsize=9,
                color="#d62728", bbox=_wbb, zorder=_Z)
    # (3) the Stahl rate moves into the blank below the plateau markers (y=8.5e-5): internal note P1-15 -- the old
    #   mathtext radical (STIXSizeOneSym, nominal 5.86pt) was the only character below 9pt nominal in the whole
    #   submission, so it is replaced by a short label without a radical; the full formula 8exp(-π√m),
    #   m=(B-1)/2 is carried by Thm 2 + Cor 1 in the text. No marker or curve crosses the text at this spot.
    ax.annotate("Stahl sharp rate (Thm 2)", xy=(5.0, 8.5e-5),
                fontsize=9, color="k", zorder=_Z)
    # (4) the density line is pushed near the bottom (y=2.3e-5): the dotted line at "N=0.3..." (>=6e-5) sits
    #   safely above it, removing the crossing; nothing crosses the bottom line, so no bbox is added (avoids a
    #   white box spilling past the right frame line)
    ax.annotate("(density holds; $B\\leq 8/13/17$ at $N{=}0.3/0.7/1.25$M)",
                xy=(3.95, 2.3e-5), fontsize=9, color="k", zorder=_Z)
    ax.set_xlabel("parameter budget $B$"); ax.set_ylabel("sup error on spectrum")
    ax.set_title("(b) algebraic vs root-exponential decay")
    ax.set_ylim(1.8e-5, 0.25)
    # Publication design: plain-text ticks on the log axis (replacing 10^{-k} superscript ticks), minor ticks unlabelled.
    ax.set_yticks([1e-1, 1e-2, 1e-3, 1e-4])
    ax.set_yticklabels(["1e-1", "1e-2", "1e-3", "1e-4"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(loc="upper right", handlelength=1.5, labelspacing=0.2, borderpad=0.25,
              borderaxespad=0.25)
    fig.tight_layout(pad=0.4)
    (ROOT / "paper" / "figs").mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "paper" / "figs" / f"fig_separation.{ext}", dpi=180)
    print(f"left panel: poly err={e_poly:.3e}  rat err={e_rat:.3e}  ratio={e_poly/e_rat:.2f}x")
    print("saved paper/figs/fig_separation.{pdf,png}")


if __name__ == "__main__":
    main()
