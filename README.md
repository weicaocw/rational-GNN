# rational-GNN

Code and technical appendix for

> Wei Cao, Rachid Hedjam, Jun-Peng Zhu, Bessam Abdulrazak.
> "When Polynomial Filters Fail: A Root-Exponential Rational–Polynomial
> Separation on Finite Graph Spectra." In *Proceedings of the AAAI
> Conference on Artificial Intelligence (AAAI-27)*, 2027.

**Technical appendix:** [`appendix.pdf`](appendix.pdf) (Appendices A–O:
deferred proofs, protocols, and the additional experiments the paper refers
to). The appendix section names used below refer to this file.

This repository contains the rational filter head implementation, the scripts that
produce every figure and table of the paper, and the run artifacts each reported
number is asserted against. `MANIFEST.md` maps every figure, table and headline
number to its artifact file.

Everything the paper calls a *class limit*, *LP certificate*, or *exact minimax
value* is training-free and recomputable from a spectrum alone, so the central
claims can be checked in minutes without a GPU and without retraining anything.

---

## 1. Requirements

| | |
|---|---|
| Python | 3.10 – 3.12 |
| Core packages | `numpy>=1.26,<2.0`, `scipy>=1.15,<1.16`, `matplotlib>=3.8`, `torch>=2.2` |
| High-precision gates | `mpmath>=1.3` (only for the certificate gates under `scripts/n2_checks/`) |
| Optional (only for loading real graph datasets) | `torch_geometric`, `ogb` |
| Hardware | CPU only. No GPU is required or used; all timings in the paper are CPU, float64. |
| Disk | ~50 MB for this repository; real-graph datasets download separately on first use. |

`scipy<1.16` is pinned deliberately: the LP-based exact-minimax certificates are
compared bit-for-bit against frozen artifacts, and the HiGHS wrapper changed
behaviour in 1.16.

## 2. Setup

```bash
python -m venv .venv && source .venv/bin/activate     # or conda, or uv
pip install -e .                                      # installs src/aaa_gnn + pinned deps
```

If you prefer not to install the package, add `src/` to the path instead:

```bash
export PYTHONPATH=$PWD/src:$PWD/scripts
```

Sanity check (should print the module path and exit 0):

```bash
python -c "import aaa_gnn, aaa_gnn.filters.pole_residue as pr; print(pr.__file__)"
```

## 3. Reproducing the results

Run everything from the repository root. Scripts write into `outputs/` and
`paper/figs/`, and create those directories if needed.

### 3.1 Fastest end-to-end check (~2 minutes, no data download)

```bash
python scripts/verify_bernstein_bound.py
```

Independently certifies the explicit lower bound used in Theorem 1,
E_{2n}(|x|) > [4(1+sqrt2)(2n-1)]^{-1}, by solving an exact discrete-minimax LP
on a 20001-point Chebyshev grid for every even degree 2n = 2 … 224.

**How to read it.** The last line should report `all certified: True` with
`min ratio 1.2071 at 2n=2`. Two self-checks are worth confirming by eye in the
per-degree output: at 2n=2 the LP recovers the classical closed form
E_2(|x|) = 1/8 (to 1e-9 — the grid can only *lower* the value, so the
certificate direction is safe), and 96·E_96 = 0.2801 reproduces the Bernstein
constant β = 0.2802…. Artifact: `outputs/bernstein_lp_check.json`.

### 3.2 Main-paper figures (~5 minutes, no data download)

```bash
python scripts/make_sep_money_fig.py     # Figure 1  (kink separation + LP decay)
python scripts/make_collapse_fig.py      # Figure 2  (density hypothesis / interpolation collapse)
python scripts/make_baselines_fig.py     # Figure 3  (rational-family baselines)
python scripts/make_sharp_cell_fig.py    # Figure 4  (sharpness dial + class-limit tracking)
python scripts/make_campaign_figs.py     # Appendix figures (3x3 grid, ablations, budget/scale)
```

**How to read them.**

- **Figure 1(a)** recomputes both witnesses from scratch. The printed line
  `poly err=8.734e-03  rat err=4.195e-04  ratio=20.82x` is the headline
  budget-matched gap at B=17; the polynomial value should sit right at the
  Bernstein prediction βr/16 ≈ 8.8e-3.
- **Figure 2** is guarded: before plotting, the script asserts that the 17
  degree-12 rows it uses are IEEE-754 bit-identical to the frozen
  `outputs/discrete_sep_check.json`. If a run ever drifts, the guard fails
  loudly instead of silently redrawing a different figure.
- **Figure 4(b)** is the important one for the paper's argument: the AUC gain
  rises with the *exact* degree-12 LP class limit (0.0000 → 0.0002 → 0.031 →
  0.186 as δ: 0.5 → 0.06). Where the class limit is ≈0 the polynomial hosts
  reach the ceiling. The class limit does not explain the whole gap: in a
  fixed-feature mean-field model the degree-12 class caps AUC at 0.950 at
  δ=0.06, about 5 of the 11.9–16.7 points; the rest is optimization, since
  JacobiConv and ChebNetII reach 0.93 on the same span.

### 3.3 Recomputing the certificates themselves (~10–30 minutes)

```bash
python scripts/discrete_sep_check.py     # exact discrete-minimax LP on finite spectra
python scripts/b1_bigN_lp.py             # Fig 1(b): three N tiers on cycles
python scripts/b2_threshold_sweep.py     # Fig 2: collapse-to-plateau threshold sweep
```

Add `--mode canary` to `b1_bigN_lp.py` for a fast preregistered spot check; it
prints `poly_disc` and verifies it falls inside the frozen band.

### 3.4 Training experiments (hours; downloads datasets)

These require `torch_geometric` and download the public benchmark graphs on
first use.

```bash
python scripts/plugin_sharp_cell.py      # sharpness dial, rational head vs hosts
python scripts/graph_filter_task.py      # spectral filter-fitting on real graphs
python scripts/anomaly_filter_task.py --dataset amazon    # anomaly/fraud task
python scripts/sharpness_sweep.py        # synthetic sharpness sweep
python scripts/ablation_a1_init.py       # AAA vs random pole initialization
python scripts/night_ablations.py --mode noise_clean   # label-noise robustness (~15 min, CPU)
```

Aggregation into the paper's tables:

```bash
python scripts/aggregate_r5.py   # Appendix O: Specformer empirical upper bound
python scripts/aggregate_r6.py   # ten-seed replication / timing table
python scripts/aggregate_r7.py   # Appendix L: strongest-basis collapse
python scripts/duel_stats.py     # Appendix I: preregistered sweep verdicts
python scripts/diag_r1_g0.py     # Appendix I: the G0 sharpness diagnostic
```

### 3.5 Appendix verification gates (`scripts/n2_checks/`)

The numerical gates behind Appendices G, J and K ship under
`scripts/n2_checks/` and print their verdicts directly. These need no data
download (`mpmath` required for the first three):

```bash
python scripts/n2_checks/eps_class_gate.py          # App G: margin/mass/floor, m=5..61
python scripts/n2_checks/eps_class_gate_margin.py   # App G: strong margin + schedule crossover
python scripts/n2_checks/newman_variant_gate.py     # App H companion: variant Newman rate
python scripts/n2_checks/bridge_delocal_worlds.py   # App J: two-world PR counterexample
python scripts/n2_checks/fft_label_equiv_gate.py    # App K: FFT/dense label parity (the
                                                    # paired-t part reads outputs/units_r6/)
```

The remaining Appendix J gates (`bridge_sweep_v2.py`, `bridge_delocal_real.py`,
`bridge_delocal_ceiling_real.py`, `l1_median_flip_lemma_check.py`,
`l2_imbalance_lemma_gate.py`, and the real-spectrum branch of
`c3prime_antiorder_gate.py`) evaluate on Minesweeper's true spectrum and read
`data/eigh_cache/minesweeper.npz`, which is too large to ship. Rebuild it once
(downloads the public dataset, then a one-off dense eigh):

```bash
python -c "import bench_common; bench_common.load_dataset('minesweeper')"
```

`c3prime_antiorder_gate.py` also has a self-contained uniform-grid mode that
needs no cache; the anti-order conclusion does not depend on the cached
spectrum (Appendix J). Frozen verdict artifacts for these gates are already
under `outputs/`, so each can be compared against its shipped output without
rerunning anything.

## 4. Interpreting the results

**The claims are of three different kinds, and they are certified differently.**

1. **Theorem-level claims** (the Ω(1/B) floor and the O(e^{-c√B}) rate) hold at
   the proven constants only from budget B\* ≈ 224 upward; the paper states this
   explicitly. Nothing in this repository is needed to check them beyond
   `verify_bernstein_bound.py`, which pins the one explicit classical constant
   the proof imports.

2. **Deployed-budget separation** is certified *per instance* by exact LP class
   limits, not by the theorem's constants. This is the strongest empirical
   object here: given a graph's spectrum, the LP returns the best achievable
   error of *any* degree-K polynomial, so a trained polynomial host cannot beat
   it. When the paper says the gap "tracks the class limit", the LP curve in
   `outputs/b2_threshold_sweep.json` and `outputs/discrete_sep_check.json` is
   what is being tracked.

3. **Task-level results** are ordinary experimental numbers with seeds and
   error bars. Per-split records for every table cell are in
   `outputs/per_seed_records_v08.csv`.

**Two results are deliberately negative and should reproduce as such.** On the
standard heterophilous benchmarks the rational head *ties* its hosts
(best-to-runner-up within 0.002 per column) — that is the predicted
smooth-regime outcome, not an underperformance. And in the preregistered sweep
over 16 natural-label datasets (`outputs/duel_summary.json`), both tasks the
diagnostic labelled SHARP failed their should-win prediction. Both are reported
in the paper as they are.

**Timing figures use two protocols and they are not interchangeable.** The
300-step trainer protocol (`outputs/plugin_host_matvec.json`) is the one quoted
throughout the paper: 0.34 s vs 0.24 s per full training step on Roman-empire
(1.4×). A separate 10-step operator microbenchmark
(`outputs/microbench_solvers.json`) was measured on a different machine and its
ratios point the other way; the paper discusses this explicitly and quotes only
single-protocol comparisons.

## 5. Layout

```
README.md          this file
MANIFEST.md        paper number -> artifact reconciliation map
pyproject.toml     package metadata and pinned dependencies
src/aaa_gnn/       the rational filter head
                     filters/pole_residue.py   pole-residue module + stability margin
                     filters/chebyshev.py      polynomial baseline
                     init/aaa_init.py          AAA-based initialization
                     solvers/shifted_krylov.py shifted sparse solves (eig-free path)
                     utils/                    graph construction, seeding
scripts/           figure, experiment, certificate and aggregation scripts
  n2_checks/       appendix verification gates (Appendices G, J, K; see 3.5)
outputs/           run artifacts (JSON) and per-split records (CSV)
  units*/          per-unit run records behind the aggregate tables
  cluster_diag/    G0 diagnostic inputs (Appendix I)
```

## 6. Notes

- **Anonymity.** Hostnames, usernames and allocation names have been redacted
  from source comments and artifact metadata. Redaction changes no numeric
  content.
- **Determinism.** Seeds are set explicitly per run; the LP certificates are
  deterministic. Small last-digit differences in wall-clock figures across
  machines are expected; the reported accuracy numbers are not.
- **License.** Released for review. The code will be made publicly available
  upon publication under a license permitting free use for research.
