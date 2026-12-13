# Artifact-Reconciliation Manifest

Every reported number is asserted against a run artifact in `outputs/`.
This manifest maps each figure, table and headline quantity of the paper to
its artifact; per-split/per-seed records are in
`outputs/per_seed_records_v08.csv`. Spot-check values listed below were
re-verified against the artifacts at packaging time.

## Main paper

| Paper location | Quantity | Artifact | Spot-checked value |
|---|---|---|---|
| Fig 1(a) | LP minimax 8.7e-3 vs rational 4.2e-4 (20.8x) | recomputed by `scripts/make_sep_money_fig.py` (LP + BRASIL/AAA witness) | poly 8.734e-3, rat 4.195e-4, 20.82x |
| Fig 1(b) | three-N-tier LP curves, 6e-6 agreement, floors B<=8/13/17 | `outputs/b1_bigN_lp.json` (`rows`) | tiers N=3e5/7e5/1.25e6 |
| Fig 2 + Remark 2 | collapse curve; 83% at 16 eigenvalues; first 99% at N=384 | `outputs/discrete_sep_check.json` (EB family; bit-equal guard in `make_collapse_fig.py`) | N=384: 99.66%; N=512: 98.33% (non-monotone) |
| Fig 3 | baseline dial (ARMA/Cayley/ERGNN-style/GPR vs head) | inputs listed at top of `scripts/make_baselines_fig.py` | delta=0.06: rational 0.999, ERGNN-style 0.96, Cayley 0.864 |
| Fig 4 | dial AUC + class-limit tracking | `outputs/campaign_summary.json`, `outputs/b2_threshold_sweep.json`, `outputs/plugin_sharp_cell.json` | class limit 0/0.0002/0.031/0.186 |
| Sharp-cell numbers | Rat-GPR 0.9991 vs GPR 0.8338 (+16.5), Rat-Bern 0.9988 vs Bern 0.8829 (+11.6), 3 seeds | `outputs/campaign_summary.json` | groups ('sharp','minesweeper','gauss',0.06,...) |
| Abstract collapse range | 11.9–16.7 (ten seeds) | ten-seed table artifacts (App L; `outputs/units_r6/`) | +16.69 [16.24,17.14], +11.88 [11.50,12.23] |
| Ablations (b) | 0.972 at eps=0.2, delta=0.06 | `outputs/campaign_summary.json` | groups ('sharp','minesweeper','gauss',0.06,'rational','eps0.2')/mean = 0.9721 |
| Robustness (label noise) | 10%/20% of training and validation labels flipped, clean test labels, delta=0.06, 3 seeds: rational 0.997/0.994 vs GPR-GNN 0.832/0.823 | `outputs/night_noise_clean.json` (`python scripts/night_ablations.py --mode noise_clean`) | rational 0.9974 / 0.9937; gpr 0.8320 / 0.8231 |
| Abstract + Fig 4 caption (class vs optimization) | degree-12 class caps AUC at 0.950 in a fixed-feature mean-field model (about 5 of the 11.9–16.7 points); JacobiConv / ChebNetII reach 0.93 | `outputs/bridge_sweep_v2.json` (`auc_max`), `outputs/r7_collapse.json` | 0.94979; 0.9302 / 0.9278 |
| Table 1 | all 32 cells + stds | `outputs/per_seed_records_v08.csv` | GPR x Mine 0.8983; rational x Mine 0.9011 |
| Efficiency (trainer protocol) | 0.34 / 0.24 (1.4x) / 1.38 s per step, Roman-empire | `outputs/plugin_host_matvec.json` (`rows[].sec_per_step`) | 0.3436 / 0.2381 / 1.3823 |
| Efficiency (Tolokers GMRES) | 1.07 vs 0.78 s (1.4x); 65x fill; 340 s/pole | `outputs/microbench_tolokers_gmres.json` | e2e 1.0745 / 0.7752; fill 64.9; factor 339.6 s |
| Limitations (cycles) | 1.3x at N=7e5 | `outputs/r6_timing.json` (`cov7e5_sec_per_step_by_resp`) | rational 2.694 vs gpr 2.107 |
| Limitations (GPU) | 2–27x vs 100–230x; 10^2–3x10^4x (float64) | `outputs/microbench_gpu.json`, `outputs/microbench_gpu_run1.json` (per-step ratios; script `scripts/microbench_gpu.py`), `outputs/cluster_smoke_gpu.json` (GPU GMRES smoke) | Roman 27,500x; Tolokers 196x; dense LU 4.1 GB |

## Technical appendix

| Location | Quantity | Artifact | Spot-checked value |
|---|---|---|---|
| App B | LP certificate protocol | implemented in figure/LP scripts (HiGHS) | — |
| App D breakdown | microbench operator decomposition 0.09 + 0.14 s | `outputs/microbench_solvers.json` (`per_step_factor_s`, `per_step_solve_s`) | 0.0943 + 0.1412 |
| App D / App O retired claim | 10-step microbench e2e 0.495 vs 0.827 (different machine; not comparable with trainer) | `outputs/microbench_solvers.json` (`e2e_s_per_step`) | rational 0.495, gpr 0.8267 |
| App H Remark H.4 | E_{2n}(|x|) > [4(1+sqrt2)(2n-1)]^{-1} for 2n=2..224 (through the B*~224 crossover); min ratio 1.207 at 2n=2 | `outputs/bernstein_lp_check.json`; script `scripts/verify_bernstein_bound.py` | min ratio 1.2071; E_2 = 1/8 to within 1e-9 (grid can only lower); 96*E_96 = 0.2801 |
| App I sweep | 19 diagnostic cells; both SHARP fails | `outputs/diag_*.json`, `outputs/cluster_diag/`, `outputs/r1_g0_diagnosis.json`, `outputs/duel_summary.json` | Roman delta=-0.0062; YelpChi-rur +0.0003 |
| App G gates | two-sided margin bound on y_1; schedule crossover at odd m=27->29; non-attainment under the floor schedule | `scripts/n2_checks/eps_class_gate.py` (m=5..61), `scripts/n2_checks/eps_class_gate_margin.py` (odd m=5..201, m in {1000,2931}); certified digits printed in-run | — |
| App J bridge | sweep + anti-order + worlds | `outputs/bridge_sweep_v2.json`, `outputs/c3prime_antiorder_gate.json`, `outputs/bridge_delocal_worlds.json`; gates `scripts/n2_checks/bridge_sweep_v2.py`, `bridge_delocal_worlds.py`, `bridge_delocal_real.py`, `bridge_delocal_ceiling_real.py`, `l1_median_flip_lemma_check.py`, `l2_imbalance_lemma_gate.py`, `c3prime_antiorder_gate.py` | — |
| App K | theorem-scale run, +18.0 pts, p=4.8e-11 | `outputs/units_r6/` (cov7e5 units) + `outputs/r6_timing.json` | per-seed diffs in [17.89,18.04] |
| App K FFT/dense label parity | 1.2e-13 max abs diff (independent eigh 3.6e-15), 0 label flips, safety factor >= 3.6e7 at n=1e4 | `outputs/fft_label_equiv.json`; script `scripts/n2_checks/fft_label_equiv_gate.py` | n=1e3: 1.249e-13 / 3.608e-15; n=1e4 safety 3.617e7 |
| App L ten-seed | +16.69 / +11.88 CIs | `outputs/units_r6/` aggregation | CI [16.24,17.14] / [11.50,12.23] |
| App L strongest bases | JacobiConv 0.9302 / ChebNetII 0.9278 at delta=0.06 (gaps 6.8–7.1) | `outputs/r7_collapse.json` | rational 0.9986 |
| App M | official-architecture TOST cells | `outputs/r2_summary.json`, `outputs/r2_norelu_stats.json`, `outputs/r2_gpr_native.json` | — |
| App N | environments | `outputs/hardware_specs.json` (hostnames redacted) | — |
| App O Table 12 | compute-matched sweep | `outputs/units_r4/r4_summary.json` | BernNet K=32: 0.9526 |
| App O Table 13 | Specformer upper bound | `outputs/units_r5/r5_summary.json` | gap <= 0.12 pt |
| App O LP caliber | (poly LP)*K flat at 0.21/0.26 through K=96 | `outputs/units/` manifest family + LP scripts | — |

Numbers marked "—" are file-level mappings; open the artifact for the cell
values (each JSON is self-describing).
