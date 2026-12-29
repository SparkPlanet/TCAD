# DORAX Results & Paper Artifact Index

Every table and figure in `TCAD_DORAX/main.pdf` maps directly to archived JSON artifacts in this repository. Run `python experiments/scripts/verify_paper_tables.py` to print and verify all DORAX tables from disk without invoking SPICE.

---

## 1. Benchmark Suite & Golden MC References (Table I)

Manifest: [`benchmarks/cases/manifest.json`](benchmarks/cases/manifest.json) | Raw MC summaries: `results/mc_golden/<case>/`

| Circuit | Domain | $d$ | Dir. | Threshold $\tau$ | Ref. MC | Golden $P_f$ ($\pm$SE) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `sram18` | Memory (6T cell) | 18 | $>$ | `1.731e-1` V | $5.0\times 10^6$ | $(5.22 \pm 0.32)\times 10^{-5}$ |
| `sram243` | Memory (81-MOS SRAM) | 243 | $>$ | `1.085e-5` V | $5.0\times 10^6$ | $(5.95 \pm 0.35)\times 10^{-5}$ |
| `sram1203` | Memory (401-MOS OpenYield 1×1) | 1203 | $>$ | `1.171e-4` V | $5.0\times 10^6$ | $(5.27 \pm 0.32)\times 10^{-5}$ |
| `ota5_joint3m` | Multi-spec Analog (5T OTA) | 15 | $>$ | `1.0` | $2.0\times 10^6$ | $(1.64 \pm 0.09)\times 10^{-4}$ |
| `strongarm30` | Nonlinear Mixed-Signal (10T Latch) | 30 | $<$ | `-9.304e-1` V | $4.0\times 10^5$ | $(7.83 \pm 0.44)\times 10^{-4}$ |
| `bgr24_band` | Two-sided Reference (8T CMOS) | 24 | $>$ | `350.0` mV | $1.0\times 10^6$ | $(2.95 \pm 0.17)\times 10^{-4}$ |

---

## 2. Main Comparison — DORAX Seed 46 (Tables II & III)

Archived summaries: `results/cpu_runtime_bench/<case>/cpu_seed46/summary.json` (identical bit-exact DORAX seed 46 runs).

| Circuit | $\hat{P}_f$ | Rel. Err. | \#SPICE (Train + Post) | Speedup ($\mathrm{FOM}=0.1$ MC) |
| :--- | :---: | :---: | :---: | :---: |
| `sram18` | $5.27\times 10^{-5}$ | **0.9%** | **1,240** (1,024 + 216) | **1545×** |
| `sram243` | $5.85\times 10^{-5}$ | 1.7% | **1,240** (1,024 + 216) | **1355×** |
| `sram1203` | $5.04\times 10^{-5}$ | 4.4% | **2,392** (2,048 + 344) | **793×** |
| `ota5_joint3m` | $1.54\times 10^{-4}$ | 6.0% | **1,672** (1,024 + 648) | **365×** |
| `strongarm30` | $7.69\times 10^{-4}$ | 1.7% | **1,776** (1,024 + 752) | **71.9×** |
| `bgr24_band` | $2.76\times 10^{-4}$ | 6.6% | **1,456** (1,024 + 432) | **233×** |

---

## 3. Controlled Dimensional Scaling Probe (Section IV-C, Fig. 7)

- Script: [`experiments/scripts/run_dim_scaling_probe.py`](experiments/scripts/run_dim_scaling_probe.py)
- Plotter: [`paper_assets/scripts/plot_dim_scaling_probe.py`](paper_assets/scripts/plot_dim_scaling_probe.py)
- Data: [`results/dim_scaling_probe/dim_scaling_probe.json`](results/dim_scaling_probe/dim_scaling_probe.json)

---

## 4. Progressive Comparison With Classical Line Sampling (Section IV-D, Table IV)

- Script: [`experiments/scripts/run_d9_progressive_study.py`](experiments/scripts/run_d9_progressive_study.py)
- Data: [`results/d9_progressive/d9_summary.json`](results/d9_progressive/d9_summary.json)
- Evaluates L0 (Classical LS: origin FD-HL-RF + per-line root finding) → L1 (+ 4-probe residual) → L2 (+ surrogate Top-$K$ axis) → L3 (Full DORAX) across 5 CRN-paired seeds (`42–46`) on `ota5_joint3m`, `strongarm30`, `bgr24_band`, and `sram1203`.

---

## 5. Component Ablation Study (Section IV-E, Table V)

- Script: [`experiments/scripts/run_ablation_full_matrix.py`](experiments/scripts/run_ablation_full_matrix.py)
- Data: [`results/ablation_full_5seed/full_matrix_summary.json`](results/ablation_full_5seed/full_matrix_summary.json)
- Variants across 5 CRN-paired seeds (`42–46`): `full`, `no_mis` (w/o 1D MIS Residual), `no_topk` (w/o Top-$K$ Orientation), `no_hlrf` (w/o iHL-RF & Axis Refresh), `no_comp` (w/o Complement Discovery).

---

## 6. Ten-Seed Robustness Study (Section IV-F, Fig. 8)

- DORAX runner: [`experiments/scripts/run_robustness_bcdis_10seed.py`](experiments/scripts/run_robustness_bcdis_10seed.py)
- Plotter: [`paper_assets/scripts/plot_robustness_10seed.py`](paper_assets/scripts/plot_robustness_10seed.py)
- Archived DORAX 10-seed runs: `results/robustness_5seed/bcdis_10seed/` (60/60 convergence, 0/60 failures)
- Unified 9-method plotting summary: [`results/robustness_5seed/unified_10seed_robustness.json`](results/robustness_5seed/unified_10seed_robustness.json)

---

## 7. Pure-CPU Runtime Breakdown (Section IV-G, Table VI)

- Script: [`experiments/scripts/run_cpu_runtime_benchmark.py`](experiments/scripts/run_cpu_runtime_benchmark.py)
- Data: [`results/cpu_runtime_bench/cpu_runtime_summary.json`](results/cpu_runtime_bench/cpu_runtime_summary.json)
- Highlights: `sram1203` ($d=1203$) completes end-to-end on CPU in `77.2 min` with `10.1%` post-training algorithmic share (`38.65 s` vs. `345.68 s` SPICE).

---

## 8. Paper Figure Index

| Figure | Description | Generator Script | Output PDF |
| :--- | :--- | :--- | :--- |
| Fig. 1 | Motivation: full-$d$ IS collapse vs. surrogate/hybrid failure | `paper_assets/scripts/plot_fig_intro_motivation.py` | `TCAD_DORAX/figs/fig_intro_motivation.pdf` |
| Fig. 2 | Four-stage DORAX pipeline overview | `paper_assets/scripts/plot_fig_overview.py` | `TCAD_DORAX/figs/fig_m0_overview.pdf` |
| Fig. 3 | Stage 1 device-structured surrogate architecture | `paper_assets/scripts/plot_fig_surrogate_arch.py` | `TCAD_DORAX/figs/fig_m0_surrogate_arch.pdf` |
| Fig. 4 | Stage 3 90D four-mode toy example (Case M2) | `mechanism_study/plot_all_figures.py` | `TCAD_DORAX/figs/fig_m3_c3_multimodal_voronoi.pdf` |
| Fig. 5 | Stage 4 orthogonal 1D axial slicing ($w_\perp \equiv 1$) | `paper_assets/scripts/plot_fig_axial_stat.py` | `TCAD_DORAX/figs/fig_m1_c1_axial_unbiased.pdf` |
| Fig. 6 | Benchmark circuit topologies | `paper_assets/scripts/plot_fig_circuits.py` | `TCAD_DORAX/figs/fig_exp_circuits.pdf` |
| Fig. 7 | Controlled 3-way dimensional scaling probe (ESS & FOM) | `paper_assets/scripts/plot_dim_scaling_probe.py` | `TCAD_DORAX/figs/fig_exp_dim_scaling.pdf` |
| Fig. 8 | Ten-seed cross-domain robustness (Error & \#SPICE) | `paper_assets/scripts/plot_robustness_10seed.py` | `TCAD_DORAX/figs/fig_exp_robustness_10seed.pdf` |
