# DORAX: Device-Guided Orthogonal Ray-Axial Yield Estimation for High-Dimensional Multimodal Circuits

Official implementation, self-contained FreePDK45 SPICE benchmarks, experiment drivers, figure scripts, and Overleaf-ready IEEE TCAD manuscript for **DORAX**.

> **Docs**: Algorithm & mathematical derivations → [`ARCHITECTURE.md`](ARCHITECTURE.md) | Complete Table/Figure artifact index → [`RESULTS.md`](RESULTS.md) | Overleaf manuscript → [`TCAD_DORAX/`](TCAD_DORAX/) | Chinese companion → [`paper_zh/DORAX_TCAD_zh.pdf`](paper_zh/DORAX_TCAD_zh.pdf)

---

## 1. Repository Layout

```text
TCAD/
├── README.md                     # Setup & end-to-end reproduction guide
├── ARCHITECTURE.md               # Four-stage DORAX algorithm & mathematical summary
├── RESULTS.md                    # Table I–VI and Fig. 1–8 artifact & command index
├── requirements.txt              # Python dependencies
│
├── TCAD_DORAX/                   # Overleaf-ready IEEE TCAD English manuscript (14 pp., 49 refs)
│   ├── main.tex                  # Main entry
│   ├── doc/                      # abstract, intro, prelim, method, result, conclusion
│   ├── figs/                     # Pure-vector PDF figures (Figs. 1–8)
│   ├── ref/references.bib        # 49 verified references
│   └── main.pdf                  # Compiled PDF
├── paper_zh/                     # Synchronized Chinese reading companion (.tex + .pdf)
│
├── src/                          # Core DORAX implementation
│   ├── bcdis.py                  # Stages 2–4: Top-K orientation, randomized iHL-RF, complement
│   │                             #   discovery, closed-form Voronoi bounds, 1D MIS residual IS
│   ├── cases.py                  # Unified 6-circuit benchmark loader (benchmarks/cases/manifest.json)
│   └── spice_oracle.py           # Standalone bit-exact parallel ngspice batched alterparam oracle
├── legacy/hoist/                 # Minimal shared Stage 1 backbone & ngspice interface (no baselines)
│   ├── v16_surrogate/            # Stage 1 device-structured local–global interaction surrogate
│   └── baselines/shared/         # Shared CircuitTxtParser & SpiceOracle protocol
│
├── benchmarks/                   # Six self-contained FreePDK45 BSIM4 SPICE benchmarks
│   ├── build_cases.py            # Benchmark manifest & validation helper
│   └── cases/
│       ├── manifest.json         # Single source of truth (thresholds, directions, golden MC refs)
│       ├── sram18/               # d = 18   (6T SRAM cell, reduced OpenYield derivative)
│       ├── sram243/              # d = 243  (81-MOS partial-periphery SRAM derivative)
│       ├── sram1203/             # d = 1203 (401-MOS flattened OpenYield 1x1 SRAM array)
│       ├── ota5_joint3m/         # d = 15   (5T OTA, 3-mode joint gain + I_DD metric)
│       ├── strongarm30/          # d = 30   (10T StrongARM dynamic latch comparator)
│       └── bgr24_band/           # d = 24   (8T CMOS voltage reference, two-sided band)
│
├── experiments/scripts/          # All DORAX reproduction scripts (no external baseline code)
│   ├── verify_paper_tables.py    # Zero-SPICE verifier for Tables I–VI & Section IV-F
│   ├── run_train_surrogate.py    # Stage 1: train device-structured surrogate (N_train = 1024/2048)
│   ├── run_5seed.py              # Main 5-seed DORAX runs (seeds 42–46; seed 46 = Tables II & III)
│   ├── run_robustness_bcdis_10seed.py  # 10-seed DORAX robustness across all 6 circuits (60/60)
│   ├── run_dim_scaling_probe.py  # Controlled 3-way dimensional scaling probe (Section IV-C, Fig. 7)
│   ├── run_d9_progressive_study.py     # Classical LS L0–L3 progressive comparison (Table IV)
│   ├── run_axis_ls_pilot.py      # Classical LS / 1D axial helper routines for D-9
│   ├── check_d9_sram243_checkpoint.py  # Origin-initialized FD-HL-RF helper for D-9
│   ├── run_ablation_full_matrix.py     # 5-seed CRN component ablation study (Table V)
│   ├── run_cpu_runtime_benchmark.py    # Pure-CPU end-to-end runtime benchmark (Table VI)
│   └── run_mc_golden.py          # Direct Monte Carlo golden reference runner (Table I)
│
├── mechanism_study/              # 90D synthetic 4-mode toy example (Case M2, Fig. 4)
├── paper_assets/                 # Vector figure scripts (Figs. 1–8) & 300-DPI PNG previews
└── results/                      # Clean archived DORAX checkpoints, MC refs, and paper JSONs
```

> **Note on baselines**: Third-party baseline implementations and raw baseline logs are excluded from this repository to keep the release clean, lightweight, and focused on DORAX. Archived summary statistics needed to re-plot Fig. 8 are stored in `results/robustness_5seed/unified_10seed_robustness.json`.

---

## 2. Environment Setup

### System Prerequisites
- Linux with **`ngspice` 42** (BSIM4 FreePDK45 support; run with `OMP_NUM_THREADS=1`).
- Python 3.9–3.12 and `pip`.
- TeX Live (`pdflatex`, `bibtex`, and `xelatex` for the Chinese companion) to rebuild the paper PDFs.

### Python Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

All commands below assume you run from the repository root with:
```bash
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NGSPICE_NUM_THREADS=1
```

---

## 3. Quick Verification (No SPICE Required)

Verify every DORAX number reported in **Tables I–VI** and **Section IV-F** directly from the archived JSON outputs:
```bash
python experiments/scripts/verify_paper_tables.py
```

---

## 4. Reproducing All Experiments

### 4.1 Stage 1 Surrogate Training (Optional — Frozen Checkpoints Included)
Pre-trained Stage 1 checkpoints (`results/main/<case>/v16.pth`) and training labels (`train.sdat`) are included for immediate Stages 2–4 reproduction. To retrain from scratch with real SPICE labels ($N_{\text{train}} = 1{,}024$, or $2{,}048$ on `sram1203`):
```bash
python experiments/scripts/run_train_surrogate.py --workers 8
```

### 4.2 Main Comparison (Tables II & III, Seed 46) and 5-Seed Evaluation
```bash
python experiments/scripts/run_5seed.py --seeds 42 43 44 45 46 --workers 8
```
Single-seed matched results (`seed 46`) correspond to **Tables II & III**; 5-seed means (`seeds 42–46`) align with **Tables IV & V**.

### 4.3 Controlled Dimensional Scaling Probe (Section IV-C, Fig. 7)
```bash
python experiments/scripts/run_dim_scaling_probe.py --workers 8
python paper_assets/scripts/plot_dim_scaling_probe.py
```

### 4.4 Progressive Comparison With Classical Line Sampling (Section IV-D, Table IV)
```bash
python experiments/scripts/run_d9_progressive_study.py --workers 8
```

### 4.5 Component Ablation Study (Section IV-E, Table V)
```bash
python experiments/scripts/run_ablation_full_matrix.py --workers 8
```

### 4.6 Ten-Seed Robustness Across All Six Circuits (Section IV-F, Fig. 8)
```bash
python experiments/scripts/run_robustness_bcdis_10seed.py --seeds 42 43 44 45 46 47 48 49 50 51 --workers 8
python paper_assets/scripts/plot_robustness_10seed.py
```

### 4.7 Pure-CPU End-to-End Runtime Breakdown (Section IV-G, Table VI)
```bash
CUDA_VISIBLE_DEVICES="" python experiments/scripts/run_cpu_runtime_benchmark.py --workers 8
```

### 4.8 Synthetic 90D Four-Mode Toy Example (Section III-D, Fig. 4)
```bash
python mechanism_study/run_mechanism_5seed.py
python mechanism_study/plot_all_figures.py
```

### 4.9 Golden Direct Monte Carlo References (Table I)
> **Warning**: Full golden MC (`4e5`–`5e6` SPICE calls per circuit) requires multi-day compute on `sram1203`. Pass `--out-dir /tmp/mc_smoke` for small smoke tests so archived references under `results/mc_golden/` are not overwritten.
```bash
python experiments/scripts/run_mc_golden.py --case ota5_joint3m --n 2000 --workers 8 --out-dir /tmp/mc_smoke
```

---

## 5. Regenerating Paper Figures & Compiling the Manuscript

### Figures (Figs. 1–8)
```bash
python paper_assets/scripts/plot_fig_intro_motivation.py   # Fig. 1
python paper_assets/scripts/plot_fig_overview.py           # Fig. 2
python paper_assets/scripts/plot_fig_surrogate_arch.py     # Fig. 3
python mechanism_study/plot_all_figures.py                 # Fig. 4
python paper_assets/scripts/plot_fig_axial_stat.py         # Fig. 5
python paper_assets/scripts/plot_fig_circuits.py           # Fig. 6
python paper_assets/scripts/plot_dim_scaling_probe.py      # Fig. 7
python paper_assets/scripts/plot_robustness_10seed.py      # Fig. 8
```

### English IEEE TCAD Manuscript (`TCAD_DORAX/main.pdf`)
```bash
cd TCAD_DORAX
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

### Chinese Reading Companion (`paper_zh/DORAX_TCAD_zh.pdf`)
```bash
cd paper_zh
xelatex DORAX_TCAD_zh.tex && xelatex DORAX_TCAD_zh.tex
```
