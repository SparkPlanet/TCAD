# IEEE TCAD Journal-Extension Writing Principles (HOIST $\to$ HOIST-BCDIS)

This document records the structural, stylistic, and experimental writing principles derived from comparing the accepted conference-to-journal reference pair (`DAC24-AdaTimer-final` $\to$ `TCAD-AdaTimer-final`, archived under `example/`) and applied to our IEEE TCAD manuscript (`paper/`).

---

## 1. Core Positioning: Unified, Self-Contained Journal Paper

- **Standalone narrative, not an external patch**: Like `TCAD-AdaTimer-final`, the journal body must read as a **complete, self-contained paper** rather than repeatedly treating the conference version as an opaque external black box.
- **Transparent conference attribution**: State the conference-extension relationship cleanly in the first-page `\thanks` footnote (and in the submission cover letter), and compare directly against the preliminary conference version in a dedicated experimental subsection/table (`Section IV-F`, `Table VI`), rather than fragmenting the methodology into "old vs. patch".
- **Anti-overlap paraphrasing**: Keep the proven narrative skeleton, but rewrite Abstract and Introduction prose thoroughly to maintain low text similarity against the conference paper (reference benchmark: Abstract ~13% similarity, Introduction ~32% similarity).

---

## 2. Target Page & Section Budget (IEEE TCAD Regular Paper)

IEEE TCAD regular papers have a strict **14-page** double-column limit (including figures, tables, references, and author biographies). Published TCAD yield-estimation regular papers typically span **12–14 pages**.

| Section | Reference TCAD (`AdaTimer`) | Our TCAD Target | Current Status (`main.pdf`, 12 pp.) |
|---|---:|---:|---:|
| **Abstract** | ~230 words | 220–280 words | 281 words (Page 1) |
| **I. Introduction** | ~1,065–1,402 words (~1.8 pp.) | 1,200–1,400 words (~1.7–1.9 pp.) | 1,199 words (Pages 1–2) |
| **II. Preliminaries** | ~1,399 words | 650–900 words (~0.9–1.0 pp.) | 681 words (Page 3) |
| **III. Methodology** | ~4,749 words | 3,000–3,800 words (~4.0–4.5 pp.) | 3,147 words (Pages 4–7) |
| **IV. Experiments** | ~1,643 words | 2,800–3,300 words (~3.8–4.2 pp.) | 3,004 words (Pages 8–11) |
| **V. Conclusion + Refs + Bios** | ~162 words + Refs + Bios | ~200 words + 25–30 Refs + Bios | 220 words + 25 Refs (Pages 11–12, room for Bios) |

---

## 3. Section-by-Section Writing Rules

### Abstract (`00_abstract.tex`)
- Present the unified problem, the three core mechanisms (orthogonal 1D axial BCDIS, Top-$K$-guided parallel-line diagnostic + iHL-RF calibration, complement-space closed-loop discovery + Voronoi partitioning), and headline quantitative results across all six circuits in one cohesive paragraph.

### Section I: Introduction (`01_introduction.tex`)
- Open with IEEE journal drop-cap `\IEEEPARstart{P}{rocess}`.
- Structure the literature review into clear, up-to-date streams through **2024–2026**:
  1. Direct Monte Carlo & classical geometric/adaptive IS (`MNIS`, `IBS`, `SSS`, `HSCS`, `AIS`, `ACS`, `Subset Simulation`).
  2. Recent 2023–2024 manifold, all-failure, and variational IS (`OptiMIS`, `EFIAL`, `BEYOND`) — highlighting their shared high-dimensional orthogonal nuisance barrier ($\|u_c\| \approx \sqrt{d-1}$).
  3. Surrogate-assisted & learning-based yield estimation (`LRTA`, `HDBO`, `ELRSM`, `ML-SRAM`, `ASDK`, `Ha et al. TCAD`, `Chen et al. TCAD'26`, and preliminary `HOIST`).
- Explicitly enumerate **three coupled challenges** (`First, ... Second, ... Third, ...`) that map **1-to-1** onto our **three approved core contributions** (C1, C2, C3). Do not dilute with filler contributions.
- Close with a concise six-circuit benchmark/result preview and the standard `"The remainder of this article is organized as follows..."` paragraph.

### Section II: Preliminaries (`02_background.tex`)
- Keep the problem formulation **canonical and normative** (standard EDA notation, **4 core equations only** — never invent unnecessary non-standard formulas).
- Ensure self-contained background prose: (A) High-Sigma Yield Formulation, (B) Monte Carlo Accuracy and FOM, (C) Importance Sampling and High-Dimensional Weight Degeneracy (qualitative geometric motivation), and (D) Yield-Estimation Objective.

### Section III: Methodology (`03_methodology.tex`)
- **Self-contained surrogate backbone (`III-B`)**: Briefly and clearly summarize the device-structured `HOIST V16` local–global interaction surrogate so any TCAD reviewer can understand the entire pipeline without consulting the conference paper.
- **Concise, high-impact equations**: Retain **5 core numbered equations** in Section III (9 numbered equations total across the manuscript): orthogonal 1D likelihood ratio, BCDIS analytic-tail + zero-expectation residual identity, parallel-line tilt dispersion law, complement-space half-space mask, and closed-form Voronoi truncation bound.
- **One intuitive mechanism figure per core contribution**:
  - `Fig. 2` (C1): Isotropic off-axis IS vs. orthogonal 1D axial slicing on a curved surface.
  - `Fig. 3` (C2): Nominal drift $\to$ Top-$K$ tail orientation $\to$ parallel-line dispersion $\to$ damped iHL-RF alignment.
  - `Fig. 4` (C3): 90D four-mode analytical probe showing complement-space recovery and disjoint Voronoi sectors.
- Include rigorous **unbiasedness proof** (`Proposition 1`), **relation to FORM / classical line sampling** (`Remark 1`), and **SPICE & computational complexity analysis** (`III-F`, proving $O(1)$ per-mode SPICE scaling in $d$).

### Section IV: Experimental Results (`04_experiments.tex`)
- **Conference experiment reuse policy** (following `TCAD-AdaTimer-final`):
  - **Reuse** external baseline results on the three SRAM benchmarks (`sram18`, `sram243`, `sram1203`), upgraded with uniform-precision $5\times 10^6$-sample direct-MC golden references.
  - **Retain conference `HOIST` as an explicit comparison** in a dedicated table (`Table VI`, covering all six circuits under identical frozen surrogates) rather than mixing incompatible FOM definitions into `Table II`.
  - **Focus new experimental evidence on journal-level breadth and rigor**: three cross-domain FreePDK45 circuits (`ota5_joint3m`, `strongarm30`, `bgr24_band`), `Fig. 5` convergence trajectories, CRN-paired real-circuit ablations (`Table III`), 5-seed robustness (`Table IV`), and wall-clock CPU vs. SPICE runtime breakdown (`Table V`).
- **Baseline integrity & transparency**: Never use netlist hacks or external finite-difference oracles in baselines; disclose any opt-in, unbiased proposal-only stabilization flags transparently in both setup text and table footnotes.

---

## 4. Verification Checklist Before Submission / Publishing

1. Zero LaTeX errors, zero `Overfull \hbox`, zero undefined citations/references, zero `[TBD]` placeholders in text/tables.
2. Total length within **12–14 pages** (including Author Biographies before final submission).
3. All numbers in Tables I–VI and prose cross-checked against reproducible logs in `results/`.
4. Archived three-case integrity script (`experiments/scripts/report_results.py`) passes cleanly before pushing to `SparkPlanet/TCAD`.
