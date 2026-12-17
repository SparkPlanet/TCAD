# 结果索引（每个文件 → 论文里用在哪）

> 目录结构见 `README.md`；基准由 `benchmarks/cases/manifest.json` 统一描述（6 个 case）。
> 所有数字均来自真实 SPICE；`v16.pth` / `train.sdat` 是冻结代理与历史训练样本
> （`sram18`/`ota5`/`strongarm`/`ring7` 为 1,024 个，`sram243`/`sram1203` 为 2,048 个，
> 不重复计入新预算）。

---

## 1. 黄金 MC 参考 `results/mc_golden/`

| 文件 | 内容 |
|---|---|
| `ota5_joint3m/mc_summary.json` | 500,000 样本，75 命中 → `Pf = 1.500e-4 ± 0.173e-4`，`FOM = 0.1155` |
| `ota5_joint3m/mc_failures.npz` | `fail_x (75×15)`, `fail_y` → 分模态归属（[34, 31, 10]） |
| `strongarm30/mc_summary.json` | 100,000 样本，73 命中 → `7.300e-4 ± 0.854e-4`，`FOM = 0.1170` |
| `strongarm30/mc_failures.npz` | 分模态归属（[63, 10]） |
| `ring7_band/mc_summary.json` | 200,000 样本，38 命中 → `1.900e-4 ± 0.308e-4`，`FOM = 0.1622` |
| `ring7_band/mc_failures.npz` | 分模态归属（[33, 5]），并用于验证失效面几何（$\lVert x\rVert$ 中位 `7.77`，$\mathbf a^\top x\approx\pm3.8$） |

**用于**：Table I 的 `MC Ref` 列；§5 几何分析。

---

## 2. 我们方法 `results/main/`

每个电路目录含 `train.sdat`、`v16.pth`（冻结代理）及运行输出。

| 路径 | 内容 | 关键数字 |
|---|---|---|
| `ota5_joint3m/full_seed46/summary.json` | HOIST-BCDIS 完整流程 | `Pf=1.541e-4`（`+2.7%`），`FOM=0.0362`，`1,672` SPICE（648 新），`M: 2→3` |
| `ota5_joint3m/static_seed46/summary.json` | Static Top-$K\to$IS（无残差头/无外层CV/无纠偏/无模态发现） | `1.424e-4`（`-5.1%`，假收敛），`FOM=0.0719`，`M: 2→2` |
| `strongarm30/full_fix_seed46/summary.json` | 完整流程（修正伪模态后） | `6.859e-4`（`-6.0%`），`FOM=0.0944`，`2,592` SPICE，HL-RF `114.9°`，`M: 3→2` |
| `strongarm30/tail_verify.npz` | 原 HOIST Top-1500/1M 的物理复核 | 1,500 点中 49 个失效 → `4.9e-5`（`-93.3%`） |
| `ring7_band/full_seed46/summary.json` | 完整流程 | `1.841e-4`（`-3.1%`），`FOM=0.0312`，`1,456` SPICE（432 新），分模态 `[1.449e-4, 3.913e-5]` |
| `ring7_band/static_seed46/summary.json` | Static 对照 | `1.863e-4`，`FOM=0.0401` |

`records.npz` 字段（供画图/复核）：`axes`, `offsets`, `crossing`, `pair_phys/surr/est/miss/hit`,
`g_phys/surr`, `inner_res`, `topk_initial_x`, `topk_promoted_x` 等。

**用于**：Table I Part B、Fig.（收敛曲线、FOM 对比）、§5 曲面积分对比（`crossing` → $\operatorname{std}(c)$）。

---

## 3. 5-seed 正式实验 `results/main_5seed/`

由 `experiments/scripts/run_5seed.py` 生成（`seeds = 42–46`，`full` + `static`，6 个 case 通用）。

| 文件 | 内容 |
|---|---|
| `manifest.json` | 由 `run_5seed.py` 自动生成，指向 `results/main/<case>/{v16.pth,train.sdat}` |
| `<case>/<variant>_seed<k>/summary.json` | 单次运行（`<case>` ∈ 6 个统一 case） |
| `five_seed_rows.json` | 全部运行扁平表 |
| `five_seed_summary.json` | 每（case, variant）的 pf 均值/标准差、相对误差、FOM、SPICE、收敛数 |

**状态**：`ota5_joint3m` 已有 seed42–45；其余 case 待跑完整 5 seed
（先 `run_train_surrogate.py` 训练对应 `v16.pth`）。

**用于**：Robustness 表（mean ± std）、收敛率。

---

## 4. Baseline `results/baselines/native/`

6 个原生实现（`legacy/hoist/baselines/`，零外挂、原生超参），`seed=46`。

| 电路 | 方法 | 状态 | SPICE | $P_f$ | 误差 | FOM |
|---|---|---|---|---|---|---|
| `ota5_joint3m` | MNIS | converged | 5,912 | 8.483e-5 | −43.4% | 0.0956 |
| | AIS | converged | 16,682 | 8.475e-5 | −43.5% | 0.0991 |
| | ACS | converged | 17,510 | 7.065e-5 | −52.9% | 0.0995 |
| | LRTA | converged | 2,305 | 1.410e-4 | −6.0% | 0.0842 |
| | HSCS | budget_exhausted | 40,000 | 6.972e-5 | −53.5% | 0.1777 |
| | OPTIMIS | budget_exhausted | 40,000 | 1.696e-4 | +13.0% | 0.1479 |
| `strongarm30` | MNIS | converged | 4,924 | 7.345e-4 | +0.62% | 0.0710 |
| | HSCS | converged | 4,520 | 7.347e-4 | +0.65% | 0.0674 |
| | AIS | converged | 4,472 | 7.272e-4 | −0.39% | 0.0714 |
| | ACS | budget_exhausted | 25,000 | 3.920e-4 | −46.3% | 0.3693 |
| | LRTA | converged | 1,281 | 6.500e-4 | −11.0% | 0.0392 |
| | OPTIMIS | budget_exhausted | 25,000 | 3.500e-4 | −52.1% | 0.2860 |
| `ring7_band` | MNIS | budget_exhausted | 25,000 | 4.129e-5 | −78.3% | 0.2746 |
| | HSCS | budget_exhausted | 25,000 | 3.370e-7 | −99.8% | 0.4442 |
| | AIS | budget_exhausted | 25,000 | 4.412e-7 | −99.8% | 0.4117 |
| | ACS | budget_exhausted | 25,000 | 5.728e-7 | −99.7% | 0.8687 |
| | LRTA | converged | 3,073 | 1.560e-4 | −17.9% | 0.0801 |
| | OPTIMIS | **未跑**（被重启打断） | — | — | — | — |

每方法均含 `.log`（原生 K-V 输出）、`.rounds.tsv`、`_summary.json`。汇总表
`summary_seed46.json` 可由 `experiments/scripts/summarize_baselines.py` 从这些 `.log`
重建（不重跑 SPICE）：脚本按各方法日志末尾的 `failure_probability / fom / spice_calls / status`
重算，并顺带把 `log_path` 修正为仓库内相对路径。

**用于**：Table I（baseline 列）。

---

## 5. 机理实验 `mechanism_study/`

| 文件 | 内容 |
|---|---|
| `README.md` | 3 大贡献 $\leftrightarrow$ 3 幅终稿机理图映射与复现说明 |
| `run_mechanism_5seed.py` / `plot_all_figures.py` | 5-seed 机理实验主驱动与自包含一键出图脚本 |
| `data/summary_strict_matched_budget_5seed.json` | **主结果**：M1/M2 × {Static, Sobol+Static, BCDIS} × 5 seed，严格同预算 |
| `data/seed_<k>/` | 5-seed 原始报告与 `records.npz` |
| `figures/fig_m1_c1_axial_unbiased.{pdf,png}` | 贡献 1：双 3D 曲面对比（各向同性 IS 偏心崩塌 vs 1D 正交切片 $w_\perp\equiv 1$） |
| `figures/fig_m2_c2_topk_calibration.{pdf,png}` | 贡献 2：2D 局部梯度矢量（Top-$K$ 穿透漂移）+ 平行线段长度（HL-RF 校准） |
| `figures/fig_m3_c3_multimodal_voronoi.{pdf,png}` | 贡献 3：2×2 浅底统一色表热力图（90D 四模态完整互斥覆盖） |
| `figures/table_mechanism.tex` | 论文 Table II（IEEEtran `booktabs` 格式） |

关键数字：M1 `abs_err 15.52%→7.42%`、`FOM 0.131→0.0867`；M2 `1.0/4→4.0/4` 模态、`−77.3%→+3.2%`。

**用于**：Methodology / Mechanism 节（3 幅 1-to-1 机理图）与 Table II。这两个解析探针**不属于基准**，
不进入主精度对比表；详见 `mechanism_study/README.md`。

---

## 6. 诊断 `results/diagnostics/`

| 路径 | 内容 | 用途 |
|---|---|---|
| `ring7_baseline_tuning/` | `MNIS` 强设计搜索（$10.04\to4.59\sigma$）、`HSCS` 2 簇宽搜、`AIS` $\sigma=0.5$ 崩溃（`1.09e-12`） | 附录"维度-权重退化"实验证据 |
| `sram_regression/` | `verify_v7_case243_seed46`、`verify_v8_case18_seed46`、`crn_check_case18` | 改代码后的 SRAM 回归自检 |

---

## 7. 尚未生成（待跑）

| 项 | 说明 |
|---|---|
| SRAM 3 case（`sram18/sram243/sram1203`）× 5 seed | 承接原 HOIST Table I 的 6 baseline 与 $d$ 扩展曲线；需先训练对应代理（2,048 / 2,048 / 1,024 样本） |
| CRN 配对消融 | `w/o Residual Head`、`w/o Sharp-Step Inner CV`、`w/o Outer CV`、`w/o Mode Discovery`、`w/o HL-RF MPP` |
| `4σ/5σ` 双压力档 | 极端尾部 |
| CPU/SPICE 耗时分解 | 见各 `summary.json` 的 `timing` 字段 |
| `ring7_band` OPTIMIS | 补跑填表（`run_baselines.py --cases ring7_band --methods optimis --max-spice 12000`） |
