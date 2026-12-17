# Mechanism Study (Analytical Probes: Case M1 & Case M2)

本目录是 **HOIST-BCDIS 机理实验** 的独立自包含归档包（代码、5-seed 原始数据、定稿图与 LaTeX 表格全部收拢于此）。
这两个 90D 解析探针**不属于真实 SPICE 基准**，不进入主精度对比表，只用于从精确数学真值中直观论证算法的 3 大核心贡献。

## 3 大核心贡献 $\leftrightarrow$ 3 幅终稿机理图（严格 1-to-1，色调统一）

| 核心贡献 | 对应终稿图（`figures/`） | 视觉形式与论证要点 |
|---|---|---|
| **贡献 1**<br>正交分解 1D 轴向 BCDIS | `fig_m1_c1_axial_unbiased.{pdf,png}` | **双 3D 曲面对比**：同视角下偏心各向同性 IS（低密度侧翼权重崩塌）vs 1D 正交切片（$w_\perp\equiv 1$ 紧贴主脊覆盖弯曲失效面） |
| **贡献 2**<br>基于 Top-$K$ 定向的平行线几何诊断与物理轴校准 | `fig_m2_c2_topk_calibration.{pdf,png}` | **2D 矢量 + 平行线段长度**：(a) 真实 90D M1 上名义梯度被漂移带偏 $66.6^\circ$ vs Top-$K$ 锁定 $18.4^\circ$；(b) 偏斜轴参差穿越长度 $c_j$ 触发 HL-RF 旋转校准为等长 $c_j$ |
| **贡献 3**<br>补空间闭环多模态发现与闭式 Voronoi 互斥积分 | `fig_m3_c3_multimodal_voronoi.{pdf,png}` | **2×2 浅底统一色表热力图**：真实 90D M2 上下对照 Ground-Truth 与 HOIST-BCDIS，完整互斥覆盖可见 M1、对侧 M2 与两个正交隐身模态 M3/M4 |

## 目录结构

```
mechanism_study/
├── README.md                  ← 本说明
├── run_mechanism_5seed.py     ← 5-seed 解析机理实验主驱动（0 次 SPICE）
├── plot_all_figures.py        ← 自包含出图脚本（一键复现全部 3 幅终稿图）
├── data/
│   ├── seed_42 .. seed_46/    ← 5-seed 原始记录（mechanism_report.json, records.npz, summary.json）
│   ├── summary_multiseed.json
│   ├── summary_strict_matched_budget_5seed.json
│   └── mechanism_audit_5seed.json
└── figures/
    ├── fig_m1_c1_axial_unbiased.{pdf,png}
    ├── fig_m2_c2_topk_calibration.{pdf,png}
    ├── fig_m3_c3_multimodal_voronoi.{pdf,png}
    └── table_mechanism.tex
```

## 一键复现

```bash
# 仅重新生成全部 3 幅终稿图（约 10 秒，零仿真）
python mechanism_study/plot_all_figures.py

# 从头重跑 5-seed 解析机理实验（约数分钟，0 次 SPICE）
python mechanism_study/run_mechanism_5seed.py --seeds 42 43 44 45 46
```
