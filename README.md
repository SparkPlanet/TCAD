# tcad — HOIST-BCDIS 期刊扩展工程

ASP-DAC *HOIST* 的 IEEE TCAD 扩展：把"Top-$K$ 排序 + 少量 SPICE 精算"升级为
**边界标定的多模态一维重要性采样**。

* 算法详解（含全部数学原理）：**[ARCHITECTURE.md](ARCHITECTURE.md)**
* 结果与论文取数索引：**[RESULTS.md](RESULTS.md)**

---

## 统一基准：6 个电路，同一套目录形式

```
benchmarks/
├── build_cases.py               ← 组装器：把 6 个 case 规范化到 cases/
├── _source_new_circuits/        ← 3 个新电路的生成器输出快照（provenance）
└── cases/
    ├── manifest.json            ← ★ 唯一配置源（阈值、方向、模态数、训练量、MC 参考）
    ├── sram18/        d=18    memory        τ=0.173115      gt
    ├── sram243/       d=243   memory        τ=1.085224e-5   gt
    ├── sram1203/      d=1203  memory        τ=1.171e-4      gt
    ├── ota5_joint3m/  d=15    analog        τ=1.0           gt
    ├── strongarm30/   d=30    mixed-signal  τ=-0.93036      lt
    └── ring7_band/    d=42    analog/clock  τ=28.75         gt
```

**每个 case 目录同构**：

```
<case>/
├── circuit.txt      # name / spice_dir: sp_data / active_sp / param_order / std / measure / objective / source
└── sp_data/         # .sp 网表 + BSIM4 模型 + params.sp（自包含）
```

* `circuit.txt` 是**参数模式**的唯一来源（器件数、参数名与顺序、measure 名、objective、σ），
  两个 parser（`bcdis` 与 `v16_surrogate`）都读它；
* **阈值 τ 与方向不在 txt 里**，统一放在 `cases/manifest.json`（同一电路可测不同 τ）；
* `# spice_dir: sp_data` 由**描述文件自身所在目录**解析 → 整棵树可任意搬迁，无绝对路径；
* 读取统一入口：[src/cases.py](src/cases.py)（`get("ring7_band").objective == "max"`，`lt → min` 自动转换）。

| 电路 | $d$ | 域 | 失效机制 | 论文作用 |
|---|---|---|---|---|
| `ota5_joint3m` | 15 | Analog | 3 模态：$\pm$diff 增益塌陷 + 正交 $I_{dd}$ 超标 | 验证**补空间模态发现**（$2\to3$） |
| `strongarm30` | 30 | Mixed-signal | 动态锁存强非线性翻转（近单管 `M5_vth0` 主导，权重 0.87） | 验证**HL-RF 物理纠偏**（$114.9°$，$-93\%\to-6\%$） |
| `ring7_band` | 42 | Analog/Clock | 双侧频带 $\lvert T-T_{\rm mid}\rvert>28.75$ ps（$\cos=-0.998$ 反向对） | 验证**高维轴向 IS**（各向同性提案结构性失效） |
| `sram18/243/1203` | 18/243/1203 | Memory | 6T SRAM 读扰动（承接 ASP-DAC HOIST 原文） | 维度扩展 + 6 个文献 baseline 对比 |

### 解析机理探针（不属于基准）

另有 **2 个解析探针** `M1`（单模态，$d=90$）与 `M2`（四模态，$d=90$），只用来做
机理归因：真值闭式（M1 的 $\tau^*$ 反解到 $P_f=5\times10^{-5}$）、失效轴已知、
模态归属可 0/1 判定，且 **0 次 SPICE**。它们：

* **不放进 `benchmarks/cases/`**，也不进入精度对比表——精度主张只由上面 6 个真实
  电路承担；
* 用来回答"换掉 Top-$K$ 轴 / 关掉闭环模态发现，误差怎么变"这类因果问题；
* 代码、5-seed 原始数据与 3 幅定稿机理图已独立收拢在 **`mechanism_study/`**（详见 `mechanism_study/README.md`）。

---

## 目录结构

```
tcad/
├── README.md  ARCHITECTURE.md  RESULTS.md
│
├── src/
│   ├── bcdis.py               ← ★ 唯一算法核心（Stage 0–3）
│   └── cases.py               ← 统一基准读取入口
│
├── benchmarks/
│   ├── build_cases.py         ← 组装 6 个 case + 校验维度
│   ├── cases/                 ← 运行用基准（manifest + 6 个同构 case 目录）
│   └── _source_new_circuits/  ← 新电路生成器输出（provenance）
│
├── experiments/scripts/
│   ├── run_train_surrogate.py ← 训练 v16 代理（按 manifest 的 train_spice）
│   ├── run_5seed.py           ← ★ 正式多 seed（full / static）
│   ├── run_baselines.py       ← ★ 6 个原生 baseline
│   ├── run_mc_golden.py       ← ★ 真实 SPICE 黄金 MC
│   └── build_freepdk45_diverse_benchmarks.py  ← 新电路设计/标定（provenance）
│
├── mechanism_study/           ← ★ 独立封版的解析机理实验（代码 + 5-seed 数据 + 3 幅定稿图）
│
├── results/
│   ├── mc_golden/             ← 真实 MC 参考（500k/100k/200k）
│   ├── main/                  ← 我们方法（代理 + full/static，按 case）
│   ├── main_5seed/            ← 多 seed 汇总
│   ├── baselines/native/      ← 6 个原生 baseline 结果
│   ├── mechanism/m1_m2_5seed/ ← 机理实验 5 seed
│   └── diagnostics/           ← ring7 调参诊断 + SRAM 回归自检
│
├── legacy/hoist/              ← HOIST 原仓库（只读资产）
│   ├── openyield_dataset/     ← 3 个 SRAM 网表 + BSIM4 模型
│   └── baselines/             ← 6 套原生 baseline 实现
├── data/legacy_manifest.json  ← bcdis 的默认 manifest
├── paper/                     ← IEEEtran 模板（正文待写）
└── abandon/                   ← 弃用资产（见 abandon/README.md，勿引用）
```

---

## 快速开始

```bash
PY=/home/xzr/highDim_surrogate/universe_src_gpu/uv_transfer_pack/.venv/bin/python
cd /home/xzr/highDim_surrogate
export PYTHONPATH=tcad/legacy/hoist   # v16_surrogate + baselines.shared

# 0) 训练 6 个 case 的冻结代理（写入 results/main/<case>/v16.pth）
OMP_NUM_THREADS=1 $PY tcad/experiments/scripts/run_train_surrogate.py

# 1) 正式多 seed（默认 42–46，full + static）
OMP_NUM_THREADS=1 $PY tcad/experiments/scripts/run_5seed.py --seeds 42 43 44 45 46

# 2) 6 个原生 baseline（任意 case / 方法）
OMP_NUM_THREADS=1 $PY tcad/experiments/scripts/run_baselines.py \
    --cases ring7_band --methods mnis hscs ais acs lrta optimis --max-spice 25000

# 3) 黄金 MC（小心耗时：sram1203 1.68M ≈ 数十小时；先用 --out-dir 试跑）
OMP_NUM_THREADS=1 $PY tcad/experiments/scripts/run_mc_golden.py \
    --case ota5_joint3m --n 500000 --workers 10

# 4) 机理实验（解析真值，严格同预算）
OMP_NUM_THREADS=1 $PY tcad/mechanism_study/run_mechanism_5seed.py
$PY tcad/mechanism_study/plot_all_figures.py

# 5) 重建基准树（改了 _source_new_circuits 后）
$PY tcad/benchmarks/build_cases.py
```

`run_5seed.py` 复用 `results/main/<case>/v16.pth`，**不重训、不额外消耗 SPICE**；
仅当对应 `v16.pth` 不存在时才需要先跑 `run_train_surrogate.py`。

> **注意**：`run_mc_golden.py` 默认写入 `results/mc_golden/<case>/`。冒烟测试请加
> `--out-dir /tmp/mc_smoke`，否则会用少量样本覆盖黄金参考。

---

## 环境

| 项 | 版本 / 值 |
|---|---|
| Python | `universe_src_gpu/uv_transfer_pack/.venv/bin/python`（3.9） |
| 关键库 | torch 2.5.1 (CUDA)、numpy 2.0.1、scipy 1.13.1、nflows 0.14 |
| SPICE | `ngspice` 42，FreePDK45 BSIM4 Level 54（`OMP_NUM_THREADS=1`） |
| 硬件 | Ryzen 5 5600H (6C/12T) + RTX 3050 Ti |
| 并行 | 每个 worker 独立网表副本；`alterparam` **每行一个参数**（多参数同行会静默出错）；子进程必须 `stdin=DEVNULL`（否则后台运行会因 `SIGTTIN` 挂起） |

---

## 约定

* 算法改动只在 `src/bcdis.py`；其中**不允许**出现任何 case-specific 分支。
* 新增/修改基准只改 `benchmarks/cases/` 与 `build_cases.py`，并保持 6 个 case 同构。
* `abandon/` 仅作历史留档，脚本与结果均**不再维护**，论文不引用。
* `deliverables/TCAD/` 是发布用的独立检出目录，仅在明确要求"上传"时整理。
