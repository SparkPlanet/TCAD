# TCAD 良率估计实验

本仓库保存电路良率（失效概率）估计的算法实现与真实 SPICE 实测数据，分两部分：

| 部分 | 内容 | 入口 |
| --- | --- | --- |
| **A. 统一六用例 HOIST-BCDIS** | 6 个电路（3 个 SRAM + 3 个开源 FreePDK45 模拟/混合信号电路）使用同一套目录形式与同一套驱动，跑完整 `BCDIS` 流程 | `experiments/scripts/run_5seed.py` |
| **B. 归档三用例 SRAM 实验** | 18/243/1203 维 SRAM 的早期反馈流程与其逐点原始数据，可按已保存的 SPICE 结果复算 | `experiments/scripts/report_results.py` |

算法全流程与数学原理见 **[ARCHITECTURE.md](ARCHITECTURE.md)**；结果与文件对应关系见 **[RESULTS.md](RESULTS.md)**。

---

# A. 统一六用例 HOIST-BCDIS

## A.1 问题设定

每个器件参数写作 $p_i=p_i^{(0)}(1+\sigma z_i)$，$z_i\sim\mathcal N(0,1)$，$\sigma=0.05$。
失效概率

$$P_f=\int_{\mathbb R^d}\varphi_d(z)\,\mathbb 1_F(z)\,dz,\qquad d\in[15,\,1203].$$

`HOIST` 的器件分离代理冻结后只用于**选方向**与**导航探针位置**，任何概率数字都不来自代理。

## A.2 算法要点（四步）

1. **Top-K 与梯度聚类**（0 次 SPICE）：在 16,384 个候选中取 64 个最失效 + 64 个最贴边界点，
   对输入梯度做球面余弦聚类，得到模态轴 $\mathbf a_m$。
2. **物理标定**（约 24 次 SPICE/模态）：沿轴射线夹逼得 $c_0$；10 条平行线族检验"是否 MPP 处法向"
   （穿越点离散度 $\approx\tan\theta$）；倾角超 19° 时用 12 维方向导数 sketch 做 H-L-R-F 迭代；
   伪模态按"24 个探针零失效"剪除；在未覆盖区域 $\{\max_m\mathbf a_m^\top z\le0.25\}$ 内重跑 Top-K 以发现被漏掉的模态。
3. **一维轴向重要性采样**（严格无偏）：正交化分解后 $q(x)=q_t(\mathbf a^\top x)\,p_\perp(u)$，
   故密度比 $\dfrac{p}{q}=\dfrac{\varphi(t)}{q_t(t)}$，41 维权重恒为 1。
   每条线用 2 次 SPICE 割线求穿越点，主项取解析尾概率 $\Phi(-\max(c,t_{\mathrm{low}}))$，
   残差项条件均值为 0；多模态用 Voronoi 闭式下界切分，不重不漏。
4. **方差缩减**：对偶线对、balance-heuristic MIS（权重上界 20）、外层控制变量（2,048 对纯代理线，0 次 SPICE）。

无偏性只依赖三件事：提案全支撑、权重有闭式、**失效标签来自真实 SPICE**。代理精度、轴精度、
$c$ 的精度、控制变量系数 $\beta$ 只影响方差，不影响期望。

## A.3 统一基准（6 个用例，同一套目录形式）

```
benchmarks/
├── build_cases.py               ← 组装器（校验维度并生成 manifest）
├── _source_new_circuits/        ← 3 个新电路的生成器输出快照
└── cases/
    ├── manifest.json            ← 唯一配置源：阈值 τ、方向、模态上限、训练量、MC 参考
    ├── sram18/        d=18    memory        τ=0.173115      gt
    ├── sram243/       d=243   memory        τ=1.085224e-5   gt
    ├── sram1203/      d=1203  memory        τ=1.171e-4      gt
    ├── ota5_joint3m/  d=15    analog        τ=1.0           gt
    ├── strongarm30/   d=30    mixed-signal  τ=-0.93036      lt
    └── ring7_band/    d=42    analog/clock  τ=28.75         gt
```

每个用例目录同构，自包含、无绝对路径：

```
<case>/
├── circuit.txt      # name / spice_dir: sp_data / active_sp / param_order / std / measure / objective / source
└── sp_data/         # .sp 网表 + BSIM4 模型 + params.sp
```

`circuit.txt` 是**参数模式**的唯一来源（器件数、参数名与顺序、measure 名、objective、σ）；
**阈值与方向不在 txt 里**，统一放在 `manifest.json`；`# spice_dir: sp_data` 按描述文件自身所在目录解析，
因此整棵树可任意搬迁。统一读取入口为 `src/cases.py`。

| 用例 | $d$ | 域 | 失效机制 |
| --- | ---: | --- | --- |
| `sram18` / `sram243` / `sram1203` | 18 / 243 / 1203 | Memory | 6T SRAM 读扰动（承接 ASP-DAC HOIST） |
| `ota5_joint3m` | 15 | Analog | 3 模态：$\pm$diff 增益塌陷 + 正交静态功耗 $I_{dd}$ 超标 |
| `strongarm30` | 30 | Mixed-signal | 动态锁存强非线性翻转（近单管 `M5_vth0` 主导，权重 0.87） |
| `ring7_band` | 42 | Analog/Clock | 双侧频带 $\lvert T-T_{\mathrm{mid}}\rvert>28.75$ ps（两模态 $\cos=-0.998$） |

### 解析机理探针（M1 / M2，不属于基准）

另有 2 个**解析**探针，$d=90$（30 器件 × 3 参数），映射到真实的 HOIST `V16` 张量形状，
但**不调用 SPICE**、**不在 `benchmarks/cases/` 里**、**不进入精度对比表**：

| 探针 | 设定 | 真值 |
| --- | --- | --- |
| M1 | 单模态：主失效轴 softplus 陡升 + 名义漂移轴 tanh 饱和 + 4 个二次型曲率方向 | $\tau^*$ 由 `brentq` 反解到 $P_f=5\times10^{-5}$ |
| M2 | 四模态：$+\mathbf a_1^*$、$-\mathbf a_1^*$、两个正交隐身模态 | 闭式 $P_f^*=1-(1-(P_{f1}+P_{f2}))(1-P_{f3})(1-P_{f4})$ |

用途只有一个：**归因**（换掉 Top‑$K$ 轴 / 关掉闭环模态发现，误差如何变化）。它们能说
"机制成立"，不能说"真实电路上省多少 SPICE"——后者只由上面 6 个 SPICE case 回答。
代理仅用 $0\sigma$–$2\sigma$ **零失效**样本训练。代码
[mechanism_math_study.py](experiments/scripts/mechanism_math_study.py)，变体与结果说明见
**[results/mechanism/m1_m2_5seed/README.md](results/mechanism/m1_m2_5seed/README.md)**。

## A.4 三个新用例的主要结果

真实 SPICE 蒙特卡洛参考由 `run_mc_golden.py` 给出（比特精确、可复现）：

| 用例 | MC 样本 / 命中 | MC $P_f$ | HOIST-BCDIS $P_f$ | 相对误差 | FOM | 新增 / 总 SPICE |
| --- | --- | --- | --- | --- | --- | --- |
| `ota5_joint3m` | 500,000 / 75 | 1.500e-4 | **1.541e-4** | +2.7%（0.24σ） | 0.036 | 648 / 1,672 |
| `strongarm30` | 100,000 / 73 | 7.300e-4 | **6.859e-4** | −6.0%（0.52σ） | 0.094 | 1,568 / 2,592 |
| `ring7_band` | 200,000 / 38 | 1.900e-4 | **1.841e-4** | −3.1%（0.19σ） | 0.031 | 432 / 1,456 |

要点：`ota5_joint3m` 上闭环模态发现把模态数从 2 补到 3（补回的模态贡献 $1.93\times10^{-5}$，
真实 MC 为 $2.00\times10^{-5}$）；`strongarm30` 上 H-L-R-F 把轴旋转 $114.9^\circ$，
使原先 $-93\%$ 的偏差降到 $-6.0\%$；`ring7_band` 上 6 个原生 baseline 中只有 LRTA 收敛
（代理 + 名义 MC，绕开尾部采样），其余在 25,000 次预算内未收敛。

## A.5 六个原生 baseline

`run_baselines.py` 调用仓库内 6 套**原生实现**（MNIS ICCAD'08、HSCS ISPD'16、AIS DAC'18、
ACS ISPD'19、LRTA、OPTIMIS DAC'23），只使用各方法自身超参，不附加任何非原论文模块。
脚本内置比特等价校验（与逐点 `SpiceOracle` 对比，实测最大偏差 $0.00\times10^{0}$）。

---

# B. 归档三用例 SRAM 实验

本部分保存 18、243 和 1203 维 SRAM 读扰动用例的早期统一算法与实测数据：HOIST 对候选工艺样本排序，
Top-K 梯度确定初始采样轴，真实 SPICE 反馈修正排序并拟合轴向可逆样条；冻结 proposal 后，
沿平行线探测局部失效边界，并用重要性采样修正边界积分。

## B.1 三例的沿线估计

每例使用 8,192 个候选点、Top-K = 32、12 轮反馈、每轮 32 次 SPICE。每条线用两次 SPICE 探测边界，
再用两次 SPICE 修正积分。反馈种子为 46，最终估计种子为 49。标准误按独立对偶线对计算。
总仿真数计入已有训练标签。

| 维度 | 训练标签 | 反馈 | 采样线数 | 总 SPICE | 失效概率 | FOM |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 18 | 1,024 | 384 | 320 | 2,688 | 5.19436e-5 | 0.01357 |
| 243 | 1,024 | 384 | 320 | 2,688 | 5.76205e-5 | 0.01167 |
| 1203 | 2,048 | 384 | 512 | 4,480 | 5.20249e-5 | 0.05696 |

## B.2 用保存的 SPICE 数据复算

```bash
python experiments/scripts/report_results.py
```

脚本从逐点测量和权重重算直接 IS、分层控制变量 IS 和沿线估计的失效概率、标准误和总调用数。
论文中的直接 MC 值是有限样本参考。补充更精确的参考后，可以复制并修改 `data/references.json`，
执行 `python experiments/scripts/report_results.py --references 新文件.json`。参考必须对应相同阈值和工艺分布。
HOIST 的点估计取自论文舍入值。

## B.3 使用真实 SPICE 重跑

使用保存的反馈记录重建冻结 proposal。以下命令只重新调用最终阶段的 SPICE。输出目录由脚本创建，每次运行使用新目录。

```bash
for case in case18 case243 case1203; do
    lines=320
    if [ "$case" = case1203 ]; then lines=512; fi
    python experiments/scripts/check_axial_boundary.py \
        "results/conditional_triplet_46_47/${case}_pilot" \
        "runs/${case}_line49" --lines "$lines" --workers 4 --seed 49
done
```

从头生成 384 个真实反馈标签时，使用对应 case 名执行以下命令。训练数据和训练好的 HOIST 权重随仓库提供。
命令结束时会打印本次反馈输出目录，该目录可用作上述沿线脚本的第一个参数。

```bash
python src/feedback_flow.py --case case18 --axis gradient --seed 46 \
    --rounds 12 --batch 32 --pool 8192 --k 32 --pilot-fit --conditional-fit
```

普通独立 IS 使用 `validate_frozen_feedback.py`，对应参数为 `--samples 1792 --seed 47`。
分层 IS 使用同一入口，参数为 `--samples 1280 --seed 48 --stratified-control`。
两个入口的位置参数依次为反馈目录和新输出目录。

---

# 安装

实验使用 Linux、Python 3.9、ngspice 42 和 PyTorch 2.5.1。请安装 ngspice 并保证其可执行文件在 PATH 中。
在仓库根目录执行以下命令。

```bash
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NGSPICE_NUM_THREADS=1
export PYTHONPATH="$PWD/legacy/hoist:$PWD/src"
```

运行过程使用 CPU（代理训练可用 GPU）。记录反馈样本的严格重放会逐点核对浮点结果，
建议使用上述依赖版本与线程设置。子进程调用 ngspice 时需关闭标准输入（仓库实现已设置
`stdin=DEVNULL`），否则在后台运行会因 `SIGTTIN` 挂起。

# 重跑 A 部分（六用例）

```bash
# 0) 训练各用例的冻结代理（写入 results/main/<case>/{train.sdat,v16.pth}）
python experiments/scripts/run_train_surrogate.py

# 1) 正式多 seed（默认 42–46，full 与 static）
python experiments/scripts/run_5seed.py --seeds 42 43 44 45 46

# 2) 六个原生 baseline（任意用例/方法）
python experiments/scripts/run_baselines.py --cases ring7_band \
    --methods mnis hscs ais acs lrta optimis --max-spice 25000

# 2b) 从各方法自己的 .log 重建汇总表（不重跑 SPICE）
python experiments/scripts/summarize_baselines.py --seed 46

# 3) 真实 SPICE 蒙特卡洛参考（冒烟测试请加 --out-dir，避免覆盖已发布参考）
python experiments/scripts/run_mc_golden.py --case ota5_joint3m --n 500000 --workers 10

# 4) 解析机理实验（Case M1/M2，严格同预算多 seed）
python experiments/scripts/mechanism_math_study.py

# 5) 重建统一基准树
python benchmarks/build_cases.py
```

`run_5seed.py` 复用已训练代理，不重训、不额外消耗 SPICE。

# 文件位置

| 位置 | 内容 |
| --- | --- |
| `src/bcdis.py` | HOIST-BCDIS 全部流程（Top-K、物理标定、模态发现、一维轴向 IS、Voronoi、鞅池化） |
| `src/cases.py` | 统一基准读取入口（manifest → 阈值/方向/描述文件/网表目录） |
| `benchmarks/cases/` | 6 个同构用例：`circuit.txt` + `sp_data/`，配置集中在 `manifest.json` |
| `benchmarks/build_cases.py` | 组装与校验 6 个用例 |
| `experiments/scripts/run_train_surrogate.py` | 训练冻结代理 |
| `experiments/scripts/run_5seed.py` | 多 seed 主实验（full / static） |
| `experiments/scripts/run_baselines.py` | 6 个原生 baseline（含比特等价校验） |
| `experiments/scripts/summarize_baselines.py` | 从各方法 `.log` 重建 `summary_seed46.json` |
| `experiments/scripts/run_mc_golden.py` | 并行真实 SPICE MC 参考 |
| `experiments/scripts/mechanism_math_study.py` | 解析机理实验 |
| `results/main/` | 已随仓库提供的冻结代理与 full/static 单次结果（`ota5_joint3m`、`strongarm30`、`ring7_band`）；SRAM 三例的代理由第 0 步训练生成 |
| `results/main_5seed/` | 多 seed 汇总（`five_seed_summary.json`） |
| `results/mc_golden/` | 真实 MC 参考（含全部失效样本） |
| `results/baselines/native/` | 6 个 baseline 的原始日志与汇总 |
| `results/mechanism/m1_m2_5seed/` | 机理实验多 seed 结果 |
| `results/diagnostics/` | 高维退化诊断与 SRAM 回归自检 |
| `src/feedback_flow.py` | 归档流程（B 部分）：Top-K、反馈残差、probit 与可逆样条 |
| `experiments/scripts/report_results.py` | 归档三例的复算入口 |
| `data/legacy_manifest.json` | 三例的网表、训练数据、权重和阈值映射 |
| `data/references.json` | 三例的直接 MC 参考与 HOIST 论文取值 |
| `legacy/hoist/` | HOIST 代理模型、SPICE 接口、训练数据、权重、三套 SRAM 电路文件 |
| `legacy/hoist/baselines/` | 6 套原生 baseline 实现与共享基础设施 |
| `results/conditional_triplet_46_47/` | 归档：反馈批次和冻结 proposal 后的直接 IS 对照 |
| `results/stratified_control_46_48/` | 归档：分层 IS 对照与沿线原始数据 |
