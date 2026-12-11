# 机理探针（不是基准）

这两个 case 是**解析函数**，没有网表、不调用 SPICE，只用于把算法内部的因果关系
分离出来。它们**不进入精度对比表**：关于估计精度的主张全部由 6 个真实 SPICE
电路承担（见 `README.md` A 部分）。

| 探针 | 定义 | 维数 | 真值 |
|---|---|---|---|
| M1 | 单模态非线性：主失效轴 $\mathbf a^*$ 上 softplus 陡升 + 名义漂移轴 $\mathbf v_{\rm nom}$ 上 tanh 饱和 + 4 个二次型曲率方向 | $d=90$（30 器件 × 3 参数） | $\tau^*$ 由 `brentq` 反解，使 $P_f$ 恰为 $5\times10^{-5}$ |
| M2 | 四模态：$+\mathbf a_1^*$ 可见主模态、$-\mathbf a_1^*$ 对侧模态、$\mathbf a_3^*$ / $\mathbf a_4^*$ 两个正交隐身模态 | $d=90$ | 闭式 $P_f^*=1-(1-(P_{f1}+P_{f2}))(1-P_{f3})(1-P_{f4})$ |

两者都映射到真实的 HOIST `CircuitSurrogateV16` 张量形状 `(B, 30, 3)`，代理只用
$0\sigma$–$2\sigma$ 先验样本训练（**训练集零失效**），因此代理在失效区没有任何
直接监督——这正是探针要考察的条件。

## 为什么必须用解析探针

机理主张是"换掉某个部件，误差如何变化"，需要三件事同时成立：真值精确、失效轴已知、
模态归属可 0/1 判定。真实电路三者都拿不到（MC 参考本身有 1–3% 的抽样误差，真实轴
和真实模态数未知）。解析 case 把"轴误差""$c$ 误差""权重方差"三者解耦，是 IS /
子集模拟文献的标准验证手段。

代价是：它无法说明"在真实电路上能省多少 SPICE"。这一点由 A 部分的 6 个 SPICE
case 回答（`ota5_joint3m` 模态 2→3、`strongarm30` HL-RF 转 114.9° 把 −93% 拉到 −6%）。

## 目录

```
results/mechanism/m1_m2_5seed/
├── summary_strict_matched_budget_5seed.json   ← 主结果（5 seed × 6 变体，严格同预算）
├── summary_multiseed.json                     ← 汇总
└── seed_42 … seed_46/
    ├── mechanism_report.json                  ← 单 seed 全部变体的原始报告
    └── <case>_<variant>/{summary.json, records.npz}
```

变体（`<case>` ∈ `M1` / `M2_4mode`）：

| 变量名 | 含义 |
|---|---|
| `*_full_bcdis` / `*_4mode_full_closedloop` | 完整 BCDIS（闭环模态发现 + 残差头 + 精确 Voronoi MIS） |
| `*_static_topk_is` | 静态 Top-$K$ → IS，无闭环、无残差头（消融基线） |
| `M1_blind_no_topk` | 丢掉 Top-$K$，用名义/随机梯度定向（证明"轴"是必需的） |
| `M2_4mode_sobol2048_static_is` | 2 倍预算 Sobol QMC ＋ 静态 Top-$K$ → IS（同预算对照） |
| `*_matched_budget` | 严格匹配到 BCDIS 的调用数后截断（避免"多花预算"的质疑） |

`records.npz` 字段与 A 部分一致，可直接画收敛曲线。

## 复现

```bash
python experiments/scripts/mechanism_math_study.py --seeds 42 43 44 45 46
```

默认写入 `results/mechanism/m1_m2_5seed/`，约数分钟（0 次 SPICE）。
