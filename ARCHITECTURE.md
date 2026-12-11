# HOIST-BCDIS：算法架构与数学原理

> 本文档记录 `tcad/src/bcdis.py` 的完整流程，逐步给出做法与数学依据。
> 对应论文：*HOIST-BCDIS: Boundary-Calibrated Discriminative Importance Sampling for
> High-Dimensional Circuit Yield Estimation*（ASP-DAC HOIST 的期刊扩展）。

---

## 0. 记号与问题定义

设电路有效失效判定为 $F=\{x:\ g(x)>0\}$，其中 $g$ 为（带符号的）裕度。

* **变量空间**：每个器件参数写作 $p_i=p_i^{(0)}\bigl(1+\sigma z_i\bigr)$，$z_i\sim\mathcal N(0,1)$，$\sigma=0.05$。
  在 $z$ 空间概率密度各向同性：
  $$p(z)=\varphi_d(z)=(2\pi)^{-d/2}e^{-\lVert z\rVert^2/2}$$
* **目标**：
  $$P_f=\Pr\bigl(z\in F\bigr)=\int_{\mathbb R^d}\varphi_d(z)\,\mathbb 1_F(z)\,dz$$
* **典型量级**：$P_f\sim10^{-4}$，$d\in[15,\,1203]$。
* **成本模型**：唯一昂贵的操作是一次 SPICE 仿真（`ngspice`，`alterparam`+`reset`+`destroy`）。
  代理 $\hat f$ 的前向/反向（含输入梯度）为 0 次 SPICE。

**核心难点（三重）**

| 难点 | 表现 | 本文对策 |
|---|---|---|
| D1 稀有事件 | 直接 MC 需 $1/P_f\sim10^4$–$10^5$ 样本 | 沿失效法向做一维 IS（§3.4） |
| D2 代理有偏 | HOIST 在尾部排序可用、绝对值不可用（`strongarm30` 上边界相关性 $-0.09$） | 残差头 + 双层控制变量用 SPICE 在线纠偏（§3.5–3.6） |
| D3 多模态漏检 | Top-$K$ 只看到"代理认为最危险"的区域 | 补空间闭环模态发现（§2.5） |

---

## 1. Stage 0：冻结的器件分离代理

`CircuitSurrogateV16`（HOIST 原结构）由 1,024 个历史 SPICE 样本训练后**冻结**，提供

$$\hat f:\ \mathbb R^d\to\mathbb R,\qquad \nabla_z\hat f(z)\in\mathbb R^d$$

用途仅两处：**选方向**（§2.1）与**导航探针位置**（§3.4）。**任何概率数字都不来自代理。**

---

## 2. Stage 1–2：从方向到"可积的一维可靠性问题"

### 2.1 Top-$K$ 与梯度聚类（0 SPICE）

在池 $z^{(1..N)}\sim\mathcal N(0,I)$（$N=16{,}384$）上算裕度
$$m_i=\operatorname{sign}\cdot\bigl(\hat f(z^{(i)})-\tau\bigr)$$

用**双堆**取 $K=64$ 个最大裕度（失效候选）+ $K=64$ 个最小裕度（边界候选），共 $2K=128$ 点。
对这些点算 $\nabla\hat f$，归一化后做**球面余弦 leader 聚类**：

* 剔除占比 $<12\%$ 的噪点簇；
* 中心余弦 $\ge0.75$ 的合并；
* 簇内梯度取均值并归一化：

$$\mathbf a_m=\frac{\sum_{i\in C_m}\nabla\hat f(z^{(i)})}{\bigl\lVert\sum_{i\in C_m}\nabla\hat f(z^{(i)})\bigr\rVert}$$

**数学依据**：失效面局部为 $g(z)=0$，其法向为 $\nabla g$。同一失效"模态"上的点共享同一法向，
故梯度聚类 ≈ 把失效面分解成若干近似超平面片。

### 2.2 射线定界：可靠度指标初值（4–8 SPICE）

沿 $t\mathbf a_m$ 打 4 点（$t=t_0,t_0+1,t_0+2,t_0+3$），找 $r(t_i)\le0<r(t_{i+1})$ 后线性插值：

$$c_0^{\text{ray}}=t_i-\frac{r(t_i)\,(t_{i+1}-t_i)}{r(t_{i+1})-r(t_i)}$$

若整段同号则向外/向内各再扩 4 点。若全段不失效，返回 $t_{\max}$（供 §2.4 剪枝）。

### 2.3 十条锚点线：检验"是否为 MPP 处法向"（20 SPICE）

**几何事实**：设真实法向 $\mathbf a_*$ 与 $\mathbf a$ 夹角 $\theta$，$\mathbf e=\mathbf a_*-\cos\theta\,\mathbf a$，则平行线族 $u+t\mathbf a$ 的穿越位置为

$$c(u)=\frac{c_*}{\cos\theta}-\tan\theta\,(\mathbf e^\top u)$$

于是

$$\operatorname{std}_u\bigl[c(u)\bigr]\approx\tan\theta\cdot\operatorname{std}(\mathbf e^\top u)\ \approx\ \tan\theta$$

**做法**：取 10 个最分散的正交基准（最远点采样，FPS），每条线在 $c_0\pm0.35$ 各打一点：

$$s_j=\frac{r(t_j^+)-r(t_j^-)}{0.7},\qquad c_j=c_0-\frac{\bar r_j}{s_j},\qquad
\text{brk}=\frac1{10}\sum_j\mathbb 1\bigl[(r^+_j>0)\ne(r_j^->0)\bigr]$$

**两点插值的误差**（Taylor 展开 $r(t)=s(t-c_*)+\tfrac12\kappa(t-c_*)^2$）：

$$c_j-c_*\approx-\frac{\kappa\,ab}{2s}\quad(a\approx b=0.35)$$

实测 `ring7_band`：$\kappa=0.224$，$s=8.40$ → 误差 $-1.6\times10^{-3}$（$c_0$ 的 `0.04%`），
对 $P_f$ 的影响 $\bigl|\varphi/\Phi\bigr|\cdot\delta c=3.88\times0.0016=\mathbf{0.66\%}$。

**为什么 2 点够用（误差预算）**：

| 误差源 | 量级 | 占比 |
|---|---|---|
| 单线求根 $\kappa ab/2s$ | $1.6\times10^{-3}$ | 方差占比 **0.03%** |
| 线间采样 $\sigma_u/\sqrt n$ | $0.086/\sqrt{10}=2.7\times10^{-2}$ | **主导** |

故同样 20 次 SPICE：`10 线 × 2 点` 优于 `1 线 × 20 点`（后者 $\sigma_u/\sqrt1=0.086$）。

### 2.4 伪模态剪枝

若某候选模态在**全部**物理探针（≥24 点）上 **0 次失效**，则剔除：

$$\text{keep}=\{m:\ \exists\,y\text{ with } \operatorname{sign}(y-\tau)>0\}$$

`strongarm30` 实测 `3→2`。**不破坏无偏性**：剪枝在 Stage 3 之前，Voronoi 只用保留轴重算，
仍满足 $\bigcup_m V_m=\mathbb R^d$。

### 2.5 补空间模态发现（闭环，4 + 24 SPICE/新模态）

在**已覆盖正向尾巴之外**重新搜索：

$$\mathcal U=\Bigl\{z\sim\mathcal N(0,I):\ \max_m\mathbf a_m^\top z\le\rho\Bigr\},\quad\rho=0.25$$

在 $\mathcal U$ 内取 Top-64 → 梯度聚类（`cos=0.50`, `min_frac=0.12`）→ 去重（$\max_m\mathbf a_m^\top\mathbf a_{\text{cand}}<0.55$）
→ **4 点射点物理验真**（窗口 $[c_{\min}-0.2,\ c_{\min}+2.8]$）→ 通过则 `add_mode` 并跑 §2.2–2.3。

**为什么单式子覆盖所有情形**：正向尾巴被遮（$\mathbf a_m^\top z>0.25$），而反向（$-\mathbf a_m$）、
正交、斜交模态都满足 $\max_m\mathbf a_m^\top z\le0.25$ 而被保留；采样仍是标准正态 → 无分布外点。

`ota5_joint3m` 实测 `2→3`（新模态 $\max\cos=0.399$，$c_0=3.97\sigma$，贡献 $1.93\times10^{-5}$，MC 真值 $2.00\times10^{-5}$）。

### 2.6 残差头与轴向提案

**残差头**（$u\mapsto c$ 的映射 + 不确定度）：

$$\hat c(u)=\underbrace{\hat t_{\text{surr}}(u)}_{\text{冻结代理}}+\Delta_\theta(u),\qquad \sigma_t(u)$$

用 10 个实测 $(u_j,c_j)$ 起步，**每批 Stage-3 结束后增量重训**。
实测边界相关性：`ring7` $-0.51\to0.989$；`ota5` $0.53\to0.918$；`strongarm` $-0.09\to0.971$。

**轴向提案** $q_t(t)$：单调样条，由 probit 初值拟合，$\text{slope}=\min(1/\operatorname{std}_c,15)$。

### 2.7 Stage 2 成本与非线性判据

| 步骤 | SPICE / 模态 |
|---|---|
| 射线定界 | 4–8 |
| 十条锚点 | 20 |
| HL-RF 纠偏（条件触发） | 0 或 $\approx32\times$轮数（≤12） |
| **典型合计** | **24** |

**HL-RF（Hasofer–Lind–Rackwitz–Fiessler）纠偏**仅在 $\operatorname{std}>0.35$ 或 $\text{brk}<0.60$ 时触发：

1. 在物理边界点 $x_0=c_0\mathbf a$ 测 12 个正交方向的方向导数 $d_i=\nabla g\cdot U_i$（26 SPICE/轮）；
2. 最小范数子空间投影（Tikhonov 正则）
$$\mathbf g_\perp=U^\top(UU^\top+0.05\bar d I)^{-1}\mathbf d,\qquad \mathbf g=g_\parallel\mathbf a+\mathbf g_\perp,\qquad \mathbf a'=\frac{\mathbf g}{\lVert\mathbf g\rVert}$$
3. 重测 $c_0'$，**仅当 $c_0'<c_0-0.03$ 接受**（单调下降保证）。

`strongarm30`：$4.10\to3.51\sigma$，轴旋转 $114.9^\circ$，`mpp_iters=3`。

---

## 3. Stage 3：一维轴向 IS（严格无偏）

### 3.1 Voronoi 划分：多模态不重不漏

模态 $m$ 的裕度 $s_m(x)=\mathbf a_m^\top x-c_m$。按"裕度最大"划分：

$$V_m=\{x:\ s_m(x)\ge s_j(x)\ \forall j\ne m\}$$

在 $x=u+t\mathbf a_m$ 下解 $s_m\ge s_j$：

$$\boxed{\ t_{\text{low},m}(u)=\max_{j\ne m}\frac{u^\top\mathbf a_j+c_m-c_j}{1-\mathbf a_j^\top\mathbf a_m}\ }$$

**命题（不重不漏）**：$\bigsqcup_m\bigl(H_m\cap V_m\bigr)=\bigcup_m H_m$，$H_m=\{s_m\ge0\}$。

*证明*：取 $x\in\bigcup_k H_k$，令 $m=\arg\max_j s_j(x)$。则 $s_m(x)\ge s_{\text{some}}(x)\ge0$，故 $x\in H_m$；
又由 $m$ 定义 $x\in V_m$，即 $x\in H_m\cap V_m$。反向包含显然。$\square$

于是 $\sum_mP(H_m\cap V_m)=P_f$，可逐模态独立估计后相加。

### 3.2 正交精确抽样：41 维权重恒为 1

取 $z\sim\mathcal N(0,I)$，令 $t=\mathbf a^\top z$、$u=z-t\mathbf a$。则

$$u\sim\mathcal N\bigl(0,\ I-\mathbf a\mathbf a^\top\bigr),\qquad u\perp\!\!\!\perp t,\qquad t\sim\mathcal N(0,1)$$

（因 $(I-\mathbf a\mathbf a^\top)$ 幂等，且 $\operatorname{Cov}(u,t)=(I-\mathbf a\mathbf a^\top)\mathbf a=0$。）

**全空间分解**：$p(x)=\varphi(t)\,p_\perp(u)$，其中 $p_\perp=\mathcal N(0,I_\perp)$。

构造全维提案
$$q(x)=q_t\bigl(\mathbf a^\top x\bigr)\,p_\perp\bigl(x-(\mathbf a^\top x)\mathbf a\bigr)$$

则权重
$$\frac{p(x)}{q(x)}=\frac{\varphi(t)\,p_\perp(u)}{q_t(t)\,p_\perp(u)}=\frac{\varphi(t)}{q_t(t)}$$

**正交 41 维的密度比恒等于 1**，方差贡献为 0。代码断言 `weights.max() <= 20`。

> 等价说法：先做正交变换 $Q=[\mathbf a,\mathbf e_2,\dots]$（$\lvert\det Q\rvert=1$），
> $y=Q^\top z$ 仍是标准正态。故"沿组合方向 IS"与"沿坐标轴 IS"在测度上完全等价。

**与 baseline 的对比**：它们的 $q=\mathcal N(c,I)$ 在旋转坐标下正交部分为 $\mathcal N(u_c,I)$，于是

$$\mathbb E_q\Bigl[\bigl(\tfrac{p}{q}\bigr)^2\Bigr]=e^{\lVert u_c\rVert^2}$$

| 方法 | $\lVert u_c\rVert$ | 二阶矩 |
|---|---|---|
| BCDIS | $0$（构造） | $1$ |
| MNIS（强设计搜索） | 2.57 | $7.4\times10^2$ |
| HSCS | 5.0–5.9 | $10^{11}$–$10^{15}$ |
| AIS/ACS | 6.59 | $7\times10^{18}$ |

相对标准误 $\approx\sqrt{e^{43}/N}$，$N=25{,}000$ 仍为 $10^7$ 量级 → 结构性不可收敛。

### 3.3 每批：对偶线对

每批每模态取 `batch_pairs=8` 对**对偶线**（$u,-u$），合成 16 条线。
因 $p_\perp$ 对称，$\tfrac12[\Phi(-c(u))+\Phi(-c(-u))]$ 仍无偏，且消掉一阶奇分量（方差减半以上）。

### 3.4 每条线 2 次 SPICE 求 $c_i$

1. 残差头预测 $\hat t_i$，打第 1 点；
2. 自适应窗口 $\delta_i=\mathrm{clip}(2.2\sigma_{t,i},\,0.10,\,0.50)$，按 $r_1$ 符号走一步打第 2 点；
3. 割线求根
$$c_i=\hat t_i-\frac{r_{1,i}}{r_{2,i}-r_{1,i}}\,(t_{2,i}-t_{1,i})$$

实测夹逼率 `1.0`（`ring7`），误差 $\sim1.6\times10^{-3}$。

### 3.5 控制变量恒等式：$c$ 不准也不引入偏差

主项解析：

$$g_i=\Phi\bigl(-\max(c_i,\,t_{\text{low},i})\bigr)$$

残差修正（**零均值**）：

$$\text{res}_i=\mathbb E_{q_t}\Bigl[w(t)\bigl(\mathbb 1_F-\mathbb 1[t>c_i]\bigr)\mathbb 1[t\ge t_{\text{low}}]\Bigr]$$

**关键恒等式**（对任意 $c$、任意 $q_t$ 成立）：

$$\mathbb E_{q_t}\bigl[w(t)\,\mathbb 1[t>c]\mathbb 1[t\ge t_{\text{low}}]\bigr]
=\int_{\max(c,t_{\text{low}})}^{\infty}\varphi(t)dt=\Phi\bigl(-\max(c,t_{\text{low}})\bigr)$$

故

$$g_i+\text{res}_i=\Phi\bigl(-\max(c_*,t_{\text{low}})\bigr)=\text{该线真实概率}\quad(\text{精确})$$

> **$c$ 的误差只影响方差，不影响偏差**。数值验证：$c$ 错 1.2σ → 结果 `-1.9%`；错 2.2σ → `+0.5%`。

**MIS 提案**（balance heuristic，权重上界 20）：

$$q_t=\tfrac12\bigl(q_{\text{broad}}+q_{\text{local}}\bigr),\quad
w=\frac{\varphi}{q_t}=\exp\Bigl(\log2-\operatorname{logaddexp}\bigl(\log\tfrac{\varphi}{q_{\text{broad}}},\log\tfrac{\varphi}{q_{\text{local}}}\bigr)\Bigr)$$

* $q_{\text{broad}}$：单调样条（覆盖全尾，保支撑）；
* $q_{\text{local}}=\mathcal N(\hat c_i,\sigma_{\text{loc},i}^2)$，$\sigma_{\text{loc}}=\mathrm{clip}(0.5\lvert\Delta t\rvert,0.04,0.25)$ 或未夹逼时 $\mathrm{clip}(\lvert\Delta t\rvert,0.10,0.35)$。

### 3.6 外层控制变量（0 SPICE）

用 $N_c=2{,}048$ 对**纯代理**线（0 SPICE）估计 $\hat\mu_{\text{surr}}$，LOO-CV 选 $\beta$：

$$\hat y_i=\beta\hat\mu_{\text{surr}}+\bigl(\hat g_i-\beta\hat\mu_{\text{surr}}^{\text{pair}}\bigr)$$

$\beta$ 取任何值都不破坏无偏（差分项条件期望为 0），只为降方差。
`ring7`：$\beta\approx0.88$–$1.0$，外层相关性 `0.89–0.995`，方差再降 `20–40%`。

### 3.7 鞅池化与停机

$$\hat P_{f,m}=\frac1{N_m}\sum_{b}\sum_{i}\hat y_{m,b,i},\qquad
\widehat{\mathrm{Var}}(\hat P_{f,m})=\frac1{N_m^2}\sum_b\Bigl(n_b s_b^2+n_b^2\beta_b^2\widehat{\mathrm{Var}}(\hat\mu_{\text{surr},b})\Bigr)$$

$$\hat P_f=\sum_m\hat P_{f,m},\qquad
\mathrm{SE}=\sqrt{\sum_m\widehat{\mathrm{Var}}(\hat P_{f,m})},\qquad
\mathrm{FOM}=\frac{\mathrm{SE}}{\hat P_f}$$

**跨模态可加性**：不同模态的线由独立随机流生成、跨批鞅差不相关 → 方差严格可加。

**停机**：每模态 ≥ `min_pairs=16` 对线 **且** `FOM ≤ target(0.10)` 连续 2 批；且必须先跑过一次模态发现。

---

## 4. 无偏性总结

$$\mathbb E[\hat P_f]=\sum_m\underbrace{\mathbb E_u\bigl[\Phi(-\max(c_*(u),t_{\text{low}}(u)))\bigr]}_{=P(H_m\cap V_m)}+\sum_m\underbrace{\mathbb E[\text{res}_m]}_{=0}=P_f$$

无偏性只需三个条件：① $q$ 全支撑；② 权重有闭式；③ **失效标签真实**（全部来自 SPICE）。
代理准确度、$\mathbf a$ 的精度、$c$ 的精度、$\beta$ 的取值，**全部只影响方差**。

---

## 5. 为什么必须做"曲面积分"而不是 $\Phi(-\beta)$

经典 FORM：$P_f\approx\Phi(-\beta)$，即把曲面临时当平面。我们计算

$$\mathbb E_u\bigl[\Phi(-c(u))\bigr]\quad\text{vs}\quad\Phi(-\beta)$$

实测（`records.npz` 的真实穿越点）：

| 电路 | 模态 | $\operatorname{std}(c)$ | $\mathbb E[\Phi(-c)]$ | $\Phi(-\bar c)$ | 比值 |
|---|---|---|---|---|---|
| `ring7_band` | 0 | 0.163 | 1.13e-4 | 9.45e-5 | 1.19× |
| `ring7_band` | 1 | 0.174 | 7.36e-5 | 5.73e-5 | 1.28× |
| **`strongarm30`** | 0 | 0.772 | 5.48e-4 | 7.11e-5 | **7.70×** |
| **`strongarm30`** | 1 | 1.124 | 1.33e-3 | 5.32e-5 | **25.0×** |
| `ota5_joint3m` | 0 | 0.349 | 5.19e-5 | 2.68e-5 | 1.94× |
| `ota5_joint3m` | 1 | 0.286 | 5.08e-5 | 3.41e-5 | 1.49× |
| `ota5_joint3m` | 2 | 0.169 | 5.22e-5 | 4.28e-5 | 1.22× |

* 近平面（`ring7`）→ 比值 $\to1$，与 FORM 一致（自检通过）；
* 强弯曲（`strongarm`）→ FORM 低估 `7.7–25×`，正对应原 HOIST 的 `-93%`。

**结论**：FORM 是 BCDIS 在 $c(u)\equiv\beta$ 时的特例；BCDIS 严格包含它但不继承其线性化偏差。

---

## 6. 关键数值结果

| 电路 | $d$ | 模态 | MC 真值 | BCDIS | 误差 | FOM | SPICE | 加速 |
|---|---|---|---|---|---|---|---|---|
| `ota5_joint3m` | 15 | 3 | 1.500e-4 (500k) | **1.541e-4** | +2.7% (0.24σ) | 0.036 | 1,672 | 299× |
| `strongarm30` | 30 | 2 | 7.300e-4 (100k) | **6.859e-4** | −6.0% (0.52σ) | 0.094 | 2,592 | 38.6× |
| `ring7_band` | 42 | 2 | 1.900e-4 (200k) | **1.841e-4** | −3.1% (0.19σ) | 0.031 | 1,456 | 137× |

解析探针（`M1` / `M2`，**不属于基准**、0 次 SPICE；精确解析真值、严格同预算 5 seed）：

> 这两个探针只用于机理归因，不进入精度对比表；精度主张由 §6 上表的 6 个真实电路承担。

| Case | Static Top-$K\to$IS | BCDIS |
|---|---|---|
| M1（单模态） | abs_err 15.5%±5.5%，FOM 0.131 | **7.4%±4.4%，FOM 0.087** |
| M2（4 模态） | 1.0/4 模态，pf −77.3% | **4.0/4 模态，+3.2%** |

---

## 7. 复杂度与预算

| 阶段 | SPICE | 备注 |
|---|---|---|
| Stage 1 | 0 | 代理 + 梯度 |
| Stage 2 | $\approx24$/模态 (+32/HL-RF 轮) | 物理标定 |
| Stage 3 | $4\times16\times B\times M$（$B$ 批） | 每线 4 点（2 探针 + 2 修正） |
| 合计（`ring7`） | **432 新 / 1,456 总** | 含 1,024 历史训练 |

**对比**：同预算 25,000 的原生 MNIS/HSCS/AIS/ACS 在 42D 平坦失效面上仍不收敛（§3.2）。

---

## 8. 已知限制

1. **需要正确的模态方向**：$\mathbf a$ 错了靠 §2.3 修；若整体漏模态（§2.5 未发现），则产生真偏差。
2. **极平坦且极稀疏**：若 $\operatorname{std}(c)$ 极大且 $\text{brk}$ 极低，HL-RF 也无法校准（`strongarm` Mode 1：仅占 11%）。
3. **样例极值**：$P_f<10^{-6}$ 时 $c_0>4.8\sigma$，两点探针窗口与 margin 分辨率需重新标定。
