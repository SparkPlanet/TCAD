# DORAX Architecture & Mathematical Overview

This document maps the four stages of **DORAX** (*Device-Guided Orthogonal Ray-Axial Yield Estimation*, IEEE TCAD) to their implementation files in `src/` and `legacy/hoist/v16_surrogate/`.

---

## Stage 1 — Device-Structured Local–Global Interaction Surrogate
- **Code**: [`legacy/hoist/v16_surrogate/model.py`](legacy/hoist/v16_surrogate/model.py), [`experiments/scripts/run_train_surrogate.py`](experiments/scripts/run_train_surrogate.py)
- **Design**: Groups $x \in \mathbb{R}^d$ into $N_{\text{dev}}$ per-transistor parameter vectors $\{x^{(j)} \in \mathbb{R}^p\}$, concatenates learnable MOS type embeddings, encodes each device through a shared two-layer local encoder into $\{\mathbf{h}_j\}$, compresses and concatenates tokens in deterministic netlist order through a lightweight global MLP to produce circuit context $\mathbf{g}$, fuses via multiplicative modulation $[\mathbf{h}_j, \mathbf{h}_j \odot \mathbf{g}, \mathbf{g}]$, and applies mean+max pooling to predict $\hat{y}(x)$.
- **Role**: Trained once on $N_{\text{train}}$ prior SPICE labels ($1{,}024$, or $2{,}048$ on `sram1203`) and permanently frozen thereafter. Never outputs failure probabilities directly; serves purely as a differentiable geometric navigator.

---

## Stage 2 — Top-$K$ Tail Orientation & Randomized Orthogonal iHL-RF Calibration
- **Code**: [`src/bcdis.py`](src/bcdis.py) (`extract_topk_axes`, `calibrate_axis_ihlrf`)
- **Initial axes (0 SPICE)**: Screens $N_{\text{pool}} = 16{,}384$ standard Gaussian candidates with $\hat{y}(x)$, selects $K_f = 64$ highest-margin and $K_b = 64$ closest-to-boundary samples, and clusters normalized input gradients $\nabla_x \hat{y}(x)$ by spherical cosine similarity.
- **Dimension-independent tilt law**: Brackets origin ray $c_0$ along $t\hat{\mathbf{a}}_0$ and evaluates $n_a = 10$ parallel anchor lines $u_j \sim p_\perp$. On a locally planar boundary at tilt angle $\theta = \angle(\hat{\mathbf{a}}_0, \mathbf{a}^*)$,
  $$c(u) = \frac{\beta}{\cos\theta} - u_\parallel \tan\theta \implies \mathrm{std}(c(u)) \approx \tan\theta.$$
- **Randomized orthogonal damped iHL-RF**: Triggered when $\mathrm{std}(c(u)) > \tau_\theta = 0.35$ or anchor bracketing $< 60\%$. Estimates the orthogonal gradient via central differences along $\hat{\mathbf{a}}$ and $r = 12$ randomized orthogonal Gaussian directions ($2(r+1)$ SPICE calls/iter, independent of $d$), applies half-step damped updates monotonically reducing $c_0$, and merges duplicate axes ($\cos > \rho_{\text{merge}} = 0.85$).

---

## Stage 3 — Complement-Space Multimodal Discovery & Closed-Form Voronoi Partitioning
- **Code**: [`src/bcdis.py`](src/bcdis.py) (`discover_complement_modes`, `VoronoiGeometry`)
- **Closed-loop discovery**: Masks covered half-spaces $\mathcal{C}_M = \{x \in \mathbb{R}^d : \max_{1\le m \le M} \mathbf{a}_m^\top x \le \gamma\}$ ($\gamma = 0.25$) and re-queries Top-$K$ surrogate gradients to uncover opposing or orthogonal stealth modes, pruning spurious candidates via a 4-point physical ray screen.
- **Disjoint Voronoi partition**: Partitions $\mathbb{R}^d$ into $V_m = \{x : \mathbf{a}_m^\top x - c_m \ge \mathbf{a}_j^\top x - c_j,\ \forall j \neq m\}$, yielding an exact closed-form lower truncation bound along every parallel line $x(t) = u + t\mathbf{a}_m$:
  $$t_{\mathrm{low}}^{(m)}(u) = \max_{j \neq m:\ \mathbf{a}_j^\top \mathbf{a}_m < 1} \frac{\mathbf{a}_j^\top u + (c_m - c_j)}{1 - \mathbf{a}_j^\top \mathbf{a}_m}.$$

---

## Stage 4 — Orthogonal 1D Axial Boundary-Calibrated Integration
- **Code**: [`src/bcdis.py`](src/bcdis.py) (`AxialSplineProposal`, `RidgeBoundaryHead`, `run_bcdis`)
- **Unit orthogonal likelihood ratio**: Keeps all $(d-1)$ orthogonal coordinates at the exact prior $u \sim p_\perp$ ($w_\perp \equiv 1$), eliminating off-axis $\exp(\|u_c\|^2)$ weight degeneracy by construction.
- **Fixed four-probe 1D MIS residual identity**: Two adaptive secant bracketing probes yield $c_m(u) \to \tilde{c}_m(u) = \max(c_m(u), t_{\mathrm{low}}^{(m)}(u))$, plus $N_r = 2$ physically disjoint probes ($t_1 \sim q_{\mathrm{broad}}$, $t_2 \sim q_{\mathrm{local}}(\cdot\mid u)$) weighted by the balance-heuristic 1D MIS mixture $q_t(t\mid u) = \frac{1}{2}q_{\mathrm{broad}}(t) + \frac{1}{2}q_{\mathrm{local}}(t\mid u)$:
  $$\hat{g}_m(u) = \Phi(-\tilde{c}_m(u)) + \frac{1}{N_r}\sum_{r=1}^{N_r} \frac{\varphi(t_r)}{q_t(t_r\mid u)}\big(\mathbb{I}_{F_m}(u + t_r \mathbf{a}_m) - \mathbb{I}_{\{t_r > \tilde{c}_m(u)\}}\big).$$
  A $10\%$ defensive standard-normal component inside the float64 8-segment rational-quadratic spline $q_{\mathrm{broad}}$ analytically guarantees $\varphi(t)/q_t(t\mid u) \le w_{\max} = 20$ **without weight clipping**.
- **Martingale predictability & variance reduction (Proposition 1)**: Antithetic pairs $(u, -u)$, independent-stream outer control variate ($N_{\mathrm{cv}} = 2{,}048$ pairs with coefficient $\beta_m$ estimated strictly from completed batches $\mathcal{F}_{b-1}$), closed-form ridge boundary-predictor refits, and optional zero-SPICE inter-batch axis smoothing on $\mathcal{F}_{b-1}$ preserve $\mathbb{E}[\hat{P}_f^{(b)} \mid \mathcal{F}_{b-1}] = P_f$ across batches, stopping when $\mathrm{FOM} \le 0.1$ for two consecutive batches.
