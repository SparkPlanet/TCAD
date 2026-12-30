"""Generate flagship double-column architecture overview of the DORAX yield-estimation
framework (Fig. 5) in unified AdaTimer low-saturation pastel palette.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Wedge
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[2]
OUT_PDF = ROOT / "TCAD_DORAX/figs/fig_m0_overview.pdf"
OUT_PNG = ROOT / "paper_assets/previews/fig_m0_overview.png"


def draw_grad_rbox(
    ax, x, y, w, h, c_top, c_bot, ec="#1f2937", lw=1.02, ls="-", r=0.06,
    shadow=False, zorder=2,
):
    if shadow:
        sh = FancyBboxPatch(
            (x + 0.022, y - 0.022), w, h,
            boxstyle=f"round,pad=0.0,rounding_size={r}",
            facecolor="#e5e7eb", edgecolor="none", zorder=zorder - 0.5,
        )
        ax.add_patch(sh)

    clip_box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor="none", edgecolor="none", zorder=zorder,
    )
    ax.add_patch(clip_box)

    cmap = LinearSegmentedColormap.from_list("vgrad", [c_bot, c_top])
    grad = np.linspace(0.0, 1.0, 48).reshape(48, 1)
    im = ax.imshow(
        grad, aspect="auto", origin="lower", cmap=cmap,
        extent=[x, x + w, y, y + h], zorder=zorder,
    )
    im.set_clip_path(clip_box)

    border = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor="none", edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder + 0.4,
    )
    ax.add_patch(border)
    return border


def draw_rbox(ax, x, y, w, h, fc, ec="#1f2937", lw=0.92, ls="-", r=0.05, shadow=False, zorder=2):
    if shadow:
        ax.add_patch(FancyBboxPatch(
            (x + 0.020, y - 0.020), w, h,
            boxstyle=f"round,pad=0.0,rounding_size={r}",
            facecolor="#e5e7eb", edgecolor="none", zorder=zorder - 0.5,
        ))
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(box)
    return box


def draw_arrow(ax, x0, y0, x1, y1, color="#1f2937", lw=1.10, ls="-", rad=0.0,
               hl=4.0, hw=2.3, zorder=7):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle=f"-|>,head_length={hl},head_width={hw}",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(arr)


def draw_strip(ax, x, y, w, h, colors, ec="#1f2937", lw=0.65, horizontal=True, zorder=4):
    n = len(colors)
    if horizontal:
        cw = w / n
        for i, col in enumerate(colors):
            ax.add_patch(patches.Rectangle(
                (x + i * cw, y), cw, h, facecolor=col, edgecolor=ec, lw=lw, zorder=zorder,
            ))
    else:
        ch = h / n
        for i, col in enumerate(colors):
            ax.add_patch(patches.Rectangle(
                (x, y + i * ch), w, ch, facecolor=col, edgecolor=ec, lw=lw, zorder=zorder,
            ))


def draw_mini_nn(ax, x, y, w, h, zorder=4):
    """Clean 3-4-3 neural network glyph inside the Surrogate Navigator card."""
    layers = [3, 4, 3]
    xs = np.linspace(x + w * 0.16, x + w * 0.84, len(layers))
    coords = []
    for li, n in enumerate(layers):
        ys = np.linspace(y + h * 0.16, y + h * 0.84, n)
        coords.append([(xs[li], yy) for yy in ys])
    for li in range(len(layers) - 1):
        for (x0, y0) in coords[li]:
            for (x1, y1) in coords[li + 1]:
                ax.plot([x0, x1], [y0, y1], color="#64748b", lw=0.52, alpha=0.80, zorder=zorder)
    cols = ["#ffffff", "#cfe2f3", "#93bee8"]
    for li, pts in enumerate(coords):
        for (nx, ny) in pts:
            ax.add_patch(patches.Circle(
                (nx, ny), 0.034, facecolor=cols[li], edgecolor="#1f2937", lw=0.70, zorder=zorder + 1,
            ))


def draw_axes_calib_panel(ax, x, y, w, h, zorder=4):
    """Geometric panel: curved boundary, parallel anchor lines, and damped iHL-RF rotation."""
    draw_rbox(ax, x, y, w, h, fc="#fcfdfd", ec="#cbd5e1", lw=0.70, r=0.04, zorder=zorder - 1)

    uy = np.linspace(y + 0.06, y + h - 0.06, 60)
    yc = y + h * 0.48
    tx = x + w * 0.64 + 0.10 * ((uy - yc) / (h * 0.46)) ** 2
    ax.fill_betweenx(uy, tx, x + w - 0.04, color="#f4cccc", alpha=0.85, zorder=zorder)
    ax.plot(tx, uy, color="#8c3b3b", lw=1.10, zorder=zorder + 1)

    ox, oy = x + w * 0.14, yc
    ax.scatter([ox], [oy], s=13, color="#1f2937", zorder=zorder + 4)

    for dy in [-0.18, 0.0, 0.18]:
        ry = yc + dy
        rx_end = x + w * 0.64 + 0.10 * (dy / (h * 0.46)) ** 2
        ax.plot([x + 0.06, rx_end], [ry, ry], color="#38573c", lw=0.76, ls="--", zorder=zorder + 2)
        ax.scatter([rx_end], [ry], s=13, color="#d9ead3", edgecolor="#2f5d50", lw=0.70, zorder=zorder + 3)

    # Tilted surrogate axis a_0 -> calibrated axis a_m
    ax.annotate(
        "", xy=(x + w * 0.54, yc + 0.22), xytext=(ox, oy),
        arrowprops=dict(arrowstyle="-|>", mutation_scale=7.8, color="#94a3b8", lw=1.0),
        zorder=zorder + 2,
    )
    ax.annotate(
        "", xy=(x + w * 0.60, yc), xytext=(ox, oy),
        arrowprops=dict(arrowstyle="-|>", mutation_scale=8.4, color="#2f5d50", lw=1.30),
        zorder=zorder + 4,
    )
    arc = FancyArrowPatch(
        (x + w * 0.44, yc + 0.16), (x + w * 0.49, yc + 0.025),
        arrowstyle="-|>,head_length=2.6,head_width=1.6",
        connectionstyle="arc3,rad=-0.28", color="#8c3b3b", lw=0.90, zorder=zorder + 5,
    )
    ax.add_patch(arc)

    ax.text(x + w * 0.47, yc + 0.235, r"$\hat{\mathbf{a}}_0$", ha="center", va="bottom",
            fontsize=6.5, color="#64748b", fontweight="bold", zorder=zorder + 5)
    ax.text(x + w * 0.39, yc - 0.10, r"$\mathbf{a}_m$", ha="center", va="center",
            fontsize=7.0, color="#2f5d50", fontweight="bold", zorder=zorder + 5)
    ax.text(x + w * 0.85, yc, r"$F$", ha="center", va="center",
            fontsize=7.0, color="#8c3b3b", fontweight="bold", style="italic", zorder=zorder + 5)


def draw_voronoi_panel(ax, x, y, w, h, zorder=4):
    """Geometric panel: 3-mode linear Voronoi partition disk V_1, V_2, V_3."""
    draw_rbox(ax, x, y, w, h, fc="#fcfdfd", ec="#cbd5e1", lw=0.70, r=0.04, zorder=zorder - 1)

    cx, cy = x + w * 0.50, y + h * 0.50
    rad = min(w, h) * 0.41
    sectors = [
        (-25, 95,  "#cfe2f3", 35,  "#334155", r"$V_1$"),
        (95,  215, "#fce5cd", 155, "#8a5a32", r"$V_2$"),
        (215, 335, "#d9ead3", 275, "#2f5d50", r"$V_3$"),
    ]
    for a1, a2, fc, ang_deg, col, lbl in sectors:
        ax.add_patch(Wedge((cx, cy), rad, a1, a2, facecolor=fc, edgecolor="#475569", lw=0.78, zorder=zorder))
        ang = np.deg2rad(ang_deg)
        ax.annotate(
            "", xy=(cx + rad * 0.68 * np.cos(ang), cy + rad * 0.68 * np.sin(ang)),
            xytext=(cx, cy),
            arrowprops=dict(arrowstyle="-|>", mutation_scale=7.4, color=col, lw=1.05),
            zorder=zorder + 2,
        )
        lx = cx + rad * 0.77 * np.cos(np.deg2rad(ang_deg + 26))
        ly = cy + rad * 0.77 * np.sin(np.deg2rad(ang_deg + 26))
        ax.text(lx, ly, lbl, ha="center", va="center", fontsize=6.4, fontweight="bold", color=col, zorder=zorder + 3)
    ax.scatter([cx], [cy], s=13, color="#1f2937", zorder=zorder + 4)


def draw_1d_integrator_panel(ax, x, y, w, h, zorder=4):
    """Geometric panel: exact 1D Gaussian tail + 1D MIS correction (2 secant + 2 MIS)."""
    draw_rbox(ax, x, y, w, h, fc="#fcfdfd", ec="#cbd5e1", lw=0.70, r=0.04, zorder=zorder - 1)

    t = np.linspace(0.0, 1.0, 140)
    xs = x + 0.08 + t * (w - 0.17)
    base_y = y + 0.14
    peak_h = h - 0.30
    bell = np.exp(-0.5 * ((t - 0.28) / 0.19) ** 2) * peak_h
    ys = base_y + bell

    # Horizontal axis t
    ax.annotate(
        "", xy=(x + w - 0.04, base_y), xytext=(x + 0.05, base_y),
        arrowprops=dict(arrowstyle="-|>", mutation_scale=6.8, color="#475569", lw=0.78),
        zorder=zorder,
    )
    ax.text(x + w - 0.06, base_y - 0.08, r"$t$", ha="center", va="center",
            fontsize=7.0, color="#334155", fontweight="bold", zorder=zorder + 3)

    # Discrepancy slice Delta_m & analytical tail Phi(-c_tilde)
    c_t = 0.60
    m_disc = (t >= 0.49) & (t <= c_t)
    m_tail = t >= c_t
    ax.fill_between(
        xs[m_disc], base_y, ys[m_disc], facecolor="#f4cccc", edgecolor="#8c3b3b",
        hatch="////", lw=0.42, zorder=zorder + 1,
    )
    ax.fill_between(
        xs[m_tail], base_y, ys[m_tail], facecolor="#d9ead3", alpha=0.95, zorder=zorder + 1,
    )
    ax.plot(xs, ys, color="#1f2937", lw=1.18, zorder=zorder + 2)

    # 1D proposal q_t(t|u)
    q_y = base_y + np.exp(-0.5 * ((t - c_t) / 0.13) ** 2) * peak_h * 0.62
    ax.plot(xs, q_y, color="#476c9b", lw=1.02, ls="--", zorder=zorder + 2)

    # Vertical threshold line c_tilde_m(u)
    cx_t = x + 0.08 + c_t * (w - 0.17)
    ax.plot([cx_t, cx_t], [base_y, y + h - 0.14], color="#2f5d50", lw=1.02, zorder=zorder + 2)

    # 2 secant bracket probes (amber diamonds) + 2 1D MIS correction probes (crimson & green dots)
    sec_xs = [x + 0.08 + 0.560 * (w - 0.17), x + 0.08 + 0.645 * (w - 0.17)]
    mis_xs = [x + 0.08 + 0.510 * (w - 0.17), x + 0.08 + 0.745 * (w - 0.17)]
    ax.scatter(sec_xs, [base_y + 0.022, base_y + 0.022], s=17, marker="D",
               color="#f59e0b", edgecolor="#1f2937", lw=0.52, zorder=zorder + 4)
    ax.scatter(mis_xs, [base_y + 0.022, base_y + 0.022], s=20, marker="o",
               color=["#b91c1c", "#2f5d50"], edgecolor="#1f2937", lw=0.52, zorder=zorder + 4)

    # Non-overlapping crisp inline labels
    ax.text(x + 0.08, y + h - 0.095, r"$u \!\sim\! p_\perp^{(m)}$ (prior)",
            ha="left", va="center", fontsize=5.8, color="#475569", style="italic", zorder=zorder + 4)
    ax.text(x + 0.15, base_y + peak_h * 0.68, r"$\varphi(t)$", ha="center", va="center",
            fontsize=6.6, color="#1f2937", fontweight="bold", zorder=zorder + 4)
    ax.text(cx_t + 0.04, y + h - 0.095, r"$\tilde{c}_m(u)$", ha="left", va="center",
            fontsize=6.4, color="#2f5d50", fontweight="bold", zorder=zorder + 4)
    ax.text(x + 0.08 + 0.78 * (w - 0.17), base_y + peak_h * 0.56, r"$q_t$", ha="left", va="center",
            fontsize=6.5, color="#476c9b", fontweight="bold", zorder=zorder + 4)
    ax.text(x + 0.08 + 0.87 * (w - 0.17), base_y + peak_h * 0.21, r"$\Phi(-\tilde{c})$", ha="center", va="center",
            fontsize=5.8, color="#2f5d50", fontweight="bold", zorder=zorder + 4)
    ax.text(x + 0.08 + 0.53 * (w - 0.17), base_y - 0.08, r"$\Delta_m$", ha="center", va="center",
            fontsize=6.2, color="#8c3b3b", fontweight="bold", zorder=zorder + 4)


def main() -> None:
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "mathtext.fontset": "stix",
    })

    fig, ax = plt.subplots(figsize=(7.16, 2.52))
    ax.set_xlim(0.0, 7.16)
    ax.set_ylim(0.0, 2.52)
    ax.axis("off")
    plt.subplots_adjust(left=0.003, right=0.997, top=0.992, bottom=0.008)

    ec_dark = "#1f2937"
    tx_dark = "#111111"
    tx_sub  = "#475569"
    c_nav   = "#3b5d85"

    # =========================================================================
    # 0. Input: Prior SPICE Dataset D_0
    # =========================================================================
    ax.text(0.24, 1.82, r"$\mathcal{D}_0$", ha="center", va="center",
            fontsize=8.8, fontweight="bold", color=tx_dark)
    for dy_in in [1.50, 1.29, 1.08]:
        draw_strip(ax, 0.05, dy_in, 0.38, 0.125, ["#f1f5f9", "#e2e8f0", "#cbd5e1"], horizontal=True)
    ax.text(0.24, 0.91, r"$N_{\mathrm{train}}$ SPICE", ha="center", va="center",
            fontsize=6.3, color=tx_sub)

    draw_arrow(ax, 0.45, 1.35, 0.62, 1.35, color=ec_dark, lw=1.10)

    # =========================================================================
    # 1. Pillar 1: Device-Structured Surrogate Navigator (Sec. III-B)
    # =========================================================================
    draw_grad_rbox(
        ax, 0.63, 0.62, 0.90, 1.56,
        c_top="#e6f0fb", c_bot="#ffffff", ec=ec_dark, lw=1.02, r=0.06, shadow=True, zorder=2,
    )
    ax.text(1.08, 2.03, "Surrogate", ha="center", va="center", fontsize=7.4, fontweight="bold", color=tx_dark, zorder=5)
    ax.text(1.08, 1.88, "Navigator", ha="center", va="center", fontsize=7.4, fontweight="bold", color=tx_dark, zorder=5)
    ax.text(1.08, 1.73, "(Fig. 3, Sec. III-B)", ha="center", va="center", fontsize=5.9, color=tx_sub, zorder=5)

    draw_mini_nn(ax, 0.72, 0.98, 0.72, 0.65, zorder=4)
    ax.text(1.08, 0.85, "Local–Global Net", ha="center", va="center",
            fontsize=6.1, color=tx_sub, style="italic", zorder=5)
    ax.text(1.08, 0.71, "Trained once", ha="center", va="center",
            fontsize=5.9, color=c_nav, fontweight="bold", zorder=5)

    # Arrow from Surrogate Navigator -> Closed-Loop Discovery
    draw_arrow(ax, 1.53, 1.39, 1.94, 1.39, color=ec_dark, lw=1.10)
    ax.text(1.735, 1.62, r"Top-$K$", ha="center", va="center", fontsize=6.2, fontweight="bold", color=tx_dark)
    ax.text(1.735, 1.49, r"$\nabla_x\hat{y}(x)$", ha="center", va="center", fontsize=6.5, fontweight="bold", color=tx_dark)
    ax.text(1.735, 1.26, "0 SPICE", ha="center", va="center", fontsize=5.8, color=c_nav, style="italic")

    # =========================================================================
    # 2. Pillar 2: Closed-Loop Discovery & Calibration (Secs. III-B & III-C)
    # =========================================================================
    draw_rbox(ax, 1.95, 0.43, 2.38, 1.99, fc="#f8fafc", ec="#94a3b8", lw=0.92, ls="--", r=0.07, zorder=1)
    ax.text(3.14, 2.29, "Calibration & Mode Discovery (III-B, III-C)",
            ha="center", va="center", fontsize=6.0, fontweight="bold", color=tx_dark, zorder=5)

    # Sub-card 2A: Physical Axis Calibration (Sec. III-B)
    draw_rbox(ax, 2.03, 0.63, 1.00, 1.53, fc="#ffffff", ec=ec_dark, lw=0.92, r=0.05, shadow=True, zorder=2)
    ax.text(2.53, 2.05, "Axis Calibration", ha="center", va="center", fontsize=6.8, fontweight="bold", color=tx_dark, zorder=5)
    draw_axes_calib_panel(ax, 2.09, 1.01, 0.88, 0.93, zorder=4)
    ax.text(2.53, 0.87, r"Anchor $\mathrm{std}(c(u))$ trigger", ha="center", va="center",
            fontsize=5.4, color=tx_sub, zorder=5)
    ax.text(2.53, 0.72, r"$d$-indep. orth. iHL-RF", ha="center", va="center",
            fontsize=5.5, fontweight="bold", color="#2f5d50", zorder=5)

    # Sub-card 2B: Complement-Space & Voronoi Partition (Sec. III-C)
    draw_rbox(ax, 3.25, 0.63, 1.00, 1.53, fc="#ffffff", ec=ec_dark, lw=0.92, r=0.05, shadow=True, zorder=2)
    ax.text(3.75, 2.05, "Voronoi Modes", ha="center", va="center", fontsize=6.8, fontweight="bold", color=tx_dark, zorder=5)
    draw_voronoi_panel(ax, 3.31, 1.01, 0.88, 0.93, zorder=4)
    ax.text(3.75, 0.87, r"Mask $\mathcal{C}_M$ + 4-pt ray", ha="center", va="center",
            fontsize=5.4, color=tx_sub, zorder=5)
    ax.text(3.75, 0.72, r"Closed-form $t_{\mathrm{low}}^{(m)}(u)$", ha="center", va="center",
            fontsize=5.5, fontweight="bold", color=c_nav, zorder=5)

    # Closed-loop bidirectional arrows between 2A and 2B
    draw_arrow(ax, 3.03, 1.54, 3.25, 1.54, color=ec_dark, lw=1.00, hl=3.4, hw=1.9)
    draw_arrow(ax, 3.25, 1.32, 3.03, 1.32, color="#9a5b2c", lw=1.00, ls="--", hl=3.4, hw=1.9)
    ax.text(3.14, 0.52, r"Repeat until no new physical mode in complement $\mathcal{C}_M$",
            ha="center", va="center", fontsize=5.6, color="#64748b", style="italic", zorder=5)

    # Arrow from Pillar 2 -> Pillar 3
    draw_arrow(ax, 4.33, 1.39, 4.71, 1.39, color=ec_dark, lw=1.12)
    ax.text(4.52, 1.56, r"$\{(\mathbf{a}_m,c_m)\}$", ha="center", va="center",
            fontsize=5.5, fontweight="bold", color=tx_dark)
    ax.text(4.52, 1.24, r"& $V_m$", ha="center", va="center",
            fontsize=6.0, fontweight="bold", color=tx_dark)

    # =========================================================================
    # 3. Pillar 3: Root-Free Orthogonal 1D Axial Integrator (Sec. III-A)
    # =========================================================================
    draw_rbox(ax, 4.72, 0.43, 1.76, 1.99, fc="#ffffff", ec=ec_dark, lw=1.05, r=0.06, shadow=True, zorder=2)
    # Soft mint top header bar
    draw_rbox(ax, 4.75, 2.02, 1.70, 0.37, fc="#e4f4e8", ec="none", lw=0.0, r=0.04, zorder=3)
    ax.text(5.60, 2.27, "Root-Free 1D Axial Integrator", ha="center", va="center",
            fontsize=7.0, fontweight="bold", color=tx_dark, zorder=5)
    ax.text(5.60, 2.11, r"Sec. III-A  |  $w_\perp \!\equiv\! 1$  |  4 SPICE / line",
            ha="center", va="center", fontsize=5.8, fontweight="bold", color="#2f5d50", zorder=5)

    draw_1d_integrator_panel(ax, 4.81, 0.95, 1.58, 1.02, zorder=4)

    # Compact inline marker legend (2 secant + 2 1D MIS)
    ax.scatter([4.96], [0.83], s=13, marker="D", color="#f59e0b", edgecolor=ec_dark, lw=0.48, zorder=5)
    ax.text(5.02, 0.83, "2 secant", ha="left", va="center", fontsize=5.8, color=tx_dark, zorder=5)
    ax.scatter([5.57], [0.83], s=15, marker="o", color="#b91c1c", edgecolor=ec_dark, lw=0.48, zorder=5)
    ax.scatter([5.65], [0.83], s=15, marker="o", color="#2f5d50", edgecolor=ec_dark, lw=0.48, zorder=5)
    ax.text(5.71, 0.83, "2 1D MIS", ha="left", va="center", fontsize=5.8, color=tx_dark, zorder=5)

    ax.text(5.60, 0.67, "Antithetic pairing + LOO outer CV", ha="center", va="center",
            fontsize=5.8, color=tx_sub, zorder=5)
    ax.text(5.60, 0.53, r"Martingale batches (stop: $\mathrm{FOM} \leq 0.1$)", ha="center", va="center",
            fontsize=5.8, color=tx_sub, zorder=5)

    # =========================================================================
    # 4. Final Output: Fixed-Sample Unbiased Estimate P_f_hat
    # =========================================================================
    draw_arrow(ax, 6.48, 1.39, 6.66, 1.39, color=ec_dark, lw=1.20, hl=4.2, hw=2.4)
    ax.add_patch(patches.Circle((6.89, 1.39), 0.215, facecolor="#d9ead3", edgecolor=ec_dark, lw=1.15, zorder=5))
    ax.text(6.89, 1.39, r"$\widehat{P}_f$", ha="center", va="center",
            fontsize=9.8, fontweight="bold", color=tx_dark, zorder=6)
    ax.text(6.89, 1.03, "Unbiased", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color="#2f5d50")
    ax.text(6.89, 0.89, "(Prop. 1)", ha="center", va="center",
            fontsize=6.3, color=tx_sub)

    # =========================================================================
    # 5. Bottom Zero-SPICE Guidance Rail (Surrogate -> 1D Axial Integrator)
    # =========================================================================
    ax.plot([1.08, 1.08, 5.60], [0.62, 0.16, 0.16], color=c_nav, lw=1.05, ls="--", zorder=5)
    draw_arrow(ax, 5.60, 0.16, 5.60, 0.42, color=c_nav, lw=1.05, ls="--", hl=3.8, hw=2.2)
    ax.text(
        3.34, 0.16,
        r"Zero-SPICE guidance: initial probe centers $t_{\mathrm{pred}}(u)$ & outer control variate (CV)",
        ha="center", va="center", fontsize=6.4, color=c_nav, style="italic", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.09", facecolor="#ffffff", edgecolor="none", alpha=0.98),
        zorder=7,
    )

    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"[ok] wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
