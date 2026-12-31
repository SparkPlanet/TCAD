"""Generate clean, simplified single-column neural network architecture diagram
for the Device-Structured Local-Global Interaction Surrogate (Fig. 3).
Uses the unified AdaTimer low-saturation pastel palette and calm slate lines.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]
OUT_PDF = ROOT / "TCAD_DORAX/figs/fig_m0_surrogate_arch.pdf"
OUT_PNG = ROOT / "paper_assets/previews/fig_m0_surrogate_arch.png"


def draw_rbox(ax, x, y, w, h, fc, ec="#475569", lw=0.75, ls="-", r=0.04,
              alpha=1.0, zorder=2):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls,
        alpha=alpha, zorder=zorder,
    )
    ax.add_patch(box)
    return box


def draw_strip(ax, x, y, w, h, colors, ec="#475569", lw=0.48,
               horizontal=True, zorder=4):
    n = len(colors)
    if horizontal:
        cw = w / n
        for i, col in enumerate(colors):
            ax.add_patch(patches.Rectangle(
                (x + i * cw, y), cw, h,
                facecolor=col, edgecolor=ec, linewidth=lw, zorder=zorder,
            ))
    else:
        ch = h / n
        for i, col in enumerate(colors):
            ax.add_patch(patches.Rectangle(
                (x, y + i * ch), w, ch,
                facecolor=col, edgecolor=ec, linewidth=lw, zorder=zorder,
            ))


def draw_arrow(ax, x0, y0, x1, y1, color="#334155", lw=0.86, ls="-", rad=0.0,
               hl=3.2, hw=1.9, zorder=6):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle=f"-|>,head_length={hl},head_width={hw}",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(arr)


def draw_mlp_graph(
    ax,
    x_cols,
    y_center,
    layer_sizes,
    dy=0.105,
    node_r=0.029,
    node_colors=None,
    edge_color="#64748b",
    edge_lw=0.46,
    edge_alpha=0.72,
    node_ec="#334155",
    node_lw=0.58,
    zorder=4,
):
    """Draw a clean multi-layer fully-connected neural network."""
    coords = []
    for xc, n in zip(x_cols, layer_sizes):
        ys = y_center + (np.arange(n) - (n - 1) / 2.0) * dy
        coords.append([(xc, y) for y in ys])

    for c0, c1 in zip(coords[:-1], coords[1:]):
        for (x0, y0) in c0:
            for (x1, y1) in c1:
                ax.plot(
                    [x0, x1], [y0, y1],
                    color=edge_color, linewidth=edge_lw, alpha=edge_alpha,
                    zorder=zorder,
                )

    for col_i, pts in enumerate(coords):
        fc = node_colors[col_i] if node_colors is not None else "#cfe2f3"
        for (xn, yn) in pts:
            ax.add_patch(patches.Circle(
                (xn, yn), node_r,
                facecolor=fc, edgecolor=node_ec, linewidth=node_lw,
                zorder=zorder + 1,
            ))
    return coords


def draw_token_stack(
    ax,
    x,
    y_center,
    row_w,
    row_h,
    row_colors_list,
    dots_gap=0.135,
    ec="#475569",
    lw=0.48,
    zorder=4,
):
    """Draw a clean 2-row + vdots device tensor stack (row 1, vdots, row m)."""
    total_h = 2 * row_h + dots_gap
    y_bot = y_center - total_h / 2.0
    y_r_m = y_bot
    y_r_1 = y_bot + row_h + dots_gap

    draw_strip(ax, x, y_r_1, row_w, row_h, row_colors_list[0], ec=ec, lw=lw, zorder=zorder)
    draw_strip(ax, x, y_r_m, row_w, row_h, row_colors_list[1], ec=ec, lw=lw, zorder=zorder)

    y_dots = y_bot + row_h + dots_gap / 2.0
    ax.text(
        x + row_w / 2.0, y_dots + 0.008, r"$\vdots$",
        ha="center", va="center", fontsize=8.2, color="#475569", zorder=zorder + 1,
    )
    return y_bot, y_bot + total_h


def main() -> None:
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "mathtext.fontset": "stix",
    })

    W, H = 3.86, 2.02
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0.0, W)
    ax.set_ylim(0.0, H)
    ax.axis("off")
    plt.subplots_adjust(left=0.002, right=0.998, top=0.995, bottom=0.005)

    # AdaTimer low-saturation pastel palette (aligned with fig_m0_overview.py)
    ec_blk  = "#1f2937"
    ec_mid  = "#475569"
    tx_blk  = "#1f2937"
    tx_sub  = "#475569"
    c_blue  = "#3b5b80"
    c_sage  = "#2f5d50"
    c_sand  = "#8a5a32"
    c_rust  = "#8c3b3b"
    c_mauve = "#5a4d78"

    p_gray  = ["#f5f6f8", "#e6e8ec", "#d5d9e0"]
    p_blue  = ["#e8f1fa", "#cfe2f3", "#a8c7e6"]
    p_rose  = ["#f4cccc", "#e6b3b3"]
    p_sage  = ["#edf5ea", "#d9ead3", "#b6d7a8"]
    p_sand  = ["#fdf4e7", "#fce5cd", "#e8c59e"]
    p_lav   = ["#f2eef8", "#dfd8eb"]
    p_lav2  = ["#dfd8eb", "#c7bcdb"]

    # =========================================================================
    # Outer subtle dashed boundary: Frozen Surrogate Network
    # =========================================================================
    draw_rbox(
        ax, 0.54, 0.30, 2.86, 1.66,
        fc="#fcfdfd", ec="#64748b", lw=0.78, ls="--", r=0.06, zorder=0.5,
    )
    draw_rbox(ax, 2.93, 1.78, 0.41, 0.138, fc="#334155", ec="#334155", lw=0.4, r=0.035, zorder=5)
    ax.text(3.135, 1.849, "Frozen", ha="center", va="center",
            fontsize=5.8, fontweight="bold", color="#ffffff", zorder=6)

    y_top = 1.38   # main upper network path
    y_bot = 0.65   # lower global context path

    # =========================================================================
    # 1. Input Device Tensor Stack: {x^(j), e_{t_j}} for m devices
    # =========================================================================
    x_in = 0.04
    w_x, w_e = 0.24, 0.15
    row_h = 0.105
    dots_gap = 0.155
    total_h = 2 * row_h + dots_gap
    y0_in = y_top - total_h / 2.0
    y1_in = y0_in + row_h + dots_gap

    # Device 1 row (muted blue type embedding)
    draw_strip(ax, x_in, y1_in, w_x, row_h, p_gray, ec=ec_mid, lw=0.48, zorder=4)
    draw_strip(ax, x_in + w_x + 0.016, y1_in, w_e, row_h, ["#cfe2f3", "#a8c7e6"], ec=ec_mid, lw=0.48, zorder=4)
    # Device m row (muted dusty-rose type embedding)
    draw_strip(ax, x_in, y0_in, w_x, row_h, p_gray, ec=ec_mid, lw=0.48, zorder=4)
    draw_strip(ax, x_in + w_x + 0.016, y0_in, w_e, row_h, p_rose, ec=ec_mid, lw=0.48, zorder=4)

    x_in_mid = x_in + (w_x + w_e + 0.016) / 2.0
    ax.text(x_in_mid, y0_in + row_h + dots_gap / 2.0 + 0.008, r"$\vdots$",
            ha="center", va="center", fontsize=8.5, color=ec_mid, zorder=5)

    ax.text(x_in + w_x / 2.0, y1_in + row_h + 0.09, r"$x^{(j)}$",
            ha="center", va="center", fontsize=6.6, color=tx_blk)
    ax.text(x_in + w_x + 0.016 + w_e / 2.0, y1_in + row_h + 0.09, r"$\mathbf{e}_{t_j}$",
            ha="center", va="center", fontsize=6.6, color=tx_blk)
    ax.text(x_in_mid, y1_in + row_h + 0.245, r"$x \in \mathbb{R}^d$",
            ha="center", va="center", fontsize=7.2, fontweight="bold", color=tx_blk)
    ax.text(x_in_mid, y0_in - 0.115, r"$m$ devices",
            ha="center", va="center", fontsize=5.9, color=tx_sub, style="italic")

    draw_arrow(ax, x_in + w_x + w_e + 0.032, y_top, 0.65, y_top, color=ec_blk, lw=0.86)

    # =========================================================================
    # 2. Local Encoder (Clean 3-col Neuron Graph + Muted Stacked Shared Cards)
    # =========================================================================
    for dx, dy_off, al in [(0.042, 0.042, 0.50), (0.021, 0.021, 0.72)]:
        draw_rbox(ax, 0.665 + dx, 1.13 + dy_off, 0.40, 0.48,
                  fc="#eef5fc", ec="#9db8d4", lw=0.58, r=0.04, alpha=al, zorder=1.5)
    draw_rbox(ax, 0.665, 1.13, 0.40, 0.48,
              fc="#f8fbfe", ec=c_blue, lw=0.78, r=0.04, zorder=2.2)

    draw_mlp_graph(
        ax,
        x_cols=[0.735, 0.865, 0.995],
        y_center=y_top - 0.01,
        layer_sizes=[3, 4, 3],
        dy=0.102,
        node_r=0.028,
        node_colors=["#ffffff", "#cfe2f3", "#a8c7e6"],
        edge_color="#64748b",
        edge_lw=0.45,
        edge_alpha=0.72,
        node_ec=ec_blk,
        node_lw=0.56,
        zorder=3.2,
    )
    ax.text(0.885, 1.745, "Local Encoder", ha="center", va="center",
            fontsize=5.8, fontweight="bold", color=c_blue)
    ax.text(0.865, 1.045, "(shared)", ha="center", va="center",
            fontsize=5.3, color=tx_sub, style="italic")

    draw_arrow(ax, 1.115, y_top, 1.22, y_top, color=ec_blk, lw=0.86)

    # =========================================================================
    # 3. Device Token Matrix H
    # =========================================================================
    x_H = 1.235
    w_H = 0.215
    yH_bot, yH_top = draw_token_stack(
        ax, x_H, y_top, w_H, 0.098, [p_blue, p_blue],
        dots_gap=0.14, ec=c_blue, lw=0.48, zorder=4,
    )
    ax.text(x_H + w_H / 2.0, yH_top + 0.095, r"$\mathbf{H}$",
            ha="center", va="center", fontsize=7.0, fontweight="bold", color=tx_blk)

    # Tap down from H -> Global Context Branch
    x_tap = x_H + w_H / 2.0
    ax.plot([x_tap, x_tap], [yH_bot - 0.02, y_bot], color=ec_mid, lw=0.84, zorder=3)
    draw_arrow(ax, x_tap, y_bot, 1.545, y_bot, color=ec_mid, lw=0.84)

    # =========================================================================
    # 4. Lower Path: Global Context (Concat -> 3-col Neuron Graph -> g)
    # =========================================================================
    x_flat = 1.56
    draw_strip(ax, x_flat, y_bot - 0.16, 0.068, 0.32,
               ["#fdf4e7", "#fce5cd", "#e8c59e", "#fce5cd", "#e8c59e"],
               ec=c_sand, lw=0.46, horizontal=False, zorder=4)
    ax.text(x_flat + 0.034, y_bot + 0.225, "Concat", ha="center", va="center",
            fontsize=5.2, color=c_sand)

    draw_arrow(ax, x_flat + 0.075, y_bot, 1.745, y_bot, color=c_sand, lw=0.78, hl=2.6, hw=1.6)
    draw_mlp_graph(
        ax,
        x_cols=[1.79, 1.94, 2.09],
        y_center=y_bot,
        layer_sizes=[4, 3, 2],
        dy=0.092,
        node_r=0.026,
        node_colors=["#ffffff", "#fce5cd", "#e8c59e"],
        edge_color="#8a7a6a",
        edge_lw=0.44,
        edge_alpha=0.72,
        node_ec=ec_blk,
        node_lw=0.55,
        zorder=3.5,
    )
    ax.text(1.94, y_bot - 0.235, "Global Context", ha="center", va="center",
            fontsize=5.8, fontweight="bold", color=c_sand)

    draw_arrow(ax, 2.13, y_bot, 2.265, y_bot, color=c_sand, lw=0.80, hl=2.6, hw=1.6)
    x_g = 2.28
    w_g = 0.21
    draw_strip(ax, x_g, y_bot - 0.052, w_g, 0.104, p_sand, ec=c_sand, lw=0.48, zorder=4)
    ax.text(x_g + w_g / 2.0, y_bot - 0.135, r"$\mathbf{g}$",
            ha="center", va="center", fontsize=6.8, fontweight="bold", color=c_sand)

    # =========================================================================
    # 5. Upper Path: Multiplicative Interaction (⊙) + Fusion
    # =========================================================================
    x_op = 1.675
    draw_arrow(ax, x_H + w_H + 0.015, y_top, x_op - 0.088, y_top, color=ec_blk, lw=0.86)

    # Broadcast g upward into ⊙
    x_g_mid = x_g + w_g / 2.0
    ax.plot([x_g_mid, x_g_mid], [y_bot + 0.06, 0.99], color=c_sand, lw=0.92, zorder=5)
    ax.plot([x_g_mid, x_op], [0.99, 0.99], color=c_sand, lw=0.92, zorder=5)
    draw_arrow(ax, x_op, 0.99, x_op, y_top - 0.09, color=c_sand, lw=0.92, hl=3.1, hw=1.85)
    ax.text((x_g_mid + x_op) / 2.0, 0.925, r"broadcast $\mathbf{g}$",
            ha="center", va="center", fontsize=5.5, fontweight="bold", color=c_sand, style="italic")

    # Multiplicative interaction node
    ax.add_patch(patches.Circle(
        (x_op, y_top), 0.078,
        facecolor="#edf5ea", edgecolor=c_sage, lw=0.88, zorder=5,
    ))
    ax.text(x_op, y_top, r"$\odot$", ha="center", va="center",
            fontsize=8.8, fontweight="bold", color=c_sage, zorder=6)
    ax.text(x_op, y_top + 0.195, r"$[\mathbf{h}_j, \mathbf{h}_j\!\odot\!\mathbf{g}, \mathbf{g}]$",
            ha="center", va="center", fontsize=5.1, fontweight="bold", color=c_sage)

    draw_arrow(ax, x_op + 0.082, y_top, 1.885, y_top, color=ec_blk, lw=0.86)

    # Fusion (Clean 3-col Neuron Graph + Muted Stacked Shared Cards)
    for dx, dy_off, al in [(0.040, 0.040, 0.50), (0.020, 0.020, 0.72)]:
        draw_rbox(ax, 1.90 + dx, 1.13 + dy_off, 0.39, 0.48,
                  fc="#edf5ea", ec="#9ec29d", lw=0.58, r=0.04, alpha=al, zorder=1.5)
    draw_rbox(ax, 1.90, 1.13, 0.39, 0.48,
              fc="#f8fbf7", ec=c_sage, lw=0.76, r=0.04, zorder=2.2)

    draw_mlp_graph(
        ax,
        x_cols=[1.97, 2.095, 2.22],
        y_center=y_top - 0.01,
        layer_sizes=[4, 3, 3],
        dy=0.098,
        node_r=0.027,
        node_colors=["#ffffff", "#d9ead3", "#b6d7a8"],
        edge_color="#64748b",
        edge_lw=0.45,
        edge_alpha=0.72,
        node_ec=ec_blk,
        node_lw=0.56,
        zorder=3.5,
    )
    ax.text(2.115, 1.745, "Fusion", ha="center", va="center",
            fontsize=6.1, fontweight="bold", color=c_sage)

    draw_arrow(ax, 2.34, y_top, 2.43, y_top, color=ec_blk, lw=0.86)

    # =========================================================================
    # 6. Contextualized Token Matrix U
    # =========================================================================
    x_U = 2.44
    w_U = 0.21
    yU_bot, yU_top = draw_token_stack(
        ax, x_U, y_top, w_U, 0.098, [p_sage, p_sage],
        dots_gap=0.14, ec=c_sage, lw=0.48, zorder=4,
    )
    ax.text(x_U + w_U / 2.0, yU_top + 0.095, r"$\mathbf{U}$",
            ha="center", va="center", fontsize=7.0, fontweight="bold", color=tx_blk)

    # =========================================================================
    # 7. Dual Set Pooling (Mean | Max) + Converging Readout -> y_hat(x)
    # =========================================================================
    x_pool = 2.86
    draw_arrow(ax, x_U + w_U + 0.015, y_top + 0.095, x_pool - 0.012, y_top + 0.095,
               color=c_mauve, lw=0.76, hl=2.5, hw=1.5)
    draw_arrow(ax, x_U + w_U + 0.015, y_top - 0.095, x_pool - 0.012, y_top - 0.095,
               color=c_mauve, lw=0.76, hl=2.5, hw=1.5)
    x_pm_mid = (x_U + w_U + x_pool) / 2.0
    ax.text(x_pm_mid, y_top + 0.165, "Mean", ha="center", va="center",
            fontsize=5.0, fontweight="bold", color=c_mauve)
    ax.text(x_pm_mid, y_top - 0.165, "Max", ha="center", va="center",
            fontsize=5.0, fontweight="bold", color=c_mauve)

    w_pool = 0.068
    draw_strip(ax, x_pool, y_top + 0.01, w_pool, 0.17, p_lav,
               ec=c_mauve, lw=0.46, horizontal=False, zorder=4)
    draw_strip(ax, x_pool, y_top - 0.18, w_pool, 0.17, p_lav2,
               ec=c_mauve, lw=0.46, horizontal=False, zorder=4)

    x_l1, x_l2, x_out = 3.095, 3.285, 3.63
    ys_pool = np.linspace(y_top - 0.145, y_top + 0.145, 4)
    ys_l1   = y_top + (np.arange(4) - 1.5) * 0.105
    ys_l2   = y_top + (np.arange(2) - 0.5) * 0.125

    for yp in ys_pool:
        for y1 in ys_l1:
            ax.plot([x_pool + w_pool, x_l1], [yp, y1],
                    color="#7c7591", lw=0.42, alpha=0.62, zorder=3)
    for y1 in ys_l1:
        for y2 in ys_l2:
            ax.plot([x_l1, x_l2], [y1, y2],
                    color="#7c7591", lw=0.46, alpha=0.70, zorder=3)
    for y2 in ys_l2:
        ax.plot([x_l2, x_out - 0.135], [y2, y_top],
                color=ec_mid, lw=0.60, alpha=0.82, zorder=3)

    for y1 in ys_l1:
        ax.add_patch(patches.Circle((x_l1, y1), 0.028, facecolor="#dfd8eb",
                                    edgecolor=ec_blk, lw=0.56, zorder=4.5))
    for y2 in ys_l2:
        ax.add_patch(patches.Circle((x_l2, y2), 0.028, facecolor="#c7bcdb",
                                    edgecolor=ec_blk, lw=0.56, zorder=4.5))

    ax.text(3.15, 1.685, "Readout", ha="center", va="center",
            fontsize=5.9, fontweight="bold", color=c_mauve)

    # Output Scalar Margin Node y_hat(x) (matches Fig. 5's P_hat sage circle)
    ax.add_patch(patches.Circle(
        (x_out, y_top), 0.145,
        facecolor="#d9ead3", edgecolor=ec_blk, lw=0.98, zorder=5,
    ))
    ax.text(x_out, y_top, r"$\hat{y}(x)$", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color=tx_blk, zorder=6)
    ax.text(x_out, y_top + 0.23, "Margin", ha="center", va="center",
            fontsize=6.2, fontweight="bold", color=tx_blk)

    # =========================================================================
    # 8. Reverse-Mode Autograd Path: y_hat(x) --[autograd]--> nabla_x y_hat(x)
    # =========================================================================
    y_grad = 0.135
    ax.plot([x_out, x_out], [y_top - 0.155, y_grad], color=c_rust, lw=0.92, ls="--", zorder=5)
    draw_arrow(ax, x_out, y_grad, 0.495, y_grad, color=c_rust, lw=0.92, ls="--", hl=3.4, hw=1.95)

    ax.text(
        2.06, y_grad,
        r"autograd  $\rightarrow$  Top-$K$ axes (0 SPICE)",
        ha="center", va="center", fontsize=5.8, fontweight="bold", color=c_rust, style="italic",
        bbox=dict(boxstyle="round,pad=0.06", facecolor="#ffffff", edgecolor="none", alpha=0.96),
        zorder=7,
    )

    # Gradient vector strip aligned beneath input x
    draw_strip(ax, 0.04, y_grad - 0.052, 0.405, 0.105, p_blue, ec=ec_blk, lw=0.50, zorder=5)
    ax.text(0.242, y_grad + 0.125, r"$\nabla_x \hat{y}(x)$",
            ha="center", va="center", fontsize=6.6, fontweight="bold", color=tx_blk)

    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"[ok] wrote {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
