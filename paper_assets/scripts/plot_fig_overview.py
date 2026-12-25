"""Generate a single-column AdaTimer-Fig.2-style graphical-primitive conceptual overview
(NO text-box flowchart — pure structural/geometric miniature icons connected by clean flows)
in unified AdaTimer low-saturation pastel palette.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Wedge

ROOT = Path(__file__).resolve().parents[2]
OUT_PDF = ROOT / "TCAD_DORAX/figs/fig_m0_overview.pdf"
OUT_PNG = ROOT / "paper_assets/previews/fig_m0_overview.png"


def draw_rbox(ax, x, y, w, h, fc, ec="#1f2937", lw=0.68, ls="-", r=0.04, zorder=2):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(box)
    return box


def draw_arrow(ax, x0, y0, x1, y1, color="#334155", lw=0.75, ls="-", rad=0.0, zorder=7):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=2.8,head_width=1.65",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(arr)


def draw_strip(ax, x, y, w, h, colors, ec="#1f2937", lw=0.45, horizontal=False, zorder=4):
    n = len(colors)
    if horizontal:
        cw = w / n
        for i, col in enumerate(colors):
            ax.add_patch(patches.Rectangle((x + i * cw, y), cw, h, facecolor=col, edgecolor=ec, lw=lw, zorder=zorder))
    else:
        ch = h / n
        for i, col in enumerate(colors):
            ax.add_patch(patches.Rectangle((x, y + i * ch), w, ch, facecolor=col, edgecolor=ec, lw=lw, zorder=zorder))


def draw_mini_nn(ax, x, y, w, h, zorder=4):
    """Crisp miniature 3-4-3 neural network icon inside a soft pastel-blue frame."""
    draw_rbox(ax, x, y, w, h, fc="#f2f7fc", ec="#1f2937", lw=0.68, r=0.04, zorder=zorder - 1)
    layers = [3, 4, 3]
    xs = np.linspace(x + w * 0.20, x + w * 0.80, len(layers))
    coords = []
    for li, n in enumerate(layers):
        ys = np.linspace(y + h * 0.18, y + h * 0.82, n)
        coords.append([(xs[li], yy) for yy in ys])
    for li in range(len(layers) - 1):
        for (x0, y0) in coords[li]:
            for (x1, y1) in coords[li + 1]:
                ax.plot([x0, x1], [y0, y1], color="#64748b", lw=0.38, alpha=0.80, zorder=zorder)
    cols = ["#edf4fb", "#cfe2f3", "#b8d3ec"]
    for li, pts in enumerate(coords):
        for (nx, ny) in pts:
            ax.add_patch(patches.Circle((nx, ny), 0.024, facecolor=cols[li], edgecolor="#1f2937", lw=0.48, zorder=zorder + 1))


def draw_mini_axes_calib(ax, x, y, w, h, zorder=4):
    """Miniature geometric panel: parallel anchor lines + curved boundary + axis rotation."""
    draw_rbox(ax, x, y, w, h, fc="#ffffff", ec="#1f2937", lw=0.68, r=0.04, zorder=zorder - 1)
    uy = np.linspace(y + 0.05, y + h - 0.05, 50)
    yc = y + h * 0.5
    tx = x + w * 0.65 + 0.07 * ((uy - yc) / (h * 0.5)) ** 2
    ax.fill_betweenx(uy, tx, x + w - 0.04, color="#f4cccc", alpha=0.85, zorder=zorder)
    ax.plot(tx, uy, color="#8c3b3b", lw=0.85, zorder=zorder + 1)

    ox, oy = x + w * 0.16, yc
    ax.scatter([ox], [oy], s=6, color="#1f2937", zorder=zorder + 3)
    for dy in [-0.11, 0.0, 0.11]:
        ry = yc + dy
        rx_end = x + w * 0.65 + 0.07 * (dy / (h * 0.5)) ** 2
        ax.plot([x + 0.06, rx_end], [ry, ry], color="#38573c", lw=0.58, ls="--", zorder=zorder + 2)
        ax.scatter([rx_end], [ry], s=6, color="#d9ead3", edgecolor="#2f5d50", lw=0.48, zorder=zorder + 3)

    # Tilted a0 -> calibrated a_cal
    ax.annotate("", xy=(x + w * 0.52, yc + 0.13), xytext=(ox, oy),
                arrowprops=dict(arrowstyle="-|>", mutation_scale=5.8, color="#94a3b8", lw=0.70), zorder=zorder + 2)
    ax.annotate("", xy=(x + w * 0.58, yc), xytext=(ox, oy),
                arrowprops=dict(arrowstyle="-|>", mutation_scale=6.2, color="#2f5d50", lw=0.88), zorder=zorder + 4)
    arc = FancyArrowPatch((x + w * 0.44, yc + 0.095), (x + w * 0.48, yc + 0.015),
                          arrowstyle="-|>,head_length=1.8,head_width=1.1",
                          connectionstyle="arc3,rad=-0.28", color="#8c3b3b", lw=0.62, zorder=zorder + 4)
    ax.add_patch(arc)


def draw_mini_voronoi(ax, x, y, w, h, zorder=4):
    """Miniature Voronoi multimodal sector disk icon."""
    draw_rbox(ax, x, y, w, h, fc="#ffffff", ec="#1f2937", lw=0.68, r=0.04, zorder=zorder - 1)
    cx, cy = x + w * 0.50, y + h * 0.50
    rad = min(w, h) * 0.40
    for a1, a2, col in [(-25, 95, "#cfe2f3"), (95, 215, "#fce5cd"), (215, 335, "#d9ead3")]:
        ax.add_patch(Wedge((cx, cy), rad, a1, a2, facecolor=col, edgecolor="#475569", lw=0.55, zorder=zorder))
    for ang_deg, col in [(35, "#334155"), (155, "#7c5a3a"), (275, "#2f5d50")]:
        ang = np.deg2rad(ang_deg)
        ax.annotate("", xy=(cx + rad * 0.80 * np.cos(ang), cy + rad * 0.80 * np.sin(ang)),
                    xytext=(cx, cy),
                    arrowprops=dict(arrowstyle="-|>", mutation_scale=5.8, color=col, lw=0.75), zorder=zorder + 2)
    ax.scatter([cx], [cy], s=6, color="#1f2937", zorder=zorder + 3)


def draw_mini_1d_bell(ax, x, y, w, h, zorder=4):
    """AdaTimer-Fig.2-style miniature 1D Gaussian tail + 1D MIS residual icon."""
    draw_rbox(ax, x, y, w, h, fc="#ffffff", ec="#1f2937", lw=0.68, r=0.04, zorder=zorder - 1)
    t = np.linspace(0.0, 1.0, 100)
    xs = x + 0.06 + t * (w - 0.12)
    base_y = y + 0.07
    bell = np.exp(-0.5 * ((t - 0.28) / 0.21) ** 2) * (h - 0.14)
    ys = base_y + bell

    ax.plot([x + 0.05, x + w - 0.05], [base_y, base_y], color="#475569", lw=0.55, zorder=zorder)
    m_disc = (t >= 0.52) & (t <= 0.63)
    m_tail = t >= 0.63
    ax.fill_between(xs[m_disc], base_y, ys[m_disc], facecolor="#f4cccc", edgecolor="#8c3b3b",
                    hatch="////", lw=0.30, zorder=zorder + 1)
    ax.fill_between(xs[m_tail], base_y, ys[m_tail], facecolor="#d9ead3", alpha=0.95, zorder=zorder + 1)
    ax.plot(xs, ys, color="#1f2937", lw=0.82, zorder=zorder + 2)

    q_y = base_y + np.exp(-0.5 * ((t - 0.63) / 0.13) ** 2) * (h - 0.18) * 0.62
    ax.plot(xs, q_y, color="#476c9b", lw=0.68, ls="--", zorder=zorder + 2)
    cx_t = x + 0.06 + 0.63 * (w - 0.12)
    ax.plot([cx_t, cx_t], [base_y, y + h - 0.04], color="#2f5d50", lw=0.68, zorder=zorder + 2)
    ax.scatter([x + 0.06 + 0.575 * (w - 0.12), x + 0.06 + 0.74 * (w - 0.12)],
               [base_y + 0.018, base_y + 0.018],
               s=9, color=["#8c3b3b", "#2f5d50"], edgecolor="#1f2937", lw=0.40, zorder=zorder + 3)


def main() -> None:
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "mathtext.fontset": "stix",
    })

    fig, ax = plt.subplots(figsize=(3.52, 1.56))
    ax.set_xlim(0.0, 3.52)
    ax.set_ylim(0.0, 1.56)
    ax.axis("off")
    plt.subplots_adjust(left=0.004, right=0.996, top=0.99, bottom=0.01)

    ec_dark = "#1f2937"
    tx_dark = "#1a1a1a"
    tx_sub  = "#475569"

    # ---- Subtle dashed grouping frame around Stages 2-3 (Geometric Discovery Loop) ----
    draw_rbox(ax, 1.18, 0.14, 0.90, 1.36, fc="#fbfcfd", ec="#cbd5e1", lw=0.62, ls="--", r=0.05, zorder=1)

    # ---- 0. Input: SPICE Prior Samples (Mini stacked device tensor strips) ----
    for dy_in in [0.95, 0.79, 0.63]:
        draw_strip(ax, 0.05, dy_in, 0.24, 0.095, ["#f1f5f9", "#e2e8f0", "#cbd5e1"], horizontal=True)
    ax.text(0.17, 1.15, r"$\mathcal{D}_0$", ha="center", va="center", fontsize=6.6, fontweight="bold", color=tx_dark)
    ax.text(0.17, 0.51, "SPICE", ha="center", va="center", fontsize=5.6, color=tx_sub)

    # ---- 1. Stage 1: Miniature Frozen Neural Network -> Output Strips ----
    draw_arrow(ax, 0.30, 0.84, 0.43, 0.84, lw=0.72)
    draw_mini_nn(ax, 0.44, 0.52, 0.50, 0.64)
    ax.text(0.69, 1.32, "Surrogate", ha="center", va="center", fontsize=6.1, fontweight="bold", color=tx_dark)
    ax.text(0.69, 1.21, "(Frozen)", ha="center", va="center", fontsize=5.3, color=tx_sub, style="italic")

    # Small vertical gradient tensor strip \nabla_x y_hat exiting Stage 1
    draw_arrow(ax, 0.94, 0.84, 1.03, 0.84, lw=0.70)
    draw_strip(ax, 1.04, 0.66, 0.085, 0.36, ["#edf4fb", "#dceaf7", "#cfe2f3", "#b8d3ec"], horizontal=False)
    ax.text(1.08, 1.11, r"$\nabla\hat{y}$", ha="center", va="center", fontsize=6.0, color=tx_dark)

    # ---- 2. Stage 2 (Top): Miniature Axes & Calibration Icon ----
    ax.plot([1.125, 1.21, 1.21], [0.88, 0.88, 1.09], color="#334155", lw=0.70, zorder=5)
    draw_arrow(ax, 1.21, 1.09, 1.28, 1.09, lw=0.70)
    draw_mini_axes_calib(ax, 1.29, 0.86, 0.68, 0.46)
    ax.text(1.63, 1.41, "Axes & Calib.", ha="center", va="center", fontsize=5.9, fontweight="bold", color=tx_dark)

    # ---- 3. Stage 3 (Bottom): Miniature Voronoi Multimodal Disk ----
    draw_mini_voronoi(ax, 1.29, 0.28, 0.68, 0.42)
    ax.text(1.63, 0.20, "Voronoi Modes", ha="center", va="center", fontsize=5.8, fontweight="bold", color=tx_dark)

    # Closed-loop arrows between Stage 2 & Stage 3
    draw_arrow(ax, 1.54, 0.86, 1.54, 0.71, color="#334155", lw=0.68)
    draw_arrow(ax, 1.72, 0.70, 1.72, 0.85, color="#7c5a3a", lw=0.68, ls="--")

    # ---- 4. Stage 4: Miniature 1D Gaussian Tail + MIS Residual Curve ----
    ax.plot([1.97, 2.17, 2.17], [0.49, 0.49, 0.86], color="#334155", lw=0.72, zorder=5)
    draw_arrow(ax, 2.17, 0.86, 2.26, 0.86, lw=0.72)

    draw_mini_1d_bell(ax, 2.27, 0.56, 0.72, 0.56)
    ax.text(2.63, 1.32, "1D Axial IS", ha="center", va="center", fontsize=6.1, fontweight="bold", color=tx_dark)
    ax.text(2.63, 1.20, r"($w_\perp\!\equiv\!1$)", ha="center", va="center", fontsize=5.5, color="#38573c")

    # ---- 5. Final Output Node: Unbiased P_f ----
    draw_arrow(ax, 2.99, 0.84, 3.14, 0.84, color=ec_dark, lw=0.78)
    ax.add_patch(patches.Circle((3.31, 0.84), 0.155, facecolor="#d9ead3", edgecolor=ec_dark, lw=0.75, zorder=5))
    ax.text(3.31, 0.84, r"$\widehat{P}_f$", ha="center", va="center", fontsize=7.0, fontweight="bold", color=tx_dark, zorder=6)
    ax.text(3.31, 0.59, "Unbiased", ha="center", va="center", fontsize=5.5, color="#38573c", fontweight="bold")

    # ---- Bottom Zero-SPICE Navigation Link (Surrogate -> 1D Axial IS) ----
    c_nav = "#476c9b"
    ax.plot([0.69, 0.69, 2.63], [0.52, 0.055, 0.055], color=c_nav, lw=0.70, ls="--", zorder=5)
    draw_arrow(ax, 2.63, 0.055, 2.63, 0.55, color=c_nav, lw=0.70, ls="--")
    ax.text(1.66, 0.058, r"$\hat{y}(x)$: $c_m(u)$ & CV", ha="center", va="center",
            fontsize=5.5, color=c_nav, style="italic",
            bbox=dict(boxstyle="round,pad=0.06", facecolor="#ffffff", edgecolor="none", alpha=0.98), zorder=7)

    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"[ok] wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
