"""Generate simplified single-column architecture diagram for the Device-Structured
Local-Global Interaction Surrogate (Fig. 3) in unified AdaTimer pastel palette.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[2]
OUT_PDF = ROOT / "TCAD_DORAX/figs/fig_m0_surrogate_arch.pdf"
OUT_PNG = ROOT / "paper_assets/previews/fig_m0_surrogate_arch.png"


def draw_grad_rbox(
    ax, x, y, w, h, c_top, c_bot, ec="#1f2937", lw=0.92, ls="-", r=0.05,
    shadow=False, zorder=2,
):
    if shadow:
        sh = FancyBboxPatch(
            (x + 0.016, y - 0.016), w, h,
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


def draw_rbox(ax, x, y, w, h, fc, ec="#1f2937", lw=0.82, ls="-", r=0.04, zorder=2):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(box)
    return box


def draw_strip(ax, x, y, w, h, colors, ec="#1f2937", lw=0.56, horizontal=True, zorder=4):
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


def draw_arrow(ax, x0, y0, x1, y1, color="#1f2937", lw=0.92, ls="-", rad=0.0,
               hl=3.3, hw=1.95, zorder=6):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle=f"-|>,head_length={hl},head_width={hw}",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(arr)


def main() -> None:
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "mathtext.fontset": "stix",
    })

    fig, ax = plt.subplots(figsize=(3.52, 1.84))
    ax.set_xlim(0.0, 3.52)
    ax.set_ylim(0.0, 1.84)
    ax.axis("off")
    plt.subplots_adjust(left=0.003, right=0.997, top=0.992, bottom=0.008)

    ec_blk = "#1f2937"
    tx_blk = "#111111"
    tx_sub = "#475569"
    c_org  = "#c2410c"

    s_gray = ["#f3f4f6", "#e5e7eb", "#d1d5db"]
    s_blue = ["#e0edfa", "#bdd7f2", "#93bee8", "#7aaee0"]

    # ---- Outer crisp dashed container (Frozen surrogate) ----
    draw_grad_rbox(
        ax, 0.63, 0.07, 2.27, 1.70,
        c_top="#f8fafc", c_bot="#ffffff",
        ec="#334155", lw=0.88, ls="--", r=0.06, shadow=False, zorder=1,
    )
    draw_rbox(ax, 2.41, 1.56, 0.43, 0.155, fc="#1a1a1a", ec="#1a1a1a", lw=0.5, r=0.04, zorder=4)
    ax.text(2.625, 1.638, "Frozen", ha="center", va="center", fontsize=6.2, fontweight="bold",
            color="#ffffff", zorder=5)

    # =========================================================================
    # 1. Input: Device-Grouped Parameter Vectors {x^(j)} + Type Embeddings
    # =========================================================================
    ax.text(0.285, 1.71, r"$x \in \mathbb{R}^d$", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=tx_blk)
    draw_rbox(ax, 0.02, 0.70, 0.53, 0.89, fc="#fafafa", ec=ec_blk, lw=0.78, r=0.04, zorder=2)

    # Device 1 row
    draw_strip(ax, 0.055, 1.29, 0.265, 0.125, s_gray)
    draw_strip(ax, 0.34,  1.29, 0.175, 0.125, ["#bdd7f2", "#93bee8"])
    ax.text(0.188, 1.495, r"$x^{(1)}$", ha="center", va="center", fontsize=6.5, color=tx_blk)
    ax.text(0.428, 1.495, r"$\mathbf{e}_{t_1}$", ha="center", va="center", fontsize=6.5, color=tx_blk)

    ax.text(0.285, 1.13, r"$\vdots$", ha="center", va="center", fontsize=9.0, fontweight="bold", color=tx_blk)

    # Device m row
    draw_strip(ax, 0.055, 0.78, 0.265, 0.125, s_gray)
    draw_strip(ax, 0.34,  0.78, 0.175, 0.125, ["#f5bcc3", "#ec9aa4"])
    ax.text(0.188, 0.98, r"$x^{(m)}$", ha="center", va="center", fontsize=6.5, color=tx_blk)
    ax.text(0.428, 0.98, r"$\mathbf{e}_{t_m}$", ha="center", va="center", fontsize=6.5, color=tx_blk)

    ax.text(0.285, 0.57, r"$m$ devices", ha="center", va="center", fontsize=6.4, color=tx_sub, style="italic")

    y_main = 1.19
    draw_arrow(ax, 0.55, y_main, 0.70, y_main, color=ec_blk, lw=0.92)

    # =========================================================================
    # 2. Shared Local MLP
    # =========================================================================
    draw_grad_rbox(
        ax, 0.71, 0.92, 0.46, 0.54,
        c_top="#dceafb", c_bot="#ffffff", ec=ec_blk, lw=0.92, r=0.05, shadow=True, zorder=3,
    )
    ax.text(0.94, 1.30, "Local", ha="center", va="center", fontsize=6.8, fontweight="bold", color=tx_blk, zorder=5)
    ax.text(0.94, 1.17, "MLP", ha="center", va="center", fontsize=6.8, fontweight="bold", color=tx_blk, zorder=5)
    ax.text(0.94, 1.02, "(shared)", ha="center", va="center", fontsize=5.7, color=tx_sub, style="italic", zorder=5)

    # Output h_j -> split to Fusion MLP (right) and Global MLP (down)
    bx = 1.28
    draw_arrow(ax, 1.17, y_main, 1.41, y_main, color=ec_blk, lw=0.92)
    ax.scatter([bx], [y_main], s=7.5, color=ec_blk, zorder=7)
    ax.text(1.29, 1.31, r"$\mathbf{h}_j$", ha="center", va="center", fontsize=7.0, fontweight="bold", color=tx_blk)

    # Downward branch to Global MLP
    ax.plot([bx, bx], [y_main, 0.35], color=ec_blk, lw=0.90, zorder=5)
    draw_arrow(ax, bx, 0.35, 1.36, 0.35, color=ec_blk, lw=0.90)

    # =========================================================================
    # 3. Bottom Global Context Branch (generous width for label)
    # =========================================================================
    draw_grad_rbox(
        ax, 1.37, 0.15, 0.96, 0.40,
        c_top="#fde2c4", c_bot="#ffffff", ec=ec_blk, lw=0.92, r=0.05, shadow=True, zorder=3,
    )
    ax.text(1.85, 0.425, "Global MLP", ha="center", va="center", fontsize=6.7, fontweight="bold", color=tx_blk, zorder=5)
    ax.text(1.85, 0.255, "Proj. + Netlist Concat", ha="center", va="center", fontsize=5.4, color="#44403c", zorder=5)

    # Broadcast g upward into Fusion MLP
    x_fuse_c = 1.76
    draw_arrow(ax, x_fuse_c, 0.55, x_fuse_c, 0.91, color=c_org, lw=1.02, hl=3.5, hw=2.05)
    ax.text(x_fuse_c + 0.05, 0.725, r"broadcast $\mathbf{g}$", ha="left", va="center",
            fontsize=6.2, fontweight="bold", color=c_org, style="italic")

    # =========================================================================
    # 4. Multiplicative Fusion MLP
    # =========================================================================
    draw_grad_rbox(
        ax, 1.42, 0.92, 0.68, 0.54,
        c_top="#d9f0df", c_bot="#ffffff", ec=ec_blk, lw=0.92, r=0.05, shadow=True, zorder=3,
    )
    ax.text(x_fuse_c, 1.33, "Fusion MLP", ha="center", va="center", fontsize=6.5, fontweight="bold", color=tx_blk, zorder=5)
    draw_rbox(ax, 1.46, 0.98, 0.60, 0.21, fc="#ffffff", ec="#94a3b8", lw=0.52, r=0.03, zorder=4)
    ax.text(x_fuse_c, 1.085, r"$[\mathbf{h}_j,\,\mathbf{h}_j\!\odot\!\mathbf{g},\,\mathbf{g}]$",
            ha="center", va="center", fontsize=5.8, fontweight="bold", color=tx_blk, zorder=5)

    # Output u_j -> Pool & Readout
    draw_arrow(ax, 2.10, y_main, 2.28, y_main, color=ec_blk, lw=0.92)
    ax.text(2.19, 1.31, r"$\mathbf{u}_j$", ha="center", va="center", fontsize=7.0, fontweight="bold", color=tx_blk)

    # =========================================================================
    # 5. Dual Pooling (Mean | Max) + Readout MLP
    # =========================================================================
    draw_grad_rbox(
        ax, 2.29, 0.92, 0.55, 0.54,
        c_top="#e5dcf5", c_bot="#ffffff", ec=ec_blk, lw=0.92, r=0.05, shadow=True, zorder=3,
    )
    draw_rbox(ax, 2.33, 1.275, 0.47, 0.14, fc="#f6effa", ec="#94a3b8", lw=0.48, r=0.025, zorder=4)
    ax.text(2.565, 1.345, "Mean | Max", ha="center", va="center", fontsize=4.9, fontweight="bold", color=tx_blk, zorder=5)
    ax.text(2.565, 1.135, "Readout", ha="center", va="center", fontsize=6.5, fontweight="bold", color=tx_blk, zorder=5)
    ax.text(2.565, 1.005, "MLP", ha="center", va="center", fontsize=6.1, color=tx_sub, zorder=5)

    # =========================================================================
    # 6. Outputs: Margin y_hat(x) & Autograd Top-K Axes
    # =========================================================================
    x_out = 3.22
    draw_arrow(ax, 2.84, y_main, x_out - 0.175, y_main, color=ec_blk, lw=1.0, hl=3.5, hw=2.05)
    ax.add_patch(patches.Circle((x_out, y_main), 0.16, facecolor="#d9f0df", edgecolor=ec_blk, lw=0.98, zorder=5))
    ax.text(x_out, y_main, r"$\hat{y}(x)$", ha="center", va="center", fontsize=7.4, fontweight="bold", color=tx_blk, zorder=6)
    ax.text(x_out, 1.465, "Margin", ha="center", va="center", fontsize=6.7, fontweight="bold", color=tx_blk)

    # Autograd dashed arrow straight down
    draw_arrow(ax, x_out, y_main - 0.17, x_out, 0.55, color=c_org, lw=0.98, ls="--", hl=3.5, hw=2.05)
    ax.text(
        x_out, 0.78, "autograd", ha="center", va="center",
        fontsize=5.9, fontweight="bold", color=c_org, style="italic",
        bbox=dict(boxstyle="round,pad=0.05", facecolor="#ffffff", edgecolor="none", alpha=0.96),
        zorder=7,
    )

    # Gradient tensor strip
    draw_strip(ax, x_out - 0.22, 0.40, 0.44, 0.13, s_blue)
    ax.text(x_out, 0.27, r"$\nabla_x \hat{y}(x)$", ha="center", va="center", fontsize=7.2, fontweight="bold", color=tx_blk)
    ax.text(x_out, 0.115, r"Top-$K$ axes", ha="center", va="center", fontsize=6.2, fontweight="bold", color=tx_sub)

    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"[ok] wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
