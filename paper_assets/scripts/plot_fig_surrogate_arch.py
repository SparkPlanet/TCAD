"""Generate Stage 1 neural network architecture diagram (Device-Structured Local-Global
Interaction Surrogate) in DAC 2025 MOSS style with larger, high-legibility fonts and
bolder graphical primitives.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[2]
OUT_PDF = ROOT / "TCAD_DORAX/figs/fig_m0_surrogate_arch.pdf"
OUT_PNG = ROOT / "paper_assets/previews/fig_m0_surrogate_arch.png"


def draw_grad_rbox(
    ax, x, y, w, h, c_top, c_bot, ec="#141414", lw=1.20, ls="-", r=0.06,
    shadow=False, zorder=2,
):
    if shadow:
        sh = FancyBboxPatch(
            (x + 0.025, y - 0.025), w, h,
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
    grad = np.linspace(0.0, 1.0, 64).reshape(64, 1)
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


def draw_rbox(ax, x, y, w, h, fc, ec="#141414", lw=1.10, ls="-", r=0.05, zorder=2):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(box)
    return box


def draw_trapezoid(ax, x, y, w, h_left, h_right, c_top, c_bot, ec="#141414", lw=1.20, zorder=3):
    yc = y + max(h_left, h_right) * 0.5
    pts = [
        (x, yc - h_left * 0.5),
        (x + w, yc - h_right * 0.5),
        (x + w, yc + h_right * 0.5),
        (x, yc + h_left * 0.5),
    ]
    clip_poly = Polygon(pts, closed=True, facecolor="none", edgecolor="none", zorder=zorder)
    ax.add_patch(clip_poly)

    cmap = LinearSegmentedColormap.from_list("tgrad", [c_bot, c_top])
    grad = np.linspace(0.0, 1.0, 48).reshape(48, 1)
    im = ax.imshow(
        grad, aspect="auto", origin="lower", cmap=cmap,
        extent=[x, x + w, yc - max(h_left, h_right) * 0.5, yc + max(h_left, h_right) * 0.5],
        zorder=zorder,
    )
    im.set_clip_path(clip_poly)

    border = Polygon(pts, closed=True, facecolor="none", edgecolor=ec, linewidth=lw, zorder=zorder + 0.4)
    ax.add_patch(border)


def draw_mlp_icon(
    ax, x, y, w, h, layers, c_top, c_bot, node_fc,
    ec_box="#141414", edge_c="#334155", r_node=0.043, lw_edge=0.68, zorder=3,
):
    draw_grad_rbox(ax, x, y, w, h, c_top=c_top, c_bot=c_bot, ec=ec_box, lw=1.22, r=0.06, shadow=True, zorder=zorder)
    pad_x = w * 0.20
    pad_y = h * 0.15
    xs = np.linspace(x + pad_x, x + w - pad_x, len(layers))
    coords = []
    for li, n_nodes in enumerate(layers):
        ys = [y + h * 0.5] if n_nodes == 1 else np.linspace(y + pad_y, y + h - pad_y, n_nodes)
        coords.append([(xs[li], yy) for yy in ys])

    for li in range(len(layers) - 1):
        for (x0, y0) in coords[li]:
            for (x1, y1) in coords[li + 1]:
                ax.plot([x0, x1], [y0, y1], color=edge_c, lw=lw_edge, alpha=0.84, zorder=zorder + 1)

    for li, layer_pts in enumerate(coords):
        col = node_fc[li % len(node_fc)]
        for (nx, ny) in layer_pts:
            c = patches.Circle(
                (nx, ny), r_node, facecolor=col, edgecolor="#141414",
                linewidth=0.92, zorder=zorder + 2,
            )
            ax.add_patch(c)


def draw_strip(ax, x, y, w, h, colors, ec="#141414", lw=0.82, horizontal=True, zorder=4):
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


def draw_arrow(ax, x0, y0, x1, y1, color="#141414", lw=1.30, ls="-", rad=0.0,
               hl=4.4, hw=2.6, zorder=6):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle=f"-|>,head_length={hl},head_width={hw}",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(arr)


def draw_op(ax, cx, cy, r, sym, fc="#ffffff", ec="#141414", fs=11.0, zorder=6):
    ax.add_patch(patches.Circle((cx, cy), r, facecolor=fc, edgecolor=ec, lw=1.20, zorder=zorder))
    ax.text(cx, cy - 0.005, sym, ha="center", va="center", fontsize=fs, fontweight="bold",
            color="#111111", zorder=zorder + 1)


def main() -> None:
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "mathtext.fontset": "stix",
    })

    fig, ax = plt.subplots(figsize=(7.28, 2.78))
    ax.set_xlim(0.0, 7.28)
    ax.set_ylim(0.0, 2.78)
    ax.axis("off")
    plt.subplots_adjust(left=0.003, right=0.997, top=0.992, bottom=0.008)

    ec_blk = "#141414"
    tx_blk = "#111111"
    tx_sub = "#374151"
    c_accent_org = "#c2410c"

    s_gray  = ["#f3f4f6", "#e5e7eb", "#d1d5db"]
    s_blue  = ["#e0edfa", "#bdd7f2", "#93bee8", "#bdd7f2"]
    s_peach = ["#fef0e1", "#fcdbb8", "#f7be85", "#fcdbb8"]
    s_mint  = ["#e4f4e8", "#c2e5cc", "#9fd5af"]
    s_lav   = ["#ebe3f7", "#d5c4ee", "#bca4e3"]
    s_rose  = ["#fce1e4", "#f5bcc3", "#ec9aa4"]

    # Outer crisp dashed container
    draw_grad_rbox(
        ax, 0.98, 0.06, 5.20, 2.66,
        c_top="#f7f8fa", c_bot="#ffffff",
        ec="#262626", lw=1.18, ls="--", r=0.08, shadow=False, zorder=1,
    )
    # MOSS-style solid black pill badge ("Frozen")
    draw_rbox(ax, 5.32, 2.44, 0.78, 0.21, fc="#1a1a1a", ec="#1a1a1a", lw=0.6, r=0.05, zorder=4)
    ax.text(5.71, 2.545, "Frozen", ha="center", va="center", fontsize=8.0, fontweight="bold",
            color="#ffffff", zorder=5)

    # =========================================================================
    # 1. Input: Device-Grouped Variation Strips {x^(j)} + Type Embedding e_{t_j}
    # =========================================================================
    ax.text(0.45, 2.58, r"$x \in \mathbb{R}^d$", ha="center", va="center",
            fontsize=9.6, fontweight="bold", color=tx_blk)
    row_ys = [2.00, 1.50, 0.80]
    dev_lbls = [r"$x^{(1)}$", r"$x^{(2)}$", r"$x^{(m)}$"]
    emb_lbls = [r"$\mathbf{e}_{t_1}$", r"$\mathbf{e}_{t_2}$", r"$\mathbf{e}_{t_m}$"]
    emb_cols = [["#bdd7f2", "#93bee8"], ["#f5bcc3", "#ec9aa4"], ["#bdd7f2", "#93bee8"]]

    draw_rbox(ax, 0.03, 0.68, 0.83, 1.74, fc="#fafafa", ec=ec_blk, lw=0.95, ls="-", r=0.045, zorder=1)
    for idx, ry in enumerate(row_ys):
        draw_strip(ax, 0.08, ry, 0.43, 0.18, s_gray)
        draw_strip(ax, 0.53, ry, 0.28, 0.18, emb_cols[idx])
        ax.text(0.295, ry + 0.26, dev_lbls[idx], ha="center", va="center", fontsize=8.5, color=tx_blk)
        ax.text(0.67, ry + 0.26, emb_lbls[idx], ha="center", va="center", fontsize=8.4, color=tx_blk)
        draw_arrow(ax, 0.87, ry + 0.09, 1.11, ry + 0.09, color=ec_blk, lw=1.20, hl=4.0, hw=2.3)

    ax.text(0.445, 1.22, r"$\vdots$", ha="center", va="center", fontsize=11.5, fontweight="bold", color=tx_blk)
    ax.text(0.445, 0.50, r"$m$ devices", ha="center", va="center", fontsize=8.2, color=tx_sub, style="italic")

    # =========================================================================
    # 2. Shared Local Encoder
    # =========================================================================
    draw_mlp_icon(
        ax, 1.12, 0.74, 0.73, 1.52,
        layers=[4, 5, 4],
        c_top="#dceafb", c_bot="#ffffff",
        node_fc=["#ffffff", "#bdd7f2", "#93bee8"],
        ec_box=ec_blk, edge_c="#334155", r_node=0.043, lw_edge=0.68,
    )
    ax.text(1.485, 2.41, "Local MLP", ha="center", va="center", fontsize=8.8, fontweight="bold", color=tx_blk)
    ax.text(1.485, 0.56, "(shared)", ha="center", va="center", fontsize=7.8, color=tx_sub, style="italic")

    # Output device tokens {h_j}
    hx = 2.09
    draw_rbox(ax, hx - 0.04, 0.73, 0.46, 1.53, fc="#ffffff", ec=ec_blk, lw=0.92, r=0.04, zorder=2)
    for idx, ry in enumerate(row_ys):
        draw_arrow(ax, 1.86, ry + 0.09, hx - 0.045, ry + 0.09, color=ec_blk, lw=1.18, hl=3.8, hw=2.2)
        draw_strip(ax, hx, ry, 0.38, 0.18, s_blue)
    ax.text(hx + 0.19, 2.41, r"$\{\mathbf{h}_j\}_{j=1}^m$", ha="center", va="center",
            fontsize=9.0, fontweight="bold", color=tx_blk)
    ax.text(hx + 0.19, 1.22, r"$\vdots$", ha="center", va="center", fontsize=11.5, fontweight="bold", color=tx_blk)

    # =========================================================================
    # 3. Bottom Global Branch: Proj -> Netlist Concat -> Global MLP -> g
    # =========================================================================
    bx = 2.61
    fy = 1.74
    ax.plot([hx + 0.42, bx], [fy, fy], color=ec_blk, lw=1.25, zorder=4)
    ax.plot([bx, bx], [fy, 0.48], color=ec_blk, lw=1.25, zorder=4)
    draw_arrow(ax, bx, 0.48, 2.75, 0.48, color=ec_blk, lw=1.25, hl=4.0, hw=2.3)

    # Trapezoid: Linear Compress
    draw_trapezoid(ax, 2.76, 0.27, 0.29, 0.42, 0.22, c_top="#fcdbb8", c_bot="#fff7ed", ec=ec_blk, lw=1.20)
    ax.text(2.85, 0.16, "Proj.", ha="center", va="center", fontsize=7.6, fontweight="bold", color=tx_sub)

    # Netlist-Order Concat strip
    draw_arrow(ax, 3.05, 0.48, 3.19, 0.48, color=ec_blk, lw=1.20, hl=3.8, hw=2.2)
    draw_strip(ax, 3.20, 0.39, 0.56, 0.18, ["#bdd7f2", "#93bee8", "#f5bcc3", "#bdd7f2", "#93bee8", "#7aaee0"])
    ax.text(3.52, 0.16, "Netlist Concat", ha="center", va="center", fontsize=7.5, fontweight="bold", color=tx_sub)

    # Global 2-layer MLP
    draw_arrow(ax, 3.76, 0.48, 3.90, 0.48, color=ec_blk, lw=1.20, hl=3.8, hw=2.2)
    draw_mlp_icon(
        ax, 3.91, 0.19, 0.58, 0.58,
        layers=[4, 3, 3],
        c_top="#fde2c4", c_bot="#ffffff",
        node_fc=["#ffffff", "#fcdbb8", "#f7be85"],
        ec_box=ec_blk, edge_c="#44403c", r_node=0.034, lw_edge=0.60,
    )
    ax.text(4.20, 0.88, "Global MLP", ha="center", va="center", fontsize=8.0, fontweight="bold", color=tx_blk)

    # Global context vector g
    draw_arrow(ax, 4.49, 0.48, 4.63, 0.48, color=ec_blk, lw=1.25, hl=3.9, hw=2.3)
    draw_strip(ax, 4.64, 0.39, 0.40, 0.18, s_peach)
    ax.text(4.84, 0.19, r"$\mathbf{g}$", ha="center", va="center", fontsize=9.4, fontweight="bold", color=tx_blk)

    # =========================================================================
    # 4. Top Branch: Multiplicative Modulation -> 3-Color Strip -> Fusion MLP -> {u_j}
    # =========================================================================
    draw_arrow(ax, bx, fy, 2.94, fy, color=ec_blk, lw=1.30, hl=4.0, hw=2.3)

    # Broadcast g upward
    ax.plot([4.84, 4.84, 3.06], [0.57, 1.18, 1.18], color=c_accent_org, lw=1.30, zorder=4)
    draw_arrow(ax, 3.06, 1.18, 3.06, fy - 0.12, color=c_accent_org, lw=1.30, hl=4.0, hw=2.3)
    ax.text(3.96, 1.05, r"broadcast $\mathbf{g}$", ha="center", va="center",
            fontsize=7.9, fontweight="bold", color=c_accent_org, style="italic")

    # Elementwise product circle odot
    draw_op(ax, 3.06, fy, 0.11, r"$\odot$", fc="#fff8eb", ec=ec_blk, fs=11.0)

    # 3-Color concatenated vector strip
    sx = 3.40
    draw_strip(ax, sx, 1.91, 0.18, 0.33, ["#e0edfa", "#bdd7f2", "#93bee8"], horizontal=False)
    draw_strip(ax, sx, 1.58, 0.18, 0.33, ["#e4f4e8", "#c2e5cc", "#9fd5af"], horizontal=False)
    draw_strip(ax, sx, 1.25, 0.18, 0.33, ["#fef0e1", "#fcdbb8", "#f7be85"], horizontal=False)

    # Zero-crossing crisp wires
    ax.plot([2.75, 2.75], [fy, 2.075], color=ec_blk, lw=1.20, zorder=5)
    draw_arrow(ax, 2.75, 2.075, sx - 0.01, 2.075, color=ec_blk, lw=1.20, hl=3.8, hw=2.2)
    draw_arrow(ax, 3.17, fy, sx - 0.01, fy, color=ec_blk, lw=1.25, hl=3.9, hw=2.3)
    ax.plot([3.24, 3.24], [1.18, 1.415], color=c_accent_org, lw=1.20, zorder=5)
    draw_arrow(ax, 3.24, 1.415, sx - 0.01, 1.415, color=c_accent_org, lw=1.20, hl=3.8, hw=2.2)

    ax.text(sx - 0.08, 2.43, r"$[\mathbf{h}_j,\,\mathbf{h}_j\!\odot\!\mathbf{g},\,\mathbf{g}]$",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color=tx_blk)

    # Fusion MLP
    draw_arrow(ax, sx + 0.18, fy, 3.80, fy, color=ec_blk, lw=1.30, hl=4.0, hw=2.3)
    draw_mlp_icon(
        ax, 3.81, 1.29, 0.64, 0.90,
        layers=[4, 4, 3],
        c_top="#d9f0df", c_bot="#ffffff",
        node_fc=["#ffffff", "#c2e5cc", "#9fd5af"],
        ec_box=ec_blk, edge_c="#334155", r_node=0.038, lw_edge=0.64,
    )
    ax.text(4.13, 2.34, "Fusion MLP", ha="center", va="center", fontsize=8.6, fontweight="bold", color=tx_blk)

    # Contextualized tokens {u_j}
    ux = 4.61
    draw_arrow(ax, 4.45, fy, ux - 0.04, fy, color=ec_blk, lw=1.25, hl=3.9, hw=2.3)
    draw_rbox(ax, ux - 0.035, fy - 0.35, 0.35, 0.70, fc="#ffffff", ec=ec_blk, lw=0.92, r=0.04, zorder=2)
    for dy_u in [0.21, 0.0, -0.21]:
        draw_strip(ax, ux, fy + dy_u - 0.07, 0.28, 0.14, s_mint)
    ax.text(ux + 0.14, 2.23, r"$\{\mathbf{u}_j\}$", ha="center", va="center",
            fontsize=9.0, fontweight="bold", color=tx_blk)

    # =========================================================================
    # 5. Dual Pooling (Mean + Max) -> Readout MLP
    # =========================================================================
    px = 5.08
    draw_arrow(ax, ux + 0.315, fy + 0.16, px - 0.01, fy + 0.21, color=ec_blk, lw=1.15, hl=3.6, hw=2.1)
    draw_arrow(ax, ux + 0.315, fy - 0.16, px - 0.01, fy - 0.21, color=ec_blk, lw=1.15, hl=3.6, hw=2.1)

    draw_strip(ax, px, fy + 0.03, 0.18, 0.35, s_lav, horizontal=False)
    draw_strip(ax, px, fy - 0.38, 0.18, 0.35, s_rose, horizontal=False)
    ax.text(px + 0.09, fy + 0.49, "Mean", ha="center", va="center", fontsize=7.8, fontweight="bold", color=tx_blk)
    ax.text(px + 0.09, fy - 0.49, "Max", ha="center", va="center", fontsize=7.8, fontweight="bold", color=tx_blk)

    # Readout MLP
    draw_arrow(ax, px + 0.18, fy, 5.42, fy, color=ec_blk, lw=1.30, hl=4.0, hw=2.3)
    draw_mlp_icon(
        ax, 5.43, 1.29, 0.67, 0.90,
        layers=[4, 3, 1],
        c_top="#e5dcf5", c_bot="#ffffff",
        node_fc=["#ffffff", "#d5c4ee", "#bca4e3"],
        ec_box=ec_blk, edge_c="#334155", r_node=0.039, lw_edge=0.68,
    )
    ax.text(5.765, 2.31, "Readout", ha="center", va="center", fontsize=8.6, fontweight="bold", color=tx_blk)

    # =========================================================================
    # 6. Outputs: Margin y_hat(x) & Autograd Vector nabla_x y_hat(x)
    # =========================================================================
    draw_arrow(ax, 6.10, fy, 6.42, fy, color=ec_blk, lw=1.38, hl=4.4, hw=2.6)
    ax.add_patch(patches.Circle((6.63, fy), 0.195, facecolor="#d9f0df", edgecolor=ec_blk, lw=1.28, zorder=5))
    ax.text(6.63, fy, r"$\hat{y}(x)$", ha="center", va="center", fontsize=9.4, fontweight="bold", color=tx_blk, zorder=6)
    ax.text(6.63, fy + 0.34, "Margin", ha="center", va="center", fontsize=8.4, fontweight="bold", color=tx_blk)

    # Autograd dashed terracotta arrow
    draw_arrow(ax, 6.63, fy - 0.205, 6.63, 0.96, color=c_accent_org, lw=1.30, ls="--", hl=4.2, hw=2.5)
    ax.text(6.68, 1.30, "autograd", ha="left", va="center", fontsize=7.6, fontweight="bold",
            color=c_accent_org, style="italic")

    # Gradient tensor strip
    draw_strip(ax, 6.29, 0.70, 0.68, 0.22, ["#e0edfa", "#bdd7f2", "#93bee8", "#7aaee0", "#bdd7f2"])
    ax.text(6.63, 0.49, r"$\nabla_x \hat{y}(x)$", ha="center", va="center", fontsize=9.4, fontweight="bold", color=tx_blk)
    ax.text(6.63, 0.25, r"Top-$K$ axes", ha="center", va="center", fontsize=8.0, fontweight="bold", color=tx_sub)

    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"[ok] wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
