"""Generate single-column IEEE TCAD Introduction figure (Fig. 1) in AdaTimer Fig. 1's
Left-to-Right causal two-row layout, focusing PURELY on the core challenges / failure
pathologies of existing high-sigma yield estimation paradigms (no method spoilers):
  - Row (a): Full-d Importance Sampling       --->  Orthogonal weight collapse -> High variance / slow convergence
  - Row (b): Surrogate / Single-Pass Screening --->  Tail extrapolation bias & missed mode -> False convergence

Side-view dual-tail Gaussian density profile (NO top-down view) on the left + open-axis
yield trace on the right. Strictly unified AdaTimer low-saturation pastel palette.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
OUT_PDF = ROOT / "TCAD_DORAX/figs/fig_intro_motivation.pdf"
OUT_PNG = ROOT / "paper_assets/previews/fig_intro_motivation.png"


def draw_side_pathology(
    ax, x0: float, y0: float, w: float, h: float,
    mode: str,
    palette: dict[str, str],
) -> None:
    """Draw a clean side-view 1D dual-tail Gaussian density showing existing failure pathologies."""
    bx0 = x0 + 0.08
    bx1 = x0 + w - 0.08
    bw = bx1 - bx0
    by = y0 + 0.21
    bh = h - 0.30

    def mx(z: np.ndarray | float) -> np.ndarray | float:
        return bx0 + ((z + 3.8) / 7.6) * bw

    def my(val: np.ndarray | float) -> np.ndarray | float:
        return by + val * bh

    z = np.linspace(-3.75, 3.75, 300)
    p = 0.86 * np.exp(-0.5 * (z / 1.05) ** 2)

    z_r = 2.05
    z_l = -2.20

    # Baseline axis
    ax.plot([bx0, bx1], [by, by], color=palette["ink"], lw=0.72, zorder=3)

    # Central safe body of prior p(x)
    m_safe = (z >= z_l) & (z <= z_r)
    ax.fill_between(mx(z[m_safe]), by, my(p[m_safe]),
                    color=palette["blue_l"], alpha=0.68, lw=0, zorder=2)
    ax.plot(mx(z), my(p), color=palette["blue_d"], lw=0.95, zorder=4)

    # True rare-failure tail regions (rose)
    m_r = z >= z_r
    m_l = z <= z_l
    ax.fill_between(mx(z[m_r]), by, my(p[m_r]),
                    color=palette["pink"], alpha=0.95, lw=0, zorder=2.5)
    ax.fill_between(mx(z[m_l]), by, my(p[m_l]),
                    color=palette["pink"], alpha=0.95, lw=0, zorder=2.5)

    # True failure boundaries
    ax.plot([mx(z_r), mx(z_r)], [by, my(0.52)], color=palette["red_d"], lw=0.95, ls="-", zorder=5)
    ax.plot([mx(z_l), mx(z_l)], [by, my(0.52)], color=palette["red_d"], lw=0.92, ls="--", zorder=5)

    ax.text(mx(0.0), my(0.46), r"$p(x)$", fontsize=6.4, color=palette["blue_d"],
            ha="center", va="center", zorder=6)

    if mode == "full_is":
        # Misaligned / off-axis full-d IS proposal bell q(x) on right flank
        q_is = 0.50 * np.exp(-0.5 * ((z - 2.78) / 0.52) ** 2)
        m_q = (z >= 1.55) & (z <= 3.75)
        ax.fill_between(mx(z[m_q]), by, my(q_is[m_q]),
                        color=palette["sand"], alpha=0.70, lw=0, zorder=3)
        ax.plot(mx(z[m_q]), my(q_is[m_q]), color=palette["sand_d"], lw=1.00, ls=":", zorder=5)

        # Uneven likelihood-ratio sample weights (one huge dot + tiny dots)
        ax.scatter([mx(2.38), mx(2.74), mx(3.15)], [my(0.11), my(0.24), my(0.10)],
                   s=[5, 22, 4], color=palette["red_d"], edgecolor=palette["ink"], lw=0.35, zorder=6)

        ax.text(mx(2.58), my(0.75), "Weight\ncollapse", fontsize=5.4, fontweight="bold",
                color=palette["red_d"], ha="center", va="center", linespacing=1.02, zorder=7)
        ax.text(mx(-2.95), my(0.35), "?", fontsize=9.8, fontweight="bold",
                color=palette["red_d"], ha="center", va="center", zorder=7)

        ax.text(mx(-2.55), by - 0.115, "Rare tail 2", fontsize=5.4,
                color=palette["sub"], ha="center", va="center", zorder=7)
        ax.text(mx(2.25), by - 0.115, r"Off-axis $q(x)$ ($d\!\gg\!1$)", fontsize=5.4,
                fontweight="bold", color=palette["sand_d"], ha="center", va="center", zorder=7)

    else:
        # Surrogate / Single-pass screening:
        # 1. Misplaced surrogate boundary z_sur > z_r (or tilted) leaving an uncounted failure sliver
        z_sur = 2.68
        ax.plot([mx(z_sur), mx(z_sur)], [by, my(0.56)], color=palette["sub"], lw=0.95, ls="-.", zorder=5)

        # Highlight the misclassified tail band between z_r and z_sur
        m_err = (z >= z_r) & (z <= z_sur)
        ax.fill_between(mx(z[m_err]), by, my(p[m_err]),
                        color=palette["sand"], alpha=0.95, lw=0, zorder=3.5)

        # Double-headed error gap between true boundary and surrogate boundary
        ax.annotate(
            "", xy=(mx(z_sur), my(0.44)), xytext=(mx(z_r), my(0.44)),
            arrowprops=dict(arrowstyle="<->", color=palette["red_d"], lw=0.68,
                            mutation_scale=4.5, shrinkA=0, shrinkB=0),
            zorder=7,
        )
        ax.text(mx(2.52), my(0.74), "Extrapolation\nbias", fontsize=5.3, fontweight="bold",
                color=palette["red_d"], ha="center", va="center", linespacing=1.02, zorder=7)

        # 2. Completely ignored opposing mode on left tail
        ax.text(mx(-2.95), my(0.35), "?", fontsize=9.8, fontweight="bold",
                color=palette["red_d"], ha="center", va="center", zorder=7)
        ax.text(mx(-2.60), my(0.74), "Missed\nmode", fontsize=5.3, fontweight="bold",
                color=palette["red_d"], ha="center", va="center", linespacing=1.02, zorder=7)

        ax.text(mx(-2.30), by - 0.115, "Opposing tail", fontsize=5.4,
                color=palette["red_d"], fontweight="bold", ha="center", va="center", zorder=7)
        ax.text(mx(2.15), by - 0.115, "Biased boundary", fontsize=5.4,
                style="italic", color=palette["sub"], ha="center", va="center", zorder=7)


def draw_pathology_trace(
    ax, x0: float, y0: float, w: float, h: float,
    mode: str,
    palette: dict[str, str],
) -> None:
    """Draw open-axis yield estimation trace contrasting (a) variance blow-up vs (b) false convergence."""
    ox = x0 + 0.16
    oy = y0 + 0.16
    pw = w - 0.22
    ph = h - 0.24

    # Axes with crisp arrowheads
    ax.annotate(
        "", xy=(ox, oy + ph), xytext=(ox, oy),
        arrowprops=dict(arrowstyle="-|>", color=palette["ink"], lw=0.78,
                        mutation_scale=6.5, shrinkA=0, shrinkB=0),
        zorder=4,
    )
    ax.annotate(
        "", xy=(ox + pw, oy), xytext=(ox, oy),
        arrowprops=dict(arrowstyle="-|>", color=palette["ink"], lw=0.78,
                        mutation_scale=6.5, shrinkA=0, shrinkB=0),
        zorder=4,
    )

    ax.text(ox - 0.04, oy + ph - 0.06, "Est.\n" + r"$P_f$", fontsize=6.0,
            color=palette["ink"], ha="right", va="top", linespacing=1.05)
    ax.text(ox + pw, oy - 0.055, "SPICE Calls", fontsize=6.0,
            color=palette["ink"], ha="right", va="top")

    t = np.linspace(0.05, 0.94, 150)
    xs = ox + t * pw

    # Groundtruth True P_f reference line (same height in both panels for fair visual comparison)
    y_true = oy + 0.56 * ph
    ax.plot([ox + 0.04 * pw, ox + 0.95 * pw], [y_true, y_true],
            color=palette["blue_d"], lw=1.05, ls="--", zorder=6)

    if mode == "full_is":
        # High-variance erratic oscillations & weight-spike jumps (slow / stalled convergence)
        y_norm = (
            0.50
            + 0.16 * np.exp(-0.8 * t) * np.sin(15.0 * t + 0.3)
            + 0.12 * np.exp(-((t - 0.44) / 0.045) ** 2)
            - 0.11 * np.exp(-((t - 0.72) / 0.055) ** 2)
        )
        band = (0.12 * np.exp(-0.4 * t) + 0.085) * ph
        ys = oy + y_norm * ph

        ax.fill_between(xs, np.maximum(oy + 0.05 * ph, ys - band),
                        np.minimum(oy + 0.76 * ph, ys + band),
                        color=palette["sand"], alpha=0.68, lw=0, zorder=2)
        ax.plot(xs, ys, color=palette["sand_d"], lw=1.15, zorder=5)

        ax.text(ox + 0.52 * pw, oy + 0.15 * ph, "High variance /\nnon-convergence",
                fontsize=5.4, color=palette["sand_d"], fontweight="bold",
                ha="center", va="center", linespacing=1.05, zorder=7)

        lx = ox + 0.46 * pw
        ly1, ly2 = oy + 0.95 * ph, oy + 0.82 * ph
        ax.plot([lx, lx + 0.13 * pw], [ly1, ly1], color=palette["blue_d"], lw=1.05, ls="--")
        ax.text(lx + 0.16 * pw, ly1, r"True $P_f$", fontsize=5.5, color=palette["ink"], va="center", ha="left")
        ax.plot([lx, lx + 0.13 * pw], [ly2, ly2], color=palette["sand_d"], lw=1.15)
        ax.text(lx + 0.16 * pw, ly2, r"Full-$d$ IS", fontsize=5.5, color=palette["ink"], va="center", ha="left")

    else:
        # Deceptively smooth & narrow band settling at a systematically biased plateau (false convergence)
        y_norm = 0.25 + 0.13 * np.exp(-8.0 * t) * np.cos(7.0 * t)
        band = (0.075 * np.exp(-5.5 * t) + 0.024) * ph
        ys = oy + y_norm * ph

        ax.fill_between(xs, ys - band, ys + band,
                        color=palette["pink"], alpha=0.72, lw=0, zorder=2)
        ax.plot(xs, ys, color=palette["red_d"], lw=1.18, zorder=5)

        xb_arr = ox + 0.86 * pw
        ax.annotate(
            "", xy=(xb_arr, y_true - 0.015), xytext=(xb_arr, oy + 0.265 * ph),
            arrowprops=dict(arrowstyle="<->", color=palette["red_d"], lw=0.72,
                            mutation_scale=5.0, shrinkA=0, shrinkB=0),
            zorder=7,
        )
        ax.text(xb_arr - 0.035, (y_true + oy + 0.265 * ph) * 0.5, "Severe\nbias",
                fontsize=5.4, color=palette["red_d"], fontweight="bold",
                ha="right", va="center", linespacing=1.04, zorder=7)

        ax.text(ox + 0.47 * pw, oy + 0.11 * ph, "False convergence",
                fontsize=5.5, color=palette["red_d"], fontweight="bold",
                ha="center", va="center", zorder=7)

        lx = ox + 0.46 * pw
        ly1, ly2 = oy + 0.95 * ph, oy + 0.82 * ph
        ax.plot([lx, lx + 0.13 * pw], [ly1, ly1], color=palette["blue_d"], lw=1.05, ls="--")
        ax.text(lx + 0.16 * pw, ly1, r"True $P_f$", fontsize=5.5, color=palette["ink"], va="center", ha="left")
        ax.plot([lx, lx + 0.13 * pw], [ly2, ly2], color=palette["red_d"], lw=1.18)
        ax.text(lx + 0.16 * pw, ly2, "Surrogate", fontsize=5.5, color=palette["ink"], va="center", ha="left")


def main() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    palette = {
        "ink":     "#1f2937",
        "sub":     "#475569",
        "card":    "#f8fafc",
        "card_e":  "#94a3b8",
        "blue_l":  "#cfe2f3",
        "blue_d":  "#476c9b",
        "sand":    "#fce5cd",
        "sand_d":  "#9a6128",
        "pink":    "#f4cccc",
        "red_d":   "#8c3b3b",
    }

    W, H = 3.50, 2.66
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, W), ylim=(0, H))
    ax.axis("off")

    card_x, card_w = 0.04, 1.76
    arr_x0, arr_x1 = 1.85, 2.07
    plot_x, plot_w = 2.13, 1.33

    ax.text(card_x + card_w * 0.5, 2.57, "Rare-Tail Failure Mechanism",
            fontsize=6.9, fontweight="bold", color=palette["ink"], ha="center", va="center")
    ax.text(plot_x + plot_w * 0.5 + 0.05, 2.57, "Yield Estimation Behavior",
            fontsize=6.9, fontweight="bold", color=palette["ink"], ha="center", va="center")

    rows = [
        ("full_is",   1.46, "(a)", r"Full-$d$ Importance Sampling"),
        ("surrogate", 0.18, "(b)", "Surrogate / Single-Pass Screening"),
    ]
    row_h = 1.02

    for mode, y0, tag, card_title in rows:
        r = 0.06
        ax.add_patch(FancyBboxPatch(
            (card_x + r, y0 + r), card_w - 2 * r, row_h - 2 * r,
            boxstyle=f"round,pad={r}", facecolor=palette["card"],
            edgecolor=palette["card_e"], lw=0.72, zorder=1,
        ))
        ax.text(card_x + card_w * 0.5, y0 + row_h - 0.092, card_title,
                fontsize=6.2, color=palette["ink"], fontweight="bold",
                ha="center", va="center", zorder=6)

        draw_side_pathology(ax, card_x + 0.02, y0 + 0.01, card_w - 0.04, row_h - 0.16, mode, palette)

        ay = y0 + row_h * 0.50
        ax.annotate(
            "", xy=(arr_x1, ay), xytext=(arr_x0, ay),
            arrowprops=dict(arrowstyle="-|>", color=palette["ink"], lw=0.95,
                            mutation_scale=8.0, shrinkA=0, shrinkB=0),
            zorder=5,
        )

        draw_pathology_trace(ax, plot_x, y0 + 0.02, plot_w, row_h - 0.04, mode, palette)

        ax.text(W * 0.50, y0 - 0.095, tag, fontsize=7.6, color=palette["ink"], ha="center", va="center")

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, dpi=400)
    fig.savefig(OUT_PNG, dpi=400)
    plt.close(fig)
    print(f"Saved: {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
