"""Generate publication-grade 2x3 Efficiency-Accuracy Pareto Frontier figure
across all six FreePDK45 SPICE benchmarks (matching Table II):
  Row 1: sram18 (18D), sram243 (243D), sram1203 (1203D)
  Row 2: ota5_joint3m (15D), strongarm30 (30D), bgr24_band (24D)

Pure-vector PDF output for IEEE TCAD manuscript.
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "paper/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {
    "DORAX":   "#0d9488",
    "OptiMIS": "#2563eb",
    "LRTA":    "#db2777",
    "HSCS":    "#d97706",
    "MNIS":    "#dc2626",
    "AIS":     "#7c3aed",
    "ACS":     "#475569",
}
MARKERS = {
    "DORAX":   "*",
    "OptiMIS": "D",
    "LRTA":    "P",
    "HSCS":    "s",
    "MNIS":    "o",
    "AIS":     "^",
    "ACS":     "v",
}

# Exact Table II entries: (total_spice_calls, rel_err_pct, is_false_conv)
TABLE2 = {
    "sram18": {
        "title": "(a) sram18 (18D, 6T cell)",
        "MNIS":    (32643, -1.3, False),
        "HSCS":    (17118, +3.8, False),
        "AIS":     (12496, +3.1, False),
        "ACS":     (8457,  -5.7, False),
        "LRTA":    (8338,  -2.9, False),
        "OptiMIS": (4200,  +2.9, False),
        "DORAX":   (1240,  -2.0, False),
    },
    "sram243": {
        "title": "(b) sram243 (243D, partial array)",
        "MNIS":    (21687, +1.4, False),
        "HSCS":    (13538, -6.3, False),
        "AIS":     (36550, -13.2, False),
        "ACS":     (44230, -9.2, False),
        "LRTA":    (8929,  +2.0, False),
        "OptiMIS": (6700,  -7.8, False),
        "DORAX":   (1240,  -2.5, False),
    },
    "sram1203": {
        "title": "(c) sram1203 (1203D, full array)",
        "MNIS":    (48790, +1.0, False),
        "HSCS":    (35840, +11.7, False),
        "AIS":     (37658, -17.4, False),
        "ACS":     (59392, +18.5, False),
        "LRTA":    (22300, +3.4, False),
        "OptiMIS": (7200,  +0.8, False),
        "DORAX":   (2655,  +0.7, False),
    },
    "ota5_joint3m": {
        "title": "(d) ota5_joint3m (15D, 3-mode)",
        "MNIS":    (5912,  -48.3, True),
        "HSCS":    (15702, -28.0, False),
        "AIS":     (16682, -48.3, True),
        "ACS":     (25702, -42.9, False),
        "LRTA":    (2305,  -14.0, False),
        "OptiMIS": (69060, -20.1, False),
        "DORAX":   (1672,  -6.1, False),
    },
    "strongarm30": {
        "title": "(e) strongarm30 (30D, curved)",
        "MNIS":    (4924,  -6.1, False),
        "HSCS":    (4520,  -6.1, False),
        "AIS":     (4472,  -7.1, False),
        "ACS":     (20023, -1.2, False),
        "LRTA":    (1281,  -16.9, False),
        "OptiMIS": (24464, +0.8, False),
        "DORAX":   (1916,  -4.8, False),
    },
    "bgr24_band": {
        "title": "(f) bgr24_band (24D, 2-sided)",
        "MNIS":    (9532,  -30.2, False),
        "HSCS":    (6428,  -4.5, False),
        "AIS":     (16956, -21.9, False),
        "ACS":     (13328, -9.3, False),
        "LRTA":    (1921,  -16.6, False),
        "OptiMIS": (60392, -16.5, False),
        "DORAX":   (1482,  -5.1, False),
    },
}


def main() -> None:
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "font.size": 8.2,
        "axes.labelsize": 8.4,
        "axes.titlesize": 8.3,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.7,
        "axes.linewidth": 0.68,
        "grid.linewidth": 0.42,
        "grid.alpha": 0.35,
    })

    fig, axes = plt.subplots(2, 3, figsize=(7.25, 4.30), sharex=True)
    plt.subplots_adjust(left=0.088, right=0.985, top=0.84, bottom=0.11, wspace=0.14, hspace=0.25)

    order_cases = [
        ["sram18", "sram243", "sram1203"],
        ["ota5_joint3m", "strongarm30", "bgr24_band"],
    ]
    methods = ["MNIS", "HSCS", "AIS", "ACS", "LRTA", "OptiMIS", "DORAX"]
    handles = {}

    for row in range(2):
        for col in range(3):
            ax = axes[row, col]
            cname = order_cases[row][col]
            cfg = TABLE2[cname]

            # Shaded +/-10% golden accuracy band
            ax.axhspan(-10, 10, color="#0d9488", alpha=0.09, zorder=1)
            ax.axhline(0, color="#0f172a", ls="--", lw=0.95, zorder=2)

            if row == 1:
                ax.axhspan(-62, -15, color="#dc2626", alpha=0.045, zorder=0)

            for m in methods:
                sp, err, fc = cfg[m]
                if m == "DORAX":
                    ax.scatter([sp], [err], s=195, color="#0d9488", alpha=0.18, edgecolors="none", zorder=5)
                    h = ax.scatter([sp], [err], s=118, color=COLORS[m], marker=MARKERS[m],
                                   edgecolors="white", linewidths=0.7, zorder=7, label=m)
                else:
                    h = ax.scatter([sp], [err], s=42, color=COLORS[m], marker=MARKERS[m],
                                   edgecolors="white", linewidths=0.55, zorder=4, label=m)
                    if fc:
                        ax.scatter([sp], [err], s=110, facecolors="none", edgecolors="#dc2626",
                                   linewidths=0.9, ls="--", zorder=3)
                handles[m] = h

            # Crisp, zero-overlap annotations
            if cname == "sram18":
                ax.text(1580, -9.2, "DORAX\n1.2k", fontsize=6.4, color="#0f766e", fontweight="bold")
                ax.annotate("Ideal:\nFast + Accurate", xy=(1180, 4.5), xytext=(2900, 14.2),
                            fontsize=6.2, color="#0f766e", style="italic",
                            arrowprops=dict(arrowstyle="->", color="#0f766e", lw=0.72))
            elif cname == "sram243":
                ax.text(1580, -9.2, "DORAX\n1.2k", fontsize=6.4, color="#0f766e", fontweight="bold")
            elif cname == "sram1203":
                ax.text(2850, -9.0, "DORAX\n2.7k (+0.7%)", fontsize=6.3, color="#0f766e", fontweight="bold")
                ax.text(12500, -18.5, "AIS/ACS drift\n(±18%, 38k–59k)", fontsize=5.8,
                        color="#475569", ha="center", va="center")
            elif cname == "ota5_joint3m":
                ax.text(1080, 3.2, "DORAX (1.7k)", fontsize=6.4, color="#0f766e", fontweight="bold")
                ax.text(9800, -56.8, "False conv. (-48%)", fontsize=6.2, color="#b91c1c",
                        fontweight="bold", ha="center")
                ax.text(72000, -12.0, "OptiMIS\n69k", fontsize=5.8, color="#1d4ed8", ha="right")
            elif cname == "strongarm30":
                ax.text(1950, 3.5, "DORAX (1.9k)", fontsize=6.4, color="#0f766e", fontweight="bold")
                ax.text(1120, -27.5, "LRTA (-17%)", fontsize=6.0, color="#be185d")
            elif cname == "bgr24_band":
                ax.text(1520, 3.5, "DORAX (1.5k)", fontsize=6.4, color="#0f766e", fontweight="bold")
                ax.text(9500, -40.5, "One-sided skew\n(MNIS -30%)", fontsize=5.9, color="#b91c1c", ha="center")
                ax.text(65000, -10.5, "OptiMIS\n60k", fontsize=5.8, color="#1d4ed8", ha="right")

            ax.set_xscale("log")
            ax.set_xlim(900, 95000)
            ax.set_xticks([1000, 3000, 10000, 30000, 90000])
            ax.set_xticklabels(["1k", "3k", "10k", "30k", "90k"])
            ax.xaxis.set_minor_formatter(plt.NullFormatter())

            if row == 0:
                ax.set_ylim(-24, 24)
                ax.set_yticks([-20, -10, 0, 10, 20])
            else:
                ax.set_ylim(-60, 18)
                ax.set_yticks([-50, -30, -10, 0, 10])

            if col > 0:
                ax.tick_params(axis="y", labelleft=False)
            if row == 1:
                ax.set_xlabel("Total SPICE Calls (log scale)")
            ax.set_title(cfg["title"], fontsize=8.2, fontweight="bold", pad=4)
            ax.grid(True, which="major")

    axes[0, 0].set_ylabel("Rel. Error vs. MC (%)")
    axes[1, 0].set_ylabel("Rel. Error vs. MC (%)")

    band_patch = patches.Patch(facecolor="#0d9488", alpha=0.14, edgecolor="#0d9488",
                               lw=0.6, label="±10% Golden Band")
    leg_order = ["DORAX", "OptiMIS", "LRTA", "HSCS", "MNIS", "AIS", "ACS"]
    leg_handles = [handles[k] for k in leg_order] + [band_patch]
    leg_labels = leg_order + ["±10% Golden Band"]
    fig.legend(leg_handles, leg_labels, loc="upper center", bbox_to_anchor=(0.53, 0.99),
               ncol=4, frameon=True, facecolor="white", edgecolor="#cbd5e1",
               columnspacing=1.1, handletextpad=0.35, borderpad=0.35)

    for ext in ["pdf", "png"]:
        out_path = OUT_DIR / f"fig_exp_pareto_6cases.{ext}"
        fig.savefig(out_path, dpi=300 if ext == "png" else None)
    plt.close(fig)
    print(f"[ok] wrote {OUT_DIR / 'fig_exp_pareto_6cases.pdf'}")


if __name__ == "__main__":
    main()
