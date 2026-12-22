"""Generate ultra-clean 100% pure-vector 2x3 Minimalist Pastel Bar Chart for
10-Seed Robustness Study (Fig. 7), matching IEEE TCAD AdaTimer Fig. 9 & Fig. 6:
  - Soft pastel fills + crisp thin dark outlines + clean inward major ticks
  - Zero cluttered bar-top text labels, zero dense minor ticks, zero zebra hatching
  - Row 1: 10-Seed Mean Absolute Relative Error (%)
  - Row 2: 10-Seed Average Total SPICE Calls (log scale)
  - Clean pale dashed TBD placeholder for OptiMIS on strongarm30
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, FixedLocator

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "results/robustness_5seed/unified_10seed_robustness.json"
OUT_PDF = ROOT / "paper/figures/fig_exp_robustness_10seed.pdf"
OUT_PNG = ROOT / "paper/figures/fig_exp_robustness_10seed.png"


def main() -> None:
    rob = json.loads(DATA_PATH.read_text(encoding="utf-8"))

    cases = [
        ("ota5_joint3m", "ota5_joint3m (15D, 3-mode)"),
        ("strongarm30",  "strongarm30 (30D, curved)"),
        ("bgr24_band",   "bgr24_band (24D, 2-sided)"),
    ]
    # Calm AdaTimer-harmonized pastel palette
    methods = [
        ("MNIS",    "mnis",        "#f4cccc"),  # pastel blush pink
        ("HSCS",    "hscs",        "#fce5cd"),  # pastel warm sand
        ("AIS",     "ais",         "#e2d9f3"),  # pastel lavender
        ("ACS",     "acs",         "#e2e8f0"),  # pastel cool slate
        ("LRTA",    "lrta",        "#f7d6e6"),  # pastel rose
        ("OptiMIS", "optimis",     "#cfe2f3"),  # pastel powder blue
        ("DORAX",   "hoist_bcdis", "#d9ead3"),  # pastel sage green (ours)
    ]

    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "font.size": 8.2,
        "axes.labelsize": 8.4,
        "axes.titlesize": 8.4,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.6,
        "axes.linewidth": 0.72,
    })

    fig, axes = plt.subplots(2, 3, figsize=(7.25, 3.80), sharex="col")
    plt.subplots_adjust(left=0.095, right=0.985, top=0.855, bottom=0.145, wspace=0.12, hspace=0.27)

    edge_c = "#1a1a1a"
    x_pos = np.arange(len(methods), dtype=float)
    x_labels = [m[0] for m in methods]
    col_top = ["(a)", "(b)", "(c)"]
    col_bot = ["(d)", "(e)", "(f)"]

    bw = 0.50
    for col, (cname, title) in enumerate(cases):
        ax_err = axes[0, col]
        ax_sp  = axes[1, col]

        # Row 1: subtle 10% reference line
        ax_err.axhspan(0, 10, color="#d9ead3", alpha=0.28, zorder=0)
        ax_err.axhline(10, color="#115e59", ls="--", lw=0.90, zorder=2)

        # Row 2: 100k budget ceiling
        ax_sp.axhline(100000, color="#7f1d1d", ls=":", lw=0.95, zorder=2)

        for idx, (label, key, color) in enumerate(methods):
            if key not in rob[cname]:
                # Calm pale dashed placeholder box (no noisy hatching)
                ax_err.add_patch(patches.Rectangle(
                    (idx - bw / 2, 0.0), bw, 22.0,
                    facecolor="#f8fafc", edgecolor="#cbd5e1",
                    linestyle="--", linewidth=0.75, zorder=3,
                ))
                ax_err.text(idx, 24.5, "TBD", ha="center", va="bottom",
                            fontsize=6.5, color="#94a3b8", style="italic")

                ax_sp.add_patch(patches.Rectangle(
                    (idx - bw / 2, 600.0), bw, 12000.0 - 600.0,
                    facecolor="#f8fafc", edgecolor="#cbd5e1",
                    linestyle="--", linewidth=0.75, zorder=3,
                ))
                ax_sp.text(idx, 14500.0, "TBD", ha="center", va="bottom",
                           fontsize=6.5, color="#94a3b8", style="italic")
                continue

            v = rob[cname][key]
            abs_err = float(v["abs_err_mean_pct"])
            avg_sp  = float(v["spice_mean"])
            lw_bar  = 0.95 if label == "DORAX" else 0.70

            ax_err.bar(idx, abs_err, width=bw, color=color, edgecolor=edge_c,
                       linewidth=lw_bar, zorder=4)
            ax_sp.bar(idx, avg_sp, width=bw, color=color, edgecolor=edge_c,
                      linewidth=lw_bar, zorder=4)

        # Row 1 axes — sparse clean major ticks only
        ax_err.set_ylim(0, 76)
        ax_err.yaxis.set_major_locator(FixedLocator([0, 20, 40, 60]))
        ax_err.yaxis.set_minor_locator(NullLocator())
        ax_err.set_title(f"{col_top[col]} {title}", fontsize=8.2, fontweight="bold", pad=5)
        ax_err.tick_params(axis="both", which="major", direction="in", length=3.0)
        ax_err.grid(True, axis="y", alpha=0.22, linewidth=0.45)
        ax_err.set_axisbelow(True)
        if col > 0:
            ax_err.tick_params(axis="y", labelleft=False)
        else:
            ax_err.set_ylabel("Mean Abs. Error (%)")

        # Row 2 axes — sparse clean major log ticks only (NO minor comb!)
        ax_sp.set_yscale("log")
        ax_sp.set_ylim(600, 220000)
        ax_sp.yaxis.set_major_locator(FixedLocator([1000, 10000, 100000]))
        ax_sp.yaxis.set_minor_locator(NullLocator())
        ax_sp.set_yticklabels(["1k", "10k", "100k"])
        ax_sp.set_xticks(x_pos)
        ax_sp.set_xticklabels(x_labels, rotation=32, ha="right")
        ax_sp.get_xticklabels()[-1].set_fontweight("bold")
        ax_sp.set_title(f"{col_bot[col]} {title}", fontsize=8.2, fontweight="bold", pad=4)
        ax_sp.tick_params(axis="both", which="major", direction="in", length=3.0)
        ax_sp.grid(True, which="major", axis="y", alpha=0.22, linewidth=0.45)
        ax_sp.set_axisbelow(True)
        if col > 0:
            ax_sp.tick_params(axis="y", labelleft=False)
        else:
            ax_sp.set_ylabel("Avg. SPICE Calls")

    # Crisp 1-line frameless top legend
    leg_h = [
        patches.Patch(facecolor="#d9ead3", edgecolor=edge_c, lw=0.85, label="DORAX (Ours)"),
        Line2D([0], [0], color="#115e59", ls="--", lw=1.0, label="10% Error Ref."),
        Line2D([0], [0], color="#7f1d1d", ls=":", lw=1.05, label="100k Budget Cap"),
        patches.Patch(facecolor="#f8fafc", edgecolor="#cbd5e1", ls="--", lw=0.75, label="Pending (TBD)"),
    ]
    fig.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.54, 0.985),
               ncol=4, frameon=False, columnspacing=1.2, handlelength=1.45, handletextpad=0.4)

    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"[ok] wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
