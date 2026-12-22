"""Generate ultra-clean 100% pure-vector 1x2 Grouped-Bar controlled scaling figure (Fig. 6)
matching the minimalist pastel aesthetic of IEEE TCAD AdaTimer Fig. 9:
  - Soft pastel fills + crisp thin black outlines
  - Zero bar-top error bars, zero bar-top text clutter, zero dense minor ticks
  - Clean light dashed placeholder slots for the 3 pending cross-domain circuits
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
DATA_PATH = ROOT / "results/dim_scaling_probe/dim_scaling_summary.json"
OUT_PDF = ROOT / "paper/figures/fig_exp_dim_scaling.pdf"
OUT_PNG = ROOT / "paper/figures/fig_exp_dim_scaling.png"


def main() -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))

    all_cases = [
        ("sram18",       "sram18"),
        ("sram243",      "sram243"),
        ("sram1203",     "sram1203"),
        ("ota5_joint3m", "ota5_joint3m"),
        ("strongarm30",  "strongarm30"),
        ("bgr24_band",   "bgr24_band"),
    ]
    x_pos = np.arange(len(all_cases), dtype=float)
    x_labels = [lbl for _, lbl in all_cases]

    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "font.size": 8.4,
        "axes.labelsize": 8.6,
        "axes.titlesize": 8.6,
        "xtick.labelsize": 7.7,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.6,
        "axes.linewidth": 0.72,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.25, 2.75))
    plt.subplots_adjust(left=0.088, right=0.985, top=0.74, bottom=0.225, wspace=0.23)

    # AdaTimer Fig. 9 calm pastel palette
    c_dorax = "#d9ead3"  # soft pastel sage green
    c_orac  = "#cfe2f3"  # soft pastel powder blue
    c_samp  = "#f4cccc"  # soft pastel blush pink
    edge_c  = "#1a1a1a"

    w = 0.215

    # Clean horizontal reference lines
    ax1.axhline(100.0 / 256.0, color="#7f1d1d", ls=":", lw=0.95, zorder=2)
    ax2.axhline(0.10, color="#115e59", ls="--", lw=0.95, zorder=2)

    # Subtle vertical divider between SRAMs and Cross-Domain pending slots
    for ax in (ax1, ax2):
        ax.axvline(2.5, color="#d1d5db", ls="-", lw=0.70, zorder=1)

    for i, (cname, _) in enumerate(all_cases):
        if cname in data:
            d = data[cname]
            s_ess = d["sample_full_d"]["ess_fail_pct_mean"]
            o_ess = d["oracle_mpp_full_d"]["ess_fail_pct_mean"]
            x_ess = d["dorax_axial_1d"]["ess_pair_pct_mean"]

            s_fom = d["sample_full_d"]["fom_mean"]
            o_fom = d["oracle_mpp_full_d"]["fom_mean"]
            x_fom = d["dorax_axial_1d"]["fom_mean"]

            ax1.bar(i - w, s_ess, width=w, color=c_samp, edgecolor=edge_c, linewidth=0.72, zorder=3)
            ax1.bar(i,     o_ess, width=w, color=c_orac, edgecolor=edge_c, linewidth=0.72, zorder=3)
            ax1.bar(i + w, x_ess, width=w, color=c_dorax, edgecolor=edge_c, linewidth=0.72, zorder=4)

            ax2.bar(i - w, s_fom, width=w, color=c_samp, edgecolor=edge_c, linewidth=0.72, zorder=3)
            ax2.bar(i,     o_fom, width=w, color=c_orac, edgecolor=edge_c, linewidth=0.72, zorder=3)
            ax2.bar(i + w, x_fom, width=w, color=c_dorax, edgecolor=edge_c, linewidth=0.72, zorder=4)
        else:
            # Calm, clean dashed placeholder bars (no noisy zebra hatching)
            for dx in (-w, 0.0, +w):
                ax1.add_patch(patches.Rectangle(
                    (i + dx - w / 2, 0.20), w, 10.0 - 0.20,
                    facecolor="#f8fafc", edgecolor="#cbd5e1",
                    linestyle="--", linewidth=0.70, zorder=3,
                ))
                ax2.add_patch(patches.Rectangle(
                    (i + dx - w / 2, 0.015), w, 0.16 - 0.015,
                    facecolor="#f8fafc", edgecolor="#cbd5e1",
                    linestyle="--", linewidth=0.70, zorder=3,
                ))

    # Subtle single TBD caption in the pending half
    ax1.text(4.0, 26.0, "TBD", ha="center", va="center", fontsize=7.6, color="#94a3b8", style="italic")
    ax2.text(4.0, 0.34, "TBD", ha="center", va="center", fontsize=7.6, color="#94a3b8", style="italic")

    # Panel (a) formatting — clean sparse major ticks ONLY, no minor tick comb
    ax1.set_yscale("log")
    ax1.set_ylim(0.20, 160.0)
    ax1.set_xlim(-0.55, 5.55)
    ax1.yaxis.set_major_locator(FixedLocator([1, 10, 100]))
    ax1.yaxis.set_minor_locator(NullLocator())
    ax1.set_yticklabels(["1", "10", "100"])
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(x_labels, rotation=28, ha="right")
    ax1.set_ylabel("Normalized ESS (%)")
    ax1.set_title("(a) Estimator Efficiency", fontsize=8.4, fontweight="bold", pad=5)
    ax1.tick_params(axis="both", which="major", direction="in", length=3.2)
    ax1.grid(True, which="major", axis="y", alpha=0.22, linewidth=0.45)
    ax1.set_axisbelow(True)

    # Panel (b) formatting — clean sparse major ticks ONLY
    ax2.set_yscale("log")
    ax2.set_ylim(0.015, 1.6)
    ax2.set_xlim(-0.55, 5.55)
    ax2.yaxis.set_major_locator(FixedLocator([0.02, 0.1, 1.0]))
    ax2.yaxis.set_minor_locator(NullLocator())
    ax2.set_yticklabels(["0.02", "0.1", "1.0"])
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(x_labels, rotation=28, ha="right")
    ax2.set_ylabel(r"Matched-Budget FOM ($N \leq 256$)")
    ax2.set_title("(b) Matched-Budget FOM", fontsize=8.4, fontweight="bold", pad=5)
    ax2.tick_params(axis="both", which="major", direction="in", length=3.2)
    ax2.grid(True, which="major", axis="y", alpha=0.22, linewidth=0.45)
    ax2.set_axisbelow(True)

    # Clean frameless top legend (AdaTimer Fig. 9 style)
    leg_handles = [
        patches.Patch(facecolor=c_samp, edgecolor=edge_c, lw=0.72,
                      label=r"Sample-Centered Full-$d$ IS"),
        patches.Patch(facecolor=c_orac, edgecolor=edge_c, lw=0.72,
                      label=r"Oracle-MPP Full-$d$ IS ($u_c=0$)"),
        patches.Patch(facecolor=c_dorax, edgecolor=edge_c, lw=0.72,
                      label=r"DORAX (1D Axial IS, $w_\perp\equiv 1$)"),
        patches.Patch(facecolor="#f8fafc", edgecolor="#cbd5e1", ls="--", lw=0.75,
                      label="Pending (TBD)"),
        Line2D([0], [0], color="#7f1d1d", ls=":", lw=1.0, label=r"Collapse Floor ($1/N$)"),
        Line2D([0], [0], color="#115e59", ls="--", lw=1.0, label="Target FOM (0.10)"),
    ]
    fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.53, 0.995),
               ncol=3, frameon=False, columnspacing=1.0, handlelength=1.45,
               handletextpad=0.4, labelspacing=0.32)

    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"[ok] wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
