"""Generate 100% pure-vector 2-panel controlled dimensional scaling figure (Fig. 6):
    Panel (a): Normalized Estimator ESS (%) vs. Dimension d (sram18, sram243, sram1203)
    Panel (b): Estimator FOM at Matched Budget (<=256 SPICE calls) vs. Dimension d

Compares three estimators on the EXACT SAME calibrated DORAX axis a and crossing c0:
  1. DORAX (Orthogonal 1D Axial IS, w_perp === 1, <=222 SPICE calls)
  2. Oracle-MPP Full-d IS (q = N(c0*a, I_d), u_c = 0; idealized MNIS upper bound)
  3. Sample-Centered Full-d IS (q = N(x_c, I_d), ||u_c|| ~ sqrt(d-1))
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "results/dim_scaling_probe/dim_scaling_summary.json"
OUT_PDF = ROOT / "paper/figures/fig_exp_dim_scaling.pdf"
OUT_PNG = ROOT / "paper/figures/fig_exp_dim_scaling.png"


def main() -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    cases = ["sram18", "sram243", "sram1203"]
    dims = np.array([data[c]["dim"] for c in cases], dtype=float)
    x_pos = np.arange(len(cases), dtype=float)
    x_labels = [
        "sram18\n($d=18$)",
        "sram243\n($d=243$)",
        "sram1203\n($d=1203$)",
    ]

    # Panel (a): Normalized estimator contribution ESS (%)
    dorax_ess = np.array([data[c]["dorax_axial_1d"]["ess_pair_pct_mean"] for c in cases])
    dorax_ess_sd = np.array([data[c]["dorax_axial_1d"]["ess_pair_pct_std"] for c in cases])

    orac_ess = np.array([data[c]["oracle_mpp_full_d"]["ess_fail_pct_mean"] for c in cases])
    orac_ess_sd = np.array([data[c]["oracle_mpp_full_d"]["ess_fail_pct_std"] for c in cases])

    samp_ess = np.array([data[c]["sample_full_d"]["ess_fail_pct_mean"] for c in cases])
    samp_ess_sd = np.array([data[c]["sample_full_d"]["ess_fail_pct_std"] for c in cases])

    # Panel (b): Matched-budget FOM (<=256 SPICE calls)
    dorax_fom = np.array([data[c]["dorax_axial_1d"]["fom_mean"] for c in cases])
    dorax_fom_sd = np.array([data[c]["dorax_axial_1d"]["fom_std"] for c in cases])

    orac_fom = np.array([data[c]["oracle_mpp_full_d"]["fom_mean"] for c in cases])
    orac_fom_sd = np.array([data[c]["oracle_mpp_full_d"]["fom_std"] for c in cases])

    samp_fom = np.array([data[c]["sample_full_d"]["fom_mean"] for c in cases])
    samp_fom_sd = np.array([data[c]["sample_full_d"]["fom_std"] for c in cases])

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 8.8,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.6,
        "axes.linewidth": 0.7,
        "grid.linewidth": 0.45,
        "grid.alpha": 0.35,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.75))
    plt.subplots_adjust(left=0.085, right=0.985, top=0.77, bottom=0.175, wspace=0.28)

    c_dorax = "#0f9d7a"
    c_orac  = "#1d4ed8"
    c_samp  = "#c92a2a"

    # ---- Panel (a): Normalized Estimator ESS (%) ----
    ax1.axhline(100.0 / 256.0, color="#64748b", ls=":", lw=1.0, zorder=1)
    ax1.text(1.0, 0.345, r"Single-sample collapse floor ($1/N = 0.39\%$)",
             fontsize=6.8, color="#475569", style="italic", ha="center", va="top", zorder=2)

    h1 = ax1.errorbar(
        x_pos, dorax_ess, yerr=dorax_ess_sd,
        color=c_dorax, ls="-", lw=2.1, marker="*", ms=8.0, capsize=3.0, capthick=1.1,
        markeredgecolor="white", markeredgewidth=0.4, zorder=5,
        label=r"DORAX (1D Axial IS, $w_\perp \equiv 1$)",
    )
    h2 = ax1.errorbar(
        x_pos, orac_ess, yerr=orac_ess_sd,
        color=c_orac, ls="--", lw=1.6, marker="s", ms=5.0, capsize=3.0, capthick=1.0,
        zorder=4,
        label=r"Oracle-MPP Full-$d$ IS ($u_c = 0$)",
    )
    h3 = ax1.errorbar(
        x_pos, samp_ess, yerr=samp_ess_sd,
        color=c_samp, ls="-.", lw=1.6, marker="o", ms=5.0, capsize=3.0, capthick=1.0,
        zorder=4,
        label=r"Sample-Centered Full-$d$ IS ($\|u_c\| \approx \sqrt{d-1}$)",
    )

    # Direct value labels on Panel (a)
    for i in range(len(cases)):
        ax1.annotate(f"{dorax_ess[i]:.1f}%", (x_pos[i], dorax_ess[i]),
                     xytext=(0, 6 if i < 2 else 8), textcoords="offset points",
                     ha="center", fontsize=7.2, fontweight="bold", color="#0f766e")
        ax1.annotate(f"{orac_ess[i]:.1f}%", (x_pos[i], orac_ess[i]),
                     xytext=(0, 7), textcoords="offset points",
                     ha="center", fontsize=7.0, color="#1e40af")
        ax1.annotate(f"{samp_ess[i]:.2f}%", (x_pos[i], samp_ess[i]),
                     xytext=(0, 8 if i == 0 else 9), textcoords="offset points",
                     ha="center", fontsize=7.0, color="#b91c1c")

    ax1.set_yscale("log")
    ax1.set_ylim(0.18, 240.0)
    ax1.set_xlim(-0.35, 2.35)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(x_labels)
    ax1.set_ylabel("Normalized Estimator ESS (%)")
    ax1.set_title("(a) Normalized Estimator ESS vs. Dimension", fontsize=8.3, fontweight="bold", pad=6)
    ax1.grid(True, which="major", axis="y")

    # ---- Panel (b): Matched-Budget FOM (<=256 SPICE calls) ----
    ax2.axhline(0.10, color="#0f172a", ls="--", lw=1.0, zorder=2)
    ax2.fill_between([-0.4, 2.4], 0.012, 0.10, color=c_dorax, alpha=0.07, zorder=1)
    ax2.text(-0.28, 0.088, "Target FOM = 0.10", ha="left", va="top",
             fontsize=6.9, color="#0f766e", fontweight="bold")

    ax2.errorbar(
        x_pos, dorax_fom, yerr=dorax_fom_sd,
        color=c_dorax, ls="-", lw=2.1, marker="*", ms=8.0, capsize=3.0, capthick=1.1,
        markeredgecolor="white", markeredgewidth=0.4, zorder=5,
    )
    ax2.errorbar(
        x_pos, orac_fom, yerr=orac_fom_sd,
        color=c_orac, ls="--", lw=1.6, marker="s", ms=5.0, capsize=3.0, capthick=1.0,
        zorder=4,
    )
    ax2.errorbar(
        x_pos, samp_fom, yerr=samp_fom_sd,
        color=c_samp, ls="-.", lw=1.6, marker="o", ms=5.0, capsize=3.0, capthick=1.0,
        zorder=4,
    )

    # Direct value labels on Panel (b)
    for i in range(len(cases)):
        ax2.annotate(f"{dorax_fom[i]:.3f}", (x_pos[i], dorax_fom[i]),
                     xytext=(0, -13 if i < 2 else -14), textcoords="offset points",
                     ha="center", fontsize=7.2, fontweight="bold", color="#0f766e")
        ax2.annotate(f"{orac_fom[i]:.3f}", (x_pos[i], orac_fom[i]),
                     xytext=(0, 8), textcoords="offset points",
                     ha="center", fontsize=7.0, color="#1e40af")
        ax2.annotate(f"{samp_fom[i]:.2f}", (x_pos[i], samp_fom[i]),
                     xytext=(0, 8 if i < 2 else -14), textcoords="offset points",
                     ha="center", fontsize=7.0, color="#b91c1c")

    # Collapse annotation for Sample-Centered Full-d IS
    ax2.annotate(
        r"$\hat{P}_f \sim 10^{-220}$ (collapsed)",
        xy=(1.96, samp_fom[2] * 1.07), xytext=(0.98, 1.72),
        fontsize=6.9, color="#b91c1c", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=0.85, connectionstyle="arc3,rad=-0.10"),
    )

    ax2.set_yscale("log")
    ax2.set_ylim(0.014, 2.7)
    ax2.set_xlim(-0.35, 2.35)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(x_labels)
    ax2.set_ylabel(r"Estimator FOM ($N \leq 256$ Calls)")
    ax2.set_title(r"(b) Matched-Budget FOM (Same Axis $a$, $c_0$)", fontsize=8.3, fontweight="bold", pad=6)
    ax2.grid(True, which="major", axis="y")

    # Shared top legend
    fig.legend(
        [h1, h2, h3],
        [
            r"DORAX (1D Axial IS, $w_\perp \equiv 1$)",
            r"Oracle-MPP Full-$d$ IS ($u_c = 0$)",
            r"Sample-Centered Full-$d$ IS ($\|u_c\| \approx \sqrt{d-1}$)",
        ],
        loc="upper center",
        bbox_to_anchor=(0.53, 0.99),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        columnspacing=1.1,
        handlelength=2.0,
        handletextpad=0.4,
    )

    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=300)
    print(f"[ok] wrote {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
