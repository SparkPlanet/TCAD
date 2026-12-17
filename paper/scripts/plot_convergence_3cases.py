"""Generate publication-grade 2x3 convergence figure for the 3 cross-domain cases:
    ota5_joint3m (d=15), strongarm30 (d=30), bgr24_band (d=24).

Row 1: Estimated failure probability P_f vs. Total SPICE calls (log-x) + Golden MC +/-10% band.
Row 2: Figure of Merit (FOM) vs. Total SPICE calls (log-x, log-y) + FOM = 0.1 target line.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/xzr/highDim_surrogate/tcad")
RES = ROOT / "results"
OUT_DIR = ROOT / "paper/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CASES = [
    ("ota5_joint3m", r"\texttt{ota5\_joint3m} ($d=15$, 3-mode)", 1.640e-4, 1.5e-5, 2.3e-4),
    ("strongarm30",  r"\texttt{strongarm30} ($d=30$, curved)",    7.825e-4, 2.5e-4, 1.25e-3),
    ("bgr24_band",   r"\texttt{bgr24\_band} ($d=24$, 2-sided)",   2.950e-4, 0.8e-4, 4.6e-4),
]

TRACES = {
    "ota5_joint3m": {
        "MNIS":        RES / "baselines/native/ota5_joint3m/mnis_seed46.rounds.tsv",
        "HSCS":        RES / "baselines/ota_variants/ota5_joint3m/variant/hscs_seed46.rounds.tsv",
        "AIS":         RES / "baselines/native/ota5_joint3m/ais_seed46.rounds.tsv",
        "ACS":         RES / "baselines/ota_variants/ota5_joint3m/variant/acs_seed46.rounds.tsv",
        "OptiMIS":     RES / "baselines/converged/ota5_joint3m/optimis_seed46.rounds.tsv",
        "HOIST-BCDIS": RES / "main_5seed/ota5_joint3m/full_seed46/summary.json",
    },
    "strongarm30": {
        "MNIS":        RES / "baselines/native/strongarm30/mnis_seed46.rounds.tsv",
        "HSCS":        RES / "baselines/native/strongarm30/hscs_seed46.rounds.tsv",
        "AIS":         RES / "baselines/native/strongarm30/ais_seed46.rounds.tsv",
        "ACS":         RES / "baselines/tuned/strongarm30/acs_seed46.rounds.tsv",
        "OptiMIS":     RES / "baselines/optimis_improved/strongarm30/optimis_seed46.rounds.tsv",
        "HOIST-BCDIS": RES / "main_5seed/strongarm30/full_seed46/summary.json",
    },
    "bgr24_band": {
        "MNIS":        RES / "baselines/bgr_tuned/bgr24_band/mnis_seed46.rounds.tsv",
        "HSCS":        RES / "baselines/bgr_tuned/bgr24_band/hscs_seed46.rounds.tsv",
        "AIS":         RES / "baselines/bgr_tuned/bgr24_band/shrink/ais_seed46.rounds.tsv",
        "ACS":         RES / "baselines/bgr_tuned/bgr24_band/shrink/acs_seed46.rounds.tsv",
        "OptiMIS":     RES / "baselines/optimis_improved/bgr24_band/optimis_seed46_conv.rounds.tsv",
        "HOIST-BCDIS": RES / "main_5seed/bgr24_band/full_seed46/summary.json",
    },
}

STYLE = {
    "MNIS":        dict(color="#c92a2a", ls="--", lw=1.25, alpha=0.85, marker="o", ms=3.2, markevery=0.25, zorder=3),
    "HSCS":        dict(color="#d97706", ls="-.", lw=1.30, alpha=0.88, marker="s", ms=3.2, markevery=0.25, zorder=3),
    "AIS":         dict(color="#7c3aed", ls=":",  lw=1.35, alpha=0.85, marker="^", ms=3.5, markevery=0.25, zorder=3),
    "ACS":         dict(color="#475569", ls="--", lw=1.20, alpha=0.82, marker="v", ms=3.2, markevery=0.25, zorder=3),
    "OptiMIS":     dict(color="#1d4ed8", ls="-",  lw=1.35, alpha=0.85, marker="D", ms=3.0, markevery=0.20, zorder=4),
    "HOIST-BCDIS": dict(color="#0f9d7a", ls="-",  lw=2.30, alpha=1.00, marker="*", ms=6.8, markevery=1,    zorder=6),
}


def load_trace(method: str, path: Path):
    if method == "HOIST-BCDIS":
        r = json.loads(path.read_text())
        xs = np.array([b["cum_total_spice"] for b in r["batches"]], dtype=float)
        pfs = np.array([b["pf"] for b in r["batches"]], dtype=float)
        foms = np.array([b["fom"] for b in r["batches"]], dtype=float)
        return xs, pfs, foms
    xs, pfs, foms = [], [], []
    with path.open(newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            sp = float(row["spice_calls"])
            pf = float(row["cumulative_estimate"])
            fm = float(row["fom"])
            if np.isfinite(sp) and np.isfinite(pf) and np.isfinite(fm) and sp > 0 and fm > 0:
                xs.append(sp)
                pfs.append(pf)
                foms.append(fm)
    return np.array(xs), np.array(pfs), np.array(foms)


def main() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.0,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 8.0,
        "axes.linewidth": 0.7,
        "grid.linewidth": 0.45,
        "grid.alpha": 0.35,
    })

    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.15), sharex="col")
    plt.subplots_adjust(left=0.09, right=0.985, top=0.84, bottom=0.11, wspace=0.25, hspace=0.18)

    col_labels_top = ["(a)", "(b)", "(c)"]
    col_labels_bot = ["(d)", "(e)", "(f)"]
    clean_titles = [
        "ota5_joint3m (15D, 3-mode)",
        "strongarm30 (30D, curved)",
        "bgr24_band (24D, 2-sided)",
    ]

    handles_dict = {}
    for col, ((cname, _, mc_pf, ymin, ymax), title) in enumerate(zip(CASES, clean_titles)):
        ax_pf = axes[0, col]
        ax_fm = axes[1, col]

        # Golden MC reference band (+/-10%) in units of 1e-4
        mc_scaled = mc_pf * 1e4
        ax_pf.axhspan(mc_scaled * 0.9, mc_scaled * 1.1, color="#0f172a", alpha=0.09, zorder=1)
        h_mc = ax_pf.axhline(mc_scaled, color="#0f172a", ls="--", lw=1.15, zorder=2, label="Golden MC")
        handles_dict["Golden MC"] = h_mc

        # FOM = 0.1 target line
        ax_fm.axhline(0.1, color="#0f172a", ls="--", lw=1.0, zorder=2)
        ax_fm.fill_between([500, 1.2e5], 0.01, 0.1, color="#0f9d7a", alpha=0.06, zorder=1)

        for method in ["MNIS", "HSCS", "AIS", "ACS", "OptiMIS", "HOIST-BCDIS"]:
            xs, pfs, foms = load_trace(method, TRACES[cname][method])
            st = STYLE[method]
            h, = ax_pf.plot(xs, pfs * 1e4, **st, label=method)
            handles_dict[method] = h
            ax_fm.plot(xs, foms, **st)
            # Highlight final converged point for HOIST-BCDIS
            if method == "HOIST-BCDIS":
                ax_pf.scatter([xs[-1]], [pfs[-1] * 1e4], color="#0f9d7a", s=52, marker="*", zorder=7, edgecolors="white", linewidths=0.4)
                ax_fm.scatter([xs[-1]], [foms[-1]], color="#0f9d7a", s=52, marker="*", zorder=7, edgecolors="white", linewidths=0.4)

        ax_pf.set_title(f"{col_labels_top[col]} {title}", fontsize=8.3, fontweight="bold", pad=5)
        ax_pf.set_xscale("log")
        ax_pf.set_ylim(ymin * 1e4, ymax * 1e4)
        ax_pf.grid(True, which="major")

        ax_fm.set_xscale("log")
        ax_fm.set_yscale("log")
        ax_fm.set_ylim(0.025, 1.15)
        ax_fm.set_xlabel("Total SPICE Calls")
        ax_fm.grid(True, which="major")
        ax_fm.text(0.86, 0.08, f"{col_labels_bot[col]}", transform=ax_fm.transAxes,
                   fontsize=8.2, fontweight="bold", color="#1e293b")
        if col == 2:
            ax_fm.text(0.97, 0.24, "FOM = 0.1", transform=ax_fm.transAxes,
                       ha="right", fontsize=7.2, color="#0f766e", fontweight="bold")

        # Set clean x-limits covering HOIST-BCDIS through OptiMIS
        ax_fm.set_xlim(900, 1.0e5)

    axes[0, 0].set_ylabel(r"Estimated $\hat{P}_f$ ($\times 10^{-4}$)")
    axes[1, 0].set_ylabel("FOM (Rel. Std. Error)")

    order = ["HOIST-BCDIS", "Golden MC", "OptiMIS", "HSCS", "MNIS", "AIS", "ACS"]
    fig.legend(
        [handles_dict[k] for k in order],
        order,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.99),
        ncol=7,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        columnspacing=1.0,
        handlelength=1.8,
        handletextpad=0.4,
    )

    for ext in ["pdf", "png"]:
        out_path = OUT_DIR / f"fig_exp_convergence_3cases.{ext}"
        fig.savefig(out_path, dpi=300 if ext == "png" else None)
    print(f"[ok] wrote {OUT_DIR / 'fig_exp_convergence_3cases.pdf'}")


if __name__ == "__main__":
    main()
