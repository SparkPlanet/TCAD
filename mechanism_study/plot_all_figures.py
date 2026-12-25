"""Self-contained figure & table generator for the HOIST-BCDIS mechanism study.

Reads saved 5-seed analytical probe data from ``./data/`` (zero re-simulation)
and writes all three harmonized 1-to-1 mechanism figures + LaTeX table into
``./figures/``:

  1. ``fig_m1_c1_axial_unbiased.{pdf,png}``    (Contribution 1: side-by-side 3D contrast)
  2. ``fig_m2_c2_topk_calibration.{pdf,png}``  (Contribution 2: 2D Top-K quivers + parallel-line calibration)
  3. ``fig_m3_c3_multimodal_voronoi.{pdf,png}``(Contribution 3: 2x2 light-bg harmonized heatmap)
  4. ``table_mechanism.tex``                   (IEEEtran booktabs summary table)

Run:
    python mechanism_study/plot_all_figures.py
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Dict, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_tcad")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy.special import ndtri

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FIG_DIR = BASE_DIR / "figures"

# Unified modern light-background palette shared across all 3 figures
BLUE = "#1d4ed8"
BLUE_DARK = "#1e3a8a"
TEAL = "#0f9d7a"
TEAL_DARK = "#0b6e56"
AMBER = "#d97706"
AMBER_DARK = "#b45309"
RED = "#c92a2a"
RED_DARK = "#991b1b"
FAIL_BG = "#fce8e8"

UNIFIED_CMAP = LinearSegmentedColormap.from_list(
    "tcad_unified",
    [
        (0.00, "#f4f7fb"),
        (0.18, "#bfdbfe"),
        (0.42, "#3b82f6"),
        (0.64, "#0f9d7a"),
        (0.84, "#f59e0b"),
        (1.00, "#b91c1c"),
    ],
)

BASE_RC = {
    "font.family": "DejaVu Sans",
    "font.size": 8.6,
    "axes.titlesize": 9.4,
    "axes.labelsize": 8.6,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
}


def softplus_np(z: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0.0)


def log_normal_2d(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    return -0.5 * (X ** 2 + Y ** 2) - math.log(2.0 * math.pi)


def build_exact_axes_m1_m2() -> Dict[str, np.ndarray]:
    """Exact ground-truth unit vectors from run_mechanism_5seed.py (d=90)."""
    dim = 90
    a_star = np.zeros(dim); a_star[0:6] = [0.65, -0.50, 0.38, -0.28, 0.22, -0.23]; a_star /= np.linalg.norm(a_star)
    v_nom = np.zeros(dim); v_nom[6:12] = [0.55, 0.50, -0.45, 0.35, -0.25, 0.24]; v_nom /= np.linalg.norm(v_nom)

    a1 = np.zeros(dim); a1[0:6] = [0.65, -0.45, 0.35, -0.32, 0.28, -0.25]; a1 /= np.linalg.norm(a1)
    a2 = -a1.copy()
    a3 = np.zeros(dim); a3[6:12] = [-0.60, 0.50, -0.40, 0.30, -0.25, 0.28]; a3 /= np.linalg.norm(a3)
    a4 = np.zeros(dim); a4[12:18] = [0.55, 0.48, -0.42, -0.36, 0.30, -0.26]; a4 /= np.linalg.norm(a4)
    return dict(a_star=a_star, v_nom=v_nom, a1=a1, a2=a2, a3=a3, a4=a4)


def sample_axial_is_on_slice(
    axes_2d: np.ndarray,
    offsets: np.ndarray,
    fail_fn_2d,
    n_per_mode: int,
    rng: np.random.Generator,
    use_voronoi: bool = True,
    sigma_t: float = 0.90,
) -> Tuple[np.ndarray, np.ndarray]:
    active = []
    for m in range(len(offsets)):
        nrm = float(np.linalg.norm(axes_2d[m]))
        if nrm > 0.25:
            active.append((axes_2d[m] / nrm, float(offsets[m])))
    if not active:
        return np.zeros((0, 2)), np.zeros((0,))

    K = len(active)
    A_mat = np.stack([a for a, _ in active], axis=0)
    all_pts, all_w = [], []
    for idx, (a_vec, c0) in enumerate(active):
        u_vec = np.array([-a_vec[1], a_vec[0]])
        u_s = rng.normal(0.0, 1.0, size=n_per_mode)
        t_s = rng.normal(c0, sigma_t, size=n_per_mode)
        pts = t_s[:, None] * a_vec[None, :] + u_s[:, None] * u_vec[None, :]
        hits = fail_fn_2d(pts[:, 0], pts[:, 1])
        if use_voronoi and K > 1:
            owner = np.argmax(pts @ A_mat.T, axis=1) == idx
            hits = hits & owner
        if np.any(hits):
            th = t_s[hits]
            log_w = -0.5 * th ** 2 + 0.5 * ((th - c0) / sigma_t) ** 2 + math.log(sigma_t)
            w = np.exp(np.clip(log_w, -700, 50)) / n_per_mode
            all_pts.append(pts[hits])
            all_w.append(w)
    if not all_pts:
        return np.zeros((0, 2)), np.zeros((0,))
    return np.concatenate(all_pts, axis=0), np.concatenate(all_w, axis=0)


def smooth_weighted_kde_2d(
    X: np.ndarray,
    Y: np.ndarray,
    pts_2d: np.ndarray,
    weights: np.ndarray,
    bw: float = 0.42,
    floor: float = -24.0,
) -> np.ndarray:
    if len(pts_2d) == 0 or np.sum(weights) <= 0:
        return np.full_like(X, floor)
    dens = np.zeros_like(X, dtype=np.float64)
    inv_2bw2 = -0.5 / (bw ** 2)
    norm_c = 1.0 / (2.0 * math.pi * bw ** 2)
    chunk = 400
    for i in range(0, len(pts_2d), chunk):
        p = pts_2d[i : i + chunk]
        w = weights[i : i + chunk]
        dx = X[:, :, None] - p[None, None, :, 0]
        dy = Y[:, :, None] - p[None, None, :, 1]
        k = np.exp(inv_2bw2 * (dx ** 2 + dy ** 2)) * norm_c
        dens += np.tensordot(k, w, axes=([2], [0]))
    with np.errstate(divide="ignore"):
        log_d = np.where(dens > 1e-16, np.log(dens), floor)
    return np.maximum(log_d, floor)


# ---------------------------------------------------------------------------
# Fig. M1 -> Contribution 1: Side-by-Side 3D Contrast (Isotropic vs 1D Axial)
# ---------------------------------------------------------------------------

def _draw_3d_base(ax, beta: float) -> None:
    tg = np.linspace(-1.5, 5.6, 65)
    ug = np.linspace(-2.6, 3.0, 65)
    T, U = np.meshgrid(tg, ug)
    Z_prior = np.exp(-0.16 * (T ** 2 + U ** 2))
    ax.plot_surface(T, U, Z_prior, cmap="Blues", alpha=0.22, linewidth=0, antialiased=True)

    u_curve = np.linspace(-2.5, 2.8, 100)
    t_curve = beta - 0.18 * (u_curve ** 2 - 1.0)
    z_curve = np.exp(-0.16 * (t_curve ** 2 + u_curve ** 2))
    ax.plot(t_curve, u_curve, np.zeros_like(u_curve), color=RED, lw=2.2, zorder=6)
    ax.plot(t_curve, u_curve, z_curve, color=RED, lw=1.5, ls="--", zorder=6)

    curtain_verts = [
        [
            (t_curve[i], u_curve[i], 0.0),
            (t_curve[i + 1], u_curve[i + 1], 0.0),
            (t_curve[i + 1], u_curve[i + 1], 0.85),
            (t_curve[i], u_curve[i], 0.85),
        ]
        for i in range(len(u_curve) - 1)
    ]
    ax.add_collection3d(Poly3DCollection(curtain_verts, facecolor=RED, alpha=0.12, edgecolor="none"))

    ax.set_xlim(-1.5, 5.6); ax.set_ylim(-2.6, 3.0); ax.set_zlim(0.0, 1.05)
    ax.set_xlabel(r"Axial $t = a^\top x$", labelpad=4)
    ax.set_ylabel(r"Orthogonal $u_\perp$", labelpad=4)
    ax.set_zlabel("Density", labelpad=2)
    ax.set_zticks([])
    ax.view_init(elev=25, azim=-56)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.grid(True, alpha=0.24)


def make_fig_m1() -> None:
    beta = float(-ndtri(5.0e-5))
    rng = np.random.default_rng(42)
    plt.rcParams.update(BASE_RC)
    fig = plt.figure(figsize=(10.0, 4.3), constrained_layout=True)

    # (a) Isotropic IS: Off-Axis Weight Collapse
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.set_facecolor("white")
    _draw_3d_base(ax1, beta)

    uc_iso = 2.05
    tc_iso = beta - 0.18 * (uc_iso ** 2 - 1.0) + 0.15
    phi_c = np.linspace(0, 2 * math.pi, 60)
    for rad in [0.65, 1.25]:
        ax1.plot(tc_iso + rad * np.cos(phi_c), uc_iso + rad * np.sin(phi_c),
                 np.zeros_like(phi_c), color=RED, lw=1.35, ls="--", alpha=0.88, zorder=8)

    ti = np.linspace(tc_iso - 1.35, tc_iso + 1.35, 32)
    ui = np.linspace(uc_iso - 1.35, uc_iso + 1.35, 32)
    TI, UI = np.meshgrid(ti, ui)
    ZI = 0.45 * np.exp(-0.85 * ((TI - tc_iso) ** 2 + (UI - uc_iso) ** 2))
    ax1.plot_surface(TI, UI, ZI, color=RED, alpha=0.34, linewidth=0, antialiased=True)

    iso_pts = rng.normal(loc=[tc_iso, uc_iso], scale=0.65, size=(55, 2))
    ax1.scatter(iso_pts[:, 0], iso_pts[:, 1], np.zeros(len(iso_pts)),
                s=12, color=RED, alpha=0.52, depthshade=False, zorder=9)
    ax1.scatter([tc_iso], [uc_iso], [0.0], s=48, marker="x", color="#7f1d1d", linewidths=2.2, zorder=11)
    ax1.text(tc_iso + 0.1, uc_iso + 0.35, 0.64, r"Off-axis $x_c$" "\n" r"($\|u_c\|\sim\sqrt{d-1}$)",
             color=RED_DARK, fontsize=9.2, fontweight="bold", ha="center")
    ax1.set_title("(a) Isotropic IS: Off-Axis Weight Collapse", fontsize=9.8, fontweight="bold", pad=4)

    # (b) DORAX 1D Axial: Orthogonal Weight == 1
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    ax2.set_facecolor("white")
    _draw_3d_base(ax2, beta)

    u_slices = [-1.8, -0.6, 0.6, 1.8]
    t_line = np.linspace(-1.0, 5.5, 160)
    for uj in u_slices:
        cu = beta - 0.18 * (uj ** 2 - 1.0)
        z_line = np.exp(-0.16 * (t_line ** 2 + uj ** 2))
        ax2.plot(t_line, np.full_like(t_line, uj), z_line, color=BLUE, lw=1.5, alpha=0.88)
        ax2.plot([cu, 5.5], [uj, uj], [0.0, 0.0], color=TEAL, lw=2.0, alpha=0.92)
        t_tail = np.linspace(cu, 5.5, 60)
        z_tail = np.exp(-0.16 * (t_tail ** 2 + uj ** 2))
        verts = [(cu, uj, 0.0)] + [(float(tt), uj, float(zz)) for tt, zz in zip(t_tail, z_tail)] + [(5.5, uj, 0.0)]
        ax2.add_collection3d(Poly3DCollection([verts], facecolor=TEAL, alpha=0.52, edgecolor=TEAL_DARK, lw=0.85))
        ax2.scatter([cu], [uj], [0.0], s=36, color="#38bdf8", edgecolors="#0b3d2e", linewidths=1.0, zorder=10)

    ax2.text(4.75, 0.0, 0.42, r"1D Axial Slices" "\n" r"($w_\perp \equiv 1$)",
             color=TEAL_DARK, fontsize=9.2, fontweight="bold", ha="center")
    ax2.set_title("(b) DORAX (1D Axial): Orthogonal Weight $\\equiv 1$", fontsize=9.8, fontweight="bold", pad=4)

    fig.savefig(FIG_DIR / "fig_m1_c1_axial_unbiased.pdf", dpi=300)
    fig.savefig(FIG_DIR / "fig_m1_c1_axial_unbiased.png", dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig. M2 -> Contribution 2: HOIST Top-K Orientation + Parallel-Line Calibration
# ---------------------------------------------------------------------------

def make_fig_m2() -> None:
    """Clean, axis-free 3-stage vector diagram for Contribution 2 (no chart axes/ticks/legends):
      Stage 1: Nominal-Region Gradient (trapped by nominal drift)
        --[HOIST Top-K]-->
      Stage 2: Top-K Tail Orientation (near failure boundary; residual tilt -> uneven parallel c_j)
        --[Parallel-Line HL-RF]-->
      Stage 3: Physically Calibrated Normal (perpendicular to boundary -> equal c_j, hits MPP)
    """
    from matplotlib.patches import Circle, FancyBboxPatch

    plt.rcParams.update(BASE_RC)
    fig = plt.figure(figsize=(10.6, 3.6), facecolor="white")
    # Single full-canvas axis-free drawing space [0, 10.6] x [0, 3.6]
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 10.6)
    ax.set_ylim(0.0, 3.6)
    ax.set_aspect("equal")
    ax.axis("off")

    rng = np.random.default_rng(7)

    # Three crisp rounded stage panels
    panel_w, panel_h = 2.95, 2.75
    y0 = 0.25
    xs = [0.22, 3.82, 7.42]
    titles = [
        "1. Nominal Gradient",
        "2. HOIST Top-K + Probe",
        "3. HL-RF Calibrated",
    ]
    subtitles = [
        "Trapped by nominal drift",
        "Tail-locked; uneven $c_j$",
        "Aligned normal; equal $c_j$",
    ]

    for idx, (px, title, sub) in enumerate(zip(xs, titles, subtitles)):
        # Soft rounded card background
        card = FancyBboxPatch(
            (px, y0), panel_w, panel_h,
            boxstyle="round,pad=0.04,rounding_size=0.14",
            facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=1.1, zorder=0,
        )
        ax.add_patch(card)
        ax.text(px + panel_w / 2, y0 + panel_h + 0.34, title,
                fontsize=9.6, fontweight="bold", color="#0f172a", ha="center", va="center")
        ax.text(px + panel_w / 2, y0 + panel_h + 0.12, sub,
                fontsize=7.8, color="#475569", ha="center", va="center")

        # Shared geometry inside each card: origin O on left-center, vertical failure wall on right
        ox, oy = px + 0.92, y0 + 1.32
        bx = px + 2.28  # failure boundary x

        # Soft failure region inside card right edge
        fail_rect = FancyBboxPatch(
            (bx, y0 + 0.06), px + panel_w - bx - 0.06, panel_h - 0.12,
            boxstyle="round,pad=0.0,rounding_size=0.08",
            facecolor=FAIL_BG, edgecolor="none", alpha=0.92, zorder=1,
        )
        ax.add_patch(fail_rect)
        ax.plot([bx, bx], [y0 + 0.06, y0 + panel_h - 0.06], color=RED, lw=2.0, zorder=3)
        ax.text(bx + 0.32, y0 + 0.25, "Fail", fontsize=7.6, color=RED_DARK, fontweight="bold", ha="center", zorder=4)

        # Faint Gaussian contour rings around origin
        for rad in [0.45, 0.88]:
            ax.add_patch(Circle((ox, oy), rad, fill=False, edgecolor="#cbd5e1", lw=0.8, ls=":", zorder=2))
        ax.scatter([ox], [oy], s=26, c="#0f172a", zorder=8)

        if idx == 0:
            # Stage 1: Nominal cloud around origin, local gradients pulled UPWARD by drift
            pts = rng.normal(0.0, 0.34, size=(42, 2))
            ax.scatter(ox + pts[:, 0], oy + pts[:, 1], s=13, c="#94a3b8", alpha=0.55, edgecolors="none", zorder=3)
            # 4 small local drift arrows pointing up
            for dx, dy in [(-0.42, -0.15), (-0.15, 0.28), (0.28, -0.25), (0.35, 0.18)]:
                ax.annotate("", xy=(ox + dx + 0.06, oy + dy + 0.34), xytext=(ox + dx, oy + dy),
                            arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.1, alpha=0.65), zorder=5)
            # Thick red misdirected mean gradient (66.6 deg off)
            ax.annotate("", xy=(ox + 0.34, oy + 1.05), xytext=(ox, oy),
                        arrowprops=dict(arrowstyle="-|>", color=RED, lw=2.6), zorder=7)
            ax.text(ox + 0.42, oy + 1.12, r"$66.6^\circ$ off", fontsize=8.0, color=RED_DARK,
                    fontweight="bold", ha="left")

        elif idx == 1:
            # Stage 2: HOIST Top-K pushes candidates right up to the failure boundary -> good initial axis,
            # slight residual tilt (18-30 deg) revealed by uneven parallel-line crossings c_j
            tk_x = rng.normal(bx - 0.26, 0.13, size=34)
            tk_y = rng.normal(oy, 0.52, size=34)
            tk_x = np.clip(tk_x, ox + 0.4, bx - 0.05)
            tk_y = np.clip(tk_y, y0 + 0.25, y0 + panel_h - 0.25)
            ax.scatter(tk_x, tk_y, s=16, c="#60a5fa", alpha=0.72, edgecolors="white", linewidths=0.3, zorder=3)

            th = math.radians(26.0)
            a0 = np.array([math.cos(th), math.sin(th)])
            u0 = np.array([-a0[1], a0[0]])

            # Tilted initial Top-K axis
            ax.annotate("", xy=(ox + 1.05 * a0[0], oy + 1.05 * a0[1]), xytext=(ox, oy),
                        arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.6), zorder=7)
            ax.text(ox + 0.62, oy + 0.56, r"$\hat{a}_0$", fontsize=8.8, color=BLUE, fontweight="bold")

            # Orthogonal baseline + 3 uneven orange parallel probe segments
            u_vals = [-0.52, 0.0, 0.52]
            b_s = np.linspace(-0.68, 0.68, 20)
            ax.plot(ox + b_s * u0[0], oy + b_s * u0[1], color=AMBER, lw=1.0, ls=":", alpha=0.8, zorder=4)
            for uv in u_vals:
                p0x, p0y = ox + uv * u0[0], oy + uv * u0[1]
                tc = (bx - p0x) / a0[0]
                pcx, pcy = p0x + tc * a0[0], p0y + tc * a0[1]
                ax.plot([p0x, pcx], [p0y, pcy], color=AMBER, lw=1.45, ls="--", alpha=0.92, zorder=5)
                ax.scatter([pcx], [pcy], s=32, facecolors="white", edgecolors=AMBER_DARK, linewidths=1.5, zorder=8)

        else:
            # Stage 3: Physically calibrated normal perpendicular to boundary -> equal c_j, hits MPP!
            ax.plot([ox, ox], [oy - 0.78, oy + 0.78], color=TEAL, lw=1.0, ls=":", alpha=0.8, zorder=4)
            for dy in [-0.62, 0.0, 0.62]:
                ax.plot([ox, bx], [oy + dy, oy + dy], color=TEAL, lw=1.65, alpha=0.92, zorder=5)
                ax.scatter([bx], [oy + dy], s=34, facecolors=TEAL, edgecolors="white", linewidths=0.8, zorder=8)

            ax.annotate("", xy=(ox + 1.15, oy), xytext=(ox, oy),
                        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=2.8), zorder=7)
            ax.text(ox + 0.52, oy + 0.22, r"$\hat{a}_{\mathrm{cal}}$", fontsize=8.8, color=TEAL_DARK, fontweight="bold")

            # True MPP star right on the boundary
            ax.scatter([bx], [oy], s=115, marker="*", c="#0f172a", zorder=10)
            ax.text(bx + 0.30, oy, "MPP", fontsize=7.6, color="#0f172a", fontweight="bold", va="center", ha="center")

    # Two crisp stage-transition arrows between cards
    transitions = [
        (xs[0] + panel_w + 0.07, xs[1] - 0.07, "HOIST\nTop-K", BLUE),
        (xs[1] + panel_w + 0.07, xs[2] - 0.07, "HL-RF\nCalib.", TEAL_DARK),
    ]
    for x_start, x_end, lbl, col in transitions:
        ym = y0 + panel_h / 2
        arr = FancyArrowPatch(
            (x_start, ym), (x_end, ym),
            arrowstyle="-|>", mutation_scale=16, color=col, lw=2.2, zorder=9,
        )
        ax.add_patch(arr)
        ax.text((x_start + x_end) / 2, ym + 0.34, lbl, fontsize=7.8, color=col,
                fontweight="bold", ha="center", va="center")

    fig.savefig(FIG_DIR / "fig_m2_c2_topk_calibration.pdf", dpi=300)
    fig.savefig(FIG_DIR / "fig_m2_c2_topk_calibration.png", dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig. M3 -> Contribution 3: 2x2 Harmonized Multi-Modal Heatmap (Case M2 90D)
# ---------------------------------------------------------------------------

def make_fig_m3() -> None:
    lim, vmin, vmax = 7.2, -24.0, -8.5
    g = np.linspace(-lim, lim, 300)
    X, Y = np.meshgrid(g, g)
    log_p = log_normal_2d(X, Y)

    vecs = build_exact_axes_m1_m2()
    rep42 = json.loads((DATA_DIR / "seed_42/mechanism_report.json").read_text(encoding="utf-8"))
    tau_m2 = float(rep42["case_M2_4mode"]["threshold"])
    z_m2_full = np.load(DATA_DIR / "seed_42/M2_4mode_full_closedloop/records.npz")

    def f_m2_c1_fn(x, y):
        g1 = x
        g2 = 0.34 * (-x) + 0.80 * softplus_np(2.2 * (-x - 2.48))
        g3 = 0.32 * y + 0.84 * softplus_np(2.2 * (y - 2.48))
        return np.maximum(np.maximum(g1, g2), g3) - tau_m2

    def f_m2_c2_fn(x, y):
        g3 = 0.32 * x + 0.84 * softplus_np(2.2 * (x - 2.48))
        g4 = 0.30 * y + 0.88 * softplus_np(2.2 * (y - 2.48))
        return np.maximum(g3, g4) - tau_m2

    gt_imgs = [
        np.where(f_m2_c1_fn(X, Y) > 0, log_p, vmin),
        np.where(f_m2_c2_fn(X, Y) > 0, log_p, vmin),
    ]

    m2_c1 = np.stack([z_m2_full["axes"] @ vecs["a1"], z_m2_full["axes"] @ vecs["a3"]], axis=1)
    m2_c2 = np.stack([z_m2_full["axes"] @ vecs["a3"], z_m2_full["axes"] @ vecs["a4"]], axis=1)

    rng = np.random.default_rng(42)
    pts1, w1 = sample_axial_is_on_slice(m2_c1, z_m2_full["offsets"], lambda x, y: f_m2_c1_fn(x, y) > 0, 1600, rng, True)
    pts2, w2 = sample_axial_is_on_slice(m2_c2, z_m2_full["offsets"], lambda x, y: f_m2_c2_fn(x, y) > 0, 1600, rng, True)

    bcdis_imgs = [
        smooth_weighted_kde_2d(X, Y, pts1, w1, bw=0.42, floor=vmin),
        smooth_weighted_kde_2d(X, Y, pts2, w2, bw=0.42, floor=vmin),
    ]

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 8.6,
        "axes.titlesize": 9.2,
        "axes.labelsize": 8.6,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "axes.spines.top": True,
        "axes.spines.right": True,
    })
    fig, axs = plt.subplots(2, 2, figsize=(6.8, 5.9), constrained_layout=True)
    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap_jet = plt.get_cmap("jet")

    col_titles = [
        "(a) Case M2 (90D)\nM1, Opposing M2 & Stealth M3",
        "(b) Case M2 (90D)\nOrthogonal Stealth M3 & M4",
    ]
    sub_titles = [
        [r"Ground-Truth $\log(p\,\mathbf{1}_F)$", r"Ground-Truth $\log(p\,\mathbf{1}_F)$"],
        ["DORAX (Voronoi Split)", "DORAX (4/4 Modes)"],
    ]
    xlabels = [r"$t_1 = \mathbf{a}_1^{*\top}x$", r"$t_3 = \mathbf{a}_3^{*\top}x$"]
    ylabels = [r"$t_3 = \mathbf{a}_3^{*\top}x$", r"$t_4 = \mathbf{a}_4^{*\top}x$"]

    rows = [gt_imgs, bcdis_imgs]
    levels = np.linspace(vmin, vmax, 56)
    for r in range(2):
        for c in range(2):
            ax = axs[r, c]
            z_plot = np.clip(rows[r][c], vmin, vmax)
            im = ax.contourf(X, Y, z_plot, levels=levels, cmap=cmap_jet, norm=norm, antialiased=True)
            im.set_edgecolor("face")
            ax.set_aspect("equal")
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
            ax.set_xticks([-5, 0, 5]); ax.set_yticks([-5, 0, 5])
            if r == 0:
                ax.set_title(f"{col_titles[c]}\n{sub_titles[0][c]}", fontsize=8.5, fontweight="bold", pad=5)
            else:
                ax.set_title(sub_titles[1][c], fontsize=8.5, pad=4)
                ax.set_xlabel(xlabels[c])
            ax.set_ylabel(ylabels[c])

    cbar = fig.colorbar(im, ax=axs, fraction=0.032, pad=0.02, ticks=[-24, -22, -20, -18, -16, -14, -12, -10])
    cbar.set_label(r"Log Failure Probability Density $\log(p(x)\,\mathbf{1}_F(x))$", fontsize=8.5)

    fig.savefig(FIG_DIR / "fig_m3_c3_multimodal_voronoi.pdf", dpi=300)
    fig.savefig(FIG_DIR / "fig_m3_c3_multimodal_voronoi.png", dpi=220)
    paper_fig_dir = BASE_DIR.parent / "TCAD_DORAX" / "figs"
    preview_dir = BASE_DIR.parent / "paper_assets" / "previews"
    if paper_fig_dir.exists():
        fig.savefig(paper_fig_dir / "fig_m3_c3_multimodal_voronoi.pdf", dpi=300)
    if preview_dir.exists():
        fig.savefig(preview_dir / "fig_m3_c3_multimodal_voronoi.png", dpi=220)
    plt.close(fig)


def main() -> None:
    import sys
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    if "--only-m3" in sys.argv:
        make_fig_m3()
        print("[ok] regenerated fig_m3_c3_multimodal_voronoi with original jet heatmap")
        return
    make_fig_m1()
    make_fig_m2()
    make_fig_m3()
    print("[ok] regenerated all 3 harmonized mechanism figures in", FIG_DIR)


if __name__ == "__main__":
    main()
