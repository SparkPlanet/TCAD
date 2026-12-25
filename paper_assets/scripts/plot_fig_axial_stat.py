"""Generate a clean, architectural-isometric 3D-to-1D pure-vector diagram for Stage 4
(fig_m1_c1_axial_unbiased.pdf) in strictly unified AdaTimer low-saturation pastel style:
  - Clean 3D slab baseplate (with crisp thin side thickness) -> orderly, solid 3D look
  - Exactly 3 well-spaced translucent vertical 1D axial slice cards (zero clutter/overlap)
  - Separate smooth rounded pastel-pink off-axis dome on the far low-density flank
  - Symmetrical right panel (b): extracted center 1D slice (analytic tail + 1D MIS probes)
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]
OUT_PDF = ROOT / "TCAD_DORAX/figs/fig_m1_c1_axial_unbiased.pdf"
OUT_PNG = ROOT / "paper_assets/previews/fig_m1_c1_axial_unbiased.png"


def iso(t: np.ndarray | float, u: np.ndarray | float, z: np.ndarray | float = 0.0):
    """Balanced, orderly 3D architectural isometric projection."""
    t = np.asarray(t, dtype=float)
    u = np.asarray(u, dtype=float)
    z = np.asarray(z, dtype=float)
    x2 = 0.86 * t + 0.52 * u
    y2 = -0.22 * t + 0.34 * u + 1.38 * z
    return x2, y2


def main() -> None:
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.3,
        "axes.linewidth": 0.72,
    })

    # Strictly unified AdaTimer low-saturation pastel palette
    c_ink   = "#1f2937"
    c_sub   = "#64748b"
    c_blueL = "#edf4fb"
    c_blue  = "#cfe2f3"
    c_blueD = "#476c9b"
    c_sageL = "#eaf4e6"
    c_sage  = "#d9ead3"
    c_sageM = "#b1d4a8"
    c_sageD = "#2f5d50"
    c_pink  = "#f4cccc"
    c_pinkD = "#8c3b3b"

    fig = plt.figure(figsize=(7.20, 2.72))
    ax1 = fig.add_axes([0.005, 0.04, 0.545, 0.85])
    ax2 = fig.add_axes([0.618, 0.175, 0.362, 0.685])

    # =========================================================================
    # Panel (a): Orderly 3D Architectural Isometric Slab + 3 Translucent Slice Cards
    # =========================================================================
    ax1.axis("off")

    t_min, t_max = -2.1, 4.1
    u_min, u_max = -2.1, 2.5
    slab_h = -0.14  # clean thin 3D slab thickness

    # 1. 3D Slab side walls (gives solid, orderly architectural 3D feel!)
    p_fl = iso(t_min, u_min, 0.0)
    p_fr = iso(t_max, u_min, 0.0)
    p_br = iso(t_max, u_max, 0.0)
    p_bl = iso(t_min, u_max, 0.0)

    p_fl_b = iso(t_min, u_min, slab_h)
    p_fr_b = iso(t_max, u_min, slab_h)
    p_br_b = iso(t_max, u_max, slab_h)

    # Front-left thin slab edge (along t)
    ax1.add_patch(Polygon([p_fl, p_fr, p_fr_b, p_fl_b], closed=True,
                          facecolor="#e2e8f0", edgecolor="#64748b", lw=0.68, zorder=1))
    # Front-right thin slab edge (along u)
    ax1.add_patch(Polygon([p_fr, p_br, p_br_b, p_fr_b], closed=True,
                          facecolor="#cbd5e1", edgecolor="#64748b", lw=0.68, zorder=1))
    # Top face of 3D slab
    ax1.add_patch(Polygon([p_fl, p_fr, p_br, p_bl], closed=True,
                          facecolor="#f9fbfd", edgecolor="#64748b", lw=0.72, zorder=2))

    # 2. Clean concentric Gaussian prior ellipses on the top face
    th = np.linspace(0, 2 * np.pi, 180)
    for r, fc_e, ec_e in [
        (1.85, "#f1f6fc", "#c8dcf0"),
        (1.22, "#e5eff9", "#b0cce8"),
        (0.62, "#d6e6f6", "#95bae0"),
    ]:
        xe, ye = iso(r * np.cos(th), r * np.sin(th), 0.0)
        ax1.add_patch(Polygon(np.column_stack([xe, ye]), closed=True,
                              facecolor=fc_e, edgecolor=ec_e, lw=0.62, zorder=3))

    # 3. Clean curved failure region F on right portion of top face
    u_bnd = np.linspace(u_min, u_max, 140)
    t_bnd = 2.00 + 0.12 * (u_bnd ** 2)
    xb, yb = iso(t_bnd, u_bnd, 0.0)
    fail_poly = np.vstack([np.column_stack([xb, yb]), p_br, p_fr])
    ax1.add_patch(Polygon(fail_poly, closed=True, facecolor=c_pink, edgecolor="none", alpha=0.66, zorder=4))
    ax1.plot(xb, yb, color=c_pinkD, lw=1.25, zorder=5)

    # 4. Crisp 3D off-axis smooth dome on the far back-right flank (well separated from slices!)
    xc_t, xc_u = 2.85, 1.92
    r_q = 0.56
    xq_e, yq_e = iso(xc_t + r_q * np.cos(th), xc_u + r_q * np.sin(th), 0.0)
    ax1.add_patch(Polygon(np.column_stack([xq_e, yq_e]), closed=True,
                          facecolor=c_pink, edgecolor=c_pinkD, lw=0.80, ls=":", alpha=0.58, zorder=6))
    s_d = np.linspace(-0.56, 0.56, 80)
    z_d = 0.40 * np.cos(s_d / 0.56 * np.pi * 0.5) ** 1.4
    xd, yd = iso(xc_t + s_d, np.full_like(s_d, xc_u), z_d)
    xdb, ydb = iso(xc_t + s_d, np.full_like(s_d, xc_u), 0.0)
    ax1.add_patch(Polygon(np.vstack([np.column_stack([xd, yd]), np.column_stack([xdb[::-1], ydb[::-1]])]),
                          closed=True, facecolor=c_pink, edgecolor="none", alpha=0.68, zorder=7))
    ax1.plot(xd, yd, color=c_pinkD, lw=1.05, zorder=8)
    xcx, xcy = iso(xc_t, xc_u, 0.0)
    ax1.scatter([xcx], [xcy], s=18, color=c_pinkD, edgecolor=c_ink, lw=0.45, zorder=9)

    # 5. Exactly 3 Well-Spaced, Orderly Translucent Vertical Slice Cards (back -> center -> front)
    slice_us = [1.05, 0.0, -1.15]
    t_ray = np.linspace(-1.90, 3.92, 160)

    for idx, su in enumerate(slice_us):
        is_mid = (idx == 1)
        amp = 0.94 if is_mid else 0.72
        z_ray = amp * np.exp(-0.5 * (t_ray / 1.38) ** 2)
        tc = 2.00 + 0.12 * (su ** 2)

        x_top, y_top = iso(t_ray, np.full_like(t_ray, su), z_ray)
        x_bot, y_bot = iso(t_ray, np.full_like(t_ray, su), 0.0)
        zord = 11 + idx * 4

        # Clean rectangular glass back-frame subtle vertical side edges
        ax1.plot([x_bot[0], x_top[0]], [y_bot[0], y_top[0]], color="#94a3b8", lw=0.55, zorder=zord + 1)

        # Frosted slice interior
        verts = np.vstack([np.column_stack([x_top, y_top]), np.column_stack([x_bot[::-1], y_bot[::-1]])])
        ax1.add_patch(Polygon(
            verts, closed=True,
            facecolor=c_sageL if is_mid else c_blueL,
            edgecolor="none",
            alpha=0.72 if is_mid else 0.58,
            zorder=zord,
        ))

        # Highlighted failure tail region (t >= tc)
        m_tail = t_ray >= tc
        xt_t, yt_t = x_top[m_tail], y_top[m_tail]
        xb_t, yb_t = x_bot[m_tail], y_bot[m_tail]
        if len(xt_t) > 1:
            verts_t = np.vstack([np.column_stack([xt_t, yt_t]), np.column_stack([xb_t[::-1], yb_t[::-1]])])
            ax1.add_patch(Polygon(
                verts_t, closed=True,
                facecolor=c_sageM if is_mid else c_sage,
                edgecolor="none",
                alpha=0.95 if is_mid else 0.85,
                zorder=zord + 1,
            ))

        # Crisp top curve, bottom baseline, and vertical boundary cut
        ax1.plot(x_top, y_top, color=c_sageD if is_mid else c_blueD,
                 lw=1.40 if is_mid else 0.90, zorder=zord + 2)
        ax1.plot(x_bot, y_bot, color=c_sageD if is_mid else "#64748b",
                 lw=0.95 if is_mid else 0.65, ls="--", zorder=zord + 2)

        zc = amp * np.exp(-0.5 * (tc / 1.38) ** 2)
        xc0, yc0 = iso(tc, su, 0.0)
        xc1, yc1 = iso(tc, su, zc)
        ax1.plot([xc0, xc1], [yc0, yc1], color=c_sageD, lw=1.00 if is_mid else 0.72, zorder=zord + 2)
        if not is_mid:
            ax1.scatter([xc0], [yc0], s=14, color=c_sage, edgecolor=c_sageD, lw=0.65, zorder=zord + 3)

    # Center MPP star
    xmpp, ympp = iso(2.00, 0.0, 0.0)
    ax1.scatter([xmpp], [ympp], marker="*", s=82, color=c_sageD, edgecolor=c_ink, lw=0.50, zorder=26)

    # Clean axis indicators along the slab borders (no clutter!)
    ax1.text(0.55, -1.62, r"Axial $t = \mathbf{a}^\top x$",
             fontsize=7.3, color=c_ink, ha="center", va="top", rotation=-14)
    ax1.text(4.56, -0.58, r"$u_\perp$", fontsize=7.5, color=c_ink, ha="left", va="center")

    # Minimal 3D vertical density arrow at left corner
    p_z0 = iso(t_min, u_min, 0.0)
    p_z1 = iso(t_min, u_min, 0.85)
    ax1.add_patch(FancyArrowPatch(p_z0, p_z1, arrowstyle="-|>,head_length=3.2,head_width=1.9",
                                  color="#475569", lw=0.78, zorder=26))
    ax1.text(p_z1[0] - 0.12, p_z1[1] + 0.02, r"$p(x)$", fontsize=7.4, color=c_ink, ha="right", va="center")

    # ONLY 3 crisp labels (zero overlaps!)
    x_lbl, y_lbl = iso(-0.10, 1.05, 0.88)
    ax1.text(x_lbl, y_lbl + 0.24, r"1D Axial Slices ($w_\perp\!\equiv\!1$)",
             color=c_sageD, fontsize=7.3, fontweight="bold", ha="center", zorder=30)
    x_off, y_off = iso(xc_t, xc_u, 0.50)
    ax1.text(x_off + 0.05, y_off + 0.10, r"Off-axis $x_c$",
             color=c_pinkD, fontsize=7.2, fontweight="bold", ha="center", zorder=30)
    x_fl, y_fl = iso(3.35, -1.78, 0.0)
    ax1.text(x_fl, y_fl - 0.02, r"$F$", color=c_pinkD, fontsize=8.0, fontweight="bold", ha="center", zorder=30)

    ax1.set_xlim(-3.45, 5.15)
    ax1.set_ylim(-2.10, 2.22)
    fig.text(0.28, 0.92, r"(a) 3D Orthogonal 1D Slicing vs. Off-Axis IS",
             ha="center", va="center", fontsize=8.3, fontweight="bold", color=c_ink)

    # =========================================================================
    # Panel (b): Extracted Single 1D Slice (Analytic Tail + 1D MIS Residual)
    # =========================================================================
    t = np.linspace(0.2, 5.8, 400)
    phi = np.exp(-0.5 * ((t - 1.15) / 1.25) ** 2) * 0.80

    t_low = 1.65
    c_true = 2.48
    c_tilde = 3.05

    q_local = np.exp(-0.5 * ((t - c_tilde) / 0.48) ** 2) * 0.72
    q_broad = np.exp(-0.5 * ((t - 2.95) / 1.55) ** 2) * 0.26
    q_mis = 0.5 * q_local + 0.5 * q_broad

    ax2.axvspan(0.2, t_low, color="#f4f6f9", alpha=0.92, zorder=0)
    ax2.axvline(t_low, color="#94a3b8", ls=":", lw=0.90, zorder=3)

    mask_tail = t >= c_tilde
    ax2.fill_between(t[mask_tail], 0.0, phi[mask_tail], color=c_sage, alpha=0.95, zorder=2)
    mask_disc = (t >= c_true) & (t <= c_tilde)
    ax2.fill_between(t[mask_disc], 0.0, phi[mask_disc], facecolor=c_pink, edgecolor=c_pinkD,
                     hatch="////", alpha=0.92, lw=0.45, zorder=3)

    ax2.plot(t, phi, color=c_ink, lw=1.30, label=r"$\varphi(t)$", zorder=5)
    ax2.plot(t, q_mis, color=c_blueD, lw=1.15, ls="--", label=r"$q_t(t\mid u)$", zorder=6)

    ax2.axvline(c_true, color=c_pinkD, ls="-", lw=0.90, zorder=5)
    ax2.axvline(c_tilde, color=c_sageD, ls="-", lw=1.10, zorder=5)

    t_p1, t_p2 = 2.77, 3.68
    ax2.scatter([t_p1, t_p2], [0.028, 0.028], s=30, color=[c_pinkD, c_sageD], edgecolor=c_ink, lw=0.55, zorder=9)

    ax2.annotate(r"$t_1$ ($\Delta\mathbf{1}\!=\!+1$)",
                 xy=(t_p1, 0.06), xytext=(1.02, 0.89),
                 arrowprops=dict(arrowstyle="-|>", mutation_scale=7.5, color=c_pinkD, lw=0.75,
                                 connectionstyle="arc3,rad=0.14"),
                 fontsize=6.8, color=c_pinkD, ha="center", zorder=9)

    ax2.annotate(r"$\Phi(-\tilde{c}_m)$",
                 xy=(3.42, 0.14), xytext=(4.62, 0.44),
                 arrowprops=dict(arrowstyle="-|>", mutation_scale=7.5, color=c_sageD, lw=0.75),
                 fontsize=7.4, color=c_sageD, fontweight="bold", ha="center", zorder=9)

    ax2.annotate(r"$t_2$ ($\Delta\mathbf{1}\!=\!0$)",
                 xy=(t_p2, 0.05), xytext=(4.75, 0.18),
                 arrowprops=dict(arrowstyle="-|>", mutation_scale=7.2, color=c_sageD, lw=0.70),
                 fontsize=6.8, color=c_sageD, ha="center", zorder=9)

    ax2.set_xlim(0.35, 5.75)
    ax2.set_ylim(0.0, 1.00)
    ax2.set_xticks([t_low, c_true, c_tilde])
    ax2.set_xticklabels([r"$t_{\mathrm{low}}^{(m)}$", r"$c_{\mathrm{true}}$", r"$\tilde{c}_m(u)$"])
    ax2.set_yticks([])
    ax2.tick_params(direction="in", length=3.0, labelsize=7.5)
    ax2.set_xlabel(r"Extracted 1D slice $u + t\mathbf{a}_m$")
    ax2.set_ylabel("Density")
    fig.text(0.80, 0.92, r"(b) Single-Slice Tail + 1D MIS Residual",
             ha="center", va="center", fontsize=8.3, fontweight="bold", color=c_ink)
    ax2.legend(loc="upper right", frameon=False, fontsize=7.0, handlelength=1.45, handletextpad=0.35)

    # Clean dashed extraction arrow
    fig.patches.append(FancyArrowPatch(
        (0.515, 0.49), (0.568, 0.49),
        transform=fig.transFigure,
        arrowstyle="-|>,head_length=3.8,head_width=2.2",
        color=c_sageD, lw=0.95, ls="--", zorder=20,
    ))

    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"[ok] wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
