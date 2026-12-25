"""Generate ultra-clean, axis-free single-column 3D conceptual Stage 2 figure (Fig. 4):
A smooth floating 3D surrogate margin surface y_hat(x) viewed front-on toward the
rising failure cliff, showing:
  1. Nominal origin gradient nabla y_hat(0) pulled sideways by nominal drift;
  2. Top-K tail gradients nabla_x y_hat climbing the steep rare-tail failure cliff;
  3. Calibrated normal a_cal aligned to the minimum-norm MPP on y_hat(x) = tau.

No 3D bounding box, no axes/ticks/grids, zero clipped corners, exact screen-aligned
vector arrowheads, pure sculptural 3D clarity at single-column width (3.50 x 2.15 in).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap as CM
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d

ROOT = Path(__file__).resolve().parents[2]
OUT_PDF = ROOT / "TCAD_DORAX/figs/fig_m2_c2_topk_calibration.pdf"
OUT_PNG = ROOT / "paper_assets/previews/fig_m2_c2_topk_calibration.png"


def response_surface(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Smooth nonlinear 3D surrogate margin landscape:
    - Gentle sideways ridge near origin (0, 0) along +x2 (nominal drift);
    - Steep curved failure cliff at large x1 crossing threshold z = tau.
    """
    nominal_bump = 0.44 * x2 * np.exp(-0.46 * (x1 ** 2 + x2 ** 2))
    tail_arg = np.maximum(0.0, x1 + 0.45 - 0.13 * (x2 ** 2))
    tail_cliff = 0.088 * (tail_arg ** 2.35)
    return 0.20 + nominal_bump + tail_cliff


def response_grad(x1: float, x2: float, eps: float = 1e-4) -> tuple[float, float]:
    gx1 = (response_surface(x1 + eps, x2) - response_surface(x1 - eps, x2)) / (2 * eps)
    gx2 = (response_surface(x1, x2 + eps) - response_surface(x1, x2 - eps)) / (2 * eps)
    return float(gx1), float(gx2)


def solve_boundary_x1(x2_vals: np.ndarray, tau: float) -> np.ndarray:
    xs = []
    for x2 in x2_vals:
        lo, hi = 0.4, 4.4
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if response_surface(mid, x2) < tau:
                lo = mid
            else:
                hi = mid
        xs.append(0.5 * (lo + hi))
    return np.array(xs)


class Arrow3D(FancyArrowPatch):
    """Crisp 3D vector arrowhead perfectly aligned with the 2D screen projection of a 3D tangent."""
    def __init__(self, p0: tuple[float, float, float], p1: tuple[float, float, float], **kw):
        super().__init__((0, 0), (0, 0), **kw)
        self._verts3d = ([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]])

    def do_3d_projection(self, renderer=None):
        xs3d, ys3d, zs3d = self._verts3d
        xs, ys, zs = proj3d.proj_transform(xs3d, ys3d, zs3d, self.axes.M)
        self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))
        return float(np.min(zs))


def add_3d_tip_arrowhead(
    ax, p_prev: tuple[float, float, float], p_tip: tuple[float, float, float],
    color: str, ms: float = 10.0, zorder: float = 12,
) -> None:
    arr = Arrow3D(
        p_prev, p_tip,
        arrowstyle="-|>", mutation_scale=ms, color=color, lw=0.0,
        shrinkA=0, shrinkB=0, zorder=zorder,
    )
    ax.add_artist(arr)


def main() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    RED  = "#A52424"
    BLUE = "#24549E"
    TEAL = "#127A68"
    INK  = "#1F2937"

    X1L, X1H = -1.15, 3.30
    X2L, X2H = -2.10, 2.10
    TAU = 1.22

    fig = plt.figure(figsize=(3.50, 2.18))
    ax = fig.add_axes([-0.08, -0.10, 1.16, 1.20], projection="3d", computed_zorder=False)
    ax.set(xlim=(X1L, X1H), ylim=(X2L, X2H), zlim=(0.0, 2.55))
    ax.set_box_aspect((1.28, 1.08, 0.78), zoom=1.06)
    ax.view_init(28, -124)
    ax.set_axis_off()

    # 1. Exact boundary-fitted curvilinear smooth 3D surface (zero clipped corners!)
    n_u, n_v = 120, 90
    x2_1d = np.linspace(X2L, X2H, n_u)
    x1_bdry = np.minimum(solve_boundary_x1(x2_1d, TAU), X1H)
    u_frac = np.linspace(0.0, 1.0, n_v)

    X2_s = np.repeat(x2_1d[:, None], n_v, axis=1)
    X1_s = X1L + (x1_bdry[:, None] - X1L) * u_frac[None, :]
    Z_s = response_surface(X1_s, X2_s)

    X2_f = np.repeat(x2_1d[:, None], n_v, axis=1)
    X1_f = x1_bdry[:, None] + (X1H - x1_bdry[:, None]) * u_frac[None, :]
    Z_f = response_surface(X1_f, X2_f)
    z_max = float(np.max(Z_f))

    cmap_safe = CM.from_list("safe", ["#F4F8FC", "#D4E5F5", "#96BBE0"])
    cmap_fail = CM.from_list("fail", ["#F7D7D5", "#E2958D", "#B84343"])

    s1 = ax.plot_surface(
        X1_s, X2_s, Z_s, cmap=cmap_safe, alpha=0.90, linewidth=0, antialiased=True,
        rcount=100, ccount=80, vmin=0.0, vmax=TAU, zorder=2,
    )
    s1.set_rasterized(True)

    s2 = ax.plot_surface(
        X1_f, X2_f, Z_f, cmap=cmap_fail, alpha=0.92, linewidth=0, antialiased=True,
        rcount=100, ccount=80, vmin=TAU, vmax=z_max, zorder=3,
    )
    s2.set_rasterized(True)

    # Clean sculptural outer rim
    for (ex, ey, ez) in [
        (X1_s[:, 0],  X2_s[:, 0],  Z_s[:, 0]),
        (X1_f[:, -1], X2_f[:, -1], Z_f[:, -1]),
        (np.concatenate([X1_s[0], X1_f[0]]), np.concatenate([X2_s[0], X2_f[0]]), np.concatenate([Z_s[0], Z_f[0]])),
        (np.concatenate([X1_s[-1], X1_f[-1]]), np.concatenate([X2_s[-1], X2_f[-1]]), np.concatenate([Z_s[-1], Z_f[-1]])),
    ]:
        ax.plot(ex, ey, ez, color="#94A3B8", lw=0.68, alpha=0.75, zorder=4)

    # Single crisp solid brick-red threshold boundary contour y_hat(x) = tau
    m_b = x1_bdry < X1H - 1e-3
    ax.plot(x1_bdry[m_b], x2_1d[m_b], np.full(m_b.sum(), TAU), color=RED, lw=1.70, zorder=6)

    # 2. Nominal origin dot + ONE crisp dashed brick-red Nominal Drift arrow
    z0 = float(response_surface(0.0, 0.0))
    ax.scatter([0.0], [0.0], [z0 + 0.025], s=26, c=INK, edgecolors="white",
               linewidths=0.6, depthshade=False, zorder=10)

    gx0, gy0 = response_grad(0.0, 0.0)
    gn0 = np.hypot(gx0, gy0)
    ts0 = np.linspace(0.0, 1.0, 30)
    px0 = ts0 * (1.22 * gx0 / gn0)
    py0 = ts0 * (1.22 * gy0 / gn0)
    pz0 = response_surface(px0, py0) + 0.028
    ax.plot(px0[:-2], py0[:-2], pz0[:-2], color=RED, lw=1.80, ls="--", zorder=9)
    add_3d_tip_arrowhead(ax, (px0[-5], py0[-5], pz0[-5]), (px0[-1], py0[-1], pz0[-1]), color=RED, ms=10.0)

    # 3. THREE well-spaced Top-K tail dots + 3 perfectly screen-aligned uphill blue gradient arrows
    topk_pts = [(1.82, -1.22), (1.72, 0.68), (1.98, 1.38)]
    for (xs, ys) in topk_pts:
        zs = float(response_surface(xs, ys)) + 0.032
        ax.scatter([xs], [ys], [zs], s=22, c=BLUE, edgecolors="white",
                   linewidths=0.55, depthshade=False, zorder=11)
        g1, g2 = response_grad(xs, ys)
        gn = np.hypot(g1, g2)
        tt = np.linspace(0.0, 1.0, 26)
        qx = xs + tt * (0.76 * g1 / gn)
        qy = ys + tt * (0.76 * g2 / gn)
        qz = response_surface(qx, qy) + 0.036
        ax.plot(qx[:-2], qy[:-2], qz[:-2], color=BLUE, lw=1.78, zorder=11)
        add_3d_tip_arrowhead(ax, (qx[-5], qy[-5], qz[-5]), (qx[-1], qy[-1], qz[-1]), color=BLUE, ms=10.0)

    # 4. Calibrated MPP normal curve along x2 = 0 straight into the green MPP star
    x1_mpp = float(solve_boundary_x1(np.array([0.0]), TAU)[0])
    tt_m = np.linspace(0.08, x1_mpp - 0.04, 40)
    zz_m = response_surface(tt_m, np.zeros_like(tt_m)) + 0.030
    ax.plot(tt_m, np.zeros_like(tt_m), zz_m, color=TEAL, lw=2.00, zorder=10.5)
    ax.scatter([x1_mpp], [0.0], [TAU + 0.032], marker="*", s=98, c=TEAL,
               edgecolors="white", linewidths=0.55, depthshade=False, zorder=13)

    # 5. Minimal, zero-overlap labels strictly in open space
    ax.text(-0.55, -0.62, z0 + 0.04, "Nominal\norigin", color=INK,
            ha="center", va="center", fontsize=6.9, zorder=20)

    ax.text(-0.62, 1.48, 0.96, "Nominal drift\n" + r"$\nabla\hat{y}(0)$",
            color=RED, ha="center", va="center", fontsize=7.0, fontweight="bold", zorder=20)

    ax.text(1.75, 1.55, 2.22, r"Top-$K$ tail $\nabla_x\hat{y}$",
            color=BLUE, ha="center", va="center", fontsize=7.3, fontweight="bold", zorder=20)

    ax.text(1.02, -0.74, 0.42, r"$\hat{\mathbf{a}}_{\mathrm{cal}}$ (iHL-RF)",
            color=TEAL, ha="center", va="center", fontsize=7.0, fontweight="bold", zorder=20)

    ax.text(x1_mpp + 0.50, -0.10, TAU + 0.40, "MPP",
            color=TEAL, ha="center", va="center", fontsize=7.3, fontweight="bold", zorder=20)

    ax.text(3.05, -1.85, TAU + 0.14, r"$\hat{y}(x)=\tau$",
            color=RED, ha="center", va="center", fontsize=7.1, fontweight="bold", zorder=20)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, dpi=600)
    fig.savefig(OUT_PNG, dpi=350)
    plt.close(fig)
    print(f"Saved: {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
