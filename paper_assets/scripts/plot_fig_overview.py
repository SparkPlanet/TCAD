"""Generate flagship double-column dual-plane system architecture diagram of
DORAX (Fig. 5) with frosted-acrylic 3D cards (semantic multi-layer stacks for
collections vs. sleek single-layer floating cards for neural modules), recessed
dot-grid illustration wells, and AdaTimer low-saturation pastel palette.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, FancyBboxPatch, FancyArrowPatch, Wedge, Rectangle
from matplotlib.colors import to_rgba, to_rgb

ROOT = Path(__file__).resolve().parents[2]
OUT_PDF = ROOT / "TCAD_DORAX/figs/fig_m0_overview.pdf"
OUT_PNG = ROOT / "paper_assets/previews/fig_m0_overview.png"


def main() -> None:
    plt.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "svg.fonttype": "path",
    })

    INK = "#1f2a3d"
    MUTE = "#66748a"
    BLUE = "#3d5f86"
    RUST = "#96522f"
    GREEN = "#35604f"
    PLUM = "#5d4b7a"
    RED = "#8f3b3b"

    W, H = 2180, 755
    fig = plt.figure(figsize=(7.16, 7.16 * H / W))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    PT = 7.16 * 72 / W  # points per canvas unit

    def rbox(x, y, w, h, r, fc, ec="none", lw=0, z=1, ls="-"):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            fc=fc, ec=ec, lw=lw * PT, zorder=z, ls=ls,
        )
        ax.add_patch(p)
        return p

    def grad(x, y, w, h, r, top, bot, z, n=80, power=1.0):
        clip = rbox(x, y, w, h, r, "none", z=z)
        t = np.array(to_rgb(top))
        b = np.array(to_rgb(bot))
        for k in range(n):
            q = Rectangle(
                (x, y + h * k / n), w, h / n + 0.8,
                fc=t + (b - t) * (k / (n - 1)) ** power,
                ec="none", zorder=z,
            )
            ax.add_patch(q)
            q.set_clip_path(clip)
        return clip

    def mix(c, a):
        return tuple(1 - (1 - np.array(to_rgb(c))) * a)

    def poly(p, fc, ec="none", lw=1.4, z=4):
        ax.add_patch(Polygon(p, closed=True, fc=fc, ec=ec, lw=lw * PT, zorder=z, joinstyle="round"))

    def line(x, y, c=INK, lw=3, z=4, **k):
        ax.plot(x, y, color=c, lw=lw * PT, zorder=z, solid_capstyle="round", **k)

    def disc(x, y, r, fc, ec="none", lw=3, z=5):
        ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=lw * PT, zorder=z))

    def text(x, y, s, size=28, c=INK, ha="center", z=9, w="normal", st="normal"):
        ax.text(x, y, s, fontsize=size * PT, color=c, ha=ha, va="center",
                zorder=z, fontweight=w, fontstyle=st)

    def arrow(a, b, c=INK, rad=0, lw=4, dash=False, z=7, ms=30):
        ax.add_patch(FancyArrowPatch(
            a, b,
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=.55,head_width=.28",
            mutation_scale=ms * PT, color=c, lw=lw * PT,
            ls=(0, (3, 2)) if dash else "-", zorder=z, shrinkA=0, shrinkB=0,
        ))

    def halo(x, y, r, c, a=0.012):
        for i in range(14):
            disc(x, y, r * (1 - i / 16), to_rgba(c, a), z=3)

    def block(x, y, w, h, tint, T, face, top, side, z, edge, lw=1.25):
        u, v = T, T * 0.72
        poly([(x, y), (x + u, y - v), (x + w + u, y - v), (x + w, y)], top, edge, lw, z=z)
        poly([(x + w, y), (x + w + u, y - v), (x + w + u, y + h - v), (x + w, y + h)], side, edge, lw, z=z)
        if face is not None:
            poly([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], face, edge, lw, z=z + 0.01)

    def card(x, y, w, h, tint, z=2, n=3, step=(10, 7.5), T=6.5, r_front=6):
        """Frosted-acrylic 3D card:
        - n > 1 for collection modules (devices, modes, batches) with light rear layers
        - n == 1 for single neural modules (sleek thin floating acrylic slab)
        """
        # Soft focused ground shadow
        sh_w = w + (n - 1) * step[0] * 0.45 + T
        for i in range(7, 0, -1):
            rbox(x + 7 - i * 1.4, y + 11 - i * 1.4, sh_w + i * 2.8, h + i * 2.8,
                 10 + i * 1.4, to_rgba(INK, 0.0085), z=z - 0.1)

        # Light translucent rear acrylic layers (only when n > 1)
        for k in range(n - 1, 0, -1):
            d = k / max(n - 1, 1)
            block(
                x + k * step[0], y - k * step[1], w, h, tint, T,
                mix(tint, 0.07 + 0.06 * d),
                mix(tint, 0.15 + 0.08 * d),
                mix(tint, 0.27 + 0.10 * d),
                z + 0.01 * (n - k), mix(tint, 0.44), lw=1.1,
            )

        # Front acrylic slab: bright translucent top/side bevel + soft vertical face gradient
        block(
            x, y, w, h, tint, T, None,
            mix(tint, 0.18), mix(tint, 0.34),
            z + 0.10, mix(tint, 0.50), lw=1.25,
        )
        grad(x, y, w, h, r_front, "#ffffff", mix(tint, 0.10), z + 0.15, 80, 1.5)
        rbox(x, y, w, h, r_front, "none", mix(tint, 0.52), 1.45, z=z + 0.30)
        # Subtle white specular top & left bevel highlight
        line([x + r_front + 1, x + w - r_front - 1], [y + 2.5, y + 2.5], to_rgba("#ffffff", 0.92), 2.0, z=z + 0.31)
        line([x + 2.5, x + 2.5], [y + r_front + 1, y + h - r_front - 1], to_rgba("#ffffff", 0.92), 2.0, z=z + 0.31)

    def cube(x, yb, w, h, c, T=8, a=1.0, z=4):
        block(x, yb - h, w, h, c, T, mix(c, 0.46 * a), mix(c, 0.22 * a),
              mix(c, 0.72 * a), z, mix(c, 0.78 * a), lw=1.15)

    def well(x, y, w, h, tint, r=16, z=2.6):
        rbox(x, y - 1.8, w, h, r, to_rgba(tint, 0.18), z=z)
        grad(x, y + 1, w, h - 1, r, mix(tint, 0.095), mix(tint, 0.02), z + 0.05, 50)
        rbox(x, y, w, h, r, "none", to_rgba(tint, 0.15), 1.3, z=z + 0.1)
        for gx in np.arange(x + 15, x + w - 8, 18):
            for gy in np.arange(y + 15, y + h - 8, 18):
                disc(gx, gy, 1.25, to_rgba(tint, 0.20), z=z + 0.12)

    # ================= planes =================
    for (y, h, c, ls) in ((24, 404, GREEN, "-"), (492, 248, BLUE, (0, (5, 3)))):
        for i in range(6, 0, -1):
            rbox(416 - i * 1.4, y - i * 1.4 + 7, 1540 + i * 2.8, h + i * 2.8,
                 32 + i * 1.4, to_rgba(c, 0.0065), z=0)
        grad(416, y, 1540, h, 32, mix(c, 0.03), mix(c, 0.085), 0.1, 80)
        rbox(416, y, 1540, h, 32, "none", to_rgba(c, 0.30), 1.8, z=0.2, ls=ls)
        rbox(420, y + 4, 1532, h - 8, 29, "none", to_rgba("#ffffff", 0.90), 1.8, z=0.21)

    text(456, 62, "Physical SPICE plane", 31, GREEN, "left", w="bold")
    text(456, 710, "Neural plane", 31, BLUE, "left", w="bold")
    text(678, 711, "frozen surrogate, no new SPICE", 24.5, MUTE, "left", st="italic")

    for x, y, w, c in ((438, 41, 356, GREEN), (438, 689, 220, BLUE)):
        rbox(x, y + 2.5, w, 42, 21, to_rgba(c, 0.15), z=1)
        grad(x, y, w, 42, 21, "#ffffff", mix(c, 0.12), 1.1, 30)
        rbox(x, y, w, 42, 21, "none", to_rgba(c, 0.32), 1.35, z=1.2)

    # ================= circuit space (collection: m devices -> 3 thin layers) =================
    card(22, 138, 292, 488, BLUE, n=3, step=(8.5, 7), T=6.0)
    well(38, 240, 260, 166, BLUE)
    well(38, 414, 260, 198, BLUE)
    text(168, 178, "Circuit space", 33, w="bold")
    text(168, 217, r"$x\in\mathbb{R}^d$", 30, MUTE)
    halo(168, 326, 104, BLUE, 0.015)
    disc(168, 326, 78, "white", to_rgba(BLUE, 0.50), 2.8, z=4)

    # cross-coupled inverter pair (6T-style core)
    def inv(x0, flip, c):
        s = -1 if flip else 1
        poly([(x0 - 24 * s, -24 + 326), (x0 - 24 * s, 24 + 326), (x0 + 17 * s, 326)],
             to_rgba(c, 0.14), c, 3.2, z=5)
        disc(x0 + 23 * s, 326, 6, "white", c, 2.8, z=5.1)

    line([137, 137, 199, 199], [319, 284, 284, 326], BLUE, 2.8, z=4.5)
    line([199, 199, 137, 137], [333, 368, 368, 326], RED, 2.8, z=4.5)
    inv(168, False, BLUE)
    poly([(193, 344), (193, 386), (156, 365)], to_rgba(RED, 0.14), RED, 3.2, z=5)
    disc(150, 365, 6, "white", RED, 2.8, z=5.1)
    line([137, 137, 150], [326, 365, 365], BLUE, 2.8, z=4.6)
    line([193, 199], [365, 365], RED, 2.8, z=4.6)
    disc(137, 326, 6.5, INK)
    disc(199, 326, 6.5, INK)

    for y, c, l, mu in ((444, BLUE, "1", 0), (502, RED, "2", 6), (580, GREEN, "m", -4)):
        s = np.linspace(-3, 3, 90)
        g = np.exp(-s * s / 2)
        xs = 186 + mu + s * 31
        poly(np.c_[np.r_[xs, xs[::-1]], np.r_[y + 18 - g * 40, np.full(90, y + 18)]], to_rgba(c, 0.19), z=4)
        line(xs, y + 18 - g * 40, c, 3.2)
        line([78, 288], [y + 18, y + 18], to_rgba(c, 0.32), 1.8)
        text(66, y + 4, rf"$x^{{({l})}}$", 26, c)
    for yy in (530, 540, 550):
        disc(66, yy, 2.5, MUTE)
    text(168, 658, r"Prior $\mathcal{D}_0$", 28, MUTE, st="italic")

    # ================= modes & axes (collection: M modes -> 3 thin layers) =================
    card(466, 138, 466, 258, BLUE, n=3, step=(10, 7.5), T=6.5)
    well(480, 154, 224, 226, BLUE)
    text(828, 206, "Modes & axes", 31, BLUE, w="bold")
    text(828, 258, r"$(\mathbf{a}_m,c_m)\rightarrow V_m$", 28.5)
    rbox(740, 300, 176, 46, 23, to_rgba(RUST, 0.11), to_rgba(RUST, 0.48), 1.6, z=4)
    text(828, 324, "SPICE iHL-RF", 23.5, RUST, w="bold")
    cx, cy, R = 592, 267, 98
    halo(cx, cy, 120, BLUE, 0.010)
    pol = lambda d, r: (cx + r * np.cos(np.radians(d)), cy - r * np.sin(np.radians(d)))
    for t0, t1, c in ((-30, 90, BLUE), (90, 210, RUST), (210, 330, GREEN)):
        for i in range(12):
            ax.add_patch(Wedge((cx, cy), R * (1 - i / 13), -t1, -t0,
                               fc=to_rgba(c, 0.026), ec="none", zorder=3.5))
        d = np.linspace(t0 + 4, t1 - 4, 60)
        line(*zip(*[pol(q, R) for q in d]), c=to_rgba(c, 0.82), lw=5.5)
        line(*zip((cx, cy), pol(t0, R + 6)), c="white", lw=7.5, z=4.2)
    for r in (39, 68):
        disc(cx, cy, r, "none", to_rgba(INK, 0.11), 1.5, z=4.3)
    for d, c, l, off in ((30, BLUE, "1", (18, 16)), (150, RUST, "2", (-24, 20)), (270, GREEN, "M", (34, -4))):
        tip = pol(d, 68)
        arrow((cx, cy), tip, c, 0, 6.5, ms=36, z=5)
        text(tip[0] + off[0] * 0.8, tip[1] + off[1] * 0.8, rf"$\mathbf{{a}}_{{{l}}}$", 28, c, w="bold")
    arrow(pol(58, 64), pol(33, 68), RUST, -0.35, 2.4, z=5.5, ms=19)
    line(*zip(pol(58, 20), pol(58, 62)), c=to_rgba(RUST, 0.58), lw=2.8, ls=(0, (3, 2)))
    disc(cx, cy, 8.5, "white", INK, 3.6, z=6)

    # ================= orthogonal 1D slices =================
    text(1312, 118, "Orthogonal 1D slices", 33, GREEN, w="bold")
    for k, (dx, dy, a) in enumerate(((84, -54, 0.42), (42, -27, 0.65), (0, 0, 1.0))):
        q = np.array([(1112, 266), (1464, 266), (1424, 370), (1072, 370)]) + (dx, dy)
        poly(q + (4, 8), to_rgba(INK, 0.045), z=3 + k * 0.3)
        for e0, e1 in ((q[3], q[2]), (q[2], q[1])):
            poly([e0, e1, e1 + (0, 8.5), e0 + (0, 8.5)], mix(GREEN, 0.18 + 0.28 * a),
                 mix(GREEN, 0.52), 1.2, z=3.08 + k * 0.3)
        poly(q, "#f7faf8", to_rgba(GREEN, 0.22 + 0.58 * a), 2.5 if k == 2 else 1.7, z=3.1 + k * 0.3)
        bx = np.linspace(0, 1, 50)
        xb = 1342 + dx - 34 * bx + 26 * np.sin(np.pi * bx) * 0.55
        poly(np.r_[np.c_[xb, 266 + dy + 104 * bx], [(1424 + dx, 370 + dy), (1464 + dx, 266 + dy)]],
             to_rgba(GREEN, 0.11), z=3.15 + k * 0.3)
        line(xb, 266 + dy + 104 * bx, to_rgba(GREEN, 0.48), 2.3, z=3.2 + k * 0.3)
        if k < 2:
            line([1104 + dx, 1424 + dx], [318 + dy, 318 + dy], to_rgba(INK, 0.26), 2.2, z=3.25 + k * 0.3)

    # Clean Gaussian proposal curve bounded strictly inside front slice width
    s = np.linspace(-2.5, 2.7, 180)
    xs = 1242 + s * 52
    ys = 318 - np.exp(-s * s / 2) * 44
    poly(np.c_[np.r_[xs, xs[::-1]], np.r_[ys, np.full(180, 318)]], to_rgba(BLUE, 0.10), z=4)
    line(xs, ys, to_rgba(BLUE, 0.72), 2.4, z=4.1)
    line([1104, 1422], [318, 318], INK, 3.6, z=4.5)
    disc(1186, 318, 11.5, "#f3cfcb", INK, 2.8)
    disc(1358, 318, 11.5, "#b9d8a8", INK, 2.8)
    for x in (1240, 1286):
        poly([(x, 303), (x + 15, 318), (x, 333), (x - 15, 318)], "#fbe3c8", RUST, 2.8, z=5)
    text(1258, 349, r"$\Phi(-\tilde c_m)+\frac{\varphi}{q_t}\Delta_m$", 26.5)
    text(1248, 401, r"4 SPICE / line,  $w_\perp\equiv 1$", 24.5, GREEN)

    # ================= pool + CV (collection: B batches -> 3 thin layers) =================
    card(1670, 146, 224, 240, PLUM, n=3, step=(9.5, 7), T=6.5)
    well(1682, 198, 200, 138, PLUM)
    text(1782, 172, "Pool + CV", 30.5, PLUM, w="bold")
    for i, off in enumerate(np.linspace(-54, 54, 9)):
        u = np.linspace(0, 1, 60)
        e = u * u * (3 - 2 * u)
        line(1694 + 152 * u, 268 + off * (1 - e) + 4 * np.sin(9 * u + i) * (1 - u),
             to_rgba(PLUM, 0.28 if i != 4 else 0.88), 2.3 if i != 4 else 4.2)
    uu = np.linspace(0, 1, 60)
    b = 62 * (1 - uu * uu * (3 - 2 * uu))
    poly(np.r_[np.c_[1694 + 152 * uu, 268 - b], np.c_[1694 + 152 * uu, 268 + b][::-1]],
         to_rgba(PLUM, 0.08), z=3.8)
    disc(1846, 268, 13.5, "#e8e0f1", PLUM, 3.8, z=6)
    text(1782, 358, "martingale", 24.5, MUTE, st="italic")

    # ================= estimate =================
    halo(2066, 266, 108, GREEN, 0.014)
    disc(2070, 273, 73, to_rgba(INK, 0.08), z=4)
    disc(2066, 266, 77, "white", to_rgba(GREEN, 0.45), 2.8, z=4.5)
    for i in range(12):
        disc(2066 - i * 0.9, 266 - i * 0.9, 61 - i * 3.5, to_rgba(GREEN, 0.045), z=5)
    disc(2066, 266, 62, "none", GREEN, 5.5, z=5.5)
    text(2066, 268, r"$\widehat{P}_f$", 56)
    text(2066, 378, "Unbiased", 32, GREEN, w="bold")
    text(2066, 418, "Prop. 1", 26.5, MUTE)

    # ================= neural plane modules (single thin floating acrylic slabs: n=1) =================
    # Surrogate: local encoders -> global context -> fusion
    card(466, 520, 360, 148, BLUE, n=1, T=6.0)
    well(480, 531, 152, 126, BLUE, 14)
    xx = 492
    for n_, h, w, c in ((3, 88, 6, BLUE), (2, 70, 7, BLUE), (1, 44, 13, PLUM), (2, 70, 7, BLUE), (1, 28, 8, GREEN)):
        for k in range(n_):
            cube(xx + k * 8, 638 - (88 - h) / 2, w, h, c, T=8.5, z=4 + (xx + k * 8) * 1e-4)
        xx += (n_ - 1) * 8 + w + 13
    text(730, 569, "Surrogate", 31, BLUE, w="bold")
    text(730, 618, "local–global", 25.5, MUTE, st="italic")

    # Top-K gradients
    card(906, 520, 376, 148, BLUE, n=1, T=6.0)
    well(920, 531, 148, 126, BLUE, 14)
    for i, (h, a) in enumerate(((94, 1), (78, 0.82), (64, 0.62), (34, 0.25), (22, 0.14))):
        cube(934 + i * 24, 642, 14, h, BLUE, T=7.5, a=a * 0.9 + 0.1, z=4 + i * 1e-3)
    line([928, 1054], [588, 588], RED, 2.4, z=5, ls=(0, (3, 2)))
    line([928, 1060], [643, 643], to_rgba(INK, 0.28), 1.8)
    text(1172, 564, r"Top-$K$ gradients", 29.5, BLUE, w="bold")
    text(1172, 616, r"$\nabla_x\hat y(x)$ in $\mathcal{C}_M$", 27.5)

    # Ridge & CV head
    card(1366, 520, 416, 148, PLUM, n=1, T=6.0)
    well(1380, 531, 152, 126, PLUM, 14)
    u = np.linspace(0, 1, 100)
    xs = 1390 + 132 * u
    ys = 630 - 78 / (1 + np.exp(-9 * (u - 0.5)))
    for bw, a in ((25, 0.07), (16, 0.10), (8.5, 0.14)):
        poly(np.r_[np.c_[xs, ys - bw], np.c_[xs, ys + bw][::-1]], to_rgba(PLUM, a), z=4)
    line(xs, ys, PLUM, 4.6, z=4.5)
    for k in (22, 50, 78):
        disc(xs[k], ys[k], 8.5, "white", PLUM, 3.8)
    text(1658, 564, "Ridge & CV head", 29.5, PLUM, w="bold")
    text(1658, 616, r"$t_{\mathrm{pred}}(u)$, LOO CV", 27.5)

    # ================= flow =================
    arrow((338, 306), (458, 254), GREEN, -0.18, 4.2)
    arrow((338, 490), (458, 588), BLUE, 0.18, 4.2)
    arrow((970, 268), (1054, 268), INK, 0, 4.2)
    text(1024, 224, r"$(\mathbf{a}_m,t^{(m)}_{\mathrm{low}})$", 25.5)
    arrow((1580, 268), (1656, 268), GREEN, 0, 4.2)
    arrow((1932, 268), (1980, 268), INK, 0, 4.2)
    arrow((838, 594), (898, 594), BLUE, 0, 3.8)
    arrow((1294, 594), (1358, 594), PLUM, 0, 3.8)

    # Clean dashed conditioning beams docked precisely to card edges
    arrow((1044, 512), (790, 402), BLUE, 0.16, 3.8, True)
    arrow((1514, 512), (1396, 406), PLUM, 0.13, 3.8, True)
    arrow((1706, 512), (1780, 396), PLUM, -0.14, 3.8, True)

    text(828, 444, "axis & complement", 25.5, BLUE, "right", st="italic", w="bold")
    text(828, 472, "proposals", 25.5, BLUE, "right", st="italic", w="bold")
    text(1344, 458, r"probe centers $t_{\mathrm{pred}}$", 25.5, PLUM, "right", st="italic", w="bold")
    text(1782, 444, "LOO", 25.5, PLUM, "left", st="italic", w="bold")
    text(1782, 472, "outer CV", 25.5, PLUM, "left", st="italic", w="bold")

    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"[ok] wrote {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
