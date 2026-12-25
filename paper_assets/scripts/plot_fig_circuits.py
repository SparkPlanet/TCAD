"""Generate the 2x2 four-benchmark circuit schematic figure (IV-A) in the clean
vector schematic-and-abstraction style of user reference fig_circuits_v4,
harmonized to the unified IEEE TCAD AdaTimer low-saturation pastel palette.

Outputs:
  - tcad/TCAD_DORAX/figs/fig_exp_circuits.pdf
  - tcad/TCAD_DORAX/figs/fig_exp_circuits.png
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Polygon, Rectangle

ROOT = Path(__file__).resolve().parents[2]
OUT_PDF = ROOT / "TCAD_DORAX/figs/fig_exp_circuits.pdf"
OUT_PNG = ROOT / "paper_assets/previews/fig_exp_circuits.png"


def main() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    # Unified AdaTimer low-saturation pastel palette
    K      = "#1f2937"   # Charcoal ink / wires
    SUB    = "#475569"   # Subtle slate
    CARD   = "#f8fafc"   # Crisp light card background
    CARD_E = "#94a3b8"   # Muted card border
    BLUE   = "#b8d3ec"   # Pastel steel-blue fill (gates / OTA / inverters)
    BLUE_D = "#476c9b"   # Slate blue accent (CLK, waveform)
    SAND   = "#fcebd8"   # Warm cream/sand blocks (Precharge / Decoder / SA)
    OCHRE  = "#dca060"   # Muted ochre highlight cell in SRAM array
    LAV    = "#cfc2e8"   # Pastel lavender SRAM array cells
    GRN_D  = "#2f5d50"   # Forest green accent (Static power)
    RED_D  = "#8c3b3b"   # Muted brick red accent (failure observables)
    PINK   = "#f4cccc"   # Pastel rose fail-band fill

    w_fig, h_fig = 3.50, 3.08
    fig = plt.figure(figsize=(w_fig, h_fig))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, w_fig), ylim=(0, h_fig))
    ax.axis("off")

    def rbox(x, y, w, h, fc=CARD, ec=CARD_E, r=0.08, lw=0.72, z=1):
        ax.add_patch(FancyBboxPatch(
            (x + r, y + r), w - 2 * r, h - 2 * r,
            boxstyle=f"round,pad={r}", fc=fc, ec=ec, lw=lw, zorder=z,
        ))

    def L(*pts, c=K, lw=0.88, ls="-", z=2):
        ax.plot(*zip(*pts), c=c, lw=lw, ls=ls, solid_capstyle="round", zorder=z)

    def T(x, y, s, fs=7.4, c=K, ha="center", va="center", z=5, **kw):
        ax.text(x, y, s, fontsize=fs, color=c, ha=ha, va=va, zorder=z, **kw)

    def dot(x, y, c=K, r=0.022, z=5):
        ax.add_patch(Circle((x, y), r, fc=c, ec=c, lw=0.0, zorder=z))

    def arrow(a, b, c=K, lw=0.95, ms=7.5, z=4):
        ax.annotate(
            "", xy=b, xytext=a,
            arrowprops=dict(arrowstyle="-|>", color=c, lw=lw,
                            mutation_scale=ms, shrinkA=0, shrinkB=0),
            zorder=z,
        )

    def tri(x, y, s, d=1, fc=BLUE, bubble=True, z=3):
        ax.add_patch(Polygon(
            [(x - d * s / 2, y + s / 2),
             (x - d * s / 2, y - s / 2),
             (x + d * s / 2, y)],
            fc=fc, ec=K, lw=0.88, zorder=z,
        ))
        if bubble:
            ax.add_patch(Circle(
                (x + d * (s / 2 + 0.035), y), 0.032,
                fc="white", ec=K, lw=0.80, zorder=z + 0.2,
            ))

    W, H = 1.72, 1.33
    pos = [(0.02, 1.73), (1.76, 1.73), (0.02, 0.18), (1.76, 0.18)]
    titles = [
        "(a) sram18 / 243 / 1203",
        "(b) ota5_joint3m",
        "(c) strongarm30",
        "(d) bgr24_band",
    ]
    for (x, y), t in zip(pos, titles):
        rbox(x, y, W, H, fc=CARD, ec=CARD_E, r=0.08, lw=0.72, z=1)
        T(x + W / 2, y - 0.09, t, fs=7.9, c=K)

    # =========================================================================
    # (a) SRAM: 6T cell zoom-in + peripheral array
    # =========================================================================
    def draw_sram_cell(cx, cy, k=1.0):
        w, h = 0.25 * k, 0.20 * k
        tri(cx - 0.02 * k, cy + h, 0.17 * k, 1, fc=BLUE, bubble=True)
        tri(cx + 0.02 * k, cy - h, 0.17 * k, -1, fc=BLUE, bubble=True)
        L((cx - w, cy - h), (cx - w, cy + h), (cx - 0.105 * k, cy + h))
        L((cx + 0.13 * k, cy + h), (cx + w, cy + h), (cx + w, cy - h), (cx + 0.105 * k, cy - h))
        L((cx - 0.13 * k, cy - h), (cx - w, cy - h))
        for d in (-1, 1):
            dot(cx + d * w, cy, c=K, r=0.020)
            L((cx + d * w, cy), (cx + d * (w + 0.17 * k), cy))
            ax.add_patch(Rectangle(
                (cx + d * (w + 0.085 * k) - 0.032, cy - 0.032), 0.064, 0.064,
                fc=BLUE, ec=K, lw=0.72, zorder=3.5,
            ))

    def blk(x, y, w, h, s, fc=SAND, rot=0):
        rbox(x, y, w, h, fc=fc, ec=K, r=0.03, lw=0.68, z=2)
        T(x + w / 2, y + h / 2, s, fs=6.4, c=K, rotation=rot)

    def grid(x, y, nx, ny, hi):
        for i in range(nx):
            for j in range(ny):
                ax.add_patch(Rectangle(
                    (x + i * 0.11, y + j * 0.11), 0.09, 0.09,
                    fc=OCHRE if (i, j) == hi else LAV, ec="none", zorder=2,
                ))

    x, y = pos[0]
    rbox(x + 0.06, y + 0.36, 0.70, 0.62, fc="white", ec=K, r=0.05, lw=0.72, z=2)
    draw_sram_cell(x + 0.41, y + 0.67, 0.66)
    T(x + 0.41, y + 1.08, "6T cell", fs=7.0, c=K)
    blk(x + 0.99, y + 1.02, 0.66, 0.17, "Precharge")
    blk(x + 0.84, y + 0.43, 0.14, 0.53, "Decoder", rot=90)
    grid(x + 1.05, y + 0.43, 5, 5, (1, 2))
    L((x + 0.98, y + 0.695), (x + 1.05, y + 0.695))
    blk(x + 0.99, y + 0.19, 0.66, 0.17, "Sense amp")
    for yy, y2 in ((0.98, 0.725), (0.36, 0.65)):
        L((x + 0.76, y + yy), (x + 1.16, y + y2), c=SUB, lw=0.62, ls="--", z=2.5)
    T(x + 0.41, y + 0.21, "Read disturb", fs=6.9, c=RED_D)

    # =========================================================================
    # (b) OTA: 5T differential OTA with Gain & Static power outputs
    # =========================================================================
    x, y = pos[1]
    tri(x + 0.77, y + 0.56, 0.64, 1, fc=BLUE, bubble=False, z=3)
    T(x + 0.67, y + 0.56, "OTA", fs=7.5, c=K, fontweight="bold")
    for dy, sg, lbl in ((0.16, "+", r"$V_{\mathrm{in}+}$"), (-0.16, "−", r"$V_{\mathrm{in}-}$")):
        L((x + 0.33, y + 0.56 + dy), (x + 0.45, y + 0.56 + dy))
        T(x + 0.18, y + 0.56 + dy, lbl, fs=6.9, c=K)
        T(x + 0.51, y + 0.56 + dy, sg, fs=7.2, c=K, fontweight="bold")
    L((x + 1.09, y + 0.56), (x + 1.32, y + 0.56))
    dot(x + 1.32, y + 0.56, c=RED_D, r=0.034)
    T(x + 1.50, y + 0.56, r"$V_{\mathrm{out}}$", fs=6.9, c=K)
    L((x + 0.77, y + 0.72), (x + 0.77, y + 0.92))
    dot(x + 0.77, y + 0.92, c=GRN_D, r=0.034)
    T(x + 0.77, y + 1.06, "Static power", fs=6.9, c=GRN_D)
    T(x + 1.32, y + 0.34, "Gain", fs=6.9, c=RED_D)

    # =========================================================================
    # (c) StrongARM: Dynamic regenerative latch comparator
    # =========================================================================
    x, y = pos[2]
    c = x + 0.84
    rbox(c - 0.42, y + 0.30, 0.84, 0.68, fc="white", ec=K, r=0.05, lw=0.72, z=2)
    tri(c, y + 0.82, 0.15, 1, fc=BLUE, bubble=True, z=3)
    tri(c, y + 0.54, 0.15, -1, fc=BLUE, bubble=True, z=3)
    L((c - 0.23, y + 0.54), (c - 0.23, y + 0.82), (c - 0.075, y + 0.82))
    L((c + 0.12, y + 0.82), (c + 0.23, y + 0.82), (c + 0.23, y + 0.54), (c + 0.075, y + 0.54))
    L((c - 0.12, y + 0.54), (c - 0.23, y + 0.54))
    T(c, y + 0.37, "Latch", fs=6.7, c=K)
    for yy, lbl in ((y + 0.82, r"$V_{\mathrm{in}+}$"), (y + 0.54, r"$V_{\mathrm{in}-}$")):
        arrow((x + 0.31, yy), (c - 0.42, yy), c=K, lw=0.80, ms=6.2)
        T(x + 0.17, yy, lbl, fs=6.9, c=K)
    dot(c + 0.23, y + 0.82, c=RED_D, r=0.030)
    L((c + 0.23, y + 0.82), (x + 1.37, y + 0.82))
    T(x + 1.53, y + 0.82, "OUT+", fs=6.4, c=RED_D)
    dot(c - 0.23, y + 0.54, c=RED_D, r=0.030)
    L((c - 0.23, y + 0.54), (c - 0.23, y + 0.46), (x + 1.37, y + 0.46))
    T(x + 1.53, y + 0.46, "OUT−", fs=6.4, c=RED_D)
    arrow((c, y + 0.17), (c, y + 0.30), c=BLUE_D, lw=0.88, ms=6.2)
    T(c, y + 0.10, "CLK", fs=6.7, c=BLUE_D)
    T(c, y + 1.09, "Regenerative nodes", fs=6.9, c=RED_D)

    # =========================================================================
    # (d) Bandgap / Widlar voltage reference: simplified core + tolerance band
    # =========================================================================
    x, y = pos[3]
    k = 0.18

    def mos(cx, cy, p=False, s=1):
        P = lambda a, b: (cx + a * k * s, cy + b * k)
        L(P(0, 0.6), P(0, 0.32), P(-0.33, 0.32), P(-0.33, -0.32), P(0, -0.32), P(0, -0.6))
        L(P(-0.5, 0.32), P(-0.5, -0.32), lw=1.08)
        if p:
            ax.add_patch(Circle(P(-0.65, 0), 0.13 * k, fc="white", ec=K, lw=0.70, zorder=3.5))
            L(P(-0.78, 0), P(-0.95, 0))
        else:
            L(P(-0.5, 0), P(-0.95, 0))

    def gnd(cx, cy):
        for i, w in enumerate((0.065, 0.042, 0.019)):
            L((cx - w, cy - 0.028 * i), (cx + w, cy - 0.028 * i), lw=0.80)

    def res(cx, y0, y1):
        a, b = y0 + (y1 - y0) * 0.15, y0 + (y1 - y0) * 0.85
        xs = [cx] + [cx + 0.034 * (-1) ** i for i in range(6)] + [cx]
        L((cx, y0), (cx, a))
        L(*zip(xs, np.linspace(a, b, 8)))
        L((cx, b), (cx, y1))

    A, B, C = x + 0.22, x + 0.74, x + 1.16
    top, yp, yn = y + 1.17, y + 0.99, y + 0.53
    L((A, top), (C, top))
    T(x + 0.48, y + 1.25, r"$V_{\mathrm{DD}}$", fs=6.7, c=K)
    mos(A, yp, True, -1)
    mos(B, yp, True, 1)
    mos(C, yp, True, 1)
    mos(A, yn, False, -1)
    mos(B, yn, False, 1)
    for cx in (A, B, C):
        L((cx, yp + 0.6 * k), (cx, top))
    dot(B, top, c=K, r=0.017)

    # PMOS mirror gates tied to branch-B drain (clean T-junction dots only)
    g = (A + B) / 2
    bp = y + 0.80
    L((A + 0.95 * k, yp), (B - 0.95 * k, yp))
    L((g, yp), (g, bp), (C - 0.95 * k, bp), (C - 0.95 * k, yp))
    dot(g, yp, c=K, r=0.017)
    dot(B, bp, c=K, r=0.017)

    # Widlar NMOS pair, diode connection on branch A
    bn = y + 0.68
    L((A + 0.95 * k, yn), (B - 0.95 * k, yn))
    L((g, yn), (g, bn), (A, bn))
    dot(g, yn, c=K, r=0.017)
    dot(A, bn, c=K, r=0.017)

    for cx in (A, B):
        L((cx, yp - 0.6 * k), (cx, yn + 0.6 * k))
    L((A, yn - 0.6 * k), (A, y + 0.19))
    gnd(A, y + 0.19)
    res(B, y + 0.19, yn - 0.6 * k)
    gnd(B, y + 0.19)
    T(B + 0.11, y + 0.31, r"$R_S$", fs=6.6, c=K)

    # Output branch
    vo = y + 0.74
    L((C, yp - 0.6 * k), (C, vo))
    res(C, y + 0.19, vo)
    gnd(C, y + 0.19)
    T(C - 0.11, y + 0.45, r"$R_L$", fs=6.6, c=K)
    L((C, vo), (x + 1.37, vo))
    dot(C, vo, c=K, r=0.017)
    dot(x + 1.37, vo, c=RED_D, r=0.030)
    T(x + 1.48, y + 0.87, r"$V_{\mathrm{ref}}$", fs=6.9, c=RED_D)

    # Two-sided tolerance band inset
    ax.add_patch(Rectangle((x + 1.31, y + 0.22), 0.36, 0.38, fc="white", ec=K, lw=0.55, zorder=2))
    for yy in (0.22, 0.50):
        ax.add_patch(Rectangle((x + 1.31, y + yy), 0.36, 0.10, fc=PINK, ec="none", zorder=2.2))
    for yy in (0.32, 0.50):
        L((x + 1.31, y + yy), (x + 1.67, y + yy), c=RED_D, lw=0.62, ls="--", z=2.5)
    t = np.linspace(0, 1, 60)
    ax.plot(x + 1.32 + 0.34 * t, y + 0.41 + 0.03 * np.sin(9 * t) + 0.012 * np.sin(23 * t),
            c=BLUE_D, lw=0.85, zorder=3)
    T(x + 1.49, y + 0.13, "Tolerance", fs=6.2, c=RED_D)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, dpi=400)
    fig.savefig(OUT_PNG, dpi=400)
    plt.close(fig)
    print(f"Saved: {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
