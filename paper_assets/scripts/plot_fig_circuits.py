"""Generate the 2x2 four-benchmark circuit schematic figure (Fig. 6, Sec. IV-A)
in classic IEEE TCAD / JSSC monochrome (black-and-white / grayscale) style.

All four panels show authentic, distinct circuit topologies:
  (a) 6T SRAM read-disturb cell + peripheral array (non-crossing zoom lines)
  (b) 5T differential OTA (PMOS mirror load + NMOS diff pair + tail source)
  (c) 10T StrongARM dynamic latch comparator (clocked tail + diff pair + latch)
  (d) 8T Widlar CMOS voltage reference + two-sided tolerance band inset
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Polygon, Rectangle
from matplotlib.colors import to_rgba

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

    # Classic IEEE TCAD / JSSC crisp monochrome grayscale palette
    K     = "#111827"   # Pure dark ink (wires, transistors, primary text)
    MID   = "#4b5563"   # Secondary labels / dashed zoom lines
    BDR   = "#6b7280"   # Refined card border
    G_DK  = "#374151"   # Highlighted SRAM cell / key markers
    G_MD  = "#d1d5db"   # Medium gray fill (tolerance fail bands, secondary fills)
    G_LT  = "#e5e7eb"   # Light gray fill (array cells, inverter fill)
    G_BG  = "#f3f4f6"   # Subtle off-white fill (peripheral blocks)
    CARD  = "#ffffff"   # Clean white card face

    w_fig, h_fig = 3.50, 3.08
    fig = plt.figure(figsize=(w_fig, h_fig))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, w_fig), ylim=(0, h_fig))
    ax.axis("off")

    def rbox(x, y, w, h, fc=CARD, ec=BDR, r=0.07, lw=0.65, z=1, ls="-"):
        p = FancyBboxPatch(
            (x + r, y + r), max(w - 2 * r, 1e-4), max(h - 2 * r, 1e-4),
            boxstyle=f"round,pad={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z,
        )
        ax.add_patch(p)
        return p

    def panel_card(x, y, w, h, r=0.07, z=1):
        rbox(x + 0.015, y - 0.015, w, h, fc=to_rgba(K, 0.055), ec="none", r=r, lw=0, z=z - 0.2)
        rbox(x, y, w, h, fc=CARD, ec=BDR, r=r, lw=0.72, z=z)

    def L(*pts, c=K, lw=0.82, ls="-", z=3):
        ax.plot(*zip(*pts), c=c, lw=lw, ls=ls, solid_capstyle="round", zorder=z)

    def T(x, y, s, fs=7.2, c=K, ha="center", va="center", z=6, **kw):
        ax.text(x, y, s, fontsize=fs, color=c, ha=ha, va=va, zorder=z, **kw)

    def dot(x, y, c=K, r=0.018, z=6):
        ax.add_patch(Circle((x, y), r, fc=c, ec=c, lw=0.0, zorder=z))

    def probe_dot(x, y, r=0.028, z=6):
        """Crisp double-ring monochrome probe/observable node marker."""
        ax.add_patch(Circle((x, y), r * 1.65, fc="#ffffff", ec=K, lw=0.55, zorder=z - 0.1))
        ax.add_patch(Circle((x, y), r * 0.85, fc=K, ec="none", zorder=z))

    def arrow(a, b, c=K, lw=0.86, ms=6.6, z=5):
        ax.annotate(
            "", xy=b, xytext=a,
            arrowprops=dict(arrowstyle="-|>", color=c, lw=lw,
                            mutation_scale=ms, shrinkA=0, shrinkB=0),
            zorder=z,
        )

    def tri(x, y, s, d=1, fc=G_LT, ec=K, bubble=True, z=4):
        ax.add_patch(Polygon(
            [(x - d * s / 2, y + s / 2),
             (x - d * s / 2, y - s / 2),
             (x + d * s / 2, y)],
            fc=fc, ec=ec, lw=0.82, joinstyle="round", zorder=z,
        ))
        if bubble:
            ax.add_patch(Circle(
                (x + d * (s / 2 + 0.032), y), 0.028,
                fc="white", ec=ec, lw=0.75, zorder=z + 0.2,
            ))

    def mos(cx, cy, k=0.165, p=False, s=1, c=K):
        P = lambda a, b: (cx + a * k * s, cy + b * k)
        L(P(0, 0.62), P(0, 0.32), P(-0.34, 0.32), P(-0.34, -0.32), P(0, -0.32), P(0, -0.62), c=c, lw=0.80)
        L(P(-0.52, 0.32), P(-0.52, -0.32), c=c, lw=1.08)
        if p:
            ax.add_patch(Circle(P(-0.68, 0), 0.135 * k, fc="white", ec=c, lw=0.70, zorder=4.5))
            L(P(-0.82, 0), P(-0.98, 0), c=c, lw=0.80)
        else:
            L(P(-0.52, 0), P(-0.98, 0), c=c, lw=0.80)

    def gnd(cx, cy, c=K):
        for i, w in enumerate((0.062, 0.040, 0.018)):
            L((cx - w, cy - 0.026 * i), (cx + w, cy - 0.026 * i), c=c, lw=0.78)

    def res(cx, y0, y1, c=K):
        a, b = y0 + (y1 - y0) * 0.15, y0 + (y1 - y0) * 0.85
        xs = [cx] + [cx + 0.032 * (-1) ** i for i in range(6)] + [cx]
        L((cx, y0), (cx, a), c=c, lw=0.80)
        L(*zip(xs, np.linspace(a, b, 8)), c=c, lw=0.80)
        L((cx, b), (cx, y1), c=c, lw=0.80)

    W, H = 1.70, 1.32
    pos = [(0.02, 1.73), (1.77, 1.73), (0.02, 0.18), (1.77, 0.18)]
    titles = [
        "(a) sram18 / 243 / 1203",
        "(b) ota5_joint3m",
        "(c) strongarm30",
        "(d) bgr24_band",
    ]
    for (x, y), t in zip(pos, titles):
        panel_card(x, y, W, H, r=0.07, z=1)
        T(x + W / 2, y - 0.092, t, fs=7.8, c=K)

    # =========================================================================
    # (a) SRAM: 6T cell zoom-in + peripheral array
    # =========================================================================
    x, y = pos[0]
    rbox(x + 0.06, y + 0.35, 0.67, 0.63, fc=CARD, ec=K, r=0.045, lw=0.72, z=2)
    cx, cy, k = x + 0.395, y + 0.665, 0.64
    w, h = 0.25 * k, 0.20 * k
    tri(cx - 0.02 * k, cy + h, 0.17 * k, 1, fc=G_LT, ec=K, bubble=True)
    tri(cx + 0.02 * k, cy - h, 0.17 * k, -1, fc=G_LT, ec=K, bubble=True)
    L((cx - w, cy - h), (cx - w, cy + h), (cx - 0.105 * k, cy + h), c=K, lw=0.80)
    L((cx + 0.125 * k, cy + h), (cx + w, cy + h), (cx + w, cy - h), (cx + 0.105 * k, cy - h), c=K, lw=0.80)
    L((cx - 0.125 * k, cy - h), (cx - w, cy - h), c=K, lw=0.80)
    for d in (-1, 1):
        dot(cx + d * w, cy, c=K, r=0.019)
        L((cx + d * w, cy), (cx + d * (w + 0.17 * k), cy), c=K, lw=0.80)
        rbox(cx + d * (w + 0.085 * k) - 0.032, cy - 0.032, 0.064, 0.064,
             fc=G_BG, ec=K, r=0.010, lw=0.68, z=4)
    T(cx, y + 1.08, "6T cell", fs=6.9, c=K, fontweight="bold")
    T(cx, y + 0.20, "Read disturb", fs=6.6, c=K, style="italic")

    def blk(bx, by, bw, bh, s, rot=0):
        rbox(bx, by, bw, bh, fc=G_BG, ec=K, r=0.028, lw=0.65, z=2.5)
        T(bx + bw / 2, by + bh / 2, s, fs=6.1, c=K, rotation=rot)

    blk(x + 0.85, y + 1.03, 0.62, 0.165, "Precharge")
    blk(x + 0.85, y + 0.17, 0.62, 0.165, "Sense amp")
    blk(x + 1.49, y + 0.41, 0.145, 0.54, "Decoder", rot=90)

    gx0, gy0 = x + 0.88, y + 0.415
    for i in range(5):
        for j in range(5):
            is_hi = (i, j) == (1, 2)
            rbox(gx0 + i * 0.112, gy0 + j * 0.108, 0.090, 0.088,
                 fc=G_DK if is_hi else G_LT,
                 ec=K if is_hi else "#9ca3af",
                 r=0.012, lw=0.65 if is_hi else 0.40, z=2.5)
    L((x + 1.43, y + 0.68), (x + 1.49, y + 0.68), c=K, lw=0.75)

    hi_x, hi_y = gx0 + 1 * 0.112, gy0 + 2 * 0.108
    L((x + 0.73, y + 0.98), (hi_x, hi_y + 0.088), c=MID, lw=0.62, ls="--", z=2.8)
    L((x + 0.73, y + 0.35), (hi_x, hi_y), c=MID, lw=0.62, ls="--", z=2.8)

    # =========================================================================
    # (b) 5T Differential OTA
    # =========================================================================
    x, y = pos[1]
    xl, xr, xm = x + 0.52, x + 1.12, x + 0.82
    top_y, yp, yn, yt, gnd_y = y + 1.15, y + 0.95, y + 0.56, y + 0.28, y + 0.12
    k5 = 0.16

    L((xl - 0.12, top_y), (xr + 0.12, top_y), c=K, lw=0.90)
    T(xm - 0.24, y + 1.23, r"$V_{\mathrm{DD}}$", fs=6.4, c=K)
    probe_dot(xm + 0.18, top_y, r=0.024)
    T(xm + 0.48, y + 1.22, r"$I_{\mathrm{DD}}$ (power)", fs=6.0, c=K, fontweight="bold")

    mos(xl, yp, k=k5, p=True, s=-1, c=K)
    mos(xr, yp, k=k5, p=True, s=1, c=K)
    L((xl, yp + 0.62 * k5), (xl, top_y), c=K, lw=0.80)
    L((xr, yp + 0.62 * k5), (xr, top_y), c=K, lw=0.80)
    L((xl + 0.98 * k5, yp), (xr - 0.98 * k5, yp), c=K, lw=0.80)
    y_tie = y + 0.77
    L((xm, yp), (xm, y_tie), (xl, y_tie), c=K, lw=0.78)
    dot(xm, yp, c=K, r=0.016)
    dot(xl, y_tie, c=K, r=0.016)

    mos(xl, yn, k=k5, p=False, s=1, c=K)
    mos(xr, yn, k=k5, p=False, s=-1, c=K)
    L((xl, yp - 0.62 * k5), (xl, yn + 0.62 * k5), c=K, lw=0.80)
    L((xr, yp - 0.62 * k5), (xr, yn + 0.62 * k5), c=K, lw=0.80)

    L((xl - 0.98 * k5, yn), (x + 0.28, yn), c=K, lw=0.80)
    L((xr + 0.98 * k5, yn), (x + 1.38, yn), c=K, lw=0.80)
    T(x + 0.16, yn, r"$V_{\mathrm{in}+}$", fs=6.4, c=K)
    T(x + 1.52, yn, r"$V_{\mathrm{in}-}$", fs=6.4, c=K)

    y_out = y + 0.77
    L((xr, y_out), (x + 1.38, y_out), c=K, lw=0.84)
    dot(xr, y_out, c=K, r=0.016)
    probe_dot(x + 1.38, y_out, r=0.025)
    T(x + 1.52, y_out + 0.09, r"$V_{\mathrm{out}}$", fs=6.5, c=K, fontweight="bold")
    T(x + 1.52, y_out - 0.06, "Gain", fs=5.8, c=MID, style="italic")

    y_tail = y + 0.42
    L((xl, yn - 0.62 * k5), (xl, y_tail), (xr, y_tail), (xr, yn - 0.62 * k5), c=K, lw=0.80)
    dot(xm, y_tail, c=K, r=0.016)
    mos(xm, yt, k=k5, p=False, s=1, c=K)
    L((xm, y_tail), (xm, yt + 0.62 * k5), c=K, lw=0.80)
    L((xm, yt - 0.62 * k5), (xm, gnd_y), c=K, lw=0.80)
    gnd(xm, gnd_y)
    L((xm - 0.98 * k5, yt), (xm - 0.28, yt), c=MID, lw=0.75)
    T(xm - 0.43, yt, r"$V_{\mathrm{bias}}$", fs=6.0, c=MID)

    # =========================================================================
    # (c) StrongARM Dynamic Latch Comparator
    # =========================================================================
    x, y = pos[2]
    cm = x + 0.85
    xl, xr = cm - 0.26, cm + 0.26
    k_sa = 0.145

    rbox(cm - 0.43, y + 0.66, 0.86, 0.48, fc=G_BG, ec=K, r=0.042, lw=0.68, z=2)
    tri(cm, y + 1.00, 0.135, 1, fc=CARD, ec=K, bubble=True, z=4)
    tri(cm, y + 0.78, 0.135, -1, fc=CARD, ec=K, bubble=True, z=4)
    L((xl, y + 0.78), (xl, y + 1.00), (cm - 0.068, y + 1.00), c=K, lw=0.78)
    L((cm + 0.105, y + 1.00), (xr, y + 1.00), (xr, y + 0.78), (cm + 0.068, y + 0.78), c=K, lw=0.78)
    L((cm - 0.105, y + 0.78), (xl, y + 0.78), c=K, lw=0.78)
    T(cm, y + 1.22, "Regenerative latch", fs=6.6, c=K, fontweight="bold")

    probe_dot(xr, y + 1.00, r=0.024)
    L((xr, y + 1.00), (x + 1.38, y + 1.00), c=K, lw=0.82)
    T(x + 1.53, y + 1.00, "OUT+", fs=6.1, c=K, fontweight="bold")

    probe_dot(xl, y + 0.78, r=0.024)
    L((xl, y + 0.78), (x + 0.30, y + 0.78), c=K, lw=0.82)
    T(x + 0.15, y + 0.78, "OUT−", fs=6.1, c=K, fontweight="bold")

    yn_sa = y + 0.48
    mos(xl, yn_sa, k=k_sa, p=False, s=1, c=K)
    mos(xr, yn_sa, k=k_sa, p=False, s=-1, c=K)
    L((xl, y + 0.66), (xl, yn_sa + 0.62 * k_sa), c=K, lw=0.78)
    L((xr, y + 0.66), (xr, yn_sa + 0.62 * k_sa), c=K, lw=0.78)
    L((xl - 0.98 * k_sa, yn_sa), (x + 0.30, yn_sa), c=K, lw=0.78)
    L((xr + 0.98 * k_sa, yn_sa), (x + 1.38, yn_sa), c=K, lw=0.78)
    T(x + 0.16, yn_sa, r"$V_{\mathrm{in}+}$", fs=6.3, c=K)
    T(x + 1.53, yn_sa, r"$V_{\mathrm{in}-}$", fs=6.3, c=K)

    y_tail_sa = y + 0.35
    yt_sa = y + 0.22
    L((xl, yn_sa - 0.62 * k_sa), (xl, y_tail_sa), (xr, y_tail_sa), (xr, yn_sa - 0.62 * k_sa), c=K, lw=0.78)
    dot(cm, y_tail_sa, c=K, r=0.015)
    mos(cm, yt_sa, k=k_sa, p=False, s=1, c=K)
    L((cm, y_tail_sa), (cm, yt_sa + 0.62 * k_sa), c=K, lw=0.78)
    L((cm, yt_sa - 0.62 * k_sa), (cm, y + 0.08), c=K, lw=0.78)
    gnd(cm, y + 0.08)
    arrow((cm - 0.38, yt_sa), (cm - 0.98 * k_sa, yt_sa), c=K, lw=0.85, ms=5.8)
    T(cm - 0.52, yt_sa, "CLK", fs=6.3, c=K, fontweight="bold")

    # =========================================================================
    # (d) 8T Widlar CMOS Voltage Reference + Two-Sided Tolerance Band Inset
    # =========================================================================
    x, y = pos[3]
    k = 0.175
    A, B, C = x + 0.21, x + 0.72, x + 1.13
    top, yp, yn = y + 1.15, y + 0.97, y + 0.52
    L((A, top), (C, top), c=K, lw=0.88)
    T(x + 0.47, y + 1.23, r"$V_{\mathrm{DD}}$", fs=6.5, c=K)
    mos(A, yp, k=k, p=True, s=-1, c=K)
    mos(B, yp, k=k, p=True, s=1, c=K)
    mos(C, yp, k=k, p=True, s=1, c=K)
    mos(A, yn, k=k, p=False, s=-1, c=K)
    mos(B, yn, k=k, p=False, s=1, c=K)
    for cx_b in (A, B, C):
        L((cx_b, yp + 0.62 * k), (cx_b, top), c=K, lw=0.80)
    dot(B, top, c=K, r=0.016)

    g = (A + B) / 2
    bp = y + 0.78
    L((A + 0.98 * k, yp), (B - 0.98 * k, yp), c=K, lw=0.80)
    L((g, yp), (g, bp), (C - 0.98 * k, bp), (C - 0.98 * k, yp), c=K, lw=0.78)
    dot(g, yp, c=K, r=0.016)
    dot(B, bp, c=K, r=0.016)

    bn = y + 0.67
    L((A + 0.98 * k, yn), (B - 0.98 * k, yn), c=K, lw=0.80)
    L((g, yn), (g, bn), (A, bn), c=K, lw=0.78)
    dot(g, yn, c=K, r=0.016)
    dot(A, bn, c=K, r=0.016)

    for cx_b in (A, B):
        L((cx_b, yp - 0.62 * k), (cx_b, yn + 0.62 * k), c=K, lw=0.80)
    L((A, yn - 0.62 * k), (A, y + 0.18), c=K, lw=0.80)
    gnd(A, y + 0.18)
    res(B, y + 0.18, yn - 0.62 * k, c=K)
    gnd(B, y + 0.18)
    T(B + 0.105, y + 0.30, r"$R_S$", fs=6.4, c=K)

    vo = y + 0.73
    L((C, yp - 0.62 * k), (C, vo), c=K, lw=0.80)
    res(C, y + 0.18, vo, c=K)
    gnd(C, y + 0.18)
    T(C - 0.105, y + 0.44, r"$R_L$", fs=6.4, c=K)
    L((C, vo), (x + 1.35, vo), c=K, lw=0.84)
    dot(C, vo, c=K, r=0.016)
    probe_dot(x + 1.35, vo, r=0.025)
    T(x + 1.48, y + 0.85, r"$V_{\mathrm{ref}}$", fs=6.8, c=K, fontweight="bold")

    # Monochrome two-sided tolerance band inset (gray hatched fail regions)
    rbox(x + 1.29, y + 0.21, 0.36, 0.38, fc=CARD, ec=K, r=0.024, lw=0.60, z=2)
    for yy in (0.215, 0.49):
        ax.add_patch(Rectangle(
            (x + 1.298, y + yy), 0.344, 0.095,
            fc=G_MD, ec="none", alpha=0.85, zorder=2.2,
        ))
    for yy in (0.31, 0.49):
        L((x + 1.298, y + yy), (x + 1.642, y + yy), c=K, lw=0.65, ls="--", z=2.5)
    t = np.linspace(0, 1, 60)
    ax.plot(x + 1.305 + 0.33 * t, y + 0.40 + 0.028 * np.sin(9 * t) + 0.011 * np.sin(23 * t),
            c=K, lw=0.90, zorder=3)
    T(x + 1.47, y + 0.125, "Tolerance", fs=6.0, c=K, style="italic")

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, dpi=400)
    fig.savefig(OUT_PNG, dpi=400)
    plt.close(fig)
    print(f"Saved: {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
