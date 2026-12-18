"""Generate a clean, flat academic draw.io diagram (``.drawio`` XML) AND a
matching flat-vector PDF/PNG preview for Contribution 2 (Fig. M2):
  HOIST Top-K Orientation -> Parallel-Line Probing -> HL-RF Physical Calibration.

Zero AI glow, zero glassmorphism, zero chart axes/ticks/legends — pure crisp
IEEE TCAD flat-vector academic illustration that can be directly opened and
edited in draw.io (app.diagrams.net or Draw.io Desktop).

Run:
    python mechanism_study/build_m2_drawio.py
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from xml.sax.saxutils import escape

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_tcad")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, PathPatch
from matplotlib.path import Path as MplPath
import numpy as np

FIG_DIR = Path(__file__).resolve().parent / "figures"

# Unified flat academic TCAD palette
BLUE = "#1d4ed8"
BLUE_SOFT = "#dbeafe"
TEAL = "#0f9d7a"
TEAL_DARK = "#0b6e56"
AMBER = "#d97706"
AMBER_DARK = "#b45309"
RED = "#c92a2a"
RED_DARK = "#991b1b"
FAIL_BG = "#fce8e8"
INK = "#1e293b"
MUTED = "#64748b"


# ---------------------------------------------------------------------------
# 1. Native draw.io (.drawio) XML exporter (editable in app.diagrams.net)
# ---------------------------------------------------------------------------

def build_drawio_xml() -> str:
    """Build clean flat-vector mxGraphModel XML (1040 x 480 canvas)."""
    cells = [
        '<mxCell id="0"/>',
        '<mxCell id="1" parent="0"/>',
    ]
    cid = 10

    def next_id() -> str:
        nonlocal cid
        cid += 1
        return str(cid)

    def add_ellipse(x, y, w, h, fill, stroke, sw=1.2, dashed=False, opacity=100):
        d = "1" if dashed else "0"
        style = (f"ellipse;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};"
                 f"strokeWidth={sw};dashed={d};opacity={opacity};shadow=0;")
        cells.append(
            f'<mxCell id="{next_id()}" value="" style="{style}" vertex="1" parent="1">'
            f'<mxGeometry x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" as="geometry"/>'
            f'</mxCell>'
        )

    def add_text(x, y, w, h, text, color=INK, size=14, bold=True, align="center"):
        fw = "1" if bold else "0"
        style = (f"text;html=1;strokeColor=none;fillColor=none;align={align};"
                 f"verticalAlign=middle;whiteSpace=wrap;rounded=0;fontFamily=Helvetica;"
                 f"fontSize={size};fontStyle={fw};fontColor={color};")
        cells.append(
            f'<mxCell id="{next_id()}" value="{escape(text)}" style="{style}" vertex="1" parent="1">'
            f'<mxGeometry x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" as="geometry"/>'
            f'</mxCell>'
        )

    def add_edge(x1, y1, x2, y2, color, sw=2.0, dashed=False, arrow="block",
                 ctrl=None, curved=False):
        d = "1" if dashed else "0"
        c = "1" if curved else "0"
        style = (f"endArrow={arrow};endFill=1;html=1;strokeColor={color};strokeWidth={sw};"
                 f"dashed={d};curved={c};rounded=0;shadow=0;")
        pts = ""
        if ctrl is not None:
            pt_tags = "".join(f'<mxPoint x="{cx:.1f}" y="{cy:.1f}"/>' for cx, cy in ctrl)
            pts = f'<Array as="points">{pt_tags}</Array>'
        cells.append(
            f'<mxCell id="{next_id()}" value="" style="{style}" edge="1" parent="1">'
            f'<mxGeometry relative="1" as="geometry">'
            f'<mxPoint x="{x1:.1f}" y="{y1:.1f}" as="sourcePoint"/>'
            f'<mxPoint x="{x2:.1f}" y="{y2:.1f}" as="targetPoint"/>'
            f'{pts}</mxGeometry></mxCell>'
        )

    # --- Left: Concentric Gaussian prior circles centered at (210, 260) ---
    ox, oy = 210.0, 260.0
    for rad, op, fill, stroke in [
        (125, 100, "#f8fafc", "#cbd5e1"),
        (82, 100, "#f1f5f9", "#cbd5e1"),
        (40, 100, "#e2e8f0", "#94a3b8"),
    ]:
        add_ellipse(ox - rad, oy - rad, 2 * rad, 2 * rad, fill, stroke, sw=1.1, dashed=(rad == 125), opacity=op)
    # Origin dot
    add_ellipse(ox - 5, oy - 5, 10, 10, INK, INK, sw=1.0)

    # Nominal drift arrow & 2 subtle drift streamlines
    add_edge(ox, oy, ox + 55, oy - 165, RED, sw=2.8, arrow="block")
    add_edge(ox + 35, oy - 20, ox + 120, oy - 125, "#e57373", sw=1.3, arrow="open",
             ctrl=[(ox + 75, oy - 85)], curved=True)
    add_edge(ox + 55, oy + 10, ox + 145, oy - 85, "#e57373", sw=1.3, arrow="open",
             ctrl=[(ox + 98, oy - 50)], curved=True)
    add_text(ox - 20, oy - 196, 130, 26, "Nominal drift", color=RED_DARK, size=14, bold=True)
    add_text(ox - 70, oy + 132, 140, 24, "Prior N(0, I)", color=MUTED, size=12, bold=False)

    # --- Right: Curved Failure Manifold (clean flat arc ribbon) ---
    # Draw smooth curved boundary + soft right fill using a polygon/curve in draw.io
    # Main failure manifold front curve: (700, 65) -> (655, 250) -> (725, 435)
    # Back edge: (895, 405) -> (845, 255) -> (885, 115)
    # In draw.io, a clean curved shape via custom stencil or grouped filled shape:
    add_edge(715, 55, 740, 435, RED, sw=2.6, arrow="none", ctrl=[(648, 245)], curved=True)
    add_edge(900, 105, 920, 405, "#e59999", sw=1.3, arrow="none", ctrl=[(845, 255)], curved=True)
    add_edge(715, 55, 900, 105, "#e59999", sw=1.3, arrow="none")
    add_edge(740, 435, 920, 405, "#e59999", sw=1.3, arrow="none")
    # Subtle iso-lines on manifold
    add_edge(685, 165, 875, 195, "#f1b5b5", sw=1.0, dashed=True, arrow="none")
    add_edge(682, 315, 878, 325, "#f1b5b5", sw=1.0, dashed=True, arrow="none")
    add_edge(798, 78, 822, 420, "#f1b5b5", sw=1.0, dashed=True, arrow="none", ctrl=[(745, 250)], curved=True)
    add_text(792, 115, 110, 46, "Failure\nManifold", color=RED_DARK, size=14, bold=True)

    # --- Center: HOIST Top-K curved guidance arrow + blue anchor cluster ---
    add_edge(ox + 4, oy + 2, 496, 252, BLUE, sw=2.8, arrow="block", ctrl=[(355, 305)], curved=True)
    add_text(300, 298, 130, 26, "Device Top-K", color=BLUE, size=14, bold=True)

    # Cluster of 6 flat blue anchor dots
    for dx, dy in [(-14, -14), (4, -18), (-18, 6), (0, 0), (14, 10), (-4, 18)]:
        add_ellipse(512 + dx - 4.5, 252 + dy - 4.5, 9, 9, BLUE, "#ffffff", sw=1.0)

    # Tilted initial vector a0
    add_edge(518, 248, 622, 186, BLUE, sw=2.8, arrow="block")
    add_text(535, 182, 40, 24, "a0", color=BLUE, size=15, bold=True)

    # --- Upper-Right: Tilted Amber parallel probing rays (uneven lengths) ---
    # Orthogonal baseline perpendicular to a0
    add_edge(536, 232, 578, 298, AMBER, sw=1.4, dashed=False, arrow="none")
    # 3 parallel dashed amber rays hitting the curved manifold at uneven depths
    amber_rays = [
        (542, 240, 686, 152),
        (556, 262, 725, 159),
        (570, 284, 704, 202),
    ]
    for x1, y1, x2, y2 in amber_rays:
        add_edge(x1, y1, x2, y2, AMBER, sw=1.8, dashed=True, arrow="none")
        add_ellipse(x2 - 5.5, y2 - 5.5, 11, 11, "#ffffff", AMBER_DARK, sw=1.8)
    add_text(592, 118, 120, 24, "Uneven c_j", color=AMBER_DARK, size=12, bold=True)

    # --- Curved HL-RF calibration arrow ---
    add_edge(635, 212, 668, 308, INK, sw=2.2, arrow="block", ctrl=[(668, 255)], curved=True)
    add_text(606, 258, 60, 24, "HL-RF", color=INK, size=13, bold=True)

    # --- Lower-Right: Calibrated Teal normal a_cal + 3 equal parallel solid rays ---
    # Orthogonal baseline
    add_edge(548, 336, 572, 392, TEAL, sw=1.4, arrow="none")
    # Calibrated normal arrow a_cal
    add_edge(560, 364, 664, 320, TEAL, sw=2.8, arrow="block")
    add_text(602, 386, 54, 24, "a_cal", color=TEAL_DARK, size=15, bold=True)

    # 3 equal-length solid teal rays hitting around MPP
    teal_rays = [
        (552, 344, 718, 274),
        (560, 364, 726, 294),
        (568, 384, 734, 314),
    ]
    for x1, y1, x2, y2 in teal_rays:
        add_edge(x1, y1, x2, y2, TEAL, sw=1.8, arrow="none")
        add_ellipse(x2 - 5, y2 - 5, 10, 10, TEAL, "#ffffff", sw=1.2)

    # MPP star marker
    cells.append(
        f'<mxCell id="{next_id()}" value="" '
        f'style="shape=mxgraph.basic.star;whiteSpace=wrap;html=1;fillColor={TEAL_DARK};strokeColor=#ffffff;strokeWidth=1;shadow=0;" '
        f'vertex="1" parent="1">'
        f'<mxGeometry x="665" y="305" width="22" height="22" as="geometry"/></mxCell>'
    )
    add_text(682, 348, 54, 24, "MPP", color=INK, size=13, bold=True)
    add_text(740, 312, 95, 24, "Equal c_j", color=TEAL_DARK, size=12, bold=True)

    body = "\n        ".join(cells)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<mxfile host="app.diagrams.net" modified="2026-12-15T00:00:00.000Z" agent="TCAD" version="24.0.0">\n'
        '  <diagram id="fig-m2-c2" name="Contribution 2 Mechanism">\n'
        '    <mxGraphModel dx="1040" dy="480" grid="1" gridSize="10" guides="1" tooltips="1" '
        'connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="1040" pageHeight="480" '
        'background="#ffffff" math="0" shadow="0">\n'
        '      <root>\n'
        f'        {body}\n'
        '      </root>\n'
        '    </mxGraphModel>\n'
        '  </diagram>\n'
        '</mxfile>\n'
    )


# ---------------------------------------------------------------------------
# 2. Matching flat-vector PDF/PNG renderer (exact same clean draw.io aesthetic)
# ---------------------------------------------------------------------------

def render_flat_vector_preview(pdf_path: Path, png_path: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
    })

    fig = plt.figure(figsize=(10.4, 4.6), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    # Use draw.io pixel coordinate system (y inverted -> top-down, then flip)
    ax.set_xlim(0, 1040)
    ax.set_ylim(475, 15)
    ax.set_aspect("equal")
    ax.axis("off")

    # --- 1. Left: Flat concentric prior circles ---
    ox, oy = 210.0, 260.0
    for rad, fill, stroke, ls in [
        (124, "#f8fafc", "#cbd5e1", "--"),
        (82, "#f1f5f9", "#cbd5e1", "-"),
        (40, "#e2e8f0", "#94a3b8", "-"),
    ]:
        ax.add_patch(Circle((ox, oy), rad, facecolor=fill, edgecolor=stroke, lw=1.1, ls=ls, zorder=1))
    ax.scatter([ox], [oy], s=38, c=INK, zorder=10)
    ax.text(ox, oy + 148, r"Nominal prior $\mathcal{N}(0, I)$", fontsize=12.5, color=MUTED, ha="center")

    # Subtle flat drift streamlines + Nominal drift red arrow
    for pts in [
        [(ox + 32, oy - 18), (ox + 78, oy - 82), (ox + 122, oy - 128)],
        [(ox + 52, oy + 12), (ox + 102, oy - 48), (ox + 148, oy - 86)],
    ]:
        p = FancyArrowPatch(pts[0], pts[2], connectionstyle="arc3,rad=-0.22",
                            arrowstyle="-|>", mutation_scale=11, color="#e57373", lw=1.3, zorder=3)
        ax.add_patch(p)
    ax.add_patch(FancyArrowPatch((ox, oy), (ox + 54, oy - 168),
                                 arrowstyle="-|>", mutation_scale=16, color=RED, lw=2.8, zorder=8))
    ax.text(ox + 45, oy - 188, "Nominal drift", fontsize=13.5, color=RED_DARK, fontweight="bold", ha="center")

    # --- 2. Right: Clean flat curved Failure Manifold ---
    # Front curve quadratic Bezier: (715, 55), ctrl (635, 245), (745, 435)
    # Back curve quadratic Bezier:  (905, 100), ctrl (840, 255), (925, 405)
    def qbez(p0, p1, p2, n=60):
        t = np.linspace(0, 1, n)[:, None]
        return (1 - t) ** 2 * np.array(p0) + 2 * (1 - t) * t * np.array(p1) + t ** 2 * np.array(p2)

    front = qbez((715, 55), (632, 245), (745, 435), 80)
    back = qbez((905, 100), (838, 255), (925, 405), 80)

    poly_pts = np.vstack([front, back[::-1]])
    ax.fill(poly_pts[:, 0], poly_pts[:, 1], facecolor=FAIL_BG, edgecolor="none", alpha=0.95, zorder=1)
    # Subtle flat grid lines on the manifold
    for frac in [0.28, 0.52, 0.76]:
        idx = int(frac * (len(front) - 1))
        ax.plot([front[idx, 0], back[idx, 0]], [front[idx, 1], back[idx, 1]],
                color="#f1b5b5", lw=0.95, ls="--", zorder=2)
    mid = 0.5 * front + 0.5 * back
    ax.plot(mid[:, 0], mid[:, 1], color="#f1b5b5", lw=0.95, ls="--", zorder=2)

    # Crisp borders
    ax.plot(front[:, 0], front[:, 1], color=RED, lw=2.5, zorder=4)
    ax.plot(back[:, 0], back[:, 1], color="#dfa0a0", lw=1.2, zorder=3)
    ax.plot([front[0, 0], back[0, 0]], [front[0, 1], back[0, 1]], color="#dfa0a0", lw=1.2, zorder=3)
    ax.plot([front[-1, 0], back[-1, 0]], [front[-1, 1], back[-1, 1]], color="#dfa0a0", lw=1.2, zorder=3)
    ax.text(842, 152, "Failure\nManifold", fontsize=13.8, color=RED_DARK, fontweight="bold", ha="center", va="center", zorder=5)

    # --- 3. Center: Device Top-K curved arrow + flat blue anchor cluster ---
    ax.add_patch(FancyArrowPatch((ox + 6, oy + 2), (496, 252),
                                 connectionstyle="arc3,rad=0.22",
                                 arrowstyle="-|>", mutation_scale=16, color=BLUE, lw=2.8, zorder=7))
    ax.text(365, 322, "Device Top-K", fontsize=13.5, color=BLUE, fontweight="bold", ha="center")

    anchors = np.array([
        [498, 238], [514, 234], [494, 258], [512, 252], [526, 262], [508, 272]
    ], dtype=float)
    ax.scatter(anchors[:, 0], anchors[:, 1], s=42, c=BLUE, edgecolors="white", linewidths=1.0, zorder=9)

    # Tilted initial axis vector a_0
    ax.add_patch(FancyArrowPatch((518, 248), (622, 186),
                                 arrowstyle="-|>", mutation_scale=16, color=BLUE, lw=2.8, zorder=9))
    ax.text(552, 198, r"$\hat{a}_0$", fontsize=14.5, color=BLUE, fontweight="bold", ha="center")

    # --- 4. Upper-right: Parallel Amber dashed rays hitting uneven depths ---
    a0 = np.array([622 - 518, 186 - 248], dtype=float)
    a0 /= np.linalg.norm(a0)
    u0 = np.array([-a0[1], a0[0]])
    b_center = np.array([556.0, 262.0])
    # Orthogonal baseline
    b_p1 = b_center - 32 * u0
    b_p2 = b_center + 34 * u0
    ax.plot([b_p1[0], b_p2[0]], [b_p1[1], b_p2[1]], color=AMBER, lw=1.4, zorder=5)

    # 3 parallel rays with visibly uneven lengths hitting the manifold surface
    for s_off, length in [(-24.0, 170.0), (0.0, 202.0), (24.0, 160.0)]:
        p_start = b_center + s_off * u0
        p_end = p_start + length * a0
        ax.plot([p_start[0], p_end[0]], [p_start[1], p_end[1]],
                color=AMBER, lw=1.8, ls="--", zorder=6)
        ax.scatter([p_end[0]], [p_end[1]], s=54, facecolors="white",
                   edgecolors=AMBER_DARK, linewidths=1.8, zorder=9)
    ax.text(650, 114, r"Uneven $c_j$", fontsize=12.8, color=AMBER_DARK, fontweight="bold", ha="center")

    # --- 5. Curved HL-RF calibration arrow ---
    ax.add_patch(FancyArrowPatch((632, 212), (668, 304),
                                 connectionstyle="arc3,rad=-0.28",
                                 arrowstyle="-|>", mutation_scale=15, color=INK, lw=2.2, zorder=9))
    ax.text(618, 266, "HL-RF", fontsize=13.0, color=INK, fontweight="bold", ha="center")

    # --- 6. Lower-right: Calibrated Teal normal a_cal + 3 equal solid rays ---
    ac = np.array([110.0, -46.0])
    ac /= np.linalg.norm(ac)
    uc = np.array([-ac[1], ac[0]])
    c_base = np.array([562.0, 366.0])

    cb1 = c_base - 32 * uc
    cb2 = c_base + 32 * uc
    ax.plot([cb1[0], cb2[0]], [cb1[1], cb2[1]], color=TEAL, lw=1.4, zorder=5)

    # Crisp small right-angle square symbol at baseline
    sq = 11.0
    p_r1 = c_base + sq * uc
    p_r2 = c_base + sq * uc + sq * ac
    p_r3 = c_base + sq * ac
    ax.plot([p_r1[0], p_r2[0], p_r3[0]], [p_r1[1], p_r2[1], p_r3[1]], color=TEAL_DARK, lw=1.1, zorder=6)

    # Calibrated vector a_cal
    p_mpp = c_base + 124.0 * ac
    ax.add_patch(FancyArrowPatch((c_base[0], c_base[1]), (p_mpp[0] - 8 * ac[0], p_mpp[1] - 8 * ac[1]),
                                 arrowstyle="-|>", mutation_scale=16, color=TEAL, lw=2.9, zorder=9))
    ax.text(632, 404, r"$\hat{a}_{\mathrm{cal}}$", fontsize=14.5, color=TEAL_DARK, fontweight="bold", ha="center")

    # 3 strictly equal-length solid teal rays
    for s_off in [-22.0, 0.0, 22.0]:
        p_start = c_base + s_off * uc
        p_end = p_start + 178.0 * ac
        ax.plot([p_start[0], p_end[0]], [p_start[1], p_end[1]], color=TEAL, lw=1.8, zorder=6)
        ax.scatter([p_end[0]], [p_end[1]], s=46, facecolors=TEAL,
                   edgecolors="white", linewidths=1.0, zorder=9)

    # Crisp MPP star on manifold front boundary
    ax.scatter([p_mpp[0]], [p_mpp[1]], s=155, marker="*", facecolors=TEAL_DARK,
               edgecolors="white", linewidths=0.9, zorder=11)
    ax.text(p_mpp[0] + 46, p_mpp[1] + 48, "MPP", fontsize=13.2, color=INK, fontweight="bold", ha="center")
    ax.text(792, 338, r"Equal $c_j$", fontsize=12.8, color=TEAL_DARK, fontweight="bold", ha="center")

    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=220)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    drawio_path = FIG_DIR / "fig_m2_c2_topk_calibration.drawio"
    drawio_path.write_text(build_drawio_xml(), encoding="utf-8")

    pdf_path = FIG_DIR / "fig_m2_c2_topk_calibration.pdf"
    png_path = FIG_DIR / "fig_m2_c2_topk_calibration.png"
    render_flat_vector_preview(pdf_path, png_path)

    print(f"[ok] wrote {drawio_path}")
    print(f"[ok] wrote {pdf_path}")
    print(f"[ok] wrote {png_path}")


if __name__ == "__main__":
    main()
