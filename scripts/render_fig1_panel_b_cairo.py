#!/usr/bin/env python3
"""Render Figure 1 Panel b: Mechanistic Bond-Flow Kernel (ΔB) & Conservation Gate.

Pure vector PyCairo + exact RDKit active-site chemistry, matching the exact
ultra-low-saturation Morandi Nature Machine Intelligence palette of Panel a:
  - Canvas: #FFFFFF pure white (ZERO cards, ZERO borders, ZERO flowchart boxes)
  - Ink:    #24292F charcoal
  - Slate:  #4B6A88 Nordic slate-blue
  - Sage:   #4F7B6E dusty sage (+1 bond formed / verified)
  - Clay:   #B56555 muted terracotta (-1 bond broken / rejected)

Outputs 300-DPI PNG + print-ready vector PDF (compact 4:3 editorial tile).
"""
from __future__ import annotations

import io
import math
import shutil
from pathlib import Path

import cairo
import numpy as np
from PIL import Image
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D

OUT_DIR = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig1_20261209")
OUT_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig1_panel_b_bondflow_kernel_preview.png")

INK        = (0.141, 0.161, 0.184)   # #24292F
MUTED      = (0.431, 0.467, 0.506)   # #6E7781
SLATE      = (0.294, 0.416, 0.533)   # #4B6A88
SLATE_PALE = (0.918, 0.941, 0.961)   # #EAF0F5
SAGE       = (0.310, 0.482, 0.431)   # #4F7B6E
SAGE_PALE  = (0.894, 0.941, 0.922)   # #E4F0EB
CLAY       = (0.710, 0.396, 0.333)   # #B56555
CLAY_PALE  = (0.965, 0.914, 0.902)   # #F6E9E6
MIST       = (0.949, 0.957, 0.969)   # #F2F4F7
GRID_LINE  = (0.835, 0.859, 0.886)   # #D5DBE2


def draw_text(ctx: cairo.Context, text: str, x: float, y: float, size: float,
              color=INK, bold: bool = False, align: str = "center", italic: bool = False):
    slant = cairo.FONT_SLANT_ITALIC if italic else cairo.FONT_SLANT_NORMAL
    weight = cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL
    ctx.select_font_face("DejaVu Sans", slant, weight)
    ctx.set_font_size(size)
    ctx.set_source_rgb(*color)
    ext = ctx.text_extents(text)
    if align == "center":
        tx = x - (ext.width * 0.5 + ext.x_bearing)
    elif align == "right":
        tx = x - (ext.width + ext.x_bearing)
    else:
        tx = x - ext.x_bearing
    ctx.move_to(tx, y + size * 0.35)
    ctx.show_text(text)


def draw_rounded_rect(ctx: cairo.Context, x: float, y: float, w: float, h: float, r: float):
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


def draw_bezier_arrow(ctx: cairo.Context, p0, p1, p2, p3, color=CLAY, lw: float = 4.0, hl: float = 14.0, hw: float = 5.2):
    tx, ty = p3[0] - p2[0], p3[1] - p2[1]
    L = math.hypot(tx, ty) + 1e-8
    ux, uy = tx / L, ty / L
    nx, ny = -uy, ux
    sx, sy = p3[0] - ux * (hl * 0.72), p3[1] - uy * (hl * 0.72)
    ctx.save()
    ctx.set_source_rgb(*color)
    ctx.set_line_width(lw)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.move_to(p0[0], p0[1])
    ctx.curve_to(p1[0], p1[1], p2[0], p2[1], sx, sy)
    ctx.stroke()
    ctx.move_to(p3[0], p3[1])
    ctx.line_to(p3[0] - ux * hl + nx * hw, p3[1] - uy * hl + ny * hw)
    ctx.line_to(sx, sy)
    ctx.line_to(p3[0] - ux * hl - nx * hw, p3[1] - uy * hl - ny * hw)
    ctx.close_path()
    ctx.fill()
    ctx.restore()


def draw_atom_badge(ctx: cairo.Context, x: float, y: float, label: str, fill, stroke, r: float = 16.0):
    ctx.save()
    ctx.new_path()
    ctx.arc(x, y, r, 0, 2 * math.pi)
    ctx.set_source_rgb(*fill)
    ctx.fill_preserve()
    ctx.set_source_rgb(*stroke)
    ctx.set_line_width(2.4)
    ctx.stroke()
    ctx.restore()
    draw_text(ctx, label, x, y, size=18.0, color=stroke, bold=True)


def draw_active_site_graph(ctx: cairo.Context, x0: float, y0: float, w: float, h: float):
    """Left zone: Exact RDKit Monomorine I active-site subgraph with highlighted forming/breaking bonds
    and numbered active atoms (1: I⁻, 2: C_bu, 3: C_ring, 4: N_ring)."""
    cx = x0 + w * 0.5
    draw_text(ctx, "Active-Site Bond Graph", cx, y0 + 18, size=27.0, color=SLATE, bold=True)
    draw_text(ctx, "Retro-SN2 elementary step (2e⁻)", cx, y0 + 50, size=20.0, color=MUTED, bold=False)

    mol = Chem.MolFromSmiles("CCCCC1CC[C@@H]2CCC[C@H](C)N12")
    AllChem.Compute2DCoords(mol)
    mol = rdMolDraw2D.PrepareMolForDrawing(mol, kekulize=True, addChiralHs=False)
    i_bu, i_ring = 3, 4
    i_n = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 7][0]

    conf = mol.GetConformer()
    pts = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y] for i in range(mol.GetNumAtoms())])
    v_bond = pts[i_ring] - pts[i_bu]
    ang = -math.atan2(v_bond[1], v_bond[0])
    ca, sa = math.cos(ang), math.sin(ang)
    c_m = np.mean(pts, axis=0)
    pts = (pts - c_m) @ np.array([[ca, -sa], [sa, ca]]).T + c_m
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, (float(pts[i, 0]), float(pts[i, 1]), 0.0))

    W_m, H_m = 460, 270
    drawer = rdMolDraw2D.MolDraw2DCairo(W_m, H_m)
    opts = drawer.drawOptions()
    opts.useBWAtomPalette()
    opts.fixedBondLength = 42.0
    opts.bondLineWidth = 5.2
    opts.baseFontSize = 1.05
    opts.clearBackground = False
    opts.prepareMolsBeforeDrawing = False
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()

    arr = np.array(Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGBA"))
    white = (arr[:, :, 0] > 246) & (arr[:, :, 1] > 246) & (arr[:, :, 2] > 246)
    arr[white, 3] = 0
    nb = arr[:, :, 3] > 0
    arr[nb, 0] = np.clip(arr[nb, 0] * 0.80 + 30, 0, 255).astype(np.uint8)
    arr[nb, 1] = np.clip(arr[nb, 1] * 0.80 + 36, 0, 255).astype(np.uint8)
    arr[nb, 2] = np.clip(arr[nb, 2] * 0.80 + 42, 0, 255).astype(np.uint8)
    bgra = np.zeros((H_m, W_m, 4), dtype=np.uint8)
    a = arr[:, :, 3].astype(np.float32) / 255.0
    bgra[:, :, 0] = (arr[:, :, 2] * a).astype(np.uint8)
    bgra[:, :, 1] = (arr[:, :, 1] * a).astype(np.uint8)
    bgra[:, :, 2] = (arr[:, :, 0] * a).astype(np.uint8)
    bgra[:, :, 3] = arr[:, :, 3]
    surf_m = cairo.ImageSurface.create_for_data(memoryview(bgra), cairo.FORMAT_ARGB32, W_m, H_m)

    ox = cx - W_m * 0.45
    oy = y0 + 115
    p_bu   = np.array([ox + float(drawer.GetDrawCoords(i_bu).x),   oy + float(drawer.GetDrawCoords(i_bu).y)])
    p_ring = np.array([ox + float(drawer.GetDrawCoords(i_ring).x), oy + float(drawer.GetDrawCoords(i_ring).y)])
    p_n    = np.array([ox + float(drawer.GetDrawCoords(i_n).x),    oy + float(drawer.GetDrawCoords(i_n).y)])
    p_iod  = np.array([p_bu[0] - 88.0, p_bu[1] - 74.0])

    # Soft translucent highlight halos UNDER molecule:
    # 1. Breaking C2-C3 σ-bond (muted terracotta glow)
    ctx.save()
    ctx.set_source_rgba(CLAY[0], CLAY[1], CLAY[2], 0.24)
    ctx.set_line_width(22.0)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.move_to(p_bu[0], p_bu[1])
    ctx.line_to(p_ring[0], p_ring[1])
    ctx.stroke()
    # 2. Forming I1---C2 dashed bond (dusty sage glow + dashed bond)
    ctx.set_source_rgba(SAGE[0], SAGE[1], SAGE[2], 0.18)
    ctx.set_line_width(20.0)
    ctx.move_to(p_iod[0] + 18, p_iod[1] + 14)
    ctx.line_to(p_bu[0] - 6, p_bu[1] - 5)
    ctx.stroke()
    ctx.set_source_rgb(*SAGE)
    ctx.set_line_width(3.8)
    ctx.set_dash([9.0, 7.0])
    ctx.move_to(p_iod[0] + 20, p_iod[1] + 16)
    ctx.line_to(p_bu[0] - 6, p_bu[1] - 5)
    ctx.stroke()
    ctx.restore()

    # Paint crisp RDKit molecule on top of glows
    ctx.set_source_surface(surf_m, ox, oy)
    ctx.paint()

    # Draw I⁻ nucleophile
    draw_text(ctx, "I⁻", p_iod[0], p_iod[1], size=34.0, color=SAGE, bold=True)

    # Curved electron-pushing arrows (exact reverse S_N2)
    # Arrow 1 (sage): I⁻ -> C2 (bond forming +1)
    a0 = p_iod + np.array([26.0, -4.0])
    a3 = p_bu + np.array([2.0, -14.0])
    draw_bezier_arrow(ctx, a0, a0 + np.array([46.0, -24.0]), a3 + np.array([-10.0, -48.0]), a3,
                      color=SAGE, lw=4.0, hl=14.0, hw=5.2)
    # Arrow 2 (clay): C2-C3 σ-bond -> C3 (bond breaking -1)
    mid = 0.5 * (p_bu + p_ring)
    b0 = mid + np.array([0.0, 10.0])
    b3 = p_ring + np.array([-4.0, 22.0])
    draw_bezier_arrow(ctx, b0, b0 + np.array([2.0, 42.0]), b3 + np.array([-14.0, 40.0]), b3,
                      color=CLAY, lw=4.0, hl=14.0, hw=5.2)

    # Atom index badges matching the ΔB matrix rows/cols!
    draw_atom_badge(ctx, p_iod[0] - 42,  p_iod[1] - 14,  "1", SAGE_PALE,  SAGE,  r=16.5)
    draw_atom_badge(ctx, p_bu[0] - 26,   p_bu[1] + 32,   "2", SLATE_PALE, SLATE, r=16.5)
    draw_atom_badge(ctx, p_ring[0] + 36, p_ring[1] + 34, "3", CLAY_PALE,  CLAY,  r=16.5)
    draw_atom_badge(ctx, p_n[0] + 40,    p_n[1] - 22,    "4", MIST,       MUTED, r=15.0)

    # Crisp legend beneath active-site graph
    ly = y0 + h - 42
    # +1 forming legend
    ctx.save()
    ctx.set_source_rgb(*SAGE)
    ctx.set_line_width(4.5)
    ctx.set_dash([8.0, 6.0])
    ctx.move_to(x0 + 36, ly)
    ctx.line_to(x0 + 82, ly)
    ctx.stroke()
    ctx.restore()
    draw_text(ctx, "+1 bond form", x0 + 92, ly, size=20.0, color=SAGE, bold=True, align="left")

    # -1 breaking legend
    ctx.save()
    ctx.set_source_rgb(*CLAY)
    ctx.set_line_width(5.5)
    ctx.move_to(x0 + 275, ly)
    ctx.line_to(x0 + 321, ly)
    ctx.stroke()
    ctx.restore()
    draw_text(ctx, "−1 bond break", x0 + 331, ly, size=20.0, color=CLAY, bold=True, align="left")


def draw_delta_b_matrix(ctx: cairo.Context, x0: float, y0: float, w: float, h: float):
    """Right zone: Exact sparse symmetric ΔB bond-order change matrix + diagonal Δq charge shift."""
    cx = x0 + w * 0.5
    draw_text(ctx, "Sparse Bond-Flow Matrix (ΔB)", cx, y0 + 18, size=27.0, color=SLATE, bold=True)
    draw_text(ctx, "Deterministic state transition B′ = B + ΔB", cx, y0 + 50, size=20.0, color=MUTED, bold=False)

    labels = ["1  I⁻", "2  Cα", "3  Cr", "4  N"]
    short  = ["1", "2", "3", "4"]
    # Matrix values: off-diagonal = ΔB_ij (bond order change), diagonal = Δq_i (formal charge shift)
    mat = [
        ["+1q", "+1",  "0",  "0"],
        ["+1",  "0",  "−1",  "0"],
        ["0",  "−1",  "−1q", "0"],
        ["0",   "0",   "0",  "0"],
    ]

    cell = 78.0
    n = 4
    grid_w = cell * n
    gx0 = cx - grid_w * 0.5 + 28.0
    gy0 = y0 + 126.0

    # Column headers
    for j, sh in enumerate(short):
        col = SAGE if j == 0 else (SLATE if j == 1 else (CLAY if j == 2 else MUTED))
        draw_text(ctx, sh, gx0 + (j + 0.5) * cell, gy0 - 28, size=22.0, color=col, bold=True)
    # Row headers
    for i, lb in enumerate(labels):
        col = SAGE if i == 0 else (SLATE if i == 1 else (CLAY if i == 2 else MUTED))
        draw_text(ctx, lb, gx0 - 18, gy0 + (i + 0.5) * cell, size=21.0, color=col, bold=True, align="right")

    # Matrix cells
    for i in range(n):
        for j in range(n):
            val = mat[i][j]
            rx = gx0 + j * cell + 3.0
            ry = gy0 + i * cell + 3.0
            rw = cell - 6.0
            rh = cell - 6.0
            if val == "+1":
                fill, fg, b_col = SAGE_PALE, SAGE, SAGE
            elif val == "−1":
                fill, fg, b_col = CLAY_PALE, CLAY, CLAY
            elif val in ("+1q", "−1q"):
                fill, fg, b_col = SLATE_PALE, SLATE, SLATE
            else:
                fill, fg, b_col = (0.980, 0.984, 0.988), (0.72, 0.75, 0.79), GRID_LINE

            ctx.save()
            draw_rounded_rect(ctx, rx, ry, rw, rh, 10.0)
            ctx.set_source_rgb(*fill)
            ctx.fill_preserve()
            ctx.set_source_rgb(*b_col)
            ctx.set_line_width(2.2 if val != "0" else 1.2)
            ctx.stroke()
            ctx.restore()

            disp = "+1" if val == "+1" else ("−1" if val == "−1" else ("Δq+1" if val == "+1q" else ("Δq−1" if val == "−1q" else "0")))
            fsize = 24.0 if val in ("+1", "−1") else (19.0 if "q" in val else 20.0)
            draw_text(ctx, disp, rx + rw * 0.5, ry + rh * 0.5, size=fsize, color=fg, bold=(val != "0"))

    # Symmetry & sparsity caption under matrix
    draw_text(ctx, "Symmetric ΔB = ΔBᵀ  ·  Rank-2 local edit", cx + 22, gy0 + grid_w + 34, size=19.5, color=MUTED, bold=False)


def draw_conservation_footer(ctx: cairo.Context, W: float, y: float):
    """Minimal borderless conservation verification strip along the bottom."""
    # Ultra-subtle mist hairline above footer
    ctx.save()
    ctx.set_source_rgb(*GRID_LINE)
    ctx.set_line_width(1.6)
    ctx.move_to(56, y - 42)
    ctx.line_to(W - 56, y - 42)
    ctx.stroke()
    ctx.restore()

    items = [
        ("Mass",     "Δm = 0 ✓",  SAGE),
        ("Charge",   "∑ Δq = 0 ✓", SLATE),
        ("Electron", "Δe⁻ = 0 ✓",  SAGE),
        ("Valence",  "Octet valid ✓", SLATE),
    ]
    span = (W - 96) / len(items)
    for idx, (k, v, col) in enumerate(items):
        cx = 48 + (idx + 0.5) * span
        # Minimal soft pill background (ultra-low-saturation, no heavy border)
        pw, ph = 272, 58
        ctx.save()
        draw_rounded_rect(ctx, cx - pw * 0.5, y - ph * 0.5 + 4, pw, ph, 14.0)
        ctx.set_source_rgb(*(SAGE_PALE if col == SAGE else SLATE_PALE))
        ctx.fill()
        ctx.restore()
        draw_text(ctx, f"{k}:  {v}", cx, y + 4, size=20.5, color=col, bold=True)


def render(fmt: str, path: Path):
    W, H = 1280, 760
    if fmt == "png":
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    else:
        surf = cairo.PDFSurface(str(path), W * 0.75, H * 0.75)
    ctx = cairo.Context(surf)
    if fmt == "pdf":
        ctx.scale(0.75, 0.75)

    # Pure crisp white canvas
    ctx.set_source_rgb(1.0, 1.0, 1.0)
    ctx.paint()

    # Panel title (matching Panel a exact typography & hierarchy)
    draw_text(ctx, "b", 48, 52, size=40.0, color=INK, bold=True, align="left")
    draw_text(ctx, "Mechanistic Bond-Flow Kernel & Conservation Gate", 96, 52, size=36.0, color=INK, bold=True, align="left")

    # Left: Active-Site Bond Graph
    draw_active_site_graph(ctx, 44, 118, 575, 490)

    # Center delicate mapping arrow (Graph -> ΔB Matrix)
    ax0, ax1, ay = 626, 694, 365
    ctx.save()
    ctx.set_source_rgb(*SLATE)
    ctx.set_line_width(3.6)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.move_to(ax0, ay)
    ctx.line_to(ax1 - 10, ay)
    ctx.stroke()
    ctx.move_to(ax1, ay)
    ctx.line_to(ax1 - 15, ay - 9)
    ctx.line_to(ax1 - 11, ay)
    ctx.line_to(ax1 - 15, ay + 9)
    ctx.close_path()
    ctx.fill()
    ctx.restore()
    draw_text(ctx, "compile", 0.5 * (ax0 + ax1), ay - 26, size=19.0, color=SLATE, bold=True)

    # Right: Sparse ΔB Matrix
    draw_delta_b_matrix(ctx, 710, 118, 530, 490)

    # Bottom: 4-part Conservation Gate Readout
    draw_conservation_footer(ctx, W, 684)

    if fmt == "png":
        surf.write_to_png(str(path))
    else:
        surf.finish()


def main():
    out_png = OUT_DIR / "fig1_panel_b_bondflow_kernel.png"
    out_pdf = OUT_DIR / "fig1_panel_b_bondflow_kernel.pdf"
    render("png", out_png)
    render("pdf", out_pdf)
    shutil.copy2(out_png, PREVIEW)
    print(f"SAVED PNG: {out_png}")
    print(f"SAVED PDF: {out_pdf}")
    print(f"PREVIEW:   {PREVIEW}")


if __name__ == "__main__":
    main()
