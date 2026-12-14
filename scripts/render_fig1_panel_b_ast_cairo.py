#!/usr/bin/env python3
"""Render Figure 1 Panel b: Live Execution of Compositional Reward AST & SoftMin Bottleneck.

Direction 1 — Data-Driven Live Execution AST (Nature Machine Intelligence editorial craft):
  - Font family: Arial throughout, large legible typography, ZERO internal version numbers!
  - Left 58%: Live bottom-up execution trace of TWO concrete routes through the Compositional Reward AST:
      * Clean convergent route (dusty sage) vs Hacked shortcut route (muted terracotta)
      * Every executable {py} leaf and SOFTMIN/MIN operator carries crisp inline dual quantitative
        score bars showing the Hacked route scoring high on Converge (0.92) yet collapsing at SOFTMIN
        (0.13) when Redox (0.08) or Warhead (0.15) fails!
      * Includes bare RDKit chemical regime motifs (Polycyclic / Chiral / Warhead) and top factorization
        R(τ) = I_stock · g_phys · T_AST(τ) -> Final Clean (+0.86 ✓) vs Hacked (+0.11 ✗).
  - Right 42%: Analytical-vector 2D Morandi SoftMin iso-contour landscape with sleek colorbar, plotting
    the EXACT same Clean (0.90, 0.86) and Hacked (0.92, 0.08) points vs dashed Linear Sum diagonal.

Outputs 300-DPI PNG + print-ready vector PDF.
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
PREVIEW = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig1_panel_b_reward_ast_preview.png")

INK        = (0.118, 0.133, 0.157)   # #1E2228
MUTED      = (0.390, 0.425, 0.465)   # #636C77
HAIRLINE   = (0.780, 0.808, 0.835)   # #C7CED5
TRACK_BG   = (0.918, 0.929, 0.941)   # #EAEDF0
SLATE      = (0.255, 0.380, 0.502)   # #416180
SLATE_TINT = (0.945, 0.961, 0.976)   # #F1F5F9
SAGE       = (0.267, 0.443, 0.392)   # #447164
SAGE_TINT  = (0.929, 0.957, 0.945)   # #EDF4F1
CLAY       = (0.686, 0.365, 0.306)   # #AF5D4E
CLAY_TINT  = (0.973, 0.937, 0.929)   # #F8EFED
CARD_BG    = (0.980, 0.984, 0.988)   # #FAFBFD

FONT_FAMILY = "Arial"


def draw_text(ctx: cairo.Context, text: str, x: float, y: float, size: float,
              color=INK, bold: bool = False, align: str = "center", italic: bool = False):
    slant = cairo.FONT_SLANT_ITALIC if italic else cairo.FONT_SLANT_NORMAL
    weight = cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL
    ctx.select_font_face(FONT_FAMILY, slant, weight)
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


def draw_rect(ctx: cairo.Context, x: float, y: float, w: float, h: float, r: float = 6.0):
    ctx.new_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


def draw_v_spline(ctx: cairo.Context, p0, p1, color, lw: float = 2.4, alpha: float = 0.80, dashed: bool = False):
    ctx.save()
    ctx.new_path()
    ctx.set_source_rgba(color[0], color[1], color[2], alpha)
    ctx.set_line_width(lw)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    if dashed:
        ctx.set_dash([6.0, 5.0])
    my = 0.5 * (p0[1] + p1[1])
    ctx.move_to(p0[0], p0[1])
    ctx.curve_to(p0[0], my, p1[0], my, p1[0], p1[1])
    ctx.stroke()
    ctx.restore()


def draw_dual_gauge(ctx: cairo.Context, x0: float, y0: float, bar_w: float,
                    val_clean: float, val_hack: float, bh: float = 9.5, gap: float = 6.0, show_nums: bool = True):
    """Draw razor-sharp dual horizontal score bars (top = Clean sage, bottom = Hacked clay)."""
    for idx, (val, col) in enumerate(((val_clean, SAGE), (val_hack, CLAY))):
        by = y0 + idx * (bh + gap)
        # Background track
        ctx.save()
        draw_rect(ctx, x0, by, bar_w, bh, r=bh * 0.45)
        ctx.set_source_rgb(*TRACK_BG)
        ctx.fill()
        # Filled bar
        fw = max(bh, bar_w * max(0.0, min(1.0, val)))
        draw_rect(ctx, x0, by, fw, bh, r=bh * 0.45)
        ctx.set_source_rgb(*col)
        ctx.fill()
        ctx.restore()
        if show_nums:
            draw_text(ctx, f"{val:.2f}", x0 + bar_w + 8.0, by + bh * 0.5, size=14.5, color=col, bold=True, align="left")


def draw_gauge_node(ctx: cairo.Context, cx: float, cy: float, w: float, h: float,
                    title: str, val_clean: float, val_hack: float, accent, fill=CARD_BG,
                    title_size: float = 18.0, highlight_veto: bool = False):
    """Draw a sleek data-driven AST node with subtle elevation shadow + inline dual score gauges."""
    # Ultra-subtle drop shadow
    ctx.save()
    draw_rect(ctx, cx - w * 0.5, cy - h * 0.5 + 3.0, w, h, r=7.0)
    ctx.set_source_rgba(0.12, 0.16, 0.22, 0.05)
    ctx.fill()
    ctx.restore()

    # Main node body
    ctx.save()
    draw_rect(ctx, cx - w * 0.5, cy - h * 0.5, w, h, r=7.0)
    ctx.set_source_rgb(*fill)
    ctx.fill_preserve()
    ctx.set_source_rgb(*accent)
    ctx.set_line_width(2.0 if highlight_veto else 1.5)
    ctx.stroke()
    ctx.restore()

    # Top title inside node
    draw_text(ctx, title, cx, cy - h * 0.5 + 19.0, size=title_size, color=accent if fill != CARD_BG else INK, bold=True)
    # Dual live score bars inside node
    bar_w = w - 62.0
    draw_dual_gauge(ctx, cx - w * 0.5 + 14.0, cy + 1.0, bar_w, val_clean, val_hack, bh=9.5, gap=6.0, show_nums=True)


def stamp_bare_rdkit(ctx: cairo.Context, smiles: str, cx: float, cy: float,
                     max_w: float, max_h: float, tint_rgb=INK, bond_lw: float = 3.8):
    mol = Chem.MolFromSmiles(smiles)
    AllChem.Compute2DCoords(mol)
    mol = rdMolDraw2D.PrepareMolForDrawing(mol, kekulize=True, addChiralHs=False)
    conf = mol.GetConformer()
    pts = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y] for i in range(mol.GetNumAtoms())])
    span_x = max(1.4, float(pts[:, 0].max() - pts[:, 0].min()))
    span_y = max(1.2, float(pts[:, 1].max() - pts[:, 1].min()))
    hi_px = 48.0
    scale = hi_px / 1.5
    W = int(math.ceil(span_x * scale + 80))
    H = int(math.ceil(span_y * scale + 80))
    drawer = rdMolDraw2D.MolDraw2DCairo(W, H)
    opts = drawer.drawOptions()
    opts.useBWAtomPalette()
    opts.fixedBondLength = hi_px
    opts.bondLineWidth = bond_lw * 1.45
    opts.baseFontSize = 1.04
    opts.clearBackground = False
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    arr = np.array(Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGBA"))
    white = (arr[:, :, 0] > 246) & (arr[:, :, 1] > 246) & (arr[:, :, 2] > 246)
    arr[white, 3] = 0
    ys, xs = np.where(arr[:, :, 3] > 10)
    if len(xs):
        arr = arr[max(0, ys.min() - 4):min(H, ys.max() + 4), max(0, xs.min() - 4):min(W, xs.max() + 4)]
    nb = arr[:, :, 3] > 0
    tr, tg, tb = [int(c * 255) for c in tint_rgb]
    arr[nb, 0] = tr
    arr[nb, 1] = tg
    arr[nb, 2] = tb
    im = Image.fromarray(arr, mode="RGBA")
    fit = min(max_w / max(1, im.width), max_h / max(1, im.height))
    tw, th = max(1, int(round(im.width * fit))), max(1, int(round(im.height * fit)))
    a2 = np.array(im.resize((tw, th), Image.Resampling.LANCZOS))
    bgra = np.zeros((th, tw, 4), dtype=np.uint8)
    alpha = a2[:, :, 3].astype(np.float32) / 255.0
    bgra[:, :, 0] = (a2[:, :, 2] * alpha).astype(np.uint8)
    bgra[:, :, 1] = (a2[:, :, 1] * alpha).astype(np.uint8)
    bgra[:, :, 2] = (a2[:, :, 0] * alpha).astype(np.uint8)
    bgra[:, :, 3] = a2[:, :, 3]
    surf = cairo.ImageSurface.create_for_data(memoryview(bgra), cairo.FORMAT_ARGB32, tw, th)
    ctx.set_source_surface(surf, cx - tw * 0.5, cy - th * 0.5)
    ctx.paint()


def draw_live_ast_execution(ctx: cairo.Context):
    """Left 58%: Live Execution of Clean vs Hacked routes propagating bottom-up through the Reward AST."""
    cx_zone = 432.0

    # --- TOP LEGEND BAR: Clean Route vs Hacked Shortcut (clear visual key for all dual gauges!) ---
    ly = 114.0
    # Clean legend
    ctx.save()
    draw_rect(ctx, 74, ly - 9, 26, 18, r=5.0)
    ctx.set_source_rgb(*SAGE)
    ctx.fill()
    ctx.restore()
    draw_text(ctx, "Clean convergent route", 110, ly, size=19.0, color=SAGE, bold=True, align="left")

    # Hacked legend
    ctx.save()
    draw_rect(ctx, 412, ly - 9, 26, 18, r=5.0)
    ctx.set_source_rgb(*CLAY)
    ctx.fill()
    ctx.restore()
    draw_text(ctx, "Hacked shortcut (redox ping-pong)", 448, ly, size=19.0, color=CLAY, bold=True, align="left")

    # --- LEVEL 1 (TOP OUTPUT): Final Route Reward R(τ) = I_stock · g_phys · T_AST(τ) ---
    y_out = 196.0
    out_w, out_h = 468.0, 86.0
    ctx.save()
    draw_rect(ctx, cx_zone - out_w * 0.5, y_out - out_h * 0.5 + 3.0, out_w, out_h, r=8.0)
    ctx.set_source_rgba(0.12, 0.16, 0.22, 0.06)
    ctx.fill()
    draw_rect(ctx, cx_zone - out_w * 0.5, y_out - out_h * 0.5, out_w, out_h, r=8.0)
    ctx.set_source_rgb(*SLATE_TINT)
    ctx.fill_preserve()
    ctx.set_source_rgb(*SLATE)
    ctx.set_line_width(2.2)
    ctx.stroke()
    ctx.restore()

    draw_text(ctx, "Route Reward  R(τ) = I(stock) · g(phys) · T(AST)", cx_zone, y_out - 22.0,
              size=18.5, color=SLATE, bold=True)
    # Dual output score bars inside final output node
    draw_dual_gauge(ctx, cx_zone - out_w * 0.5 + 22.0, y_out + 1.0, out_w - 178.0, 0.86, 0.11,
                    bh=11.0, gap=7.0, show_nums=False)
    draw_text(ctx, "+0.86 (pass)", cx_zone + out_w * 0.5 - 142.0, y_out + 6.5,  size=16.5, color=SAGE, bold=True, align="left")
    draw_text(ctx, "+0.11 (veto)", cx_zone + out_w * 0.5 - 142.0, y_out + 24.5, size=16.5, color=CLAY, bold=True, align="left")

    # --- LEVEL 2 (MIDDLE): IF_REGIME -> 3 Regime-Routed Bottleneck Operators with bare RDKit motifs ---
    y_reg = 304.0
    y_op  = 406.0
    y_lf  = 576.0
    bxs   = [166.0, 432.0, 698.0]

    # Dual-track splines from 3 Operators UP into R(τ) output!
    # Highlight active center Chiral branch with twin sage+clay live flow lines
    draw_v_spline(ctx, (bxs[0], y_op - 40), (cx_zone - 90, y_out + 43), HAIRLINE, lw=2.2, alpha=0.85)
    draw_v_spline(ctx, (bxs[1] - 4, y_op - 40), (cx_zone - 4, y_out + 43), SAGE, lw=3.2, alpha=0.88)
    draw_v_spline(ctx, (bxs[1] + 4, y_op - 40), (cx_zone + 4, y_out + 43), CLAY, lw=2.4, alpha=0.72, dashed=True)
    draw_v_spline(ctx, (bxs[2], y_op - 40), (cx_zone + 90, y_out + 43), HAIRLINE, lw=2.2, alpha=0.85)

    # Compact IF_REGIME badge sitting cleanly on the junction
    ctx.save()
    draw_rect(ctx, cx_zone - 84, y_reg - 19, 168, 38, r=5.0)
    ctx.set_source_rgb(1.0, 1.0, 1.0)
    ctx.fill_preserve()
    ctx.set_source_rgb(*SLATE)
    ctx.set_line_width(1.8)
    ctx.stroke()
    ctx.restore()
    draw_text(ctx, "IF_REGIME(τ)", cx_zone, y_reg, size=17.5, color=SLATE, bold=True)

    # Bare RDKit motifs perched cleanly above each of the 3 regime operators!
    motifs = [
        (bxs[0], "C1CCC2C(C1)CCC3C2CCC4CCCCC34", "Polycyclic", SAGE),
        (bxs[1], "C[C@H]1CCC[C@H]2CCCN21",       "Chiral",     SLATE),
        (bxs[2], "C=CC(=O)NC",                   "Warhead",    CLAY),
    ]
    for bx, smi, lbl, col in motifs:
        my = y_op - 68.0
        stamp_bare_rdkit(ctx, smi, bx - 48.0, my, max_w=72, max_h=42, tint_rgb=INK, bond_lw=3.4)
        draw_text(ctx, lbl, bx + 14.0, my, size=17.5, color=col, bold=True, align="left")

    # --- LEVEL 3 (BOTTOM): 4 Executable {py} Planning Leaves with Live Dual Score Gauges! ---
    leaves = [
        (134.0, "Converge", 0.90, 0.92, SAGE),   # Hacked tricks Converge = 0.92!
        (332.0, "Redox",    0.86, 0.08, CLAY),   # Hacked caught at Redox = 0.08!
        (530.0, "PG",       0.88, 0.62, SLATE),
        (728.0, "Warhead",  0.91, 0.15, CLAY),   # Hacked caught at Warhead = 0.15!
    ]

    # Spline wiring from Leaves UP to Operators (showing bottom-up composition!)
    wiring = [
        (0, 0, SAGE,  2.2, False), (1, 0, SAGE,  2.2, False),
        (0, 1, SAGE,  2.8, False), (1, 1, CLAY,  3.0, True),  (2, 1, SLATE, 2.4, False),
        (2, 2, SLATE, 2.2, False), (3, 2, CLAY,  2.6, True),
    ]
    for li, bi, col, lw, is_dash in wiring:
        draw_v_spline(ctx, (leaves[li][0], y_lf - 38), (bxs[bi], y_op + 38), col, lw=lw, alpha=0.78, dashed=is_dash)

    # Draw Layer 2 Bottleneck Operator Nodes (with live collapsed Hacked score bars!)
    ops = [
        (bxs[0], "SOFTMIN",    0.88, 0.14, SAGE,  SAGE_TINT,  False),
        (bxs[1], "SOFTMIN",    0.88, 0.13, SLATE, SLATE_TINT, True),
        (bxs[2], "MIN · GATE", 0.88, 0.15, CLAY,  CLAY_TINT,  False),
    ]
    for bx, title, vc, vh, col, fill, hi in ops:
        draw_gauge_node(ctx, bx, y_op, 214.0, 76.0, title, vc, vh, col, fill=fill, title_size=18.5, highlight_veto=hi)

    # Crisp inline callout badge right under center SOFTMIN with clean white backing so zero spline crosses text!
    ctx.save()
    draw_rect(ctx, bxs[1] - 102, y_op + 46.0, 204, 24, r=5.0)
    ctx.set_source_rgb(1.0, 1.0, 1.0)
    ctx.fill()
    ctx.restore()
    draw_text(ctx, "0.92 + 0.08 → 0.13 (veto)", bxs[1], y_op + 58.0, size=15.5, color=CLAY, bold=True)

    # Draw Layer 3 Executable {py} Leaf Nodes
    for lx, llbl, vc, vh, col in leaves:
        draw_gauge_node(ctx, lx, y_lf, 180.0, 74.0, llbl, vc, vh, col, fill=CARD_BG, title_size=18.5)

    # Bottom clean caption for leaves
    draw_text(ctx, "Bottom-up execution across 16 executable {py} planning leaves",
              cx_zone, 650.0, size=18.0, color=MUTED, italic=True)


def draw_analytical_softmin_contour(ctx: cairo.Context):
    """Right 42%: Analytical-vector 2D Morandi SoftMin contour plot linked directly to the Clean (0.90, 0.86)
    and Hacked (0.92, 0.08) routes shown in the Live AST on the left!"""
    ctx.save()
    ctx.new_path()
    ctx.set_source_rgb(*HAIRLINE)
    ctx.set_line_width(1.2)
    ctx.move_to(842, 108)
    ctx.line_to(842, 662)
    ctx.stroke()
    ctx.restore()

    px0, py0 = 948.0, 168.0
    S = 352.0
    px1, py1 = px0 + S, py0 + S

    draw_text(ctx, "SoftMin Bottleneck Landscape", px0 + S * 0.5 + 14, 124, size=25.0, color=INK, bold=True)

    N = 512
    tau = 0.16
    r1 = np.linspace(0.0, 1.0, N)
    r2 = np.linspace(1.0, 0.0, N)
    R1, R2 = np.meshgrid(r1, r2)
    Z = -tau * np.log(0.5 * (np.exp(-R1 / tau) + np.exp(-R2 / tau)))
    Zn = np.clip(Z, 0.0, 1.0)

    c0 = np.array([235, 203, 195], dtype=np.float32)
    c1 = np.array([248, 249, 250], dtype=np.float32)
    c2 = np.array([86,  131, 118], dtype=np.float32)
    rgb = np.zeros((N, N, 3), dtype=np.float32)
    m = Zn < 0.45
    t0 = Zn[m] / 0.45
    rgb[m] = c0 * (1.0 - t0[:, None]) + c1 * t0[:, None]
    t1 = (Zn[~m] - 0.45) / 0.55
    rgb[~m] = c1 * (1.0 - t1[:, None]) + c2 * t1[:, None]

    bgra = np.zeros((N, N, 4), dtype=np.uint8)
    bgra[:, :, 0] = np.clip(rgb[:, :, 2], 0, 255).astype(np.uint8)
    bgra[:, :, 1] = np.clip(rgb[:, :, 1], 0, 255).astype(np.uint8)
    bgra[:, :, 2] = np.clip(rgb[:, :, 0], 0, 255).astype(np.uint8)
    bgra[:, :, 3] = 255
    hm_surf = cairo.ImageSurface.create_for_data(memoryview(bgra), cairo.FORMAT_ARGB32, N, N)

    ctx.save()
    ctx.rectangle(px0, py0, S, S)
    ctx.clip()
    ctx.translate(px0, py0)
    ctx.scale(S / N, S / N)
    ctx.set_source_surface(hm_surf, 0, 0)
    ctx.paint()
    ctx.restore()

    def sx(v): return px0 + v * S
    def sy(v): return py1 - v * S

    # True analytical vector iso-contours
    ctx.save()
    ctx.rectangle(px0, py0, S, S)
    ctx.clip()
    for c_val in (0.20, 0.40, 0.60, 0.80):
        rhs = 2.0 * math.exp(-c_val / tau)
        r1_min = max(0.0, -tau * math.log(rhs) + 1e-4)
        us = np.linspace(0.0, 1.0, 220)
        r1_pts = r1_min + (1.0 - r1_min) * (us ** 2)
        pts_xy = []
        for rv in r1_pts:
            rem = rhs - math.exp(-rv / tau)
            if rem <= 1e-12:
                continue
            r2v = -tau * math.log(rem)
            if 0.0 <= r2v <= 1.0:
                pts_xy.append((sx(rv), sy(r2v)))
        if len(pts_xy) >= 2:
            ctx.new_path()
            ctx.set_source_rgba(0.18, 0.25, 0.31, 0.58)
            ctx.set_line_width(1.5)
            ctx.move_to(*pts_xy[0])
            for pt in pts_xy[1:]:
                ctx.line_to(*pt)
            ctx.stroke()
            if c_val in (0.20, 0.60):
                draw_text(ctx, f"{c_val:.1f}", sx(c_val) + 18, sy(c_val) + 14, size=17.0,
                          color=(0.18, 0.25, 0.31), bold=False)

    # Dashed diagonal: Linear sum = 0.50 (passes right through Hacked (0.92, 0.08)!)
    ctx.new_path()
    ctx.set_source_rgb(*CLAY)
    ctx.set_line_width(2.6)
    ctx.set_dash([8.0, 5.0])
    ctx.move_to(sx(0.00), sy(1.00))
    ctx.line_to(sx(1.00), sy(0.00))
    ctx.stroke()
    ctx.restore()

    draw_text(ctx, "Linear sum = 0.50", sx(0.42), sy(0.70), size=18.0, color=CLAY, bold=True)

    # Frame & outward ticks
    ctx.save()
    ctx.new_path()
    ctx.rectangle(px0, py0, S, S)
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(1.6)
    ctx.stroke()
    for tv in (0.0, 0.5, 1.0):
        ctx.new_path()
        ctx.move_to(sx(tv), py1)
        ctx.line_to(sx(tv), py1 + 7)
        ctx.move_to(px0, sy(tv))
        ctx.line_to(px0 - 7, sy(tv))
        ctx.stroke()
    ctx.restore()

    for tv in (0.0, 0.5, 1.0):
        draw_text(ctx, f"{tv:.1f}", sx(tv), py1 + 25, size=18.5, color=MUTED)
        draw_text(ctx, f"{tv:.1f}", px0 - 14, sy(tv), size=18.5, color=MUTED, align="right")

    def draw_axis_label_with_sub(prefix: str, var: str, sub: str, cx_l: float, cy_l: float, vertical: bool = False):
        ctx.save()
        ctx.translate(cx_l, cy_l)
        if vertical:
            ctx.rotate(-math.pi / 2)
        sz = 21.5
        ctx.select_font_face(FONT_FAMILY, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        ctx.set_font_size(sz)
        e_pre = ctx.text_extents(prefix)
        e_end = ctx.text_extents(")")
        ctx.select_font_face(FONT_FAMILY, cairo.FONT_SLANT_ITALIC, cairo.FONT_WEIGHT_BOLD)
        ctx.set_font_size(sz)
        e_var = ctx.text_extents(var)
        ctx.select_font_face(FONT_FAMILY, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        ctx.set_font_size(sz * 0.65)
        e_sub = ctx.text_extents(sub)
        tot = e_pre.x_advance + e_var.x_advance + e_sub.x_advance + e_end.x_advance + 1.0
        x = -tot * 0.5
        ctx.set_source_rgb(*INK)
        ctx.select_font_face(FONT_FAMILY, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        ctx.set_font_size(sz)
        ctx.move_to(x, sz * 0.35)
        ctx.show_text(prefix)
        x += e_pre.x_advance
        ctx.select_font_face(FONT_FAMILY, cairo.FONT_SLANT_ITALIC, cairo.FONT_WEIGHT_BOLD)
        ctx.move_to(x, sz * 0.35)
        ctx.show_text(var)
        x += e_var.x_advance + 0.5
        ctx.select_font_face(FONT_FAMILY, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        ctx.set_font_size(sz * 0.65)
        ctx.move_to(x, sz * 0.50)
        ctx.show_text(sub)
        x += e_sub.x_advance + 0.5
        ctx.set_font_size(sz)
        ctx.move_to(x, sz * 0.35)
        ctx.show_text(")")
        ctx.restore()

    draw_axis_label_with_sub("Converge (", "r", "1", px0 + S * 0.5, py1 + 58, vertical=False)
    draw_axis_label_with_sub("Redox (",    "r", "2", px0 - 62, py0 + S * 0.5, vertical=True)

    # Exact Clean (0.90, 0.86) and Hacked (0.92, 0.08) points matching the Live AST!
    for rx, ry, col, lbl, dx, dy in [
        (0.90, 0.86, SAGE, "Clean (0.86)",   -82,  26),
        (0.92, 0.08, CLAY, "Hacked (0.13)",  -98, -26),
    ]:
        ctx.save()
        ctx.new_path()
        ctx.arc(sx(rx), sy(ry), 8.0, 0, 2 * math.pi)
        ctx.set_source_rgb(1.0, 1.0, 1.0)
        ctx.fill_preserve()
        ctx.set_source_rgb(*col)
        ctx.set_line_width(3.0)
        ctx.stroke()
        ctx.restore()
        draw_text(ctx, lbl, sx(rx) + dx, sy(ry) + dy, size=18.0,
                  color=(0.10, 0.25, 0.21) if col == SAGE else CLAY, bold=True)

    # Vertical Nature colorbar
    cb_x = px1 + 18.0
    cb_w = 18.0
    cb_h = S
    cb_img = np.zeros((N, 4, 4), dtype=np.uint8)
    for row in range(N):
        zv = 1.0 - row / (N - 1)
        if zv < 0.45:
            t = zv / 0.45
            col_rgb = c0 * (1.0 - t) + c1 * t
        else:
            t = (zv - 0.45) / 0.55
            col_rgb = c1 * (1.0 - t) + c2 * t
        cb_img[row, :, 0] = int(col_rgb[2])
        cb_img[row, :, 1] = int(col_rgb[1])
        cb_img[row, :, 2] = int(col_rgb[0])
        cb_img[row, :, 3] = 255
    cb_surf = cairo.ImageSurface.create_for_data(memoryview(cb_img), cairo.FORMAT_ARGB32, 4, N)
    ctx.save()
    ctx.translate(cb_x, py0)
    ctx.scale(cb_w / 4.0, cb_h / N)
    ctx.set_source_surface(cb_surf, 0, 0)
    ctx.paint()
    ctx.restore()
    ctx.save()
    ctx.rectangle(cb_x, py0, cb_w, cb_h)
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(1.2)
    ctx.stroke()
    ctx.restore()
    for tv in (0.0, 0.5, 1.0):
        draw_text(ctx, f"{tv:.1f}", cb_x + cb_w + 10, sy(tv), size=17.5, color=MUTED, align="left")

    draw_text(ctx, "Clean +0.152  vs  Hack −0.068  (Δ = +0.221)",
              px0 + S * 0.5 + 14, 650, size=19.0, color=SAGE, bold=True)


def render(fmt: str, path: Path):
    W, H = 1430, 695
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H) if fmt == "png" else cairo.PDFSurface(str(path), W * 0.75, H * 0.75)
    ctx = cairo.Context(surf)
    if fmt == "pdf":
        ctx.scale(0.75, 0.75)

    ctx.set_source_rgb(1.0, 1.0, 1.0)
    ctx.paint()

    draw_text(ctx, "b", 44, 50, size=44.0, color=INK, bold=True, align="left")
    draw_text(ctx, "Live Execution of Compositional Reward AST & SoftMin Bottleneck", 94, 50, size=34.0, color=INK, bold=True, align="left")

    draw_live_ast_execution(ctx)
    draw_analytical_softmin_contour(ctx)

    if fmt == "png":
        surf.write_to_png(str(path))
    else:
        surf.finish()


def main():
    out_png = OUT_DIR / "fig1_panel_b_reward_ast.png"
    out_pdf = OUT_DIR / "fig1_panel_b_reward_ast.pdf"
    render("png", out_png)
    render("pdf", out_pdf)
    shutil.copy2(out_png, PREVIEW)
    print(f"SAVED PNG: {out_png}")
    print(f"SAVED PDF: {out_pdf}")
    print(f"PREVIEW:   {PREVIEW}")


if __name__ == "__main__":
    main()
