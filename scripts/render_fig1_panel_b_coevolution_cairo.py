#!/usr/bin/env python3
"""Render Figure 1 Panel b (Hero #2): Agent-Driven Co-Evolution of Compositional Reward AST & Post-Training.

100% ZERO-CARD, ZERO-BOX, PURE NATURE EDITORIAL DESIGN:
  - ZERO rectangular UI cards, ZERO nested container boxes!
  - Everything floats directly on pure crisp #FFFFFF white, unified by a continuous sweeping orbital ribbon.
  - Elevated Nature Machine Intelligence editorial palette:
      * Deep Oxford Navy (#1F354D): primary policy, retained AST backbone, authoritative ink
      * Mineral Teal     (#2C6E63): evolved +New {py} subtree, verified hot-swap flow, Clean route
      * Warm Ochre       (#B87D3B): Co-Evolution Agent observation & reflection highlight
      * Muted Rust       (#A64B42): Suspect shortcuts, pruned/hackable branch, rollback
      * Cool Slate Grey  (#64707D): secondary labels & 1pt editorial hairlines
  - Font family: Arial throughout, large legible typography, ZERO internal version numbers.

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
PREVIEW = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig1_panel_b_coevolution_hero_preview.png")

# Elevated Nature Machine Intelligence Editorial Palette (authoritative, zero pastel-card look)
INK       = (0.110, 0.133, 0.165)   # #1C222A deep editorial ink
NAVY      = (0.122, 0.208, 0.302)   # #1F354D Deep Oxford Navy
NAVY_SOFT = (0.918, 0.937, 0.957)   # subtle navy tint for tiny dots/halos only
TEAL      = (0.173, 0.431, 0.388)   # #2C6E63 Mineral Teal
TEAL_SOFT = (0.902, 0.949, 0.937)   # subtle teal glow
OCHRE     = (0.722, 0.490, 0.231)   # #B87D3B Warm Ochre / Bronze
OCHRE_SFT = (0.976, 0.949, 0.910)   # subtle ochre halo
RUST      = (0.651, 0.294, 0.259)   # #A64B42 Muted Rust
RUST_SOFT = (0.969, 0.925, 0.918)   # subtle rust tint
MUTED     = (0.392, 0.439, 0.490)   # #64707D Cool Slate Grey
HAIRLINE  = (0.816, 0.843, 0.871)   # #D0D7DE ultra-thin 1pt rule
TRACK     = (0.918, 0.929, 0.941)   # #EAEDF0 bar background track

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


def draw_pill_bar(ctx: cairo.Context, x: float, y: float, w: float, h: float):
    r = min(h * 0.5, w * 0.5)
    ctx.new_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, math.pi / 2)
    ctx.arc(x + r, y + r, r, math.pi / 2, 3 * math.pi / 2)
    ctx.close_path()


def draw_ribbon_arrow(ctx: cairo.Context, p0, p1, p2, p3, color, lw: float = 4.0,
                      glow_lw: float = 20.0, glow_alpha: float = 0.12, hl: float = 17.0, hw: float = 7.2,
                      dashed: bool = False):
    tx, ty = p3[0] - p2[0], p3[1] - p2[1]
    L = math.hypot(tx, ty) + 1e-8
    ux, uy = tx / L, ty / L
    nx, ny = -uy, ux
    sx, sy = p3[0] - ux * (hl * 0.72), p3[1] - uy * (hl * 0.72)

    ctx.save()
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    if glow_lw > 0 and not dashed:
        ctx.new_path()
        ctx.set_source_rgba(color[0], color[1], color[2], glow_alpha)
        ctx.set_line_width(glow_lw)
        ctx.move_to(*p0)
        ctx.curve_to(p1[0], p1[1], p2[0], p2[1], sx, sy)
        ctx.stroke()

    ctx.new_path()
    ctx.set_source_rgb(*color)
    ctx.set_line_width(lw)
    if dashed:
        ctx.set_dash([8.0, 6.0])
    ctx.move_to(*p0)
    ctx.curve_to(p1[0], p1[1], p2[0], p2[1], sx, sy)
    ctx.stroke()

    ctx.new_path()
    ctx.set_dash([])
    ctx.move_to(p3[0], p3[1])
    ctx.line_to(p3[0] - ux * hl + nx * hw, p3[1] - uy * hl + ny * hw)
    ctx.line_to(sx, sy)
    ctx.line_to(p3[0] - ux * hl - nx * hw, p3[1] - uy * hl - ny * hw)
    ctx.close_path()
    ctx.fill()
    ctx.restore()


def draw_v_spline(ctx: cairo.Context, p0, p1, color, lw: float = 2.4, alpha: float = 0.85, dashed: bool = False):
    ctx.save()
    ctx.new_path()
    ctx.set_source_rgba(color[0], color[1], color[2], alpha)
    ctx.set_line_width(lw)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    if dashed:
        ctx.set_dash([6.0, 5.0])
    my = 0.5 * (p0[1] + p1[1])
    ctx.move_to(*p0)
    ctx.curve_to(p0[0], my, p1[0], my, p1[0], p1[1])
    ctx.stroke()
    ctx.restore()


def draw_borderless_gauge(ctx: cairo.Context, cx: float, y_top: float, bar_w: float,
                          val_clean: float, val_hack: float, bh: float = 8.5, gap: float = 5.5):
    """Draw clean borderless dual score bars floating directly on pure white canvas."""
    x0 = cx - (bar_w + 38.0) * 0.5
    for idx, (val, col) in enumerate(((val_clean, TEAL), (val_hack, RUST))):
        by = y_top + idx * (bh + gap)
        ctx.save()
        draw_pill_bar(ctx, x0, by, bar_w, bh)
        ctx.set_source_rgb(*TRACK)
        ctx.fill()
        fw = max(bh, bar_w * max(0.0, min(1.0, val)))
        draw_pill_bar(ctx, x0, by, fw, bh)
        ctx.set_source_rgb(*col)
        ctx.fill()
        ctx.restore()
        draw_text(ctx, f"{val:.2f}", x0 + bar_w + 8.0, by + bh * 0.5, size=14.5, color=col, bold=True, align="left")


def draw_editorial_agent_emblem(ctx: cairo.Context, cx: float, cy: float, r: float = 42.0):
    """Minimalist, refined circular Nature emblem for the Co-Evolution Agent (warm ochre + Oxford navy)."""
    ctx.save()
    # Soft concentric warm ochre reflection halo
    ctx.new_path()
    ctx.arc(cx, cy, r + 11, 0, 2 * math.pi)
    ctx.set_source_rgba(OCHRE[0], OCHRE[1], OCHRE[2], 0.11)
    ctx.fill()
    ctx.new_path()
    ctx.arc(cx, cy, r, 0, 2 * math.pi)
    ctx.set_source_rgb(1.0, 1.0, 1.0)
    ctx.fill_preserve()
    ctx.set_source_rgb(*OCHRE)
    ctx.set_line_width(2.4)
    ctx.stroke()

    # Sleek minimalist neural-agent face inside the circle
    ctx.translate(cx, cy + 2)
    # Antenna
    ctx.new_path()
    ctx.set_source_rgb(*NAVY)
    ctx.set_line_width(2.4)
    ctx.move_to(0, -18)
    ctx.line_to(0, -26)
    ctx.stroke()
    ctx.new_path()
    ctx.arc(0, -28.5, 3.5, 0, 2 * math.pi)
    ctx.set_source_rgb(*OCHRE)
    ctx.fill()
    # Head silhouette
    ctx.new_path()
    ctx.arc(0, -2, 18.5, 0, 2 * math.pi)
    ctx.set_source_rgb(*NAVY_SOFT)
    ctx.fill_preserve()
    ctx.set_source_rgb(*NAVY)
    ctx.set_line_width(2.2)
    ctx.stroke()
    # Visor
    draw_pill_bar(ctx, -12, -9, 24, 13)
    ctx.set_source_rgb(*NAVY)
    ctx.fill()
    # Calm glowing eyes
    ctx.set_source_rgb(0.95, 0.85, 0.68)
    for ex in (-5.5, 5.5):
        ctx.new_path()
        ctx.arc(ex, -2.5, 2.5, 0, 2 * math.pi)
        ctx.fill()
    ctx.restore()


def draw_policy_emblem(ctx: cairo.Context, cx: float, cy: float, r: float = 44.0):
    """Minimalist circular Oxford Navy emblem representing LLM Policy π(θ)."""
    ctx.save()
    ctx.new_path()
    ctx.arc(cx, cy, r + 11, 0, 2 * math.pi)
    ctx.set_source_rgba(NAVY[0], NAVY[1], NAVY[2], 0.09)
    ctx.fill()
    ctx.new_path()
    ctx.arc(cx, cy, r, 0, 2 * math.pi)
    ctx.set_source_rgb(*NAVY)
    ctx.fill()
    ctx.restore()
    draw_text(ctx, "π(θ)", cx, cy - 2, size=29.0, color=(1.0, 1.0, 1.0), bold=True)


def stamp_bare_rdkit(ctx: cairo.Context, smiles: str, cx: float, cy: float,
                     max_w: float, max_h: float, tint_rgb=INK, bond_lw: float = 3.5):
    mol = Chem.MolFromSmiles(smiles)
    AllChem.Compute2DCoords(mol)
    mol = rdMolDraw2D.PrepareMolForDrawing(mol, kekulize=True, addChiralHs=False)
    conf = mol.GetConformer()
    pts = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y] for i in range(mol.GetNumAtoms())])
    span_x = max(1.4, float(pts[:, 0].max() - pts[:, 0].min()))
    span_y = max(1.2, float(pts[:, 1].max() - pts[:, 1].min()))
    hi_px = 46.0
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


def draw_policy_open_zone(ctx: cairo.Context):
    """Left zone (ZERO boxes!): Oxford Navy π(θ) emblem + borderless Clean & Suspect rollout tree diagrams."""
    cx = 178.0
    draw_policy_emblem(ctx, cx, 368.0, r=44.0)
    draw_text(ctx, "LLM Policy", cx, 434.0, size=22.0, color=NAVY, bold=True)
    draw_text(ctx, "ReFIT-PO + OPSD", cx, 460.0, size=16.5, color=MUTED, bold=True)

    # Subtle hairline divider under policy title
    ctx.save()
    ctx.new_path()
    ctx.set_source_rgb(*HAIRLINE)
    ctx.set_line_width(1.2)
    ctx.move_to(72, 486)
    ctx.line_to(284, 486)
    ctx.stroke()
    ctx.restore()

    # Open miniature Rollout 1: Clean Convergent Tree (floating directly on white!)
    y1 = 524.0
    gx = 92.0
    for a, b in [((gx - 18, y1), (gx + 2, y1 - 12)), ((gx - 18, y1), (gx + 2, y1 + 12)),
                 ((gx + 2, y1 - 12), (gx + 22, y1 - 18)), ((gx + 2, y1 - 12), (gx + 22, y1 - 4))]:
        ctx.save()
        ctx.new_path()
        ctx.set_source_rgb(*TEAL)
        ctx.set_line_width(2.6)
        ctx.move_to(*a)
        ctx.line_to(*b)
        ctx.stroke()
        ctx.restore()
    for px, py in [(gx - 18, y1), (gx + 2, y1 - 12), (gx + 2, y1 + 12), (gx + 22, y1 - 18), (gx + 22, y1 - 4)]:
        ctx.save()
        ctx.new_path()
        ctx.arc(px, py, 4.0, 0, 2 * math.pi)
        ctx.set_source_rgb(*TEAL)
        ctx.fill()
        ctx.restore()
    draw_text(ctx, "Clean trees",      132, y1 - 9,  size=18.0, color=TEAL, bold=True, align="left")
    draw_text(ctx, "Convergent · Stock", 132, y1 + 14, size=15.0, color=MUTED, align="left")

    # Open miniature Rollout 2: Suspect Shortcuts (floating directly on white!)
    y2 = 594.0
    ctx.save()
    ctx.new_path()
    ctx.set_source_rgb(*RUST)
    ctx.set_line_width(2.6)
    ctx.move_to(gx - 18, y2 - 11)
    ctx.line_to(gx + 18, y2 - 11)
    ctx.line_to(gx - 12, y2 + 11)
    ctx.line_to(gx + 20, y2 + 11)
    ctx.stroke()
    ctx.restore()
    draw_text(ctx, "Suspect shortcuts", 132, y2 - 10, size=18.0, color=RUST, bold=True, align="left")
    draw_text(ctx, "Redox ping-pong · Clash", 132, y2 + 14, size=15.0, color=MUTED, align="left")


def draw_agent_open_zone(ctx: cairo.Context):
    """Top-center zone (ZERO boxes!): Circular Warm-Ochre Co-Evolution Agent floating directly on white."""
    draw_editorial_agent_emblem(ctx, 496.0, 174.0, r=42.0)
    draw_text(ctx, "Co-Evolution Agent", 560.0, 148.0, size=24.0, color=NAVY, bold=True, align="left")
    draw_text(ctx, "Observe live metrics & diagnose shortcuts", 560.0, 178.0, size=17.0, color=INK, align="left")
    draw_text(ctx, "Synthesize {py} leaf & mutate AST", 560.0, 204.0, size=17.0, color=OCHRE, bold=True, align="left")


def draw_borderless_evolving_ast(ctx: cairo.Context):
    """Center-Right Open Canvas (ZERO boxes!): Borderless Evolving Compositional Reward AST T(k) -> T(k+1)."""
    x0 = 420.0
    cx_tree = 785.0

    # Clean section heading + subtle horizontal editorial rule (no outer card!)
    draw_text(ctx, "Evolving Compositional Reward AST  (T(k) → T(k+1))", x0 + 28, 286.0,
              size=23.5, color=NAVY, bold=True, align="left")

    # Minimal dot-legend on right of heading (NO pill boxes!)
    for lx, lbl, col in [
        (1118.0, "Retained",   NAVY),
        (1244.0, "+ New {py}", TEAL),
        (1386.0, "Pruned",     RUST),
    ]:
        ctx.save()
        ctx.new_path()
        ctx.arc(lx, 286.0, 5.5, 0, 2 * math.pi)
        ctx.set_source_rgb(*col)
        ctx.fill()
        ctx.restore()
        draw_text(ctx, lbl, lx + 12.0, 286.0, size=15.5, color=col, bold=True, align="left")

    ctx.save()
    ctx.new_path()
    ctx.set_source_rgb(*HAIRLINE)
    ctx.set_line_width(1.2)
    ctx.move_to(x0 + 28, 308.0)
    ctx.line_to(1485.0, 308.0)
    ctx.stroke()
    ctx.restore()

    # --- ROOT EQUATION (floating bare on white with crisp navy underline!) ---
    y_root = 342.0
    draw_text(ctx, "R(τ)  =  I(stock)  ·  g(phys)  ·  IF_REGIME(τ)", cx_tree, y_root,
              size=21.0, color=NAVY, bold=True)
    ctx.save()
    ctx.new_path()
    ctx.set_source_rgba(NAVY[0], NAVY[1], NAVY[2], 0.30)
    ctx.set_line_width(2.0)
    ctx.move_to(cx_tree - 216, y_root + 19)
    ctx.line_to(cx_tree + 216, y_root + 19)
    ctx.stroke()
    ctx.restore()

    # --- 3 REGIME OPERATORS (borderless typography + bare RDKit motifs + floating dual gauges!) ---
    bxs = [540.0, 785.0, 1030.0]
    y_op = 454.0
    y_lf = 584.0

    # Curved connectors from root equation cleanly down to the TOP of each bare RDKit regime motif (zero overlap!)
    draw_v_spline(ctx, (cx_tree - 90, y_root + 21), (bxs[0], y_op - 80), NAVY, lw=2.2, alpha=0.65)
    draw_v_spline(ctx, (cx_tree,      y_root + 21), (bxs[1], y_op - 80), TEAL, lw=3.6, alpha=0.92)
    draw_v_spline(ctx, (cx_tree + 90, y_root + 21), (bxs[2], y_op - 80), RUST, lw=2.2, alpha=0.65)

    # Bare RDKit motifs cleanly floating above each operator
    for bx, smi, lbl, col in [
        (bxs[0], "C1CCC2C(C1)CCC3C2CCC4CCCCC34", "Polycyclic", NAVY),
        (bxs[1], "C[C@H]1CCC[C@H]2CCCN21",       "Chiral",     TEAL),
        (bxs[2], "C=CC(=O)NC",                   "Warhead",    RUST),
    ]:
        stamp_bare_rdkit(ctx, smi, bx - 44, y_op - 54, max_w=66, max_h=38, tint_rgb=INK, bond_lw=3.4)
        draw_text(ctx, lbl, bx + 4, y_op - 54, size=17.5, color=col, bold=True, align="left")

    # 4 Leaf x-positions (borderless!)
    leaves = [
        (488.0, "Converge",     "retained", 0.90, 0.92, NAVY),
        (686.0, "+ Redox {py}", "new",      0.86, 0.08, TEAL),
        (884.0, "PG Lifecycle", "retained", 0.88, 0.62, NAVY),
        (1082.0,"Linear Sum",   "pruned",   0.88, 0.56, RUST),
    ]

    # Spline wiring from operators to leaves
    draw_v_spline(ctx, (bxs[0], y_op + 36), (leaves[0][0], y_lf - 24), NAVY, lw=2.0, alpha=0.55)
    draw_v_spline(ctx, (bxs[1], y_op + 36), (leaves[0][0], y_lf - 24), NAVY, lw=2.0, alpha=0.55)
    draw_v_spline(ctx, (bxs[1], y_op + 36), (leaves[1][0], y_lf - 24), TEAL, lw=3.6, alpha=0.95)
    draw_v_spline(ctx, (bxs[1], y_op + 36), (leaves[2][0], y_lf - 24), NAVY, lw=2.0, alpha=0.55)
    draw_v_spline(ctx, (bxs[2], y_op + 36), (leaves[2][0], y_lf - 24), RUST, lw=1.9, alpha=0.55)
    draw_v_spline(ctx, (bxs[2], y_op + 36), (leaves[3][0], y_lf - 24), RUST, lw=1.9, alpha=0.50, dashed=True)

    # Render 3 Borderless Operator Nodes (subtle soft glow ONLY on the newly mutated +SOFTMIN!)
    for bx, title, vc, vh, col, is_new in [
        (bxs[0], "SOFTMIN",    0.88, 0.14, NAVY, False),
        (bxs[1], "+ SOFTMIN",  0.88, 0.13, TEAL, True),
        (bxs[2], "MIN · GATE", 0.88, 0.15, RUST, False),
    ]:
        if is_new:
            ctx.save()
            ctx.new_path()
            ctx.arc(bx, y_op + 4, 54, 0, 2 * math.pi)
            pat = cairo.RadialGradient(bx, y_op + 4, 6, bx, y_op + 4, 56)
            pat.add_color_stop_rgba(0.0, TEAL[0], TEAL[1], TEAL[2], 0.16)
            pat.add_color_stop_rgba(1.0, TEAL[0], TEAL[1], TEAL[2], 0.0)
            ctx.set_source(pat)
            ctx.fill()
            ctx.restore()
        # Crisp left accent bar + borderless title + floating dual gauge
        draw_text(ctx, title, bx, y_op - 12, size=19.5, color=col, bold=True)
        draw_borderless_gauge(ctx, bx, y_op + 6, 128.0, vc, vh, bh=8.5, gap=5.0)

    # Render 4 Borderless Leaf Nodes
    for lx, title, kind, vc, vh, col in leaves:
        if kind == "new":
            ctx.save()
            ctx.new_path()
            ctx.arc(lx, y_lf + 6, 54, 0, 2 * math.pi)
            pat = cairo.RadialGradient(lx, y_lf + 6, 6, lx, y_lf + 6, 56)
            pat.add_color_stop_rgba(0.0, TEAL[0], TEAL[1], TEAL[2], 0.18)
            pat.add_color_stop_rgba(1.0, TEAL[0], TEAL[1], TEAL[2], 0.0)
            ctx.set_source(pat)
            ctx.fill()
            ctx.restore()
        draw_text(ctx, title, lx, y_lf - 10, size=18.5, color=col if kind != "retained" else INK, bold=True)
        if kind == "pruned":
            # Subtle strike-through line on "Linear Sum"
            ctx.save()
            ctx.new_path()
            ctx.set_source_rgb(*RUST)
            ctx.set_line_width(1.8)
            ctx.move_to(lx - 54, y_lf - 10)
            ctx.line_to(lx + 54, y_lf - 10)
            ctx.stroke()
            ctx.restore()
            draw_text(ctx, "Pruned (hackable)", lx, y_lf + 16, size=15.0, color=RUST, italic=True)
        else:
            draw_borderless_gauge(ctx, lx, y_lf + 8, 118.0, vc, vh, bh=8.5, gap=5.0)

    # --- RIGHT OPEN COMPARISON: Before T(k) vs After T(k+1) (ZERO boxes — pure Nature horizontal bars!) ---
    vx_div = 1208.0
    ctx.save()
    ctx.new_path()
    ctx.set_source_rgb(*HAIRLINE)
    ctx.set_line_width(1.1)
    ctx.move_to(vx_div, 336.0)
    ctx.line_to(vx_div, 622.0)
    ctx.stroke()
    ctx.restore()

    sx = 1236.0
    bw = 195.0
    draw_text(ctx, "Mutation Impact", sx, 344.0, size=20.0, color=NAVY, bold=True, align="left")
    draw_text(ctx, "Before  T(k)", sx, 392.0, size=17.5, color=MUTED, bold=True, align="left")
    draw_text(ctx, "Shortcut leaks through", sx, 416.0, size=15.0, color=RUST, italic=True, align="left")
    # Single clean rust bar for Before (0.56)
    ctx.save()
    draw_pill_bar(ctx, sx, 434.0, bw, 13.0)
    ctx.set_source_rgb(*TRACK)
    ctx.fill()
    draw_pill_bar(ctx, sx, 434.0, bw * 0.56, 13.0)
    ctx.set_source_rgb(*RUST)
    ctx.fill()
    ctx.restore()
    draw_text(ctx, "+0.56", sx + bw + 10, 440.5, size=16.5, color=RUST, bold=True, align="left")

    draw_text(ctx, "After  T(k+1)", sx, 500.0, size=17.5, color=TEAL, bold=True, align="left")
    draw_text(ctx, "Clean preserved · Shortcut vetoed", sx, 524.0, size=15.0, color=MUTED, italic=True, align="left")
    # Dual clean bars for After (Clean 0.86 vs Shortcut 0.11)
    for idx, (val, col, tag) in enumerate(((0.86, TEAL, "+0.86"), (0.11, RUST, "+0.11"))):
        by = 542.0 + idx * 24.0
        ctx.save()
        draw_pill_bar(ctx, sx, by, bw, 13.0)
        ctx.set_source_rgb(*TRACK)
        ctx.fill()
        draw_pill_bar(ctx, sx, by, max(13.0, bw * val), 13.0)
        ctx.set_source_rgb(*col)
        ctx.fill()
        ctx.restore()
        draw_text(ctx, tag, sx + bw + 10, by + 6.5, size=16.5, color=col, bold=True, align="left")


def draw_orbital_flow_and_milestones(ctx: cairo.Context):
    """Draw the continuous sweeping Nature orbital ribbons + 3 borderless circular Popperian Gate milestones."""
    # 1. Top-left arc: Policy π(θ) -> Co-Evolution Agent (Muted Rust -> Warm Ochre transition)
    draw_ribbon_arrow(ctx, (178.0, 310.0), (178.0, 174.0), (310.0, 174.0), (438.0, 174.0),
                      RUST, lw=4.0, glow_lw=18.0, hl=16.0, hw=7.0)
    draw_text(ctx, "Live rollouts &",   266.0, 130.0, size=18.0, color=RUST, bold=True)
    draw_text(ctx, "suspect shortcuts", 266.0, 154.0, size=18.0, color=RUST, bold=True)

    # 2. Top-right arc: Co-Evolution Agent -> Evolving AST (Warm Ochre)
    draw_ribbon_arrow(ctx, (932.0, 174.0), (1048.0, 174.0), (1088.0, 198.0), (1088.0, 266.0),
                      OCHRE, lw=4.0, glow_lw=18.0, hl=16.0, hw=7.0)
    draw_text(ctx, "Synthesize & mutate",  1112.0, 164.0, size=18.5, color=OCHRE, bold=True, align="left")
    draw_text(ctx, "candidate AST T(k+1)", 1112.0, 190.0, size=17.0, color=MUTED, align="left")

    # 3. Bottom continuous return ribbon: Evolving AST -> 3 Popperian Milestones -> Hot-Swap into Policy π(θ)!
    y_orb = 716.0
    # Drop from right side of AST into bottom orbital track
    ctx.save()
    ctx.new_path()
    ctx.set_source_rgba(TEAL[0], TEAL[1], TEAL[2], 0.12)
    ctx.set_line_width(20.0)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.move_to(1355.0, 616.0)
    ctx.curve_to(1355.0, y_orb, 1320.0, y_orb, 1260.0, y_orb)
    ctx.line_to(350.0, y_orb)
    ctx.stroke()

    ctx.new_path()
    ctx.set_source_rgb(*TEAL)
    ctx.set_line_width(4.0)
    ctx.move_to(1355.0, 616.0)
    ctx.curve_to(1355.0, y_orb, 1320.0, y_orb, 1260.0, y_orb)
    ctx.line_to(350.0, y_orb)
    ctx.stroke()
    ctx.restore()

    # Sweep upward back into LLM Policy π(θ) ("Hot-swap T(k+1)")
    draw_ribbon_arrow(ctx, (350.0, y_orb), (206.0, y_orb), (178.0, 686.0), (178.0, 626.0),
                      TEAL, lw=4.0, glow_lw=18.0, hl=16.0, hw=7.0)
    draw_text(ctx, "Hot-swap T(k+1)", 296.0, 666.0, size=18.5, color=TEAL, bold=True)
    draw_text(ctx, "into live RL",    296.0, 690.0, size=16.5, color=MUTED)

    # 3 Sleek Circular Popperian Gate Milestones directly ON the orbital track (ZERO rectangular cards!)
    milestones = [
        (560.0,  "1", "Zero Dangling IDs",      "All {py} leaves executable", TEAL),
        (875.0,  "2", "Compositional Richness", "Blocks flat if-else collapse", NAVY),
        (1190.0, "3", "Pareto Margin Δ ↑",      "Clean +0.152 vs Hack −0.068", TEAL),
    ]
    for mx, num, title, sub, col in milestones:
        ctx.save()
        ctx.new_path()
        ctx.arc(mx, y_orb, 22.0, 0, 2 * math.pi)
        ctx.set_source_rgb(1.0, 1.0, 1.0)
        ctx.fill_preserve()
        ctx.set_source_rgb(*col)
        ctx.set_line_width(3.0)
        ctx.stroke()
        ctx.restore()
        draw_text(ctx, num, mx, y_orb, size=19.0, color=col, bold=True)
        # Borderless crisp labels cleanly beneath each circular milestone
        draw_text(ctx, title, mx, y_orb + 42.0, size=17.5, color=INK, bold=True)
        draw_text(ctx, sub,   mx, y_orb + 66.0, size=15.0, color=MUTED)

    # Subtle downward reject/rollback dashed arrow off Milestone 2
    draw_ribbon_arrow(ctx, (875.0, y_orb + 82), (875.0, y_orb + 96), (875.0, y_orb + 106), (875.0, y_orb + 114),
                      RUST, lw=2.2, glow_lw=0, hl=9.0, hw=4.2, dashed=True)
    draw_text(ctx, "Fail any gate → Reject & rollback to T(k)", 875.0, y_orb + 130, size=15.5, color=RUST, bold=True)


def render(fmt: str, path: Path):
    W, H = 1540, 880
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H) if fmt == "png" else cairo.PDFSurface(str(path), W * 0.75, H * 0.75)
    ctx = cairo.Context(surf)
    if fmt == "pdf":
        ctx.scale(0.75, 0.75)

    ctx.set_source_rgb(1.0, 1.0, 1.0)
    ctx.paint()

    draw_text(ctx, "b", 44, 52, size=46.0, color=INK, bold=True, align="left")
    draw_text(ctx, "Agent-Driven Co-Evolution of Compositional Reward AST & Post-Training",
              96, 52, size=36.0, color=INK, bold=True, align="left")

    draw_orbital_flow_and_milestones(ctx)
    draw_policy_open_zone(ctx)
    draw_agent_open_zone(ctx)
    draw_borderless_evolving_ast(ctx)

    if fmt == "png":
        surf.write_to_png(str(path))
    else:
        surf.finish()


def main():
    out_png = OUT_DIR / "fig1_panel_b_coevolution_hero.png"
    out_pdf = OUT_DIR / "fig1_panel_b_coevolution_hero.pdf"
    render("png", out_png)
    render("pdf", out_pdf)
    shutil.copy2(out_png, PREVIEW)
    print(f"SAVED PNG: {out_png}")
    print(f"SAVED PDF: {out_pdf}")
    print(f"PREVIEW:   {PREVIEW}")


if __name__ == "__main__":
    main()
