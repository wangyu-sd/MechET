#!/usr/bin/env python3
"""Surgical Chemistry Upgrade for Figure 1 Panel a.

Preserves 100% of the museum-grade low-saturation Morandi artwork (`fig1_panel_a_v2_1796803348724.jpg`),
gently inpaints ONLY the AI-hallucinated molecule ink inside each glass flask & zoom lens (preserving
exact glass refraction & liquid meniscus!), and stamps 100% chemically exact RDKit Monomorine I
structures + exact curved electron-pushing arrows into every flask & zoom lens.

Outputs both 300-DPI PNG and print-ready PDF.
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
from scipy.ndimage import binary_dilation

SRC_IMG = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig1_panel_a_editorial_v4_plan_1796812133316.jpg")
OUT_DIR = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig1_20261209")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_PREVIEW = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig1_panel_a_editorial_v5_dualplan_exact_chem_preview.png")

INK = (0.14, 0.16, 0.19)
SLATE = (0.29, 0.42, 0.53)
CLAY = (0.71, 0.40, 0.33)
SAGE = (0.31, 0.48, 0.43)


def inpaint_flask_interior(arr: np.ndarray, cx: float, cy: float, rx: float, ry: float,
                           dark_thresh: float = 205.0, dilate_px: int = 3):
    """Cleanly erase ONLY molecule ink inside an elliptical flask interior using row-wise glass fill,
    preserving exact glass gradient and horizontal liquid meniscus!"""
    H, W = arr.shape[:2]
    x0, x1 = max(0, int(cx - rx)), min(W, int(cx + rx) + 1)
    y0, y1 = max(0, int(cy - ry)), min(H, int(cy + ry) + 1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    ell = ((xx - cx) / max(1.0, rx)) ** 2 + ((yy - cy) / max(1.0, ry)) ** 2 <= 1.0
    sub = arr[y0:y1, x0:x1].copy()
    lum = 0.299 * sub[:, :, 0] + 0.587 * sub[:, :, 1] + 0.114 * sub[:, :, 2]
    # Also detect ink via contrast against local row 80th percentile
    row_bg = np.percentile(sub, 82, axis=1, keepdims=True)
    diff = np.max(np.abs(sub.astype(np.float32) - row_bg.astype(np.float32)), axis=-1)
    ink = ell & ((lum < dark_thresh) | (diff > 24.0))
    if dilate_px > 0:
        ink = binary_dilation(ink, iterations=dilate_px) & ell
    # Replace each ink pixel with the smooth clean-glass median of its own row (preserves meniscus!)
    for r in range(sub.shape[0]):
        row_ink = ink[r]
        if not np.any(row_ink):
            continue
        clean = ell[r] & (~row_ink)
        if np.sum(clean) >= 6:
            fill_rgb = np.median(sub[r, clean], axis=0)
        else:
            fill_rgb = np.percentile(sub[r, ell[r]], 85, axis=0) if np.any(ell[r]) else np.array([235, 241, 246])
        sub[r, row_ink] = fill_rgb.astype(np.uint8)
    arr[y0:y1, x0:x1] = sub


def stamp_rdkit_mol(ctx: cairo.Context, smiles: str, cx: float, cy: float,
                    max_w: float, max_h: float, bond_lw: float = 3.6, muted_clay: bool = False):
    mol = Chem.MolFromSmiles(smiles)
    AllChem.Compute2DCoords(mol)
    mol = rdMolDraw2D.PrepareMolForDrawing(mol, kekulize=True, addChiralHs=False)
    conf = mol.GetConformer()
    pts = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y] for i in range(mol.GetNumAtoms())])
    span_x = max(1.6, float(pts[:, 0].max() - pts[:, 0].min()))
    span_y = max(1.3, float(pts[:, 1].max() - pts[:, 1].min()))
    hi_px = 46.0
    scale = hi_px / 1.5
    W = int(math.ceil(span_x * scale + 100))
    H = int(math.ceil(span_y * scale + 100))
    drawer = rdMolDraw2D.MolDraw2DCairo(W, H)
    opts = drawer.drawOptions()
    opts.useBWAtomPalette()
    opts.fixedBondLength = hi_px
    opts.bondLineWidth = bond_lw * 1.75
    opts.multipleBondOffset = 0.22
    opts.baseFontSize = 1.02
    opts.clearBackground = False
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    arr = np.array(Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGBA"))
    white = (arr[:, :, 0] > 246) & (arr[:, :, 1] > 246) & (arr[:, :, 2] > 246)
    arr[white, 3] = 0
    ys, xs = np.where(arr[:, :, 3] > 10)
    if len(xs) > 0:
        arr = arr[max(0, ys.min() - 4):min(H, ys.max() + 4), max(0, xs.min() - 4):min(W, xs.max() + 4)]
    nb = arr[:, :, 3] > 0
    if muted_clay:
        # Soft muted clay-brown matching the terracotta pruned flasks
        arr[nb, 0] = np.clip(arr[nb, 0] * 0.25 + 150, 0, 255).astype(np.uint8)
        arr[nb, 1] = np.clip(arr[nb, 1] * 0.25 + 105, 0, 255).astype(np.uint8)
        arr[nb, 2] = np.clip(arr[nb, 2] * 0.25 + 96,  0, 255).astype(np.uint8)
    else:
        # Refined Nature charcoal ink (#24292F) instead of harsh #000000
        arr[nb, 0] = np.clip(arr[nb, 0] * 0.82 + 34, 0, 255).astype(np.uint8)
        arr[nb, 1] = np.clip(arr[nb, 1] * 0.82 + 40, 0, 255).astype(np.uint8)
        arr[nb, 2] = np.clip(arr[nb, 2] * 0.82 + 46, 0, 255).astype(np.uint8)
    im = Image.fromarray(arr, mode="RGBA")
    fit = min(max_w / max(1, im.width), max_h / max(1, im.height))
    tw, th = max(1, int(round(im.width * fit))), max(1, int(round(im.height * fit)))
    im_r = im.resize((tw, th), Image.Resampling.LANCZOS)
    a2 = np.array(im_r)
    bgra = np.zeros((th, tw, 4), dtype=np.uint8)
    alpha = a2[:, :, 3].astype(np.float32) / 255.0
    bgra[:, :, 0] = (a2[:, :, 2] * alpha).astype(np.uint8)
    bgra[:, :, 1] = (a2[:, :, 1] * alpha).astype(np.uint8)
    bgra[:, :, 2] = (a2[:, :, 0] * alpha).astype(np.uint8)
    bgra[:, :, 3] = a2[:, :, 3]
    surf = cairo.ImageSurface.create_for_data(memoryview(bgra), cairo.FORMAT_ARGB32, tw, th)
    ctx.set_source_surface(surf, cx - tw * 0.5, cy - th * 0.5)
    ctx.paint()


def draw_bezier_arrow(ctx: cairo.Context, p0, p1, p2, p3, color=CLAY, lw: float = 3.8, hl: float = 15.0, hw: float = 5.4):
    tx, ty = p3[0] - p2[0], p3[1] - p2[1]
    L = math.hypot(tx, ty) + 1e-8
    ux, uy = tx / L, ty / L
    nx, ny = -uy, ux
    sx, sy = p3[0] - ux * (hl * 0.74), p3[1] - uy * (hl * 0.74)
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


def draw_text(ctx: cairo.Context, text: str, x: float, y: float, size: float, color=INK, bold: bool = True):
    ctx.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(size)
    ctx.set_source_rgb(*color)
    ext = ctx.text_extents(text)
    ctx.move_to(x - (ext.width * 0.5 + ext.x_bearing), y + size * 0.35)
    ctx.show_text(text)


def draw_retro_arrow(ctx: cairo.Context, x0: float, x1: float, y: float, color=SLATE, lw: float = 2.6):
    """Draw a crisp open retrosynthetic double-shaft arrow (⇒)."""
    gap = 4.2
    head = 12.0
    ctx.save()
    ctx.set_source_rgb(*color)
    ctx.set_line_width(lw)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    # Upper and lower parallel shafts
    ctx.move_to(x0, y - gap)
    ctx.line_to(x1 - head * 0.65, y - gap)
    ctx.move_to(x0, y + gap)
    ctx.line_to(x1 - head * 0.65, y + gap)
    ctx.stroke()
    # Open chevron head
    ctx.move_to(x1 - head, y - gap * 2.3)
    ctx.line_to(x1, y)
    ctx.line_to(x1 - head, y + gap * 2.3)
    ctx.stroke()
    ctx.restore()


def draw_rounded_rect(ctx: cairo.Context, x: float, y: float, w: float, h: float, r: float):
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


def draw_macro_lookahead_mini_tree(ctx: cairo.Context, x0: float, y0: float, x1: float, y1: float):
    """Draw a super-crisp Nature-grade miniature AND-OR planning tree inside the Macro half of the Thinking Bubble,
    showing the Agent looking ahead to global commercial convergence (All Stock ✓) while pruning dead-ends."""
    cx = 0.5 * (x0 + x1)
    draw_text(ctx, "Macro: Global Plan Lookahead", cx, y0 + 32.0, size=25.5, color=SAGE, bold=True)

    # Mini tree node coordinates inside [x0+24 .. x1-24, y0+64 .. y1-56]
    tx = lambda f: x0 + 26.0 + f * (x1 - x0 - 52.0)
    ty = lambda f: y0 + 62.0 + f * (y1 - y0 - 118.0)

    n_root = (tx(0.06), ty(0.56))
    n_s1   = (tx(0.32), ty(0.38))
    n_p1   = (tx(0.32), ty(0.84))   # Pruned 1
    n_i1   = (tx(0.60), ty(0.22))
    n_st1  = (tx(0.60), ty(0.56))   # Stock 1 (AND)
    n_p2   = (tx(0.60), ty(0.86))   # Pruned 2
    n_st2  = (tx(0.90), ty(0.14))   # Stock 2
    n_st3  = (tx(0.90), ty(0.42))   # Stock 3
    n_dead = (tx(0.88), ty(0.74))   # Dead-End + Backjump

    def curve(p0, p1, color, lw, dashed=False, alpha=1.0):
        ctx.save()
        ctx.set_source_rgba(color[0], color[1], color[2], alpha)
        ctx.set_line_width(lw)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        if dashed:
            ctx.set_dash([7.0, 5.0])
        mx = 0.5 * (p0[0] + p1[0])
        ctx.move_to(p0[0], p0[1])
        ctx.curve_to(mx, p0[1], mx, p1[1], p1[0], p1[1])
        ctx.stroke()
        ctx.restore()

    # Soft sage ribbon glow along the winning convergent plan
    for a, b in [(n_root, n_s1), (n_s1, n_i1), (n_s1, n_st1), (n_i1, n_st2), (n_i1, n_st3)]:
        curve(a, b, SAGE, lw=12.0, alpha=0.16)

    # Pruned dashed terracotta branches
    for a, b in [(n_root, n_p1), (n_s1, n_p2), (n_i1, n_dead)]:
        curve(a, b, CLAY, lw=2.4, dashed=True, alpha=0.80)

    # Tiny backjump arc from dead-end back to i1
    ctx.save()
    ctx.set_source_rgba(CLAY[0], CLAY[1], CLAY[2], 0.85)
    ctx.set_line_width(2.2)
    ctx.move_to(n_dead[0] - 8, n_dead[1] - 4)
    ctx.curve_to(n_dead[0] - 48, n_dead[1] - 2, n_i1[0] + 10, n_i1[1] + 44, n_i1[0] + 10, n_i1[1] + 11)
    ctx.stroke()
    ctx.restore()

    # Winning solid branches
    curve(n_root, n_s1, SAGE,  lw=3.2)
    curve(n_s1,   n_i1, SLATE, lw=3.6)
    curve(n_s1,   n_st1, SAGE, lw=3.0)
    curve(n_i1,   n_st2, SAGE, lw=3.0)
    curve(n_i1,   n_st3, SAGE, lw=3.0)

    # Draw nodes
    def dot(p, fill, stroke, r=8.5, ring=False):
        ctx.save()
        ctx.arc(p[0], p[1], r, 0, 2 * math.pi)
        ctx.set_source_rgb(*fill)
        ctx.fill_preserve()
        ctx.set_source_rgb(*stroke)
        ctx.set_line_width(2.4)
        ctx.stroke()
        if ring:
            ctx.arc(p[0], p[1], r + 4.0, 0, 2 * math.pi)
            ctx.set_source_rgba(SLATE[0], SLATE[1], SLATE[2], 0.35)
            ctx.set_line_width(1.6)
            ctx.stroke()
        ctx.restore()

    for p in (n_root, n_s1, n_i1):
        dot(p, (0.91, 0.94, 0.97), SLATE, r=8.5, ring=True)
    for p in (n_st1, n_st2, n_st3):
        dot(p, (0.87, 0.93, 0.90), SAGE, r=8.0)
        draw_text(ctx, "✓", p[0], p[1] - 0.5, size=12.0, color=SAGE, bold=True)
    for p in (n_p1, n_p2, n_dead):
        dot(p, (0.96, 0.90, 0.89), CLAY, r=7.0)
        draw_text(ctx, "×", p[0], p[1] - 0.5, size=12.5, color=CLAY, bold=True)

    # Tiny crisp micro-labels inside mini-tree
    draw_text(ctx, "Stock", n_st2[0] + 2, n_st2[1] - 18, size=15.0, color=SAGE, bold=True)
    draw_text(ctx, "AND",   0.5 * (n_i1[0] + n_st2[0]) + 4, 0.5 * (n_st2[1] + n_st3[1]), size=13.5, color=SAGE, bold=True)
    draw_text(ctx, "Prune", n_p2[0] + 36, n_p2[1] + 15, size=14.5, color=CLAY, bold=True)

    # Bottom plan-value summary
    draw_text(ctx, "All leaves Stock ✓  ·  V_plan = +0.92", cx, y1 - 24.0, size=20.5, color=SAGE, bold=True)


def draw_dual_scale_thinking_bubble(ctx: cairo.Context, x0: float, y0: float, x1: float, y1: float):
    """Draw the EXTRA-LARGE crisp vector Dual-Scale (Micro + Macro) Thinking Bubble."""
    w, h = x1 - x0, y1 - y0
    r = 26.0
    # Soft subtle Morandi drop shadow
    for off, alpha in ((8.0, 0.04), (4.0, 0.06)):
        ctx.save()
        draw_rounded_rect(ctx, x0, y0 + off, w, h, r)
        ctx.set_source_rgba(0.15, 0.22, 0.30, alpha)
        ctx.fill()
        ctx.restore()
    # Crisp white bubble body + slate-blue editorial outline
    ctx.save()
    draw_rounded_rect(ctx, x0, y0, w, h, r)
    ctx.set_source_rgb(1.0, 1.0, 1.0)
    ctx.fill_preserve()
    ctx.set_source_rgb(*SLATE)
    ctx.set_line_width(3.2)
    ctx.stroke()
    ctx.restore()

    # Split: Left 61% = Micro Retro Electronic Flow, Right 39% = Macro Global Plan Lookahead
    x_div = x0 + w * 0.605
    ctx.save()
    ctx.set_source_rgba(0.29, 0.42, 0.53, 0.26)
    ctx.set_line_width(2.0)
    ctx.set_dash([6.0, 5.0])
    ctx.move_to(x_div, y0 + 22.0)
    ctx.line_to(x_div, y1 - 22.0)
    ctx.stroke()
    ctx.restore()

    # --- LEFT HALF: Micro Retro Electronic Flow (2e-) ---
    cx_l = 0.5 * (x0 + x_div)
    cy = 0.5 * (y0 + y1) + 4.0
    draw_text(ctx, "Micro: Retro Electronic Flow (2e⁻)", cx_l, y0 + 32.0, size=26.0, color=SLATE, bold=True)

    mol_t = Chem.MolFromSmiles("CCCCC1CC[C@@H]2CCC[C@H](C)N12")
    AllChem.Compute2DCoords(mol_t)
    mol_t = rdMolDraw2D.PrepareMolForDrawing(mol_t, kekulize=True, addChiralHs=False)
    i_bu, i_ring = 3, 4
    conf_t = mol_t.GetConformer()
    pts_t = np.array([[conf_t.GetAtomPosition(i).x, conf_t.GetAtomPosition(i).y] for i in range(mol_t.GetNumAtoms())])
    v_bond = pts_t[i_ring] - pts_t[i_bu]
    ang = -math.atan2(v_bond[1], v_bond[0])
    ca, sa = math.cos(ang), math.sin(ang)
    c_t = np.mean(pts_t, axis=0)
    pts_t = (pts_t - c_t) @ np.array([[ca, -sa], [sa, ca]]).T + c_t
    for i in range(mol_t.GetNumAtoms()):
        conf_t.SetAtomPosition(i, (float(pts_t[i, 0]), float(pts_t[i, 1]), 0.0))

    Wl, Hl = 295, 148
    dl = rdMolDraw2D.MolDraw2DCairo(Wl, Hl)
    ol = dl.drawOptions()
    ol.useBWAtomPalette()
    ol.fixedBondLength = 24.5
    ol.bondLineWidth = 4.6
    ol.baseFontSize = 1.00
    ol.clearBackground = False
    ol.prepareMolsBeforeDrawing = False
    dl.DrawMolecule(mol_t)
    dl.FinishDrawing()
    arr_l = np.array(Image.open(io.BytesIO(dl.GetDrawingText())).convert("RGBA"))
    white = (arr_l[:, :, 0] > 246) & (arr_l[:, :, 1] > 246) & (arr_l[:, :, 2] > 246)
    arr_l[white, 3] = 0
    nb = arr_l[:, :, 3] > 0
    arr_l[nb, 0] = np.clip(arr_l[nb, 0] * 0.80 + 30, 0, 255).astype(np.uint8)
    arr_l[nb, 1] = np.clip(arr_l[nb, 1] * 0.80 + 36, 0, 255).astype(np.uint8)
    arr_l[nb, 2] = np.clip(arr_l[nb, 2] * 0.80 + 42, 0, 255).astype(np.uint8)
    bgra_l = np.zeros((Hl, Wl, 4), dtype=np.uint8)
    a_l = arr_l[:, :, 3].astype(np.float32) / 255.0
    bgra_l[:, :, 0] = (arr_l[:, :, 2] * a_l).astype(np.uint8)
    bgra_l[:, :, 1] = (arr_l[:, :, 1] * a_l).astype(np.uint8)
    bgra_l[:, :, 2] = (arr_l[:, :, 0] * a_l).astype(np.uint8)
    bgra_l[:, :, 3] = arr_l[:, :, 3]
    surf_l = cairo.ImageSurface.create_for_data(memoryview(bgra_l), cairo.FORMAT_ARGB32, Wl, Hl)

    ox_l, oy_l = x0 + 54.0, cy - Hl * 0.5 + 2.0
    ctx.set_source_surface(surf_l, ox_l, oy_l)
    ctx.paint()

    p_bu = np.array([ox_l + float(dl.GetDrawCoords(i_bu).x), oy_l + float(dl.GetDrawCoords(i_bu).y)])
    p_ring = np.array([ox_l + float(dl.GetDrawCoords(i_ring).x), oy_l + float(dl.GetDrawCoords(i_ring).y)])
    p_iodide = np.array([p_bu[0] - 48.0, p_bu[1] - 38.0])
    draw_text(ctx, "I⁻", p_iodide[0], p_iodide[1], size=27.0, color=CLAY, bold=True)
    p0 = p_iodide + np.array([16.0, 2.0])
    p3 = p_bu + np.array([-4.0, -8.0])
    draw_bezier_arrow(ctx, p0, p0 + np.array([25.0, -9.0]), p3 + np.array([-11.0, -22.0]), p3,
                      color=CLAY, lw=3.8, hl=12.5, hw=4.6)

    mid_cc = 0.5 * (p_bu + p_ring)
    s0 = mid_cc + np.array([0.0, -6.0])
    s3 = p_ring + np.array([-3.0, -12.0])
    draw_bezier_arrow(ctx, s0, s0 + np.array([3.0, -28.0]), s3 + np.array([-10.0, -28.0]), s3,
                      color=SAGE, lw=3.6, hl=12.0, hw=4.4)

    ax0, ax1 = cx_l - 34.0, cx_l + 24.0
    draw_retro_arrow(ctx, ax0, ax1, cy + 2.0, color=SLATE, lw=3.5)
    draw_text(ctx, "2e⁻", 0.5 * (ax0 + ax1) - 2.0, cy - 20.0, size=21.5, color=CLAY, bold=True)

    stamp_rdkit_mol(ctx, "C[C@H]1CCC[C@H]2CC[CH-]N21", cx_l + 122.0, cy + 6.0, max_w=162, max_h=112, bond_lw=4.8)
    draw_text(ctx, "+", cx_l + 216.0, cy + 6.0, size=27.0, color=INK, bold=True)
    stamp_rdkit_mol(ctx, "CCCCI", cx_l + 286.0, cy + 6.0, max_w=116, max_h=82, bond_lw=4.8)

    draw_text(ctx, "Δm = Δq = Δe⁻ = 0   ·   Valid elementary step ✓", cx_l, y1 - 24.0, size=20.5, color=SLATE, bold=True)

    # --- RIGHT HALF: Macro Global Plan Lookahead ---
    draw_macro_lookahead_mini_tree(ctx, x_div, y0, x1, y1)


def main():
    im = Image.open(SRC_IMG).convert("RGB")
    # Upscale 2x smoothly so stamped RDKit molecules & arrows are 300+ DPI razor-sharp!
    S = 2.0
    W, H = int(im.width * S), int(im.height * S)
    im2 = im.resize((W, H), Image.Resampling.LANCZOS)
    arr = np.array(im2)

    # 1. All 10 glass bulbs in editorial_v4_plan are already 100% clean translucent glass!
    flask_specs = [
        # (cx_orig, cy_orig, mol_w, mol_h, smiles, muted_clay)
        (143.0,  516.0, 118,  86, "CCCCC1CC[C@@H]2CCC[C@H](C)N12",                  False),  # Target: Monomorine I
        (406.0,  434.0, 122,  88, "C[C@H]1CCC[C@H]2CC[CH-]N21",                     False),  # S1: alpha-Carbanion
        (671.0,  349.0, 120,  86, "C[C@H]1CCC[C@H]2CCCN21",                         False),  # Int-1: Indolizidine
        (935.0,  295.0, 120,  86, "C[C@H](CCC[C@H]1CCCN1)OS(C)(=O)=O",              False),  # Int-2: Amino-Mesylate
        (1200.0, 224.0,  84,  64, "CC(C)(C)OC(=O)N1CCC[C@@H]1C=O",                  False),  # Stock A: Boc-L-Prolinal
        (1200.0, 382.0,  76,  58, "CS(=O)(=O)Cl",                                   False),  # MsCl (In Stock)
        (668.0,  488.0,  74,  52, "CCCCI",                                          False),  # n-BuI (In Stock)
        (408.0,  594.0,  68,  50, "C[C@H]1CCC[C@H]2CCC(=O)N21",                     True),   # Pruned 1: Over-add.
        (671.0,  624.0,  68,  50, "CCCCC1C=C[C@@H]2CCC[C@H](C)N12",                 True),   # Pruned 2: Unselective
        (935.0,  462.0,  68,  50, "CC(C)(C)OC(=O)N1CCC[C@@H]1CCC=C",                True),   # Pruned 3: Dead-End
    ]

    # Cleanly erase:
    # (a) bottom depth ruler (y >= 678)
    arr[int(678 * S):, :] = 255
    # (b) old smaller thought bubble (preserving • ○ dots & pointer!)
    arr[int(104 * S):int(241 * S), int(226 * S):int(662 * S)] = 255
    # (c) ONLY the black text "flow: 2e-" (strictly above the blue ribbon, zero ribbon clipping!)
    sub_f1 = arr[int(325 * S):int(350 * S), int(498 * S):int(610 * S)]
    is_black1 = (sub_f1[:, :, 0].astype(int) < 160) & (np.abs(sub_f1[:, :, 0].astype(int) - sub_f1[:, :, 2].astype(int)) < 25)
    is_black1 = binary_dilation(is_black1, iterations=2)
    sub_f1[is_black1] = 255
    # (d) ONLY the black text "flow (clash)" (preserving 100% of the terracotta dashed curve!)
    sub_f2 = arr[int(548 * S):int(606 * S), int(506 * S):int(596 * S)]
    is_black2 = (sub_f2[:, :, 0].astype(int) < 155) & ((sub_f2[:, :, 0].astype(int) - sub_f2[:, :, 2].astype(int)) < 25)
    is_black2 = binary_dilation(is_black2, iterations=2)
    sub_f2[is_black2] = 255

    # Convert RGB background to Cairo BGRA surface (trimmed slightly at bottom after removing ruler)
    H_out = int(702 * S)
    arr = arr[:H_out, :, :]
    bgra = np.zeros((H_out, W, 4), dtype=np.uint8)
    bgra[:, :, 0] = arr[:, :, 2]
    bgra[:, :, 1] = arr[:, :, 1]
    bgra[:, :, 2] = arr[:, :, 0]
    bgra[:, :, 3] = 255
    bg_surf = cairo.ImageSurface.create_for_data(memoryview(bgra), cairo.FORMAT_ARGB32, W, H_out)

    out_png = OUT_DIR / "fig1_panel_a_editorial_v5_dualplan_exact_chem.png"
    out_pdf = OUT_DIR / "fig1_panel_a_editorial_v5_dualplan_exact_chem.pdf"
    for fmt, path in (("png", out_png), ("pdf", out_pdf)):
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H_out) if fmt == "png" else cairo.PDFSurface(str(path), W * 0.75, H_out * 0.75)
        ctx = cairo.Context(surf)
        if fmt == "pdf":
            ctx.scale(0.75, 0.75)
        ctx.set_source_surface(bg_surf, 0, 0)
        ctx.paint()

        # 2. Stamp 100% chemically exact, EXTRA-BOLD RDKit Monomorine I route molecules inside every flask!
        for cx, cy, mw, mh, smi, is_clay in flask_specs:
            stamp_rdkit_mol(ctx, smi, cx * S, cy * S, max_w=mw, max_h=mh,
                            bond_lw=(4.8 if not is_clay else 4.2), muted_clay=is_clay)

        # 3. Replace "flow: 2e-" -> "retro electronic flow" & "flow (clash)" -> "retro electronic flow (clash)"
        draw_text(ctx, "retro electronic flow", 522.0 * S, 333.0 * S, size=29.5, color=INK, bold=True)
        draw_text(ctx, "retro electronic", 514.0 * S, 566.0 * S, size=22.5, color=INK, bold=True)
        draw_text(ctx, "flow (clash)",     514.0 * S, 591.0 * S, size=21.5, color=INK, bold=False)

        # 4. Draw EXTRA-LARGE Vector Dual-Scale (Micro Retro Electronic Flow + Macro Global Plan Lookahead) Thinking Bubble!
        draw_dual_scale_thinking_bubble(ctx, 230.0 * S, 96.0 * S, 848.0 * S, 242.0 * S)

        if fmt == "png":
            surf.write_to_png(str(path))
        else:
            surf.finish()

    shutil.copy2(out_png, ARTIFACT_PREVIEW)
    print(f"SAVED PNG: {out_png}")
    print(f"SAVED PDF: {out_pdf}")
    print(f"PREVIEW:   {ARTIFACT_PREVIEW}")


if __name__ == "__main__":
    main()
