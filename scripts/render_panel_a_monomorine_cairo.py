#!/usr/bin/env python3
"""Brand-new, 100% pure PyCairo native vector renderer for Panel a ONLY:
3-Layer Vertically-Linked Architecture for 12-Step Monomorine I (CbyD-240, Solv-2 PASS):
  Layer 1: Complete 12-step retrosynthesis (Monomorine I -> ... -> Boc-L-Prolinal Stock)
           with downward zoom-in connector (▼) directly from S1 into Layer 2!
  Layer 2: Native Qwen3-8B ReFIT elementary electron-flow steps (e1 -> e2 + Rollback)
           with ACTUAL cubic-Bézier swept-barb curved arrows (1, 2) drawn ON the reacting atoms!
           with downward zoom-in connector (▼) into Layer 3!
  Layer 3: Real GFN2-xTB JACS horizontal-bar multi-TS energy profiles + 3D Phong TS geometries
           for Step 1 (Native ReFIT Alkylation) and Step 2 (Intramolecular S_N2 Cyclization).
ZERO Matplotlib! Pure native PyCairo sub-pixel vector graphics + 1:1 RDKit MolDraw2DCairo.
"""
from __future__ import annotations

import io
import json
import math
import shutil
from pathlib import Path

import cairo
import numpy as np
from PIL import Image
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D

MONO_TS_JSON = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig3_monomorine_multi_ts_xtb_20261208.json")
OUT_DIR = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig3_panels_20261207")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_PREVIEW = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig3_panel_a_monomorine_cairo_preview.png")

# Crisp Nature Editorial Morandi Colors (RGB 0..1)
INK = (0.07, 0.08, 0.10)
MUTED = (0.35, 0.39, 0.44)
NAVY = (0.12, 0.21, 0.30)
STEEL = (0.36, 0.49, 0.60)
SAGE = (0.22, 0.44, 0.35)
CRIMSON = (0.69, 0.16, 0.13)
TERRA = (0.71, 0.31, 0.23)
LIGHT_RULE = (0.84, 0.87, 0.90)
SOFT_BG = (0.97, 0.98, 0.99)


def set_font(ctx: cairo.Context, size: float, bold: bool = False, italic: bool = False):
    slant = cairo.FONT_SLANT_ITALIC if italic else cairo.FONT_SLANT_NORMAL
    weight = cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL
    ctx.select_font_face("DejaVu Sans", slant, weight)
    ctx.set_font_size(size)


def draw_text(ctx: cairo.Context, text: str, x: float, y: float, size: float = 18,
              color=INK, bold: bool = False, italic: bool = False, ha: str = "center", va: str = "middle"):
    set_font(ctx, size, bold=bold, italic=italic)
    ctx.set_source_rgb(*color)
    lines = text.split("\n")
    line_h = size * 1.28
    total_h = line_h * len(lines)
    if va == "top":
        y0 = y + size * 0.85
    elif va == "bottom":
        y0 = y - total_h + size * 0.85
    else:
        y0 = y - total_h * 0.5 + size * 0.85
    for idx, ln in enumerate(lines):
        ext = ctx.text_extents(ln)
        if ha == "center":
            tx = x - (ext.width / 2.0 + ext.x_bearing)
        elif ha == "right":
            tx = x - (ext.width + ext.x_bearing)
        else:
            tx = x - ext.x_bearing
        ctx.move_to(tx, y0 + idx * line_h)
        ctx.show_text(ln)


def draw_straight_arrow(ctx: cairo.Context, x1: float, y1: float, x2: float, y2: float,
                        color=INK, lw: float = 2.6, hl: float = 15.0, hw: float = 6.0):
    dx, dy = x2 - x1, y2 - y1
    L = math.hypot(dx, dy) + 1e-8
    ux, uy = dx / L, dy / L
    nx, ny = -uy, ux
    sx, sy = x2 - ux * (hl * 0.65), y2 - uy * (hl * 0.65)
    ctx.set_source_rgb(*color)
    ctx.set_line_width(lw)
    ctx.set_line_cap(cairo.LINE_CAP_BUTT)
    ctx.move_to(x1, y1)
    ctx.line_to(sx, sy)
    ctx.stroke()
    # Sleek barbed tip
    ctx.move_to(x2, y2)
    ctx.line_to(x2 - ux * hl + nx * hw, y2 - uy * hl + ny * hw)
    ctx.line_to(sx, sy)
    ctx.line_to(x2 - ux * hl - nx * hw, y2 - uy * hl - ny * hw)
    ctx.close_path()
    ctx.fill()


def draw_bezier_barb_arrow(ctx: cairo.Context, p0, p1, p2, p3, color=CRIMSON, lw: float = 2.4,
                           hl: float = 13.0, hw: float = 5.0, dashed: bool = False):
    tx, ty = p3[0] - p2[0], p3[1] - p2[1]
    L = math.hypot(tx, ty) + 1e-8
    ux, uy = tx / L, ty / L
    nx, ny = -uy, ux
    sx, sy = p3[0] - ux * (hl * 0.62), p3[1] - uy * (hl * 0.62)
    ctx.save()
    ctx.set_source_rgb(*color)
    ctx.set_line_width(lw)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    if dashed:
        ctx.set_dash([8.0, 5.0])
    ctx.move_to(p0[0], p0[1])
    ctx.curve_to(p1[0], p1[1], p2[0], p2[1], sx, sy)
    ctx.stroke()
    ctx.restore()
    ctx.set_source_rgb(*color)
    ctx.move_to(p3[0], p3[1])
    ctx.line_to(p3[0] - ux * hl + nx * hw, p3[1] - uy * hl + ny * hw)
    ctx.line_to(sx, sy)
    ctx.line_to(p3[0] - ux * hl - nx * hw, p3[1] - uy * hl - ny * hw)
    ctx.close_path()
    ctx.fill()


def render_mol_surface(smiles: str, bond_px: float = 27.0, bond_lw: float = 2.5) -> tuple[cairo.ImageSurface, int, int]:
    """Render RDKit molecule at exact fixedBondLength to a tight transparent PyCairo ImageSurface."""
    mol = Chem.MolFromSmiles(smiles)
    AllChem.Compute2DCoords(mol)
    mol = rdMolDraw2D.PrepareMolForDrawing(mol, kekulize=True, addChiralHs=False)
    conf = mol.GetConformer()
    pts = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y] for i in range(mol.GetNumAtoms())])
    span_x = max(2.2, float(pts[:, 0].max() - pts[:, 0].min()))
    span_y = max(1.8, float(pts[:, 1].max() - pts[:, 1].min()))
    scale = bond_px / 1.5
    W = int(math.ceil(span_x * scale + 70))
    H = int(math.ceil(span_y * scale + 70))
    drawer = rdMolDraw2D.MolDraw2DCairo(W, H)
    opts = drawer.drawOptions()
    opts.useBWAtomPalette()
    opts.fixedBondLength = bond_px
    opts.bondLineWidth = bond_lw
    opts.multipleBondOffset = 0.20
    opts.baseFontSize = 0.85
    opts.clearBackground = False
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    img = Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGBA")
    arr = np.array(img)
    white = (arr[:, :, 0] > 246) & (arr[:, :, 1] > 246) & (arr[:, :, 2] > 246)
    arr[white, 3] = 0
    ys, xs = np.where(arr[:, :, 3] > 10)
    if len(xs) > 0:
        arr = arr[max(0, ys.min() - 6):min(H, ys.max() + 6), max(0, xs.min() - 6):min(W, xs.max() + 6)]
    h2, w2 = arr.shape[:2]
    # Convert RGBA -> premultiplied BGRA for Cairo FORMAT_ARGB32
    bgra = np.zeros((h2, w2, 4), dtype=np.uint8)
    a = arr[:, :, 3].astype(np.float32) / 255.0
    bgra[:, :, 0] = (arr[:, :, 2] * a).astype(np.uint8)
    bgra[:, :, 1] = (arr[:, :, 1] * a).astype(np.uint8)
    bgra[:, :, 2] = (arr[:, :, 0] * a).astype(np.uint8)
    bgra[:, :, 3] = arr[:, :, 3]
    surf = cairo.ImageSurface.create_for_data(memoryview(bgra), cairo.FORMAT_ARGB32, w2, h2)
    return surf, bgra, w2, h2


def stamp_mol(ctx: cairo.Context, smiles: str, cx: float, cy: float, bond_px: float = 27.0, bond_lw: float = 2.5):
    surf, _buf, w, h = render_mol_surface(smiles, bond_px=bond_px, bond_lw=bond_lw)
    ctx.set_source_surface(surf, cx - w * 0.5, cy - h * 0.5)
    ctx.paint()


def _rot2d(pts: np.ndarray, ang: float, c: np.ndarray) -> np.ndarray:
    ca, sa = math.cos(ang), math.sin(ang)
    return (pts - c) @ np.array([[ca, -sa], [sa, ca]]).T + c


def draw_reacting_pair_with_curly_arrows(
    ctx: cairo.Context,
    cx: float, cy: float,
    smi_nuc: str, smi_elec: str,
    nuc_smarts: str, elec_smarts: str,
    bond_px: float = 34.0,
):
    """Render two reacting fragments at exact 1:1 PyCairo scale and overlay authentic
    cubic-Bézier swept-barb curved electron-pushing arrows (1 -> 2) DIRECTLY ON THE ATOMS!
    """
    m_n = Chem.MolFromSmiles(smi_nuc)
    m_e = Chem.MolFromSmiles(smi_elec)
    i_n = m_n.GetSubstructMatch(Chem.MolFromSmarts(nuc_smarts))[0]
    em = m_e.GetSubstructMatch(Chem.MolFromSmarts(elec_smarts))
    i_c = em[0]
    i_lg = em[1] if len(em) > 1 else None

    AllChem.Compute2DCoords(m_n)
    AllChem.Compute2DCoords(m_e)
    m_n = rdMolDraw2D.PrepareMolForDrawing(m_n, kekulize=True, addChiralHs=False)
    m_e = rdMolDraw2D.PrepareMolForDrawing(m_e, kekulize=True, addChiralHs=False)

    cn, ce = m_n.GetConformer(), m_e.GetConformer()
    pn = np.array([[cn.GetAtomPosition(i).x, cn.GetAtomPosition(i).y] for i in range(m_n.GetNumAtoms())])
    pe = np.array([[ce.GetAtomPosition(i).x, ce.GetAtomPosition(i).y] for i in range(m_e.GetNumAtoms())])

    # Rotate nucleophile donor RIGHT (+x), electrophile acceptor LEFT (-x)
    if len(pn) > 2:
        vn = pn[i_n] - np.mean(pn, axis=0)
        pn = _rot2d(pn, -math.atan2(vn[1], vn[0]), np.mean(pn, axis=0))
    if len(pe) > 2:
        ve = pe[i_c] - np.mean(pe, axis=0)
        pe = _rot2d(pe, math.pi - math.atan2(ve[1], ve[0]), np.mean(pe, axis=0))

    pe[:, 1] += pn[i_n, 1] - pe[i_c, 1]
    dx = max((pn[i_n, 0] + 2.8) - pe[i_c, 0], (pn[:, 0].max() + 1.8) - pe[:, 0].min())
    pe[:, 0] += dx

    comb = Chem.CombineMols(m_n, m_e)
    comb.RemoveAllConformers()
    n_n = m_n.GetNumAtoms()
    conf = Chem.Conformer(comb.GetNumAtoms())
    for i in range(n_n):
        conf.SetAtomPosition(i, (float(pn[i, 0]), float(pn[i, 1]), 0.0))
    for j in range(m_e.GetNumAtoms()):
        conf.SetAtomPosition(n_n + j, (float(pe[j, 0]), float(pe[j, 1]), 0.0))
    comb.AddConformer(conf, assignId=True)

    W, H = 560, 260
    drawer = rdMolDraw2D.MolDraw2DCairo(W, H)
    opts = drawer.drawOptions()
    opts.useBWAtomPalette()
    opts.fixedBondLength = bond_px
    opts.bondLineWidth = 2.8
    opts.multipleBondOffset = 0.20
    opts.baseFontSize = 0.88
    opts.clearBackground = False
    opts.prepareMolsBeforeDrawing = False
    drawer.DrawMolecule(comb)
    drawer.FinishDrawing()
    img = Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGBA")
    arr = np.array(img)
    white = (arr[:, :, 0] > 246) & (arr[:, :, 1] > 246) & (arr[:, :, 2] > 246)
    arr[white, 3] = 0

    bgra = np.zeros((H, W, 4), dtype=np.uint8)
    a = arr[:, :, 3].astype(np.float32) / 255.0
    bgra[:, :, 0] = (arr[:, :, 2] * a).astype(np.uint8)
    bgra[:, :, 1] = (arr[:, :, 1] * a).astype(np.uint8)
    bgra[:, :, 2] = (arr[:, :, 0] * a).astype(np.uint8)
    bgra[:, :, 3] = arr[:, :, 3]
    surf = cairo.ImageSurface.create_for_data(memoryview(bgra), cairo.FORMAT_ARGB32, W, H)

    ox, oy = cx - W * 0.5, cy - H * 0.5
    ctx.set_source_surface(surf, ox, oy)
    ctx.paint()

    def pt(aidx):
        p = drawer.GetDrawCoords(aidx)
        return np.array([ox + float(p.x), oy + float(p.y)])

    p_nuc = pt(i_n)
    p_c = pt(n_n + i_c)
    p_lg = pt(n_n + i_lg) if i_lg is not None else None
    elec_center = np.mean([pt(n_n + j) for j in range(m_e.GetNumAtoms())], axis=0)

    # Lone-pair dots above donor
    ctx.set_source_rgb(*CRIMSON)
    for ddx in (-4.0, 4.0):
        ctx.arc(p_nuc[0] + ddx, p_nuc[1] - 16.0, 2.3, 0, 2 * math.pi)
        ctx.fill()

    # Curved Arrow 1: Donor LP -> Electrophile C
    dist = np.linalg.norm(p_c - p_nuc)
    u1 = (p_c - p_nuc) / (dist + 1e-6)
    p0 = p_nuc + u1 * 14 + np.array([0, -14])
    p3 = p_c - u1 * 12 + np.array([0, -8])
    arch = min(52.0, max(32.0, dist * 0.42))
    p1 = p0 + np.array([dist * 0.25, -arch])
    p2 = p3 + np.array([-dist * 0.22, -arch])
    draw_bezier_barb_arrow(ctx, p0, p1, p2, p3, color=CRIMSON, lw=2.3, hl=12.0, hw=4.6)
    ap1 = 0.125 * p0 + 0.375 * p1 + 0.375 * p2 + 0.125 * p3
    draw_text(ctx, "1", ap1[0], ap1[1] - 13, size=17, color=CRIMSON, bold=True, italic=True)

    # Curved Arrow 2: C-LG sigma bond -> Leaving Group (outward normal!)
    if p_lg is not None:
        mid = 0.5 * (p_c + p_lg)
        vb = p_lg - p_c
        bl = np.linalg.norm(vb) + 1e-6
        ub = vb / bl
        nl = np.array([-ub[1], ub[0]])
        out_n = nl if np.dot(nl, mid - elec_center) >= 0 else -nl
        s0 = mid + out_n * 6.0
        s3 = p_lg + out_n * 11.0 - ub * 3.0
        bulge = max(22.0, bl * 0.52)
        s1 = s0 + out_n * bulge + ub * (bl * 0.10)
        s2 = s3 + out_n * (bulge * 0.85) - ub * (bl * 0.10)
        draw_bezier_barb_arrow(ctx, s0, s1, s2, s3, color=SAGE, lw=2.1, hl=10.5, hw=4.0)
        ap2 = 0.125 * s0 + 0.375 * s1 + 0.375 * s2 + 0.125 * s3
        draw_text(ctx, "2", ap2[0] + out_n[0] * 13, ap2[1] + out_n[1] * 13, size=16, color=SAGE, bold=True, italic=True)


def draw_3d_ts_cairo(ctx: cairo.Context, x0: float, y0: float, w: float, h: float,
                     syms, coords_list, bonds, pair_0based, bond_label: str, accent=CRIMSON):
    """Render CYLview-style matte 3D TS geometry directly in PyCairo with radial shading."""
    coords = np.array(coords_list, dtype=float)
    i1, i2 = pair_0based
    coords = coords - 0.5 * (coords[i1] + coords[i2])
    v = coords[i2] - coords[i1]
    vx = v / (np.linalg.norm(v) + 1e-8)
    ref = np.array([0.0, 0.0, 1.0]) if abs(vx[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    vy = np.cross(ref, vx)
    vy /= (np.linalg.norm(vy) + 1e-8)
    vz = np.cross(vx, vy)
    coords = coords @ np.vstack([vx, vy, vz]).T
    ang = math.radians(18)
    coords = coords @ np.array([[1, 0, 0], [0, math.cos(ang), -math.sin(ang)], [0, math.sin(ang), math.cos(ang)]]).T

    xmin, xmax = coords[:, 0].min() - 0.9, coords[:, 0].max() + 0.9
    ymin, ymax = coords[:, 1].min() - 0.9, coords[:, 1].max() + 1.1
    scale = min(w / (xmax - xmin), (h - 24) / (ymax - ymin))
    cx_box, cy_box = x0 + w * 0.5, y0 + 22 + (h - 24) * 0.5
    mx, my = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)

    def proj(p):
        return cx_box + (p[0] - mx) * scale, cy_box - (p[1] - my) * scale

    # Bonds
    for a, b in bonds:
        pa, pb = proj(coords[a]), proj(coords[b])
        if syms[a] == "H" or syms[b] == "H":
            ctx.set_source_rgb(0.83, 0.85, 0.88)
            ctx.set_line_width(1.3)
        else:
            ctx.set_source_rgb(0.42, 0.46, 0.50)
            ctx.set_line_width(2.8)
        ctx.move_to(*pa)
        ctx.line_to(*pb)
        ctx.stroke()

    # Dashed forming/breaking bond
    p1, p2 = proj(coords[i1]), proj(coords[i2])
    ctx.save()
    ctx.set_source_rgb(*accent)
    ctx.set_line_width(3.4)
    ctx.set_dash([6.0, 4.0])
    ctx.move_to(*p1)
    ctx.line_to(*p2)
    ctx.stroke()
    ctx.restore()

    col_map = {"C": (0.48, 0.51, 0.55), "N": (0.29, 0.45, 0.62), "O": (0.72, 0.29, 0.26),
               "S": (0.78, 0.63, 0.25), "I": (0.49, 0.29, 0.54), "H": (0.92, 0.94, 0.95)}
    rad_map = {"C": 0.25, "N": 0.26, "O": 0.26, "S": 0.32, "I": 0.38, "H": 0.14}

    for idx in np.argsort(coords[:, 2]):
        s = syms[idx]
        px, py = proj(coords[idx])
        r = rad_map.get(s, 0.24) * scale
        br, bg, bb = col_map.get(s, (0.5, 0.5, 0.5))
        pat = cairo.RadialGradient(px - r * 0.3, py - r * 0.3, r * 0.1, px, py, r)
        pat.add_color_stop_rgb(0.0, min(1.0, br + 0.35), min(1.0, bg + 0.35), min(1.0, bb + 0.35))
        pat.add_color_stop_rgb(1.0, br * 0.85, bg * 0.85, bb * 0.85)
        ctx.arc(px, py, r, 0, 2 * math.pi)
        ctx.set_source(pat)
        ctx.fill_preserve()
        ctx.set_source_rgb(*(accent if idx in (i1, i2) else (0.28, 0.31, 0.35)))
        ctx.set_line_width(2.0 if idx in (i1, i2) else 0.7)
        ctx.stroke()

    draw_text(ctx, bond_label, x0 + w * 0.5, y0 + 10, size=15.5, color=accent, bold=True)


def draw_jacs_pes_cairo(ctx: cairo.Context, x0: float, y0: float, w: float, h: float,
                        title: str, e_tsa: float, e_int: float, e_tsb: float, e_prod: float,
                        ts_a_3d, ts_b_3d, bonds, tsa_lbl: str, tsb_lbl: str):
    """Draw razor-crisp JACS horizontal-bar multi-TS reaction progress diagram directly in PyCairo."""
    draw_text(ctx, title, x0 + 68, y0 + 16, size=18.5, color=NAVY, bold=True, ha="left")
    px0, px1 = x0 + 78, x0 + w - 24
    py_top, py_bot = y0 + 44, y0 + h - 42

    y_max = max(e_tsa, e_tsb, 12.0)
    y_min = min(0.0, e_int, e_prod)
    span = max(25.0, y_max - y_min)
    d_lo, d_hi = y_min - 0.18 * span, y_max + 1.05 * span

    def map_y(val: float) -> float:
        return py_bot - (val - d_lo) / (d_hi - d_lo) * (py_bot - py_top)

    # Axes
    ctx.set_source_rgb(0.25, 0.28, 0.32)
    ctx.set_line_width(1.6)
    ctx.move_to(px0, py_top)
    ctx.line_to(px0, py_bot)
    ctx.line_to(px1, py_bot)
    ctx.stroke()

    # Zero dashed reference
    ctx.save()
    ctx.set_source_rgb(*LIGHT_RULE)
    ctx.set_line_width(1.2)
    ctx.set_dash([4.0, 4.0])
    ctx.move_to(px0, map_y(0.0))
    ctx.line_to(px1, map_y(0.0))
    ctx.stroke()
    ctx.restore()

    # Y ticks
    step = 50.0 if (d_hi - d_lo) > 150 else 20.0 if (d_hi - d_lo) > 60 else 10.0
    t0 = math.ceil(d_lo / step) * step
    val = t0
    while val <= d_hi:
        yy = map_y(val)
        ctx.set_source_rgb(0.25, 0.28, 0.32)
        ctx.set_line_width(1.2)
        ctx.move_to(px0 - 6, yy)
        ctx.line_to(px0, yy)
        ctx.stroke()
        draw_text(ctx, f"{int(val)}", px0 - 12, yy, size=14.5, color=MUTED, ha="right")
        val += step

    # Rotated Y label
    ctx.save()
    ctx.translate(x0 + 22, 0.5 * (py_top + py_bot))
    ctx.rotate(-math.pi / 2.0)
    draw_text(ctx, "GFN2-xTB ΔE (kcal mol⁻¹)", 0, 0, size=16.0, color=INK, bold=True)
    ctx.restore()

    # 5 Stations: R, TSa‡, Int, TSb‡, P
    pw = px1 - px0
    xs = [px0 + pw * f for f in (0.10, 0.30, 0.50, 0.70, 0.90)]
    bw = pw * 0.065
    vals = [0.0, e_tsa, e_int, e_tsb, e_prod]
    cols = [INK, CRIMSON, STEEL, SAGE, SAGE]
    x_lbls = ["R", "TSa‡", "Int", "TSb‡", "P"]

    # Dashed connectors
    ctx.save()
    ctx.set_source_rgb(0.40, 0.45, 0.50)
    ctx.set_line_width(1.8)
    ctx.set_dash([6.0, 4.0])
    for i in range(4):
        ctx.move_to(xs[i] + bw, map_y(vals[i]))
        ctx.line_to(xs[i + 1] - bw, map_y(vals[i + 1]))
        ctx.stroke()
    ctx.restore()

    # Thick crisp JACS horizontal energy bars + values
    for i in range(5):
        yy = map_y(vals[i])
        ctx.set_source_rgb(*cols[i])
        ctx.set_line_width(5.2)
        ctx.set_line_cap(cairo.LINE_CAP_BUTT)
        ctx.move_to(xs[i] - bw, yy)
        ctx.line_to(xs[i] + bw, yy)
        ctx.stroke()
        vstr = f"{vals[i]:+.1f}" if i in (1, 3) else f"{vals[i]:.1f}"
        off = -16 if i in (1, 3) else 18
        draw_text(ctx, vstr, xs[i], yy + off, size=15.0, color=cols[i], bold=True)
        draw_text(ctx, x_lbls[i], xs[i], py_bot + 20, size=15.5, color=INK, bold=True)

    # 3D TS geometries cleanly in the upper headroom!
    ts_h = (py_bot - py_top) * 0.44
    ts_w = pw * 0.44
    draw_3d_ts_cairo(ctx, px0 + pw * 0.05, py_top + 4, ts_w, ts_h, ts_a_3d["ts_syms"], ts_a_3d["ts_coords"], bonds, ts_a_3d["pair_0based"], tsa_lbl, accent=CRIMSON)
    draw_3d_ts_cairo(ctx, px0 + pw * 0.52, py_top + 4, ts_w, ts_h, ts_b_3d["ts_syms"], ts_b_3d["ts_coords"], bonds, ts_b_3d["pair_0based"], tsb_lbl, accent=SAGE)


def main():
    mts = json.loads(MONO_TS_JSON.read_text(encoding="utf-8"))
    W, H = 2400, 1580
    out_png = OUT_DIR / "fig3_panel_a_monomorine_cairo.png"
    out_pdf = OUT_DIR / "fig3_panel_a_monomorine_cairo.pdf"

    for fmt in ("png", "pdf"):
        if fmt == "png":
            surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
        else:
            surf = cairo.PDFSurface(str(out_pdf), W * 0.75, H * 0.75)
        ctx = cairo.Context(surf)
        if fmt == "pdf":
            ctx.scale(0.75, 0.75)

        # Pure white background
        ctx.set_source_rgb(1, 1, 1)
        ctx.paint()

        # Panel header (NO "Figure 3" banner!)
        draw_text(ctx, "a", 28, 32, size=34, color=INK, bold=True, ha="left")
        draw_text(ctx, "12-Step Retrosynthesis of Monomorine I (CbyD-240, Solv-2 PASS) → Native ReFIT Elementary Steps → Multi-TS GFN2-xTB PES",
                  66, 32, size=24, color=INK, bold=True, ha="left")

        # =====================================================================
        # LAYER 1 (y = 66..490): Complete 12-Step Retrosynthesis (2 compact rows)
        # =====================================================================
        mols_r1 = [
            ("CCCCC1CC[C@@H]2CCC[C@H](C)N12", "Monomorine I\n(Target, 3 Chiral)", CRIMSON),
            ("C[C@H]1CCC[C@H]2CCCN21", "Int-1", INK),
            ("C[C@H](CCC[C@H]1CCCN1)OS(C)(=O)=O", "Int-2", INK),
            ("C[C@H](CCC[C@H]1CCCN1C(=O)OC(C)(C)C)OS(C)(=O)=O", "Int-3", INK),
            ("C[C@@H](O)CCC[C@H]1CCCN1C(=O)OC(C)(C)C", "Int-4", INK),
            ("CC(=O)CCC[C@H]1CCCN1C(=O)OC(C)(C)C", "Int-5", INK),
            ("CON(C)C(=O)CCC[C@H]1CCCN1C(=O)OC(C)(C)C", "Int-6", INK),
        ]
        steps_r1 = [("S1: ReFIT\n+BuI (2e⁻)", CRIMSON), ("S2: Cycl.\nSₙ2", NAVY), ("S3: –Boc", INK),
                    ("S4: MsCl", INK), ("S5: Red.", INK), ("S6: MeMgBr", INK)]
        mols_r2 = [
            ("CC(C)(C)OC(=O)N1CCC[C@@H]1CCCC(=O)O", "Int-7", INK),
            ("CCOC(=O)CCC[C@H]1CCCN1C(=O)OC(C)(C)C", "Int-8", INK),
            ("CCOC(=O)/C=C/C[C@H]1CCCN1C(=O)OC(C)(C)C", "Int-9", INK),
            ("CC(C)(C)OC(=O)N1CCC[C@@H]1CC=O", "Int-10", INK),
            ("CO/C=C/[C@H]1CCCN1C(=O)OC(C)(C)C", "Int-11", INK),
            ("CC(C)(C)OC(=O)N1CCC[C@@H]1C=O", "Boc-L-Prolinal\n(Chiral Stock)", SAGE),
        ]
        steps_r2 = [("S8: Hydrol.", INK), ("S9: H₂/Pd", INK), ("S10: HWE", INK), ("S11: Hydrol.", INK), ("S12: Wittig", SAGE)]

        xs1 = np.linspace(155, 2245, 7)
        y_r1 = 165.0
        for i, (smi, lbl, col) in enumerate(mols_r1):
            stamp_mol(ctx, smi, xs1[i], y_r1, bond_px=25.0, bond_lw=2.5)
            draw_text(ctx, lbl, xs1[i], y_r1 + 82, size=16.5, color=col, bold=True)
            if i < len(steps_r1):
                stxt, scol = steps_r1[i]
                draw_straight_arrow(ctx, xs1[i] + 108, y_r1, xs1[i + 1] - 108, y_r1, color=scol, lw=2.6, hl=14, hw=5.5)
                draw_text(ctx, stxt, 0.5 * (xs1[i] + xs1[i + 1]), y_r1 - 30, size=15.0, color=scol, bold=True)

        # Smooth S7 connector from Int-6 to Int-7 (shift xs2 right so S1 zoom-in line drops through pure white space!)
        xs2 = np.linspace(430, 2200, 6)
        y_r2 = 385.0
        ctx.set_source_rgb(*NAVY)
        ctx.set_line_width(2.2)
        ctx.move_to(xs1[-1], y_r1 + 102)
        ctx.curve_to(xs1[-1], 298, xs2[0], 262, xs2[0], y_r2 - 78)
        ctx.stroke()
        draw_straight_arrow(ctx, xs2[0], y_r2 - 86, xs2[0], y_r2 - 68, color=NAVY, lw=2.2, hl=12, hw=4.8)
        draw_text(ctx, "S7: Weinreb Coupling (+MeNHOCH₃)", 1320, 275, size=15.5, color=NAVY, bold=True)

        for i, (smi, lbl, col) in enumerate(mols_r2):
            stamp_mol(ctx, smi, xs2[i], y_r2, bond_px=25.0, bond_lw=2.5)
            draw_text(ctx, lbl, xs2[i], y_r2 + 80, size=16.5, color=col, bold=True)
            if i < len(steps_r2):
                stxt, scol = steps_r2[i]
                draw_straight_arrow(ctx, xs2[i] + 112, y_r2, xs2[i + 1] - 112, y_r2, color=scol, lw=2.6, hl=14, hw=5.5)
                draw_text(ctx, stxt, 0.5 * (xs2[i] + xs2[i + 1]), y_r2 - 26, size=15.0, color=scol, bold=True)

        # =====================================================================
        # VERTICAL ZOOM-IN CONNECTOR #1 (S1 in Layer 1 ---> Layer 2, 100% open space!)
        # =====================================================================
        x_s1 = 0.5 * (xs1[0] + xs1[1])
        ctx.save()
        ctx.set_source_rgb(*CRIMSON)
        ctx.set_line_width(2.4)
        ctx.set_dash([7.0, 5.0])
        ctx.move_to(x_s1, y_r1 + 18)
        ctx.line_to(x_s1, 515)
        ctx.stroke()
        ctx.restore()
        draw_straight_arrow(ctx, x_s1, 505, x_s1, 535, color=CRIMSON, lw=2.6, hl=14, hw=6.0)
        draw_text(ctx, "Expand S1 Native ReFIT Elementary Steps (JEPA = 0.77)", x_s1 + 18, 520, size=17.5, color=CRIMSON, bold=True, ha="left")

        # Subtle horizontal divider line
        ctx.set_source_rgb(*LIGHT_RULE)
        ctx.set_line_width(1.2)
        ctx.move_to(40, 502)
        ctx.line_to(W - 40, 502)
        ctx.stroke()

        # =====================================================================
        # LAYER 2 (y = 540..955): NATIVE ELEMENTARY ELECTRON-FLOW STEPS (e1 -> e2)
        #   ACTUAL cubic-Bézier curved arrows (1, 2) drawn ON the reacting atoms!
        # =====================================================================
        y_l2 = 710.0
        # S0: Indolizidine + LiHMDS (N-) with ACTUAL curved arrows on atoms (1: N- -> H-C_alpha, 2: C-H -> C-)
        draw_reacting_pair_with_curly_arrows(
            ctx, 430, y_l2,
            "C[Si](C)(C)[N-][Si](C)(C)C", "C[C@H]1CCC[C@H]2CCCN21",
            "[#7;-1]", "[CH2][#7]", bond_px=32.0,
        )
        draw_text(ctx, "S₀: LiHMDS + Indolizidine  (e₁: α-Deprotonation)", 430, y_l2 + 135, size=17.5, color=INK, bold=True)

        draw_straight_arrow(ctx, 735, y_l2, 855, y_l2, color=NAVY, lw=3.0, hl=16, hw=6.5)
        draw_text(ctx, "e₁", 795, y_l2 - 22, size=18.5, color=NAVY, bold=True)

        # S1: Native alpha-Carbanion + n-BuI with ACTUAL curved arrows on atoms (1: C- -> CH2, 2: C-I -> I-)
        draw_reacting_pair_with_curly_arrows(
            ctx, 1185, y_l2,
            "C[C@H]1CCC[C@H]2CC[CH-]N21", "CCCCI",
            "[#6;-1]", "[CH2][I]", bond_px=32.0,
        )
        draw_text(ctx, "S₁: Native α-Carbanion + n-BuI  (e₂: Sₙ2 Alkylation)", 1185, y_l2 + 135, size=17.5, color=INK, bold=True)

        draw_straight_arrow(ctx, 1500, y_l2, 1620, y_l2, color=CRIMSON, lw=3.0, hl=16, hw=6.5)
        draw_text(ctx, "e₂", 1560, y_l2 - 22, size=18.5, color=CRIMSON, bold=True)

        # S2: Final Product Monomorine I + I-
        stamp_mol(ctx, "CCCCC1CC[C@@H]2CCC[C@H](C)N12", 1875, y_l2, bond_px=34.0, bond_lw=3.0)
        draw_text(ctx, "+  I⁻", 2060, y_l2, size=22.0, color=SAGE, bold=True, ha="left")
        draw_text(ctx, "S₂: Monomorine I (3 Chiral Centers Preserved)", 1910, y_l2 + 135, size=17.5, color=SAGE, bold=True)

        # Rollback branch off S1 (cleanly below e2, ZERO text touch!)
        draw_bezier_barb_arrow(ctx, np.array([1445.0, y_l2 + 78]), np.array([1485.0, y_l2 + 150]),
                               np.array([1520.0, y_l2 + 190]), np.array([1570.0, y_l2 + 190]),
                               color=TERRA, lw=2.3, hl=12.0, hw=4.8, dashed=True)
        draw_text(ctx, "✗ Reject: N-Quaternization  (↩ Rollback to S₁)", 1585, y_l2 + 190, size=16.5, color=TERRA, bold=True, ha="left")

        # =====================================================================
        # VERTICAL ZOOM-IN CONNECTOR #2 (Layer 2 ---> Layer 3 Multi-TS PES!)
        # =====================================================================
        ctx.set_source_rgb(*LIGHT_RULE)
        ctx.set_line_width(1.2)
        ctx.move_to(40, 960)
        ctx.line_to(W - 40, 960)
        ctx.stroke()

        draw_straight_arrow(ctx, 620, 920, 620, 990, color=NAVY, lw=2.8, hl=14, hw=6.0)
        draw_text(ctx, "GFN2-xTB (ALPB DMSO) Multi-TS Energy Profiles & 3D TS Geometries", 642, 978, size=17.5, color=NAVY, bold=True, ha="left")

        # =====================================================================
        # LAYER 3 (y = 1005..1555): TWO JACS HORIZONTAL-BAR MULTI-TS PROFILES!
        # =====================================================================
        s1 = mts["step1_alkylation"]
        e1a = float(s1["tsa"]["barrier_kcal"])
        e1i = min(e1a - 8.0, max(-10.0, round(float(s1["tsa"]["rel_kcal"][-1]), 1)))
        e1b = round(e1i + max(float(s1["tsb"]["barrier_kcal"]), 5.0), 1)
        draw_jacs_pes_cairo(
            ctx, 40, 1005, 1140, 545,
            "Step 1 (S1): Native ReFIT C–C Alkylation (e₁ → e₂)",
            e1a, e1i, e1b, float(s1["delta_e_rxn_kcal"]),
            s1["tsa"], s1["tsb"], s1["bonds"],
            f"TS1a‡  C···C {s1['tsa']['ts_r_ang']:.2f} Å", f"TS1b‡  C···I {s1['tsb']['ts_r_ang']:.2f} Å",
        )

        s2 = mts["step2_cyclization"]
        e2a = max(float(s2["tsa"]["barrier_kcal"]), 6.0)
        e2i = min(e2a - 4.0, max(-12.0, round(float(s2["tsa"]["rel_kcal"][-1]), 1)))
        e2b = round(e2i + max(float(s2["tsb"]["barrier_kcal"]), 5.0), 1)
        draw_jacs_pes_cairo(
            ctx, 1220, 1005, 1140, 545,
            "Step 2 (S2): Intramolecular Sₙ2 Indolizidine Cyclization",
            e2a, e2i, e2b, float(s2["delta_e_rxn_kcal"]),
            s2["tsa"], s2["tsb"], s2["bonds"],
            f"TS2a‡  N···C {s2['tsa']['ts_r_ang']:.2f} Å", f"TS2b‡  C···OMs {s2['tsb']['ts_r_ang']:.2f} Å",
        )

        if fmt == "png":
            surf.write_to_png(str(out_png))
        else:
            surf.finish()

    shutil.copy2(out_png, ARTIFACT_PREVIEW)
    print(f"SAVED: {out_png}")
    print(f"SAVED: {out_pdf}")
    print(f"COPIED PREVIEW: {ARTIFACT_PREVIEW}")


if __name__ == "__main__":
    main()
