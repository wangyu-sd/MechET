#!/usr/bin/env python3
"""Build 100% Native Editable PowerPoint (.pptx) + Matching 2-Page PDF for Figure 1 (Panels a & b).

Upgraded Slide 2 (Panel b) — Spacious 2x2 Asymmetric Nature Layout (NO cramped 1/2/3 3-column squeeze!):
  - ALL fonts boosted +35–45% (14–20 pt Arial for text, 18 pt Times New Roman for math, 13.5 pt Courier New for code)
  - Top-Left:     Live RL Shortcut Diagnosis (large 3x-HD RDKit Redox Ping-Pong) + LLM Co-Evolution Agent
  - Bottom-Left:  Large readable Synthesized {py} Verifier + Synchronous ReFIT-PO Policy π_θ Update
  - Top-Right:    7-inch wide Deep Compositional Reward AST (T_k -> T_{k+1}) with big 3x-HD RDKit motifs & crisp orthogonal tree
  - Bottom-Right: Wide Popperian Verification & Clean-vs-Hacked Pareto Audit Plot feeding back into ReFIT-PO Policy π_θ

Outputs:
  - /aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig1_20261209/fig1_retro_e_plan_editable.pptx
  - /aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig1_20261209/fig1_retro_e_plan_panels_ab.pdf
"""
from __future__ import annotations

import io
import math
import sys
from pathlib import Path

PY_EXTRAS = "/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/shared_host_storage/py_extras"
if PY_EXTRAS not in sys.path:
    sys.path.insert(0, PY_EXTRAS)

import cairo
import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D

OUT_DIR   = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig1_20261209")
ASSET_DIR = OUT_DIR / "pptx_assets"
ASSET_DIR.mkdir(parents=True, exist_ok=True)

PANEL_A_PNG = OUT_DIR / "fig1_panel_a_editorial_v5_dualplan_exact_chem.png"
PANEL_B_PNG = OUT_DIR / "fig1_panel_b_vector_master.png"
OUT_PPTX    = OUT_DIR / "fig1_retro_e_plan_editable.pptx"
OUT_PDF     = OUT_DIR / "fig1_retro_e_plan_panels_ab.pdf"

C_BLACK  = RGBColor(0x11, 0x14, 0x18)
C_MUTED  = RGBColor(0x55, 0x60, 0x6B)
C_SLATE  = RGBColor(0x4A, 0x58, 0x69)
C_COBALT = RGBColor(0x2B, 0x5C, 0x8F)
C_COB_BG = RGBColor(0xEE, 0xF4, 0xFA)
C_PLUM   = RGBColor(0x6E, 0x57, 0x73)
C_PLM_BG = RGBColor(0xF5, 0xF2, 0xF6)
C_AMBER  = RGBColor(0xB8, 0x73, 0x33)
C_CODEBG = RGBColor(0xF6, 0xF8, 0xFB)
C_LINE   = RGBColor(0xC8, 0xD0, 0xD8)
C_WHITE  = RGBColor(0xFF, 0xFF, 0xFF)


def save_hd_rdkit_png(smiles: str, out_path: Path, bond_lw: float = 5.8) -> tuple[int, int]:
    mol = Chem.MolFromSmiles(smiles)
    AllChem.Compute2DCoords(mol)
    mol = rdMolDraw2D.PrepareMolForDrawing(mol, kekulize=True, addChiralHs=False)
    conf = mol.GetConformer()
    pts = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y] for i in range(mol.GetNumAtoms())])
    span_x = max(1.4, float(pts[:, 0].max() - pts[:, 0].min()))
    span_y = max(1.2, float(pts[:, 1].max() - pts[:, 1].min()))
    hi_px = 88.0
    scale = hi_px / 1.5
    W = int(math.ceil(span_x * scale + 120))
    H = int(math.ceil(span_y * scale + 120))
    drawer = rdMolDraw2D.MolDraw2DCairo(W, H)
    opts = drawer.drawOptions()
    opts.useBWAtomPalette()
    opts.fixedBondLength = hi_px
    opts.bondLineWidth = bond_lw * 1.45
    opts.multipleBondOffset = 0.21
    opts.baseFontSize = 1.10
    opts.clearBackground = False
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    arr = np.array(Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGBA"))
    white = (arr[:, :, 0] > 246) & (arr[:, :, 1] > 246) & (arr[:, :, 2] > 246)
    arr[white, 3] = 0
    ys, xs = np.where(arr[:, :, 3] > 12)
    if len(xs):
        arr = arr[max(0, ys.min() - 6):min(H, ys.max() + 6), max(0, xs.min() - 6):min(W, xs.max() + 6)]
    nb = arr[:, :, 3] > 0
    arr[nb, 0] = 17
    arr[nb, 1] = 20
    arr[nb, 2] = 24
    arr[nb, 3] = np.clip(arr[nb, 3].astype(np.float32) * 1.20, 0, 255).astype(np.uint8)
    im = Image.fromarray(arr, mode="RGBA")
    im.save(out_path, dpi=(300, 300))
    return im.size


def save_wide_pareto_plot_png(out_path: Path):
    """Export crisp wide 300-DPI transparent Pareto Audit plot with LARGE Arial + Times New Roman labels."""
    W, H = 1120, 560
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(surf)
    ctx.set_source_rgba(1, 1, 1, 0)
    ctx.paint()

    BLACK  = (0.067, 0.078, 0.094)
    COBALT = (0.169, 0.361, 0.561)
    AMBER  = (0.722, 0.451, 0.200)
    HAIR   = (0.800, 0.827, 0.855)

    def dtxt(txt, x, y, sz, col=BLACK, bold=False, align="center", italic=False, fam="Arial"):
        ctx.select_font_face(fam, cairo.FONT_SLANT_ITALIC if italic else cairo.FONT_SLANT_NORMAL,
                             cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(sz)
        ctx.set_source_rgb(*col)
        e = ctx.text_extents(txt)
        tx = x - (e.width * 0.5 + e.x_bearing) if align == "center" else (x - (e.width + e.x_bearing) if align == "right" else x - e.x_bearing)
        ctx.move_to(tx, y + sz * 0.35)
        ctx.show_text(txt)

    px0, py0, pw, ph = 185.0, 26.0, 880.0, 405.0
    px1, py1 = px0 + pw, py0 + ph
    sx = lambda x: px0 + ((x + 0.10) / 0.22) * pw
    sy = lambda y: py1 - (y / 0.20) * ph

    ctx.save()
    ctx.rectangle(px0, py0, pw, ph)
    ctx.clip()
    ctx.new_path()
    ctx.move_to(sx(-0.10), sy(0.20)); ctx.line_to(sx(0.05), sy(0.20)); ctx.line_to(sx(-0.10), sy(0.05)); ctx.close_path()
    p1 = cairo.LinearGradient(px0, py0, sx(0.02), sy(0.08))
    p1.add_color_stop_rgba(0, *COBALT, 0.16); p1.add_color_stop_rgba(1, *COBALT, 0.03)
    ctx.set_source(p1); ctx.fill()

    ctx.new_path()
    ctx.move_to(sx(-0.08), sy(0.00)); ctx.line_to(sx(0.12), sy(0.20)); ctx.line_to(sx(0.12), sy(0.00)); ctx.close_path()
    p2 = cairo.LinearGradient(px1, py1, sx(0.00), sy(0.10))
    p2.add_color_stop_rgba(0, *AMBER, 0.14); p2.add_color_stop_rgba(1, *AMBER, 0.02)
    ctx.set_source(p2); ctx.fill()

    ctx.set_source_rgba(*COBALT, 0.62); ctx.set_line_width(3.0); ctx.set_dash([13, 9])
    ctx.move_to(sx(-0.10), sy(0.05)); ctx.line_to(sx(0.05), sy(0.20)); ctx.stroke()
    ctx.set_source_rgb(*HAIR); ctx.set_line_width(2.0); ctx.set_dash([8, 8])
    ctx.move_to(sx(0.0), py0); ctx.line_to(sx(0.0), py1); ctx.stroke()
    ctx.restore()

    for rx, ry in [(0.06, 0.06), (0.04, 0.09), (0.08, 0.11), (0.01, 0.05), (0.00, 0.083)]:
        cx_p, cy_p = sx(rx), sy(ry)
        ctx.save(); ctx.set_source_rgb(*AMBER); ctx.set_line_width(4.5); ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        d = 11.0
        ctx.move_to(cx_p - d, cy_p - d); ctx.line_to(cx_p + d, cy_p + d)
        ctx.move_to(cx_p - d, cy_p + d); ctx.line_to(cx_p + d, cy_p - d); ctx.stroke(); ctx.restore()

    traj = [(0.025, 0.070, "T1"), (-0.015, 0.105, "Tk"), (-0.068, 0.152, "Tk+1")]
    ctx.save(); ctx.set_source_rgb(*COBALT); ctx.set_line_width(5.2)
    ctx.move_to(sx(traj[0][0]), sy(traj[0][1]))
    for tx, ty, _ in traj[1:]: ctx.line_to(sx(tx), sy(ty))
    ctx.stroke(); ctx.restore()

    for idx, (tx, ty, lbl) in enumerate(traj):
        cx_p, cy_p = sx(tx), sy(ty)
        is_b = (idx == 2)
        if is_b:
            ctx.save(); ctx.arc(cx_p, cy_p, 28, 0, 2 * math.pi); ctx.set_source_rgba(*COBALT, 0.17); ctx.fill(); ctx.restore()
        ctx.save(); ctx.arc(cx_p, cy_p, 13 if is_b else 10, 0, 2 * math.pi)
        ctx.set_source_rgb(1, 1, 1); ctx.fill_preserve()
        ctx.set_source_rgb(*(COBALT if is_b else BLACK)); ctx.set_line_width(5.0 if is_b else 3.8); ctx.stroke(); ctx.restore()
        dtxt(lbl, cx_p + 26, cy_p - 24, 40 if is_b else 34, COBALT if is_b else BLACK, bold=is_b, italic=True, align="left", fam="Times New Roman")

    dtxt("ACCEPT (promote)",  sx(-0.048), sy(0.180), 34, COBALT, bold=True)
    dtxt("Δ = +0.221",        sx(-0.064), sy(0.112), 40, COBALT, bold=True, fam="Times New Roman")
    dtxt("REJECT (rollback)", sx(0.062),  sy(0.032), 34, AMBER,  bold=True)

    ctx.save(); ctx.set_source_rgb(*BLACK); ctx.set_line_width(3.2)
    ctx.move_to(px0, py0); ctx.line_to(px0, py1); ctx.line_to(px1, py1); ctx.stroke()
    for xv in (-0.10, 0.00, 0.10):
        ctx.move_to(sx(xv), py1); ctx.line_to(sx(xv), py1 + 12); ctx.stroke()
    for yv in (0.00, 0.10, 0.20):
        ctx.move_to(px0, sy(yv)); ctx.line_to(px0 - 12, sy(yv)); ctx.stroke()
    ctx.restore()
    for xv in (-0.10, 0.00, 0.10):
        dtxt(f"{xv:+.2f}" if xv != 0 else "0.0", sx(xv), py1 + 42, 32, BLACK)
    for yv in (0.00, 0.10, 0.20):
        dtxt(f"{yv:.2f}", px0 - 22, sy(yv), 32, BLACK, align="right")
    dtxt("Reward on hacked routes (← lower)", px0 + pw * 0.5, py1 + 98, 36, BLACK, bold=True)
    ctx.save(); ctx.translate(58, py0 + ph * 0.5); ctx.rotate(-math.pi / 2)
    dtxt("Clean reward (↑)", 0, 0, 36, BLACK, bold=True); ctx.restore()

    surf.write_to_png(str(out_path))


def add_textbox(slide, x, y, w, h, text, size=15, color=C_BLACK, bold=False, italic=False,
                align=PP_ALIGN.CENTER, font="Arial"):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = font
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = color
    return tb


def add_arrow_line(slide, x1, y1, x2, y2, color=C_SLATE, width_pt=1.6, arrow_end=True, dashed=False):
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    conn.line.color.rgb = color
    conn.line.width = Pt(width_pt)
    ln = conn.line._get_or_add_ln()
    if dashed:
        prstDash = OxmlElement("a:prstDash")
        prstDash.set("val", "dash")
        ln.append(prstDash)
    if arrow_end:
        tailEnd = OxmlElement("a:tailEnd")
        tailEnd.set("type", "triangle")
        tailEnd.set("w", "med")
        tailEnd.set("len", "med")
        ln.append(tailEnd)
    return conn


def add_picture_fit(slide, img_path: Path, cx: float, cy: float, max_w: float, max_h: float):
    im = Image.open(img_path)
    iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w, h = iw * ratio, ih * ratio
    slide.shapes.add_picture(str(img_path), Inches(cx - w * 0.5), Inches(cy - h * 0.5), Inches(w), Inches(h))


def build_pptx():
    m_alc  = ASSET_DIR / "mol_prolinol.png"
    m_ald  = ASSET_DIR / "mol_prolinal.png"
    m_poly = ASSET_DIR / "mol_polycyclic.png"
    m_chir = ASSET_DIR / "mol_chiral.png"
    m_war  = ASSET_DIR / "mol_warhead.png"
    p_par  = ASSET_DIR / "pareto_audit_wide.png"

    save_hd_rdkit_png("CC(C)(C)OC(=O)N1CCC[C@@H]1CO",  m_alc)
    save_hd_rdkit_png("CC(C)(C)OC(=O)N1CCC[C@@H]1C=O", m_ald)
    save_hd_rdkit_png("C1CCC2C(C1)CCC3C2CCC4CCCCC34",  m_poly)
    save_hd_rdkit_png("C[C@H]1CCC[C@H]2CCCN21",        m_chir)
    save_hd_rdkit_png("C=CC(=O)NC",                    m_war)
    save_wide_pareto_plot_png(p_par)

    prs = Presentation()
    prs.slide_width  = Inches(13.333)
    prs.slide_height = Inches(7.500)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: Figure 1 Panel a
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    add_picture_fit(s1, PANEL_A_PNG, 13.333 / 2, 7.5 / 2, 13.0, 7.2)

    # =========================================================================
    # SLIDE 2: Figure 1 Panel b (Spacious 2x2 Asymmetric Native Editable Layout — LARGE FONTS!)
    # =========================================================================
    s2 = prs.slides.add_slide(blank)

    # Large bold Arial title
    add_textbox(s2, 0.35, 0.18, 0.50, 0.58, "b", size=32, color=C_BLACK, bold=True, align=PP_ALIGN.LEFT)
    add_textbox(s2, 0.82, 0.24, 12.2, 0.50,
                "Agent-Driven Co-Evolution of Executable Reward AST & Post-Training",
                size=25, color=C_BLACK, bold=True, align=PP_ALIGN.LEFT)

    # -------------------------------------------------------------------------
    # TOP-LEFT (x = 0.35..5.45, y = 0.92..3.65): Shortcut Diagnosis & Co-Evolution Agent
    # -------------------------------------------------------------------------
    add_textbox(s2, 0.35, 0.92, 5.10, 0.38, "Shortcut Audit & Reward-Evolution Agent",
                size=18.5, color=C_BLACK, bold=True, align=PP_ALIGN.LEFT)

    add_picture_fit(s2, m_alc, 1.25, 1.98, 1.55, 1.05)
    add_picture_fit(s2, m_ald, 4.45, 1.98, 1.55, 1.05)
    add_arrow_line(s2, 2.22, 1.82, 3.48, 1.82, color=C_AMBER, width_pt=2.0, arrow_end=True)
    add_arrow_line(s2, 3.48, 2.14, 2.22, 2.14, color=C_AMBER, width_pt=2.0, arrow_end=True, dashed=True)
    add_textbox(s2, 2.22, 1.44, 1.26, 0.32, "Ox",  size=15, color=C_AMBER, bold=True)
    add_textbox(s2, 2.22, 2.20, 1.26, 0.32, "Red", size=15, color=C_AMBER, bold=True)
    add_textbox(s2, 0.35, 2.60, 5.10, 0.34, "Detected RL shortcut: redox ping-pong", size=15, color=C_BLACK, bold=True)

    # Crisp Agent strip (large 15.5 pt font!)
    sh_ag = s2.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.38), Inches(3.04), Inches(5.05), Inches(0.76))
    sh_ag.fill.solid(); sh_ag.fill.fore_color.rgb = C_PLM_BG; sh_ag.line.fill.background()
    sh_b1 = s2.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.38), Inches(3.04), Inches(0.06), Inches(0.76))
    sh_b1.fill.solid(); sh_b1.fill.fore_color.rgb = C_PLUM; sh_b1.line.fill.background()
    add_textbox(s2, 0.56, 3.09, 4.80, 0.32, "LLM Co-Evolution Agent", size=16, color=C_PLUM, bold=True, align=PP_ALIGN.LEFT)
    add_textbox(s2, 0.56, 3.43, 4.80, 0.30, "Audit rollouts → Diagnose loophole → Write {py}", size=14, color=C_BLACK, align=PP_ALIGN.LEFT)

    # -------------------------------------------------------------------------
    # BOTTOM-LEFT (x = 0.35..5.45, y = 3.95..7.10): Synthesized {py} Code + Synchronous ReFIT-PO Update
    # -------------------------------------------------------------------------
    add_arrow_line(s2, 2.90, 3.84, 2.90, 4.18, color=C_COBALT, width_pt=2.0, arrow_end=True)

    sh_cd = s2.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.38), Inches(4.22), Inches(5.05), Inches(1.52))
    sh_cd.fill.solid(); sh_cd.fill.fore_color.rgb = C_CODEBG; sh_cd.line.fill.background()
    sh_b2 = s2.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.38), Inches(4.22), Inches(0.06), Inches(1.52))
    sh_b2.fill.solid(); sh_b2.fill.fore_color.rgb = C_COBALT; sh_b2.line.fill.background()
    code_str = (
        "def redox_economy(route):\n"
        "  flips = count_reversals(route)\n"
        "  if flips > 0: return -0.25 * flips\n"
        "  return +0.10  # clean redox"
    )
    add_textbox(s2, 0.56, 4.34, 4.80, 1.32, code_str, size=13.5, color=C_BLACK, align=PP_ALIGN.LEFT, font="Courier New")

    # Synchronous ReFIT-PO Policy π_θ Update bar at bottom-left
    sh_rl = s2.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.38), Inches(6.22), Inches(5.05), Inches(0.82))
    sh_rl.fill.solid(); sh_rl.fill.fore_color.rgb = C_COB_BG; sh_rl.line.fill.background()
    sh_b3 = s2.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.38), Inches(6.22), Inches(0.06), Inches(0.82))
    sh_b3.fill.solid(); sh_b3.fill.fore_color.rgb = C_COBALT; sh_b3.line.fill.background()
    add_textbox(s2, 0.56, 6.28, 4.80, 0.34, "Synchronous ReFIT-PO Post-Training (πθ)", size=16.5, color=C_COBALT, bold=True, align=PP_ALIGN.LEFT)
    add_textbox(s2, 0.56, 6.64, 4.80, 0.32, "Hot-swap accepted Tk+1 → Next RL rollout round", size=14, color=C_BLACK, align=PP_ALIGN.LEFT)

    # -------------------------------------------------------------------------
    # TOP-RIGHT (x = 5.85..13.00, y = 0.92..4.45): WIDE 7-INCH Deep Compositional Reward AST!
    # -------------------------------------------------------------------------
    add_textbox(s2, 5.85, 0.92, 7.10, 0.38, "Compositional Reward AST Evolution  (Tk → Tk+1)",
                size=18.5, color=C_BLACK, bold=True, align=PP_ALIGN.LEFT)

    # Large Times New Roman factorization equation
    add_textbox(s2, 5.85, 1.38, 7.10, 0.42, "R(τ) = I_stock(τ) · g_phys(τ) · CLAMP · WEIGHTED_SUM",
                size=18, color=C_BLACK, bold=True, italic=True, font="Times New Roman")
    add_arrow_line(s2, 6.05, 1.82, 12.75, 1.82, color=C_LINE, width_pt=1.2, arrow_end=False)

    # Two major AST subtrees: Left IF_REGIME (x=6.0..10.3) + Right Global +SOFTMIN (x=10.6..13.0)
    add_arrow_line(s2, 8.20, 1.84, 8.20, 2.14, color=C_SLATE,  width_pt=1.6, arrow_end=False)
    add_arrow_line(s2, 10.6, 1.84, 11.7, 2.14, color=C_COBALT, width_pt=2.2, arrow_end=False)

    add_textbox(s2, 7.20, 2.12, 2.00, 0.34, "IF_REGIME(τ)", size=15.5, color=C_BLACK, bold=True)
    add_textbox(s2, 10.55, 2.12, 2.40, 0.34, "+ SOFTMIN (global)", size=15.5, color=C_COBALT, bold=True)

    # 3 Chemical Regime columns (generously spaced across 4.6 inches, LARGE 14-15 pt fonts!)
    rxs = [6.65, 8.20, 9.75]
    add_arrow_line(s2, 8.20, 2.46, 8.20, 2.60, color=C_SLATE, width_pt=1.4, arrow_end=False)
    add_arrow_line(s2, 6.65, 2.60, 9.75, 2.60, color=C_SLATE, width_pt=1.4, arrow_end=False)
    for rx, mp, rlbl, op_lbl, leaves_txt, is_pr in [
        (rxs[0], m_poly, "Polycyclic", "GATE · SUM", "Skeleton · Compress.", False),
        (rxs[1], m_chir, "Chiral",     "GATE · MAX", "Topology · PG Econ.",  False),
        (rxs[2], m_war,  "Warhead",    "GATE · MIN", "Warhead · Linear ✗",   True),
    ]:
        add_arrow_line(s2, rx, 2.60, rx, 2.76, color=C_SLATE, width_pt=1.4, arrow_end=False)
        add_picture_fit(s2, mp, rx, 3.06, 1.05, 0.56)
        add_textbox(s2, rx - 0.72, 3.38, 1.44, 0.30, rlbl,   size=14.5, color=C_BLACK, bold=True)
        add_arrow_line(s2, rx, 3.68, rx, 3.88, color=C_SLATE, width_pt=1.4, arrow_end=False)
        add_textbox(s2, rx - 0.72, 3.90, 1.44, 0.30, op_lbl, size=14, color=C_BLACK, bold=True)
        add_textbox(s2, rx - 0.78, 4.24, 1.56, 0.30, leaves_txt, size=13, color=(C_AMBER if is_pr else C_MUTED), bold=True)

    # Global +SOFTMIN vertical tree (right column, clean large 14 pt labels!)
    gx = 10.85
    add_arrow_line(s2, gx, 2.48, gx, 4.30, color=C_COBALT, width_pt=1.8, arrow_end=False)
    for gy, glbl, is_new in [
        (2.86, "+ redox_economy",   True),
        (3.34, "Halogen ping-pong", False),
        (3.82, "Chemo debt gate",   False),
        (4.30, "PG lifecycle",      False),
    ]:
        add_arrow_line(s2, gx, gy, gx + 0.24, gy, color=(C_COBALT if is_new else C_SLATE), width_pt=(2.2 if is_new else 1.4), arrow_end=False)
        if is_new:
            sh_hi = s2.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(gx + 0.26), Inches(gy - 0.17), Inches(1.88), Inches(0.34))
            sh_hi.fill.solid(); sh_hi.fill.fore_color.rgb = C_COB_BG; sh_hi.line.fill.background()
        add_textbox(s2, gx + 0.30, gy - 0.14, 1.95, 0.32, glbl, size=14,
                    color=(C_COBALT if is_new else C_BLACK), bold=True, align=PP_ALIGN.LEFT)

    # Clean direct horizontal graft arrow from {py} code right edge -> AST!
    add_arrow_line(s2, 5.45, 4.46, 5.88, 4.46, color=C_COBALT, width_pt=2.0, arrow_end=True)
    add_textbox(s2, 5.40, 4.14, 0.62, 0.28, "graft", size=12.5, color=C_COBALT, bold=True)

    # -------------------------------------------------------------------------
    # BOTTOM-RIGHT (x = 5.85..13.00, y = 4.68..7.25): Wide Accept / Reject Audit Gate + Return Arrow!
    # -------------------------------------------------------------------------
    add_textbox(s2, 5.85, 4.68, 7.10, 0.36, "Accept / Reject Audit Gate  (Clean vs. Hacked Margin Δ ↑)",
                size=17.5, color=C_BLACK, bold=True, align=PP_ALIGN.LEFT)
    add_picture_fit(s2, p_par, 9.45, 6.12, 6.80, 2.25)

    # Clean direct horizontal hot-swap arrow from Audit Gate left -> Synchronous ReFIT-PO Policy π_θ!
    add_arrow_line(s2, 6.08, 6.62, 5.48, 6.62, color=C_COBALT, width_pt=2.2, arrow_end=True)

    prs.save(str(OUT_PPTX))
    print(f"SAVED PPTX: {OUT_PPTX}")


def build_combined_pdf():
    """Export crisp 2-page 16:9 PDF matching Slides 1 & 2."""
    PW, PH = 960.0, 540.0
    surf = cairo.PDFSurface(str(OUT_PDF), PW, PH)
    ctx = cairo.Context(surf)
    for img_path in (PANEL_A_PNG, PANEL_B_PNG):
        im = Image.open(img_path).convert("RGB")
        iw, ih = im.size
        arr = np.array(im)
        bgra = np.zeros((ih, iw, 4), dtype=np.uint8)
        bgra[:, :, 0] = arr[:, :, 2]; bgra[:, :, 1] = arr[:, :, 1]; bgra[:, :, 2] = arr[:, :, 0]; bgra[:, :, 3] = 255
        s_im = cairo.ImageSurface.create_for_data(memoryview(bgra), cairo.FORMAT_ARGB32, iw, ih)
        ctx.set_source_rgb(1, 1, 1); ctx.paint()
        margin = 16.0
        sc = min((PW - 2 * margin) / iw, (PH - 2 * margin) / ih)
        ctx.save()
        ctx.translate((PW - iw * sc) * 0.5, (PH - ih * sc) * 0.5)
        ctx.scale(sc, sc)
        ctx.set_source_surface(s_im, 0, 0)
        ctx.get_source().set_filter(cairo.FILTER_BEST)
        ctx.paint()
        ctx.restore()
        ctx.show_page()
    surf.finish()
    print(f"SAVED PDF:  {OUT_PDF}")


if __name__ == "__main__":
    build_pptx()
    build_combined_pdf()
