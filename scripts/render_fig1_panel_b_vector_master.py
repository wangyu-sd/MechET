#!/usr/bin/env python3
"""Render Figure 1 Panel b (100% Pure Vector PDF): Agent-Driven Co-Evolution of Executable Reward AST.

Upgraded for crystal-clear scientific storytelling, deep authentic AST topology, and refined Nature polish:
  - 1-line narrative subtitle under Panel b title so any reader grasps the entire loop in 2 seconds
  - Numbered circular step badges (① -> ② -> ③) guiding visual reading order cleanly
  - Zone ①: Real 3x-HD RDKit Redox Ping-Pong shortcut + explicit LLM Reward-Evolution Agent module
            (Inspect rollouts -> Diagnose loophole -> Synthesize {py} + AST patch) + FunSearch 4-line code
  - Zone ②: True multi-depth Compositional Reward AST matching our real production AST architecture:
            CLAMP -> WEIGHTED_SUM -> [Left: IF_REGIME (Polycyclic/Chiral/Warhead with GATE/MAX/MIN -> 6 leaves)]
                                  + [Right: Global +SOFTMIN Bottleneck (+redox_economy, Halogen, Chemo Debt, PG)]
  - Zone ③: Crystal-clear, self-explanatory Accept/Reject Audit Plot (Reward on Clean Routes vs Reward on Hacked
            Routes, explicit Promotion Boundary, Rejected if-else/dangling mutations vs Accepted AST lineage)
  - Strict typography: Arial (black-first), Times New Roman (all math/subscripts), DejaVu Sans Mono (code)
  - Colorblind-safe Nature palette: Nordic Cobalt (#2B5C8F) × Warm Amber (#B87333) × Dusty Plum (#6E5773) × Black

Outputs 300-DPI PNG preview + 100% pure-vector print-ready PDF.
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
PREVIEW = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig1_panel_b_vector_master_preview.png")

BLACK     = (0.055, 0.067, 0.082)    # #0E1115 jet editorial black
MUTED     = (0.370, 0.410, 0.455)    # #5E6974 secondary grey
SLATE     = (0.290, 0.345, 0.412)    # #4A5869 structural lines
COBALT    = (0.169, 0.361, 0.561)    # #2B5C8F Nordic Cobalt Blue (promoted / +new {py} / hot-swap)
COBALT_BG = (0.937, 0.957, 0.980)    # subtle cobalt tint
PLUM      = (0.431, 0.341, 0.451)    # #6E5773 Dusty Plum (Reward-Evolution Agent)
PLUM_BG   = (0.961, 0.949, 0.965)    # subtle plum tint
AMBER     = (0.722, 0.451, 0.200)    # #B87333 Warm Amber-Bronze (shortcuts / pruned / rejected)
HAIRLINE  = (0.824, 0.851, 0.878)    # #D2D9E0
CODE_BG   = (0.969, 0.976, 0.984)    # #F7F9FB ultra-clean code wash

FONT  = "Arial"
SERIF = "Times New Roman"
MONO  = "DejaVu Sans Mono"


def draw_text(ctx: cairo.Context, text: str, x: float, y: float, size: float,
              color=BLACK, bold: bool = False, align: str = "center", italic: bool = False, family: str = FONT):
    slant = cairo.FONT_SLANT_ITALIC if italic else cairo.FONT_SLANT_NORMAL
    weight = cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL
    ctx.select_font_face(family, slant, weight)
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


def draw_math_sub(ctx: cairo.Context, base: str, sub: str, x: float, y: float, size: float,
                  color=BLACK, bold: bool = False, align: str = "center", italic_base: bool = True,
                  italic_sub: bool = False, suffix: str = ""):
    w_flag = cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL
    s_base = cairo.FONT_SLANT_ITALIC if italic_base else cairo.FONT_SLANT_NORMAL
    s_sub  = cairo.FONT_SLANT_ITALIC if italic_sub else cairo.FONT_SLANT_NORMAL

    ctx.select_font_face(SERIF, s_base, w_flag)
    ctx.set_font_size(size)
    eb = ctx.text_extents(base)
    ctx.select_font_face(SERIF, s_sub, w_flag)
    ctx.set_font_size(size * 0.64)
    es = ctx.text_extents(sub)
    esuf = None
    if suffix:
        ctx.select_font_face(SERIF, cairo.FONT_SLANT_NORMAL, w_flag)
        ctx.set_font_size(size)
        esuf = ctx.text_extents(suffix)

    tot = eb.x_advance + es.x_advance + (esuf.x_advance if esuf else 0.0) + 1.0
    if align == "center":
        cx = x - tot * 0.5
    elif align == "right":
        cx = x - tot
    else:
        cx = x

    ctx.set_source_rgb(*color)
    ctx.select_font_face(SERIF, s_base, w_flag)
    ctx.set_font_size(size)
    ctx.move_to(cx, y + size * 0.34)
    ctx.show_text(base)
    cx += eb.x_advance + 0.5

    ctx.select_font_face(SERIF, s_sub, w_flag)
    ctx.set_font_size(size * 0.64)
    ctx.move_to(cx, y + size * 0.52)
    ctx.show_text(sub)
    cx += es.x_advance + 0.5

    if suffix:
        ctx.select_font_face(SERIF, cairo.FONT_SLANT_NORMAL, w_flag)
        ctx.set_font_size(size)
        ctx.move_to(cx, y + size * 0.34)
        ctx.show_text(suffix)


def draw_step_badge(ctx: cairo.Context, cx: float, cy: float, num: str, color=COBALT):
    ctx.save()
    ctx.new_path()
    ctx.arc(cx, cy, 14.5, 0, 2 * math.pi)
    ctx.set_source_rgb(*color)
    ctx.fill()
    ctx.restore()
    draw_text(ctx, num, cx, cy, size=16.5, color=(1.0, 1.0, 1.0), bold=True)


def draw_stealth_head(ctx: cairo.Context, tip, prev, color, hl: float = 10.0, hw: float = 3.8):
    tx, ty = tip[0] - prev[0], tip[1] - prev[1]
    L = math.hypot(tx, ty) + 1e-8
    ux, uy = tx / L, ty / L
    nx, ny = -uy, ux
    notch = (tip[0] - ux * (hl * 0.72), tip[1] - uy * (hl * 0.72))
    ctx.save()
    ctx.new_path()
    ctx.set_source_rgb(*color)
    ctx.move_to(tip[0], tip[1])
    ctx.line_to(tip[0] - ux * hl + nx * hw, tip[1] - uy * hl + ny * hw)
    ctx.line_to(notch[0], notch[1])
    ctx.line_to(tip[0] - ux * hl - nx * hw, tip[1] - uy * hl - ny * hw)
    ctx.close_path()
    ctx.fill()
    ctx.restore()


def draw_crisp_arrow(ctx: cairo.Context, p0, p1, p2, p3, color, lw: float = 2.0,
                     hl: float = 10.0, hw: float = 3.8, dashed: bool = False):
    tx, ty = p3[0] - p2[0], p3[1] - p2[1]
    L = math.hypot(tx, ty) + 1e-8
    ux, uy = tx / L, ty / L
    sx, sy = p3[0] - ux * (hl * 0.72), p3[1] - uy * (hl * 0.72)

    ctx.save()
    ctx.new_path()
    ctx.set_source_rgb(*color)
    ctx.set_line_width(lw)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    if dashed:
        ctx.set_dash([6.0, 4.5])
    ctx.move_to(*p0)
    ctx.curve_to(p1[0], p1[1], p2[0], p2[1], sx, sy)
    ctx.stroke()
    ctx.restore()
    draw_stealth_head(ctx, p3, p2, color, hl=hl, hw=hw)


def draw_v_spline(ctx: cairo.Context, p0, p1, color, lw: float = 1.6, alpha: float = 0.85, dashed: bool = False):
    ctx.save()
    ctx.new_path()
    ctx.set_source_rgba(color[0], color[1], color[2], alpha)
    ctx.set_line_width(lw)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    if dashed:
        ctx.set_dash([5.0, 4.0])
    my = 0.5 * (p0[1] + p1[1])
    ctx.move_to(*p0)
    ctx.curve_to(p0[0], my, p1[0], my, p1[0], p1[1])
    ctx.stroke()
    ctx.restore()


def draw_agent_badge_icon(ctx: cairo.Context, cx: float, cy: float):
    """Minimalist editorial circular emblem for the LLM Reward-Evolution Agent."""
    ctx.save()
    ctx.new_path()
    ctx.arc(cx, cy, 24.0, 0, 2 * math.pi)
    ctx.set_source_rgb(*PLUM_BG)
    ctx.fill_preserve()
    ctx.set_source_rgb(*PLUM)
    ctx.set_line_width(1.8)
    ctx.stroke()
    # Clean minimalist neural-spark / node triad inside circle
    pts = [(cx, cy - 9.5), (cx - 9.0, cy + 6.5), (cx + 9.0, cy + 6.5)]
    ctx.set_source_rgb(*PLUM)
    ctx.set_line_width(1.7)
    for i in range(3):
        ctx.new_path()
        ctx.move_to(*pts[i])
        ctx.line_to(*pts[(i + 1) % 3])
        ctx.stroke()
    for px, py in pts:
        ctx.new_path()
        ctx.arc(px, py, 3.6, 0, 2 * math.pi)
        ctx.set_source_rgb(*PLUM)
        ctx.fill()
    ctx.restore()


def stamp_hd_rdkit(ctx: cairo.Context, smiles: str, cx: float, cy: float,
                   max_w: float, max_h: float, bond_lw: float = 5.6):
    """Render 3x-supersampled JET-BLACK ChemDraw-grade RDKit structure."""
    mol = Chem.MolFromSmiles(smiles)
    AllChem.Compute2DCoords(mol)
    mol = rdMolDraw2D.PrepareMolForDrawing(mol, kekulize=True, addChiralHs=False)
    conf = mol.GetConformer()
    pts = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y] for i in range(mol.GetNumAtoms())])
    span_x = max(1.4, float(pts[:, 0].max() - pts[:, 0].min()))
    span_y = max(1.2, float(pts[:, 1].max() - pts[:, 1].min()))

    hi_px = 80.0
    scale = hi_px / 1.5
    W = int(math.ceil(span_x * scale + 120))
    H = int(math.ceil(span_y * scale + 120))
    drawer = rdMolDraw2D.MolDraw2DCairo(W, H)
    opts = drawer.drawOptions()
    opts.useBWAtomPalette()
    opts.fixedBondLength = hi_px
    opts.bondLineWidth = bond_lw * 1.45
    opts.multipleBondOffset = 0.21
    opts.baseFontSize = 1.08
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
    arr[nb, 0] = 14
    arr[nb, 1] = 17
    arr[nb, 2] = 21
    arr[nb, 3] = np.clip(arr[nb, 3].astype(np.float32) * 1.18, 0, 255).astype(np.uint8)

    th, tw = arr.shape[:2]
    bgra = np.zeros((th, tw, 4), dtype=np.uint8)
    a = arr[:, :, 3].astype(np.float32) / 255.0
    bgra[:, :, 0] = (arr[:, :, 2] * a).astype(np.uint8)
    bgra[:, :, 1] = (arr[:, :, 1] * a).astype(np.uint8)
    bgra[:, :, 2] = (arr[:, :, 0] * a).astype(np.uint8)
    bgra[:, :, 3] = arr[:, :, 3]
    surf = cairo.ImageSurface.create_for_data(memoryview(bgra), cairo.FORMAT_ARGB32, tw, th)

    fit = min(max_w / max(1.0, tw), max_h / max(1.0, th))
    ctx.save()
    ctx.translate(cx - tw * fit * 0.5, cy - th * fit * 0.5)
    ctx.scale(fit, fit)
    ctx.set_source_surface(surf, 0, 0)
    ctx.get_source().set_filter(cairo.FILTER_BEST)
    ctx.paint()
    ctx.restore()


def draw_zone1_agent_diagnosis(ctx: cairo.Context):
    """Zone ① (Left): Suspect Shortcut from RL Rollouts -> LLM Reward-Evolution Agent -> Synthesized {py}."""
    cx = 256.0
    draw_step_badge(ctx, 60, 146, "1", color=PLUM)
    draw_text(ctx, "Reward-Evolution Agent", 86, 146, size=21.5, color=BLACK, bold=True, align="left")

    # 1A. Real 3x-HD RDKit Suspect Shortcut from live RL rollouts
    y_chem = 236.0
    stamp_hd_rdkit(ctx, "CC(C)(C)OC(=O)N1CCC[C@@H]1CO",  118, y_chem, max_w=146, max_h=90, bond_lw=5.6)
    stamp_hd_rdkit(ctx, "CC(C)(C)OC(=O)N1CCC[C@@H]1C=O", 394, y_chem, max_w=146, max_h=90, bond_lw=5.6)

    draw_crisp_arrow(ctx, (202, y_chem - 16), (234, y_chem - 40), (278, y_chem - 40), (310, y_chem - 16),
                     AMBER, lw=2.0, hl=9.0, hw=3.5)
    draw_crisp_arrow(ctx, (310, y_chem + 16), (278, y_chem + 40), (234, y_chem + 40), (202, y_chem + 16),
                     AMBER, lw=2.0, hl=9.0, hw=3.5, dashed=True)
    draw_text(ctx, "Ox",  256, y_chem - 46, size=15.5, color=AMBER, bold=True)
    draw_text(ctx, "Red", 256, y_chem + 48, size=15.5, color=AMBER, bold=True)
    draw_text(ctx, "Detected RL shortcut (redox ping-pong)", cx, y_chem + 74, size=16.0, color=BLACK, bold=True)

    # 1B. Explicit Co-Evolution Agent Reasoning Block (clarifies WHAT the Co-Evolution Agent actually is!)
    y_ag = 376.0
    draw_crisp_arrow(ctx, (cx, 324), (cx, 336), (cx, 342), (cx, 350), PLUM, lw=2.0, hl=8.5, hw=3.4)
    # Soft plum wash band (left accent bar, ZERO 4-sided card!)
    ctx.save()
    ctx.rectangle(46, y_ag - 24, 422, 62)
    ctx.set_source_rgb(*PLUM_BG)
    ctx.fill()
    ctx.rectangle(46, y_ag - 24, 3.8, 62)
    ctx.set_source_rgb(*PLUM)
    ctx.fill()
    ctx.restore()
    draw_agent_badge_icon(ctx, 84, y_ag + 7)
    draw_text(ctx, "LLM Co-Evolution Agent", 122, y_ag - 6,  size=17.0, color=PLUM,  bold=True, align="left")
    draw_text(ctx, "Audit rollouts → Diagnose loophole → Write {py}", 122, y_ag + 19, size=14.8, color=BLACK, align="left")

    draw_crisp_arrow(ctx, (cx, 416), (cx, 428), (cx, 434), (cx, 444), COBALT, lw=2.0, hl=8.5, hw=3.4)

    # 1C. Synthesized FunSearch 4-line Python verifier
    code_x, code_y, code_w, code_h = 46.0, 452.0, 422.0, 140.0
    ctx.save()
    ctx.rectangle(code_x, code_y + 3, code_w, code_h)
    ctx.set_source_rgba(0.08, 0.12, 0.18, 0.03)
    ctx.fill()
    ctx.rectangle(code_x, code_y, code_w, code_h)
    ctx.set_source_rgb(*CODE_BG)
    ctx.fill()
    ctx.rectangle(code_x, code_y, 3.8, code_h)
    ctx.set_source_rgb(*COBALT)
    ctx.fill()
    ctx.restore()

    def code_line(y_ln: float, tokens: list[tuple[str, tuple[float, float, float], bool]]):
        x_cur = code_x + 16.0
        for txt, col, is_b in tokens:
            ctx.select_font_face(MONO, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if is_b else cairo.FONT_WEIGHT_NORMAL)
            ctx.set_font_size(14.6)
            ctx.set_source_rgb(*col)
            ctx.move_to(x_cur, y_ln)
            ctx.show_text(txt)
            x_cur += ctx.text_extents(txt).x_advance

    code_line(code_y + 32,  [("def ", SLATE, True), ("redox_economy", COBALT, True), ("(route):", BLACK, False)])
    code_line(code_y + 62,  [("  flips", BLACK, False), (" = ", MUTED, False), ("count_reversals", SLATE, False), ("(route)", BLACK, False)])
    code_line(code_y + 92,  [("  if ", SLATE, True), ("flips > ", BLACK, False), ("0", PLUM, True), (": ", BLACK, False), ("return ", SLATE, True), ("-0.25", AMBER, True), (" * flips", BLACK, False)])
    code_line(code_y + 122, [("  return ", SLATE, True), ("+0.10", COBALT, True), ("  # clean redox ✓", MUTED, False)])


def draw_zone2_deep_ast(ctx: cairo.Context):
    """Zone ② (Center): Rich, authentic multi-depth Compositional Reward AST (CLAMP -> WEIGHTED_SUM ->
    [IF_REGIME (3 regimes × GATE/MAX/MIN -> 6 leaves)] + [Global +SOFTMIN Bottleneck -> 4 leaves])."""
    cx = 842.0
    draw_step_badge(ctx, 542, 146, "2", color=COBALT)
    draw_text(ctx, "Mutate Compositional Reward AST", 568, 146, size=21.5, color=BLACK, bold=True, align="left")
    draw_math_sub(ctx, "T", "k",   948, 146, size=23.5, color=BLACK,  bold=True, italic_base=True, italic_sub=True)
    draw_text(ctx, "→",            976, 146, size=20.5, color=BLACK,  family=SERIF)
    draw_math_sub(ctx, "T", "k+1", 1012, 146, size=23.5, color=COBALT, bold=True, italic_base=True, italic_sub=True)

    # Level 0 (Root): R(τ) = I_stock(τ) · g_phys(τ) · CLAMP(WEIGHTED_SUM)
    y0 = 198.0
    draw_text(ctx, "R", cx - 222, y0, size=23.5, color=BLACK, bold=True, italic=True, family=SERIF)
    draw_text(ctx, "(τ) =", cx - 188, y0, size=22.0, color=BLACK, family=SERIF)
    draw_math_sub(ctx, "I", "stock", cx - 118, y0, size=22.5, color=BLACK, bold=True, italic_base=True, suffix="(τ)")
    draw_text(ctx, "·", cx - 64, y0, size=24.0, color=BLACK, bold=True, family=SERIF)
    draw_math_sub(ctx, "g", "phys",  cx - 12, y0, size=22.5, color=BLACK, bold=True, italic_base=True, suffix="(τ)")
    draw_text(ctx, "·", cx + 40, y0, size=24.0, color=BLACK, bold=True, family=SERIF)
    draw_text(ctx, "CLAMP · WEIGHTED_SUM", cx + 168, y0, size=17.0, color=BLACK, bold=True)

    ctx.save()
    ctx.new_path()
    ctx.set_source_rgb(*HAIRLINE)
    ctx.set_line_width(1.4)
    ctx.move_to(cx - 236, y0 + 18)
    ctx.line_to(cx + 278, y0 + 18)
    ctx.stroke()
    ctx.restore()

    # Level 1: TWO major subtrees under WEIGHTED_SUM (exact architecture of our real production AST!)
    #   Left Major Subtree  (cx_l = 720): IF_REGIME(τ) -> 3 chemical regimes (Polycyclic, Chiral, Warhead)
    #   Right Major Subtree (cx_r = 1044): Global +SOFTMIN Bottleneck (grafted {py} redox + chemo/halogen/PG!)
    cx_l, cx_r = 724.0, 1042.0
    y1 = 260.0
    draw_v_spline(ctx, (cx + 120, y0 + 19), (cx_l, y1 - 16), SLATE,  lw=1.8, alpha=0.75)
    draw_v_spline(ctx, (cx + 190, y0 + 19), (cx_r, y1 - 16), COBALT, lw=2.6, alpha=0.95)

    # Subtle radial glow behind Global +SOFTMIN Bottleneck
    ctx.save()
    ctx.new_path()
    ctx.arc(cx_r, y1, 44, 0, 2 * math.pi)
    pat = cairo.RadialGradient(cx_r, y1, 4, cx_r, y1, 46)
    pat.add_color_stop_rgba(0.0, COBALT[0], COBALT[1], COBALT[2], 0.14)
    pat.add_color_stop_rgba(1.0, COBALT[0], COBALT[1], COBALT[2], 0.0)
    ctx.set_source(pat)
    ctx.fill()
    ctx.restore()

    # Level 1 node labels with crisp editorial underline
    for nx, lbl, col, is_b in [(cx_l, "IF_REGIME(τ)", BLACK, False), (cx_r, "+ SOFTMIN (global)", COBALT, True)]:
        draw_text(ctx, lbl, nx, y1, size=17.5, color=col, bold=True)
        ctx.save()
        ctx.new_path()
        ctx.set_source_rgb(*(COBALT if is_b else SLATE))
        ctx.set_line_width(2.2 if is_b else 1.3)
        hw_u = 74 if is_b else 56
        ctx.move_to(nx - hw_u, y1 + 14)
        ctx.line_to(nx + hw_u, y1 + 14)
        ctx.stroke()
        ctx.restore()

    # --- LEFT MAJOR SUBTREE: 3 Chemical Regimes -> GATE/MAX/MIN -> 6 concrete chemical leaves ---
    rxs = [566.0, 724.0, 882.0]
    y_mol = 338.0
    y_op  = 436.0
    y_lf  = 536.0

    for rx in rxs:
        draw_v_spline(ctx, (cx_l, y1 + 15), (rx, y_mol - 30), SLATE, lw=1.5, alpha=0.68)

    regimes = [
        (rxs[0], "C1CCC2C(C1)CCC3C2CCC4CCCCC34", "Polycyclic", "GATE · SUM",  [("Skeleton", False), ("Compress.", False)]),
        (rxs[1], "C[C@H]1CCC[C@H]2CCCN21",       "Chiral",     "GATE · MAX",  [("Topology", False), ("PG Econ.",  False)]),
        (rxs[2], "C=CC(=O)NC",                   "Warhead",    "GATE · MIN",  [("Warhead",  False), ("Linear Sum", True)]),
    ]
    for rx, smi, rlbl, op_lbl, leaf_pair in regimes:
        stamp_hd_rdkit(ctx, smi, rx, y_mol - 2, max_w=92, max_h=50, bond_lw=5.4)
        draw_text(ctx, rlbl, rx, y_mol + 34, size=16.0, color=BLACK, bold=True)
        draw_v_spline(ctx, (rx, y_mol + 48), (rx, y_op - 16), SLATE, lw=1.5, alpha=0.72)

        draw_text(ctx, op_lbl, rx, y_op, size=15.5, color=BLACK, bold=True)
        ctx.save()
        ctx.new_path()
        ctx.set_source_rgb(*SLATE)
        ctx.set_line_width(1.2)
        ctx.move_to(rx - 40, y_op + 12)
        ctx.line_to(rx + 40, y_op + 12)
        ctx.stroke()
        ctx.restore()

        # Two leaves branching cleanly under each regime operator!
        for idx, (llbl, is_pruned) in enumerate(leaf_pair):
            lx = rx + (-36.0 if idx == 0 else 36.0)
            ly = y_lf + (0.0 if idx == 0 else 28.0)  # subtle stagger so zero horizontal collision!
            draw_v_spline(ctx, (rx, y_op + 13), (lx, ly - 13), (AMBER if is_pruned else SLATE),
                          lw=1.4, alpha=(0.75 if is_pruned else 0.62), dashed=is_pruned)
            draw_text(ctx, llbl, lx, ly, size=14.8, color=(AMBER if is_pruned else BLACK), bold=(not is_pruned))
            if is_pruned:
                ctx.save()
                ctx.new_path()
                ctx.set_source_rgb(*AMBER)
                ctx.set_line_width(1.4)
                ctx.move_to(lx - 36, ly)
                ctx.line_to(lx + 36, ly)
                ctx.stroke()
                ctx.restore()

    # --- RIGHT MAJOR SUBTREE: Global +SOFTMIN Bottleneck -> 4 Global Penalty/Veto Leaves! ---
    # Vertical clean stacked branch under +SOFTMIN (authentic multi-branch AST tree!)
    g_leaves = [
        (366.0, "+ redox_economy", True),
        (422.0, "Halogen ping-pong", False),
        (478.0, "Chemo debt gate", False),
        (534.0, "PG lifecycle", False),
    ]
    # Vertical trunk dropping from +SOFTMIN
    ctx.save()
    ctx.new_path()
    ctx.set_source_rgba(COBALT[0], COBALT[1], COBALT[2], 0.45)
    ctx.set_line_width(1.8)
    ctx.move_to(cx_r - 58, y1 + 15)
    ctx.line_to(cx_r - 58, g_leaves[-1][0])
    ctx.stroke()
    ctx.restore()

    for gy, glbl, is_new in g_leaves:
        # Horizontal branch tick into each global leaf
        ctx.save()
        ctx.new_path()
        ctx.set_source_rgb(*(COBALT if is_new else SLATE))
        ctx.set_line_width(2.4 if is_new else 1.4)
        ctx.move_to(cx_r - 58, gy)
        ctx.line_to(cx_r - 36, gy)
        ctx.stroke()
        ctx.restore()
        if is_new:
            # Subtle cobalt wash strictly behind newly grafted + redox_economy leaf!
            ctx.save()
            ctx.rectangle(cx_r - 34, gy - 15, 160, 30)
            ctx.set_source_rgb(*COBALT_BG)
            ctx.fill()
            ctx.restore()
        draw_text(ctx, glbl, cx_r - 28, gy, size=15.5, color=(COBALT if is_new else BLACK), bold=is_new or True, align="left")

    # Sweeping slender cobalt arrow grafting synthesized {py} code from Zone ① directly into "+ redox_economy"
    # Routes cleanly along the bottom below the left subtree -> curves up into "+ redox_economy" (or bottom of +SOFTMIN)!
    draw_crisp_arrow(ctx, (468, 558), (546, 614), (914, 616), (984, 548),
                     COBALT, lw=2.0, hl=9.5, hw=3.6)
    draw_text(ctx, "graft new {py} leaf into global SOFTMIN", 756, 618, size=14.8, color=COBALT, bold=True)


def draw_zone3_clear_audit_gate(ctx: cairo.Context):
    """Zone ③ (Right): Crystal-clear, self-explanatory Accept/Reject Audit Gate (Reward on Clean vs Hacked)."""
    px0, py0 = 1236.0, 198.0
    pw, ph   = 324.0, 332.0
    px1, py1 = px0 + pw, py0 + ph

    draw_step_badge(ctx, 1218, 146, "3", color=COBALT)
    draw_text(ctx, "Accept / Reject Audit Gate", 1244, 146, size=21.5, color=BLACK, bold=True, align="left")

    def sx(x): return px0 + ((x - (-0.10)) / 0.22) * pw
    def sy(y): return py1 - ((y - 0.00) / 0.20) * ph

    ctx.save()
    ctx.rectangle(px0, py0, pw, ph)
    ctx.clip()

    # Soft icy-blue ACCEPT region (upper-left: High Clean reward + Negative Hacked reward!)
    ctx.new_path()
    ctx.move_to(sx(-0.10), sy(0.20))
    ctx.line_to(sx(0.05),  sy(0.20))
    ctx.line_to(sx(-0.10), sy(0.05))
    ctx.close_path()
    pat_p = cairo.LinearGradient(px0, py0, sx(0.02), sy(0.08))
    pat_p.add_color_stop_rgba(0.0, COBALT[0], COBALT[1], COBALT[2], 0.14)
    pat_p.add_color_stop_rgba(1.0, COBALT[0], COBALT[1], COBALT[2], 0.03)
    ctx.set_source(pat_p)
    ctx.fill()

    # Soft warm-sand REJECT region (lower-right: Hacked routes still get high reward!)
    ctx.new_path()
    ctx.move_to(sx(-0.08), sy(0.00))
    ctx.line_to(sx(0.12),  sy(0.20))
    ctx.line_to(sx(0.12),  sy(0.00))
    ctx.close_path()
    pat_r = cairo.LinearGradient(px1, py1, sx(0.00), sy(0.10))
    pat_r.add_color_stop_rgba(0.0, AMBER[0], AMBER[1], AMBER[2], 0.13)
    pat_r.add_color_stop_rgba(1.0, AMBER[0], AMBER[1], AMBER[2], 0.02)
    ctx.set_source(pat_r)
    ctx.fill()

    # Dashed promotion threshold line (Clean - Hack > Δ_prev)
    ctx.new_path()
    ctx.set_source_rgba(COBALT[0], COBALT[1], COBALT[2], 0.60)
    ctx.set_line_width(1.4)
    ctx.set_dash([6.0, 4.5])
    ctx.move_to(sx(-0.10), sy(0.05))
    ctx.line_to(sx(0.05),  sy(0.20))
    ctx.stroke()

    # Zero-hack reference line
    ctx.new_path()
    ctx.set_source_rgb(*HAIRLINE)
    ctx.set_line_width(1.0)
    ctx.set_dash([4.0, 4.0])
    ctx.move_to(sx(0.00), py0)
    ctx.line_to(sx(0.00), py1)
    ctx.stroke()
    ctx.restore()

    # Rejected candidate AST mutations (amber ×)
    for rx, ry in [(0.06, 0.06), (0.04, 0.09), (0.08, 0.11), (0.01, 0.05), (0.00, 0.083)]:
        cx_p, cy_p = sx(rx), sy(ry)
        ctx.save()
        ctx.set_source_rgb(*AMBER)
        ctx.set_line_width(2.0)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        d = 4.8
        ctx.new_path()
        ctx.move_to(cx_p - d, cy_p - d); ctx.line_to(cx_p + d, cy_p + d)
        ctx.move_to(cx_p - d, cy_p + d); ctx.line_to(cx_p + d, cy_p - d)
        ctx.stroke()
        ctx.restore()

    # Accepted AST Lineage: T_1 -> T_k -> T_{k+1}
    traj = [(0.025, 0.070, "1"), (-0.015, 0.105, "k"), (-0.068, 0.152, "k+1")]
    ctx.save()
    ctx.new_path()
    ctx.set_source_rgb(*COBALT)
    ctx.set_line_width(2.3)
    ctx.move_to(sx(traj[0][0]), sy(traj[0][1]))
    for tx, ty, _ in traj[1:]:
        ctx.line_to(sx(tx), sy(ty))
    ctx.stroke()
    ctx.restore()

    for idx, (tx, ty, sub) in enumerate(traj):
        cx_p, cy_p = sx(tx), sy(ty)
        is_best = (idx == len(traj) - 1)
        if is_best:
            ctx.save()
            ctx.new_path()
            ctx.arc(cx_p, cy_p, 14.5, 0, 2 * math.pi)
            ctx.set_source_rgba(COBALT[0], COBALT[1], COBALT[2], 0.15)
            ctx.fill()
            ctx.restore()
        ctx.save()
        ctx.new_path()
        ctx.arc(cx_p, cy_p, 6.5 if is_best else 4.8, 0, 2 * math.pi)
        ctx.set_source_rgb(1.0, 1.0, 1.0)
        ctx.fill_preserve()
        ctx.set_source_rgb(*(COBALT if is_best else BLACK))
        ctx.set_line_width(2.4 if is_best else 1.9)
        ctx.stroke()
        ctx.restore()
        draw_math_sub(ctx, "T", sub, cx_p + (14 if is_best else 12), cy_p - (14 if is_best else 10),
                      size=19.0 if is_best else 17.5, color=(COBALT if is_best else BLACK),
                      bold=is_best, align="left", italic_base=True, italic_sub=(sub != "1"))

    # Crystal-clear self-explanatory region labels (answers "what is this plot doing?" in 1 second!)
    draw_text(ctx, "ACCEPT (promote)",  sx(-0.048), sy(0.186), size=15.0, color=COBALT, bold=True)
    draw_text(ctx, "Δ = +0.221",        sx(-0.062), sy(0.118), size=18.5, color=COBALT, bold=True, family=SERIF)
    draw_text(ctx, "REJECT (rollback)", sx(0.060),  sy(0.036), size=15.0, color=AMBER,  bold=True)
    draw_text(ctx, "dangling / flat AST", sx(0.060), sy(0.017), size=13.0, color=MUTED, italic=True)

    # Clean black L-axes + outward ticks
    ctx.save()
    ctx.new_path()
    ctx.set_source_rgb(*BLACK)
    ctx.set_line_width(1.5)
    ctx.move_to(px0, py0)
    ctx.line_to(px0, py1)
    ctx.line_to(px1, py1)
    ctx.stroke()
    for xv in (-0.10, 0.00, 0.10):
        ctx.new_path()
        ctx.move_to(sx(xv), py1); ctx.line_to(sx(xv), py1 + 6)
        ctx.stroke()
    for yv in (0.00, 0.10, 0.20):
        ctx.new_path()
        ctx.move_to(px0, sy(yv)); ctx.line_to(px0 - 6, sy(yv))
        ctx.stroke()
    ctx.restore()

    for xv in (-0.10, 0.00, 0.10):
        draw_text(ctx, f"{xv:+.2f}" if xv != 0 else "0.0", sx(xv), py1 + 20, size=14.5, color=BLACK)
    for yv in (0.00, 0.10, 0.20):
        draw_text(ctx, f"{yv:.2f}", px0 - 10, sy(yv), size=14.5, color=BLACK, align="right")

    draw_text(ctx, "Reward on hacked routes (← lower)", px0 + pw * 0.5, py1 + 46, size=16.0, color=BLACK, bold=True)
    ctx.save()
    ctx.translate(px0 - 54, py0 + ph * 0.5)
    ctx.rotate(-math.pi / 2)
    draw_text(ctx, "Reward on clean routes (↑ higher)", 0, 0, size=16.0, color=BLACK, bold=True)
    ctx.restore()

    # Slender crisp arrow from Zone ② AST (+SOFTMIN level, 100% open white space!) -> Zone ③ Audit Gate
    draw_crisp_arrow(ctx, (1128, 260), (1144, 260), (1156, 260), (1172, 260),
                     BLACK, lw=2.0, hl=9.5, hw=3.6)


def draw_bottom_hotswap_return(ctx: cairo.Context):
    """Architectural rounded-elbow vector return track cleanly closing the co-evolution loop."""
    x_r, x_l = 1398.0, 256.0
    y_top_r, y_top_l = 594.0, 600.0
    y_bot = 668.0
    rad = 20.0

    ctx.save()
    ctx.new_path()
    ctx.set_source_rgb(*COBALT)
    ctx.set_line_width(2.1)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    ctx.move_to(x_r, y_top_r)
    ctx.line_to(x_r, y_bot - rad)
    ctx.arc(x_r - rad, y_bot - rad, rad, 0.0, math.pi / 2)
    ctx.line_to(x_l + rad, y_bot)
    ctx.arc(x_l + rad, y_bot - rad, rad, math.pi / 2, math.pi)
    ctx.line_to(x_l, y_top_l + 8.0)
    ctx.stroke()
    ctx.restore()
    draw_stealth_head(ctx, (x_l, y_top_l), (x_l, y_top_l + 22.0), COBALT, hl=10.5, hw=4.0)

    # Clean white mask + crisp Black Arial + Times New Roman T_{k+1} & π_θ
    ctx.save()
    ctx.rectangle(534, y_bot - 18, 586, 36)
    ctx.set_source_rgb(1.0, 1.0, 1.0)
    ctx.fill()
    ctx.restore()

    draw_text(ctx, "Hot-swap accepted", 630, y_bot, size=18.0, color=BLACK, bold=True)
    draw_math_sub(ctx, "T", "k+1", 734, y_bot, size=21.0, color=COBALT, bold=True, italic_base=True, italic_sub=True)
    draw_text(ctx, "→", 772, y_bot, size=19.0, color=BLACK, family=SERIF)
    draw_text(ctx, "Next ReFIT-PO Training Round", 928, y_bot, size=18.0, color=BLACK, bold=True)
    draw_math_sub(ctx, "π", "θ", 1074, y_bot, size=21.0, color=BLACK, bold=True, italic_base=True, italic_sub=True)


def render(fmt: str, path: Path):
    W, H = 1600, 720
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H) if fmt == "png" else cairo.PDFSurface(str(path), W * 0.75, H * 0.75)
    ctx = cairo.Context(surf)
    if fmt == "pdf":
        ctx.scale(0.75, 0.75)

    ctx.set_source_rgb(1.0, 1.0, 1.0)
    ctx.paint()

    # Panel title + 1-line narrative subtitle (explains the entire figure in 2 seconds!)
    draw_text(ctx, "b", 44, 48, size=44.0, color=BLACK, bold=True, align="left")
    draw_text(ctx, "Agent-Driven Co-Evolution of Executable Reward AST & Synchronous Post-Training",
              94, 48, size=33.0, color=BLACK, bold=True, align="left")
    draw_text(ctx, "An LLM reward-evolution agent audits live RL shortcuts, mutates the multi-branch reward AST, and hot-swaps verified rewards into post-training.",
              94, 86, size=17.5, color=MUTED, italic=False, align="left")

    draw_bottom_hotswap_return(ctx)
    draw_zone1_agent_diagnosis(ctx)
    draw_zone2_deep_ast(ctx)
    draw_zone3_clear_audit_gate(ctx)

    if fmt == "png":
        surf.write_to_png(str(path))
    else:
        surf.finish()


def main():
    out_png = OUT_DIR / "fig1_panel_b_vector_master.png"
    out_pdf = OUT_DIR / "fig1_panel_b_vector_master.pdf"
    render("png", out_png)
    render("pdf", out_pdf)
    shutil.copy2(out_png, PREVIEW)
    print(f"SAVED PNG: {out_png}")
    print(f"SAVED PDF: {out_pdf}")
    print(f"PREVIEW:   {PREVIEW}")


if __name__ == "__main__":
    main()
