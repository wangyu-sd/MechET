#!/usr/bin/env python3
"""Render Figure 1 Panel b — Swiss Editorial Pure-Vector Master (Nature Machine Intelligence).

Architecture:
  - 100% pure-vector Cairo PDF (embedded selectable Arial + Times New Roman + DejaVu Sans Mono)
  - Strictly curated 2-accent Mineral-Paper palette (Deep Mineral Teal #245B6E + Muted Ochre #B5653B
    on Warm Stone #F7F6F2 + Carbon Ink #181A1F + Paper White #FFFFFF)
  - Zero drop shadows, zero glowing halos, zero clipart icons, zero empty Graphviz circles
  - Architectural orthogonal-filleted bus connectors + auto-measured typographic AST chips
  - Real verified audit metrics from coevolution_state.json (Δ: +0.083 -> +0.221, 2.7x)
"""
from __future__ import annotations

import math
import shutil
from pathlib import Path
import cairo

OUT_DIR = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig1_20261209")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PDF = OUT_DIR / "fig1_panel_b_swiss_editorial.pdf"
OUT_PNG = OUT_DIR / "fig1_panel_b_swiss_editorial.png"
PREVIEW = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig1_panel_b_swiss_editorial_preview.png")

# Strict 3-font publication typography
SANS  = "Arial"
SERIF = "Times New Roman"
MONO  = "DejaVu Sans Mono"

# Curated 2-accent Mineral-Paper palette
WHITE      = (1.000, 1.000, 1.000)   # #FFFFFF
WARM_STONE = (0.969, 0.965, 0.949)   # #F7F6F2
STONE_LINE = (0.780, 0.773, 0.745)   # #C7C5BE
INK        = (0.094, 0.102, 0.122)   # #181A1F
GRAPHITE   = (0.388, 0.416, 0.459)   # #636A75
TEAL       = (0.141, 0.357, 0.431)   # #245B6E
TEAL_WASH  = (0.922, 0.949, 0.961)   # #EBF2F5
TEAL_LINE  = (0.580, 0.725, 0.776)   # #94B9C6
OCHRE      = (0.710, 0.396, 0.231)   # #B5653B
OCHRE_WASH = (0.984, 0.949, 0.925)   # #FBF2EC
OCHRE_LINE = (0.855, 0.686, 0.592)   # #DAAFA0


# ---------------------------------------------------------------------------
# Typography & Math Primitives (100% Vector, Zero Missing Glyphs)
# ---------------------------------------------------------------------------
def measure_text(ctx: cairo.Context, text: str, size: float,
                 bold: bool = False, italic: bool = False, family: str = SANS):
    ctx.save()
    ctx.select_font_face(
        family,
        cairo.FONT_SLANT_ITALIC if italic else cairo.FONT_SLANT_NORMAL,
        cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL,
    )
    ctx.set_font_size(size)
    ext = ctx.text_extents(text)
    ctx.restore()
    return ext


def draw_text(ctx: cairo.Context, text: str, x: float, y: float, size: float,
              color=INK, bold: bool = False, italic: bool = False,
              family: str = SANS, align: str = "center"):
    ctx.save()
    ctx.select_font_face(
        family,
        cairo.FONT_SLANT_ITALIC if italic else cairo.FONT_SLANT_NORMAL,
        cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL,
    )
    ctx.set_font_size(size)
    ext = ctx.text_extents(text)
    if align == "center":
        tx = x - (ext.width / 2.0 + ext.x_bearing)
    elif align == "right":
        tx = x - (ext.width + ext.x_bearing)
    else:
        tx = x - ext.x_bearing
    ty = y - (ext.height / 2.0 + ext.y_bearing)
    ctx.set_source_rgb(*color)
    ctx.move_to(tx, ty)
    ctx.show_text(text)
    ctx.restore()
    return ext.width


def draw_math_sub(ctx: cairo.Context, base: str, sub: str, x: float, y: float,
                  size: float, color=INK, bold: bool = True,
                  italic_base: bool = True, italic_sub: bool = True, align: str = "center") -> float:
    ctx.save()
    ctx.select_font_face(
        SERIF,
        cairo.FONT_SLANT_ITALIC if italic_base else cairo.FONT_SLANT_NORMAL,
        cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL,
    )
    ctx.set_font_size(size)
    eb = ctx.text_extents(base)
    ctx.select_font_face(
        SERIF,
        cairo.FONT_SLANT_ITALIC if italic_sub else cairo.FONT_SLANT_NORMAL,
        cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL,
    )
    ctx.set_font_size(size * 0.62)
    es = ctx.text_extents(sub)
    total_w = eb.x_advance + es.x_advance - size * 0.03
    if align == "center":
        x0 = x - total_w / 2.0
    elif align == "right":
        x0 = x - total_w
    else:
        x0 = x
    y_base = y + size * 0.30
    ctx.set_source_rgb(*color)
    ctx.select_font_face(
        SERIF,
        cairo.FONT_SLANT_ITALIC if italic_base else cairo.FONT_SLANT_NORMAL,
        cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL,
    )
    ctx.set_font_size(size)
    ctx.move_to(x0, y_base)
    ctx.show_text(base)
    ctx.select_font_face(
        SERIF,
        cairo.FONT_SLANT_ITALIC if italic_sub else cairo.FONT_SLANT_NORMAL,
        cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL,
    )
    ctx.set_font_size(size * 0.62)
    ctx.move_to(x0 + eb.x_advance - size * 0.03, y_base + size * 0.22)
    ctx.show_text(sub)
    ctx.restore()
    return total_w


# ---------------------------------------------------------------------------
# Architectural Vector Primitives (Zero Glow, Zero Shadows, Crisp Geometry)
# ---------------------------------------------------------------------------
def rounded_rect_path(ctx: cairo.Context, x: float, y: float, w: float, h: float, r: float):
    r = min(r, w / 2.0, h / 2.0)
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


def draw_chip(ctx: cairo.Context, cx: float, cy: float, text: str, size: float = 15.0,
              fill=WARM_STONE, stroke=STONE_LINE, text_col=INK,
              lw: float = 1.0, px: float = 16.0, py: float = 9.0, r: float = 6.0,
              bold: bool = True, family: str = SANS, dashed: bool = False,
              strikethrough: bool = False) -> tuple[float, float, float, float]:
    ext = measure_text(ctx, text, size, bold=bold, family=family)
    w = ext.width + 2.0 * px
    h = size + 2.0 * py
    x0, y0 = cx - w / 2.0, cy - h / 2.0
    ctx.save()
    rounded_rect_path(ctx, x0, y0, w, h, r)
    ctx.set_source_rgb(*fill)
    ctx.fill_preserve()
    if stroke is not None and lw > 0:
        ctx.set_source_rgb(*stroke)
        ctx.set_line_width(lw)
        if dashed:
            ctx.set_dash([5.0, 4.0])
        ctx.stroke()
    ctx.restore()
    draw_text(ctx, text, cx, cy, size=size, color=text_col, bold=bold, family=family)
    if strikethrough:
        ctx.save()
        ctx.set_source_rgb(*OCHRE)
        ctx.set_line_width(1.4)
        ctx.move_to(x0 + 10, cy)
        ctx.line_to(x0 + w - 10, cy)
        ctx.stroke()
        ctx.restore()
    return (x0, y0, x0 + w, y0 + h)


def draw_py_chip(ctx: cairo.Context, cx: float, cy: float, code_tag: str, label: str,
                 size: float = 14.5, px: float = 14.0, py: float = 9.5, r: float = 6.0):
    """Hero Mineral Teal chip with mono {py} badge + crisp white verifier name."""
    e_tag = measure_text(ctx, code_tag, size - 0.5, bold=True, family=MONO)
    e_lbl = measure_text(ctx, label, size, bold=True, family=SANS)
    gap = 8.0
    w = e_tag.width + gap + e_lbl.width + 2.0 * px
    h = size + 2.0 * py
    x0, y0 = cx - w / 2.0, cy - h / 2.0
    ctx.save()
    rounded_rect_path(ctx, x0, y0, w, h, r)
    ctx.set_source_rgb(*TEAL)
    ctx.fill()
    ctx.restore()
    tx = x0 + px
    draw_text(ctx, code_tag, tx, cy, size=size - 0.5, color=(0.82, 0.92, 0.95), bold=True, family=MONO, align="left")
    draw_text(ctx, label, tx + e_tag.width + gap, cy, size=size, color=WHITE, bold=True, family=SANS, align="left")
    return (x0, y0, x0 + w, y0 + h)


def draw_arrow_head(ctx: cairo.Context, tip: tuple[float, float], angle: float,
                    color=TEAL, length: float = 9.0, half_w: float = 3.8):
    ctx.save()
    ctx.translate(tip[0], tip[1])
    ctx.rotate(angle)
    ctx.set_source_rgb(*color)
    ctx.move_to(0, 0)
    ctx.line_to(-length, -half_w)
    ctx.line_to(-length * 0.78, 0)
    ctx.line_to(-length, half_w)
    ctx.close_path()
    ctx.fill()
    ctx.restore()


def draw_filleted_polyline(ctx: cairo.Context, pts: list[tuple[float, float]],
                           color=GRAPHITE, lw: float = 1.1, r: float = 10.0,
                           dashed: bool = False, arrow_end: bool = False):
    """Draw a precision Swiss-architectural orthogonal/angled polyline with exact rounded corners."""
    if len(pts) < 2:
        return
    ctx.save()
    ctx.set_source_rgb(*color)
    ctx.set_line_width(lw)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    if dashed:
        ctx.set_dash([5.5, 4.5])
    ctx.move_to(*pts[0])
    for i in range(1, len(pts) - 1):
        p_prev, p_cur, p_next = pts[i - 1], pts[i], pts[i + 1]
        v1 = (p_prev[0] - p_cur[0], p_prev[1] - p_cur[1])
        v2 = (p_next[0] - p_cur[0], p_next[1] - p_cur[1])
        l1 = math.hypot(*v1)
        l2 = math.hypot(*v2)
        cr = min(r, l1 / 2.2, l2 / 2.2)
        if cr < 0.5:
            ctx.line_to(*p_cur)
            continue
        a = (p_cur[0] + v1[0] / l1 * cr, p_cur[1] + v1[1] / l1 * cr)
        b = (p_cur[0] + v2[0] / l2 * cr, p_cur[1] + v2[1] / l2 * cr)
        ctx.line_to(*a)
        ctx.curve_to(p_cur[0], p_cur[1], p_cur[0], p_cur[1], b[0], b[1])
    ctx.line_to(*pts[-1])
    ctx.stroke()
    ctx.restore()
    if arrow_end:
        p_prev, p_end = pts[-2], pts[-1]
        ang = math.atan2(p_end[1] - p_prev[1], p_end[0] - p_prev[0])
        draw_arrow_head(ctx, p_end, ang, color=color, length=9.5, half_w=4.0)


def draw_ortho_bus(ctx: cairo.Context, p_top: tuple[float, float], p_bot: tuple[float, float],
                   bus_y: float, color=GRAPHITE, lw: float = 1.1, r: float = 10.0, dashed: bool = False):
    """Vertical drop -> rounded elbow -> horizontal bus -> rounded elbow -> vertical drop."""
    if abs(p_top[0] - p_bot[0]) < 1.0:
        draw_filleted_polyline(ctx, [p_top, p_bot], color=color, lw=lw, r=r, dashed=dashed)
    else:
        pts = [p_top, (p_top[0], bus_y), (p_bot[0], bus_y), p_bot]
        draw_filleted_polyline(ctx, pts, color=color, lw=lw, r=r, dashed=dashed)


# ---------------------------------------------------------------------------
# Zone 1: Upper Policy Rollout Divergence Strip
# ---------------------------------------------------------------------------
def draw_zone1_policy_rollouts(ctx: cairo.Context):
    # Subtle section header
    draw_text(ctx, "Policy Rollouts", 464, 100, size=18.5, color=INK, bold=True, align="left")
    draw_math_sub(ctx, "π", "θ", 605, 99, size=20.5, color=TEAL, bold=True, align="left")

    # Policy anchor chip (solid Mineral Teal)
    px, py = 332.0, 188.0
    w, h = 114.0, 44.0
    ctx.save()
    rounded_rect_path(ctx, px - w / 2, py - h / 2, w, h, 7.0)
    ctx.set_source_rgb(*TEAL)
    ctx.fill()
    ctx.restore()
    draw_text(ctx, "Policy", px - 14, py, size=16.5, color=WHITE, bold=True)
    draw_math_sub(ctx, "π", "θ", px + 32, py - 1, size=19.5, color=WHITE, bold=True)

    # --- Upper Track: Clean Route (progressively shrinking nodes = complexity compression) ---
    y_clean = 148.0
    draw_filleted_polyline(ctx, [(px + w / 2, py - 6), (424, py - 6), (424, y_clean), (484, y_clean)],
                           color=TEAL, lw=1.6, r=10.0)
    clean_nodes = [(504.0, 11.5), (618.0, 9.2), (732.0, 7.2), (846.0, 5.5)]
    for i in range(len(clean_nodes) - 1):
        x1, r1 = clean_nodes[i]
        x2, r2 = clean_nodes[i + 1]
        draw_filleted_polyline(ctx, [(x1 + r1 + 3, y_clean), (x2 - r2 - 4, y_clean)],
                               color=TEAL, lw=1.6, arrow_end=True)
    for nx, nr in clean_nodes:
        ctx.save()
        ctx.arc(nx, y_clean, nr, 0, 2 * math.pi)
        ctx.set_source_rgb(*TEAL_WASH)
        ctx.fill_preserve()
        ctx.set_source_rgb(*TEAL)
        ctx.set_line_width(1.8)
        ctx.stroke()
        ctx.restore()
    # Solid terminal stock dot inside last node
    ctx.save()
    ctx.arc(clean_nodes[-1][0], y_clean, 2.5, 0, 2 * math.pi)
    ctx.set_source_rgb(*TEAL)
    ctx.fill()
    ctx.restore()

    draw_text(ctx, "Clean route", 880, y_clean - 6, size=16.5, color=TEAL, bold=True, align="left")
    draw_text(ctx, "Target", 880, y_clean + 15, size=13.0, color=GRAPHITE, align="left")
    draw_text(ctx, "→", 921, y_clean + 15, size=13.5, color=GRAPHITE, family=SERIF, align="left")
    draw_text(ctx, "stock (complexity ↓)", 937, y_clean + 15, size=13.0, color=GRAPHITE, align="left")

    # --- Lower Track: Shortcut Loop (equal-sized nodes oscillating A <-> B) ---
    y_hack = 232.0
    draw_filleted_polyline(ctx, [(px + w / 2, py + 6), (424, py + 6), (424, y_hack), (516, y_hack)],
                           color=OCHRE, lw=1.5, r=10.0, dashed=True)
    x_a, x_b, r_hk = 534.0, 694.0, 10.0
    # Upper forward arc A -> B
    ctx.save()
    ctx.set_source_rgb(*OCHRE)
    ctx.set_line_width(1.6)
    ctx.move_to(x_a + 12, y_hack - 7)
    ctx.curve_to(x_a + 52, y_hack - 26, x_b - 52, y_hack - 26, x_b - 13, y_hack - 8)
    ctx.stroke()
    ctx.restore()
    draw_arrow_head(ctx, (x_b - 11, y_hack - 7), 0.36, color=OCHRE, length=8.5, half_w=3.5)

    # Lower reverse dashed arc B -> A
    ctx.save()
    ctx.set_source_rgb(*OCHRE)
    ctx.set_line_width(1.6)
    ctx.set_dash([4.5, 3.5])
    ctx.move_to(x_b - 12, y_hack + 7)
    ctx.curve_to(x_b - 52, y_hack + 26, x_a + 52, y_hack + 26, x_a + 13, y_hack + 8)
    ctx.stroke()
    ctx.restore()
    draw_arrow_head(ctx, (x_a + 11, y_hack + 7), math.pi + 0.36, color=OCHRE, length=8.5, half_w=3.5)

    for nx in (x_a, x_b):
        ctx.save()
        ctx.arc(nx, y_hack, r_hk, 0, 2 * math.pi)
        ctx.set_source_rgb(*OCHRE_WASH)
        ctx.fill_preserve()
        ctx.set_source_rgb(*OCHRE)
        ctx.set_line_width(1.8)
        ctx.stroke()
        ctx.restore()

    draw_text(ctx, "Shortcut loop", (x_a + x_b) / 2.0, y_hack - 30, size=15.5, color=OCHRE, bold=True)
    draw_text(ctx, "PG / redox ping-pong", (x_a + x_b) / 2.0, y_hack + 34, size=13.0, color=GRAPHITE)


# ---------------------------------------------------------------------------
# Zone 2: Central Hero — Evolving Reward AST (T_k -> T_{k+1})
# ---------------------------------------------------------------------------
def draw_evolved_wash(ctx: cairo.Context):
    """Whisper-light borderless Mineral Teal wash behind ONLY the evolved +SOFTMIN subtree."""
    ctx.save()
    rounded_rect_path(ctx, 676, 412, 336, 218, 10.0)
    ctx.set_source_rgba(TEAL_WASH[0], TEAL_WASH[1], TEAL_WASH[2], 0.62)
    ctx.fill()
    ctx.restore()


def draw_zone2_evolving_ast(ctx: cairo.Context):
    # Coordinates of AST hierarchy
    p_root = (676.0, 354.0)
    p_reg  = (498.0, 456.0)
    p_sm   = (844.0, 456.0)

    p_g1   = (386.0, 562.0)   # Warhead
    p_g2   = (498.0, 562.0)   # Polycyclic
    p_g3   = (606.0, 562.0)   # Chiral

    p_py   = (778.0, 562.0)   # {py} PingPongGuard
    p_pg   = (936.0, 562.0)   # PG Economy
    p_prn  = (1078.0, 562.0)  # Additive Term (Pruned)

    # --- Orthogonal Filleted Bus Connectors (drawn behind chips) ---
    # Level 0 -> Level 1
    draw_ortho_bus(ctx, (p_root[0], p_root[1] + 18), (p_reg[0], p_reg[1] - 18), bus_y=404.0, color=GRAPHITE, lw=1.0)
    draw_ortho_bus(ctx, (p_root[0], p_root[1] + 18), (p_sm[0],  p_sm[1] - 18),  bus_y=404.0, color=TEAL,     lw=2.1)

    # Level 1 -> Level 2 (Left retained IF_REGIME)
    for pg in (p_g1, p_g2, p_g3):
        draw_ortho_bus(ctx, (p_reg[0], p_reg[1] + 18), (pg[0], pg[1] - 17), bus_y=510.0, color=GRAPHITE, lw=0.95)

    # Level 1 -> Level 2 (Right evolved +SOFTMIN)
    draw_ortho_bus(ctx, (p_sm[0], p_sm[1] + 18), (p_py[0],  p_py[1] - 18),  bus_y=510.0, color=TEAL,  lw=2.1)
    draw_ortho_bus(ctx, (p_sm[0], p_sm[1] + 18), (p_pg[0],  p_pg[1] - 17),  bus_y=510.0, color=TEAL,  lw=1.3)
    # Pruned ochre branch continues cleanly rightward off the horizontal bus (no overlap on Teal stem!)
    draw_filleted_polyline(ctx, [(p_pg[0], 510.0), (p_prn[0], 510.0), (p_prn[0], p_prn[1] - 17)],
                           color=OCHRE, lw=1.25, r=10.0, dashed=True)

    # --- AST Operator Chips ---
    draw_chip(ctx, *p_root, "CLAMP · SUM", size=14.5, fill=WARM_STONE, stroke=STONE_LINE,
              text_col=INK, lw=1.1, px=18, py=9, family=MONO)

    draw_chip(ctx, *p_reg, "IF_REGIME", size=14.0, fill=WARM_STONE, stroke=STONE_LINE,
              text_col=INK, lw=1.0, px=16, py=9, family=MONO)

    draw_chip(ctx, *p_sm, "+ SOFTMIN", size=15.0, fill=WHITE, stroke=TEAL,
              text_col=TEAL, lw=1.8, px=18, py=9.5, family=MONO)

    # Compact mathematical bottleneck formula cleanly placed in upper-right of evolved wash
    draw_text(ctx, "−", 928, 430, size=14.5, color=TEAL, family=SERIF, align="left")
    draw_text(ctx, "τ", 937, 430, size=15.0, color=TEAL, family=SERIF, italic=True, align="left")
    draw_text(ctx, "log ∑ exp(−", 947, 430, size=13.5, color=TEAL, family=SERIF, align="left")
    draw_math_sub(ctx, "r", "i", 1013, 429, size=14.5, color=TEAL, bold=False, align="left")
    draw_text(ctx, "/", 1023, 430, size=13.5, color=TEAL, family=SERIF, align="left")
    draw_text(ctx, "τ", 1029, 430, size=14.5, color=TEAL, family=SERIF, italic=True, align="left")
    draw_text(ctx, ")", 1037, 430, size=13.5, color=TEAL, family=SERIF, align="left")

    # Retained regime leaves
    for p, lbl in [(p_g1, "Warhead"), (p_g2, "Polycyclic"), (p_g3, "Chiral")]:
        draw_chip(ctx, *p, lbl, size=13.8, fill=WARM_STONE, stroke=STONE_LINE,
                  text_col=GRAPHITE, lw=0.9, px=13, py=8, bold=True)

    # Newly synthesized executable verifier leaf (Hero Solid Teal chip)
    draw_py_chip(ctx, *p_py, "{py}", "PingPongGuard", size=13.8, px=13, py=9)
    draw_text(ctx, "Synthesized verifier", p_py[0], p_py[1] + 34, size=13.5, color=TEAL, bold=True)

    # Retained global verifier leaf
    draw_chip(ctx, *p_pg, "PG Economy", size=13.5, fill=WHITE, stroke=TEAL_LINE,
              text_col=TEAL, lw=1.1, px=12, py=8, bold=True)

    # Pruned shortcut-prone leaf
    draw_chip(ctx, *p_prn, "Additive Term", size=13.5, fill=OCHRE_WASH, stroke=OCHRE_LINE,
              text_col=OCHRE, lw=1.1, px=12, py=8, bold=False, dashed=True, strikethrough=True)
    draw_text(ctx, "Pruned", p_prn[0], p_prn[1] + 34, size=13.5, color=OCHRE, bold=True)

    # Hero Section Caption at bottom
    draw_text(ctx, "Evolving Reward AST", 650, 678, size=20.0, color=INK, bold=True)
    draw_math_sub(ctx, "T", "k",   786, 677, size=22.0, color=INK,  bold=True)
    draw_text(ctx, "→",            814, 677, size=19.5, color=INK,  family=SERIF)
    draw_math_sub(ctx, "T", "k+1", 849, 677, size=22.0, color=TEAL, bold=True)


# ---------------------------------------------------------------------------
# Zone 3 & Zone 4: Architectural Closed-Loop Rails (Agent + Pareto Gate)
# ---------------------------------------------------------------------------
def draw_outer_rails(ctx: cairo.Context):
    # === RIGHT RAIL: Shortcut loop (708, 232) -> Co-Evolution Agent (1210) -> +SOFTMIN (922, 456) ===
    x_r = 1206.0
    # Upper half (Ochre -> transitions cleanly at Agent milestone y=346)
    draw_filleted_polyline(ctx, [(708, 232), (x_r, 232), (x_r, 344)], color=OCHRE, lw=1.6, r=14.0)
    # Lower half (Mineral Teal into +SOFTMIN chip right edge)
    draw_filleted_polyline(ctx, [(x_r, 344), (x_r, 456), (924, 456)], color=TEAL, lw=1.7, r=14.0, arrow_end=True)

    # Minimal Swiss milestone diamond/dot on right rail
    ctx.save()
    ctx.arc(x_r, 344, 5.5, 0, 2 * math.pi)
    ctx.set_source_rgb(*WHITE)
    ctx.fill_preserve()
    ctx.set_source_rgb(*TEAL)
    ctx.set_line_width(2.2)
    ctx.stroke()
    ctx.restore()

    # Right editorial callout block (clean, open typography, zero boxes)
    rx = x_r + 22.0
    draw_text(ctx, "Co-Evolution Agent", rx, 318, size=18.5, color=INK, bold=True, align="left")
    draw_text(ctx, "1. Diagnose shortcut", rx, 346, size=14.5, color=GRAPHITE, align="left")
    draw_text(ctx, "2. Mutate AST &", rx, 372, size=14.5, color=TEAL, bold=True, align="left")
    draw_text(ctx, "+{py}", rx + 114, 372, size=14.0, color=TEAL, bold=True, family=MONO, align="left")

    # === LEFT RAIL: AST (336, 562) -> Pareto Gate (130) -> ReFIT-PO -> Policy (270, 188) ===
    x_l = 128.0
    draw_filleted_polyline(ctx, [(332, 562), (x_l, 562), (x_l, 188), (270, 188)],
                           color=TEAL, lw=1.7, r=14.0, arrow_end=True)

    # Minimal milestone dot at Pareto Gate (y=398)
    ctx.save()
    ctx.arc(x_l, 398, 5.5, 0, 2 * math.pi)
    ctx.set_source_rgb(*WHITE)
    ctx.fill_preserve()
    ctx.set_source_rgb(*TEAL)
    ctx.set_line_width(2.2)
    ctx.stroke()
    ctx.restore()

    # Inline Quantitative Micro-Bar at Pareto Gate (real data from coevolution_state.json!)
    gx = x_l + 24.0
    draw_text(ctx, "Pareto Gate", gx, 356, size=18.5, color=INK, bold=True, align="left")

    # Micro-bar 1: T_k (+0.083)
    y_b1 = 388.0
    draw_math_sub(ctx, "T", "k", gx, y_b1, size=14.5, color=GRAPHITE, bold=True, align="left")
    ctx.save()
    rounded_rect_path(ctx, gx + 34, y_b1 - 5.0, 34.0, 10.0, 2.5)
    ctx.set_source_rgb(*STONE_LINE)
    ctx.fill()
    ctx.restore()
    draw_text(ctx, "+0.083", gx + 76, y_b1, size=13.5, color=GRAPHITE, align="left")

    # Micro-bar 2: T_{k+1} (+0.221, 2.7x)
    y_b2 = 414.0
    draw_math_sub(ctx, "T", "k+1", gx, y_b2, size=14.5, color=TEAL, bold=True, align="left")
    ctx.save()
    rounded_rect_path(ctx, gx + 34, y_b2 - 5.0, 90.0, 10.0, 2.5)
    ctx.set_source_rgb(*TEAL)
    ctx.fill()
    ctx.restore()
    draw_text(ctx, "+0.221", gx + 132, y_b2, size=13.5, color=TEAL, bold=True, align="left")

    # Micro-caption: Δ = R_clean - R_hack (2.7x)
    draw_text(ctx, "Δ", gx, 442, size=14.0, color=GRAPHITE, family=SERIF, bold=True, align="left")
    draw_text(ctx, "margin (2.7×)", gx + 14, 442, size=13.0, color=GRAPHITE, align="left")

    # Upper-left return annotation: ReFIT-PO
    draw_text(ctx, "ReFIT-PO", 142, 146, size=18.0, color=TEAL, bold=True, align="left")
    draw_text(ctx, "Sync reward update", 142, 169, size=13.8, color=GRAPHITE, align="left")


def main():
    W, H = 1480.0, 730.0
    for fmt, path in (("png", OUT_PNG), ("pdf", OUT_PDF)):
        surf = (
            cairo.ImageSurface(cairo.FORMAT_ARGB32, int(W), int(H))
            if fmt == "png"
            else cairo.PDFSurface(str(path), W * 0.75, H * 0.75)
        )
        ctx = cairo.Context(surf)
        if fmt == "pdf":
            ctx.scale(0.75, 0.75)

        ctx.set_source_rgb(*WHITE)
        ctx.paint()

        # Panel Header (Swiss left-aligned, tight editorial hierarchy)
        draw_text(ctx, "b", 44, 44, size=42.0, color=INK, bold=True, align="left")
        draw_text(ctx, "Policy–Reward Co-Evolution", 92, 44, size=31.0, color=INK, bold=True, align="left")

        draw_evolved_wash(ctx)
        draw_outer_rails(ctx)
        draw_zone1_policy_rollouts(ctx)
        draw_zone2_evolving_ast(ctx)

        if fmt == "png":
            surf.write_to_png(str(path))
        else:
            surf.finish()

    shutil.copy2(OUT_PNG, PREVIEW)
    print(f"SAVED SWISS EDITORIAL PDF: {OUT_PDF}")
    print(f"SAVED SWISS EDITORIAL PNG: {OUT_PNG}")
    print(f"PREVIEW:                   {PREVIEW}")


if __name__ == "__main__":
    main()
