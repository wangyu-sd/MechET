#!/usr/bin/env python3
"""Render Figure 1 Panel b: Bilevel Tree-Credit Post-Training (ReFIT-PO).

Visual grammar: Weighted Hierarchical Tree-Credit Topology + Per-Turn Advantage Profile
(ZERO flowchart boxes, ZERO textbook BE-matrix filler — 100% core Retro-E-Plan RL innovation!).

Matches the exact ultra-low-saturation Morandi Nature Machine Intelligence palette of Panel a:
  - Canvas: #FFFFFF pure white
  - Ink:    #24292F charcoal
  - Slate:  #4B6A88 Nordic slate-blue (shared prefix / policy)
  - Sage:   #4F7B6E dusty sage (+A clean convergent subtree credit)
  - Clay:   #B56555 muted terracotta (-A pruned / failed fork penalty)

Outputs 300-DPI PNG + print-ready vector PDF.
"""
from __future__ import annotations

import math
import shutil
from pathlib import Path

import cairo

OUT_DIR = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig1_20261209")
OUT_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig1_panel_b_refitpo_preview.png")

INK        = (0.141, 0.161, 0.184)   # #24292F
MUTED      = (0.431, 0.467, 0.506)   # #6E7781
SLATE      = (0.294, 0.416, 0.533)   # #4B6A88
SLATE_PALE = (0.918, 0.941, 0.961)   # #EAF0F5
SAGE       = (0.310, 0.482, 0.431)   # #4F7B6E
SAGE_PALE  = (0.894, 0.941, 0.922)   # #E4F0EB
CLAY       = (0.710, 0.396, 0.333)   # #B56555
CLAY_PALE  = (0.965, 0.914, 0.902)   # #F6E9E6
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


def draw_curve(ctx: cairo.Context, p0, p1, color, lw: float, dashed: bool = False, alpha: float = 1.0):
    ctx.save()
    ctx.new_path()
    ctx.set_source_rgba(color[0], color[1], color[2], alpha)
    ctx.set_line_width(lw)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    if dashed:
        ctx.set_dash([10.0, 8.0])
    mx = 0.5 * (p0[0] + p1[0])
    ctx.move_to(p0[0], p0[1])
    ctx.curve_to(mx, p0[1], mx, p1[1], p1[0], p1[1])
    ctx.stroke()
    ctx.restore()


def draw_backprop_chevron(ctx: cairo.Context, p0, p1, frac: float, color, size: float = 10.0):
    """Draw a tiny delicate backward-credit chevron pointing from child p1 back toward parent p0."""
    mx = 0.5 * (p0[0] + p1[0])
    t = frac
    # Cubic Bezier point & tangent
    def b(t_):
        mt = 1.0 - t_
        x = mt**3 * p0[0] + 3*mt**2*t_ * mx + 3*mt*t_**2 * mx + t_**3 * p1[0]
        y = mt**3 * p0[1] + 3*mt**2*t_ * p0[1] + 3*mt*t_**2 * p1[1] + t_**3 * p1[1]
        return x, y
    x, y = b(t)
    x2, y2 = b(max(0.0, t - 0.04))  # pointing backward (child -> parent)
    dx, dy = x2 - x, y2 - y
    L = math.hypot(dx, dy) + 1e-8
    ux, uy = dx / L, dy / L
    nx, ny = -uy, ux
    ctx.save()
    ctx.new_path()
    ctx.set_source_rgb(*color)
    ctx.move_to(x + ux * size, y + uy * size)
    ctx.line_to(x - ux * (size * 0.5) + nx * (size * 0.65), y - uy * (size * 0.5) + ny * (size * 0.65))
    ctx.line_to(x - ux * (size * 0.15), y - uy * (size * 0.15))
    ctx.line_to(x - ux * (size * 0.5) - nx * (size * 0.65), y - uy * (size * 0.5) - ny * (size * 0.65))
    ctx.close_path()
    ctx.fill()
    ctx.restore()


def draw_node(ctx: cairo.Context, x: float, y: float, title: str, sub: str,
              fill, stroke, r: float = 34.0, halo: bool = False):
    ctx.save()
    if halo:
        ctx.new_path()
        ctx.arc(x, y, r + 9.0, 0, 2 * math.pi)
        ctx.set_source_rgba(stroke[0], stroke[1], stroke[2], 0.14)
        ctx.fill()
    ctx.new_path()
    ctx.arc(x, y, r, 0, 2 * math.pi)
    ctx.set_source_rgb(*fill)
    ctx.fill_preserve()
    ctx.set_source_rgb(*stroke)
    ctx.set_line_width(3.0)
    ctx.stroke()
    ctx.restore()
    if sub:
        draw_text(ctx, title, x, y - 9.0, size=20.5, color=stroke, bold=True)
        draw_text(ctx, sub,   x, y + 13.0, size=15.0, color=MUTED, bold=True)
    else:
        draw_text(ctx, title, x, y, size=20.0, color=stroke, bold=True)


def draw_bilevel_tree(ctx: cairo.Context):
    """Left 62%: Weighted AND-OR tree topology showing bottom-up subtree credit backup
    (clean winning subtree gets +A, failed fork gets -A without contaminating shared prefix!)."""
    draw_text(ctx, "Macro AND-OR Subtree Credit Backup", 390, 128, size=26.5, color=SLATE, bold=True)
    draw_text(ctx, "Isolates clean convergent subtrees from failed suffix forks", 390, 159, size=19.0, color=MUTED)

    p_root = (112, 370)
    p_s1   = (310, 325)
    p_p1   = (310, 505)   # Failed import fork
    p_i1   = (520, 250)
    p_nbu  = (520, 385)   # Stock 1
    p_p2   = (520, 515)   # Failed flow fork
    p_stA  = (705, 200)   # Stock A
    p_stB  = (705, 300)   # MsCl

    # Soft credit glow ribbons along the winning subtree
    for a, b in [(p_root, p_s1), (p_s1, p_i1), (p_s1, p_nbu), (p_i1, p_stA), (p_i1, p_stB)]:
        draw_curve(ctx, a, b, SAGE, lw=18.0, alpha=0.14)

    # Pruned / penalized branches (-A)
    for a, b in [(p_root, p_p1), (p_s1, p_p2)]:
        draw_curve(ctx, a, b, CLAY, lw=13.0, alpha=0.11)
        draw_curve(ctx, a, b, CLAY, lw=3.4, dashed=True)
        draw_backprop_chevron(ctx, a, b, 0.56, CLAY, size=11.0)

    # Winning branches (+A) with backward credit chevrons
    draw_curve(ctx, p_root, p_s1,  SLATE, lw=4.5)
    draw_curve(ctx, p_s1,   p_i1,  SAGE,  lw=4.8)
    draw_curve(ctx, p_s1,   p_nbu, SAGE,  lw=4.0)
    draw_curve(ctx, p_i1,   p_stA, SAGE,  lw=4.2)
    draw_curve(ctx, p_i1,   p_stB, SAGE,  lw=4.2)

    for a, b, col in [(p_i1, p_stA, SAGE), (p_i1, p_stB, SAGE), (p_s1, p_i1, SAGE), (p_s1, p_nbu, SAGE), (p_root, p_s1, SLATE)]:
        draw_backprop_chevron(ctx, a, b, 0.54, col, size=11.5)

    # Edge advantage annotations
    draw_text(ctx, "shared prefix", 206, 314, size=16.5, color=SLATE, bold=True)
    draw_text(ctx, "+A(sub)", 414, 248, size=19.0, color=SAGE, bold=True)
    draw_text(ctx, "AND",     445, 344, size=16.5, color=SAGE, bold=True)
    draw_text(ctx, "AND",     625, 250, size=16.5, color=SAGE, bold=True)
    draw_text(ctx, "−A(fork)", 196, 474, size=18.5, color=CLAY, bold=True)
    draw_text(ctx, "−A(fork)", 398, 470, size=18.5, color=CLAY, bold=True)

    # Nodes
    draw_node(ctx, *p_root, "Root",  "V=0.84", SLATE_PALE, SLATE, r=37, halo=True)
    draw_node(ctx, *p_s1,   "S₁",    "V=0.91", SAGE_PALE,  SAGE,  r=36, halo=True)
    draw_node(ctx, *p_i1,   "Int-1", "V=0.94", SAGE_PALE,  SAGE,  r=36, halo=True)
    draw_node(ctx, *p_nbu,  "Stock", "R=1.0",  SAGE_PALE,  SAGE,  r=35)
    draw_node(ctx, *p_stA,  "Stock", "R=1.0",  SAGE_PALE,  SAGE,  r=35)
    draw_node(ctx, *p_stB,  "Stock", "R=1.0",  SAGE_PALE,  SAGE,  r=35)
    draw_node(ctx, *p_p1,   "✗",     "R=0",    CLAY_PALE,  CLAY,  r=29)
    draw_node(ctx, *p_p2,   "✗",     "R=0",    CLAY_PALE,  CLAY,  r=29)

    # Key property callout beneath tree
    draw_text(ctx, "Back-propagated subtree values prevent failed forks from corrupting valid prefixes",
              398, 588, size=18.0, color=MUTED, italic=True)


def draw_micro_turn_profile(ctx: cairo.Context):
    """Right 38%: Micro-level per-turn advantage profile (inner turn credit from JEPA + Macro Gate + OPSD)."""
    x0 = 812
    w = 450
    cx = x0 + w * 0.5

    # Subtle vertical hairline divider between Macro tree & Micro turn profile
    ctx.save()
    ctx.new_path()
    ctx.set_source_rgb(*GRID_LINE)
    ctx.set_line_width(1.6)
    ctx.set_dash([6.0, 6.0])
    ctx.move_to(780, 124)
    ctx.line_to(780, 598)
    ctx.stroke()
    ctx.restore()

    draw_text(ctx, "Micro Turn-Level Advantage", cx, 128, size=26.5, color=SLATE, bold=True)
    draw_text(ctx, "Per-step credit weighting in ReFIT-PO", cx, 159, size=19.0, color=MUTED)

    # Diverging horizontal bar chart (centered at zero line, clean Nature tornado layout!)
    zero_x = x0 + 236
    scale = 165.0  # pixels per 1.0 advantage
    turns = [
        ("t₁  import (+LiHMDS)", +0.62, SAGE),
        ("t₂  retro flow (2e⁻)", +0.88, SAGE),
        ("t₃  import (+MsCl)",   +0.54, SAGE),
        ("t₄  finish (Stock ✓)", +0.76, SAGE),
        ("t₂′ clash fork (✗)",   -0.78, CLAY),
    ]

    # Zero axis line
    y_top, y_bot = 205, 510
    ctx.save()
    ctx.new_path()
    ctx.set_source_rgb(*SLATE)
    ctx.set_line_width(2.0)
    ctx.move_to(zero_x, y_top)
    ctx.line_to(zero_x, y_bot)
    ctx.stroke()
    ctx.restore()
    draw_text(ctx, "A = 0", zero_x, y_top - 16, size=17.0, color=MUTED, bold=True)

    row_h = 58.0
    for idx, (label, val, col) in enumerate(turns):
        ry = y_top + 32 + idx * row_h
        # Diverging bar
        bw = abs(val) * scale
        bx = zero_x if val >= 0 else zero_x - bw
        bh = 28.0
        ctx.save()
        draw_rounded_rect(ctx, bx, ry - bh * 0.5, bw, bh, 7.0)
        ctx.set_source_rgba(col[0], col[1], col[2], 0.24)
        ctx.fill_preserve()
        ctx.set_source_rgb(*col)
        ctx.set_line_width(2.2)
        ctx.stroke()
        ctx.restore()
        if val >= 0:
            draw_text(ctx, label, zero_x - 14, ry, size=18.5, color=INK, bold=True, align="right")
            draw_text(ctx, f"{val:+.2f}", bx + bw + 10, ry, size=18.0, color=col, bold=True, align="left")
        else:
            # Place negative bar's label cleanly on the right of zero_x (standard Nature diverging chart!)
            draw_text(ctx, label, zero_x + 14, ry, size=18.5, color=CLAY, bold=True, align="left")
            draw_text(ctx, f"{val:+.2f}", bx - 10, ry, size=18.0, color=col, bold=True, align="right")

    # Compact ReFIT-PO + OPSD loss formula pill below bar chart
    fy = 558
    ctx.save()
    draw_rounded_rect(ctx, x0 - 4, fy - 28, w + 16, 56, 12.0)
    ctx.set_source_rgb(*SLATE_PALE)
    ctx.fill()
    ctx.restore()
    draw_text(ctx, "L = −𝔼[A · log π(a|s)] + α · KL_OPSD(clean)", cx + 4, fy, size=17.5, color=SLATE, bold=True)


def render(fmt: str, path: Path):
    W, H = 1300, 650
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H) if fmt == "png" else cairo.PDFSurface(str(path), W * 0.75, H * 0.75)
    ctx = cairo.Context(surf)
    if fmt == "pdf":
        ctx.scale(0.75, 0.75)

    ctx.set_source_rgb(1.0, 1.0, 1.0)
    ctx.paint()

    # Panel title
    draw_text(ctx, "b", 46, 52, size=40.0, color=INK, bold=True, align="left")
    draw_text(ctx, "Bilevel Tree-Credit Post-Training (ReFIT-PO)", 94, 52, size=36.0, color=INK, bold=True, align="left")

    draw_bilevel_tree(ctx)
    draw_micro_turn_profile(ctx)

    if fmt == "png":
        surf.write_to_png(str(path))
    else:
        surf.finish()


def main():
    out_png = OUT_DIR / "fig1_panel_b_refitpo.png"
    out_pdf = OUT_DIR / "fig1_panel_b_refitpo.pdf"
    render("png", out_png)
    render("pdf", out_pdf)
    shutil.copy2(out_png, PREVIEW)
    print(f"SAVED PNG: {out_png}")
    print(f"SAVED PDF: {out_pdf}")
    print(f"PREVIEW:   {PREVIEW}")


if __name__ == "__main__":
    main()
