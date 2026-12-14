#!/usr/bin/env python3
"""Render Figure 1 Panel b — Route A (Nature Editorial Illustration + 100% Selectable Vector Overlay).

Combines the bespoke text-free editorial illustration (matching Panel a's exact Morandi-editorial
visual language) with 100% pure-vector selectable typography (Arial + Times New Roman math +
DejaVu Sans Mono) in Cairo PDF. Zero boxes, zero cards, zero bitmap text.
"""
from __future__ import annotations

import shutil
from pathlib import Path
import cairo
from PIL import Image

BASE_JPG = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/mechet_coevolution_editorial_1796889151227.jpg")
OUT_DIR  = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig1_20261209")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PDF  = OUT_DIR / "fig1_panel_b_routeA_editorial.pdf"
OUT_PNG  = OUT_DIR / "fig1_panel_b_routeA_editorial.png"
PREVIEW  = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig1_panel_b_routeA_editorial_preview.png")
TMP_PNG  = OUT_DIR / "_tmp_routeA_base.png"

SANS  = "Arial"
SERIF = "Times New Roman"
MONO  = "DejaVu Sans Mono"

BLACK  = (0.07, 0.08, 0.10)
MUTED  = (0.33, 0.37, 0.43)
COBALT = (0.169, 0.361, 0.561)   # #2B5C8F
AMBER  = (0.722, 0.451, 0.200)   # #B87333
PLUM   = (0.431, 0.341, 0.451)   # #6E5773


def draw_text(ctx: cairo.Context, text: str, x: float, y: float, size: float,
              color=BLACK, bold: bool = False, italic: bool = False,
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


def draw_math_sub(ctx: cairo.Context, base: str, sub: str, x: float, y: float,
                  size: float, color=BLACK, bold: bool = True,
                  italic_base: bool = True, italic_sub: bool = True, align: str = "center"):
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
    total_w = eb.x_advance + es.x_advance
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
    ctx.move_to(x0 + eb.x_advance - size * 0.04, y_base + size * 0.22)
    ctx.show_text(sub)
    ctx.restore()


def draw_thin_leader(ctx: cairo.Context, p0: tuple[float, float], p1: tuple[float, float], color=MUTED):
    ctx.save()
    ctx.set_source_rgba(color[0], color[1], color[2], 0.65)
    ctx.set_line_width(1.6)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.move_to(*p0)
    ctx.line_to(*p1)
    ctx.stroke()
    ctx.new_path()
    ctx.arc(p1[0], p1[1], 3.0, 0, 6.2831853)
    ctx.fill()
    ctx.restore()


def main():
    # Convert base JPG to clean RGB PNG with pure-white normalized background
    img = Image.open(BASE_JPG).convert("RGB")
    img.save(TMP_PNG)
    img_surf = cairo.ImageSurface.create_from_png(str(TMP_PNG))
    iw, ih = img_surf.get_width(), img_surf.get_height()

    W, H = 1600.0, 900.0
    for fmt, path in (("png", OUT_PNG), ("pdf", OUT_PDF)):
        surf = (
            cairo.ImageSurface(cairo.FORMAT_ARGB32, int(W), int(H))
            if fmt == "png"
            else cairo.PDFSurface(str(path), W * 0.75, H * 0.75)
        )
        ctx = cairo.Context(surf)
        if fmt == "pdf":
            ctx.scale(0.75, 0.75)

        # Pure white canvas
        ctx.set_source_rgb(1.0, 1.0, 1.0)
        ctx.paint()

        # Place editorial illustration centered with generous top/bottom typography room
        scale = min(W / iw, (H - 40.0) / ih) * 0.96
        ox = (W - iw * scale) / 2.0 - 18.0
        oy = (H - ih * scale) / 2.0 + 24.0
        ctx.save()
        ctx.translate(ox, oy)
        ctx.scale(scale, scale)
        ctx.set_source_surface(img_surf, 0, 0)
        ctx.paint()
        ctx.restore()

        # Panel title (top-left, crisp Arial Bold)
        draw_text(ctx, "b", 44, 52, size=48.0, color=BLACK, bold=True, align="left")
        draw_text(ctx, "Policy–Reward Co-Evolution", 96, 52, size=36.0, color=BLACK, bold=True, align="left")

        # 1. Upper Policy Rollout Tree (top center-left & top right)
        draw_text(ctx, "Policy Rollout Tree", 448, 126, size=24.0, color=BLACK, bold=True)
        draw_math_sub(ctx, "π", "θ", 588, 124, size=26.0, color=COBALT, bold=True, italic_base=True, italic_sub=True)
        draw_text(ctx, "Clean synthesis routes", 1044, 152, size=20.0, color=COBALT, bold=True, align="left")
        draw_thin_leader(ctx, (1034, 152), (984, 178), COBALT)

        # 2. Amber Shortcut Loop (center)
        draw_text(ctx, "Shortcut loop", 802, 522, size=20.5, color=AMBER, bold=True)
        draw_text(ctx, "Reward-hacking cycle", 802, 548, size=16.0, color=MUTED)
        draw_thin_leader(ctx, (802, 502), (802, 476), AMBER)

        # 3. Right: Co-Evolution Agent (right of mini-robot)
        draw_text(ctx, "Co-Evolution Agent", 1326, 366, size=23.0, color=BLACK, bold=True, align="left")
        draw_text(ctx, "Diagnose shortcut", 1326, 396, size=17.5, color=PLUM, bold=True, align="left")
        draw_text(ctx, "Synthesize", 1326, 424, size=17.5, color=COBALT, bold=True, align="left")
        draw_text(ctx, "{py}", 1422, 424, size=16.5, color=COBALT, bold=True, family=MONO, align="left")
        draw_text(ctx, "verifier", 1468, 424, size=17.5, color=COBALT, bold=True, align="left")

        # 4. Lower: Evolving Compositional Reward AST
        draw_text(ctx, "Evolving Reward AST", 698, 862, size=24.5, color=BLACK, bold=True)
        draw_math_sub(ctx, "T", "k",   856, 860, size=27.0, color=BLACK,  bold=True)
        draw_text(ctx, "→",            888, 860, size=23.0, color=BLACK,  family=SERIF)
        draw_math_sub(ctx, "T", "k+1", 928, 860, size=27.0, color=COBALT, bold=True)

        # AST sub-callouts (clean, floating, zero boxes, zero overlap with severed twig!)
        draw_text(ctx, "+ SOFTMIN", 1076, 566, size=20.5, color=COBALT, bold=True, align="left")
        draw_text(ctx, "+ {py} verifier", 1076, 592, size=17.0, color=COBALT, bold=False, align="left")
        draw_thin_leader(ctx, (1066, 578), (990, 616), COBALT)

        draw_text(ctx, "Pruned shortcut", 1184, 728, size=19.0, color=AMBER, bold=True, align="left")
        draw_text(ctx, "branch", 1184, 752, size=17.0, color=MUTED, align="left")
        draw_thin_leader(ctx, (1174, 732), (1126, 720), AMBER)

        draw_text(ctx, "Regime-gated", 498, 796, size=17.5, color=MUTED, bold=True, align="right")
        draw_text(ctx, "chemical priors", 498, 818, size=16.5, color=MUTED, align="right")

        # 5. Left: Pareto Verification Gate & ReFIT-PO Return
        draw_text(ctx, "Pareto Gate", 268, 468, size=23.0, color=BLACK, bold=True, align="right")
        draw_text(ctx, "Δ = +0.221 ↑", 268, 498, size=20.5, color=COBALT, bold=True, align="right", family=SERIF)
        draw_text(ctx, "Clean vs. hack margin", 268, 524, size=15.5, color=MUTED, align="right")

        draw_text(ctx, "ReFIT-PO", 328, 286, size=22.0, color=COBALT, bold=True, align="right")
        draw_text(ctx, "Policy update", 328, 312, size=17.0, color=MUTED, align="right")

        if fmt == "png":
            surf.write_to_png(str(path))
        else:
            surf.finish()

    TMP_PNG.unlink(missing_ok=True)
    shutil.copy2(OUT_PNG, PREVIEW)
    print(f"SAVED ROUTE A PDF: {OUT_PDF}")
    print(f"SAVED ROUTE A PNG: {OUT_PNG}")
    print(f"PREVIEW:           {PREVIEW}")


if __name__ == "__main__":
    main()
