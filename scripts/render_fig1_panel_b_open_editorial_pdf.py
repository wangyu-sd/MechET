#!/usr/bin/env python3
"""Render Figure 1 Panel b — Open-Canvas Borderless Nature Editorial PDF (100% Selectable Vector Text).

Combines the zero-box, borderless, text-free Nature flat-vector visual base (matching Panel a's
exact palette & editorial craft) with 100% selectable native TrueType vector typography
(Arial + Times New Roman math + DejaVu Sans Mono) in Cairo PDF.
"""
from __future__ import annotations

import shutil
from pathlib import Path
import cairo
from PIL import Image

BASE_JPG = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/mechet_nature_editorial_loop_purewhite_1796892294158.jpg")
OUT_DIR  = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig1_20261209")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PDF  = OUT_DIR / "fig1_panel_b_open_editorial.pdf"
OUT_PNG  = OUT_DIR / "fig1_panel_b_open_editorial.png"
PREVIEW  = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig1_panel_b_open_editorial_preview.png")
TMP_PNG  = OUT_DIR / "_tmp_open_editorial_base.png"

SANS  = "Arial"
SERIF = "Times New Roman"
MONO  = "DejaVu Sans Mono"

# Exact Panel-a harmonized low-saturation Nature palette
INK    = (0.094, 0.102, 0.122)   # #181A1F
SLATE  = (0.357, 0.396, 0.447)   # #5B6572
STEEL  = (0.180, 0.357, 0.494)   # #2E5B7E
SAGE   = (0.290, 0.478, 0.408)   # #4A7A68
TERRA  = (0.722, 0.396, 0.267)   # #B86544
WHITE  = (1.000, 1.000, 1.000)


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


def draw_math_sub(ctx: cairo.Context, base: str, sub: str, x: float, y: float,
                  size: float, color=INK, bold: bool = True,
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


def main():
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

        ctx.set_source_rgb(*WHITE)
        ctx.paint()

        # Place borderless artwork cleanly with top margin for Panel b header
        scale = min(W / iw, (H - 54.0) / ih) * 0.96
        ox = (W - iw * scale) / 2.0
        oy = (H - ih * scale) / 2.0 + 30.0
        ctx.save()
        ctx.translate(ox, oy)
        ctx.scale(scale, scale)
        ctx.set_source_surface(img_surf, 0, 0)
        ctx.paint()
        ctx.restore()

        # --- Master Panel Header ---
        draw_text(ctx, "b", 44, 48, size=46.0, color=INK, bold=True, align="left")
        draw_text(ctx, "Policy–Reward Co-Evolution", 96, 48, size=34.0, color=INK, bold=True, align="left")

        # --- 1. Upper Left: LLM Policy (π_θ) ---
        draw_text(ctx, "LLM Policy", 342, 124, size=22.0, color=INK, bold=True)
        draw_math_sub(ctx, "π", "θ", 418, 123, size=24.0, color=STEEL, bold=True, align="left")
        draw_text(ctx, "Retrosynthesis rollouts", 384, 152, size=14.5, color=SLATE)

        # --- 2. Upper Center: Clean Route vs. Shortcut Loop ---
        draw_text(ctx, "Clean route", 800, 124, size=18.5, color=SAGE, bold=True)
        draw_text(ctx, "Shortcut loop (ping-pong)", 800, 392, size=17.5, color=TERRA, bold=True)

        # --- 3. Upper Right: Co-Evolution Agent ---
        draw_text(ctx, "Co-Evolution Agent", 1242, 124, size=22.0, color=INK, bold=True)
        draw_text(ctx, "Diagnose shortcut", 1344, 326, size=16.0, color=SLATE, bold=True, align="left")
        draw_text(ctx, "Synthesize", 1344, 352, size=16.0, color=STEEL, bold=True, align="left")
        draw_text(ctx, "{py}", 1434, 352, size=15.0, color=STEEL, bold=True, family=MONO, align="left")

        # --- 4. Mid-Right Hero: Evolving Reward AST + SoftMin Surface ---
        draw_text(ctx, "Evolving Reward AST", 1286, 424, size=21.0, color=INK, bold=True)
        draw_math_sub(ctx, "T", "k",   1428, 423, size=23.0, color=INK,   bold=True)
        draw_text(ctx, "→",            1456, 423, size=20.0, color=INK,   family=SERIF)
        draw_math_sub(ctx, "T", "k+1", 1491, 423, size=23.0, color=STEEL, bold=True)

        # Exact operator labels on/beside the AST nodes (zero overlap!)
        draw_text(ctx, "CLAMP", 996, 474, size=13.0, color=SLATE, bold=True, family=MONO)
        draw_text(ctx, "IF_REGIME", 880, 577, size=12.5, color=SLATE, bold=True, family=MONO, align="right")
        draw_text(ctx, "SOFTMIN", 1042, 577, size=9.2, color=WHITE, bold=True, family=MONO)
        draw_text(ctx, "Pruned", 1122, 610, size=13.5, color=TERRA, bold=True)
        draw_text(ctx, "Regime priors", 918, 668, size=13.5, color=SLATE)
        draw_text(ctx, "{py}", 1020, 633, size=12.0, color=WHITE, bold=True, family=MONO)
        draw_text(ctx, "PingPongGuard", 1020, 668, size=13.5, color=STEEL, bold=True)

        # SoftMin 3D Landscape annotations
        draw_text(ctx, "Clean route", 1372, 488, size=15.5, color=SAGE, bold=True, align="left")
        draw_text(ctx, "Shortcut", 1218, 666, size=14.5, color=TERRA, bold=True)
        draw_text(ctx, "penalized", 1218, 686, size=14.0, color=TERRA)
        # Compact SoftMin formula cleanly beneath landscape
        draw_text(ctx, "−", 1294, 678, size=16.0, color=STEEL, family=SERIF, align="left")
        draw_text(ctx, "τ", 1304, 678, size=16.5, color=STEEL, family=SERIF, italic=True, align="left")
        draw_text(ctx, "log ∑ exp(−", 1315, 678, size=15.0, color=STEEL, family=SERIF, align="left")
        draw_math_sub(ctx, "r", "i", 1386, 677, size=16.0, color=STEEL, bold=False, align="left")
        draw_text(ctx, "/", 1397, 678, size=15.0, color=STEEL, family=SERIF, align="left")
        draw_text(ctx, "τ", 1404, 678, size=16.0, color=STEEL, family=SERIF, italic=True, align="left")
        draw_text(ctx, ")", 1413, 678, size=15.0, color=STEEL, family=SERIF, align="left")

        # --- 5. Bottom Center: Popperian Audit ---
        draw_text(ctx, "Popperian Audit", 792, 670, size=18.5, color=INK, bold=True)
        draw_text(ctx, "+0.221 (2.7×)", 864, 700, size=14.5, color=STEEL, bold=True)
        draw_text(ctx, "+0.083", 752, 768, size=13.5, color=SLATE)
        draw_text(ctx, "AST generation", 800, 838, size=14.5, color=SLATE)
        draw_text(ctx, "Δ", 700, 764, size=17.0, color=SLATE, family=SERIF, bold=True)

        # --- 6. Bottom Left: Pareto Gate & ReFIT-PO Policy Update ---
        draw_text(ctx, "Pareto Gate", 519, 818, size=18.5, color=INK, bold=True)
        draw_text(ctx, "Δ", 519, 752, size=19.5, color=STEEL, family=SERIF, bold=True)
        draw_text(ctx, "No (Reject)", 602, 536, size=16.0, color=TERRA, bold=True, align="right")
        draw_text(ctx, "Yes (Accept)", 424, 780, size=15.5, color=STEEL, bold=True, align="right")

        draw_text(ctx, "ReFIT-PO", 272, 492, size=20.0, color=STEEL, bold=True)
        draw_text(ctx, "Sync policy update", 272, 516, size=14.5, color=SLATE)
        draw_text(ctx, "Updated", 252, 422, size=15.0, color=STEEL, bold=True, align="right")
        draw_text(ctx, "policy", 252, 442, size=15.0, color=STEEL, bold=True, align="right")

        if fmt == "png":
            surf.write_to_png(str(path))
        else:
            surf.finish()

    TMP_PNG.unlink(missing_ok=True)
    shutil.copy2(OUT_PNG, PREVIEW)
    print(f"SAVED OPEN EDITORIAL PDF: {OUT_PDF}")
    print(f"SAVED OPEN EDITORIAL PNG: {OUT_PNG}")
    print(f"PREVIEW:                  {PREVIEW}")


if __name__ == "__main__":
    main()
