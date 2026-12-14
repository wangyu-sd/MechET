#!/usr/bin/env python3
"""Render Figure 1 Panel b: Policy–Reward Co-Evolution (Dual-Tree Visual Masterpiece, 100% Pure-Vector Selectable PDF).

True Nature / DeepMind visual-first design:
  - ZERO UI cards, ZERO rectangular boxes, ZERO side-stripe panels, ZERO sentences!
  - 90% pure visual geometry & topology, 10% crisp 1–2 word Arial / Times New Roman anchor labels!
  - Iconic Dual-Tree Co-Evolution Metaphor:
      * Upper Tree:  Policy π_θ generating Search Tree τ (clean convergent routes + a visibly looping amber Shortcut)
      * Right Arc:   Co-Evolution Agent (Dusty Plum) mapping the Shortcut directly into an AST mutation (+ {py})
      * Lower Tree:  Evolving Compositional Reward AST (T_k -> T_{k+1}) sprouting a luminous Nordic Cobalt
                     (+ SOFTMIN / + {py} Redox) subtree while severing (×) a hackable amber branch
      * Left Arc:    Pareto Gate (Δ ↑) -> ReFIT-PO feeding verified T_{k+1} smoothly back into Policy π_θ
  - 100% SELECTABLE VECTOR PDF (direct cairo.PDFSurface with embedded Arial & Times New Roman fonts).
  - Colorblind-safe Nature palette: Nordic Cobalt (#2B5C8F) × Warm Amber (#B87333) × Dusty Plum (#6E5773) × Jet Black.

Outputs:
  - /aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig1_20261209/fig1_panel_b_dualtree_vector.pdf
  - /aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig1_20261209/fig1_panel_b_dualtree_vector.png
"""
from __future__ import annotations

import math
import shutil
from pathlib import Path

import cairo

OUT_DIR = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig1_20261209")
OUT_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig1_panel_b_dualtree_vector_preview.png")

OUT_PDF = OUT_DIR / "fig1_panel_b_dualtree_vector.pdf"
OUT_PNG = OUT_DIR / "fig1_panel_b_dualtree_vector.png"

BLACK     = (0.067, 0.078, 0.094)    # #111418 jet editorial black
MUTED     = (0.400, 0.439, 0.486)    # #66707C calm grey
SLATE     = (0.290, 0.345, 0.412)    # #4A5869 structural neutral
SLATE_BG  = (0.941, 0.949, 0.961)    # soft slate orb fill
COBALT    = (0.169, 0.361, 0.561)    # #2B5C8F Nordic Cobalt Blue (evolved / promoted / update)
COBALT_BG = (0.918, 0.949, 0.980)    # soft icy-blue orb fill
PLUM      = (0.431, 0.341, 0.451)    # #6E5773 Dusty Plum (Co-Evolution Agent)
PLUM_BG   = (0.953, 0.937, 0.961)    # soft plum orb fill
AMBER     = (0.722, 0.451, 0.200)    # #B87333 Warm Amber-Bronze (shortcut / pruned)
AMBER_BG  = (0.980, 0.945, 0.906)    # soft warm-sand orb fill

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
    tx = (x - (ext.width * 0.5 + ext.x_bearing)) if align == "center" else ((x - (ext.width + ext.x_bearing)) if align == "right" else (x - ext.x_bearing))
    ctx.move_to(tx, y + size * 0.35)
    ctx.show_text(text)


def draw_math_sub(ctx: cairo.Context, base: str, sub: str, x: float, y: float, size: float,
                  color=BLACK, bold: bool = False, align: str = "center", italic_base: bool = True,
                  italic_sub: bool = False):
    w_flag = cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL
    s_base = cairo.FONT_SLANT_ITALIC if italic_base else cairo.FONT_SLANT_NORMAL
    s_sub  = cairo.FONT_SLANT_ITALIC if italic_sub else cairo.FONT_SLANT_NORMAL
    ctx.select_font_face(SERIF, s_base, w_flag); ctx.set_font_size(size)
    eb = ctx.text_extents(base)
    ctx.select_font_face(SERIF, s_sub, w_flag); ctx.set_font_size(size * 0.64)
    es = ctx.text_extents(sub)
    tot = eb.x_advance + es.x_advance + 1.0
    cx = (x - tot * 0.5) if align == "center" else ((x - tot) if align == "right" else x)
    ctx.set_source_rgb(*color)
    ctx.select_font_face(SERIF, s_base, w_flag); ctx.set_font_size(size)
    ctx.move_to(cx, y + size * 0.34); ctx.show_text(base)
    cx += eb.x_advance + 0.5
    ctx.select_font_face(SERIF, s_sub, w_flag); ctx.set_font_size(size * 0.64)
    ctx.move_to(cx, y + size * 0.52); ctx.show_text(sub)


def draw_stealth_head(ctx: cairo.Context, tip, prev, color, hl: float = 13.0, hw: float = 5.2):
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


def draw_curve(ctx: cairo.Context, p0, p1, p2, p3, color, lw: float = 2.4, alpha: float = 1.0, dashed: bool = False):
    ctx.save()
    ctx.new_path()
    ctx.set_source_rgba(color[0], color[1], color[2], alpha)
    ctx.set_line_width(lw)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    if dashed:
        ctx.set_dash([7.0, 5.5])
    ctx.move_to(*p0)
    ctx.curve_to(p1[0], p1[1], p2[0], p2[1], p3[0], p3[1])
    ctx.stroke()
    ctx.restore()


def draw_h_spline(ctx: cairo.Context, p0, p1, color, lw: float = 2.6, alpha: float = 0.9, dashed: bool = False):
    mx = 0.5 * (p0[0] + p1[0])
    draw_curve(ctx, p0, (mx, p0[1]), (mx, p1[1]), p1, color, lw=lw, alpha=alpha, dashed=dashed)


def draw_v_spline(ctx: cairo.Context, p0, p1, color, lw: float = 2.4, alpha: float = 0.9, dashed: bool = False):
    my = 0.5 * (p0[1] + p1[1])
    draw_curve(ctx, p0, (p0[0], my), (p1[0], my), p1, color, lw=lw, alpha=alpha, dashed=dashed)


def draw_orb(ctx: cairo.Context, x: float, y: float, r: float, fill, stroke, lw: float = 2.4, glow_col=None, glow_r: float = 0.0):
    if glow_col and glow_r > r:
        ctx.save()
        ctx.new_path()
        ctx.arc(x, y, glow_r, 0, 2 * math.pi)
        pat = cairo.RadialGradient(x, y, r * 0.5, x, y, glow_r)
        pat.add_color_stop_rgba(0.0, glow_col[0], glow_col[1], glow_col[2], 0.22)
        pat.add_color_stop_rgba(1.0, glow_col[0], glow_col[1], glow_col[2], 0.0)
        ctx.set_source(pat)
        ctx.fill()
        ctx.restore()
    ctx.save()
    ctx.new_path()
    ctx.arc(x, y, r, 0, 2 * math.pi)
    ctx.set_source_rgb(*fill)
    ctx.fill_preserve()
    ctx.set_source_rgb(*stroke)
    ctx.set_line_width(lw)
    ctx.stroke()
    ctx.restore()


def draw_upper_policy_tree(ctx: cairo.Context):
    """Upper Horizon: Policy π_θ fanning organically into a Retrosynthesis Search Tree τ
    (clean convergent blue-slate branches vs a visibly looping warm-amber ping-pong Shortcut!)."""
    # Section label (ultra-concise!)
    draw_text(ctx, "Policy Rollout Tree", 495, 114, size=24.0, color=BLACK, bold=True)
    draw_text(ctx, "τ", 630, 114, size=27.0, color=BLACK, bold=True, italic=True, family=SERIF)

    # Policy π_θ hero circular node on the left
    p_pi = (340.0, 232.0)

    # Tree nodes (clean left-to-right organic retrosynthesis search tree!)
    n_s1  = (528.0, 190.0)
    n_s2  = (726.0, 152.0)
    n_st1 = (916.0, 134.0)   # Stock leaf 1
    n_st2 = (916.0, 186.0)   # Stock leaf 2
    n_st3 = (726.0, 234.0)   # Stock leaf 3 (AND branch)

    # Shortcut branch (amber ping-pong cycle A <-> B!)
    n_hk1 = (544.0, 304.0)
    n_hk2 = (754.0, 304.0)

    # Clean convergent branches (crisp slate/cobalt)
    draw_h_spline(ctx, p_pi, n_s1,  SLATE,  lw=3.2)
    draw_h_spline(ctx, n_s1, n_s2,  COBALT, lw=3.2)
    draw_h_spline(ctx, n_s1, n_st3, COBALT, lw=2.6)
    draw_h_spline(ctx, n_s2, n_st1, COBALT, lw=2.8)
    draw_h_spline(ctx, n_s2, n_st2, COBALT, lw=2.8)

    # Shortcut branch (amber) + VISIBLE CYCLIC PING-PONG LOOP between n_hk1 and n_hk2!
    draw_h_spline(ctx, p_pi, n_hk1, AMBER, lw=2.8, dashed=True)
    # Upper forward arc A -> B
    draw_curve(ctx, (n_hk1[0] + 18, n_hk1[1] - 10), (n_hk1[0] + 72, n_hk1[1] - 48),
               (n_hk2[0] - 72, n_hk2[1] - 48), (n_hk2[0] - 20, n_hk2[1] - 12), AMBER, lw=2.8)
    draw_stealth_head(ctx, (n_hk2[0] - 16, n_hk2[1] - 9), (n_hk2[0] - 52, n_hk2[1] - 32), AMBER, hl=10.5, hw=4.2)
    # Lower reverse arc B -> A (ping-pong!)
    draw_curve(ctx, (n_hk2[0] - 18, n_hk2[1] + 10), (n_hk2[0] - 72, n_hk2[1] + 48),
               (n_hk1[0] + 72, n_hk1[1] + 48), (n_hk1[0] + 20, n_hk1[1] + 12), AMBER, lw=2.8, dashed=True)
    draw_stealth_head(ctx, (n_hk1[0] + 16, n_hk1[1] + 9), (n_hk1[0] + 52, n_hk1[1] + 32), AMBER, hl=10.5, hw=4.2)

    draw_text(ctx, "Shortcut", 649, 304, size=18.5, color=AMBER, bold=True)

    # Draw orbs on Upper Tree
    draw_orb(ctx, *p_pi, 40.0, COBALT, COBALT, lw=2.5, glow_col=COBALT, glow_r=58.0)
    draw_math_sub(ctx, "π", "θ", p_pi[0], p_pi[1] - 1, size=34.0, color=(1.0, 1.0, 1.0), bold=True, italic_base=True, italic_sub=True)
    draw_text(ctx, "Policy", p_pi[0], p_pi[1] + 58, size=19.0, color=BLACK, bold=True)

    for p in (n_s1, n_s2):
        draw_orb(ctx, *p, 15.0, SLATE_BG, SLATE, lw=2.4)
    for p in (n_st1, n_st2, n_st3):
        draw_orb(ctx, *p, 13.0, COBALT_BG, COBALT, lw=2.6)
    draw_text(ctx, "Clean routes", 996, 160, size=19.5, color=COBALT, bold=True, align="left")

    for p in (n_hk1, n_hk2):
        draw_orb(ctx, *p, 15.0, AMBER_BG, AMBER, lw=2.6, glow_col=AMBER, glow_r=28.0)


def draw_lower_evolving_ast(ctx: cairo.Context):
    """Lower Horizon: Evolving Compositional Reward AST (T_k -> T_{k+1}) floating 100% borderless on pure white!
    Visually mirrors the upper tree: retained dark-slate AST on left, newly sprouted luminous Cobalt
    +SOFTMIN / +{py} subtree on center-right, and a severed (×) warm-amber hackable branch!"""
    # Section label
    draw_text(ctx, "Evolving Reward AST", 548, 728, size=24.0, color=BLACK, bold=True)
    draw_math_sub(ctx, "T", "k",   716, 728, size=27.0, color=BLACK,  bold=True, italic_base=True, italic_sub=True)
    draw_text(ctx, "→",            750, 728, size=23.0, color=BLACK,  family=SERIF)
    draw_math_sub(ctx, "T", "k+1", 792, 728, size=27.0, color=COBALT, bold=True, italic_base=True, italic_sub=True)

    # AST node positions (clean, balanced, generous 4-level organic tree!)
    n_root = (696.0, 444.0)    # CLAMP · SUM
    n_reg  = (546.0, 526.0)    # IF_REGIME
    n_sm   = (846.0, 526.0)    # + SOFTMIN (evolved!)

    # Retained left regime children
    n_g1 = (432.0, 610.0)
    n_g2 = (546.0, 610.0)
    n_g3 = (654.0, 610.0)

    # Evolved right +SOFTMIN children (+ {py} new leaf + 2 retained + 1 pruned hackable branch!)
    n_py  = (778.0, 618.0)     # + {py} Redox (NEW luminous Cobalt!)
    n_c2  = (888.0, 618.0)     # PG / Chemo
    n_prn = (990.0, 610.0)     # Severed / Pruned amber branch (×)

    # Level 0 -> Level 1 splines
    draw_v_spline(ctx, n_root, n_reg, SLATE,  lw=2.8)
    draw_v_spline(ctx, n_root, n_sm,  COBALT, lw=3.6)

    # Level 1 -> Level 2 splines (Left retained)
    for g in (n_g1, n_g2, n_g3):
        draw_v_spline(ctx, n_reg, g, SLATE, lw=2.2, alpha=0.82)
        # Tiny 2-dot leaf fans under each retained gate (pure visual depth, ZERO text clutter!)
        for dx in (-22, 22):
            lf = (g[0] + dx, g[1] + 54)
            draw_v_spline(ctx, g, lf, SLATE, lw=1.6, alpha=0.55)
            draw_orb(ctx, *lf, 5.5, SLATE_BG, SLATE, lw=1.6)

    # Level 1 -> Level 2 splines (Right evolved +SOFTMIN)
    draw_v_spline(ctx, n_sm, n_py,  COBALT, lw=3.8)
    draw_v_spline(ctx, n_sm, n_c2,  COBALT, lw=2.4, alpha=0.80)
    draw_v_spline(ctx, n_sm, n_prn, AMBER,  lw=2.4, alpha=0.85, dashed=True)

    # Tiny leaf dots under n_c2
    for dx in (-20, 20):
        lf = (n_c2[0] + dx, n_c2[1] + 48)
        draw_v_spline(ctx, n_c2, lf, COBALT, lw=1.6, alpha=0.60)
        draw_orb(ctx, *lf, 5.5, COBALT_BG, COBALT, lw=1.6)

    # Draw AST Orbs
    draw_orb(ctx, *n_root, 18.0, SLATE_BG, SLATE, lw=2.6)
    draw_text(ctx, "AST Root", n_root[0], n_root[1] - 32, size=18.0, color=BLACK, bold=True)

    draw_orb(ctx, *n_reg, 17.0, SLATE_BG, SLATE, lw=2.5)
    draw_text(ctx, "IF_REGIME", n_reg[0] - 28, n_reg[1], size=17.5, color=BLACK, bold=True, align="right")

    # Luminous Cobalt +SOFTMIN orb
    draw_orb(ctx, *n_sm, 21.0, COBALT_BG, COBALT, lw=3.2, glow_col=COBALT, glow_r=44.0)
    draw_text(ctx, "+ SOFTMIN", n_sm[0] + 32, n_sm[1], size=19.5, color=COBALT, bold=True, align="left")

    # Retained gate orbs
    for g, lbl in [(n_g1, "Polycyclic"), (n_g2, "Chiral"), (n_g3, "Warhead")]:
        draw_orb(ctx, *g, 11.5, SLATE_BG, SLATE, lw=2.2)
        draw_text(ctx, lbl, g[0], g[1] + 75, size=16.5, color=MUTED, bold=True)

    # Newly sprouted +{py} orb (hero glow!)
    draw_orb(ctx, *n_py, 17.0, COBALT, COBALT, lw=2.4, glow_col=COBALT, glow_r=38.0)
    draw_text(ctx, "{py}", n_py[0], n_py[1] - 1, size=13.5, color=(1.0, 1.0, 1.0), bold=True, family=MONO)
    draw_text(ctx, "+ New verifier", n_py[0], n_py[1] + 36, size=17.5, color=COBALT, bold=True)

    # Retained global orb
    draw_orb(ctx, *n_c2, 11.5, COBALT_BG, COBALT, lw=2.2)

    # Severed / Pruned amber branch (clean bold ×)
    draw_orb(ctx, *n_prn, 14.0, AMBER_BG, AMBER, lw=2.4)
    ctx.save()
    ctx.set_source_rgb(*AMBER)
    ctx.set_line_width(2.6)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    d = 6.0
    ctx.move_to(n_prn[0] - d, n_prn[1] - d); ctx.line_to(n_prn[0] + d, n_prn[1] + d)
    ctx.move_to(n_prn[0] - d, n_prn[1] + d); ctx.line_to(n_prn[0] + d, n_prn[1] - d)
    ctx.stroke()
    ctx.restore()
    draw_text(ctx, "Pruned", n_prn[0], n_prn[1] + 34, size=17.0, color=AMBER, bold=True)


def draw_coevolution_arcs(ctx: cairo.Context):
    """Draw the TWO sweeping, iconic co-evolution arcs closing the dual-tree loop:
      - Right Arc (Dusty Plum):   Shortcut -> Co-Evolution Agent -> Mutate AST (+{py})
      - Left Arc  (Nordic Cobalt): Verified T_{k+1} -> Pareto Gate (Δ ↑) -> ReFIT-PO -> Policy π_θ
    """
    # --- RIGHT ARC: Shortcut (772, 304) -> Co-Evolution Agent (1186, 416) -> AST +SOFTMIN (1014, 526) ---
    p_ag = (1186.0, 416.0)
    # Upper half of right arc (Amber -> Plum into Agent)
    draw_curve(ctx, (778, 304), (1000, 304), (1186, 310), (1186, 370), PLUM, lw=3.2)
    draw_stealth_head(ctx, (1186, 376), (1186, 344), PLUM, hl=12.0, hw=4.8)

    # Lower half of right arc (Plum out of Agent -> Cobalt into +SOFTMIN)
    draw_curve(ctx, (1186, 460), (1186, 526), (1094, 526), (1022, 526), COBALT, lw=3.2)
    draw_stealth_head(ctx, (1014, 526), (1048, 526), COBALT, hl=12.0, hw=4.8)

    # Minimalist Circular Co-Evolution Agent Emblem (ZERO boxes!)
    draw_orb(ctx, *p_ag, 36.0, PLUM_BG, PLUM, lw=2.8, glow_col=PLUM, glow_r=54.0)
    # Clean 3-node reflection triad inside circle
    pts = [(p_ag[0], p_ag[1] - 13), (p_ag[0] - 13, p_ag[1] + 9), (p_ag[0] + 13, p_ag[1] + 9)]
    ctx.save(); ctx.set_source_rgb(*PLUM); ctx.set_line_width(2.2)
    for i in range(3):
        ctx.move_to(*pts[i]); ctx.line_to(*pts[(i + 1) % 3]); ctx.stroke()
    for px, py in pts:
        ctx.new_path(); ctx.arc(px, py, 4.8, 0, 2 * math.pi); ctx.fill()
    ctx.restore()

    draw_text(ctx, "Co-Evolution Agent", p_ag[0] + 52, p_ag[1] - 10, size=22.0, color=BLACK, bold=True, align="left")
    draw_text(ctx, "Reflect · Synthesize {py}", p_ag[0] + 52, p_ag[1] + 18, size=17.5, color=PLUM, bold=True, align="left")

    # --- LEFT ARC: Evolved AST (392, 610) -> Pareto Gate (166, 424) -> Policy π_θ (292, 232) ---
    p_gt = (166.0, 424.0)
    # Lower half of left arc (AST -> Pareto Gate)
    draw_curve(ctx, (388, 610), (220, 610), (166, 540), (166, 466), COBALT, lw=3.2)
    draw_stealth_head(ctx, (166, 460), (166, 492), COBALT, hl=12.0, hw=4.8)

    # Upper half of left arc (Pareto Gate -> Policy π_θ)
    draw_curve(ctx, (166, 382), (166, 254), (224, 232), (288, 232), COBALT, lw=3.4)
    draw_stealth_head(ctx, (296, 232), (262, 232), COBALT, hl=12.5, hw=5.0)

    # Minimalist Circular Pareto Gate Emblem (micro ascending arrow + margin Δ!)
    draw_orb(ctx, *p_gt, 34.0, COBALT_BG, COBALT, lw=2.8, glow_col=COBALT, glow_r=52.0)
    # Crisp vector checkmark inside Pareto Gate orb
    ctx.save(); ctx.set_source_rgb(*COBALT); ctx.set_line_width(3.4); ctx.set_line_cap(cairo.LINE_CAP_ROUND); ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    ctx.move_to(p_gt[0] - 13, p_gt[1] + 1)
    ctx.line_to(p_gt[0] - 3,  p_gt[1] + 11)
    ctx.line_to(p_gt[0] + 14, p_gt[1] - 10)
    ctx.stroke(); ctx.restore()

    draw_text(ctx, "Pareto Gate", p_gt[0] + 48, p_gt[1] - 10, size=21.5, color=BLACK, bold=True, align="left")
    draw_text(ctx, "Δ = +0.221 ↑", p_gt[0] + 48, p_gt[1] + 18, size=19.5, color=COBALT, bold=True, align="left", family=SERIF)

    # Concise ReFIT-PO label cleanly above the upper-left return arc (zero overlap!)
    draw_text(ctx, "ReFIT-PO", 204, 184, size=20.5, color=COBALT, bold=True)
    draw_text(ctx, "Update reward", 204, 210, size=17.0, color=MUTED, bold=False)


def main():
    W, H = 1520, 790
    for fmt, path in (("png", OUT_PNG), ("pdf", OUT_PDF)):
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H) if fmt == "png" else cairo.PDFSurface(str(path), W * 0.75, H * 0.75)
        ctx = cairo.Context(surf)
        if fmt == "pdf":
            ctx.scale(0.75, 0.75)
        ctx.set_source_rgb(1, 1, 1)
        ctx.paint()

        # Panel title
        draw_text(ctx, "b", 46, 48, size=46.0, color=BLACK, bold=True, align="left")
        draw_text(ctx, "Policy–Reward Co-Evolution", 98, 48, size=36.0, color=BLACK, bold=True, align="left")

        draw_coevolution_arcs(ctx)
        draw_upper_policy_tree(ctx)
        draw_lower_evolving_ast(ctx)

        if fmt == "png":
            surf.write_to_png(str(path))
        else:
            surf.finish()
    shutil.copy2(OUT_PNG, PREVIEW)
    print(f"SAVED TRUE-VECTOR SELECTABLE PDF: {OUT_PDF}")
    print(f"SAVED PNG:                        {OUT_PNG}")
    print(f"PREVIEW:                          {PREVIEW}")


if __name__ == "__main__":
    main()
