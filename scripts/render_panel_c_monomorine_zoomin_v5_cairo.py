#!/usr/bin/env python3
"""Pure-Vector Streamlined Monomorine I Mechanistic Zoom-In Callout (v5) for Figure 3 v25.

Designed as a clean, breathable, uncluttered magnified callout connected by a curved arrow
directly from the ★ Monomorine I star inside the 240-Target Chemical Space Clustering Map!

Dimensions: 1420 x 1060 px -> 1065 x 795 pt (0.75x PDF scale)
Features:
  - Soft whisper-tinted rounded editorial callout card (#FAFBFD, subtle Teal hairline border)
  - ZERO internal divider lines
  - Streamlined 6-Milestone Monomorine I Synthesis Backbone (12 steps total, 50% less visual clutter!)
    + 2 Pruned ReFIT Clash Branches + Explicit Curved Conflict Backjump
  - 2 Large, Crystal-Clear 2e- Curved-Arrow Mechanisms (S1: α-Deprot. + Sₙ2 Alkyl., S2: Intramol. Sₙ2 Cycl.)
  - Compact Studio-Lit 3D TS Highlights (TS1a‡ C···C 1.80 Å & TS2a‡ N···C 2.25 Å) right beside mechanisms
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import cairo
import numpy as np

SCRIPTS = Path("/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/scripts")
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import render_panel_a_monomorine_refit_tree_v2_cairo as base

OUT_DIR = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig3_panels_20261207")
OUT_PNG = OUT_DIR / "fig3_panel_c_monomorine_zoomin_v5.png"
OUT_PDF = OUT_DIR / "fig3_panel_c_monomorine_zoomin_v5.pdf"
PREVIEW = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig3_panel_c_zoomin_v5_preview.png")

INK     = (0.08, 0.10, 0.14)
MUTED   = (0.34, 0.39, 0.46)
TEAL    = (0.09, 0.36, 0.43)
TEAL_BG = (0.91, 0.96, 0.97)
INDIGO  = (0.31, 0.40, 0.64)
ROSE    = (0.74, 0.27, 0.29)
ROSE_BG = (0.98, 0.93, 0.93)
SLATE   = (0.28, 0.33, 0.40)


def main():
    mts = json.loads(base.MONO_TS_JSON.read_text(encoding="utf-8"))
    W, H = 1420, 1060

    for fmt in ("png", "pdf"):
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H) if fmt == "png" else cairo.PDFSurface(str(OUT_PDF), W * 0.75, H * 0.75)
        ctx = cairo.Context(surf)
        if fmt == "pdf":
            ctx.scale(0.75, 0.75)
        ctx.set_source_rgb(1, 1, 1)
        ctx.paint()

        # Whisper-soft editorial zoom-in container card (no inner divider lines!)
        base.draw_panel_box(ctx, 8, 8, W - 16, H - 16, r=22.0,
                            fc=(0.985, 0.992, 0.995), ec=(0.76, 0.84, 0.87), lw=2.2)

        # Header
        base.draw_text(ctx, "c", 32, 42, size=44, color=INK, bold=True, ha="left")
        base.draw_text(ctx, "Mechanistic Zoom-In: ★ Monomorine I (12-Step ReFIT Tree & 2e⁻ Proof)",
                       78, 42, size=26.5, color=INK, bold=True, ha="left")

        # Ultra-clean single-line legend
        ly = 84.0
        base.draw_straight_arrow(ctx, 80, ly, 114, ly, color=ROSE, lw=2.4, hl=9.0, hw=3.2)
        base.draw_text(ctx, "Winning OR-Path (v*=5.61, 140 exp.)", 124, ly, size=16.5, color=INK, bold=True, ha="left")
        ctx.set_source_rgb(*TEAL)
        ctx.rectangle(492, ly - 6.0, 12.0, 12.0)
        ctx.fill()
        base.draw_text(ctx, "Commercial Stock (7 leaves)", 514, ly, size=16.5, color=TEAL, bold=True, ha="left")
        ctx.save()
        ctx.set_source_rgb(0.74, 0.44, 0.38)
        ctx.set_line_width(1.8)
        ctx.set_dash([5.0, 4.0])
        ctx.move_to(788, ly)
        ctx.line_to(822, ly)
        ctx.stroke()
        ctx.restore()
        base.draw_text(ctx, "Pruned Clash / Backjump (c=∞)", 832, ly, size=16.5, color=ROSE, bold=True, ha="left")

        # =====================================================================
        # TOP BAND (y = 125..465): STREAMLINED 6-MILESTONE 12-STEP ROUTE + PRUNED BRANCHES
        # =====================================================================
        milestones = [
            ("CCCCC1CC[C@@H]2CCC[C@H](C)N12", "Monomorine I\n(Target · 3 Chiral)", ROSE),
            ("C[C@H]1CCC[C@H]2CCCN21", "Int-1", INK),
            ("C[C@H](CCC[C@H]1CCCN1)OS(C)(=O)=O", "Int-2", INK),
            ("C[C@@H](O)CCC[C@H]1CCCN1C(=O)OC(C)(C)C", "Int-4", INK),
            ("CON(C)C(=O)CCC[C@H]1CCCN1C(=O)OC(C)(C)C", "Int-6", INK),
            ("CC(C)(C)OC(=O)N1CCC[C@@H]1C=O", "Boc-L-Prolinal\n(■ Stock · v*=0)", TEAL),
        ]
        arrows_m = [
            ("S1: ReFIT 2e⁻", "c=0.03", "+n-BuI", ROSE),
            ("S2: Cycl. Sₙ2", "c=2.62", None, INDIGO),
            ("S3–S4", "MsCl · c=0.08", "+MsCl", SLATE),
            ("S5–S6", "MeMgBr · c=0.12", "+MeMgBr", SLATE),
            ("S7–S12", "Weinreb→Wittig", "+HWE/Wittig", TEAL),
        ]

        xs = np.linspace(124, 1296, 6)
        y_m = 212.0
        bots = []
        for i, (smi, lbl, col) in enumerate(milestones):
            _w, mh = base.stamp_mol(ctx, smi, xs[i], y_m, bond_px=17.5, bond_lw=2.7)
            ly_m = y_m + max(mh * 0.5 + 12.0, 56.0)
            base.draw_text(ctx, lbl, xs[i], ly_m, size=18.0, color=col, bold=True, va="top")
            bots.append(ly_m + (lbl.count("\n") + 1) * 22.0 + 4.0)
            if i < len(arrows_m):
                stxt, cstr, stock_co, scol = arrows_m[i]
                mx = 0.5 * (xs[i] + xs[i + 1])
                base.draw_straight_arrow(ctx, mx - 30, y_m, mx + 30, y_m, color=scol, lw=2.3, hl=9.5, hw=3.4)
                base.draw_text(ctx, stxt, mx, y_m - 22, size=15.0, color=scol, bold=True)
                base.draw_text(ctx, cstr, mx, y_m + 18, size=13.5, color=MUTED, bold=True)
                if stock_co:
                    base.draw_text(ctx, f"■ {stock_co}", mx, y_m - 44, size=13.5, color=TEAL, bold=True)

        # 3 Crisp Pruned Branches + Backjump Arc neatly spaced below the milestone backbone
        y_pr = 415.0
        pruned = [
            (xs[0], bots[0] + 2.0, 210.0, 355.0, "C[C@H]1CCC[C@H]2CCC(=O)N21", "✗ b00: Lactam (Over-add. · Pruned)"),
            (xs[1], bots[1] + 2.0, 560.0, 355.0, "C[C@H]1CCC[C@H]2C=CC(=O)N21", "✗ b01: Unsat. Lactam (Redox Clash)"),
            (xs[3], bots[3] + 2.0, 930.0, 355.0, "CC(C)(C)OC(=O)N1CCC[C@@H]1CCC=C", "✗ Elimin. Dead-End (Backjump → Int-4)"),
        ]
        for xp, yp, xc, ye, smi_p, lbl_p in pruned:
            _wp, mhp = base.stamp_mol(ctx, smi_p, xc, y_pr, bond_px=16.5, bond_lw=2.1, muted=True)
            base.draw_tree_elbow_branch(ctx, xp, yp, xc, y_pr - mhp * 0.5 - 6.0, ye,
                                        color=(0.74, 0.44, 0.38), lw=1.6, r=10.0)
            base.draw_text(ctx, lbl_p, xc, y_pr + mhp * 0.5 + 10.0, size=15.0, color=(0.66, 0.32, 0.25), bold=True, va="top")

        # Curved Backjump arc from Elimin. Dead-End back to Int-4
        base.draw_bezier_barb_arrow(
            ctx,
            np.array([1018.0, y_pr - 6.0]),
            np.array([1095.0, y_pr - 40.0]),
            np.array([1055.0, bots[3] + 12.0]),
            np.array([xs[3] + 34.0, bots[3] - 4.0]),
            color=ROSE, lw=2.1, hl=9.5, hw=3.4, dashed=True,
        )
        base.draw_text(ctx, "↩ Backjump\n(c = ∞)", 1106.0, 362.0, size=15.2, color=ROSE, bold=True, ha="left")

        # =====================================================================
        # BOTTOM BAND (y = 515..1035): 2 BIG CURVED-ARROW 2e- MECHANISMS + TWIN 3D TSs
        # =====================================================================
        # Left Half: S1·e₂ Native Sₙ2 Alkylation + TS1a‡ 3D Transition State
        base.draw_curly_pair(ctx, 28, 515, 670, 290, "C[C@H]1CCC[C@H]2CC[CH-]N21", "CCCCI",
                             "[#6;-1]", "[CH2][I]", "S1·e₂", "Native Sₙ2 Alkylation (JEPA 0.77)", ROSE, ROSE_BG, bond_px=29.0)
        base.draw_text(ctx, "① import(LiHMDS, I⁻) → ② flow()₁,₂ (Δm=Δq=Δe⁻=0) → ③ finish()",
                       363, 818, size=15.5, color=ROSE, bold=True)

        # Right Half: S2 Intramolecular Sₙ2 Cyclization + TS2a‡ 3D Transition State
        base.draw_curly_intramol(ctx, 722, 515, 670, 290, "C[C@H](CCC[C@H]1CCCN1)OS(C)(=O)=O",
                                 "S2", "Intramol. Sₙ2 Cyclization (Chemo 0.00)", bond_px=29.0)
        base.draw_text(ctx, "④ Triple-Gate Verified (ΔE‡ = +13.1 kcal/mol) → Retro* DP",
                       1057, 818, size=15.5, color=TEAL, bold=True)

        # Studio-lit 3D TS Highlights cleanly anchored beneath each mechanism
        s1 = mts["step1_alkylation"]
        s2 = mts["step2_cyclization"]
        base.draw_glossy_3d_ts(ctx, 42, 842, 308, 192, s1["tsa"]["ts_syms"], s1["tsa"]["ts_coords"],
                               s1["bonds"], s1["tsa"]["pair_0based"],
                               f"TS1a‡ {s1['tsa']['ts_r_ang']:.2f} Å (+65.0)", accent=ROSE)
        base.draw_glossy_3d_ts(ctx, 376, 842, 308, 192, s1["tsb"]["ts_syms"], s1["tsb"]["ts_coords"],
                               s1["bonds"], s1["tsb"]["pair_0based"],
                               f"TS1b‡ {s1['tsb']['ts_r_ang']:.2f} Å (–16.8)", accent=TEAL)
        base.draw_glossy_3d_ts(ctx, 738, 842, 308, 192, s2["tsa"]["ts_syms"], s2["tsa"]["ts_coords"],
                               s2["bonds"], s2["tsa"]["pair_0based"],
                               f"TS2a‡ {s2['tsa']['ts_r_ang']:.2f} Å (+13.1)", accent=ROSE)
        base.draw_glossy_3d_ts(ctx, 1072, 842, 308, 192, s2["tsb"]["ts_syms"], s2["tsb"]["ts_coords"],
                               s2["bonds"], s2["tsb"]["pair_0based"],
                               f"TS2b‡ {s2['tsb']['ts_r_ang']:.2f} Å (–0.6)", accent=TEAL)

        if fmt == "png":
            surf.write_to_png(str(OUT_PNG))
        else:
            surf.finish()

    shutil.copy2(OUT_PNG, PREVIEW)
    print(f"SAVED STREAMLINED ZOOM-IN PANEL c v5: {OUT_PDF} ({W*0.75:.0f}x{H*0.75:.0f} pt)")


if __name__ == "__main__":
    main()
