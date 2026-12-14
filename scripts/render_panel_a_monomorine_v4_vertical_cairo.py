#!/usr/bin/env python3
"""Pure-Vector Vertical Panel a (v4) for Figure 3 v24 (Asymmetric Magazine Two-Column Layout).

Dimensions: 1140 x 1760 px -> 855 x 1320 pt (0.75x PDF scale) — fits Left-Top 44.5% x 54.5% slot!
Features:
  - ZERO internal divider lines (pure open-canvas Nature Chemistry typography)
  - Harmonized Mineral Teal x Dusty Rose x Soft Indigo palette matching Panels b-h
  - 3-Row Serpentine 12-Step Monomorine I ReFIT AND-OR Tree (larger, crisp RDKit molecules!)
  - Pruned ReFIT clash branches + explicit curved Conflict Backjump arc
  - 3 Open-Canvas Curved-Arrow 2e- Mechanisms (S1·e1, S1·e2, S2) + woven 4-step execution tags
  - Compact Twin 3D GFN2-xTB TS Highlights (TS1a‡ C···C 1.80 Å & TS2a‡ N···C 2.25 Å)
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
OUT_PNG = OUT_DIR / "fig3_panel_a_monomorine_v4_vertical.png"
OUT_PDF = OUT_DIR / "fig3_panel_a_monomorine_v4_vertical.pdf"
PREVIEW = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig3_panel_a_v4_vertical_preview.png")

INK     = (0.08, 0.10, 0.14)
MUTED   = (0.34, 0.39, 0.46)
TEAL    = (0.09, 0.36, 0.43)
TEAL_BG = (0.90, 0.95, 0.96)
INDIGO  = (0.31, 0.40, 0.64)
ROSE    = (0.74, 0.27, 0.29)
ROSE_BG = (0.98, 0.93, 0.93)
SLATE   = (0.28, 0.33, 0.40)


def main():
    mts = json.loads(base.MONO_TS_JSON.read_text(encoding="utf-8"))
    W, H = 1140, 1760

    for fmt in ("png", "pdf"):
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H) if fmt == "png" else cairo.PDFSurface(str(OUT_PDF), W * 0.75, H * 0.75)
        ctx = cairo.Context(surf)
        if fmt == "pdf":
            ctx.scale(0.75, 0.75)
        ctx.set_source_rgb(1, 1, 1)
        ctx.paint()

        # ---- EDITORIAL HEADER + COMPACT LEGEND ----
        base.draw_text(ctx, "a", 18, 34, size=44, color=INK, bold=True, ha="left")
        base.draw_text(ctx, "Monomorine I 12-Step ReFIT Tree & 2e⁻ Execution", 64, 34, size=27.0, color=INK, bold=True, ha="left")

        ly = 72.0
        base.draw_straight_arrow(ctx, 66, ly, 96, ly, color=ROSE, lw=2.2, hl=8.5, hw=3.0)
        base.draw_text(ctx, "OR-Path (v*=5.61)", 104, ly, size=15.0, color=INK, bold=True, ha="left")
        ctx.set_source_rgb(*TEAL)
        ctx.rectangle(292, ly - 5.5, 11.0, 11.0)
        ctx.fill()
        base.draw_text(ctx, "Stock Leaf (7)", 310, ly, size=15.0, color=TEAL, bold=True, ha="left")
        ctx.save()
        ctx.set_source_rgb(0.74, 0.44, 0.38)
        ctx.set_line_width(1.7)
        ctx.set_dash([5.0, 4.0])
        ctx.move_to(460, ly)
        ctx.line_to(490, ly)
        ctx.stroke()
        ctx.restore()
        base.draw_text(ctx, "Pruned Branch", 498, ly, size=15.0, color=(0.66, 0.32, 0.25), bold=True, ha="left")
        base.draw_bezier_barb_arrow(ctx, np.array([654.0, ly + 4.0]), np.array([666.0, ly - 10.0]),
                                    np.array([680.0, ly - 10.0]), np.array([692.0, ly + 2.0]),
                                    color=ROSE, lw=1.7, hl=7.5, hw=2.8, dashed=True)
        base.draw_text(ctx, "Backjump · 140 exp.", 700, ly, size=15.0, color=ROSE, bold=True, ha="left")

        # =====================================================================
        # SERPENTINE 3-ROW 12-STEP ReFIT AND-OR SEARCH TREE (y = 105..910)
        # =====================================================================
        row1 = [
            ("CCCCC1CC[C@@H]2CCC[C@H](C)N12", "Monomorine I\n(Target)", ROSE),
            ("C[C@H]1CCC[C@H]2CCCN21", "Int-1", INK),
            ("C[C@H](CCC[C@H]1CCCN1)OS(C)(=O)=O", "Int-2", INK),
            ("C[C@H](CCC[C@H]1CCCN1C(=O)OC(C)(C)C)OS(C)(=O)=O", "Int-3", INK),
        ]
        s_r1 = [
            ("S1: ReFIT 2e⁻", "c=0.03", "+n-BuI", ROSE),
            ("S2: Cycl. Sₙ2", "c=2.62", None, INDIGO),
            ("S3: –Boc", "c=0.06", None, SLATE),
        ]
        # Row 2 (right to left: Int-4 <- Int-5 <- Int-6 <- Int-7 -> wait: Int-3 -> Int-4 on right!)
        row2 = [
            ("C[C@@H](O)CCC[C@H]1CCCN1C(=O)OC(C)(C)C", "Int-4", INK),
            ("CC(=O)CCC[C@H]1CCCN1C(=O)OC(C)(C)C", "Int-5", INK),
            ("CON(C)C(=O)CCC[C@H]1CCCN1C(=O)OC(C)(C)C", "Int-6", INK),
            ("CC(C)(C)OC(=O)N1CCC[C@@H]1CCCC(=O)O", "Int-7", INK),
        ]
        s_r2 = [
            ("S5: Red.", "c=0.07", None, SLATE),
            ("S6: MeMgBr", "c=0.05", "+MeMgBr", SLATE),
            ("S7: Weinreb", "c=0.19", "+MeNHOMe", INDIGO),
        ]
        # Row 3 (left to right: Int-8 -> Int-9 -> Int-10 -> Int-11 -> Boc-L-Prolinal)
        row3 = [
            ("CCOC(=O)CCC[C@H]1CCCN1C(=O)OC(C)(C)C", "Int-8", INK),
            ("CCOC(=O)/C=C/C[C@H]1CCCN1C(=O)OC(C)(C)C", "Int-9", INK),
            ("CC(C)(C)OC(=O)N1CCC[C@@H]1CC=O", "Int-10", INK),
            ("CO/C=C/[C@H]1CCCN1C(=O)OC(C)(C)C", "Int-11", INK),
            ("CC(C)(C)OC(=O)N1CCC[C@@H]1C=O", "Boc-L-Prolinal\n(■ Stock)", TEAL),
        ]
        s_r3 = [
            ("S9: H₂/Pd", "c=0.10", None, SLATE),
            ("S10: HWE", "c=0.02", "+HWE", SLATE),
            ("S11: Hyd.", "c=0.10", None, SLATE),
            ("S12: Wittig", "c=0.13", "+Wittig", TEAL),
        ]

        # ---- ROW 1 (L -> R) ----
        xs1 = np.linspace(145, 995, 4)
        y1 = 185.0
        r1_bots = []
        for i, (smi, lbl, col) in enumerate(row1):
            _w, mh = base.stamp_mol(ctx, smi, xs1[i], y1, bond_px=21.5, bond_lw=3.0)
            ly_m = y1 + max(mh * 0.5 + 10.0, 56.0)
            base.draw_text(ctx, lbl, xs1[i], ly_m, size=17.5, color=col, bold=True, va="top")
            r1_bots.append(ly_m + (lbl.count("\n") + 1) * 21.0 + 2.0)
            if i < len(s_r1):
                stxt, cstr, stock_co, scol = s_r1[i]
                mx = 0.5 * (xs1[i] + xs1[i + 1])
                base.draw_straight_arrow(ctx, mx - 34, y1, mx + 34, y1, color=scol, lw=2.2, hl=9.5, hw=3.4)
                base.draw_text(ctx, stxt, mx, y1 - 21, size=15.5, color=scol, bold=True)
                base.draw_text(ctx, cstr, mx, y1 + 17, size=13.5, color=MUTED, bold=True)
                if stock_co:
                    base.draw_text(ctx, f"■ {stock_co}", mx, y1 - 43, size=13.5, color=TEAL, bold=True)

        # ---- PRUNED ReFIT BRANCHES (compact, zero-overlap under Row 1) ----
        y_pr = 376.0
        pruned = [
            (xs1[0], r1_bots[0] + 2.0, 155.0, 322.0, "C[C@H]1CCC[C@H]2CCC(=O)N21", "✗ b00: Lactam\n(Over-add.)"),
            (xs1[0], r1_bots[0] + 2.0, 425.0, 322.0, "CCCCC1C=C[C@@H]2CCC[C@H](C)N12", "✗ b02: Enamine\n(Unselective)"),
            (xs1[1], r1_bots[1] + 2.0, 695.0, 322.0, "C[C@H]1CCC[C@H]2C=CC(=O)N21", "✗ b01: Redox\n(Clash · Pruned)"),
        ]
        for xp, yp, xc, ye, smi_p, lbl_p in pruned:
            _wp, mhp = base.stamp_mol(ctx, smi_p, xc, y_pr, bond_px=15.5, bond_lw=2.0, muted=True)
            base.draw_tree_elbow_branch(ctx, xp, yp, xc, y_pr - mhp * 0.5 - 6.0, ye,
                                        color=(0.74, 0.44, 0.38), lw=1.5, r=10.0)
            base.draw_text(ctx, lbl_p, xc, y_pr + mhp * 0.5 + 9.0, size=14.2, color=(0.66, 0.32, 0.25), bold=True, va="top")

        # ---- S4 vertical connector (Int-3 -> Int-4 on right) ----
        y2 = 576.0
        xs2 = xs1[::-1]  # R -> L: Int-4 at xs1[3]=995, Int-5 at xs1[2], Int-6 at xs1[1], Int-7 at xs1[0]=145
        y_s4 = 0.5 * (r1_bots[-1] + (y2 - 68.0))
        base.draw_straight_arrow(ctx, xs1[-1], y_s4 - 52, xs2[0], y_s4 + 52, color=SLATE, lw=2.2, hl=9.5, hw=3.4)
        base.draw_text(ctx, "S4: MsCl", xs1[-1] - 66, y_s4 - 16, size=15.5, color=SLATE, bold=True)
        base.draw_text(ctx, "c=0.02", xs1[-1] - 66, y_s4 + 6, size=13.5, color=MUTED, bold=True)
        base.draw_text(ctx, "■ +MsCl", xs1[-1] - 66, y_s4 + 26, size=13.5, color=TEAL, bold=True)

        # ---- ROW 2 (R -> L: Int-4 -> Int-5 -> Int-6 -> Int-7) ----
        r2_bots = []
        for i, (smi, lbl, col) in enumerate(row2):
            _w, mh = base.stamp_mol(ctx, smi, xs2[i], y2, bond_px=20.0, bond_lw=2.9)
            ly_m = y2 + max(mh * 0.5 + 10.0, 56.0)
            base.draw_text(ctx, lbl, xs2[i], ly_m, size=17.5, color=col, bold=True, va="top")
            r2_bots.append(ly_m + 24.0)
            if i < len(s_r2):
                stxt, cstr, stock_co, scol = s_r2[i]
                mx = 0.5 * (xs2[i] + xs2[i + 1])
                base.draw_straight_arrow(ctx, mx + 34, y2, mx - 34, y2, color=scol, lw=2.2, hl=9.5, hw=3.4)
                base.draw_text(ctx, stxt, mx, y2 - 21, size=15.5, color=scol, bold=True)
                base.draw_text(ctx, cstr, mx, y2 + 17, size=13.5, color=MUTED, bold=True)
                if stock_co:
                    base.draw_text(ctx, f"■ {stock_co}", mx, y2 - 43, size=13.5, color=TEAL, bold=True)

        # ---- Explicit Backjump dead-end neatly tucked below Int-4 on right ----
        x_bj, y_bj = 985.0, 720.0
        _wb, mhb = base.stamp_mol(ctx, "CC(C)(C)OC(=O)N1CCC[C@@H]1CCC=C", x_bj, y_bj, bond_px=14.5, bond_lw=1.9, muted=True)
        base.draw_bezier_barb_arrow(
            ctx,
            np.array([x_bj - 64.0, y_bj - 4.0]),
            np.array([x_bj - 110.0, y_bj - 34.0]),
            np.array([x_bj - 96.0, r2_bots[0] + 10.0]),
            np.array([xs2[0] - 28.0, r2_bots[0] - 6.0]),
            color=ROSE, lw=1.9, hl=9.0, hw=3.2, dashed=True,
        )
        base.draw_text(ctx, "↩ Backjump\n(c=∞)", x_bj - 135.0, 688.0, size=13.8, color=ROSE, bold=True, ha="right")
        base.draw_text(ctx, "✗ Elimin. Dead-End", x_bj, y_bj + mhb * 0.5 + 8.0, size=13.8, color=(0.66, 0.32, 0.25), bold=True, va="top")

        # ---- S8 vertical connector (Int-7 -> Int-8 on left) ----
        y3 = 860.0
        xs3 = np.linspace(112, 1020, 5)
        y_s8 = 0.5 * (r2_bots[-1] + (y3 - 68.0))
        base.draw_straight_arrow(ctx, xs2[-1], y_s8 - 44, xs3[0], y_s8 + 44, color=SLATE, lw=2.2, hl=9.5, hw=3.4)
        base.draw_text(ctx, "S8: Hydrol.", xs2[-1] + 68, y_s8 - 8, size=15.5, color=SLATE, bold=True)
        base.draw_text(ctx, "c=0.09", xs2[-1] + 68, y_s8 + 14, size=13.5, color=MUTED, bold=True)

        # ---- ROW 3 (L -> R: Int-8 -> Int-9 -> Int-10 -> Int-11 -> Boc-L-Prolinal Stock) ----
        for i, (smi, lbl, col) in enumerate(row3):
            _w, mh = base.stamp_mol(ctx, smi, xs3[i], y3, bond_px=17.5, bond_lw=2.6)
            ly_m = y3 + max(mh * 0.5 + 10.0, 50.0)
            base.draw_text(ctx, lbl, xs3[i], ly_m, size=16.5, color=col, bold=True, va="top")
            if i < len(s_r3):
                stxt, cstr, stock_co, scol = s_r3[i]
                mx = 0.5 * (xs3[i] + xs3[i + 1])
                base.draw_straight_arrow(ctx, mx - 26, y3, mx + 26, y3, color=scol, lw=2.1, hl=9.0, hw=3.2)
                base.draw_text(ctx, stxt, mx, y3 - 20, size=14.2, color=scol, bold=True)
                base.draw_text(ctx, cstr, mx, y3 + 16, size=12.8, color=MUTED, bold=True)
                if stock_co:
                    base.draw_text(ctx, f"■ {stock_co}", mx, y3 - 40, size=12.8, color=TEAL, bold=True)

        # =====================================================================
        # MIDDLE BAND (y = 975..1295): 3 OPEN-CANVAS 2e- MECHANISMS (ZERO DIVIDER LINES!)
        # =====================================================================
        cw, ch = 362, 278
        base.draw_curly_pair(ctx, 18, 975, cw, ch, "C[Si](C)(C)[N-][Si](C)(C)C", "C[C@H]1CCC[C@H]2CCCN21",
                             "[#7;-1]", "[CH2][#7]", "S1·e₁", "α-Deprot.", ROSE, ROSE_BG, bond_px=21.5)
        base.draw_curly_pair(ctx, 390, 975, cw, ch, "C[C@H]1CCC[C@H]2CC[CH-]N21", "CCCCI",
                             "[#6;-1]", "[CH2][I]", "S1·e₂", "Sₙ2 Alkyl.", ROSE, ROSE_BG, bond_px=21.5)
        base.draw_curly_intramol(ctx, 762, 975, cw, ch, "C[C@H](CCC[C@H]1CCCN1)OS(C)(=O)=O",
                                 "S2", "Cycl. Sₙ2", bond_px=21.5)

        # Woven execution tags directly under the 3 mechanisms
        y_tag = 1270.0
        base.draw_text(ctx, "① import(LiHMDS) → ② flow()₁", 199.0, y_tag, size=14.5, color=INDIGO, bold=True)
        base.draw_text(ctx, "② flow()₂ (2e⁻) → ③ finish()", 571.0, y_tag, size=14.5, color=ROSE, bold=True)
        base.draw_text(ctx, "④ Triple-Gate (JEPA 0.77)", 943.0, y_tag, size=14.5, color=TEAL, bold=True)

        # =====================================================================
        # BOTTOM BAND (y = 1308..1745): COMPACT TWIN MULTI-TS PES + 3D TSs (ZERO DIVIDER LINES!)
        # =====================================================================
        s1 = mts["step1_alkylation"]
        e1a = float(s1["tsa"]["barrier_kcal"])
        e1i = min(e1a - 8.0, max(-10.0, round(float(s1["tsa"]["rel_kcal"][-1]), 1)))
        e1b = round(e1i + max(float(s1["tsb"]["barrier_kcal"]), 5.0), 1)
        base.draw_bold_jacs_pes(
            ctx, 18, 1308, 545, 434,
            "S1 Multi-TS: Native C–C Alkylation",
            e1a, e1i, e1b, float(s1["delta_e_rxn_kcal"]),
            s1["tsa"], s1["tsb"], s1["bonds"],
            f"TS1a‡ {s1['tsa']['ts_r_ang']:.2f}Å", f"TS1b‡ {s1['tsb']['ts_r_ang']:.2f}Å",
            show_ylabel=True,
        )

        s2 = mts["step2_cyclization"]
        e2a = max(float(s2["tsa"]["barrier_kcal"]), 6.0)
        e2i = min(e2a - 4.0, max(-12.0, round(float(s2["tsa"]["rel_kcal"][-1]), 1)))
        e2b = round(e2i + max(float(s2["tsb"]["barrier_kcal"]), 5.0), 1)
        base.draw_bold_jacs_pes(
            ctx, 578, 1308, 545, 434,
            "S2 Multi-TS: Indolizidine Cyclization",
            e2a, e2i, e2b, float(s2["delta_e_rxn_kcal"]),
            s2["tsa"], s2["tsb"], s2["bonds"],
            f"TS2a‡ {s2['tsa']['ts_r_ang']:.2f}Å", f"TS2b‡ {s2['tsb']['ts_r_ang']:.2f}Å",
            show_ylabel=False,
        )

        if fmt == "png":
            surf.write_to_png(str(OUT_PNG))
        else:
            surf.finish()

    shutil.copy2(OUT_PNG, PREVIEW)
    print(f"SAVED VERTICAL PANEL a v4: {OUT_PDF} ({W*0.75:.0f}x{H*0.75:.0f} pt)")


if __name__ == "__main__":
    main()
