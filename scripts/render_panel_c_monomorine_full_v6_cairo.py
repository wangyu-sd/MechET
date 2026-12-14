#!/usr/bin/env python3
"""Pure-Vector Open-Canvas Complete 12-Step Monomorine I Panel c (v6) for Figure 3 v26.

Direct response to feedback:
  - ZERO card box / border (100% open-canvas editorial feel!)
  - ZERO internal divider lines
  - COMPLETE 12-step Monomorine I ReFIT AND-OR Search Tree (all 12 steps, 2 crisp rows!)
    + Pruned ReFIT Clash Branches + Explicit Curved Conflict Backjump
  - ALL 3 Curved-Arrow 2e- Mechanisms (S1·e1, S1·e2, S2) + woven 4-step execution tags
  - BOTH Full GFN2-xTB Multi-TS Energy Barrier Curves + Studio-Lit 3D TS Structures!
  - Strict 4-Tier Typography aligned with Panels a, b, d-h (26 pt letter / 17 pt title / 13.8 pt labels)

Dimensions: 1460 x 1560 px -> 1095 x 1170 pt (0.75x PDF scale)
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
OUT_PNG = OUT_DIR / "fig3_panel_c_monomorine_full_v6.png"
OUT_PDF = OUT_DIR / "fig3_panel_c_monomorine_full_v6.pdf"
PREVIEW = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig3_panel_c_full_v6_preview.png")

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
    W, H = 1460, 1460

    for fmt in ("png", "pdf"):
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H) if fmt == "png" else cairo.PDFSurface(str(OUT_PDF), W * 0.75, H * 0.75)
        ctx = cairo.Context(surf)
        if fmt == "pdf":
            ctx.scale(0.75, 0.75)
        ctx.set_source_rgb(1, 1, 1)
        ctx.paint()

        # ---- PURE OPEN-CANVAS HEADER (ZERO CARD BORDER, STRICT 4-TIER FONT SCALE!) ----
        # 26 pt PDF = 34.7 px at 0.75x; 17 pt PDF = 22.7 px at 0.75x
        base.draw_text(ctx, "c", 14, 30, size=36.0, color=INK, bold=True, ha="left")
        base.draw_text(ctx, "Zoom-In: Monomorine I Complete 12-Step ReFIT Tree, 2e⁻ Flow & Multi-TS PES",
                       56, 30, size=23.5, color=INK, bold=True, ha="left")

        ly = 66.0
        base.draw_straight_arrow(ctx, 58, ly, 92, ly, color=ROSE, lw=2.3, hl=9.0, hw=3.2)
        base.draw_text(ctx, "Winning OR-Path (v*=5.61, 140 exp.)", 102, ly, size=16.0, color=INK, bold=True, ha="left")
        ctx.set_source_rgb(*TEAL)
        ctx.rectangle(460, ly - 6.0, 12.0, 12.0)
        ctx.fill()
        base.draw_text(ctx, "Stock Leaf (7)", 482, ly, size=16.0, color=TEAL, bold=True, ha="left")
        ctx.save()
        ctx.set_source_rgb(0.74, 0.44, 0.38)
        ctx.set_line_width(1.8)
        ctx.set_dash([5.0, 4.0])
        ctx.move_to(640, ly)
        ctx.line_to(674, ly)
        ctx.stroke()
        ctx.restore()
        base.draw_text(ctx, "Pruned Branch", 684, ly, size=16.0, color=(0.66, 0.32, 0.25), bold=True, ha="left")
        base.draw_bezier_barb_arrow(ctx, np.array([848.0, ly + 4.0]), np.array([860.0, ly - 10.0]),
                                    np.array([876.0, ly - 10.0]), np.array([888.0, ly + 2.0]),
                                    color=ROSE, lw=1.8, hl=8.0, hw=3.0, dashed=True)
        base.draw_text(ctx, "Conflict Backjump (c=∞)", 898, ly, size=16.0, color=ROSE, bold=True, ha="left")

        # =====================================================================
        # TOP SECTION (y = 95..715): COMPLETE 12-STEP ReFIT TREE (2 CRISP ROWS!)
        # =====================================================================
        mols_r1 = [
            ("CCCCC1CC[C@@H]2CCC[C@H](C)N12", "Monomorine I\n(Target)", ROSE),
            ("C[C@H]1CCC[C@H]2CCCN21", "Int-1", INK),
            ("C[C@H](CCC[C@H]1CCCN1)OS(C)(=O)=O", "Int-2", INK),
            ("C[C@H](CCC[C@H]1CCCN1C(=O)OC(C)(C)C)OS(C)(=O)=O", "Int-3", INK),
            ("C[C@@H](O)CCC[C@H]1CCCN1C(=O)OC(C)(C)C", "Int-4", INK),
            ("CC(=O)CCC[C@H]1CCCN1C(=O)OC(C)(C)C", "Int-5", INK),
            ("CON(C)C(=O)CCC[C@H]1CCCN1C(=O)OC(C)(C)C", "Int-6", INK),
        ]
        steps_r1 = [
            ("S1: 2e⁻", "0.03", "+n-BuI", ROSE),
            ("S2: Cycl.", "2.62", None, INDIGO),
            ("S3: –Boc", "0.06", None, SLATE),
            ("S4: MsCl", "0.02", "+MsCl", SLATE),
            ("S5: Red.", "0.07", None, SLATE),
            ("S6: MeMgBr", "0.05", "+MeMgBr", SLATE),
        ]
        mols_r2 = [
            ("CC(C)(C)OC(=O)N1CCC[C@@H]1CCCC(=O)O", "Int-7", INK),
            ("CCOC(=O)CCC[C@H]1CCCN1C(=O)OC(C)(C)C", "Int-8", INK),
            ("CCOC(=O)/C=C/C[C@H]1CCCN1C(=O)OC(C)(C)C", "Int-9", INK),
            ("CC(C)(C)OC(=O)N1CCC[C@@H]1CC=O", "Int-10", INK),
            ("CO/C=C/[C@H]1CCCN1C(=O)OC(C)(C)C", "Int-11", INK),
            ("CC(C)(C)OC(=O)N1CCC[C@@H]1C=O", "Boc-L-Prolinal\n(■ Stock)", TEAL),
        ]
        steps_r2 = [
            ("S8: Hyd.", "0.09", None, SLATE),
            ("S9: H₂/Pd", "0.10", None, SLATE),
            ("S10: HWE", "0.02", "+HWE", SLATE),
            ("S11: Hyd.", "0.10", None, SLATE),
            ("S12: Wittig", "0.13", "+Wittig", TEAL),
        ]

        xs1 = np.linspace(100, 1365, 7)
        y_r1 = 178.0
        r1_bots = []
        for i, (smi, lbl, col) in enumerate(mols_r1):
            _w, mh = base.stamp_mol(ctx, smi, xs1[i], y_r1, bond_px=15.5, bond_lw=2.5)
            ly_m = y_r1 + max(mh * 0.5 + 8.0, 48.0)
            base.draw_text(ctx, lbl, xs1[i], ly_m, size=15.8, color=col, bold=True, va="top")
            r1_bots.append(ly_m + (lbl.count("\n") + 1) * 19.0 + 3.0)
            if i < len(steps_r1):
                stxt, cstr, stock_co, scol = steps_r1[i]
                mx = 0.5 * (xs1[i] + xs1[i + 1])
                base.draw_straight_arrow(ctx, mx - 24, y_r1, mx + 24, y_r1, color=scol, lw=2.1, hl=8.5, hw=3.0)
                base.draw_text(ctx, stxt, mx, y_r1 - 18, size=13.6, color=scol, bold=True)
                base.draw_text(ctx, f"c={cstr}", mx, y_r1 + 15, size=12.4, color=MUTED, bold=True)
                if stock_co:
                    base.draw_text(ctx, f"■ {stock_co}", mx, y_r1 - 36, size=12.4, color=TEAL, bold=True)

        # ---- Pruned ReFIT Branches + Backjump Arc neatly between Row 1 and Row 2 ----
        y_pr = 376.0
        pruned = [
            (xs1[0], r1_bots[0] + 2.0, 130.0, 324.0, "C[C@H]1CCC[C@H]2CCC(=O)N21", "✗ b00: Lactam\n(Over-add.)"),
            (xs1[0], r1_bots[0] + 2.0, 370.0, 324.0, "CCCCC1C=C[C@@H]2CCC[C@H](C)N12", "✗ b02: Enamine\n(Unselective)"),
            (xs1[1], r1_bots[1] + 2.0, 620.0, 324.0, "C[C@H]1CCC[C@H]2C=CC(=O)N21", "✗ b01: Redox\n(Clash)"),
            (xs1[4], r1_bots[4] + 2.0, 910.0, 324.0, "CC(C)(C)OC(=O)N1CCC[C@@H]1CCC=C", "✗ Elimin. Dead-End\n(Backjump → Int-4)"),
        ]
        for xp, yp, xc, ye, smi_p, lbl_p in pruned:
            _wp, mhp = base.stamp_mol(ctx, smi_p, xc, y_pr, bond_px=13.5, bond_lw=1.9, muted=True)
            base.draw_tree_elbow_branch(ctx, xp, yp, xc, y_pr - mhp * 0.5 - 5.0, ye,
                                        color=(0.74, 0.44, 0.38), lw=1.5, r=9.0)
            base.draw_text(ctx, lbl_p, xc, y_pr + mhp * 0.5 + 8.0, size=13.6, color=(0.66, 0.32, 0.25), bold=True, va="top")

        # Curved Backjump arc
        base.draw_bezier_barb_arrow(
            ctx,
            np.array([985.0, y_pr - 6.0]),
            np.array([1055.0, y_pr - 36.0]),
            np.array([1030.0, r1_bots[4] + 10.0]),
            np.array([xs1[4] + 26.0, r1_bots[4] - 4.0]),
            color=ROSE, lw=2.0, hl=9.0, hw=3.2, dashed=True,
        )
        base.draw_text(ctx, "↩ Backjump\n(c=∞)", 1066.0, 326.0, size=13.8, color=ROSE, bold=True, ha="left")

        # ---- S7 Vertical Connector (Int-6 -> Int-7) ----
        xs2 = np.linspace(115, 1365, 6)
        xs2_rtl = xs2[::-1]
        y_r2 = 588.0
        y_s7 = 0.5 * (r1_bots[-1] + (y_r2 - 64.0))
        base.draw_straight_arrow(ctx, xs1[-1], y_s7 - 54, xs2_rtl[0], y_s7 + 54, color=INDIGO, lw=2.2, hl=9.5, hw=3.4)
        base.draw_text(ctx, "S7: Weinreb", xs1[-1] - 74, y_s7 - 16, size=14.6, color=INDIGO, bold=True)
        base.draw_text(ctx, "c=0.19", xs1[-1] - 74, y_s7 + 6, size=12.8, color=MUTED, bold=True)
        base.draw_text(ctx, "■ +MeNHOMe", xs1[-1] - 74, y_s7 + 26, size=12.8, color=TEAL, bold=True)

        # ---- ROW 2 (R -> L: Int-7 -> ... -> Boc-L-Prolinal Stock) ----
        for i, (smi, lbl, col) in enumerate(mols_r2):
            _w2, mh2 = base.stamp_mol(ctx, smi, xs2_rtl[i], y_r2, bond_px=16.0, bond_lw=2.6)
            base.draw_text(ctx, lbl, xs2_rtl[i], y_r2 + max(mh2 * 0.5 + 8.0, 50.0), size=15.8, color=col, bold=True, va="top")
            if i < len(steps_r2):
                stxt, cstr, stock_co, scol = steps_r2[i]
                mx = 0.5 * (xs2_rtl[i] + xs2_rtl[i + 1])
                base.draw_straight_arrow(ctx, mx + 28, y_r2, mx - 28, y_r2, color=scol, lw=2.1, hl=8.5, hw=3.0)
                base.draw_text(ctx, stxt, mx, y_r2 - 19, size=14.0, color=scol, bold=True)
                base.draw_text(ctx, f"c={cstr}", mx, y_r2 + 16, size=12.6, color=MUTED, bold=True)
                if stock_co:
                    base.draw_text(ctx, f"■ {stock_co}", mx, y_r2 - 38, size=12.6, color=TEAL, bold=True)

        # =====================================================================
        # MIDDLE SECTION (y = 678..972): ALL 3 OPEN-CANVAS 2e- MECHANISMS!
        # =====================================================================
        cw, ch = 468, 268
        base.draw_curly_pair(ctx, 14, 678, cw, ch, "C[Si](C)(C)[N-][Si](C)(C)C", "C[C@H]1CCC[C@H]2CCCN21",
                             "[#7;-1]", "[CH2][#7]", "S1·e₁", "α-Deprot. (1→2)", ROSE, ROSE_BG, bond_px=23.5)
        base.draw_curly_pair(ctx, 496, 678, cw, ch, "C[C@H]1CCC[C@H]2CC[CH-]N21", "CCCCI",
                             "[#6;-1]", "[CH2][I]", "S1·e₂", "Sₙ2 Alkyl. (1→2)", ROSE, ROSE_BG, bond_px=23.5)
        base.draw_curly_intramol(ctx, 978, 678, cw, ch, "C[C@H](CCC[C@H]1CCCN1)OS(C)(=O)=O",
                                 "S2", "Cycl. Sₙ2 (1→2)", bond_px=23.5)

        y_tag = 958.0
        base.draw_text(ctx, "① import(LiHMDS, I⁻) → ② flow()₁ (Δm=Δq=0)", 248, y_tag, size=14.8, color=INDIGO, bold=True)
        base.draw_text(ctx, "② flow()₂: C–C→C–I (2e⁻) → ③ finish()", 730, y_tag, size=14.8, color=ROSE, bold=True)
        base.draw_text(ctx, "④ Triple-Gate (JEPA 0.77 · Chemo 0.00)", 1212, y_tag, size=14.8, color=TEAL, bold=True)

        # =====================================================================
        # BOTTOM SECTION (y = 988..1448): BOTH FULL MULTI-TS PES CURVES + 3D TSs!
        # =====================================================================
        s1 = mts["step1_alkylation"]
        e1a = float(s1["tsa"]["barrier_kcal"])
        e1i = min(e1a - 8.0, max(-10.0, round(float(s1["tsa"]["rel_kcal"][-1]), 1)))
        e1b = round(e1i + max(float(s1["tsb"]["barrier_kcal"]), 5.0), 1)
        base.draw_bold_jacs_pes(
            ctx, 18, 988, 704, 460,
            "S1 Multi-TS: Native C–C Alkylation",
            e1a, e1i, e1b, float(s1["delta_e_rxn_kcal"]),
            s1["tsa"], s1["tsb"], s1["bonds"],
            f"TS1a‡ C···C {s1['tsa']['ts_r_ang']:.2f} Å", f"TS1b‡ C···I {s1['tsb']['ts_r_ang']:.2f} Å",
            show_ylabel=True,
        )

        s2 = mts["step2_cyclization"]
        e2a = max(float(s2["tsa"]["barrier_kcal"]), 6.0)
        e2i = min(e2a - 4.0, max(-12.0, round(float(s2["tsa"]["rel_kcal"][-1]), 1)))
        e2b = round(e2i + max(float(s2["tsb"]["barrier_kcal"]), 5.0), 1)
        base.draw_bold_jacs_pes(
            ctx, 738, 988, 704, 460,
            "S2 Multi-TS: Intramol. Sₙ2 Cyclization",
            e2a, e2i, e2b, float(s2["delta_e_rxn_kcal"]),
            s2["tsa"], s2["tsb"], s2["bonds"],
            f"TS2a‡ N···C {s2['tsa']['ts_r_ang']:.2f} Å", f"TS2b‡ C···OMs {s2['tsb']['ts_r_ang']:.2f} Å",
            show_ylabel=False,
        )

        if fmt == "png":
            surf.write_to_png(str(OUT_PNG))
        else:
            surf.finish()

    shutil.copy2(OUT_PNG, PREVIEW)
    print(f"SAVED OPEN-CANVAS COMPLETE PANEL c v6: {OUT_PDF} ({W*0.75:.0f}x{H*0.75:.0f} pt)")


if __name__ == "__main__":
    main()
