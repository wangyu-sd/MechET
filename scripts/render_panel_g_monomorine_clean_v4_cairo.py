#!/usr/bin/env python3
"""Pure-Vector Ultra-Clean Full-Width Panel g (v4) for Figure 3 v35.

Decluttered Nature Chemistry editorial polish of Monomorine I 12-Step ReFIT Tree:
  - Keeps ALL 12 real synthesis steps (Monomorine I -> Int-1..Int-11 -> Boc-L-Prolinal Stock)
  - Removes noisy routine-step cost clutter (keeps key decision costs S1, S2, S7 & v*=5.61)
  - Trims 5 tangled ghost branches -> 3 clean, non-crossing canonical pruned/Backjump branches
  - Generous vertical breathing room between Tree -> 3 Curved-Arrow 2e- Mechanisms -> Twin Multi-TS PES
  - Crisp, shorter, unified typography matching v34/v35 print-scale hierarchy (ZERO divider lines!)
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
OUT_PNG = OUT_DIR / "fig3_panel_g_monomorine_clean_v4.png"
OUT_PDF = OUT_DIR / "fig3_panel_g_monomorine_clean_v4.pdf"
PREVIEW = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig3_panel_g_clean_v4_preview.png")

INK     = (0.07, 0.09, 0.13)
MUTED   = (0.35, 0.40, 0.47)
TEAL    = (0.08, 0.35, 0.42)
INDIGO  = (0.29, 0.39, 0.63)
ROSE    = (0.74, 0.27, 0.29)
ROSE_BG = (0.98, 0.93, 0.93)
SLATE   = (0.28, 0.33, 0.40)


def main():
    mts = json.loads(base.MONO_TS_JSON.read_text(encoding="utf-8"))
    W, H = 2560, 1490

    for fmt in ("png", "pdf"):
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H) if fmt == "png" else cairo.PDFSurface(str(OUT_PDF), W * 0.75, H * 0.75)
        ctx = cairo.Context(surf)
        if fmt == "pdf":
            ctx.scale(0.75, 0.75)
        ctx.set_source_rgb(1, 1, 1)
        ctx.paint()

        # ---- CLEAN EDITORIAL HEADER + MINIMAL LEGEND (BOLD +40% FONTS!) ----
        base.draw_text(ctx, "g", 22, 34, size=60, color=INK, bold=True, ha="left")
        base.draw_text(ctx, "Monomorine I: 12-Step ReFIT Tree, 2e⁻ Execution & Multi-TS PES",
                       84, 34, size=38.0, color=INK, bold=True, ha="left")

        ly_leg = 80.0
        base.draw_straight_arrow(ctx, 86, ly_leg, 130, ly_leg, color=ROSE, lw=3.0, hl=11.0, hw=4.0)
        base.draw_text(ctx, "Winning Path (v*=5.61, 140 exp.)", 142, ly_leg, size=23.0, color=INK, bold=True, ha="left")
        ctx.set_source_rgb(*TEAL)
        ctx.rectangle(648, ly_leg - 7.5, 15.0, 15.0)
        ctx.fill()
        base.draw_text(ctx, "Stock (7, v*=0)", 674, ly_leg, size=23.0, color=TEAL, bold=True, ha="left")
        ctx.save()
        ctx.set_source_rgb(0.74, 0.44, 0.38)
        ctx.set_line_width(2.4)
        ctx.set_dash([7.0, 4.0])
        ctx.move_to(940, ly_leg)
        ctx.line_to(984, ly_leg)
        ctx.stroke()
        ctx.restore()
        base.draw_text(ctx, "Pruned Clash", 996, ly_leg, size=23.0, color=(0.66, 0.32, 0.25), bold=True, ha="left")
        base.draw_bezier_barb_arrow(ctx, np.array([1238.0, ly_leg + 4.0]), np.array([1254.0, ly_leg - 12.0]),
                                    np.array([1276.0, ly_leg - 12.0]), np.array([1292.0, ly_leg + 2.0]),
                                    color=ROSE, lw=2.4, hl=9.5, hw=3.5, dashed=True)
        base.draw_text(ctx, "Backjump (c=∞)", 1306, ly_leg, size=23.0, color=ROSE, bold=True, ha="left")

        # =====================================================================
        # TOP SECTION (y = 110..745): DECLUTTERED 12-STEP ReFIT TREE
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
        # Clean step labels (costs shown only on key decision steps S1, S2, S7!)
        steps_r1 = [
            ("S1: ReFIT 2e⁻", "c = 0.03", "+n-BuI", ROSE),
            ("S2: Cycl. Sₙ2", "c = 2.62", None, INDIGO),
            ("S3: –Boc", None, None, SLATE),
            ("S4: MsCl", None, "+MsCl", SLATE),
            ("S5: Red.", None, None, SLATE),
            ("S6: MeMgBr", None, "+MeMgBr", SLATE),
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
            ("S8: Hydrol.", None, None, SLATE),
            ("S9: H₂/Pd", None, None, SLATE),
            ("S10: HWE", None, "+HWE", SLATE),
            ("S11: Hydrol.", None, None, SLATE),
            ("S12: Wittig", None, "+Wittig", TEAL),
        ]

        xs1 = np.linspace(165, 2395, 7)
        y_r1 = 186.0
        r1_bots = []
        for i, (smi, lbl, col) in enumerate(mols_r1):
            _w, mh = base.stamp_mol(ctx, smi, xs1[i], y_r1, bond_px=26.5, bond_lw=3.8)
            ly = y_r1 + max(mh * 0.5 + 10.0, 64.0)
            base.draw_text(ctx, lbl, xs1[i], ly, size=26.0, color=col, bold=True, va="top")
            r1_bots.append(ly + (lbl.count("\n") + 1) * 30.0 + 2.0)
            if i < len(steps_r1):
                stxt, cstr, stock_co, scol = steps_r1[i]
                mx = 0.5 * (xs1[i] + xs1[i + 1])
                base.draw_straight_arrow(ctx, mx - 40, y_r1, mx + 40, y_r1, color=scol, lw=2.8, hl=11.5, hw=4.0)
                base.draw_text(ctx, stxt, mx, y_r1 - 24, size=23.5, color=scol, bold=True)
                if cstr:
                    base.draw_text(ctx, cstr, mx, y_r1 + 24, size=20.0, color=MUTED, bold=True)
                if stock_co:
                    base.draw_text(ctx, f"■ {stock_co}", mx, y_r1 - 54, size=20.0, color=TEAL, bold=True)

        # ---- 3 CLEAN, NON-CROSSING CANONICAL PRUNED BRANCHES + BACKJUMP (TIGHT!) ----
        y_pr = 382.0
        pruned = [
            (xs1[0], r1_bots[0] + 2.0, 290.0, 328.0, "C[C@H]1CCC[C@H]2CCC(=O)N21", "✗ b00: Lactam Over-add."),
            (xs1[1], r1_bots[1] + 2.0, 900.0, 328.0, "C[C@H]1CCC[C@H]2C=CC(=O)N21", "✗ b01: Redox Clash"),
            (xs1[4], r1_bots[4] + 2.0, 1640.0, 328.0, "CC(C)(C)OC(=O)N1CCC[C@@H]1CCC=C", "✗ Elimin. Dead-End"),
        ]
        for xp, yp, xc, ye, smi_p, lbl_p in pruned:
            _wp, mhp = base.stamp_mol(ctx, smi_p, xc, y_pr, bond_px=19.5, bond_lw=2.5, muted=True)
            base.draw_tree_elbow_branch(ctx, xp, yp, xc, y_pr - mhp * 0.5 - 6.0, ye,
                                        color=(0.74, 0.44, 0.38), lw=2.0, r=10.0)
            base.draw_text(ctx, lbl_p, xc, y_pr + mhp * 0.5 + 10.0, size=23.0, color=(0.66, 0.32, 0.25), bold=True, va="top")

        base.draw_bezier_barb_arrow(
            ctx,
            np.array([1748.0, y_pr - 6.0]),
            np.array([1844.0, y_pr - 36.0]),
            np.array([1818.0, r1_bots[4] + 8.0]),
            np.array([xs1[4] + 38.0, r1_bots[4] - 4.0]),
            color=ROSE, lw=2.6, hl=11.5, hw=4.0, dashed=True,
        )
        base.draw_text(ctx, "↩ Backjump (c=∞)", 1862.0, 342.0, size=22.5, color=ROSE, bold=True, ha="left")

        # ---- S7 Vertical Connector (Int-6 -> Int-7) ----
        xs2 = np.linspace(165, 2395, 6)
        xs2_rtl = xs2[::-1]
        y_r2 = 576.0
        y_s7 = 0.5 * (r1_bots[-1] + (y_r2 - 74.0))
        base.draw_straight_arrow(ctx, xs1[-1], y_s7 - 48, xs2_rtl[0], y_s7 + 48, color=INDIGO, lw=2.8, hl=11.5, hw=4.0)
        base.draw_text(ctx, "S7: Weinreb", xs1[-1] - 118, y_s7 - 16, size=23.5, color=INDIGO, bold=True)
        base.draw_text(ctx, "c=0.19 · ■ +MeNHOMe", xs1[-1] - 118, y_s7 + 18, size=19.5, color=TEAL, bold=True)

        # ---- ROW 2 (R -> L: Int-7 -> ... -> Boc-L-Prolinal Stock) ----
        for i, (smi, lbl, col) in enumerate(mols_r2):
            _w2, mh2 = base.stamp_mol(ctx, smi, xs2_rtl[i], y_r2, bond_px=26.5, bond_lw=3.8)
            base.draw_text(ctx, lbl, xs2_rtl[i], y_r2 + max(mh2 * 0.5 + 10.0, 64.0), size=26.0, color=col, bold=True, va="top")
            if i < len(steps_r2):
                stxt, cstr, stock_co, scol = steps_r2[i]
                mx = 0.5 * (xs2_rtl[i] + xs2_rtl[i + 1])
                base.draw_straight_arrow(ctx, mx + 46, y_r2, mx - 46, y_r2, color=scol, lw=2.8, hl=11.5, hw=4.0)
                base.draw_text(ctx, stxt, mx, y_r2 - 24, size=23.5, color=scol, bold=True)
                if stock_co:
                    base.draw_text(ctx, f"■ {stock_co}", mx, y_r2 - 54, size=20.0, color=TEAL, bold=True)

        # =====================================================================
        # MIDDLE ROW (y = 708..982): 3 CRISP OPEN-CANVAS 2e- MECHANISMS (TIGHT & BOLD!)
        # =====================================================================
        cw, ch = 816, 266
        base.draw_curly_pair(ctx, 32, 708, cw, ch, "C[Si](C)(C)[N-][Si](C)(C)C", "C[C@H]1CCC[C@H]2CCCN21",
                             "[#7;-1]", "[CH2][#7]", "S1·e₁", "α-Deprot. (1→2)", ROSE, ROSE_BG, bond_px=31.0)
        base.draw_curly_pair(ctx, 872, 708, cw, ch, "C[C@H]1CCC[C@H]2CC[CH-]N21", "CCCCI",
                             "[#6;-1]", "[CH2][I]", "S1·e₂", "Sₙ2 Alkyl. (1→2)", ROSE, ROSE_BG, bond_px=31.0)
        base.draw_curly_intramol(ctx, 1712, 708, cw, ch, "C[C@H](CCC[C@H]1CCCN1)OS(C)(=O)=O",
                                 "S2", "Cycl. Sₙ2 (1→2)", bond_px=31.0)

        y_tag = 986.0
        base.draw_text(ctx, "① import(LiHMDS) → ② flow()₁ (Δm=Δq=0)", 440.0, y_tag, size=23.0, color=INK, bold=True)
        base.draw_text(ctx, "② flow()₂ (2e⁻) → ③ finish() + n-BuI", 1280.0, y_tag, size=23.0, color=INK, bold=True)
        base.draw_text(ctx, "④ Triple-Gate (JEPA 0.77 · Chemo 0.00)", 2120.0, y_tag, size=23.0, color=INK, bold=True)

        # =====================================================================
        # BOTTOM ROW (y = 1024..1480): TWIN MULTI-TS PES CURVES + 3D TSs (TIGHT!)
        # =====================================================================
        s1 = mts["step1_alkylation"]
        e1a = float(s1["tsa"]["barrier_kcal"])
        e1i = min(e1a - 8.0, max(-10.0, round(float(s1["tsa"]["rel_kcal"][-1]), 1)))
        e1b = round(e1i + max(float(s1["tsb"]["barrier_kcal"]), 5.0), 1)
        base.draw_bold_jacs_pes(
            ctx, 32, 1024, 1236, 456,
            "S1 Multi-TS: Native C–C Alkylation (JEPA 0.77)",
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
            ctx, 1292, 1024, 1236, 456,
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
    print(f"SAVED CLEAN PANEL g v4: {OUT_PDF} ({W*0.75:.0f}x{H*0.75:.0f} pt)")


if __name__ == "__main__":
    main()
