#!/usr/bin/env python3
"""Pure-Vector UNIFIED 1-to-1 (2D 2e- + 3D TS + PES) 12-Step Monomorine I Panel g (v6) for Figure 3 v37!

Directly unites each step's 2D curved-arrow 2e- electron transfer with its exact 3D GFN2-xTB
transition-state geometry & R -> TS‡ -> P energy barrier curve inside ONE cohesive module:
  - Top Band:    Complete 12-Step ReFIT AND-OR Search Tree (S1..S12) + 3 clean pruned/Backjump branches
  - Bottom Band: 4 x 3 Grid of ALL 12 UNIFIED STEP MODULES (S1..S12), each 616 x 304 px:
                   * Left half:  Exact 2D RDKit Curved-Arrow 2e- Mechanism
                   * Right half: Studio-Lit 3D GFN2-xTB TS Geometry + Real R -> TS‡ -> P Barrier Curve!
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

ROOT = Path("/aaa/fionafyang/buddy1/whaleywang/MechET")
ALL12_JSON = ROOT / "outputs/diagnostics/nmi_fig3_monomorine_all12_ts_xtb_20261211.json"
OUT_DIR = ROOT / "outputs/diagnostics/nmi_fig3_panels_20261207"
OUT_PNG = OUT_DIR / "fig3_panel_g_monomorine_unified12_v7.png"
OUT_PDF = OUT_DIR / "fig3_panel_g_monomorine_unified12_v7.pdf"
PREVIEW = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig3_panel_g_unified12_v7_preview.png")


def stamp_mol_aligned(
    ctx: cairo.Context, smiles: str, cx: float, cy: float,
    bond_px: float = 25.5, bond_lw: float = 3.5,
    max_w: float = 255.0, max_h: float = 104.0, muted: bool = False,
):
    """Stamp an RDKit ChemDraw-style molecule strictly bounded to (max_w, max_h) for crisp grid alignment."""
    surf, _buf, w, h = base.render_mol_surface(smiles, bond_px=bond_px, bond_lw=bond_lw, muted=muted)
    sc = min(1.0, max_w / max(1.0, float(w)), max_h / max(1.0, float(h)))
    ctx.save()
    ctx.translate(cx - w * sc * 0.5, cy - h * sc * 0.5)
    ctx.scale(sc, sc)
    ctx.set_source_surface(surf, 0.0, 0.0)
    ctx.paint()
    ctx.restore()
    return w * sc, h * sc

INK     = (0.07, 0.09, 0.13)
MUTED   = (0.35, 0.40, 0.47)
TEAL    = (0.08, 0.35, 0.42)
INDIGO  = (0.29, 0.39, 0.63)
ROSE    = (0.74, 0.27, 0.29)
SLATE   = (0.28, 0.33, 0.40)


def draw_unified_step_module(
    ctx: cairo.Context, x: float, y: float, w: float, h: float,
    sid: str, title: str, smi1: str, smi2: str | None, accent, step_rec: dict,
):
    """Draw ONE unified 1-to-1 step module: Left = 2D 2e- Curved-Arrow | Right = 3D TS + PES Curve."""
    # Whisper-soft open-editorial surface tint gently pairing 2D + 3D without heavy boxes
    base.draw_panel_box(ctx, x, y, w, h, r=14.0, fc=(0.985, 0.990, 0.994), ec=(0.88, 0.91, 0.94), lw=1.2)

    eb = float(step_rec.get("barrier_kcal") or 0.0)
    er = float(step_rec.get("delta_e_rxn_kcal") or 0.0)
    r_ts = float(step_rec.get("ts_r_ang") or 2.0)
    blbl = str(step_rec.get("bond_label") or "A···B")

    # Unified single-line header linking 2D mechanism + 3D TS bond distance
    base.draw_text(ctx, f"{sid} · {title}", x + 16, y + 22, size=20.0, color=accent, bold=True, ha="left")
    base.draw_text(ctx, f"{sid}‡ {blbl} {r_ts:.2f} Å", x + w - 16, y + 22, size=18.5, color=INK, bold=True, ha="right")

    # ---- LEFT HALF (50% W): 2D RDKit Curved-Arrow 2e- Electron-Transfer Mechanism ----
    lw_box = w * 0.50
    cy = y + h * 0.56
    if smi2 is None:
        mw, _mh = base.stamp_mol(ctx, smi1, x + lw_box * 0.50, cy, bond_px=20.0, bond_lw=2.9)
        cx, r_arc = x + lw_box * 0.50, min(mw * 0.25, 44.0)
        base.draw_bezier_barb_arrow(
            ctx,
            np.array([cx - r_arc * 0.85, cy - 15.0]),
            np.array([cx - r_arc * 0.25, cy - 52.0]),
            np.array([cx + r_arc * 0.45, cy - 48.0]),
            np.array([cx + r_arc * 0.80, cy - 12.0]),
            color=ROSE, lw=2.6, hl=9.5, hw=3.5,
        )
        base.draw_bezier_barb_arrow(
            ctx,
            np.array([cx + r_arc * 0.72, cy + 4.0]),
            np.array([cx + r_arc * 0.95, cy + 28.0]),
            np.array([cx + r_arc * 0.55, cy + 36.0]),
            np.array([cx + r_arc * 0.32, cy + 22.0]),
            color=TEAL, lw=2.3, hl=8.5, hw=3.0,
        )
    else:
        xL, xR = x + lw_box * 0.31, x + lw_box * 0.72
        base.stamp_mol(ctx, smi1, xL, cy, bond_px=18.5, bond_lw=2.7)
        base.stamp_mol(ctx, smi2, xR, cy, bond_px=18.5, bond_lw=2.7)
        base.draw_bezier_barb_arrow(
            ctx,
            np.array([xL + 20.0, cy - 10.0]),
            np.array([0.5 * (xL + xR) - 16.0, cy - 48.0]),
            np.array([0.5 * (xL + xR) + 16.0, cy - 48.0]),
            np.array([xR - 16.0, cy - 10.0]),
            color=ROSE, lw=2.6, hl=9.5, hw=3.5,
        )
        base.draw_bezier_barb_arrow(
            ctx,
            np.array([xR - 4.0, cy + 4.0]),
            np.array([xR + 20.0, cy + 24.0]),
            np.array([xR + 34.0, cy + 14.0]),
            np.array([xR + 26.0, cy - 2.0]),
            color=TEAL, lw=2.2, hl=8.5, hw=3.0,
        )

    # Subtle small arrow connecting 2D mechanism -> 3D TS right in the middle!
    xm = x + lw_box
    base.draw_straight_arrow(ctx, xm - 8, cy, xm + 10, cy, color=MUTED, lw=2.0, hl=7.5, hw=2.8)

    # ---- RIGHT HALF (50% W): Studio-Lit 3D TS (top) + Real R -> TS‡ -> P Barrier Curve (bottom) ----
    rx0 = x + lw_box + 14
    rw = w - lw_box - 22

    # 3D TS geometry in upper right
    if step_rec.get("ts_syms") and step_rec.get("ts_coords"):
        base.draw_glossy_3d_ts(
            ctx, rx0, y + 36, rw, h * 0.43,
            step_rec["ts_syms"], step_rec["ts_coords"],
            step_rec.get("bonds") or [], step_rec.get("pair_0based") or [0, 1],
            "", accent=ROSE,
        )

    # Energy barrier curve R -> TS‡ -> P directly below 3D TS
    px0, px1 = rx0 + 10, rx0 + rw - 8
    py_top = y + h * 0.58
    py_bot = y + h - 30
    vals = [0.0, eb, er]
    vmin = min(vals) - max(8.0, abs(min(vals)) * 0.25)
    vmax = max(vals) + max(15.0, abs(max(vals)) * 0.30)
    if vmax - vmin < 20.0:
        vmax = vmin + 20.0

    def my(v: float) -> float:
        return py_bot - ((v - vmin) / (vmax - vmin)) * (py_bot - py_top)

    xs = [px0 + (px1 - px0) * f for f in (0.16, 0.50, 0.84)]
    bw = (px1 - px0) * 0.14
    cols = [INK, ROSE, TEAL]
    xlbls = ["R", f"{sid}‡", "P"]

    ctx.set_source_rgb(0.25, 0.30, 0.36)
    ctx.set_line_width(1.6)
    ctx.move_to(px0 - 2, py_bot)
    ctx.line_to(px1 + 2, py_bot)
    ctx.stroke()

    ctx.set_source_rgba(0.08, 0.35, 0.42, 0.08)
    ctx.move_to(xs[0] - bw, my(0.0))
    for i in range(3):
        ctx.line_to(xs[i] - bw, my(vals[i]))
        ctx.line_to(xs[i] + bw, my(vals[i]))
    ctx.line_to(xs[-1] + bw, my(0.0))
    ctx.close_path()
    ctx.fill()

    ctx.save()
    ctx.set_source_rgb(0.35, 0.40, 0.46)
    ctx.set_line_width(1.8)
    ctx.set_dash([5.0, 3.5])
    for i in range(2):
        ctx.move_to(xs[i] + bw, my(vals[i]))
        ctx.line_to(xs[i + 1] - bw, my(vals[i + 1]))
        ctx.stroke()
    ctx.restore()

    for i in range(3):
        yy = my(vals[i])
        ctx.set_source_rgb(*cols[i])
        ctx.set_line_width(5.5)
        ctx.set_line_cap(cairo.LINE_CAP_BUTT)
        ctx.move_to(xs[i] - bw, yy)
        ctx.line_to(xs[i] + bw, yy)
        ctx.stroke()
        vstr = f"{vals[i]:+.1f}" if i > 0 else "0.0"
        if i == 0:
            off = -16 if (yy > py_bot - 22.0) else 17
        elif i == 1:
            off = -16
        else:
            off = -16 if (vals[i] < 0 or yy > py_bot - 22.0) else 17
        base.draw_text(ctx, vstr, xs[i], yy + off, size=16.5, color=cols[i], bold=True)
        base.draw_text(ctx, xlbls[i], xs[i], py_bot + 15, size=16.0, color=INK, bold=True)


def main():
    all12 = json.loads(ALL12_JSON.read_text(encoding="utf-8"))["steps"]
    W, H = 2560, 1700

    for fmt in ("png", "pdf"):
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H) if fmt == "png" else cairo.PDFSurface(str(OUT_PDF), W * 0.75, H * 0.75)
        ctx = cairo.Context(surf)
        if fmt == "pdf":
            ctx.scale(0.75, 0.75)
        ctx.set_source_rgb(1, 1, 1)
        ctx.paint()

        # ---- HEADER ----
        base.draw_text(ctx, "g", 22, 34, size=60, color=INK, bold=True, ha="left")
        base.draw_text(ctx, "Monomorine I: Complete 12-Step ReFIT Tree & Paired 2D 2e⁻ / 3D GFN2-xTB TS Verification (S1 → S12)",
                       84, 34, size=34.5, color=INK, bold=True, ha="left")

        ly_leg = 78.0
        base.draw_straight_arrow(ctx, 86, ly_leg, 130, ly_leg, color=ROSE, lw=3.0, hl=11.0, hw=4.0)
        base.draw_text(ctx, "Winning Path (12 Steps · v*=5.61 · 140 exp.)", 142, ly_leg, size=22.0, color=INK, bold=True, ha="left")
        ctx.set_source_rgb(*TEAL)
        ctx.rectangle(744, ly_leg - 7.5, 15.0, 15.0)
        ctx.fill()
        base.draw_text(ctx, "Stock (7, v*=0)", 770, ly_leg, size=22.0, color=TEAL, bold=True, ha="left")
        ctx.save()
        ctx.set_source_rgb(0.74, 0.44, 0.38)
        ctx.set_line_width(2.4)
        ctx.set_dash([7.0, 4.0])
        ctx.move_to(1018, ly_leg)
        ctx.line_to(1062, ly_leg)
        ctx.stroke()
        ctx.restore()
        base.draw_text(ctx, "Pruned Clash", 1074, ly_leg, size=22.0, color=(0.66, 0.32, 0.25), bold=True, ha="left")
        base.draw_bezier_barb_arrow(ctx, np.array([1294.0, ly_leg + 4.0]), np.array([1310.0, ly_leg - 12.0]),
                                    np.array([1332.0, ly_leg - 12.0]), np.array([1348.0, ly_leg + 2.0]),
                                    color=ROSE, lw=2.4, hl=9.5, hw=3.5, dashed=True)
        base.draw_text(ctx, "Backjump (c=∞)", 1362, ly_leg, size=22.0, color=ROSE, bold=True, ha="left")

        # =====================================================================
        # SECTION 1 (y = 105..676): ARCHITECTURALLY ALIGNED 12-STEP ReFIT TREE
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
            ("S1: ReFIT 2e⁻", "c=0.03", "+n-BuI", ROSE),
            ("S2: Cycl. Sₙ2", "c=2.62", None, INDIGO),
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

        # Strict uniform baselines for Row 1, Pruned Band, and Row 2!
        xs1 = np.linspace(170, 2390, 7)
        y_r1 = 186.0
        y_lab1 = 250.0
        r1_bots = []
        for i, (smi, lbl, col) in enumerate(mols_r1):
            stamp_mol_aligned(ctx, smi, xs1[i], y_r1, bond_px=25.0, bond_lw=3.5, max_w=240.0, max_h=102.0)
            base.draw_text(ctx, lbl, xs1[i], y_lab1, size=24.0, color=col, bold=True, va="top")
            r1_bots.append(y_lab1 + (lbl.count("\n") + 1) * 28.0 + 4.0)
            if i < len(steps_r1):
                stxt, cstr, stock_co, scol = steps_r1[i]
                mx = 0.5 * (xs1[i] + xs1[i + 1])
                base.draw_straight_arrow(ctx, mx - 38, y_r1, mx + 38, y_r1, color=scol, lw=2.7, hl=11.0, hw=3.8)
                base.draw_text(ctx, stxt, mx, y_r1 - 24, size=22.0, color=scol, bold=True)
                if cstr:
                    base.draw_text(ctx, cstr, mx, y_r1 + 22, size=18.8, color=MUTED, bold=True)
                if stock_co:
                    base.draw_text(ctx, f"■ {stock_co}", mx, y_r1 - 52, size=18.8, color=TEAL, bold=True)

        # Pruned branches strictly aligned to parent grid columns & shared horizontal baseline
        y_pr = 374.0
        y_pr_lab = 422.0
        pruned = [
            (xs1[0], r1_bots[0], 0.5 * (xs1[0] + xs1[1]), 324.0, "C[C@H]1CCC[C@H]2CCC(=O)N21", "✗ b00: Lactam Over-add."),
            (xs1[1], r1_bots[1], xs1[2],                  324.0, "C[C@H]1CCC[C@H]2C=CC(=O)N21", "✗ b01: Redox Clash"),
            (xs1[4], r1_bots[4], xs1[4],                  324.0, "CC(C)(C)OC(=O)N1CCC[C@@H]1CCC=C", "✗ Elimin. Dead-End"),
        ]
        for xp, yp, xc, ye, smi_p, lbl_p in pruned:
            _wp, mhp = stamp_mol_aligned(ctx, smi_p, xc, y_pr, bond_px=18.5, bond_lw=2.4, max_w=175.0, max_h=72.0, muted=True)
            base.draw_tree_elbow_branch(ctx, xp, yp, xc, y_pr - mhp * 0.5 - 6.0, ye,
                                        color=(0.74, 0.44, 0.38), lw=2.0, r=10.0)
            base.draw_text(ctx, lbl_p, xc, y_pr_lab, size=21.5, color=(0.66, 0.32, 0.25), bold=True, va="top")

        base.draw_bezier_barb_arrow(
            ctx,
            np.array([xs1[4] + 92.0, y_pr - 4.0]),
            np.array([xs1[4] + 184.0, y_pr - 32.0]),
            np.array([xs1[4] + 162.0, r1_bots[4] + 10.0]),
            np.array([xs1[4] + 40.0, r1_bots[4] - 2.0]),
            color=ROSE, lw=2.5, hl=11.0, hw=3.8, dashed=True,
        )
        base.draw_text(ctx, "↩ Backjump (c=∞)", xs1[4] + 196.0, 356.0, size=21.5, color=ROSE, bold=True, ha="left")

        # Row 2: Bookended strictly to xs1[0] (Target/Stock) and xs1[-1] (Int-6/Int-7) with uniform label baseline
        xs2 = np.linspace(170, 2390, 6)
        xs2_rtl = xs2[::-1]
        y_r2 = 540.0
        y_lab2 = 604.0
        y_s7 = 0.5 * (r1_bots[-1] + (y_r2 - 58.0))
        base.draw_straight_arrow(ctx, xs1[-1], y_s7 - 52, xs2_rtl[0], y_s7 + 52, color=INDIGO, lw=2.7, hl=11.0, hw=3.8)
        base.draw_text(ctx, "S7: Weinreb", xs1[-1] - 118, y_s7 - 16, size=22.0, color=INDIGO, bold=True)
        base.draw_text(ctx, "c=0.19 · ■ +MeNHOMe", xs1[-1] - 118, y_s7 + 16, size=18.5, color=TEAL, bold=True)

        for i, (smi, lbl, col) in enumerate(mols_r2):
            stamp_mol_aligned(ctx, smi, xs2_rtl[i], y_r2, bond_px=25.0, bond_lw=3.5, max_w=245.0, max_h=102.0)
            base.draw_text(ctx, lbl, xs2_rtl[i], y_lab2, size=24.0, color=col, bold=True, va="top")
            if i < len(steps_r2):
                stxt, cstr, stock_co, scol = steps_r2[i]
                mx = 0.5 * (xs2_rtl[i] + xs2_rtl[i + 1])
                base.draw_straight_arrow(ctx, mx + 46, y_r2, mx - 46, y_r2, color=scol, lw=2.7, hl=11.0, hw=3.8)
                base.draw_text(ctx, stxt, mx, y_r2 - 24, size=22.0, color=scol, bold=True)
                if stock_co:
                    base.draw_text(ctx, f"■ {stock_co}", mx, y_r2 - 52, size=18.8, color=TEAL, bold=True)

        # =====================================================================
        # SECTION 2 (y = 702..1680): UNIFIED 1-TO-1 4x3 GRID (ALL 12 STEPS: 2D 2e- -> 3D TS + PES!)
        # =====================================================================
        base.draw_text(ctx, "Paired 2D Curved-Arrow 2e⁻ Mechanism → 3D GFN2-xTB Transition State & Barrier (ΔE‡, kcal mol⁻¹) for All 12 Steps",
                       28, 700, size=25.5, color=INK, bold=True, ha="left")

        mech_specs = [
            ("S1",  "Sₙ2 C–C Alkyl.",    "C[C@H]1CCC[C@H]2CC[CH-]N21", "CCCCI",                     ROSE),
            ("S2",  "Cycl. Sₙ2",         "C[C@H](CCC[C@H]1CCCN1)OS(C)(=O)=O", None,                INDIGO),
            ("S3",  "–Boc Cleav.",       "CC(C)(C)OC(=O)N1CCCC1",      None,                       TEAL),
            ("S4",  "O-Mesylation",      "C[C@@H](O)CCC",              "CS(=O)(=O)Cl",             TEAL),
            ("S5",  "Ketone Red.",       "CC(=O)CCC",                  "[BH4-]",                   TEAL),
            ("S6",  "MeMgBr Add.",       "CON(C)C(=O)CCC",             "C[Mg]Br",                  INDIGO),
            ("S7",  "Weinreb Coupl.",    "CCCC(=O)O",                  "CONC",                     INDIGO),
            ("S8",  "Ester Hydrol.",     "CCOC(=O)CCC",                "[OH-]",                    TEAL),
            ("S9",  "C=C Hydrog.",       "CCOC(=O)/C=C/CC",            "[H][H]",                   TEAL),
            ("S10", "HWE Olefin.",       "CCC=O",                      "CCOC(=O)[CH-]P(=O)(OC)OC", TEAL),
            ("S11", "Enol Hydrol.",      "CO/C=C/C1CCCN1",             "O",                        TEAL),
            ("S12", "Wittig Homol.",     "CC(=O)N1CCC[C@@H]1C=O",      "CO[CH-][P+](C)(C)C",       TEAL),
        ]

        mw, mh = 616, 304
        for idx, (sid, ttl, s1m, s2m, acc) in enumerate(mech_specs):
            r_idx, c_idx = divmod(idx, 4)
            mx0 = 24 + c_idx * 632
            my0 = 730 + r_idx * 318
            draw_unified_step_module(ctx, mx0, my0, mw, mh, sid, ttl, s1m, s2m, acc, all12[idx])

        if fmt == "png":
            surf.write_to_png(str(OUT_PNG))
        else:
            surf.finish()

    shutil.copy2(OUT_PNG, PREVIEW)
    print(f"SAVED UNIFIED 1-TO-1 12-STEP PANEL g v6: {OUT_PDF} ({W*0.75:.0f}x{H*0.75:.0f} pt)")


if __name__ == "__main__":
    main()
