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
ALL12_JSON = ROOT / "outputs/diagnostics/nmi_fig3_monomorine_all12_ts_xtb_solvated_v2_20261214.json"
OUT_DIR = ROOT / "outputs/diagnostics/nmi_fig3_panels_20261207"
OUT_PNG = OUT_DIR / "fig3_panel_g_monomorine_unified12_v12.png"
OUT_PDF = OUT_DIR / "fig3_panel_g_monomorine_unified12_v12.pdf"
PREVIEW = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig3_panel_g_unified12_v12_preview.png")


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

    # Unified single-line header linking 2D mechanism + 3D TS bond distance (spacious 3x4 v11!)
    base.draw_text(ctx, f"{sid} · {title}", x + 20, y + 32, size=33.0, color=accent, bold=True, ha="left")
    base.draw_text(ctx, f"{sid}‡ {blbl} {r_ts:.2f} Å", x + w - 20, y + 32, size=30.0, color=INK, bold=True, ha="right")

    # ---- LEFT HALF (52% W): 2D RDKit Curved-Arrow 2e- Electron-Transfer Mechanism (BIG molecules!) ----
    lw_box = w * 0.52
    cy = y + h * 0.57
    if smi2 is None:
        mw, _mh = stamp_mol_aligned(ctx, smi1, x + lw_box * 0.50, cy, bond_px=30.0, bond_lw=4.0, max_w=lw_box * 0.84, max_h=168.0)
        cx, r_arc = x + lw_box * 0.50, min(mw * 0.25, 58.0)
        base.draw_bezier_barb_arrow(
            ctx,
            np.array([cx - r_arc * 0.85, cy - 20.0]),
            np.array([cx - r_arc * 0.25, cy - 68.0]),
            np.array([cx + r_arc * 0.45, cy - 62.0]),
            np.array([cx + r_arc * 0.80, cy - 16.0]),
            color=ROSE, lw=3.2, hl=11.5, hw=4.2,
        )
        base.draw_bezier_barb_arrow(
            ctx,
            np.array([cx + r_arc * 0.72, cy + 6.0]),
            np.array([cx + r_arc * 0.95, cy + 36.0]),
            np.array([cx + r_arc * 0.55, cy + 48.0]),
            np.array([cx + r_arc * 0.32, cy + 28.0]),
            color=TEAL, lw=2.8, hl=10.0, hw=3.6,
        )
    else:
        xL, xR = x + lw_box * 0.28, x + lw_box * 0.76
        stamp_mol_aligned(ctx, smi1, xL, cy, bond_px=27.0, bond_lw=3.8, max_w=200.0, max_h=156.0)
        if sid == "S6":
            base.draw_text(ctx, "Me–MgBr", xR, cy, size=34.0, color=INK, bold=True, ha="center")
        elif sid == "S9":
            base.draw_text(ctx, "H₂ / Pd", xR, cy, size=34.0, color=INK, bold=True, ha="center")
        else:
            stamp_mol_aligned(ctx, smi2, xR, cy, bond_px=27.0, bond_lw=3.8, max_w=185.0, max_h=156.0)
        base.draw_bezier_barb_arrow(
            ctx,
            np.array([xR - 22.0, cy - 16.0]),
            np.array([0.5 * (xL + xR) + 24.0, cy - 70.0]),
            np.array([0.5 * (xL + xR) - 24.0, cy - 70.0]),
            np.array([xL + 22.0, cy - 16.0]),
            color=ROSE, lw=3.2, hl=11.5, hw=4.2,
        )

    # Subtle small arrow connecting 2D mechanism -> 3D TS right in the middle!
    xm = x + lw_box
    base.draw_straight_arrow(ctx, xm - 10, cy, xm + 14, cy, color=MUTED, lw=2.5, hl=9.0, hw=3.4)

    # ---- RIGHT HALF (48% W): Studio-Lit 3D TS (top) + Real R -> TS‡ -> P Barrier Curve (bottom) ----
    rx0 = x + lw_box + 18
    rw = w - lw_box - 28

    # 3D TS geometry in upper right (larger!)
    if step_rec.get("ts_syms") and step_rec.get("ts_coords"):
        base.draw_glossy_3d_ts(
            ctx, rx0, y + 48, rw, h * 0.41,
            step_rec["ts_syms"], step_rec["ts_coords"],
            step_rec.get("bonds") or [], step_rec.get("pair_0based") or [0, 1],
            "", accent=ROSE,
        )

    # Energy barrier curve R -> TS‡ -> P directly below 3D TS
    px0, px1 = rx0 + 12, rx0 + rw - 10
    py_top = y + h * 0.59
    py_bot = y + h - 46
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
            off = -26 if (yy > py_bot - 32.0) else 28
        elif i == 1:
            off = -26
        else:
            off = -26 if (vals[i] < 0 or yy > py_bot - 32.0) else 28
        base.draw_text(ctx, vstr, xs[i], yy + off, size=29.0, color=cols[i], bold=True)
        base.draw_text(ctx, xlbls[i], xs[i], py_bot + 24, size=28.0, color=INK, bold=True)


def main():
    all12 = json.loads(ALL12_JSON.read_text(encoding="utf-8"))["steps"]
    W, H = 2560, 2370

    for fmt in ("png", "pdf"):
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H) if fmt == "png" else cairo.PDFSurface(str(OUT_PDF), W * 0.75, H * 0.75)
        ctx = cairo.Context(surf)
        if fmt == "pdf":
            ctx.scale(0.75, 0.75)
        ctx.set_source_rgb(1, 1, 1)
        ctx.paint()

        # ---- HEADER (enlarged v11) ----
        base.draw_text(ctx, "g", 22, 38, size=72, color=INK, bold=True, ha="left")
        base.draw_text(ctx, "Monomorine I: Complete 12-Step ReFIT Tree & Paired 2D 2e⁻ / 3D GFN2-xTB TS Verification (S1 → S12)",
                       88, 38, size=40.0, color=INK, bold=True, ha="left")

        ly_leg = 92.0
        base.draw_straight_arrow(ctx, 88, ly_leg, 140, ly_leg, color=ROSE, lw=3.6, hl=13.0, hw=4.8)
        base.draw_text(ctx, "Winning Path (12 Steps · v*=5.61 · 140 exp.)", 156, ly_leg, size=31.0, color=INK, bold=True, ha="left")
        ctx.set_source_rgb(*TEAL)
        ctx.rectangle(982, ly_leg - 10.5, 21.0, 21.0)
        ctx.fill()
        base.draw_text(ctx, "Stock (7, v*=0)", 1016, ly_leg, size=31.0, color=TEAL, bold=True, ha="left")
        ctx.save()
        ctx.set_source_rgb(0.74, 0.44, 0.38)
        ctx.set_line_width(3.2)
        ctx.set_dash([9.0, 5.0])
        ctx.move_to(1352, ly_leg)
        ctx.line_to(1404, ly_leg)
        ctx.stroke()
        ctx.restore()
        base.draw_text(ctx, "Pruned Clash", 1420, ly_leg, size=31.0, color=(0.66, 0.32, 0.25), bold=True, ha="left")
        base.draw_bezier_barb_arrow(ctx, np.array([1722.0, ly_leg + 4.0]), np.array([1742.0, ly_leg - 15.0]),
                                    np.array([1768.0, ly_leg - 15.0]), np.array([1788.0, ly_leg + 2.0]),
                                    color=ROSE, lw=3.2, hl=11.5, hw=4.4, dashed=True)
        base.draw_text(ctx, "Backjump (c=∞)", 1804, ly_leg, size=31.0, color=ROSE, bold=True, ha="left")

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
            ("S1: ReFIT 2e⁻", "c=0.03", "+n-BuLi", ROSE),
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

        # Strict uniform baselines for Row 1, Pruned Band, and Row 2 (BIG molecules & ZERO-OVERLAP fonts v12)!
        xs1 = np.linspace(178, 2382, 7)
        y_r1 = 238.0
        y_lab1 = 316.0
        r1_bots = []
        for i, (smi, lbl, col) in enumerate(mols_r1):
            stamp_mol_aligned(ctx, smi, xs1[i], y_r1, bond_px=31.0, bond_lw=4.2, max_w=246.0, max_h=128.0)
            base.draw_text(ctx, lbl, xs1[i], y_lab1, size=34.0, color=col, bold=True, va="top")
            r1_bots.append(y_lab1 + (lbl.count("\n") + 1) * 38.0 + 6.0)
            if i < len(steps_r1):
                stxt, cstr, stock_co, scol = steps_r1[i]
                mx = 0.5 * (xs1[i] + xs1[i + 1])
                base.draw_straight_arrow(ctx, mx - 34, y_r1, mx + 34, y_r1, color=scol, lw=3.2, hl=12.0, hw=4.2)
                base.draw_text(ctx, stxt, mx, y_r1 - 48, size=29.0, color=scol, bold=True)
                if cstr:
                    base.draw_text(ctx, cstr, mx, y_r1 + 32, size=26.0, color=MUTED, bold=True)
                if stock_co:
                    base.draw_text(ctx, f"■ {stock_co}", mx, y_r1 - 84, size=26.0, color=TEAL, bold=True)

        # Pruned branches strictly aligned to parent grid columns & shared horizontal baseline
        y_pr = 474.0
        y_pr_lab = 538.0
        pruned = [
            (xs1[0], r1_bots[0], 0.5 * (xs1[0] + xs1[1]), 414.0, "C[C@H]1CCC[C@H]2CCC(=O)N21", "✗ b00: Lactam Over-add."),
            (xs1[1], r1_bots[1], xs1[2],                  414.0, "C[C@H]1CCC[C@H]2C=CC(=O)N21", "✗ b01: Redox Clash"),
            (xs1[4], r1_bots[4], xs1[4],                  414.0, "CC(C)(C)OC(=O)N1CCC[C@@H]1CCC=C", "✗ Elimin. Dead-End"),
        ]
        for xp, yp, xc, ye, smi_p, lbl_p in pruned:
            _wp, mhp = stamp_mol_aligned(ctx, smi_p, xc, y_pr, bond_px=24.0, bond_lw=3.1, max_w=220.0, max_h=98.0, muted=True)
            base.draw_tree_elbow_branch(ctx, xp, yp, xc, y_pr - mhp * 0.5 - 8.0, ye,
                                        color=(0.74, 0.44, 0.38), lw=2.5, r=11.0)
            base.draw_text(ctx, lbl_p, xc, y_pr_lab, size=29.5, color=(0.66, 0.32, 0.25), bold=True, va="top")

        base.draw_bezier_barb_arrow(
            ctx,
            np.array([xs1[4] + 108.0, y_pr - 6.0]),
            np.array([xs1[4] + 190.0, y_pr - 38.0]),
            np.array([xs1[4] + 168.0, r1_bots[4] + 10.0]),
            np.array([xs1[4] + 44.0, r1_bots[4] - 2.0]),
            color=ROSE, lw=3.0, hl=12.0, hw=4.2, dashed=True,
        )
        base.draw_text(ctx, "↩ Backjump\n(c=∞)", xs1[4] + 204.0, 444.0, size=28.5, color=ROSE, bold=True, ha="left")

        # Row 2: Bookended strictly to xs1[0] (Target/Stock) and xs1[-1] (Int-6/Int-7) with uniform label baseline
        xs2 = np.linspace(178, 2382, 6)
        xs2_rtl = xs2[::-1]
        y_r2 = 682.0
        y_lab2 = 762.0
        y_s7 = 0.5 * (r1_bots[-1] + (y_r2 - 72.0))
        base.draw_straight_arrow(ctx, xs1[-1], y_s7 - 62, xs2_rtl[0], y_s7 + 62, color=INDIGO, lw=3.2, hl=12.5, hw=4.4)
        base.draw_text(ctx, "S7: Weinreb", xs1[-1] - 34, y_s7 - 20, size=30.0, color=INDIGO, bold=True, ha="right")
        base.draw_text(ctx, "c=0.19 · ■ +MeNHOMe", xs1[-1] - 34, y_s7 + 22, size=25.5, color=TEAL, bold=True, ha="right")

        for i, (smi, lbl, col) in enumerate(mols_r2):
            stamp_mol_aligned(ctx, smi, xs2_rtl[i], y_r2, bond_px=33.0, bond_lw=4.4, max_w=295.0, max_h=142.0)
            base.draw_text(ctx, lbl, xs2_rtl[i], y_lab2, size=35.0, color=col, bold=True, va="top")
            if i < len(steps_r2):
                stxt, cstr, stock_co, scol = steps_r2[i]
                mx = 0.5 * (xs2_rtl[i] + xs2_rtl[i + 1])
                base.draw_straight_arrow(ctx, mx + 46, y_r2, mx - 46, y_r2, color=scol, lw=3.2, hl=12.5, hw=4.4)
                base.draw_text(ctx, stxt, mx, y_r2 - 30, size=31.0, color=scol, bold=True)
                if stock_co:
                    base.draw_text(ctx, f"■ {stock_co}", mx, y_r2 - 68, size=27.0, color=TEAL, bold=True)

        # =====================================================================
        # SECTION 2 (y = 865..2355): SPACIOUS 3x4 GRID (+55% AREA PER STEP -> BIG MOLS & BIG TEXT!)
        # =====================================================================
        base.draw_text(ctx, "Paired 2D Curved-Arrow 2e⁻ Mechanism → 3D Solvated GFN2-xTB/ALPB Transition State & Barrier (ΔE‡, kcal mol⁻¹)",
                       28, 868, size=33.5, color=INK, bold=True, ha="left")

        mech_specs = [
            ("S1",  "Iminium C–C Add.",  "C[C@H]1CCC[N+]2=C(C)CC[C@@H]12", "CCCC[Li]",                 ROSE),
            ("S2",  "Cycl. Sₙ2",         "C[C@H](CCC[C@H]1CCCN1)OS(C)(=O)=O", None,                    INDIGO),
            ("S3",  "–Boc Cleav.",       "CC(C)(C)OC(=[OH+])N1CCCC1",      None,                       TEAL),
            ("S4",  "O-Mesylation",      "C=S(=O)=O",                      "C[C@@H](O)CCC",            TEAL),
            ("S5",  "Ketone Red.",       "CC(=O)CCC",                      "[BH4-]",                   TEAL),
            ("S6",  "MeMgBr Add.",       "CON(C)C(=O)CCC",                 "C[Mg]Br",                  INDIGO),
            ("S7",  "Weinreb Coupl.",    "CCCC(=O)Cl",                     "CONC",                     INDIGO),
            ("S8",  "Ester Hydrol.",     "CCOC(=O)CCC",                    "[OH-]",                    TEAL),
            ("S9",  "C=C Hydrog.",       "CCOC(=O)/C=C/CC",                "[BH4-]",                   TEAL),
            ("S10", "HWE Olefin.",       "CCC=O",                          "CCOC(=O)[CH-]P(=O)(OC)OC", TEAL),
            ("S11", "Enol Hydrol.",      "C[O+]=C/C[C@@H]1CCCN1C=O",       "O",                        TEAL),
            ("S12", "Wittig Homol.",     "CC(=O)N1CCC[C@@H]1C=O",          "CO[CH-][P+](C)(C)C",       TEAL),
        ]

        mw, mh = 824, 348
        for idx, (sid, ttl, s1m, s2m, acc) in enumerate(mech_specs):
            r_idx, c_idx = divmod(idx, 3)
            mx0 = 24 + c_idx * 844
            my0 = 908 + r_idx * 364
            draw_unified_step_module(ctx, mx0, my0, mw, mh, sid, ttl, s1m, s2m, acc, all12[idx])

        if fmt == "png":
            surf.write_to_png(str(OUT_PNG))
        else:
            surf.finish()

    shutil.copy2(OUT_PNG, PREVIEW)
    print(f"SAVED UNIFIED 1-TO-1 12-STEP PANEL g v6: {OUT_PDF} ({W*0.75:.0f}x{H*0.75:.0f} pt)")


if __name__ == "__main__":
    main()
