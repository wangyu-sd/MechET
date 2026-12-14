#!/usr/bin/env python3
"""Render Figure 3 v18 — Integrated Panel a + 7 Distinct Non-Bar/Non-Line Nature Visual Grammars + Large Fonts.

Upgrades over v17:
  - Panel a v2: 4-step mechanistic execution text woven directly under S1.e1 / S1.e2 / S2 mechanisms
    (eliminating the standalone 190px text banner and freeing vertical height for +30% larger fonts!)
  - ZERO bar charts and 7 COMPLETELY DISTINCT visual grammars across b-h:
      b: Nested Concentric Donut / Proportional Area Rings (6,553 complete vs 604 2e- primitives)
      c: 7 x 12 Continuous Horizon Survival Tile Heatmap (H = 1..12 across 7 models)
      d: Shaded Filled 2D KDE Density Topography (contourf translucent layers + 300 individual dots)
      e: Alluvial / Sankey 4-Tier Physical Verifiability Flow Ribbons (smooth Bezier flows)
      f: 4-Family Quantum Polarity Ridgelines + ALL 142 Swarm Dots (clean, large fonts, no cramped inset)
      g: Continuous 18-Point GFN2-xTB PES Ribbon + WBO-Sized Bubble Scatter
      h: Stratified Industrial PMI Raincloud (Half-Violin + Jitter Cloud + IQR by route depth)
  - Refined, luminous, colorblind-safe Nature palette (NO red-green clash!):
    Mineral Teal (#165B6D) x Soft Indigo (#4E67A3) x Dusty Coral-Rose (#C46D6E) x Cool Slate (#52606D)
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import PathPatch, Wedge
from matplotlib.path import Path as MplPath
import numpy as np
from PIL import Image
from pypdf import PageObject, PdfReader, PdfWriter, Transformation
from scipy.stats import gaussian_kde

OUT_DIR = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig3_panels_20261207")
PANEL_A_PDF = OUT_DIR / "fig3_panel_a_monomorine_refit_tree_v2.pdf"
PANEL_A_PNG = OUT_DIR / "fig3_panel_a_monomorine_refit_tree_v2.png"

OP_BASIS_JSON = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/issue79/nmi_operator_basis_train_20261002.json")
MULTIDIM_JSON = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig2_multidim_and_taxonomy_20261206.json")
FUKUI_JSON    = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig3_eflow_fukui_qm_20261207.json")
TS_JSON       = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig3_ts_pes_xtb_20261207.json")
PMI_JSON      = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig3_industrial_pmi_patents_20261207.json")

OUT_PDF = OUT_DIR / "fig3_nmi_monomorine_v18.pdf"
OUT_PNG = OUT_DIR / "fig3_nmi_monomorine_v18.png"
TMP_BG_PDF = OUT_DIR / "_tmp_fig3_v18_bg.pdf"
TMP_BG_PNG = OUT_DIR / "_tmp_fig3_v18_bg.png"
PREVIEW = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig3_nmi_monomorine_v18_preview.png")

# Luminous, colorblind-safe Nature Editorial Palette (NO red-green!)
TEAL     = "#165B6D"   # Primary Mineral Teal
TEAL_L   = "#DCEEF2"
INDIGO   = "#4E67A3"   # Secondary Soft Indigo
INDIGO_L = "#E6ECF7"
ROSE     = "#C46D6E"   # Warm Dusty Coral-Rose
ROSE_L   = "#F9EBEB"
SLATE    = "#52606D"   # Cool Slate
SLATE_L  = "#CBD5E1"
INK      = "#14181F"

CMAP_TEAL = LinearSegmentedColormap.from_list(
    "nature_mineral_teal", ["#F8FAFC", "#D8ECF0", "#6AA8B8", "#165B6D", "#0B3540"], N=256
)
CMAP_WBO = LinearSegmentedColormap.from_list(
    "nature_wbo_mineral", ["#F4E4E4", "#A4B6D9", "#4E67A3", "#165B6D"], N=256
)

# LARGE, PRINT-LEGIBLE TYPOGRAPHY (+30% over v17!)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 11.2,
    "axes.titlesize": 13.8,
    "axes.labelsize": 11.6,
    "xtick.labelsize": 10.2,
    "ytick.labelsize": 10.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 1.0,
    "legend.frameon": False,
    "savefig.facecolor": "white",
})


def panel_title(ax, letter: str, title: str, x_off: float = -0.04):
    ax.text(x_off, 1.055, letter, transform=ax.transAxes, fontsize=19.5,
            fontweight="bold", va="bottom", ha="right", color=INK)
    ax.set_title(title, loc="left", pad=13, fontsize=13.6, fontweight="bold", color=INK)


def draw_sankey_ribbon(ax, x0, x1, y0_bot, y0_top, y1_bot, y1_top, color, alpha=0.72, zorder=2):
    xm = 0.5 * (x0 + x1)
    verts = [
        (x0, y0_bot),
        (xm, y0_bot), (xm, y1_bot), (x1, y1_bot),
        (x1, y1_top),
        (xm, y1_top), (xm, y0_top), (x0, y0_top),
        (x0, y0_bot),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]
    ax.add_patch(PathPatch(MplPath(verts, codes), facecolor=color, edgecolor="none", alpha=alpha, zorder=zorder))


def render_bottom_7distinct_panels(target_width_in: float):
    op_basis = json.loads(OP_BASIS_JSON.read_text())
    multidim = json.loads(MULTIDIM_JSON.read_text())["multidim_synthesis_metrics"]
    fukui = json.loads(FUKUI_JSON.read_text())
    ts_data = json.loads(TS_JSON.read_text())
    pmi_data = json.loads(PMI_JSON.read_text())
    rng = np.random.default_rng(42)

    # Taller bottom grid so every single panel is spacious with BIG print-ready typography!
    fig = plt.figure(figsize=(target_width_in, target_width_in * 0.58), dpi=300, facecolor="white")
    outer = GridSpec(
        2, 12, figure=fig,
        left=0.055, right=0.985, top=0.94, bottom=0.065,
        wspace=0.88, hspace=0.42,
    )

    # =========================================================================
    # ROW 1: Panels b (Nested Donut), c (7x12 Horizon Heatmap), d (Shaded 2D KDE)
    # =========================================================================

    # --- Panel b (cols 0..4): Nested Concentric Donut Rings (Action-Basis Compression) ---
    ax_b = fig.add_subplot(outer[0, 0:4])
    pb = op_basis["primitive_reaction_frequency_bins"]
    cb = op_basis["composition_reaction_frequency_bins"]
    p_tot = float(op_basis["unique_local_primitives"])            # 604
    c_tot = float(op_basis["unique_complete_move_compositions"])  # 6553

    # Outer ring: Complete Mechanisms (6,553) | Inner ring: Local 2e- Primitives (604)
    ring_cols = [TEAL, INDIGO, "#D99A9B", ROSE]
    ring_lbls = ["Dense (≥10×)", "Mid (5–9×)", "Rare (2–4×)", "Single (1×)"]
    keys = ["ten_or_more", "five_to_nine", "two_to_four", "one"]
    c_vals = [cb[k] / c_tot for k in keys]
    p_vals = [pb[k] / p_tot for k in keys]

    def draw_ring(ax, vals, r_out, r_in, cols):
        ang = 90.0
        for v, col in zip(vals, cols):
            da = v * 360.0
            w = Wedge((0, 0), r_out, ang - da, ang, width=r_out - r_in,
                      facecolor=col, edgecolor="white", lw=2.0, alpha=0.90)
            ax.add_patch(w)
            ang -= da

    draw_ring(ax_b, c_vals, 1.00, 0.72, ring_cols)
    draw_ring(ax_b, p_vals, 0.64, 0.38, ring_cols)

    # Center bold compression stat
    ax_b.text(0, 0.09, "10.8×", ha="center", va="center", fontsize=22.0, fontweight="bold", color=TEAL)
    ax_b.text(0, -0.14, "Basis\nCompress.", ha="center", va="center", fontsize=10.0, fontweight="bold", color=SLATE)

    # Crisp direct ring annotations (large legible text!)
    ax_b.annotate("Outer: 6,553 Full Mech.\n69% Sparse Tail (≤4×)", xy=(-0.78, 0.56), xytext=(-1.48, 0.88),
                  fontsize=9.8, fontweight="bold", color=ROSE, ha="left",
                  arrowprops=dict(arrowstyle="-|>", color=ROSE, lw=1.4))
    ax_b.annotate("Inner: 604 Local $2\\mathrm{e}^-$\n72% Dense (≥10×)", xy=(0.48, -0.22), xytext=(0.88, -0.82),
                  fontsize=9.8, fontweight="bold", color=TEAL, ha="center",
                  arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.4))
    ax_b.text(0.86, 0.88, "257k FlowER\n1.04M Steps", ha="center", va="top",
              fontsize=9.6, fontweight="bold", color=SLATE)

    # Clean bottom swatch legend
    for idx, (col, lbl) in enumerate(zip(ring_cols, ring_lbls)):
        lx = -1.35 + idx * 0.76
        ax_b.scatter([lx], [-1.18], s=70, marker="s", color=col)
        ax_b.text(lx + 0.09, -1.18, lbl, va="center", ha="left", fontsize=8.8, fontweight="bold", color=INK)

    ax_b.set_xlim(-1.52, 1.52)
    ax_b.set_ylim(-1.32, 1.12)
    ax_b.set_aspect("equal")
    ax_b.axis("off")
    panel_title(ax_b, "b", "Action-Basis Compression (Nested Rings)", x_off=0.02)

    # --- Panel c (cols 4..8): 7 x 12 Continuous Horizon Survival Tile Heatmap ---
    ax_c = fig.add_subplot(outer[0, 4:8])
    H_axis = np.arange(1, 13)
    hm_models = [
        ("Retro-E (drugs)",   "Retro-E-Plan__drugs"),
        ("Retro-E (expert)",  "Retro-E-Plan__expert"),
        ("w/o E-Guid (dr.)",  "Retro-E-Plan (w/o E-Critic & Prob.)__drugs"),
        ("w/o E-Guid (ex.)",  "Retro-E-Plan (w/o E-Critic & Prob.)__expert"),
        ("MiniMax-M4",        "MiniMax-M4__drugs"),
        ("Qwen3.5-397B",      "Qwen3.5-397B__drugs"),
        ("GLM-5.4",           "GLM-5.4__drugs"),
    ]
    mat_c = np.zeros((len(hm_models), len(H_axis)))
    for i, (_, key) in enumerate(hm_models):
        arr = np.array(multidim[key]["dist_n_rxns"], dtype=float)
        s2 = float(multidim[key]["solv_2_pct"])
        for j, h in enumerate(H_axis):
            mat_c[i, j] = s2 * float(np.mean(arr >= h))

    ax_c.imshow(mat_c, cmap=CMAP_TEAL, vmin=0, vmax=60, aspect="auto")
    for i in range(mat_c.shape[0]):
        for j in range(mat_c.shape[1]):
            v = mat_c[i, j]
            if v >= 1.0:
                col_t = "white" if v >= 28 else INK
                ax_c.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8.6, fontweight="bold", color=col_t)
            elif j in (4, 7, 10) and i >= 4:
                ax_c.text(j, i, "0", ha="center", va="center", fontsize=8.2, color=ROSE, alpha=0.8)

    ax_c.set_xticks(np.arange(len(H_axis)))
    ax_c.set_xticklabels([str(h) for h in H_axis], fontsize=9.8, fontweight="bold")
    ax_c.set_yticks(np.arange(len(hm_models)))
    ax_c.set_yticklabels([m[0] for m in hm_models], fontsize=9.6, fontweight="bold")
    ax_c.set_xticks(np.arange(-0.5, len(H_axis), 1), minor=True)
    ax_c.set_yticks(np.arange(-0.5, len(hm_models), 1), minor=True)
    ax_c.grid(which="minor", color="white", linestyle="-", linewidth=1.4)
    ax_c.tick_params(which="minor", bottom=False, left=False)
    for sp in ax_c.spines.values():
        sp.set_visible(False)
    ax_c.set_xlabel("Completed Synthesis Depth $H$ (Solv-2 Reach %)")
    panel_title(ax_c, "c", "Multi-Step Horizon Survival Matrix (H = 1..12)")

    # --- Panel d (cols 8..12): Shaded Filled 2D KDE Density Topography (contourf!) ---
    ax_d = fig.add_subplot(outer[0, 8:12])
    ae_rd = np.array(multidim["Retro-E-Plan__drugs"]["dist_ae_pct"], dtype=float)
    id_rd = np.array(multidim["Retro-E-Plan__drugs"]["dist_ideality_pct"], dtype=float)
    ae_re = np.array(multidim["Retro-E-Plan__expert"]["dist_ae_pct"], dtype=float)
    id_re = np.array(multidim["Retro-E-Plan__expert"]["dist_ideality_pct"], dtype=float)
    ae_wd = np.array(multidim["Retro-E-Plan (w/o E-Critic & Prob.)__drugs"]["dist_ae_pct"], dtype=float)
    id_wd = np.array(multidim["Retro-E-Plan (w/o E-Critic & Prob.)__drugs"]["dist_ideality_pct"], dtype=float)

    gx, gy = np.meshgrid(np.linspace(15, 104, 110), np.linspace(15, 106, 110))
    pts_g = np.vstack([gx.ravel(), gy.ravel()])

    for ae_v, id_v, col, lbl, mk in [
        (ae_wd, id_wd, ROSE,   "w/o E-Guid. (n=100)", "^"),
        (ae_re, id_re, INDIGO, "Retro-E expert (n=100)", "s"),
        (ae_rd, id_rd, TEAL,   "Retro-E drugs (n=100)", "o"),
    ]:
        id_j = np.clip(id_v + rng.normal(0, 0.9, size=len(id_v)), 16, 102)
        zz = gaussian_kde(np.vstack([ae_v, id_j]))(pts_g).reshape(gx.shape)
        lv = np.percentile(zz, [62, 78, 90])
        # SOFT LAYERED TRANSLUCENT SHADED FILL (contourf!) + crisp contour rims!
        ax_d.contourf(gx, gy, zz, levels=[lv[0], lv[1], lv[2], np.max(zz) * 1.05],
                      colors=[col], alpha=[0.11, 0.22, 0.36], zorder=2)
        ax_d.contour(gx, gy, zz, levels=lv, colors=[col], linewidths=[0.8, 1.1, 1.5], alpha=0.85, zorder=3)
        ax_d.scatter(ae_v, id_j, s=16, marker=mk, color=col, alpha=0.40, edgecolors="none", zorder=4, label=lbl)
        ax_d.scatter([np.median(ae_v)], [np.median(id_v)], s=130, marker="*", color=col, edgecolor="white", lw=1.0, zorder=6)

    ax_d.text(0.03, 0.04,
              "E-Guidance Gains:\n"
              "Expert Solv-2: 20→33% (+65%)\n"
              "Drugs Solv-2:  43→56% (+30%)\n"
              "Convergent:    74→85%",
              transform=ax_d.transAxes, ha="left", va="bottom",
              fontsize=9.0, fontweight="bold", color=INK,
              bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor=SLATE_L, alpha=0.92))

    ax_d.set_xlim(18, 103)
    ax_d.set_ylim(18, 105)
    ax_d.set_xlabel("Route Atom Economy (%)")
    ax_d.set_ylabel("Baran Synthesis Ideality (%)")
    ax_d.grid(True, ls=":", alpha=0.32)
    ax_d.legend(loc="lower right", fontsize=8.6)
    panel_title(ax_d, "d", "Shaded 2D Synthesis Quality KDE (n = 300)")

    # =========================================================================
    # ROW 2: e (Alluvial Sankey), f (Swarm Ridgeline), g (PES + WBO Bubbles), h (Raincloud)
    # =========================================================================

    # --- Panel e (cols 0..3): Alluvial / Sankey 4-Tier Physical Verifiability Flow ---
    ax_e = fig.add_subplot(outer[1, 0:3])
    xs_s = [0.0, 1.0, 2.0, 3.0]
    tiers_s = ["T1\nStock", "T2\nChemo", "T3\n$2\\mathrm{e}^-$", "T4\nQM"]

    # Stack 3 model streams cleanly on vertical band [0..235] with generous separation!
    # Stream 1 (top, y_base=130): Retro-E-Plan [100, 56, 56, 47]
    # Stream 2 (mid, y_base=42):  RC+Retro*    [100, 57,  0,  0] -> flows into "Black-box (0%)"
    # Stream 3 (bot, y_base=0):   Best LLM     [ 28, 11,  0,  0]
    streams = [
        ("Retro-E-Plan", [100, 56, 56, 47], [140, 152, 152, 156], TEAL,   0.78),
        ("RC+Retro*",    [100, 57,  0,  0], [ 34,  50,  48,  48], INDIGO, 0.65),
        ("Best LLM",     [ 28, 11,  0,  0], [  0,   4,   4,   4], ROSE,   0.72),
    ]
    for nm, widths, ybots, col, alp in streams:
        for k in range(3):
            w0, w1 = widths[k], widths[k + 1]
            if w0 == 0 and w1 == 0:
                continue
            y0b, y0t = ybots[k], ybots[k] + w0
            y1b, y1t = ybots[k + 1], ybots[k + 1] + max(w1, 0.5)
            draw_sankey_ribbon(ax_e, xs_s[k] + 0.05, xs_s[k + 1] - 0.05, y0b, y0t, y1b, y1t,
                               color=col, alpha=alp if w1 > 0 else 0.30, zorder=3 if nm == "Retro-E-Plan" else 2)
        # Vertical tier bars (crisp node anchors, NOT a bar chart!)
        for k in range(4):
            w = widths[k]
            if w > 0:
                ax_e.plot([xs_s[k], xs_s[k]], [ybots[k], ybots[k] + w], color=col, lw=6.0, solid_capstyle="butt", zorder=5)

    # Clear bold labels directly on ribbons
    ax_e.text(0.08, 190, "Retro-E-Plan\n100%", fontsize=9.2, fontweight="bold", color="white", va="center")
    ax_e.text(2.02, 180, "56%", fontsize=9.5, fontweight="bold", color="white", va="center", ha="center")
    ax_e.text(3.08, 180, "47%", fontsize=10.0, fontweight="bold", color=TEAL, va="center", ha="left")
    ax_e.text(0.08, 84, "RC+Retro*\n100%", fontsize=9.0, fontweight="bold", color="white", va="center")
    ax_e.text(1.06, 78, "57%", fontsize=9.0, fontweight="bold", color=INDIGO, va="center")
    ax_e.text(0.08, 14, "LLM 28%", fontsize=8.4, fontweight="bold", color="white", va="center")
    ax_e.text(2.25, 62, "Black-box:\n0% (no $2\\mathrm{e}^-$)", fontsize=9.2, fontweight="bold", color=ROSE, ha="center")

    ax_e.set_xticks(xs_s)
    ax_e.set_xticklabels(tiers_s, fontsize=9.8, fontweight="bold")
    ax_e.set_xlim(-0.18, 3.45)
    ax_e.set_ylim(-8, 252)
    ax_e.set_yticks([])
    ax_e.spines["left"].set_visible(False)
    panel_title(ax_e, "e", "Alluvial 4-Tier Verifiability Flow", x_off=0.02)

    # --- Panel f (cols 3..6): 4-Family Quantum Polarity Swarm Ridgelines (Large Fonts, No Inset) ---
    ax_f = fig.add_subplot(outer[1, 3:6])
    evs = fukui["events"]
    xg = np.linspace(-0.24, 0.36, 200)
    nul_all = np.array([e["null_flow_alignment"] for e in evs], dtype=float)
    k_nul = gaussian_kde(nul_all)(xg)
    k_nul_n = k_nul / (np.max(k_nul) + 1e-9) * 0.68

    fam_groups = [
        ("All", evs, TEAL),
        ("C–N", [e for e in evs if "N" in (e.get("donor_sym"), e.get("acceptor_sym"))], INDIGO),
        ("C–O", [e for e in evs if "O" in (e.get("donor_sym"), e.get("acceptor_sym"))
                 and "N" not in (e.get("donor_sym"), e.get("acceptor_sym"))], "#3D8599"),
        ("C–C", [e for e in evs if e.get("donor_sym") not in ("N", "O")
                 and e.get("acceptor_sym") not in ("N", "O")], SLATE),
    ]
    ax_f.axvline(0.0, color=ROSE, ls="--", lw=1.3, zorder=1)
    yt_f, yl_f = [], []
    for idx, (lbl, sub, col) in enumerate(fam_groups):
        if len(sub) < 4:
            continue
        vals = np.array([e["dual_flow_alignment"] for e in sub], dtype=float)
        base = (len(fam_groups) - 1 - idx) * 1.12
        kd = gaussian_kde(vals)(xg)
        kd_n = kd / (np.max(kd) + 1e-9) * 0.72
        ax_f.plot(xg, base + k_nul_n, "--", color=SLATE_L, lw=1.0, zorder=2)
        ax_f.fill_between(xg, base, base + kd_n, color=col, alpha=0.28, zorder=3)
        ax_f.plot(xg, base + kd_n, "-", color=col, lw=2.0, zorder=4)
        yj = base - 0.08 - rng.uniform(0.0, 0.14, size=len(vals))
        ax_f.scatter(np.clip(vals, -0.23, 0.35), yj, s=11, color=col, alpha=0.58, edgecolors="none", zorder=4)
        ax_f.axhline(base, color="#CBD5E1", lw=0.6, zorder=1)
        pct = 100.0 * float(np.mean(vals > 0))
        ax_f.text(0.355, base + 0.32, f"{pct:.0f}%", ha="right", va="center",
                  fontsize=10.0, fontweight="bold", color=col)
        yt_f.append(base + 0.18)
        yl_f.append(f"{lbl} ({len(sub)})")

    ax_f.text(0.02, 0.99, "83.8% Aligned ($p=1.2\\times 10^{-17}$) · Top-3 Donor: 69.7%",
              transform=ax_f.transAxes, fontsize=9.2, fontweight="bold", color=TEAL, va="top", ha="left")
    ax_f.set_yticks(yt_f)
    ax_f.set_yticklabels(yl_f, fontsize=9.6, fontweight="bold")
    ax_f.set_xlim(-0.24, 0.37)
    ax_f.set_ylim(-0.32, len(fam_groups) * 1.18)
    ax_f.set_xlabel("Fukui Gradient $f^-(d) - f^+(a)$ (n = 142)")
    ax_f.grid(axis="x", ls=":", alpha=0.35)
    panel_title(ax_f, "f", "Quantum Polarity Swarm Ridgelines")

    # --- Panel g (cols 6..9): 18-Pt GFN2-xTB PES Ribbon + WBO-Sized Bubble Scatter ---
    gs_g = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1, 6:9], height_ratios=[1.15, 1.35], hspace=0.36)
    ax_g1 = fig.add_subplot(gs_g[0])
    ax_g2 = fig.add_subplot(gs_g[1])

    paired = [s for s in ts_data["scans"] if s["negative_control_bystander"] is not None]
    r_common = np.linspace(3.15, 1.45, 18)
    pred_curves, ctrl_curves = [], []
    for s in paired:
        pe, nc = s["predicted_eflow"], s["negative_control_bystander"]
        rp, ep = np.array(pe["r_grid_angstrom"], dtype=float), np.array(pe["e_rel_kcal"], dtype=float)
        rn, en = np.array(nc["r_grid_angstrom"], dtype=float), np.array(nc["e_rel_kcal"], dtype=float)
        ord_p, ord_n = np.argsort(rp), np.argsort(rn)
        pred_curves.append(np.interp(r_common, rp[ord_p], ep[ord_p]))
        ctrl_curves.append(np.interp(r_common, rn[ord_n], en[ord_n]))
    P_arr, C_arr = np.array(pred_curves), np.array(ctrl_curves)
    p25, p50, p75 = np.percentile(P_arr, [25, 50, 75], axis=0)
    c25, c50, c75 = np.percentile(C_arr, [25, 50, 75], axis=0)

    ax_g1.fill_between(r_common, c25, c75, color=ROSE_L, alpha=0.78, zorder=1)
    ax_g1.plot(r_common, c50, "--", color=ROSE, lw=2.0, label="Bystander (Med±IQR)", zorder=3)
    ax_g1.fill_between(r_common, p25, p75, color=TEAL_L, alpha=0.85, zorder=2)
    ax_g1.plot(r_common, p50, "-o", color=TEAL, lw=2.2, markersize=3.2, label="Predicted $2\\mathrm{e}^-$", zorder=4)
    ax_g1.invert_xaxis()
    ax_g1.axhline(0.0, color=SLATE, ls=":", lw=0.8)
    ax_g1.set_ylim(-15, 125)
    ax_g1.set_xlabel("Forming Bond $r$ (Å) [18-pt PES]", fontsize=9.8)
    ax_g1.set_ylabel("$\\Delta E$", fontsize=9.8)
    ax_g1.tick_params(labelsize=8.8)
    ax_g1.legend(loc="upper left", fontsize=8.2)
    ax_g1.grid(True, ls=":", alpha=0.35)
    panel_title(ax_g1, "g", "GFN2-xTB PES & WBO Bubble Barriers")

    e_pred = np.array([float(s["predicted_eflow"]["barrier_kcal"]) for s in paired])
    e_ctrl = np.array([float(s["negative_control_bystander"]["barrier_kcal"]) for s in paired])
    wbos   = np.array([float(s["predicted_eflow"].get("wbo_formed") or 0.91) for s in paired])
    names  = [s["drug"].split(":")[-1] for s in paired]

    ax_g2.plot([0, 175], [0, 175], "--", color=SLATE, lw=1.0, zorder=1)
    ax_g2.fill_between([0, 175], [0, 175], [175, 175], color=TEAL_L, alpha=0.50, zorder=0)
    # Bubble area encodes Wiberg Bond Order (WBO)!
    sizes = np.clip((wbos - 0.35) * 180.0, 24.0, 150.0)
    sc = ax_g2.scatter(e_pred, e_ctrl, s=sizes, c=wbos, cmap=CMAP_WBO, vmin=0.50, vmax=1.06,
                       edgecolors=INK, lw=0.7, alpha=0.88, zorder=4)
    seen_drugs = set()
    for idx, nm in enumerate(names):
        matched = next((k for k in ("GLPG3667", "SPH3127", "DS-9300") if k in nm), None)
        if matched and matched not in seen_drugs:
            seen_drugs.add(matched)
            dx, dy = (8, 9) if matched == "GLPG3667" else ((9, 2) if matched == "SPH3127" else (8, 12))
            ax_g2.text(e_pred[idx] + dx, e_ctrl[idx] + dy, matched, fontsize=8.4,
                       fontweight="bold", color=ROSE, zorder=6)
    ax_g2.text(0.04, 0.94, f"Med {np.median(e_pred):.0f} vs {np.median(e_ctrl):.0f} · WBO {np.median(wbos):.2f}",
               transform=ax_g2.transAxes, va="top", ha="left", fontsize=8.6, fontweight="bold", color=TEAL)
    ax_g2.set_xlim(0, 175)
    ax_g2.set_ylim(0, 175)
    ax_g2.set_xlabel("Pred. $2\\mathrm{e}^-$ $\\Delta E^\\ddagger$ (kcal/mol)", fontsize=9.8)
    ax_g2.set_ylabel("Bystander $\\Delta E^\\ddagger$", fontsize=9.8)
    ax_g2.tick_params(labelsize=8.8)
    ax_g2.grid(True, ls=":", alpha=0.35)

    # --- Panel h (cols 9..12): Stratified Industrial PMI Raincloud (Half-Violin + Jitter + IQR) ---
    ax_h = fig.add_subplot(outer[1, 9:12])
    rc_groups = [
        ("SAR-40\n(Retro-E)",    pmi_data["Retro-E-Plan__sar40"]["dist_conv_pmi"],          TEAL,   "85% S2"),
        ("Drugs\n(Retro-E)",     pmi_data["Retro-E-Plan__drugs_cal"]["dist_conv_pmi"],      TEAL,   "56% S2"),
        ("Drugs\n(RC+Retro*)",   pmi_data["RetroChimera+Retro*__drugs"]["dist_conv_pmi"],   INDIGO, "57% S2"),
        ("Expert\n(Retro-E)",    pmi_data["Retro-E-Plan__expert_cal"]["dist_conv_pmi"],     "#2B7A8C", "7.5% sav."),
        ("Expert\n(RC+Retro*)",  pmi_data["RetroChimera+Retro*__expert"]["dist_conv_pmi"],  SLATE,  "4.7% sav."),
        ("Drugs\n(Qwen3.5)",     pmi_data["Qwen3.5-397B__drugs"]["dist_conv_pmi"],          ROSE,   "5% S2!"),
    ]
    for i, (lbl, vals, col, tag) in enumerate(rc_groups):
        arr = np.clip(np.array(vals, dtype=float), 5, 390)
        if len(arr) < 3:
            continue
        vp = ax_h.violinplot([arr], positions=[i], orientation="horizontal", widths=0.62,
                             showmeans=False, showmedians=False, showextrema=False)
        for body in vp["bodies"]:
            verts = body.get_paths()[0].vertices
            verts[:, 1] = np.clip(verts[:, 1], i - 0.34, i)
            body.set_facecolor(col)
            body.set_edgecolor(col)
            body.set_alpha(0.28)
        yj = i + rng.uniform(0.06, 0.25, size=len(arr))
        ax_h.scatter(arr, yj, s=10, color=col, alpha=0.40, edgecolors="none", zorder=2)
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        ax_h.plot([q25, q75], [i, i], color=col, lw=3.2, solid_capstyle="round", zorder=4)
        ax_h.scatter([med], [i], s=42, marker="D", color="white", edgecolors=col, lw=1.6, zorder=5)
        ax_h.text(468, i, f"{med:.0f} ({tag})", va="center", ha="right",
                  fontsize=8.4, fontweight="bold", color=col)

    ax_h.set_yticks(np.arange(len(rc_groups)))
    ax_h.set_yticklabels([g[0] for g in rc_groups], fontsize=9.2, fontweight="bold")
    ax_h.invert_yaxis()
    ax_h.set_xlim(0, 478)
    ax_h.set_xlabel("ACS-GCI Convergent PMI (kg/kg API)")
    ax_h.grid(axis="x", ls=":", alpha=0.35)
    panel_title(ax_h, "h", "Industrial PMI Raincloud (n = 462 Routes)")

    fig.savefig(TMP_BG_PDF, format="pdf", facecolor="white")
    fig.savefig(TMP_BG_PNG, format="png", dpi=300, facecolor="white")
    plt.close(fig)


def merge_pure_vector_pdf_and_png():
    r_a = PdfReader(str(PANEL_A_PDF))
    r_b = PdfReader(str(TMP_BG_PDF))
    p_a = r_a.pages[0]
    p_b = r_b.pages[0]

    wa, ha = float(p_a.mediabox.width), float(p_a.mediabox.height)
    wb, hb = float(p_b.mediabox.width), float(p_b.mediabox.height)
    sb = wa / wb
    hb_s = hb * sb
    gap = 8.0
    total_h = ha + gap + hb_s

    merged = PageObject.create_blank_page(width=wa, height=total_h)
    merged.merge_transformed_page(p_a, Transformation().translate(0.0, hb_s + gap))
    merged.merge_transformed_page(p_b, Transformation().scale(sb, sb))

    writer = PdfWriter()
    writer.add_page(merged)
    with OUT_PDF.open("wb") as fh:
        writer.write(fh)

    im_a = Image.open(PANEL_A_PNG).convert("RGB")
    im_b = Image.open(TMP_BG_PNG).convert("RGB")
    new_bh = int(round(im_b.height * (im_a.width / im_b.width)))
    im_b_r = im_b.resize((im_a.width, new_bh), Image.Resampling.LANCZOS)
    gap_px = 24
    canvas = Image.new("RGB", (im_a.width, im_a.height + gap_px + new_bh), (255, 255, 255))
    canvas.paste(im_a, (0, 0))
    canvas.paste(im_b_r, (0, im_a.height + gap_px))
    canvas.save(OUT_PNG, dpi=(300, 300))
    shutil.copy2(OUT_PNG, PREVIEW)

    TMP_BG_PDF.unlink(missing_ok=True)
    TMP_BG_PNG.unlink(missing_ok=True)
    print(f"SAVED PURE-VECTOR FIG 3 v18 PDF: {OUT_PDF} ({wa:.0f}x{total_h:.0f} pt)")
    print(f"SAVED HIGH-RES FIG 3 v18 PNG:    {OUT_PNG} ({canvas.size})")
    print(f"PREVIEW:                         {PREVIEW}")


def main():
    r_a = PdfReader(str(PANEL_A_PDF))
    wa_in = float(r_a.pages[0].mediabox.width) / 72.0
    render_bottom_7distinct_panels(wa_in)
    merge_pure_vector_pdf_and_png()


if __name__ == "__main__":
    main()
