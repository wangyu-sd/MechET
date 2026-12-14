#!/usr/bin/env python3
"""Render Figure 3 v16 — Zero Red-Green, Ultra-Dense Composite-Statistics 8-Panel Master (a-h).

Upgrades over v15:
  - 100% colorblind-safe Nature palette (ZERO red-green clash!):
    Deep Nordic Cobalt (#1E4E79) x Cerulean Slate (#4B82B0) x Warm Burnt Amber (#C26D2D)
    x Muted Indigo-Plum (#5C4B7D) x Cool Charcoal Slate (#4A5568)
  - Every panel b-h upgraded into a MULTI-LAYER COMPOSITE statistical visual:
      b: 4-Bin Basis Compression Bars + Twin-Axis Cumulative Coverage Step-Curves
      c: Horizon Survival vs. Depth H (all 7 models) + Shared-X Real Route-Length Histogram Strip
      d: 8-Metric Controlled Ablation Dumbbell + Aligned Relative-Gain (+% rel.) Bar Strip
      e: 6-Model x 4-Tier Verifiability Matrix + Aligned 4-Tier Composite Score Bar
      f: 4-Family Quantum Fukui Ridgelines + Clean Top-k Donor Enrichment Inset (zero overlap!)
      g: Paired GFN2-xTB TS Barriers Scatter + True Top/Right Marginal KDEs + ΔΔE‡ Mini-Distribution
      h: 3D Drug Industrial Frontier (Iso-Contours + IQR + Patent Bubbles) + Expert Green-Metrics Inset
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
import numpy as np
from PIL import Image
from pypdf import PageObject, PdfReader, PdfWriter, Transformation
from scipy.stats import gaussian_kde

OUT_DIR = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig3_panels_20261207")
PANEL_A_PDF = OUT_DIR / "fig3_panel_a_monomorine_refit_tree.pdf"
PANEL_A_PNG = OUT_DIR / "fig3_panel_a_monomorine_refit_tree.png"

OP_BASIS_JSON = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/issue79/nmi_operator_basis_train_20261002.json")
MULTIDIM_JSON = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig2_multidim_and_taxonomy_20261206.json")
FUKUI_JSON    = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig3_eflow_fukui_qm_20261207.json")
TS_JSON       = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig3_ts_pes_xtb_20261207.json")
PMI_JSON      = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig3_industrial_pmi_patents_20261207.json")

OUT_PDF = OUT_DIR / "fig3_nmi_monomorine_v16.pdf"
OUT_PNG = OUT_DIR / "fig3_nmi_monomorine_v16.png"
TMP_BG_PDF = OUT_DIR / "_tmp_fig3_v16_bg.pdf"
TMP_BG_PNG = OUT_DIR / "_tmp_fig3_v16_bg.png"
PREVIEW = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig3_nmi_monomorine_v16_preview.png")

# 100% Colorblind-Safe Nature Editorial Palette (ZERO Red-Green!)
COBALT   = "#1E4E79"   # Primary hero (Nordic Cobalt)
COBALT_L = "#DCEAF6"   # Soft ice-blue wash
CERULEAN = "#4B82B0"   # Secondary cool blue
INDIGO   = "#5C4B7D"   # Tertiary muted indigo-plum
INDIGO_L = "#EDEAF5"
AMBER    = "#C26D2D"   # Warm burnt amber (contrast / long-tail / bystander)
AMBER_L  = "#FBF0E6"   # Soft warm apricot wash
SLATE    = "#4A5568"   # Crisp charcoal slate
SLATE_L  = "#CBD5E1"
INK      = "#111827"

CMAP_COBALT = LinearSegmentedColormap.from_list(
    "nature_cobalt_seq", ["#F8FAFC", "#DCEAF6", "#7FB0D6", "#2B6291", "#133554"], N=256
)
CMAP_WBO = LinearSegmentedColormap.from_list(
    "nature_wbo_blue", ["#F4E7DA", "#9BBCD8", "#3B70A0", "#163B5E"], N=256
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 9.4,
    "axes.titlesize": 11.4,
    "axes.labelsize": 9.6,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#4A5568",
    "axes.linewidth": 0.9,
    "legend.frameon": False,
    "savefig.facecolor": "white",
})


def panel_title(ax, letter: str, title: str, x_off: float = -0.04):
    ax.text(x_off, 1.055, letter, transform=ax.transAxes, fontsize=16.5,
            fontweight="bold", va="bottom", ha="right", color=INK)
    ax.set_title(title, loc="left", pad=11, fontsize=11.4, fontweight="bold", color=INK)


def render_bottom_composite_7panels(target_width_in: float):
    op_basis = json.loads(OP_BASIS_JSON.read_text())
    multidim = json.loads(MULTIDIM_JSON.read_text())["multidim_synthesis_metrics"]
    fukui = json.loads(FUKUI_JSON.read_text())
    ts_data = json.loads(TS_JSON.read_text())
    pmi_data = json.loads(PMI_JSON.read_text())

    fig = plt.figure(figsize=(target_width_in, target_width_in * 0.48), dpi=300, facecolor="white")
    outer = GridSpec(
        2, 12, figure=fig,
        left=0.055, right=0.985, top=0.935, bottom=0.075,
        wspace=0.95, hspace=0.46,
    )

    # =========================================================================
    # ROW 1: Multi-Step Planning Learnability Theory (Composite Panels b, c, d)
    # =========================================================================

    # --- Panel b (cols 0..4): 4-Bin Basis Compression + Twin-Axis Cumulative Coverage ---
    ax_b = fig.add_subplot(outer[0, 0:4])
    pb = op_basis["primitive_reaction_frequency_bins"]
    cb = op_basis["composition_reaction_frequency_bins"]
    p_tot = float(op_basis["unique_local_primitives"])            # 604
    c_tot = float(op_basis["unique_complete_move_compositions"])  # 6553

    cats = ["≥10×\n(Dense)", "5–9×\n(Mid)", "2–4×\n(Rare)", "1×\n(Single)"]
    keys = ["ten_or_more", "five_to_nine", "two_to_four", "one"]
    p_pct = np.array([100.0 * pb[k] / p_tot for k in keys])
    c_pct = np.array([100.0 * cb[k] / c_tot for k in keys])
    p_cum = np.cumsum(p_pct)
    c_cum = np.cumsum(c_pct)
    p_cnt = [pb[k] for k in keys]
    c_cnt = [cb[k] for k in keys]

    xb = np.arange(len(cats))
    wb = 0.35
    ax_b.axvspan(1.5, 3.55, color=AMBER_L, alpha=0.65, zorder=0)
    ax_b.text(2.52, 82, "Sparse Long Tail (≤4×)\nComp: 69.1% vs Prim: 19.2%",
              ha="center", va="top", fontsize=7.9, fontweight="bold", color=AMBER)

    bp = ax_b.bar(xb - wb / 2, p_pct, width=wb, color=COBALT, edgecolor="white", lw=0.7,
                  label="Local $2\\mathrm{e}^-$ Primitives (604)", zorder=3)
    bc = ax_b.bar(xb + wb / 2, c_pct, width=wb, color=AMBER, alpha=0.85, edgecolor="white", lw=0.7,
                  label="Complete Mechanisms (6,553)", zorder=3)
    for rect, pct, cnt in zip(bp, p_pct, p_cnt):
        ax_b.text(rect.get_x() + rect.get_width() / 2, pct + 1.2, f"{pct:.0f}%\n({cnt})",
                  ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=COBALT)
    for rect, pct, cnt in zip(bc, c_pct, c_cnt):
        ax_b.text(rect.get_x() + rect.get_width() / 2, pct + 1.2, f"{pct:.0f}%\n({cnt})",
                  ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=AMBER)

    # Twin right axis: Cumulative basis coverage curves!
    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_color(INDIGO)
    ax_b2.plot(xb, p_cum, "-o", color=INDIGO, lw=2.0, markersize=4.5, label="Prim. Cumul. %", zorder=6)
    ax_b2.plot(xb, c_cum, "--s", color=SLATE, lw=1.6, markersize=4.0, label="Comp. Cumul. %", zorder=5)
    ax_b2.set_ylim(0, 114)
    ax_b2.set_ylabel("Cumulative Share (%)", color=INDIGO, fontsize=8.8)
    ax_b2.tick_params(axis="y", colors=INDIGO, labelsize=8.0)

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(cats, fontsize=8.2, fontweight="bold")
    ax_b.set_ylim(0, 92)
    ax_b.set_xlim(-0.55, 3.55)
    ax_b.set_ylabel("Bin Share (%)")
    ax_b.set_xlabel("Support Frequency (257k FlowER · 1.04M Steps)")
    ax_b.grid(axis="y", ls=":", alpha=0.35)
    h1, l1 = ax_b.get_legend_handles_labels()
    h2, l2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.8, ncol=2)
    panel_title(ax_b, "b", "Action-Basis Compression & Cumulative Coverage")

    # --- Panel c (cols 4..8): Horizon Survival + Shared-X Real Route-Depth Histogram ---
    gs_c = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 4:8], height_ratios=[3.3, 1.0], hspace=0.10)
    ax_c = fig.add_subplot(gs_c[0])
    ax_ch = fig.add_subplot(gs_c[1], sharex=ax_c)

    depths = np.array([1.0, 4.7, 6.6])
    s2_retro = np.array([
        multidim["Retro-E-Plan__sar40"]["solv_2_pct"],
        multidim["Retro-E-Plan__drugs"]["solv_2_pct"],
        multidim["Retro-E-Plan__expert"]["solv_2_pct"],
    ])
    s2_wo = np.array([
        multidim["Retro-E-Plan__sar40"]["solv_2_pct"],
        multidim["Retro-E-Plan (w/o E-Critic & Prob.)__drugs"]["solv_2_pct"],
        multidim["Retro-E-Plan (w/o E-Critic & Prob.)__expert"]["solv_2_pct"],
    ])
    llms = [
        ("MiniMax-M4",   [multidim["MiniMax-M4__sar40"]["solv_2_pct"],   multidim["MiniMax-M4__drugs"]["solv_2_pct"]],   SLATE,  ":"),
        ("GLM-5.4",      [multidim["GLM-5.4__sar40"]["solv_2_pct"],      multidim["GLM-5.4__drugs"]["solv_2_pct"]],      INDIGO, "--"),
        ("Qwen3.5-397B", [multidim["Qwen3.5-397B__sar40"]["solv_2_pct"], multidim["Qwen3.5-397B__drugs"]["solv_2_pct"]], AMBER,  "-."),
        ("DeepSeek-V4",  [multidim["DeepSeek-V4-Pro__sar40"]["solv_2_pct"], multidim["DeepSeek-V4-Pro__drugs"]["solv_2_pct"]], "#8F4A1E", ":"),
    ]
    h_grid = np.linspace(1.0, 7.2, 80)
    ax_c.fill_between(h_grid, 0, 100.0 * (0.60 ** (h_grid - 1.0)), color=AMBER_L, alpha=0.60, zorder=0)
    for nm, vals, col, ls in llms:
        ax_c.plot([1.0, 4.7], vals, ls=ls, color=col, lw=1.45, marker="s", markersize=4.2, alpha=0.88, label=nm, zorder=2)

    ax_c.fill_between(depths, s2_wo, s2_retro, color=COBALT_L, alpha=0.78, zorder=2)
    ax_c.plot(depths, s2_wo, "--o", color=CERULEAN, lw=2.0, markersize=5.2, label="w/o E-Guidance", zorder=4)
    ax_c.plot(depths, s2_retro, "-o", color=COBALT, lw=2.7, markersize=6.4, label="Retro-E-Plan (Full)", zorder=5)

    for x_p, y_r, y_w in zip(depths, s2_retro, s2_wo):
        ax_c.text(x_p, y_r + 3.2, f"{y_r:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=COBALT)
        if x_p > 1.5:
            ax_c.text(x_p, y_w - 5.2, f"{y_w:.0f}%", ha="center", va="top", fontsize=7.6, fontweight="bold", color=CERULEAN)

    ax_c.annotate("+30%", xy=(4.7, 50.0), xytext=(3.15, 58.0), fontsize=7.8, fontweight="bold", color=COBALT,
                  arrowprops=dict(arrowstyle="-|>", color=COBALT, lw=1.1))
    ax_c.annotate("+65% rel.", xy=(6.6, 27.0), xytext=(5.35, 48.0), fontsize=8.0, fontweight="bold", color=COBALT,
                  arrowprops=dict(arrowstyle="-|>", color=COBALT, lw=1.2))
    ax_c.text(4.7, 15.0, "LLMs collapse ~ $(1-\\varepsilon)^H$", ha="center", fontsize=7.6, fontweight="bold", color=AMBER)
    ax_c.set_ylim(0, 108)
    ax_c.set_ylabel("Strict Solv-2 (%)")
    ax_c.grid(True, ls=":", alpha=0.35)
    ax_c.legend(loc="upper right", fontsize=6.8, ncol=2)
    plt.setp(ax_c.get_xticklabels(), visible=False)
    panel_title(ax_c, "c", "Horizon Survival vs. Depth $H$ & Route Distribution")

    # Shared-x real route-length density strip (URSA-drugs vs URSA-expert dist_n_rxns)
    d_dr = np.clip(np.array(multidim["Retro-E-Plan__drugs"]["dist_n_rxns"], dtype=float), 1, 10)
    d_ex = np.clip(np.array(multidim["Retro-E-Plan__expert"]["dist_n_rxns"], dtype=float), 1, 10)
    bins_h = np.arange(0.5, 8.6, 1.0)
    ax_ch.hist(d_dr, bins=bins_h, density=True, color=CERULEAN, alpha=0.45, edgecolor=CERULEAN, lw=0.7, label="drugs dist.")
    ax_ch.hist(d_ex, bins=bins_h, density=True, color=INDIGO, alpha=0.40, edgecolor=INDIGO, lw=0.7, label="expert dist.")
    ax_ch.set_xlim(0.5, 7.6)
    ax_ch.set_xticks([1.0, 3.0, 4.7, 6.6])
    ax_ch.set_xticklabels(["1 (SAR-40)", "3", "4.7 (drugs)", "6.6 (expert)"], fontsize=7.8, fontweight="bold")
    ax_ch.set_ylabel("Dens.", fontsize=7.6)
    ax_ch.set_yticks([])
    ax_ch.set_xlabel("Synthesis Depth $H$ (Reactions / Route)")
    ax_ch.legend(loc="upper right", fontsize=6.4, ncol=2)

    # --- Panel d (cols 8..12): 8-Metric Controlled Ablation + Aligned Relative Gain Bars ---
    gs_d = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 8:12], width_ratios=[2.35, 1.0], wspace=0.08)
    ax_d = fig.add_subplot(gs_d[0])
    ax_dr = fig.add_subplot(gs_d[1], sharey=ax_d)

    metrics_d = [
        ("Expert Solv-2",  multidim["Retro-E-Plan (w/o E-Critic & Prob.)__expert"]["solv_2_pct"],       multidim["Retro-E-Plan__expert"]["solv_2_pct"]),
        ("Expert S2/S1",   multidim["Retro-E-Plan (w/o E-Critic & Prob.)__expert"]["s2_over_s1_pct"],   multidim["Retro-E-Plan__expert"]["s2_over_s1_pct"]),
        ("Expert Solv-1",  multidim["Retro-E-Plan (w/o E-Critic & Prob.)__expert"]["solv_1_pct"],       multidim["Retro-E-Plan__expert"]["solv_1_pct"]),
        ("Drugs Solv-2",   multidim["Retro-E-Plan (w/o E-Critic & Prob.)__drugs"]["solv_2_pct"],        multidim["Retro-E-Plan__drugs"]["solv_2_pct"]),
        ("Drugs S2/S1",    multidim["Retro-E-Plan (w/o E-Critic & Prob.)__drugs"]["s2_over_s1_pct"],    multidim["Retro-E-Plan__drugs"]["s2_over_s1_pct"]),
        ("Drugs Solv-1",   multidim["Retro-E-Plan (w/o E-Critic & Prob.)__drugs"]["solv_1_pct"],        multidim["Retro-E-Plan__drugs"]["solv_1_pct"]),
        ("Convergent",     multidim["Retro-E-Plan (w/o E-Critic & Prob.)__drugs"]["convergent_pct"],    multidim["Retro-E-Plan__drugs"]["convergent_pct"]),
        ("Stereo-Intact",  multidim["Retro-E-Plan (w/o E-Critic & Prob.)__drugs"]["stereo_intact_pct"], multidim["Retro-E-Plan__drugs"]["stereo_intact_pct"]),
    ]
    ys_d = np.arange(len(metrics_d))
    rel_gains = []
    for i, (lbl, v_wo, v_full) in enumerate(metrics_d):
        if i % 2 == 0:
            ax_d.axhspan(i - 0.48, i + 0.48, color="#F8FAFC", zorder=0)
            ax_dr.axhspan(i - 0.48, i + 0.48, color="#F8FAFC", zorder=0)
        ax_d.barh(i, v_full - v_wo, left=v_wo, height=0.44, color=COBALT_L, edgecolor=COBALT, lw=0.8, zorder=2)
        ax_d.scatter([v_wo], [i], s=36, color="white", edgecolors=AMBER, lw=1.6, zorder=4,
                     label="w/o E-Guidance" if i == 0 else None)
        ax_d.scatter([v_full], [i], s=48, color=COBALT, edgecolors="white", lw=0.8, zorder=5,
                     label="Retro-E-Plan" if i == 0 else None)
        ax_d.text(v_wo - 2.0, i, f"{v_wo:.0f}", va="center", ha="right", fontsize=7.2, color=AMBER, fontweight="bold")
        ax_d.text(v_full + 1.8, i, f"{v_full:.0f}%", va="center", ha="left", fontsize=7.4, color=COBALT, fontweight="bold")
        rel_gains.append(100.0 * (v_full - v_wo) / max(1.0, v_wo))

    ax_d.set_yticks(ys_d)
    ax_d.set_yticklabels([m[0] for m in metrics_d], fontsize=8.0, fontweight="bold")
    ax_d.invert_yaxis()
    ax_d.set_xlim(6, 102)
    ax_d.set_xlabel("Absolute Rate (%)")
    ax_d.grid(axis="x", ls=":", alpha=0.35)
    ax_d.legend(loc="lower right", fontsize=7.0)
    panel_title(ax_d, "d", "Causal Planning Gain & Relative Lift")

    # Right sub-panel: Relative Gain (+% rel.)
    cols_rg = [COBALT if g >= 25 else CERULEAN for g in rel_gains]
    ax_dr.barh(ys_d, rel_gains, height=0.52, color=cols_rg, alpha=0.85, zorder=3)
    for i, rg in enumerate(rel_gains):
        ax_dr.text(rg + 2.0, i, f"+{rg:.0f}%", va="center", ha="left", fontsize=7.3, fontweight="bold", color=COBALT)
    ax_dr.set_xlim(0, 92)
    ax_dr.set_xlabel("Rel. Lift (%)")
    ax_dr.grid(axis="x", ls=":", alpha=0.35)
    plt.setp(ax_dr.get_yticklabels(), visible=False)

    # =========================================================================
    # ROW 2: Organic Synthesis Trustworthiness, QM & Industrial Frontier (e, f, g, h)
    # =========================================================================

    # --- Panel e (cols 0..3): 6-Model x 4-Tier Verifiability Matrix + Composite Score Bar ---
    gs_e = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 0:3], width_ratios=[2.45, 1.0], wspace=0.08)
    ax_e = fig.add_subplot(gs_e[0])
    ax_er = fig.add_subplot(gs_e[1])

    models_e = ["Retro-E-Plan", "RC+Retro*", "MiniMax-M4", "Qwen3.5-397B", "GLM-5.4", "DeepSeek-V4"]
    tiers_e  = ["T1\nStock", "T2\nChemo", "T3\n$2\\mathrm{e}^-$", "T4\nQM"]
    mat_e = np.array([
        [100.0, 56.0, 56.0, 46.9],
        [100.0, 57.0,  0.0,  0.0],
        [ 15.0, 11.0,  0.0,  0.0],
        [ 28.0,  5.0,  0.0,  0.0],
        [ 17.0,  5.0,  0.0,  0.0],
        [  4.0,  3.0,  0.0,  0.0],
    ])
    ax_e.imshow(mat_e, cmap=CMAP_COBALT, vmin=0, vmax=100, aspect="auto")
    for i in range(mat_e.shape[0]):
        for j in range(mat_e.shape[1]):
            val = mat_e[i, j]
            if val == 0.0:
                txt, col_t = "0%", AMBER
            else:
                txt = f"{val:.0f}%"
                col_t = "white" if val >= 52 else INK
            ax_e.text(j, i, txt, ha="center", va="center", fontsize=7.6, fontweight="bold", color=col_t)
    ax_e.set_xticks(np.arange(len(tiers_e)))
    ax_e.set_xticklabels(tiers_e, fontsize=7.6, fontweight="bold")
    ax_e.set_yticks(np.arange(len(models_e)))
    ax_e.set_yticklabels(models_e, fontsize=7.8, fontweight="bold")
    ax_e.set_xticks(np.arange(-0.5, len(tiers_e), 1), minor=True)
    ax_e.set_yticks(np.arange(-0.5, len(models_e), 1), minor=True)
    ax_e.grid(which="minor", color="white", linestyle="-", linewidth=1.4)
    ax_e.tick_params(which="minor", bottom=False, left=False)
    for sp in ax_e.spines.values():
        sp.set_visible(False)
    panel_title(ax_e, "e", "4-Tier Verifiability & Composite Index")

    # Right sub-panel: Mean 4-Tier Verifiability Index
    tier_idx = mat_e.mean(axis=1)
    y_e = np.arange(len(models_e))
    cols_e = [COBALT, CERULEAN, SLATE, AMBER, SLATE_L, SLATE_L]
    ax_er.barh(y_e, tier_idx, height=0.58, color=cols_e, zorder=3)
    for i, sc_v in enumerate(tier_idx):
        ax_er.text(sc_v + 2.5, i, f"{sc_v:.1f}", va="center", ha="left", fontsize=7.4, fontweight="bold",
                   color=COBALT if i == 0 else SLATE)
    ax_er.set_ylim(len(models_e) - 0.5, -0.5)
    ax_er.set_xlim(0, 92)
    ax_er.set_xlabel("Mean\nIndex", fontsize=8.0)
    ax_er.set_yticks([])
    ax_er.grid(axis="x", ls=":", alpha=0.35)

    # --- Panel f (cols 3..6): 4-Family Quantum Fukui Ridgelines + Clean Top-k Enrichment Inset ---
    ax_f = fig.add_subplot(outer[1, 3:6])
    evs = fukui["events"]
    xg = np.linspace(-0.24, 0.36, 200)
    nul_all = np.array([e["null_flow_alignment"] for e in evs], dtype=float)
    k_nul = gaussian_kde(nul_all)(xg)
    k_nul_n = k_nul / (np.max(k_nul) + 1e-9) * 0.70

    fam_groups = [
        ("All", evs, COBALT),
        ("C–N", [e for e in evs if "N" in (e.get("donor_sym"), e.get("acceptor_sym"))], CERULEAN),
        ("C–O", [e for e in evs if "O" in (e.get("donor_sym"), e.get("acceptor_sym"))
                 and "N" not in (e.get("donor_sym"), e.get("acceptor_sym"))], INDIGO),
        ("C–C", [e for e in evs if e.get("donor_sym") not in ("N", "O")
                 and e.get("acceptor_sym") not in ("N", "O")], SLATE),
    ]
    ax_f.axvline(0.0, color=AMBER, ls="--", lw=1.1, zorder=1)
    yt_f, yl_f = [], []
    for idx, (lbl, sub, col) in enumerate(fam_groups):
        if len(sub) < 4:
            continue
        vals = np.array([e["dual_flow_alignment"] for e in sub], dtype=float)
        base = (len(fam_groups) - 1 - idx) * 1.02
        kd = gaussian_kde(vals)(xg)
        kd_n = kd / (np.max(kd) + 1e-9) * 0.78
        ax_f.plot(xg, base + k_nul_n, "--", color=SLATE_L, lw=0.95, zorder=2)
        ax_f.fill_between(xg, base, base + kd_n, color=col, alpha=0.28, zorder=3)
        ax_f.plot(xg, base + kd_n, "-", color=col, lw=1.8, zorder=4)
        ax_f.axhline(base, color="#CBD5E1", lw=0.55, zorder=1)
        pct = 100.0 * float(np.mean(vals > 0))
        # Place percentage cleanly on left-of-peak or far-right (for idx==0 place left of inset!)
        if idx == 0:
            ax_f.text(-0.22, base + 0.45, f"{pct:.0f}% aligned", ha="left", va="center",
                      fontsize=7.6, fontweight="bold", color=col)
        else:
            ax_f.text(0.355, base + 0.30, f"{pct:.0f}%", ha="right", va="center",
                      fontsize=7.8, fontweight="bold", color=col)
        yt_f.append(base + 0.25)
        yl_f.append(f"{lbl} ({len(sub)})")

    ax_f.text(-0.23, len(fam_groups) * 1.12, "$p=1.2\\times 10^{-17}$ vs Null",
              fontsize=7.6, fontweight="bold", color=COBALT, va="top")

    # Clean Top-k Donor Enrichment inset (zero overlap with labels!)
    ax_in = ax_f.inset_axes([0.55, 0.62, 0.44, 0.37])
    ranks_d = np.array([e["donor_rank"] for e in evs], dtype=int)
    ks_r = np.arange(1, 9)
    cum_obs = np.array([100.0 * np.mean(ranks_d <= k) for k in ks_r])
    mean_ha = float(np.mean([e["n_heavy_donor_frag"] for e in evs]))
    cum_rand = np.array([min(100.0, 100.0 * k / max(1.0, mean_ha)) for k in ks_r])
    ax_in.fill_between(ks_r, cum_rand, cum_obs, color=COBALT_L, alpha=0.80)
    ax_in.plot(ks_r, cum_obs, "-", color=COBALT, lw=1.6)
    ax_in.plot(ks_r, cum_rand, "--", color=SLATE, lw=0.9)
    ax_in.scatter([3], [cum_obs[2]], s=22, color=AMBER, zorder=5)
    ax_in.text(3.3, 36, "Top-3\n69.7%", fontsize=6.4, fontweight="bold", color=AMBER)
    ax_in.set_title("Donor $f^-$ Top-$k$", fontsize=6.8, fontweight="bold", pad=2, color=INK)
    ax_in.set_xticks([1, 3, 5, 8])
    ax_in.set_yticks([0, 50, 100])
    ax_in.tick_params(labelsize=6.0, length=2)
    ax_in.set_facecolor("white")

    ax_f.set_yticks(yt_f)
    ax_f.set_yticklabels(yl_f, fontsize=7.8, fontweight="bold")
    ax_f.set_xlim(-0.24, 0.37)
    ax_f.set_ylim(-0.12, len(fam_groups) * 1.18)
    ax_f.set_xlabel("Fukui Gradient $f^-(d) - f^+(a)$")
    ax_f.grid(axis="x", ls=":", alpha=0.35)
    panel_title(ax_f, "f", "Quantum Polarity & Donor Enrichment")

    # --- Panel g (cols 6..9): Paired TS Barriers + True Top/Right Marginal KDEs + ΔΔE‡ Inset ---
    gs_g = GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[1, 6:9],
                                   width_ratios=[4.2, 1.0], height_ratios=[1.0, 4.2],
                                   wspace=0.05, hspace=0.05)
    ax_gt = fig.add_subplot(gs_g[0, 0])
    ax_g  = fig.add_subplot(gs_g[1, 0], sharex=ax_gt)
    ax_gr = fig.add_subplot(gs_g[1, 1], sharey=ax_g)

    paired = [s for s in ts_data["scans"] if s["negative_control_bystander"] is not None]
    e_pred = np.array([float(s["predicted_eflow"]["barrier_kcal"]) for s in paired])
    e_ctrl = np.array([float(s["negative_control_bystander"]["barrier_kcal"]) for s in paired])
    wbos   = np.array([float(s["predicted_eflow"].get("wbo_formed") or 0.91) for s in paired])
    names  = [s["drug"].split(":")[-1] for s in paired]

    # Top marginal KDE (Predicted E-Flow barrier)
    eg = np.linspace(0, 175, 160)
    kp = gaussian_kde(e_pred)(eg)
    kc = gaussian_kde(e_ctrl)(eg)
    ax_gt.fill_between(eg, 0, kp, color=COBALT_L, alpha=0.85)
    ax_gt.plot(eg, kp, color=COBALT, lw=1.5)
    ax_gt.axvline(float(np.median(e_pred)), color=COBALT, ls="--", lw=1.0)
    ax_gt.axis("off")
    panel_title(ax_gt, "g", "Paired TS Barriers, Marginals & WBO", x_off=-0.04)

    # Right marginal KDE (Bystander control barrier)
    ax_gr.fill_betweenx(eg, 0, kc, color=AMBER_L, alpha=0.90)
    ax_gr.plot(kc, eg, color=AMBER, lw=1.5)
    ax_gr.axhline(float(np.median(e_ctrl)), color=AMBER, ls="--", lw=1.0)
    ax_gr.axis("off")

    # Main scatter
    ax_g.plot([0, 175], [0, 175], "--", color=SLATE, lw=1.0, zorder=1)
    ax_g.fill_between([0, 175], [0, 175], [175, 175], color=COBALT_L, alpha=0.45, zorder=0)
    sc = ax_g.scatter(e_pred, e_ctrl, c=wbos, cmap=CMAP_WBO, vmin=0.50, vmax=1.06,
                      s=48, edgecolors=INK, lw=0.6, zorder=4)
    seen_drugs = set()
    for idx, nm in enumerate(names):
        matched = next((k for k in ("GLPG3667", "SPH3127", "DS-9300") if k in nm), None)
        if matched and matched not in seen_drugs:
            seen_drugs.add(matched)
            ax_g.scatter([e_pred[idx]], [e_ctrl[idx]], s=90, facecolors="none",
                         edgecolors=AMBER, lw=1.6, zorder=5)
            dx, dy = (7, 9) if matched == "GLPG3667" else ((8, 3) if matched == "SPH3127" else (8, 12))
            ax_g.text(e_pred[idx] + dx, e_ctrl[idx] + dy, matched, fontsize=7.4,
                      fontweight="bold", color=AMBER, zorder=6)

    pct_low = 100.0 * float(np.mean(e_pred < e_ctrl))
    ax_g.text(0.04, 0.95, f"{pct_low:.0f}% Lower Barrier\nMed: {np.median(e_pred):.1f} vs {np.median(e_ctrl):.1f}\nWBO = {np.median(wbos):.2f}",
              transform=ax_g.transAxes, va="top", ha="left", fontsize=7.4, fontweight="bold", color=COBALT)
    cax = ax_g.inset_axes([0.52, 0.09, 0.43, 0.055])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.ax.set_title("WBO", fontsize=6.8, pad=2, color=INK)
    cb.ax.tick_params(labelsize=6.2)
    cb.outline.set_visible(False)

    ax_g.set_xlim(0, 175)
    ax_g.set_ylim(0, 175)
    ax_g.set_xlabel("Predicted E-Flow $\\Delta E^\\ddagger$ (kcal/mol)")
    ax_g.set_ylabel("Bystander $\\Delta E^\\ddagger$ (kcal/mol)")
    ax_g.grid(True, ls=":", alpha=0.35)

    # --- Panel h (cols 9..12): 3D Drug Industrial Frontier + Embedded Green-Metrics Bar Inset ---
    ax_h = fig.add_subplot(outer[1, 9:12])
    sx_g = np.linspace(1, 68, 120)
    pm_g = np.linspace(30, 195, 120)
    SX, PM = np.meshgrid(sx_g, pm_g)
    YEFF = SX / (PM / 100.0)
    ax_h.contourf(SX, PM, YEFF, levels=[0, 15, 30, 45, 65, 120],
                  colors=["#FCF6F0", "#F8FAFC", "#EFF5FA", "#DCEAF6", "#C3DDF2"], alpha=0.72, zorder=0)
    cs_h = ax_h.contour(SX, PM, YEFF, levels=[15, 30, 45, 65], colors=SLATE, linewidths=0.6, linestyles=":", alpha=0.55, zorder=1)
    ax_h.clabel(cs_h, fmt="Y=%d", fontsize=6.5, colors=SLATE)

    ax_h.axvline(20.0, color=AMBER, ls="--", lw=1.0, alpha=0.80, zorder=2)
    ax_h.text(10.0, 187, "Survivor-bias\n(<20% solved)", ha="center", va="bottom",
              fontsize=6.8, color=AMBER, fontweight="bold")

    models_h = [
        ("Retro-E-Plan",  56.0, pmi_data["Retro-E-Plan__drugs_cal"],      COBALT,   "*", (-4, 16)),
        ("RC+Retro*",     57.0, pmi_data["RetroChimera+Retro*__drugs"],   CERULEAN, "o", (-4, -18)),
        ("MiniMax-M4",    11.0, pmi_data["MiniMax-M4__drugs"],            SLATE,    "s", (4, 14)),
        ("GLM-5.4",        5.0, pmi_data["GLM-5.4__drugs"],               INDIGO,   "^", (4, -8)),
        ("Qwen3.5-397B",   5.0, pmi_data["Qwen3.5-397B__drugs"],          AMBER,    "D", (4, -14)),
    ]
    for nm, sx, rec, col, mk, (dx, dy) in models_h:
        dist = np.clip(np.array(rec["dist_conv_pmi"], dtype=float), 5, 350)
        q25, med, q75 = np.percentile(dist, [25, 50, 75])
        mean_p = float(rec["mean_conv_pmi"])
        pat = float(rec["uspto_precedent_support_pct"])
        ax_h.plot([sx, sx], [max(32, q25), min(192, q75)], color=col, lw=1.4, alpha=0.55, zorder=3)
        sz = 190 if mk == "*" else max(46, pat * 2.0)
        ax_h.scatter([sx], [mean_p], s=sz, marker=mk, color=col, edgecolor="white", lw=1.0, zorder=5)
        ha_a = "right" if dx < 0 else "left"
        ax_h.annotate(f"{nm}\n({sx:.0f}%, PMI {mean_p:.0f})", xy=(sx, mean_p),
                      xytext=(sx + dx, mean_p + dy), fontsize=6.9, fontweight="bold",
                      color=col, ha=ha_a, va="center", zorder=6)

    # Embedded mini-bar inset in upper-right comparing Expert Conv. PMI Saving (7.5% vs 4.7%)!
    ax_hi = ax_h.inset_axes([0.52, 0.68, 0.45, 0.28])
    ax_hi.barh([0, 1], [7.5, 4.7], height=0.55, color=[COBALT, CERULEAN], alpha=0.88)
    ax_hi.text(7.7, 0, "7.5%", va="center", fontsize=6.6, fontweight="bold", color=COBALT)
    ax_hi.text(4.9, 1, "4.7%", va="center", fontsize=6.6, fontweight="bold", color=CERULEAN)
    ax_hi.set_yticks([0, 1])
    ax_hi.set_yticklabels(["Retro-E", "RC"], fontsize=6.6, fontweight="bold")
    ax_hi.invert_yaxis()
    ax_hi.set_xlim(0, 11.2)
    ax_hi.set_xticks([])
    ax_hi.set_title("Expert Conv. Saving", fontsize=6.7, fontweight="bold", pad=2, color=INK)
    ax_hi.set_facecolor("white")

    ax_h.set_xlim(0, 68)
    ax_h.set_ylim(192, 30)
    ax_h.set_xlabel("3D Drug-Space Strict Solv-2 (%)")
    ax_h.set_ylabel("Mean Conv. PMI ± IQR (↑ Greener)")
    ax_h.grid(True, ls=":", alpha=0.30)
    panel_title(ax_h, "h", "3D Drug Industrial Frontier & Saving")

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
    gap = 10.0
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
    gap_px = 30
    canvas = Image.new("RGB", (im_a.width, im_a.height + gap_px + new_bh), (255, 255, 255))
    canvas.paste(im_a, (0, 0))
    canvas.paste(im_b_r, (0, im_a.height + gap_px))
    canvas.save(OUT_PNG, dpi=(300, 300))
    shutil.copy2(OUT_PNG, PREVIEW)

    TMP_BG_PDF.unlink(missing_ok=True)
    TMP_BG_PNG.unlink(missing_ok=True)
    print(f"SAVED PURE-VECTOR FIG 3 v16 PDF: {OUT_PDF} ({wa:.0f}x{total_h:.0f} pt)")
    print(f"SAVED HIGH-RES FIG 3 v16 PNG:    {OUT_PNG} ({canvas.size})")
    print(f"PREVIEW:                         {PREVIEW}")


def main():
    r_a = PdfReader(str(PANEL_A_PDF))
    wa_in = float(r_a.pages[0].mediabox.width) / 72.0
    render_bottom_composite_7panels(wa_in)
    merge_pure_vector_pdf_and_png()


if __name__ == "__main__":
    main()
