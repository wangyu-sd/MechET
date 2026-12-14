#!/usr/bin/env python3
"""Render Nature Machine Intelligence Fig 4 v10: 6-panel (a-f) Asymmetric 3-Act Hero Architecture."""
from __future__ import annotations

import json
import math
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import numpy as np
from PIL import Image
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

# ==============================================================================
# Paths (100% real data on Ceph)
# ==============================================================================
ROOT = Path("/aaa/fionafyang/buddy1/whaleywang/MechET")
DIAG = ROOT / "outputs/diagnostics/fig4_grand_campaign_20261214"
FDA_META = ROOT / "outputs/shared_host_storage/fda_approved_drugs_20261214/fda_approved_small_molecules_full.jsonl"
AUDIT_JSON = DIAG / "fda2329_grand_chemcensor_audit_20261214.json"
ROUTES_CACHE = DIAG / "fda2329_top4_routes_cache_20261214.json"
HUB_JSON = DIAG / "supply_chain_hub_shock/hub_shock_summary.json"
V5_GRAND = ROOT / "outputs/diagnostics/nmi_fig4_v5_grand_audit_20261213.json"
V5_XTB = ROOT / "outputs/diagnostics/nmi_fig4_v5_xtb_quantum_20261213.json"

OUT_DIR = ROOT / "outputs/diagnostics/nmi_fig4_v10_20261214"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PDF = OUT_DIR / "fig4_nmi_hero_fda2329_v10.pdf"
OUT_PNG = OUT_DIR / "fig4_nmi_hero_fda2329_v10.png"
ARTIFACT_PNG = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig4_nmi_hero_fda2329_v10_preview.png")

# ==============================================================================
# Unified Morandi Nature Editorial Palette (matching Fig 2 v14 & Fig 3 v38)
# ==============================================================================
TEAL = "#135D66"      # Deep Petrol Teal
TEAL_LT = "#4E9A9A"   # Soft Teal
TEAL_BG = "#EDF7F7"   # Subtle Teal card fill
COBALT = "#3B5B92"    # Slate Cobalt
ROSE = "#C04E52"      # Terracotta Rose
ROSE_BG = "#FDF2F2"   # Subtle Rose card fill
OCHRE = "#A66022"     # Warm Ochre
PLUM = "#6D597A"      # Muted Plum
SLATE = "#475569"     # Neutral dark slate
LIGHT_BG = "#F8FAFC"  # Editorial card background
GRID_C = "#E2E8F0"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 1.2,
    "axes.labelsize": 12.2,
    "axes.titlesize": 13.5,
    "xtick.labelsize": 10.6,
    "ytick.labelsize": 10.6,
    "legend.fontsize": 9.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=4.5, width=1.1, colors="#0F172A")
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID_C, linewidth=0.8, linestyle="--", alpha=0.85, zorder=0)
        ax.set_axisbelow(True)


def add_panel_header(ax, letter: str, title: str, x_let: float = -0.10, x_tit: float = -0.025, y: float = 1.06):
    ax.text(x_let, y, letter, transform=ax.transAxes, fontsize=19, fontweight="bold", color="#0F172A", va="bottom", ha="left")
    ax.text(x_tit, y, title, transform=ax.transAxes, fontsize=13.5, fontweight="bold", color="#0F172A", va="bottom", ha="left")


def render_mol_rgba(smiles: str, w: int = 420, h: int = 230, bond_w: float = 2.6) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    d2d = rdMolDraw2D.MolDraw2DCairo(w, h)
    opts = d2d.drawOptions()
    opts.clearBackground = True
    opts.bondLineWidth = bond_w
    opts.fixedBondLength = 30
    opts.padding = 0.08
    d2d.DrawMolecule(mol)
    d2d.FinishDrawing()
    img = Image.open(BytesIO(d2d.GetDrawingText())).convert("RGBA")
    arr = np.asarray(img).copy()
    # Make pure-white pixels transparent so molecules sit seamlessly on tinted cards!
    white_mask = (arr[:, :, 0] > 248) & (arr[:, :, 1] > 248) & (arr[:, :, 2] > 248)
    arr[white_mask, 3] = 0
    return arr


def main():
    fda_rows = [json.loads(l) for l in FDA_META.read_text().splitlines() if l.strip()]
    audit = json.loads(AUDIT_JSON.read_text())
    routes = json.loads(ROUTES_CACHE.read_text())
    hub = json.loads(HUB_JSON.read_text())
    v5 = json.loads(V5_GRAND.read_text()) if V5_GRAND.exists() else {}
    xtb = json.loads(V5_XTB.read_text()) if V5_XTB.exists() else {}

    meta_by_tid = {}
    for idx, r in enumerate(fda_rows):
        meta_by_tid[f"fda_{idx:04d}_{r['chembl_id']}"] = r
    arm_a = routes["Retro-E-Plan (Co-Evolved)"]
    arm_b = routes["Pure RetroChimera+Retro*"]

    # ==========================================================================
    # 3-Act Asymmetric Hero Canvas (21.5 x 14.8 in)
    # Row 0 (35% height): Panel a (46% width) + Panel b (54% width)
    # Row 1 (31% height): Panel c (33%) + Panel d (34%) + Panel e (33%)
    # Row 2 (34% height): Panel f (100% FULL WIDTH ChemDraw Route Showcase!)
    # ==========================================================================
    fig = plt.figure(figsize=(21.5, 14.8), dpi=300)
    outer = gridspec.GridSpec(
        3, 1, figure=fig,
        height_ratios=[1.12, 1.00, 1.15],
        left=0.052, right=0.985, top=0.955, bottom=0.035,
        hspace=0.32,
    )

    # ==========================================================================
    # ACT I (ROW 0): Panel a (Selectivity Cliff + FG Traps) | Panel b (Supply-Chain Hub Network)
    # ==========================================================================
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1.0, 1.18], wspace=0.16)

    # --- PANEL a: Split sub-layout (Left: 75-yr Selectivity Cliff | Right: Top-6 Lethal FG Traps) ---
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_top[0], width_ratios=[1.15, 1.0], wspace=0.42)
    ax_a1 = fig.add_subplot(gs_a[0])
    style_ax(ax_a1, grid_axis="y")
    eras = ["<=1979", "1980-1999", "2000-2014", "2015-2025"]
    era_lbls = ["≤1979\n(546)", "80–99\n(743)", "00–14\n(390)", "15–25\n(336)"]
    x_e = np.arange(len(eras))
    te = audit["temporal_era_table"]
    y_clos = [te[e]["retroe_solved_pct"] for e in eras]
    y_s2 = [te[e]["retroe_solv2_pct"] for e in eras]

    ax_a1.plot(x_e, y_clos, "-o", color=COBALT, lw=3.0, ms=8.5, label="Structural Closure (Illusion)")
    ax_a1.plot(x_e, y_s2, "-s", color=TEAL, lw=3.2, ms=9.0, label="ChemCensor Solv-2 Selectivity")
    ax_a1.fill_between(x_e, y_s2, y_clos, color=ROSE, alpha=0.14)
    for xi, yc, ys in zip(x_e, y_clos, y_s2):
        ax_a1.text(xi, yc + 2.0, f"{yc:.1f}%", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=COBALT)
        ax_a1.text(xi, ys - 2.6, f"{ys:.1f}%", ha="center", va="top", fontsize=10.2, fontweight="bold", color=TEAL if xi < 3 else ROSE)
    ax_a1.annotate(
        "−14.8 pp Cliff\n43.7% fail!",
        xy=(3.0, y_s2[3] + 1.5), xytext=(1.55, 79.0),
        fontsize=10.0, fontweight="bold", color=ROSE,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=ROSE_BG, edgecolor=ROSE, lw=1.2),
        arrowprops=dict(arrowstyle="->", color=ROSE, lw=2.0, connectionstyle="arc3,rad=-0.2"),
    )
    ax_a1.set_xticks(x_e)
    ax_a1.set_xticklabels(era_lbls, fontsize=9.8)
    ax_a1.set_ylim(38, 108)
    ax_a1.set_ylabel("FDA Drugs Passing (%)")
    ax_a1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=GRID_C, fontsize=8.8)
    add_panel_header(ax_a1, "a", "Modern Drug Selectivity Cliff & FG Traps (n = 2,329 FDA Drugs · 19,724 Rxns)", x_let=-0.22, x_tit=-0.10, y=1.08)

    ax_a2 = fig.add_subplot(gs_a[1])
    style_ax(ax_a2, grid_axis="x")
    fg_tbl = audit["fg_incompatibility_table"]
    fg_pick = ["Epoxide / Aziridine", "Acetal / Ketal", "Michael Acceptor", "Sulfonamide / Sulfone", "Phenol / OH", "Free Amine"]
    fg_vals = [fg_tbl[k]["retroe_solv2_pct"] for k in fg_pick]
    fg_ns = [fg_tbl[k]["n"] for k in fg_pick]
    fg_short = ["Epoxide /\nAziridine", "Acetal /\nKetal", "Michael\nAcceptor", "Sulfonamide", "Phenol / OH", "Free Amine"]
    y_fg = np.arange(len(fg_pick))
    cols_fg = [ROSE, ROSE, ROSE, OCHRE, OCHRE, TEAL]
    ax_a2.barh(y_fg, fg_vals, color=cols_fg, height=0.64, edgecolor="#1E293B", lw=0.8, alpha=0.92, zorder=3)
    for i, (v, n) in enumerate(zip(fg_vals, fg_ns)):
        ax_a2.text(v + 1.5, i, f"{v:.1f}%", va="center", ha="left", fontsize=10.0, fontweight="bold", color="#0F172A")
    ax_a2.axvline(68.0, color=COBALT, linestyle="--", lw=1.5, zorder=4)
    ax_a2.text(69.5, 0.0, "Avg\n68.0%", color=COBALT, fontsize=9.2, fontweight="bold", va="center")
    ax_a2.set_yticks(y_fg)
    ax_a2.set_yticklabels(fg_short, fontsize=9.8, fontweight="bold")
    ax_a2.set_xlim(0, 96)
    ax_a2.set_xlabel("Solv-2 Pass Rate (%)")

    # --- PANEL b: Global FDA Supply-Chain Hub Star Network (with RDKit Hub Structures!) + Power-Law Curve ---
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_top[1], width_ratios=[1.15, 1.0], wspace=0.18)
    ax_b1 = fig.add_subplot(gs_b[0])
    ax_b1.set_xlim(0, 1); ax_b1.set_ylim(0, 1); ax_b1.axis("off")
    add_panel_header(ax_b1, "b", "Global Drug Supply-Chain Hub Hypergraph & Green Waste Resilience", x_let=-0.05, x_tit=0.02, y=1.08)

    # Subtle background panel for Star Network
    bg_net = FancyBboxPatch((0.01, 0.02), 0.98, 0.95, boxstyle="round,pad=0.01,rounding_size=0.03",
                            facecolor=LIGHT_BG, edgecolor="#CBD5E1", lw=1.0, zorder=0)
    ax_b1.add_patch(bg_net)

    # Central Pharmacopoeia Hub Node
    cx, cy = 0.50, 0.50
    hub_specs = [
        ("CC(C)(C)[Si](C)(C)Cl", "#8 TBSCl\n34 drugs (PG!)", (0.20, 0.78), ROSE),
        ("CC(C)(C)OC(=O)OC(=O)OC(C)(C)C", "#20 $\\mathrm{Boc_2O}$\n21 drugs (PG!)", (0.80, 0.78), ROSE),
        ("C[C@]12CCC(=O)C=C1CC[C@@H]1[C@@H]2CC[C@]2(C)C(=O)CC[C@@H]12", "#18 Androstenedione\n22 steroid drugs", (0.22, 0.21), PLUM),
        ("CC(=O)OC(C)=O", "#2 $\\mathrm{Ac_2O}$\n81 drugs", (0.80, 0.21), OCHRE),
    ]
    for smi, lbl, (hx, hy), col in hub_specs:
        # Curved spoke edge from hub to center
        arr = FancyArrowPatch((hx, hy), (cx, cy), connectionstyle="arc3,rad=0.12",
                              arrowstyle="-|>,head_length=6,head_width=3.5",
                              color=col, lw=2.3, alpha=0.75, zorder=2)
        ax_b1.add_patch(arr)
        rgba = render_mol_rgba(smi, w=320, h=190, bond_w=2.8)
        oi = OffsetImage(rgba, zoom=0.25)
        ab = AnnotationBbox(oi, (hx, hy + 0.04), frameon=True,
                            bboxprops=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=col, lw=1.5), zorder=4)
        ax_b1.add_artist(ab)
        ax_b1.text(hx, hy - 0.125, lbl, ha="center", va="top", fontsize=9.0, fontweight="bold", color=col, zorder=5)

    # Central badge
    center_box = FancyBboxPatch((cx - 0.165, cy - 0.105), 0.33, 0.21, boxstyle="round,pad=0.01,rounding_size=0.04",
                                facecolor=TEAL, edgecolor="white", lw=2.0, zorder=6)
    ax_b1.add_patch(center_box)
    ax_b1.text(cx, cy + 0.025, "2,230 FDA Drugs", ha="center", va="center", fontsize=10.2, fontweight="bold", color="white", zorder=7)
    ax_b1.text(cx, cy - 0.042, "3,196 Feedstocks", ha="center", va="center", fontsize=8.8, color="#CCFBF1", zorder=7)

    # Right half of Panel b: Power-law Fragility Curve + Waste-to-Drugs 50.3% Milestone!
    ax_b2 = fig.add_subplot(gs_b[1])
    style_ax(ax_b2, grid_axis="both")
    curve = hub["disruption_curve"]
    ks = [c["top_k_hubs"] for c in curve]
    pcts = [c["cum_disrupted_pct"] for c in curve]
    ax_b2.plot(ks, pcts, "-o", color=PLUM, lw=2.9, ms=5.5, zorder=4)
    ax_b2.fill_between(ks, 0, pcts, color=PLUM, alpha=0.14, zorder=2)
    ax_b2.scatter([50, 100], [41.35, 50.04], s=85, color=ROSE, edgecolors="white", lw=1.3, zorder=5)
    ax_b2.annotate("Top-50 (0.02%)\n41.4% (922 drugs)", xy=(50, 41.35), xytext=(64, 21),
                   fontsize=9.4, fontweight="bold", color=ROSE,
                   bbox=dict(boxstyle="round,pad=0.3", facecolor=ROSE_BG, edgecolor=ROSE, lw=1.0),
                   arrowprops=dict(arrowstyle="->", color=ROSE, lw=1.6))
    ax_b2.annotate("Top-100: 50.0%\n(1,116 drugs)", xy=(100, 50.04), xytext=(116, 36),
                   fontsize=9.2, fontweight="bold", color=PLUM,
                   arrowprops=dict(arrowstyle="->", color=PLUM, lw=1.5))
    # Green Waste-to-Drugs live milestone badge (50.3% from just 203 green/waste feedstocks!)
    ax_b2.axhline(50.34, color=TEAL, linestyle=":", lw=1.8, zorder=3)
    ax_b2.text(
        0.04, 0.96,
        "Waste-to-Drugs Green Stock:\n203 bio/waste feedstocks alone\nsynthesize >50.3% FDA drugs!",
        transform=ax_b2.transAxes, va="top", ha="left", fontsize=9.0, fontweight="bold",
        color=TEAL, bbox=dict(boxstyle="round,pad=0.32", facecolor=TEAL_BG, edgecolor=TEAL, lw=1.1),
    )
    ax_b2.set_xlim(0, 210)
    ax_b2.set_ylim(0, 72)
    ax_b2.set_xlabel("Top-K Hub Starting Materials")
    ax_b2.set_ylabel("FDA Drugs Dependent (%)")

    # ==========================================================================
    # ACT II (ROW 1): Three Crushing Quantitative Advantages (c, d, e)
    # ==========================================================================
    gs_mid = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], wspace=0.28)

    # --- PANEL c: Pharmacopoeia-Wide Step Economy (n=2,221 Paired FDA Drugs) ---
    ax_c = fig.add_subplot(gs_mid[0])
    style_ax(ax_c, grid_axis="y")
    common = [t for t in meta_by_tid if t in arm_a and t in arm_b]
    deltas = [arm_b[t][0]["n_steps"] - arm_a[t][0]["n_steps"] for t in common]
    bins_lbl = ["≤−3", "−2", "−1", "+1", "+2", "+3", "≥+4"]
    cnts = [
        sum(1 for d in deltas if d <= -3), sum(1 for d in deltas if d == -2), sum(1 for d in deltas if d == -1),
        sum(1 for d in deltas if d == 1), sum(1 for d in deltas if d == 2), sum(1 for d in deltas if d == 3),
        sum(1 for d in deltas if d >= 4),
    ]
    cols_c = [ROSE, ROSE, "#D98A8D", TEAL_LT, TEAL, TEAL, "#0A3A40"]
    xc = np.arange(len(bins_lbl))
    bars_c = ax_c.bar(xc, cnts, color=cols_c, width=0.68, edgecolor="#1E293B", lw=0.8, zorder=3)
    for b, cnt in zip(bars_c, cnts):
        ax_c.text(b.get_x() + b.get_width() / 2, cnt + 2.5, str(cnt), ha="center", va="bottom", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax_c.axvline(2.5, color="#334155", linestyle="--", lw=1.3)
    ax_c.set_xticks(xc); ax_c.set_xticklabels(bins_lbl, fontsize=10.5)
    ax_c.set_xlabel("Steps Saved by Retro-E-Plan (Baseline − Ours)")
    ax_c.set_ylabel("Paired FDA Drugs (n = 2,221)")
    ax_c.set_ylim(0, max(cnts) * 1.38)
    ax_c.text(
        0.04, 0.95,
        "242 Shorter vs 106 Longer (2.28×)\nMean: 2.454 vs 2.661 steps (−306 total)\nWilcoxon $p = 7.03 \\times 10^{-20}$",
        transform=ax_c.transAxes, va="top", ha="left", fontsize=9.8, fontweight="bold",
        color=TEAL, bbox=dict(boxstyle="round,pad=0.35", facecolor=TEAL_BG, edgecolor=TEAL, lw=1.1),
    )
    add_panel_header(ax_c, "c", "Pharmacopoeia-Wide Step Economy")

    # --- PANEL d: Transferable Chemical Knowledge (Zero-Shot Hallucination Audit on 5 Frontier LLMs) ---
    ax_d = fig.add_subplot(gs_mid[1])
    style_ax(ax_d, grid_axis="y")
    w2s = v5["weak_to_strong"]
    llm_order = [
        ("Qwen3-235B-A22B", "Qwen3\n235B (30×)"),
        ("Qwen4-35B-A3B", "Qwen4\n35B"),
        ("Qwen3.5-397B", "Qwen3.5\n397B (50×)"),
        ("Doubao-Seed-2.0", "Doubao\n2.0"),
        ("GLM-5.4", "GLM\n5.4"),
    ]
    lbls_d = [disp for _, disp in llm_order]
    unfl_d = [w2s[k]["unflagged_fail_pct"] for k, _ in llm_order]
    flag_d = [w2s[k]["precision_hallucination_pct"] for k, _ in llm_order]
    ors_d = [w2s[k]["odds_ratio"] for k, _ in llm_order]

    xd = np.arange(len(lbls_d))
    wb = 0.36
    ax_d.bar(xd - wb / 2, unfl_d, width=wb, color=COBALT, alpha=0.68, edgecolor="#1E293B", lw=0.7, label="Unflagged Failure Rate", zorder=3)
    bd2 = ax_d.bar(xd + wb / 2, flag_d, width=wb, color=TEAL, edgecolor="#1E293B", lw=0.7, label="E-Critic Flagged Failure Precision", zorder=3)
    for b, v, orv in zip(bd2, flag_d, ors_d):
        ax_d.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%\n({orv:.0f}×)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=TEAL)
    ax_d.set_xticks(xd); ax_d.set_xticklabels(lbls_d, fontsize=9.4)
    ax_d.set_ylim(0, 128); ax_d.set_yticks([0, 20, 40, 60, 80, 100])
    ax_d.set_ylabel("True ChemCensor Failure Rate (%)")
    ax_d.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID_C, fontsize=8.5)
    ax_d.text(
        0.04, 0.96,
        "Zero-Shot Symbolic Audit of External LLMs (Qwen3-235B: OR = 45×, p = 0.0069)",
        transform=ax_d.transAxes, va="top", ha="left", fontsize=8.8, fontweight="bold",
        color="#0F172A", bbox=dict(boxstyle="round,pad=0.3", facecolor=LIGHT_BG, edgecolor="#CBD5E1", lw=0.9),
    )
    add_panel_header(ax_d, "d", "Transferable Knowledge Audits 30–50× LLMs")

    # --- PANEL e: Paired URSA-200 Selectivity Rescue (+40 vs -14) & Complexity Scaling ---
    gs_e = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_mid[2], width_ratios=[0.92, 1.18], wspace=0.34)
    ax_e1 = fig.add_subplot(gs_e[0])
    style_ax(ax_e1, grid_axis="y")
    pr = v5["paired_rehab"]
    w_re = pr["rehab_gain"]
    w_bl = pr["regress_loss"]
    ax_e1.bar([0, 1], [w_re, w_bl], color=[TEAL, ROSE], width=0.56, edgecolor="#1E293B", lw=0.85, zorder=3)
    ax_e1.text(0, w_re + 1.4, f"+{w_re}", ha="center", va="bottom", fontsize=12.0, fontweight="bold", color=TEAL)
    ax_e1.text(1, w_bl + 1.4, f"−{w_bl}", ha="center", va="bottom", fontsize=12.0, fontweight="bold", color=ROSE)
    ax_e1.set_xticks([0, 1]); ax_e1.set_xticklabels(["Co-Evolved\nRescued", "w/o Critic\nOnly"], fontsize=9.6, fontweight="bold")
    ax_e1.set_ylim(0, w_re * 1.35)
    ax_e1.set_ylabel("Paired URSA-200 Drugs")
    ax_e1.text(0.5, 0.94, "McNemar\n$p = 5.35 \\times 10^{-4}$", transform=ax_e1.transAxes, ha="center", va="top",
               fontsize=9.2, fontweight="bold", color=TEAL, bbox=dict(boxstyle="round,pad=0.25", facecolor=TEAL_BG, edgecolor=TEAL, lw=0.9))
    add_panel_header(ax_e1, "e", "Paired Selectivity Rescue & Complexity Scaling", x_let=-0.30, x_tit=-0.16, y=1.06)

    ax_e2 = fig.add_subplot(gs_e[1])
    style_ax(ax_e2, grid_axis="y")
    cs = v5["complexity_scaling"]
    bins_c = ["600-900", "900-1200", ">1200"]
    lbls_c = ["600–900", "900–1.2k", ">1.2k"]
    re_cs = [cs["Retro-E-Plan (Co-Evolved)"][b]["ret_ci"][0] for b in bins_c]
    wo_cs = [cs["Retro-E-Plan (w/o E-Critic)"][b]["ret_ci"][0] for b in bins_c]
    xe2 = np.arange(len(bins_c))
    w2 = 0.36
    ax_e2.bar(xe2 - w2 / 2, wo_cs, width=w2, color=COBALT, alpha=0.72, edgecolor="#1E293B", lw=0.7, label="w/o E-Critic", zorder=3)
    be2 = ax_e2.bar(xe2 + w2 / 2, re_cs, width=w2, color=TEAL, edgecolor="#1E293B", lw=0.7, label="Co-Evolved", zorder=3)
    for b, vr, vw in zip(be2, re_cs, wo_cs):
        ax_e2.text(b.get_x() + b.get_width() / 2, vr + 1.5, f"+{vr-vw:.0f}pp", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=TEAL)
    ax_e2.set_xticks(xe2); ax_e2.set_xticklabels(lbls_c, fontsize=9.4, fontweight="bold")
    ax_e2.set_ylim(0, 68)
    ax_e2.set_xlabel("Bertz Complexity")
    ax_e2.set_ylabel("Solv-2 Retention (%)")
    ax_e2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID_C, fontsize=8.4)

    # ==========================================================================
    # ACT III (ROW 2): FULL-WIDTH CHEMDRAW-GRADE BELINOSTAT 4-STEP ROUTE SHOWCASE
    # ==========================================================================
    ax_f = fig.add_subplot(outer[2])
    ax_f.set_xlim(0, 1); ax_f.set_ylim(0, 1); ax_f.axis("off")
    add_panel_header(ax_f, "f", "Real FDA Oncology Drug Rescue: Belinostat (HDAC Inhibitor, Approved 2014) — Complete 4-Step Route Comparison", x_let=-0.028, x_tit=-0.005, y=1.03)

    # Top Lane: Retro-E-Plan (4/4 Solv-2 PASS, PG-Free!)
    top_card = FancyBboxPatch((0.00, 0.52), 1.00, 0.45, boxstyle="round,pad=0.006,rounding_size=0.022",
                              facecolor=TEAL_BG, edgecolor=TEAL, lw=1.8, zorder=1)
    ax_f.add_patch(top_card)
    ax_f.text(0.015, 0.935, "Retro-E-Plan (Co-Evolved)  —  4 / 4 Steps ChemCensor Solv-2 PASS $\\checkmark$  ·  Regioselective Sulfonylation → Heck Coupling (Protects Michael Acceptor)",
              fontsize=11.5, fontweight="bold", color=TEAL, va="top", ha="left", zorder=4)

    re_mols = [
        ("O=S(=O)(Cl)c1cccc(Br)c1.Nc1ccccc1", "3-Br-PhSO₂Cl\n+ Aniline (Stock)", 0.115),
        ("O=S(=O)(Nc1ccccc1)c1cccc(Br)c1", "Sulfonamide\nIntermediate", 0.365),
        ("COC(=O)/C=C/c1cccc(S(=O)(=O)Nc2ccccc2)c1", "Methyl Cinnamate\nSulfonamide", 0.630),
        ("O=C(/C=C/c1cccc(S(=O)(=O)Nc2ccccc2)c1)NO", "Belinostat\n(FDA Oncology Drug)", 0.890),
    ]
    re_arrows = [
        (0.205, 0.275, "Step 1: Sulfonylation", "Solv-2 PASS $\\checkmark$"),
        (0.455, 0.535, "Step 2: Heck (+Me-acrylate)", "Solv-2 PASS $\\checkmark$"),
        (0.725, 0.798, "Steps 3–4: Hydrolysis + NH₂OH", "Solv-2 PASS $\\checkmark$"),
    ]
    for smi, cap, xm in re_mols:
        rgba = render_mol_rgba(smi, w=420, h=200, bond_w=2.8)
        oi = OffsetImage(rgba, zoom=0.31)
        ab = AnnotationBbox(oi, (xm, 0.73), frameon=False, zorder=3)
        ax_f.add_artist(ab)
        # Replace unicode subscript in caption safely
        cap_clean = cap.replace("₂", "$_2$")
        ax_f.text(xm, 0.565, cap_clean, ha="center", va="center", fontsize=9.6, fontweight="bold", color="#0F172A", zorder=4)
    for x1, x2, lbl1, lbl2 in re_arrows:
        arr = FancyArrowPatch((x1, 0.73), (x2, 0.73), arrowstyle="-|>,head_length=8,head_width=4.5", color=TEAL, lw=2.6, zorder=4)
        ax_f.add_patch(arr)
        ax_f.text((x1 + x2) / 2, 0.775, lbl1.replace("₂", "$_2$"), ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#1E293B", zorder=4)
        ax_f.text((x1 + x2) / 2, 0.685, lbl2, ha="center", va="top", fontsize=9.2, fontweight="bold", color=TEAL, zorder=4)

    # Bottom Lane: Pure RetroChimera+Retro* (Step 1 Solv-2 FAIL ×!)
    bot_card = FancyBboxPatch((0.00, 0.02), 1.00, 0.45, boxstyle="round,pad=0.006,rounding_size=0.022",
                              facecolor=ROSE_BG, edgecolor=ROSE, lw=1.8, zorder=1)
    ax_f.add_patch(bot_card)
    ax_f.text(0.015, 0.435, "Pure RetroChimera + Retro* Baseline  —  Step 1 ChemCensor Solv-2 FAIL ×  ·  Exposes Unprotected Michael Acceptor to Neat ClSO$_3$H!",
              fontsize=11.5, fontweight="bold", color=ROSE, va="top", ha="left", zorder=4)

    rc_mols = [
        ("COC(=O)/C=C/c1ccccc1.O=S(=O)(O)Cl", "Methyl Cinnamate\n+ ClSO$_3$H (Stock)", 0.115),
        ("COC(=O)/C=C/c1cccc(S(=O)(=O)Cl)c1", "Meta-Chlorosulfonyl\nCinnamate (Trap!)", 0.365),
        ("COC(=O)/C=C/c1cccc(S(=O)(=O)Nc2ccccc2)c1", "Methyl Cinnamate\nSulfonamide", 0.630),
        ("O=C(/C=C/c1cccc(S(=O)(=O)Nc2ccccc2)c1)NO", "Belinostat\n(Blocked at Step 1)", 0.890),
    ]
    rc_arrows = [
        (0.205, 0.275, "Step 1: EAS ClSO$_3$H", "Solv-2 FAIL ×", ROSE),
        (0.455, 0.535, "Step 2: + Aniline", "Solv-2 PASS", SLATE),
        (0.725, 0.798, "Steps 3–4: Hydrolysis + NH$_2$OH", "Solv-2 PASS", SLATE),
    ]
    for smi, cap, xm in rc_mols:
        rgba = render_mol_rgba(smi, w=420, h=200, bond_w=2.8)
        oi = OffsetImage(rgba, zoom=0.31)
        ab = AnnotationBbox(oi, (xm, 0.23), frameon=False, zorder=3)
        ax_f.add_artist(ab)
        ax_f.text(xm, 0.065, cap, ha="center", va="center", fontsize=9.6, fontweight="bold", color="#0F172A", zorder=4)
    for x1, x2, lbl1, lbl2, acol in rc_arrows:
        arr = FancyArrowPatch((x1, 0.23), (x2, 0.23), arrowstyle="-|>,head_length=8,head_width=4.5", color=acol, lw=2.6, zorder=4)
        ax_f.add_patch(arr)
        ax_f.text((x1 + x2) / 2, 0.275, lbl1, ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#1E293B", zorder=4)
        ax_f.text((x1 + x2) / 2, 0.185, lbl2, ha="center", va="top", fontsize=9.4, fontweight="bold", color=acol, zorder=4)

    fig.savefig(OUT_PDF, format="pdf", dpi=300)
    fig.savefig(OUT_PNG, format="png", dpi=300)
    fig.savefig(ARTIFACT_PNG, format="png", dpi=220)
    plt.close(fig)
    print(f"Saved PDF: {OUT_PDF}")
    print(f"Saved PNG: {OUT_PNG}")
    print(f"Saved Preview: {ARTIFACT_PNG}")


if __name__ == "__main__":
    main()
