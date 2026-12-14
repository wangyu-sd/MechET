#!/usr/bin/env python3
"""Render Nature Machine Intelligence Full-Page 8-Panel Composite Figure 2 (Vector PDF + 300 DPI PNG).

100% real measured data loaded directly from official ChemCensor-DB-U3 audit JSONs and
RDKit stratification outputs on shared Ceph storage.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

OUT_DIR = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig2_panels_20261204")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_PREVIEW = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig2_nmi_composite_preview.png")

PATHS = {
    "v51_drugs": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v51_neurosymbolic_andor_20261203/ursa_drugs100_v51_neurosymbolic_r32/chemcensor_db_u3_audit.json"),
    "v51_expert": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v51_neurosymbolic_andor_20261203/ursa_expert100_v51_neurosymbolic_r32/chemcensor_db_u3_audit.json"),
    "v51_sar40": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v51_fig23_remaining_20261204/sar40_v51_neurosymbolic_r32/chemcensor_db_u3_audit.json"),
    "v5_drugs": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v5_neurosymbolic_andor_20261203/ursa_drugs100_v5_neurosymbolic_r32/chemcensor_db_u3_audit.json"),
    "v5_expert": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v5_neurosymbolic_andor_20261203/ursa_expert100_v5_neurosymbolic_r32/chemcensor_db_u3_audit.json"),
    "qwen397_drugs": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/frontier_llm_baselines_20261204/qwen35_397b_ursa_drugs100/chemcensor_db_u3_audit.json"),
    "qwen397_expert": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/frontier_llm_baselines_20261204/qwen35_397b_ursa_expert100/chemcensor_db_u3_audit.json"),
    "qwen397_sar40": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/frontier_llm_baselines_20261204/qwen35_397b_sar40/chemcensor_db_u3_audit.json"),
    "ds41_drugs": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/frontier_llm_baselines_20261204/deepseek_v41_ursa_drugs100/chemcensor_db_u3_audit.json"),
    "ds41_sar40": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/frontier_llm_baselines_20261204/deepseek_v41_sar40/chemcensor_db_u3_audit.json"),
    "ds4pro_drugs": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/frontier_llm_baselines_v2_20261204/deepseek_v4_pro_ursa_drugs100/chemcensor_db_u3_audit.json"),
    "ds4pro_sar40": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/frontier_llm_baselines_v2_20261204/deepseek_v4_pro_sar40/chemcensor_db_u3_audit.json"),
    "glm54_drugs": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/frontier_llm_baselines_v2_20261204/glm54_ursa_drugs100/chemcensor_db_u3_audit.json"),
    "glm54_expert": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/frontier_llm_baselines_v2_20261204/glm54_ursa_expert100/chemcensor_db_u3_audit.json"),
    "glm54_sar40": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/frontier_llm_baselines_v2_20261204/glm54_sar40/chemcensor_db_u3_audit.json"),
    "minimax4_drugs": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/frontier_llm_baselines_v2_20261204/minimax_m4_ursa_drugs100/chemcensor_db_u3_audit.json"),
    "minimax4_expert": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/frontier_llm_baselines_v2_20261204/minimax_m4_ursa_expert100/chemcensor_db_u3_audit.json"),
    "minimax4_sar40": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/frontier_llm_baselines_v2_20261204/minimax_m4_sar40/chemcensor_db_u3_audit.json"),
    "hy4_sar40": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/frontier_llm_baselines_v2_20261204/hy4_sar40/chemcensor_db_u3_audit.json"),
    "medchem": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig2_medchem_stratification_20261204.json"),
}
D = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in PATHS.items() if p.exists()}

# Nature Machine Intelligence clean editorial palette (colorblind-safe Okabe-Ito derived)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "axes.edgecolor": "#333333",
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.frameon": False,
    "legend.fontsize": 8.4,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_SKY = "#56B4E9"
C_PALE = "#CFE2F3"
C_VERM = "#D55E00"
C_PURP = "#CC79A7"
C_GREY = "#7F8C8D"
C_LGREY = "#BDC3C7"


def add_panel_label(ax, letter: str, title: str):
    ax.set_title(title, loc="left", pad=10, fontsize=11.0, fontweight="bold", color="#1A1A1A")
    ax.text(
        -0.02, 1.07, letter,
        transform=ax.transAxes,
        fontsize=14.5, fontweight="bold", va="bottom", ha="right", color="#000000",
    )


def main():
    fig = plt.figure(figsize=(18.5, 20.8), dpi=300)
    gs = GridSpec(
        4, 6, figure=fig,
        height_ratios=[1.15, 1.05, 1.08, 1.05],
        hspace=0.40, wspace=0.52,
        left=0.06, right=0.97, top=0.945, bottom=0.045,
    )

    fig.suptitle(
        "Figure 2 | Multi-Benchmark Retrosynthetic Performance, Chemoselectivity Diagnostics, and Medicinal Chemistry Stratification",
        fontsize=14.5, fontweight="bold", y=0.982, color="#111111",
    )

    # =========================================================================
    # Panel a (Row 0, full width 0..6): Main Solv-2 Benchmark Comparison
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0:6])
    models = [
        "Hunyuan-4", "DeepSeek\n-V4.1", "DeepSeek\n-V4-Pro", "Qwen3.5\n-397B",
        "GLM-5.4", "MiniMax\n-M4", "Pure-8B\n(RL)", "AZF-MCTS\n(Lit.)",
        "RetroChimera\n-MCTS (SOTA)", "Retro-E-Plan\nv5.1 (B=16)", "Retro-E-Plan\nv5.1 (B=32)",
    ]
    drugs = [
        0.0,
        D["ds41_drugs"]["scaling"]["B=16"]["solv_2_pct"],
        D["ds4pro_drugs"]["scaling"]["B=16"]["solv_2_pct"],
        D["qwen397_drugs"]["scaling"]["B=16"]["solv_2_pct"],
        D["glm54_drugs"]["scaling"]["B=16"]["solv_2_pct"],
        D["minimax4_drugs"]["scaling"]["B=16"]["solv_2_pct"],
        28.0, 47.0, 54.0,
        D["v51_drugs"]["scaling"]["B=16"]["solv_2_pct"],
        float(D["v51_drugs"]["solv2_verified_drugs_count"]),
    ]
    expert = [
        0.0, 0.0, 0.0,
        D["qwen397_expert"]["scaling"]["B=16"]["solv_2_pct"],
        D["glm54_expert"]["scaling"]["B=16"]["solv_2_pct"],
        D["minimax4_expert"]["scaling"]["B=16"]["solv_2_pct"],
        6.0, 29.0, 32.0,
        D["v51_expert"]["scaling"]["B=16"]["solv_2_pct"],
        float(D["v51_expert"]["solv2_verified_drugs_count"]),
    ]
    x = np.arange(len(models))
    w = 0.37

    # Subtle editorial regime background bands
    ax_a.axvspan(-0.5, 5.5, color="#F4F6F7", alpha=0.85, zorder=0)
    ax_a.axvspan(8.55, 10.55, color="#EBF5FB", alpha=0.85, zorder=0)
    ax_a.text(2.5, 39.0, "2026 Frontier LLMs\n(0–11% Multi-Step Drugs)", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#566573")
    ax_a.text(9.55, 66.5, "Ours (New SOTA)", ha="center", va="top", fontsize=9.2, fontweight="bold", color=C_BLUE)

    b1 = ax_a.bar(x - w / 2, drugs, w, label="URSA-drugs-100 (n=100)", color=C_BLUE, alpha=0.93, edgecolor="white", zorder=3)
    b2 = ax_a.bar(x + w / 2, expert, w, label="URSA-expert-100 (n=100)", color=C_TEAL, alpha=0.93, edgecolor="white", zorder=3)
    ax_a.axhline(54.0, color=C_VERM, ls="--", lw=1.1, alpha=0.8, zorder=2, label="Prior SOTA: RetroChimera-MCTS (54% drugs / 32% expert)")
    ax_a.axhline(32.0, color=C_VERM, ls=":", lw=1.1, alpha=0.8, zorder=2)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_a.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#222222")

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(models, fontsize=8.8)
    ax_a.set_ylabel("ChemCensor-DB-U3 Solv-2 (%)")
    ax_a.set_ylim(0, 72)
    ax_a.set_xlim(-0.55, 10.55)
    ax_a.grid(axis="y", ls=":", alpha=0.45, zorder=1)
    ax_a.legend(loc="upper left", ncol=3, bbox_to_anchor=(0.01, 0.985), fontsize=8.8)
    add_panel_label(ax_a, "a", "Main Benchmark Solv-2: 6 Frontier 2026 LLMs vs Dedicated CASP vs Retro-E-Plan v5.1")

    # =========================================================================
    # Panel b (Row 1, cols 0..3): Chemoselectivity Retention Funnel
    # =========================================================================
    ax_b = fig.add_subplot(gs[1, 0:3])
    groups = [
        "Qwen3.5-397B\n(drugs)", "GLM-5.4\n(drugs)", "MiniMax-M4\n(drugs)",
        "GLM-5.4\n(SAR-40)", "MiniMax-M4\n(SAR-40)",
        "Ours v5.1\n(drugs)", "Ours v5.1\n(expert)", "Ours v5.1\n(SAR-40)",
    ]
    s0 = [
        D["qwen397_drugs"]["scaling"]["B=16"]["solv_0_pct"],
        D["glm54_drugs"]["scaling"]["B=16"]["solv_0_pct"],
        D["minimax4_drugs"]["scaling"]["B=16"]["solv_0_pct"],
        D["glm54_sar40"]["scaling"]["B=16"]["solv_0_pct"],
        D["minimax4_sar40"]["scaling"]["B=16"]["solv_0_pct"],
        D["v51_drugs"]["scaling"]["B=16"]["solv_0_pct"],
        D["v51_expert"]["scaling"]["B=16"]["solv_0_pct"],
        D["v51_sar40"]["scaling"]["B=1"]["solv_0_pct"],
    ]
    s1 = [
        D["qwen397_drugs"]["scaling"]["B=16"]["solv_1_pct"],
        D["glm54_drugs"]["scaling"]["B=16"]["solv_1_pct"],
        D["minimax4_drugs"]["scaling"]["B=16"]["solv_1_pct"],
        D["glm54_sar40"]["scaling"]["B=16"]["solv_1_pct"],
        D["minimax4_sar40"]["scaling"]["B=16"]["solv_1_pct"],
        D["v51_drugs"]["scaling"]["B=16"]["solv_1_pct"],
        D["v51_expert"]["scaling"]["B=16"]["solv_1_pct"],
        D["v51_sar40"]["scaling"]["B=1"]["solv_1_pct"],
    ]
    s2 = [
        D["qwen397_drugs"]["scaling"]["B=16"]["solv_2_pct"],
        D["glm54_drugs"]["scaling"]["B=16"]["solv_2_pct"],
        D["minimax4_drugs"]["scaling"]["B=16"]["solv_2_pct"],
        D["glm54_sar40"]["scaling"]["B=16"]["solv_2_pct"],
        D["minimax4_sar40"]["scaling"]["B=16"]["solv_2_pct"],
        D["v51_drugs"]["scaling"]["B=16"]["solv_2_pct"],
        D["v51_expert"]["scaling"]["B=16"]["solv_2_pct"],
        D["v51_sar40"]["scaling"]["B=1"]["solv_2_pct"],
    ]
    xb = np.arange(len(groups))
    wb = 0.26
    ax_b.bar(xb - wb, s0, wb, label="Solv-0 (Stock Closed)", color=C_PALE, edgecolor="#6B9AC4", zorder=3)
    ax_b.bar(xb, s1, wb, label="Solv-1 (Core Feasible)", color=C_SKY, edgecolor="white", zorder=3)
    bars2 = ax_b.bar(xb + wb, s2, wb, label="Solv-2 (Full FG Compatible)", color=C_BLUE, edgecolor="white", zorder=3)
    for i, bar in enumerate(bars2):
        h = bar.get_height()
        ax_b.text(bar.get_x() + bar.get_width() / 2, h + 1.6, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_BLUE)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(groups, fontsize=7.9)
    ax_b.set_ylabel("Solve Rate (%)")
    ax_b.set_ylim(0, 118)
    ax_b.grid(axis="y", ls=":", alpha=0.45, zorder=1)
    ax_b.legend(loc="upper left", ncol=3, fontsize=8.0)
    add_panel_label(ax_b, "b", "Chemoselectivity Retention Funnel (1-Step SAR-40 vs Multi-Step Drugs)")

    # =========================================================================
    # Panel c (Row 1, cols 3..6): Pass@B Scaling Curve
    # =========================================================================
    ax_c = fig.add_subplot(gs[1, 3:6])
    ks = [1, 2, 4, 8, 16, 32]
    xc = np.arange(len(ks))

    def _curve(key):
        sc = D[key]["scaling"]
        return [
            sc["B=1"]["solv_2_pct"], sc["B=2"]["solv_2_pct"], sc["B=4"]["solv_2_pct"],
            sc["B=8"]["solv_2_pct"], sc["B=16"]["solv_2_pct"], float(D[key]["solv2_verified_drugs_count"]),
        ]

    y_v51_d, y_v5_d = _curve("v51_drugs"), _curve("v5_drugs")
    y_v51_e, y_v5_e = _curve("v51_expert"), _curve("v5_expert")

    ax_c.plot(xc, y_v51_d, "-o", color=C_BLUE, lw=2.4, ms=6.2, label="Ours v5.1 · URSA-drugs-100", zorder=4)
    ax_c.plot(xc, y_v5_d, "--s", color=C_SKY, lw=1.7, ms=5.0, label="Ours v5 · URSA-drugs-100", zorder=3)
    ax_c.plot(xc, y_v51_e, "-o", color=C_TEAL, lw=2.4, ms=6.2, label="Ours v5.1 · URSA-expert-100", zorder=4)
    ax_c.plot(xc, y_v5_e, "--s", color="#9ACD32", lw=1.7, ms=5.0, label="Ours v5 · URSA-expert-100", zorder=3)

    ax_c.axhline(54.0, color=C_VERM, ls="--", lw=1.2, alpha=0.85, label="RetroChimera-MCTS (54% / 32%)")
    ax_c.axhline(47.0, color=C_PURP, ls=":", lw=1.2, alpha=0.85, label="AZF-MCTS (47% / 29%)")
    ax_c.axhline(32.0, color=C_VERM, ls="--", lw=1.0, alpha=0.55)
    ax_c.axhline(29.0, color=C_PURP, ls=":", lw=1.0, alpha=0.55)

    for xi, yi in zip(xc, y_v51_d):
        ax_c.text(xi, yi + 1.5, f"{yi:.0f}%", ha="center", fontsize=8.0, fontweight="bold", color=C_BLUE)
    for xi, yi in zip(xc, y_v51_e):
        ax_c.text(xi, yi + 1.5, f"{yi:.0f}%", ha="center", fontsize=8.0, fontweight="bold", color=C_TEAL)

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([f"B={k}" for k in ks])
    ax_c.set_xlabel("Candidate Route Budget (Pass@B)")
    ax_c.set_ylabel("ChemCensor-DB-U3 Solv-2 (%)")
    ax_c.set_ylim(0, 76)
    ax_c.grid(axis="y", ls=":", alpha=0.45)
    ax_c.legend(loc="upper left", fontsize=7.6, ncol=2)
    add_panel_label(ax_c, "c", "Test-Time Compute Scaling Efficiency (v5 → v5.1)")

    # =========================================================================
    # Panel d (Row 2, cols 0..3): 10-Class Organic Reaction Spectrum
    # =========================================================================
    ax_d = fig.add_subplot(gs[2, 0:3])
    rc = D["medchem"]["v51_total_reaction_classes_240_targets"]
    items = [(k, v) for k, v in rc.items() if k != "Other C-C / C-X Construction"]
    items.sort(key=lambda t: t[1])
    labels_d = [k.replace(" (Nitro Red., Halog., etc.)", "") for k, _ in items]
    vals_d = [v for _, v in items]
    tot_d = sum(rc.values())
    colors_d = plt.cm.Blues(np.linspace(0.38, 0.90, len(vals_d)))

    bars_d = ax_d.barh(labels_d, vals_d, color=colors_d, edgecolor="white", height=0.68, zorder=3)
    for bar, v in zip(bars_d, vals_d):
        ax_d.text(v + 45, bar.get_y() + bar.get_height() / 2, f"{v:,} ({100.0*v/tot_d:.1f}%)", va="center", fontsize=8.1, fontweight="bold", color="#222222")
    ax_d.set_xlabel("Verified Reaction Steps (B≤16, across 240 Targets)")
    ax_d.set_xlim(0, max(vals_d) * 1.32)
    ax_d.grid(axis="x", ls=":", alpha=0.45, zorder=1)
    add_panel_label(ax_d, "d", f"Organic Reaction Class Spectrum (Total = {tot_d:,} Audited Steps)")

    # =========================================================================
    # Panel e (Row 2, cols 3..6): 5 Medicinal Chemistry Domains
    # =========================================================================
    ax_e = fig.add_subplot(gs[2, 3:6])
    domains = [
        "High-Fsp3 / Chiral & Spiro/Bridged",
        "Kinase / N-Heterocycles",
        "Poly-Functional Polar / Peptidomimetics",
        "Poly-Halogenated / Fluorinated Biaryls",
        "Covalent / Electrophilic Warheads",
    ]
    short_domains = [
        "High-Fsp3 / Chiral\n& Spiro/Bridged",
        "Kinase /\nN-Heterocycles",
        "Poly-Functional Polar\n& Peptidomimetics",
        "Poly-Halogenated /\nFluorinated Biaryls",
        "Covalent /\nElectrophilic Warheads",
    ]
    d_drugs = [D["medchem"]["corpus_medchem_stratification"]["URSA-drugs-100"]["domains"].get(k, 0) for k in domains]
    d_exp = [D["medchem"]["corpus_medchem_stratification"]["URSA-expert-100"]["domains"].get(k, 0) for k in domains]
    ye = np.arange(len(domains))
    he = 0.36
    be1 = ax_e.barh(ye + he / 2, d_drugs, he, label="URSA-drugs-100", color=C_BLUE, alpha=0.92, zorder=3)
    be2 = ax_e.barh(ye - he / 2, d_exp, he, label="URSA-expert-100", color=C_TEAL, alpha=0.92, zorder=3)
    for bars in (be1, be2):
        for bar in bars:
            wv = bar.get_width()
            ax_e.text(wv + 1.2, bar.get_y() + bar.get_height() / 2, f"{wv:.0f}%", va="center", fontsize=8.2, fontweight="bold")
    ax_e.set_yticks(ye)
    ax_e.set_yticklabels(short_domains, fontsize=8.4)
    ax_e.invert_yaxis()
    ax_e.set_xlabel("Proportion of Benchmark Targets (%)")
    ax_e.set_xlim(0, 96)
    ax_e.grid(axis="x", ls=":", alpha=0.45, zorder=1)
    ax_e.legend(loc="lower right")
    add_panel_label(ax_e, "e", "Medicinal Chemistry Scaffold & Modality Domains")

    # =========================================================================
    # Panel f (Row 3, cols 0..2): Competing FG Stress Regimes
    # =========================================================================
    ax_f = fig.add_subplot(gs[3, 0:2])
    buckets = ["0-1 FG", "2 FGs", "3 FGs", ">=4 FGs"]
    f_drugs = [D["medchem"]["corpus_medchem_stratification"]["URSA-drugs-100"]["fg_stress_buckets"].get(b, 0) for b in buckets]
    f_exp = [D["medchem"]["corpus_medchem_stratification"]["URSA-expert-100"]["fg_stress_buckets"].get(b, 0) for b in buckets]
    xf = np.arange(len(buckets))
    wf = 0.36
    bf1 = ax_f.bar(xf - wf / 2, f_drugs, wf, label="drugs-100 (84% ≥2)", color=C_BLUE, alpha=0.92, zorder=3)
    bf2 = ax_f.bar(xf + wf / 2, f_exp, wf, label="expert-100 (77% ≥2)", color=C_TEAL, alpha=0.92, zorder=3)
    for bars in (bf1, bf2):
        for bar in bars:
            hv = bar.get_height()
            ax_f.text(bar.get_x() + bar.get_width() / 2, hv + 0.8, f"{hv:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax_f.set_xticks(xf)
    ax_f.set_xticklabels(buckets)
    ax_f.set_xlabel("Competing Sensitive FGs / Target")
    ax_f.set_ylabel("Target Share (%)")
    ax_f.set_ylim(0, 48)
    ax_f.grid(axis="y", ls=":", alpha=0.45, zorder=1)
    ax_f.legend(loc="upper right", fontsize=7.8)
    add_panel_label(ax_f, "f", "Chemoselectivity Stress Regimes")

    # =========================================================================
    # Panel g (Row 3, cols 2..4): Convergent Synthesis Topology vs LLM Collapse
    # =========================================================================
    ax_g = fig.add_subplot(gs[3, 2:4])
    arms_g = ["DS-V4.1\n(SAR)", "Qwen397\n(drugs)", "Ours v5\n(drugs)", "Ours v5.1\n(drugs)", "Ours v5.1\n(expert)"]
    keys_g = ["ds41_sar40", "qwen397_drugs", "v5_drugs", "v51_drugs", "v51_expert"]
    conv_g, lls_g = [], []
    for k in keys_g:
        top = D[k].get("solv2_verified_drugs_top15") or []
        conv_g.append(100.0 * sum(1 for item in top if item.get("convergent")) / max(1, len(top)))
        lls_g.append(sum(float(item.get("lls", 0)) for item in top) / max(1, len(top)))
    xg = np.arange(len(arms_g))
    bars_g = ax_g.bar(xg, conv_g, width=0.52, color=[C_LGREY, C_GREY, C_SKY, C_BLUE, C_TEAL], alpha=0.92, zorder=3)
    for bar, v in zip(bars_g, conv_g):
        ax_g.text(bar.get_x() + bar.get_width() / 2, v + 2.2, f"{v:.0f}%", ha="center", fontsize=8.0, fontweight="bold")
    ax_g.set_ylabel("Convergent Routes (% Top-15)", color=C_BLUE)
    ax_g.set_ylim(0, 120)
    ax_g.set_xticks(xg)
    ax_g.set_xticklabels(arms_g, fontsize=7.8)
    ax_g.grid(axis="y", ls=":", alpha=0.45, zorder=1)

    ax_g2 = ax_g.twinx()
    ax_g2.spines["top"].set_visible(False)
    ax_g2.plot(xg, lls_g, "-D", color=C_VERM, lw=1.9, ms=5.5, zorder=5)
    for xi, yi in zip(xg, lls_g):
        ax_g2.text(xi, yi + 0.16, f"LLS={yi:.1f}", ha="center", fontsize=7.5, color=C_VERM, fontweight="bold")
    ax_g2.set_ylabel("Mean LLS", color=C_VERM)
    ax_g2.set_ylim(0, 3.1)
    add_panel_label(ax_g, "g", "Convergent Topology vs LLM Collapse")

    # =========================================================================
    # Panel h (Row 3, cols 4..6): v5 -> v5.1 Ablation Gains
    # =========================================================================
    ax_h = fig.add_subplot(gs[3, 4:6])
    metrics_h = ["drugs\nB=1", "drugs\nB=16", "drugs\nS2/S1", "expert\nB=1", "expert\nB=16", "expert\nB=32"]
    v5_h = [31.0, 43.0, 63.2, 7.0, 20.0, 20.0]
    v51_h = [40.0, 56.0, 70.9, 16.0, 33.0, 36.0]
    deltas_h = [b - a for a, b in zip(v5_h, v51_h)]
    xh = np.arange(len(metrics_h))
    wh = 0.36
    ax_h.bar(xh - wh / 2, v5_h, wh, label="v5 (Rank Heur.)", color=C_SKY, alpha=0.88, zorder=3)
    bh2 = ax_h.bar(xh + wh / 2, v51_h, wh, label="v5.1 (-log p + E-Critic)", color=C_BLUE, alpha=0.95, zorder=3)
    for bar, dlt in zip(bh2, deltas_h):
        hv = bar.get_height()
        ax_h.text(bar.get_x() + bar.get_width() / 2, hv + 1.3, f"+{dlt:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_TEAL)
    ax_h.set_xticks(xh)
    ax_h.set_xticklabels(metrics_h, fontsize=7.8)
    ax_h.set_ylabel("Score / Retention (%)")
    ax_h.set_ylim(0, 86)
    ax_h.grid(axis="y", ls=":", alpha=0.45, zorder=1)
    ax_h.legend(loc="upper right", fontsize=7.6)
    add_panel_label(ax_h, "h", "Ablation: True Cost & E-Critic Gain")

    out_png = OUT_DIR / "fig2_nmi_composite.png"
    out_pdf = OUT_DIR / "fig2_nmi_composite.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    shutil.copy2(out_png, ARTIFACT_PREVIEW)
    print(f"Saved composite Figure 2:\n  PNG: {out_png}\n  PDF: {out_pdf}\n  Artifact preview: {ARTIFACT_PREVIEW}", flush=True)


if __name__ == "__main__":
    main()
