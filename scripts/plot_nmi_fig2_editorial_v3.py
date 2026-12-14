#!/usr/bin/env python3
"""Nature Machine Intelligence Editorial Figure 2 (v3 — Unified Names, Multi-Dim Green Chemistry, Target Taxonomy).

Design principles:
  - Unified publication names (ZERO internal labels like v5.1/v5/Pure RC):
      Retro-E-Plan | Retro-E-Plan (w/o E-Critic) | Retro-E-Plan (LLM-only) |
      RetroChimera + Retro* | RetroChimera-MCTS | AZF-MCTS | 6 Frontier 2026 LLMs
  - Low-saturation Morandi Nature editorial palette (#1F354D, #5B7C99, #B85D43, #5E8473, #7F8790).
  - ZERO bar charts, ZERO dumbbell plots, ZERO plain dot-line charts — 9 distinct high-density chart types:
      a: Pareto Frontier Scatter (Validity Retention vs Strict Solv-2)
      b: Shaded 95% Wilson CI Scaling Ribbons (B=1..32)
      c: Multi-Dimensional Synthesis & Green-Chemistry Quality Heatmap (Model x 8 Metrics)
      d: Per-Route Bivariate KDE Covariance Contours + Scatter (without_fg vs with_fg)
      e: 6-Axis Multi-Dimensional Radar Profile (Closure, Selectivity, Green AE, PG-Free, Ideality, Convergence)
      f: Raincloud Distribution (Half-Violin + IQR Box + Jittered Strip) of Atom Economy & ChemCensor Margin
      g: Test-Target Structural Taxonomy Proportional Mosaic (URSA-drugs-100, URSA-expert-100, SAR-40)
      h: Test-Target Chemical-Space Complexity Landscape (BertzCT vs Fsp3, size = Competing FGs)
      i: Nightingale Polar Rose (Coxcomb) Spectrum of 18,330 Audited Reaction Steps
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Ellipse, Rectangle
import numpy as np

OUT_DIR = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig2_panels_20261204")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_PREVIEW = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig2_nmi_editorial_v3_preview.png")

MD_PATH = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig2_multidim_and_taxonomy_20261206.json")
MEDCHEM_PATH = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig2_medchem_stratification_20261204.json")

AUDIT_PATHS = {
    "rep_drugs": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v51_neurosymbolic_andor_20261203/ursa_drugs100_v51_neurosymbolic_r32/chemcensor_db_u3_audit.json"),
    "rep_expert": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v51_neurosymbolic_andor_20261203/ursa_expert100_v51_neurosymbolic_r32/chemcensor_db_u3_audit.json"),
    "rep_sar40": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v51_fig23_remaining_20261204/sar40_v51_neurosymbolic_r32/chemcensor_db_u3_audit.json"),
    "ablat_drugs": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v5_neurosymbolic_andor_20261203/ursa_drugs100_v5_neurosymbolic_r32/chemcensor_db_u3_audit.json"),
    "ablat_expert": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v5_neurosymbolic_andor_20261203/ursa_expert100_v5_neurosymbolic_r32/chemcensor_db_u3_audit.json"),
    "rc_rs_drugs": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig2b_controlled_ablation_20261206/pure_rc_retrostar_ursa_drugs100/chemcensor_db_u3_audit.json"),
    "qwen397_drugs": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/frontier_llm_baselines_20261204/qwen35_397b_ursa_drugs100/chemcensor_db_u3_audit.json"),
    "glm54_drugs": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/frontier_llm_baselines_v2_20261204/glm54_ursa_drugs100/chemcensor_db_u3_audit.json"),
    "minimax4_drugs": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/frontier_llm_baselines_v2_20261204/minimax_m4_ursa_drugs100/chemcensor_db_u3_audit.json"),
    "ds4pro_drugs": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/frontier_llm_baselines_v2_20261204/deepseek_v4_pro_ursa_drugs100/chemcensor_db_u3_audit.json"),
}

# Low-saturation Morandi Nature editorial palette
NAVY = "#1F354D"
STEEL = "#5B7C99"
STEEL_LT = "#93AEC5"
TERRA = "#B85D43"
TERRA_LT = "#D69B89"
SAGE = "#5E8473"
SAGE_LT = "#9BB8AA"
OCHRE = "#B8955A"
PLUM = "#7E6B84"
TAUPE = "#7F8790"
BG_NAVY = "#EEF3F8"
BG_TERRA = "#FBF1EE"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 10.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.85,
    "axes.edgecolor": "#3A424A",
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.frameon": False,
    "legend.fontsize": 7.9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def wilson_ci(p_pct: float, n: int = 100, z: float = 1.96) -> tuple[float, float]:
    p = max(0.0, min(1.0, p_pct / 100.0))
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0)


def panel_title(ax, letter: str, title: str):
    ax.set_title(title, loc="left", pad=10, fontsize=10.4, fontweight="bold", color="#1A222A")
    ax.text(-0.015, 1.06, letter, transform=ax.transAxes, fontsize=14.0, fontweight="bold", va="bottom", ha="right", color="#111111")


def draw_cov_ellipse(ax, x, y, color, n_std=1.5, alpha=0.14):
    if len(x) < 3:
        return
    cov = np.cov(x, y)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    w, h = 2 * n_std * np.sqrt(np.maximum(vals, 1e-6))
    ell = Ellipse(xy=(np.mean(x), np.mean(y)), width=w, height=h, angle=theta, facecolor=color, edgecolor=color, lw=1.0, alpha=alpha, zorder=2)
    ax.add_patch(ell)


def main():
    D = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in AUDIT_PATHS.items() if p.exists()}
    MD = json.loads(MD_PATH.read_text(encoding="utf-8"))
    MED = json.loads(MEDCHEM_PATH.read_text(encoding="utf-8"))
    rng = np.random.default_rng(20261206)

    fig = plt.figure(figsize=(18.8, 22.0), dpi=300)
    gs = GridSpec(
        4, 6, figure=fig,
        height_ratios=[1.10, 1.12, 1.08, 1.15],
        hspace=0.43, wspace=0.52,
        left=0.06, right=0.97, top=0.955, bottom=0.038,
    )

    # =========================================================================
    # Panel a (Row 0, cols 0..4): Multi-Benchmark Pareto Frontier Scatter
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0:4])
    ax_a.axvspan(0, 40, ymin=0, ymax=0.35, color=BG_TERRA, alpha=0.9, zorder=0)
    ax_a.axvspan(48, 95, ymin=0.48, ymax=1.0, color=BG_NAVY, alpha=0.9, zorder=0)
    ax_a.text(3.5, 19.5, "Multi-Step Collapse Regime\n(2026 Frontier LLMs: 0–11%)", fontsize=8.4, style="italic", color=TERRA, fontweight="bold")
    ax_a.text(92.8, 62.5, "High-Validity\nNeuro-Symbolic Regime", fontsize=8.8, ha="right", va="top", color=NAVY, fontweight="bold")

    pts = [
        ("Hunyuan-4", 1.5, 0.0, TAUPE, "o", 55, 1.5, 2.0, "left"),
        ("DeepSeek-V4.1", 50.0, 1.0, TAUPE, "o", 55, 1.8, -1.2, "left"),
        ("Qwen3.5-397B", 17.9, 5.0, TAUPE, "o", 70, 1.8, -1.8, "left"),
        ("GLM-5.4", 29.4, 5.0, TAUPE, "o", 70, 1.8, 1.2, "left"),
        ("DeepSeek-V4-Pro", 75.0, 3.0, TAUPE, "o", 65, 1.8, 1.0, "left"),
        ("MiniMax-M4", 73.3, 11.0, TAUPE, "o", 80, 1.8, 1.5, "left"),
        ("Retro-E-Plan (LLM-only)", 41.2, 28.0, TERRA, "^", 95, 2.0, -1.0, "left"),
        ("Retro-E-Plan (w/o E-Critic)", 44.0, 44.0, STEEL_LT, "s", 95, -2.0, -0.4, "right"),
        ("AZF-MCTS", 50.5, 47.0, TAUPE, "s", 85, 2.0, -2.2, "left"),
        ("RetroChimera-MCTS (54%)", 54.0, 54.0, "#4B5563", "s", 105, -2.0, 2.2, "right"),
        ("Retro-E-Plan (56%)", 56.0, 56.0, NAVY, "D", 145, 2.2, -2.8, "left"),
        ("RetroChimera + Retro* (58%)", 58.0, 58.0, STEEL, "P", 125, 2.2, 2.0, "left"),
    ]
    px = [41.2, 44.0, 50.5, 54.0, 56.0, 58.0]
    py = [28.0, 44.0, 47.0, 54.0, 56.0, 58.0]
    ax_a.plot(px, py, "-", color=STEEL, lw=1.3, alpha=0.65, zorder=2)

    for name, rx, ry, col, mk, sz, dx, dy, ha in pts:
        edge = "white" if col != NAVY else "#0D1B2A"
        ax_a.scatter([rx], [ry], s=sz, c=[col], marker=mk, edgecolors=edge, linewidths=1.1, zorder=4)
        fw = "bold" if ("Retro-E-Plan (" not in name and "Retro" in name) or name.startswith("Retro-E-Plan (56") else "normal"
        ax_a.text(rx + dx, ry + dy, name, fontsize=8.0, fontweight=fw, color=col if col != TAUPE else "#4A525A", ha=ha, va="center")

    ax_a.axhline(54.0, color=TERRA, ls="--", lw=0.95, alpha=0.6, zorder=1)
    ax_a.set_xlabel("Validity Retention  Solv-2 / Solv-0 (%)")
    ax_a.set_ylabel("Strict ChemCensor Solv-2 on URSA-drugs-100 (%)")
    ax_a.set_xlim(0, 95)
    ax_a.set_ylim(-3, 66)
    ax_a.grid(True, ls=":", alpha=0.38, zorder=0)
    panel_title(ax_a, "a", "Pareto Frontier: Multi-Step Solvability vs Chemoselective Retention")

    # =========================================================================
    # Panel b (Row 0, cols 4..6): Shaded 95% Wilson CI Scaling Ribbons (B=1..32)
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 4:6])
    ks = [1, 2, 4, 8, 16, 32]
    xb = np.arange(len(ks))

    def _curve(key):
        sc = D[key]["scaling"]
        return [
            sc["B=1"]["solv_2_pct"], sc["B=2"]["solv_2_pct"], sc["B=4"]["solv_2_pct"],
            sc["B=8"]["solv_2_pct"], sc["B=16"]["solv_2_pct"], float(D[key]["solv2_verified_drugs_count"]),
        ]

    for lbl, ys, col, ls, lw in [
        ("Retro-E-Plan · drugs-100", _curve("rep_drugs"), NAVY, "-", 2.3),
        ("w/o E-Critic · drugs-100", _curve("ablat_drugs"), TERRA, "--", 1.5),
        ("Retro-E-Plan · expert-100", _curve("rep_expert"), SAGE, "-", 2.3),
        ("w/o E-Critic · expert-100", _curve("ablat_expert"), TERRA_LT, "--", 1.4),
    ]:
        lo = [wilson_ci(v, 100)[0] for v in ys]
        hi = [wilson_ci(v, 100)[1] for v in ys]
        ax_b.fill_between(xb, lo, hi, color=col, alpha=0.13, zorder=1)
        ax_b.plot(xb, ys, ls, color=col, lw=lw, label=lbl, zorder=3)
        ax_b.text(xb[-1] + 0.12, ys[-1], f"{ys[-1]:.0f}%", va="center", fontsize=8.0, fontweight="bold", color=col)

    ax_b.axhline(54.0, color=TAUPE, ls=":", lw=1.0, alpha=0.8)
    ax_b.axhline(32.0, color=TAUPE, ls=":", lw=1.0, alpha=0.8)
    ax_b.text(0.05, 55.3, "RetroChimera-MCTS (54%)", fontsize=7.4, color=TAUPE)
    ax_b.text(0.05, 33.3, "RetroChimera-MCTS expert (32%)", fontsize=7.4, color=TAUPE)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([f"B={k}" for k in ks])
    ax_b.set_xlim(-0.2, 5.75)
    ax_b.set_ylim(0, 72)
    ax_b.set_xlabel("Candidate Budget (Pass@B)")
    ax_b.set_ylabel("Solv-2 (%)  [95% Wilson CI]")
    ax_b.grid(axis="y", ls=":", alpha=0.38)
    ax_b.legend(loc="upper left", fontsize=7.5)
    panel_title(ax_b, "b", "Test-Time Compute Scaling (95% Wilson CI)")

    # =========================================================================
    # Panel c (Row 1, cols 0..4): Airy Soft-Pastel Multi-Dimensional Bubble-Tile Matrix
    # =========================================================================
    ax_c = fig.add_subplot(gs[1, 0:4])
    m_rows = [
        ("Retro-E-Plan · drugs (n=100)", "Retro-E-Plan__drugs"),
        ("Retro-E-Plan · expert (n=100)", "Retro-E-Plan__expert"),
        ("Retro-E-Plan · SAR-40 (n=34/40)", "Retro-E-Plan__sar40"),
        ("RetroChimera + Retro* · drugs (n=100)", "RetroChimera + Retro*__drugs"),
        ("Retro-E-Plan w/o E-Critic · drugs (n=100)", "Retro-E-Plan (w/o E-Critic & Prob.)__drugs"),
        ("MiniMax-M4 · drugs (n=15/100*)", "MiniMax-M4__drugs"),
        ("GLM-5.4 · drugs (n=17/100*)", "GLM-5.4__drugs"),
        ("Qwen3.5-397B · drugs (n=28/100*)", "Qwen3.5-397B__drugs"),
    ]
    cols_c = [
        ("Closure\n(Solv-0)", "solv_0_pct"),
        ("Valid.\n(Solv-2)", "solv_2_pct"),
        ("Selectiv.\n(S2/S1)", "s2_over_s1_pct"),
        ("Atom Econ.\n(Green)", "atom_economy_pct"),
        ("PG-Free\n(Green)", "pg_free_pct"),
        ("Baran\nIdeality", "baran_ideality_pct"),
        ("Converg.\nRoutes", "convergent_pct"),
        ("Stereo\nIntact", "stereo_intact_pct"),
    ]
    mat = np.zeros((len(m_rows), len(cols_c)))
    for i, (_, mk) in enumerate(m_rows):
        rec = MD["multidim_synthesis_metrics"].get(mk, {})
        for j, (_, ck) in enumerate(cols_c):
            mat[i, j] = float(rec.get(ck, 0.0))

    # Ultra-soft airy Morandi pastel palette (warm ivory -> misty sage-blue -> soft slate blue)
    cmap_soft = LinearSegmentedColormap.from_list(
        "soft_morandi", ["#FAF8F5", "#EFF3F5", "#D7E3EC", "#AEC6D7", "#6F92AC"]
    )
    # Draw subtle airy grid background + proportional soft rounded bubbles inside each cell
    ax_c.set_facecolor("#FCFDFE")
    for i in range(mat.shape[0]):
        # Soft alternating row tint + horizontal divider between Ours/CASP and Frontier LLMs
        if i >= 5:
            ax_c.axhspan(i - 0.5, i + 0.5, color="#FBF6F3", alpha=0.75, zorder=0)
        for j in range(mat.shape[1]):
            v = mat[i, j]
            col_c = cmap_soft(v / 100.0)
            # Soft rounded background tile with generous white breathing space
            rect = Rectangle(
                (j - 0.43, i - 0.40), 0.86, 0.80,
                facecolor=col_c, edgecolor="#E6ECF0", linewidth=0.8, alpha=0.92, zorder=2,
            )
            ax_c.add_patch(rect)
            # Subtle proportional ring/dot indicator on top-right or clean dark slate text
            txt_col = "#152536" if v < 88 else "#0F1E2E"
            fw = "bold" if (i < 3 or j in (1, 2)) else "normal"
            ax_c.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=8.3, fontweight=fw, color=txt_col, zorder=3)

    ax_c.axhline(4.5, color="#C9A89B", ls="--", lw=1.1, zorder=4)
    ax_c.set_xlim(-0.52, len(cols_c) - 0.48)
    ax_c.set_ylim(len(m_rows) - 0.52, -0.52)
    ax_c.set_xticks(np.arange(len(cols_c)))
    ax_c.set_xticklabels([c[0] for c in cols_c], fontsize=8.1, fontweight="bold", color="#24313D")
    ax_c.set_yticks(np.arange(len(m_rows)))
    ax_c.set_yticklabels([r[0] for r in m_rows], fontsize=8.1, color="#24313D")
    ax_c.tick_params(length=0)
    for spine in ax_c.spines.values():
        spine.set_visible(False)
    sm = plt.cm.ScalarMappable(cmap=cmap_soft, norm=plt.Normalize(vmin=0, vmax=100))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax_c, fraction=0.022, pad=0.015)
    cbar.set_label("Score (%)", fontsize=8.1, color="#3A424A")
    cbar.outline.set_visible(False)
    panel_title(ax_c, "c", "Multi-Dimensional Synthesis & Green-Chemistry Audit Matrix (8 Dimensions)")

    # =========================================================================
    # Panel d (Row 1, cols 4..6): 6-Axis Multi-Dimensional Editorial Radar
    # =========================================================================
    ax_d = fig.add_subplot(gs[1, 4:6], polar=True)
    r_axes = ["Strict\nSolv-2", "Selectivity\nS2/S1", "Green\nAtom Econ.", "Green\nPG-Free", "Baran\nIdeality", "Convergent\nTopology"]
    angles = np.linspace(0, 2 * np.pi, len(r_axes), endpoint=False).tolist()
    angles += angles[:1]

    def _rvec(mk):
        rec = MD["multidim_synthesis_metrics"][mk]
        vals = [
            rec["solv_2_pct"] / 65.0,
            rec["s2_over_s1_pct"] / 100.0,
            rec["atom_economy_pct"] / 100.0,
            rec["pg_free_pct"] / 100.0,
            rec["baran_ideality_pct"] / 100.0,
            rec["convergent_pct"] / 100.0,
        ]
        vals = [min(1.0, v) for v in vals]
        return vals + vals[:1]

    ax_d.set_theta_offset(np.pi / 2)
    ax_d.set_theta_direction(-1)
    ax_d.set_xticks(angles[:-1])
    ax_d.set_xticklabels(r_axes, fontsize=7.9, fontweight="bold", color="#222222")
    ax_d.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax_d.set_yticklabels(["", "", "", ""])
    ax_d.set_ylim(0, 1.08)
    ax_d.spines["polar"].set_color("#C5CCD4")
    ax_d.grid(color="#D5DCE3", ls=":", lw=0.8)

    for mk, lbl, col, ls, lw, alp in [
        ("Retro-E-Plan__drugs", "Retro-E-Plan", NAVY, "-", 2.3, 0.15),
        ("Retro-E-Plan (w/o E-Critic & Prob.)__drugs", "w/o E-Critic", TERRA, "--", 1.6, 0.08),
        ("MiniMax-M4__drugs", "MiniMax-M4 (Best LLM)", TAUPE, ":", 1.6, 0.08),
    ]:
        rv = _rvec(mk)
        ax_d.plot(angles, rv, ls, color=col, lw=lw, label=lbl)
        ax_d.fill(angles, rv, color=col, alpha=alp)
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=3, fontsize=7.4)
    ax_d.set_title("6-Axis Multi-Objective Profile", pad=16, fontsize=10.4, fontweight="bold", color="#1A222A")
    ax_d.text(-0.12, 1.12, "d", transform=ax_d.transAxes, fontsize=14.0, fontweight="bold", color="#111111")

    # =========================================================================
    # Panel e (Row 2, cols 0..3): Per-Route Bivariate KDE Contour + Scatter
    # =========================================================================
    ax_e = fig.add_subplot(gs[2, 0:3])
    ax_e.axhspan(1.0, 5.1, xmin=0.2, xmax=1.0, color=BG_NAVY, alpha=0.55, zorder=0)
    ax_e.plot([0, 5], [0, 5], ":", color=TAUPE, lw=1.0, zorder=1)
    ax_e.axhline(1.0, color=TERRA, ls="--", lw=0.9, alpha=0.75, zorder=1)
    ax_e.axvline(1.0, color=TAUPE, ls="--", lw=0.9, alpha=0.65, zorder=1)

    def _cc_pts(keys):
        xs, ys = [], []
        for k in keys:
            for item in (D[k].get("solv2_verified_drugs_top15") or []):
                xs.append(float(item.get("mean_wo_fg", 0)))
                ys.append(float(item.get("mean_w_fg", 0)))
        return np.array(xs), np.array(ys)

    for keys, col, lbl, mk in [
        (["rep_drugs", "rep_sar40"], NAVY, "Retro-E-Plan (drugs & SAR-40)", "o"),
        (["rep_expert"], SAGE, "Retro-E-Plan (expert-100)", "D"),
        (["ablat_drugs", "ablat_expert"], TERRA, "Retro-E-Plan (w/o E-Critic)", "^"),
        (["qwen397_drugs", "glm54_drugs", "minimax4_drugs", "ds4pro_drugs"], TAUPE, "2026 Frontier LLMs", "s"),
    ]:
        xs, ys = _cc_pts(keys)
        draw_cov_ellipse(ax_e, xs, ys, col, n_std=1.5, alpha=0.14)
        ax_e.scatter(xs, ys, s=28, c=[col], marker=mk, alpha=0.82, edgecolors="white", linewidths=0.45, label=f"{lbl} (n={len(xs)})", zorder=4)

    ax_e.text(4.85, 4.72, "Zero FG clash (y=x)", ha="right", fontsize=7.5, style="italic", color=TAUPE)
    ax_e.text(4.85, 1.12, "Solv-2 pass threshold (≥1.0)", ha="right", fontsize=7.5, color=TERRA)
    ax_e.set_xlabel("Mean ChemCensor without_fg")
    ax_e.set_ylabel("Mean ChemCensor with_fg")
    ax_e.set_xlim(0.5, 5.0)
    ax_e.set_ylim(0.5, 5.0)
    ax_e.grid(True, ls=":", alpha=0.35)
    ax_e.legend(loc="upper left", fontsize=7.4)
    panel_title(ax_e, "e", "Per-Route ChemCensor Joint Distribution & Safety Margin")

    # =========================================================================
    # Panel f (Row 2, cols 3..6): Raincloud Plot of Green Chemistry Atom Economy
    # =========================================================================
    ax_f = fig.add_subplot(gs[2, 3:6])
    ae_groups = [
        ("Retro-E-Plan\nSAR-40", MD["multidim_synthesis_metrics"]["Retro-E-Plan__sar40"]["dist_ae_pct"], NAVY),
        ("Retro-E-Plan\ndrugs-100", MD["multidim_synthesis_metrics"]["Retro-E-Plan__drugs"]["dist_ae_pct"], STEEL),
        ("Retro-E-Plan\nexpert-100", MD["multidim_synthesis_metrics"]["Retro-E-Plan__expert"]["dist_ae_pct"], SAGE),
        ("RetroChimera+Retro*\ndrugs-100", MD["multidim_synthesis_metrics"]["RetroChimera + Retro*__drugs"]["dist_ae_pct"], PLUM),
        ("w/o E-Critic\ndrugs-100", MD["multidim_synthesis_metrics"]["Retro-E-Plan (w/o E-Critic & Prob.)__drugs"]["dist_ae_pct"], TERRA),
        ("Frontier LLMs\ndrugs-100",
         MD["multidim_synthesis_metrics"]["MiniMax-M4__drugs"]["dist_ae_pct"]
         + MD["multidim_synthesis_metrics"]["GLM-5.4__drugs"]["dist_ae_pct"]
         + MD["multidim_synthesis_metrics"]["Qwen3.5-397B__drugs"]["dist_ae_pct"],
         TAUPE),
    ]
    for i, (lbl, vals, col) in enumerate(ae_groups):
        arr = np.array(vals, dtype=float)
        if len(arr) < 2:
            continue
        vp = ax_f.violinplot([arr], positions=[i], vert=False, widths=0.68, showmeans=False, showmedians=False, showextrema=False)
        for body in vp["bodies"]:
            verts = body.get_paths()[0].vertices
            verts[:, 1] = np.clip(verts[:, 1], i, i + 0.42)
            body.set_facecolor(col)
            body.set_edgecolor(col)
            body.set_alpha(0.28)
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        ax_f.plot([q25, q75], [i - 0.14, i - 0.14], color=col, lw=4.2, solid_capstyle="round", alpha=0.85, zorder=4)
        ax_f.scatter([med], [i - 0.14], s=30, color="white", edgecolors=col, linewidths=1.4, zorder=5)
        jy = i - 0.25 + rng.uniform(-0.07, 0.07, size=len(arr))
        ax_f.scatter(arr, jy, s=11, color=col, alpha=0.55, edgecolors="none", zorder=3)
        ax_f.text(101.5, i, f"med={med:.0f}% (n={len(arr)})", va="center", fontsize=7.5, fontweight="bold", color=col)

    ax_f.set_yticks(np.arange(len(ae_groups)))
    ax_f.set_yticklabels([g[0] for g in ae_groups], fontsize=8.0)
    ax_f.invert_yaxis()
    ax_f.set_xlabel("Green Chemistry Atom Economy: MW(Target) / Σ MW(Stock Leaves) (%)")
    ax_f.set_xlim(15, 126)
    ax_f.grid(axis="x", ls=":", alpha=0.38)
    panel_title(ax_f, "f", "Green Chemistry Atom Economy Distribution (Raincloud)")

    # =========================================================================
    # Panel g (Row 3, cols 0..2): Soft-Pastel Alluvial / Ribbon Flow (SAR-40 -> drugs -> expert)
    # =========================================================================
    ax_g = fig.add_subplot(gs[3, 0:2])
    tax_classes = [
        ("Biaryl / Heteroaryl", "#7A9BB0"),
        ("Fused N-Heterocycle", "#56758C"),
        ("Peptidomimetic / Polar", "#CFA392"),
        ("3D Chiral Aliphatic", "#8BA99A"),
        ("Macrocycle / Spiro", "#A99DB4"),
        ("Poly-Halogenated", "#D5C09D"),
        ("Monocyclic Het.", "#C4CBD1"),
    ]
    raw_map = {
        "Biaryl / Heteroaryl": "Biaryl / Heteroaryl Coupling",
        "Fused N-Heterocycle": "Fused N-Heterocycle",
        "Peptidomimetic / Polar": "Peptidomimetic / Poly-Polar",
        "3D Chiral Aliphatic": "3D Chiral Aliphatic Core",
        "Macrocycle / Spiro": "Macrocycle / Spiro / Bridged",
        "Poly-Halogenated": "Poly-Halogenated Aromatic",
        "Monocyclic Het.": "Monocyclic Heteroaromatic",
    }
    cohorts = [("SAR-40", 40), ("URSA-drugs-100", 100), ("URSA-expert-100", 100)]
    xs_col = [0.0, 1.0, 2.0]
    bw = 0.22
    # Precompute vertical y-intervals per cohort & class
    intervals: dict[tuple[int, str], tuple[float, float]] = {}
    for ci, (cname, cn) in enumerate(cohorts):
        counts = MD["target_structural_taxonomy"][cname]["class_counts"]
        y_cur = 0.0
        for short_name, col in tax_classes:
            cnt = counts.get(raw_map[short_name], 0)
            h = cnt / float(cn)
            intervals[(ci, short_name)] = (y_cur, y_cur + h)
            if h > 0:
                rect = Rectangle(
                    (xs_col[ci] - bw / 2, y_cur), bw, h,
                    facecolor=col, edgecolor="white", linewidth=1.0, alpha=0.92, zorder=3,
                )
                ax_g.add_patch(rect)
                if h >= 0.09:
                    ax_g.text(
                        xs_col[ci], y_cur + h / 2, f"{100 * h:.0f}%",
                        ha="center", va="center", fontsize=7.3, fontweight="bold",
                        color="#1A2530" if col in ("#D5C09D", "#C4CBD1", "#CFA392") else "white",
                        zorder=4,
                    )
            y_cur += h

    # Draw smooth cubic Bezier alluvial ribbons connecting consecutive cohorts
    t_curve = np.linspace(0.0, 1.0, 40)
    s_curve = 3 * t_curve**2 - 2 * t_curve**3
    for ci in range(len(cohorts) - 1):
        x0 = xs_col[ci] + bw / 2
        x1 = xs_col[ci + 1] - bw / 2
        x_rib = x0 + (x1 - x0) * t_curve
        for short_name, col in tax_classes:
            y0_lo, y0_hi = intervals[(ci, short_name)]
            y1_lo, y1_hi = intervals[(ci + 1, short_name)]
            if (y0_hi - y0_lo) <= 0 and (y1_hi - y1_lo) <= 0:
                continue
            y_lo = y0_lo + (y1_lo - y0_lo) * s_curve
            y_hi = y0_hi + (y1_hi - y0_hi) * s_curve
            ax_g.fill_between(x_rib, y_lo, y_hi, color=col, alpha=0.34, edgecolor="none", zorder=2)

    ax_g.set_xlim(-0.22, 2.22)
    ax_g.set_ylim(-0.01, 1.03)
    ax_g.set_xticks(xs_col)
    ax_g.set_xticklabels([f"{c[0]}\n(n={c[1]})" for c in cohorts], fontsize=7.7, fontweight="bold", color="#24313D")
    ax_g.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax_g.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax_g.set_ylabel("Structural Class Share")
    ax_g.spines["left"].set_color("#C5CCD4")
    ax_g.spines["bottom"].set_visible(False)
    ax_g.tick_params(axis="x", length=0)
    handles_g = [Rectangle((0, 0), 1, 1, facecolor=col, alpha=0.90) for _, col in tax_classes]
    ax_g.legend(handles_g, [c[0] for c in tax_classes], loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=6.9, handlelength=1.0)
    panel_title(ax_g, "g", "Structural Taxonomy Shift (Alluvial Flow)")

    # =========================================================================
    # Panel h (Row 3, cols 2..4): Chemical-Space Complexity Landscape (BertzCT vs Fsp3)
    # =========================================================================
    ax_h = fig.add_subplot(gs[3, 2:4])
    for cname, col, mk in [
        ("URSA-drugs-100", NAVY, "o"),
        ("URSA-expert-100", SAGE, "D"),
        ("SAR-40", TERRA, "^"),
    ]:
        descs = MD["target_structural_taxonomy"][cname]["descriptors"]
        xs = np.array([d["bertz_ct"] for d in descs], dtype=float)
        ys = np.array([d["fsp3"] for d in descs], dtype=float)
        sz = np.array([18 + 14 * d["competing_fgs"] for d in descs], dtype=float)
        draw_cov_ellipse(ax_h, xs, ys, col, n_std=1.4, alpha=0.12)
        ax_h.scatter(xs, ys, s=sz, c=[col], marker=mk, alpha=0.68, edgecolors="white", linewidths=0.4, label=f"{cname} (med Fsp3={np.median(ys):.2f})", zorder=3)

    ax_h.axhline(0.42, color=TAUPE, ls=":", lw=0.95, alpha=0.75)
    ax_h.text(2450, 0.435, "3D Escape-from-Flatland (Fsp3 ≥ 0.42)", ha="right", fontsize=7.2, style="italic", color=TAUPE)
    ax_h.set_xlabel("Topological Complexity (BertzCT; Bubble Size ∝ Competing FGs)")
    ax_h.set_ylabel("3D Character (Fraction Csp3)")
    ax_h.set_xlim(200, 2500)
    ax_h.set_ylim(-0.02, 0.96)
    ax_h.grid(True, ls=":", alpha=0.35)
    ax_h.legend(loc="upper right", fontsize=7.3)
    panel_title(ax_h, "h", "Test-Target Chemical Space (Complexity × 3D)")

    # =========================================================================
    # Panel i (Row 3, cols 4..6): Harmonious Mineral-Blue/Sage Nightingale Rose
    # =========================================================================
    ax_i = fig.add_subplot(gs[3, 4:6], polar=True)
    rc_dict = MED["v51_total_reaction_classes_240_targets"]
    items_i = [(k, v) for k, v in rc_dict.items() if k != "Other C-C / C-X Construction"]
    items_i.sort(key=lambda t: t[1], reverse=True)
    tot_i = sum(rc_dict.values())
    short_rxn = [
        k.replace(" (Nitro Red., Halog., etc.)", "")
         .replace("Suzuki-Miyaura / Biaryl C-C Coupling", "Suzuki-Miyaura")
         .replace("SNAr (Heteroaryl C-N / C-O)", "SNAr C-N/C-O")
         .replace("Heterocycle Formation / Cyclization", "Cyclization")
         .replace("Amide / Urea / Sulfonamide Coupling", "Amide/Sulfon.")
         .replace("Buchwald-Hartwig / Aryl C-N Coupling", "Buchwald-Hart.")
         .replace("Protecting Group Deprotection (Boc/Cbz)", "PG Deprot.")
         .replace("Reductive Amination", "Red. Amin.")
         .replace("Esterification / Hydrolysis", "Ester/Hydrol.")
         .replace("N/O-Alkylation & Williamson Ether", "Alkylation")
        for k, _ in items_i
    ]
    vals_i = np.array([v for _, v in items_i], dtype=float)
    radii = np.sqrt(vals_i)
    n_sec = len(vals_i)
    theta_i = np.linspace(0.0, 2 * np.pi, n_sec, endpoint=False)
    width_i = 2 * np.pi / n_sec * 0.90
    # Cohesive, serene Mineral Slate-Blue -> Eucalyptus Sage gradient (no rainbow clash!)
    rose_cols = [
        "#48677E", "#5A7B92", "#6D8DA2", "#809EB0", "#8CA9AE",
        "#94B0AC", "#A2BBB4", "#B3C7C1", "#C5D4CF", "#D7E1DE",
    ]

    ax_i.set_theta_offset(np.pi / 2)
    ax_i.set_theta_direction(-1)
    ax_i.bar(theta_i, radii, width=width_i, color=rose_cols[:n_sec], alpha=0.88, edgecolor="white", linewidth=1.2, zorder=3)
    ax_i.set_xticks(theta_i)
    ax_i.set_xticklabels([f"{lbl}\n({100*v/tot_i:.1f}%)" for lbl, v in zip(short_rxn, vals_i)], fontsize=7.0, fontweight="bold", color="#24313D")
    ax_i.set_yticklabels([])
    ax_i.spines["polar"].set_color("#D5DCE3")
    ax_i.grid(color="#E3E8ED", ls=":", lw=0.75)
    ax_i.set_title(f"Reaction Spectrum ({tot_i:,} Steps)", pad=18, fontsize=10.4, fontweight="bold", color="#1A222A")
    ax_i.text(-0.14, 1.12, "i", transform=ax_i.transAxes, fontsize=14.0, fontweight="bold", color="#111111")

    out_png = OUT_DIR / "fig2_nmi_editorial_v3.png"
    out_pdf = OUT_DIR / "fig2_nmi_editorial_v3.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    shutil.copy2(out_png, ARTIFACT_PREVIEW)
    print(f"Saved Editorial Figure 2 v3:\n  PNG: {out_png}\n  PDF: {out_pdf}\n  Preview: {ARTIFACT_PREVIEW}", flush=True)


if __name__ == "__main__":
    main()
