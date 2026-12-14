#!/usr/bin/env python3
"""Nature Machine Intelligence Editorial Figure 2 (v2 — Low-Saturation Morandi Palette, Rich Statistical Charts).

Matches the exact low-saturation editorial style of figure2_nmi_v19_stats_and_case:
  - Palette: Deep Slate Navy (#1F354D), Dusty Steel Blue (#5B7C99), Muted Terracotta (#B85D43),
             Soft Sage (#6B8E78), Warm Taupe Grey (#8E969E), Editorial Tints (#EEF3F8, #FBF1EE).
  - ZERO crude bar charts, ZERO plain line-dot plots.
  - Rich statistical encodings:
      a: Pareto Frontier Bubble Scatter (Validity Retention vs Strict Solv-2)
      b: Shaded 95% Wilson CI Scaling Ribbons (Pass@B = 1..32)
      c: Multi-Stage Validity-Cliff Slopegraph (Solv-0 -> Solv-1 -> Solv-2)
      d: Per-Route Bivariate KDE Contour + Scatter (ChemCensor without_fg vs with_fg)
      e: 5-Axis Editorial Radar Profile
      f: Raincloud Distribution (Half-Violin + Boxplot + Jittered Strip) of ChemCensor with_fg Margins
      g: Directional Dumbbell / Arrow Shift Plot (v5 -> v5.1 Ablation Gains)
      h: Lollipop Bubble Reaction Spectrum (18,330 Steps) + Paired Dumbbell MedChem/FG Stratification
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Ellipse
import numpy as np

OUT_DIR = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig2_panels_20261204")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_PREVIEW = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig2_nmi_editorial_v2_preview.png")

PATHS = {
    "v51_drugs": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v51_neurosymbolic_andor_20261203/ursa_drugs100_v51_neurosymbolic_r32/chemcensor_db_u3_audit.json"),
    "v51_expert": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v51_neurosymbolic_andor_20261203/ursa_expert100_v51_neurosymbolic_r32/chemcensor_db_u3_audit.json"),
    "v51_sar40": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v51_fig23_remaining_20261204/sar40_v51_neurosymbolic_r32/chemcensor_db_u3_audit.json"),
    "v5_drugs": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v5_neurosymbolic_andor_20261203/ursa_drugs100_v5_neurosymbolic_r32/chemcensor_db_u3_audit.json"),
    "v5_expert": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v5_neurosymbolic_andor_20261203/ursa_expert100_v5_neurosymbolic_r32/chemcensor_db_u3_audit.json"),
    "pure_rc_drugs": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig2b_controlled_ablation_20261206/pure_rc_retrostar_ursa_drugs100/chemcensor_db_u3_audit.json"),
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
    "medchem": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig2_medchem_stratification_20261204.json"),
}
D = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in PATHS.items() if p.exists()}

# Low-saturation Nature / Morandi editorial palette (matching figure2_nmi_v19)
NAVY = "#1F354D"        # Primary: Retro-E-Plan v5.1
STEEL = "#5B7C99"       # Secondary: Expert / Pure RC+Retro*
STEEL_LT = "#93AEC5"    # Light Steel
TERRA = "#B85D43"       # Contrast: v5 / SFT / Plunge
TERRA_LT = "#D69B89"    # Soft Clay
SAGE = "#5E8473"        # Muted Sage (Positive Delta / Convergent)
TAUPE = "#7F8790"       # Frontier LLMs
TAUPE_LT = "#B8BFC7"    # Light Taupe
BG_NAVY = "#EEF3F8"     # High-Validity Shaded Zone
BG_TERRA = "#FBF1EE"    # Illusion of Solvability Shaded Zone

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.85,
    "axes.edgecolor": "#3A424A",
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.frameon": False,
    "legend.fontsize": 8.2,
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
    ax.set_title(title, loc="left", pad=10, fontsize=10.6, fontweight="bold", color="#1A222A")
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
    rng = np.random.default_rng(20261206)
    fig = plt.figure(figsize=(18.2, 21.4), dpi=300)
    gs = GridSpec(
        4, 6, figure=fig,
        height_ratios=[1.12, 1.06, 1.04, 1.12],
        hspace=0.42, wspace=0.52,
        left=0.06, right=0.97, top=0.95, bottom=0.04,
    )

    # =========================================================================
    # Panel a (Row 0, cols 0..4): Pareto Frontier (Validity Retention vs Solv-2)
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0:4])
    ax_a.axvspan(0, 40, ymin=0, ymax=0.35, color=BG_TERRA, alpha=0.9, zorder=0)
    ax_a.axvspan(50, 95, ymin=0.48, ymax=1.0, color=BG_NAVY, alpha=0.9, zorder=0)
    ax_a.text(4.5, 19.5, "Multi-Step Collapse Regime\n(2026 Frontier LLMs: 0–11%)", fontsize=8.5, style="italic", color=TERRA, fontweight="bold")
    ax_a.text(92.5, 62.0, "High-Validity\nNeuro-Symbolic Regime", fontsize=8.8, ha="right", va="top", color=NAVY, fontweight="bold")

    # (name, retention_S2_over_S0_pct, drugs_solv2_pct, color, marker, size, dx, dy, ha)
    pts = [
        ("Hunyuan-4", 1.5, 0.0, TAUPE, "o", 55, 1.5, 2.0, "left"),
        ("DeepSeek-V4.1", 50.0, 1.0, TAUPE, "o", 55, 1.8, -1.2, "left"),
        ("Qwen3.5-397B", 17.9, 5.0, TAUPE, "o", 70, 1.8, -1.8, "left"),
        ("GLM-5.4", 29.4, 5.0, TAUPE, "o", 70, 1.8, 1.2, "left"),
        ("DeepSeek-V4-Pro", 75.0, 3.0, TAUPE, "o", 65, 1.8, 1.0, "left"),
        ("MiniMax-M4", 73.3, 11.0, TAUPE, "o", 80, 1.8, 1.5, "left"),
        ("Pure-8B (RL)", 41.2, 28.0, TERRA, "^", 95, 2.0, -1.0, "left"),
        ("Ours v5", 44.0, 44.0, STEEL_LT, "s", 95, -2.0, -0.4, "right"),
        ("AZF-MCTS (Lit.)", 50.5, 47.0, TAUPE, "s", 85, 2.0, -2.0, "left"),
        ("RetroChimera-MCTS (54%)", 54.0, 54.0, "#4B5563", "s", 105, -2.0, 2.0, "right"),
        ("Ours v5.1 (B=16/32: 56%)", 56.0, 56.0, NAVY, "D", 140, 2.2, -2.6, "left"),
        ("Pure RC+Retro* (58%)", 58.0, 58.0, STEEL, "P", 125, 2.2, 1.8, "left"),
    ]
    # Pareto trajectory curve connecting MCTS -> v5.1 -> RC+Retro*
    px = [41.2, 44.0, 50.5, 54.0, 56.0, 58.0]
    py = [28.0, 44.0, 47.0, 54.0, 56.0, 58.0]
    ax_a.plot(px, py, "-", color=STEEL, lw=1.3, alpha=0.65, zorder=2)

    for name, rx, ry, col, mk, sz, dx, dy, ha in pts:
        edge = "white" if col != NAVY else "#0D1B2A"
        ax_a.scatter([rx], [ry], s=sz, c=[col], marker=mk, edgecolors=edge, linewidths=1.1, zorder=4)
        fw = "bold" if ("Ours" in name or "RetroChimera" in name or "Pure RC" in name) else "normal"
        ax_a.text(rx + dx, ry + dy, name, fontsize=8.1, fontweight=fw, color=col if col != TAUPE else "#4A525A", ha=ha, va="center")

    ax_a.axhline(54.0, color=TERRA, ls="--", lw=0.95, alpha=0.6, zorder=1)
    ax_a.set_xlabel("Validity Retention  Solv-2 / Solv-0 (%)")
    ax_a.set_ylabel("Strict ChemCensor Solv-2 on URSA-drugs-100 (%)")
    ax_a.set_xlim(0, 95)
    ax_a.set_ylim(-3, 66)
    ax_a.grid(True, ls=":", alpha=0.38, zorder=0)
    panel_title(ax_a, "a", "Ending the Multi-Step Validity Cliff: Pareto Frontier (URSA-drugs-100)")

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

    series_b = [
        ("Ours v5.1 · drugs-100", _curve("v51_drugs"), NAVY, "-", 2.3),
        ("Ours v5 · drugs-100", _curve("v5_drugs"), TERRA, "--", 1.6),
        ("Ours v5.1 · expert-100", _curve("v51_expert"), SAGE, "-", 2.3),
        ("Ours v5 · expert-100", _curve("v5_expert"), TERRA_LT, "--", 1.5),
    ]
    for lbl, ys, col, ls, lw in series_b:
        lo = [wilson_ci(v, 100)[0] for v in ys]
        hi = [wilson_ci(v, 100)[1] for v in ys]
        ax_b.fill_between(xb, lo, hi, color=col, alpha=0.12, zorder=1)
        ax_b.plot(xb, ys, ls, color=col, lw=lw, label=lbl, zorder=3)
        ax_b.text(xb[-1] + 0.12, ys[-1], f"{ys[-1]:.0f}%", va="center", fontsize=8.0, fontweight="bold", color=col)

    ax_b.axhline(54.0, color=TAUPE, ls=":", lw=1.0, alpha=0.8)
    ax_b.axhline(32.0, color=TAUPE, ls=":", lw=1.0, alpha=0.8)
    ax_b.text(0.05, 55.2, "RetroChimera-MCTS (54%)", fontsize=7.5, color=TAUPE)
    ax_b.text(0.05, 33.2, "RetroChimera-MCTS expert (32%)", fontsize=7.5, color=TAUPE)

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([f"B={k}" for k in ks])
    ax_b.set_xlim(-0.2, 5.75)
    ax_b.set_ylim(0, 72)
    ax_b.set_xlabel("Candidate Budget (Pass@B)")
    ax_b.set_ylabel("Solv-2 (%)  [95% Wilson CI]")
    ax_b.grid(axis="y", ls=":", alpha=0.38)
    ax_b.legend(loc="upper left", fontsize=7.6)
    panel_title(ax_b, "b", "Test-Time Scaling with 95% Wilson CI")

    # =========================================================================
    # Panel c (Row 1, cols 0..2): 3-Stage Validity-Cliff Slopegraph
    # =========================================================================
    ax_c = fig.add_subplot(gs[1, 0:2])
    stages = [0, 1, 2]
    slopes = [
        ("Ours v5.1 (SAR-40)", [85, 85, 85], NAVY, 2.4, "-"),
        ("GLM-5.4 (SAR-40)", [100, 95, 92.5], TAUPE, 1.5, "--"),
        ("Ours v5.1 (drugs)", [100, 79, 56], STEEL, 2.4, "-"),
        ("Ours v5.1 (expert)", [100, 71, 33], SAGE, 2.2, "-"),
        ("Qwen3.5-397B (drugs)", [28, 6, 5], TERRA, 1.8, "-"),
        ("GLM-5.4 (drugs)", [17, 7, 5], TERRA_LT, 1.5, "-"),
        ("MiniMax-M4 (drugs)", [15, 14, 11], "#A5694F", 1.5, "-"),
    ]
    for lbl, vals, col, lw, ls in slopes:
        ax_c.plot(stages, vals, ls, color=col, lw=lw, zorder=3)
        ax_c.scatter(stages, vals, s=26, color=col, zorder=4)

    # Clean non-overlapping right-side annotations
    right_ann = [
        (92.5, "GLM-5.4 SAR-40: 92.5%", TAUPE),
        (83.5, "Ours v5.1 SAR-40: 85% (0 drop)", NAVY),
        (56.0, "Ours v5.1 drugs: 56%", STEEL),
        (33.0, "Ours v5.1 expert: 33%", SAGE),
        (13.0, "MiniMax-M4 drugs: 11%", "#A5694F"),
        (4.5, "Qwen397 / GLM-5.4 drugs: 5%", TERRA),
    ]
    for yv, txt, col in right_ann:
        ax_c.text(2.07, yv, txt, va="center", fontsize=7.6, fontweight="bold" if "Ours" in txt else "normal", color=col)

    ax_c.set_xticks(stages)
    ax_c.set_xticklabels(["Solv-0\n(Closed)", "Solv-1\n(Core)", "Solv-2\n(Full FG)"])
    ax_c.set_xlim(-0.15, 3.35)
    ax_c.set_ylim(-2, 108)
    ax_c.set_ylabel("Solve Rate (%)")
    ax_c.grid(axis="x", ls="-", alpha=0.22)
    ax_c.grid(axis="y", ls=":", alpha=0.35)
    panel_title(ax_c, "c", "Validity-Cliff Plunge (Solv-0 → Solv-2)")

    # =========================================================================
    # Panel d (Row 1, cols 2..4): Bivariate KDE Contour + Per-Route Audit Scatter
    # =========================================================================
    ax_d = fig.add_subplot(gs[1, 2:4])
    ax_d.axhspan(1.0, 5.2, xmin=0.2, xmax=1.0, color=BG_NAVY, alpha=0.55, zorder=0)
    ax_d.plot([0, 5], [0, 5], ":", color=TAUPE, lw=1.0, zorder=1)
    ax_d.axhline(1.0, color=TERRA, ls="--", lw=0.9, alpha=0.75, zorder=1)
    ax_d.axvline(1.0, color=TAUPE, ls="--", lw=0.9, alpha=0.65, zorder=1)

    def _pts_from(keys):
        xs, ys = [], []
        for k in keys:
            for item in (D[k].get("solv2_verified_drugs_top15") or []):
                xs.append(float(item.get("mean_wo_fg", 0)))
                ys.append(float(item.get("mean_w_fg", 0)))
        return np.array(xs), np.array(ys)

    x_v51d, y_v51d = _pts_from(["v51_drugs", "v51_sar40"])
    x_v51e, y_v51e = _pts_from(["v51_expert"])
    x_v5, y_v5 = _pts_from(["v5_drugs", "v5_expert"])
    x_llm, y_llm = _pts_from(["qwen397_drugs", "glm54_drugs", "minimax4_drugs", "ds4pro_drugs"])

    for xs, ys, col, lbl, mk in [
        (x_v51d, y_v51d, NAVY, f"Ours v5.1 drugs/SAR (n={len(x_v51d)})", "o"),
        (x_v51e, y_v51e, SAGE, f"Ours v5.1 expert (n={len(x_v51e)})", "D"),
        (x_v5, y_v5, TERRA, f"Ours v5 (n={len(x_v5)})", "^"),
        (x_llm, y_llm, TAUPE, f"Frontier LLMs (n={len(x_llm)})", "s"),
    ]:
        draw_cov_ellipse(ax_d, xs, ys, col, n_std=1.5, alpha=0.14)
        ax_d.scatter(xs, ys, s=30, c=[col], marker=mk, alpha=0.82, edgecolors="white", linewidths=0.45, label=lbl, zorder=4)

    ax_d.text(4.85, 4.72, "Zero FG penalty (y=x)", ha="right", fontsize=7.4, style="italic", color=TAUPE)
    ax_d.text(4.85, 1.12, "Solv-2 pass threshold (≥1.0)", ha="right", fontsize=7.4, color=TERRA)
    ax_d.set_xlabel("Mean ChemCensor without_fg")
    ax_d.set_ylabel("Mean ChemCensor with_fg")
    ax_d.set_xlim(0.5, 5.0)
    ax_d.set_ylim(0.5, 5.0)
    ax_d.grid(True, ls=":", alpha=0.35)
    ax_d.legend(loc="upper left", fontsize=7.4)
    panel_title(ax_d, "d", "Per-Route ChemCensor KDE & Safety Margin")

    # =========================================================================
    # Panel e (Row 1, cols 4..6): 5-Axis Editorial Radar Profile
    # =========================================================================
    ax_e = fig.add_subplot(gs[1, 4:6], polar=True)
    axes_lbl = ["drugs-100\nSolv-2", "expert-100\nSolv-2", "SAR-40\nSolv-2", "S2 / S1\nRetention", "Convergent\nTopology"]
    angles = np.linspace(0, 2 * np.pi, len(axes_lbl), endpoint=False).tolist()
    angles += angles[:1]

    # Normalized to [0, 1] scale (drugs max 60, expert max 40, sar max 100, ret max 100, conv max 100)
    def _norm(vals):
        v = [vals[0] / 60.0, vals[1] / 40.0, vals[2] / 100.0, vals[3] / 100.0, vals[4] / 100.0]
        return v + v[:1]

    r_v51 = _norm([56.0, 36.0, 85.0, 70.9, 100.0])
    r_pure = _norm([28.0, 6.0, 67.5, 55.9, 45.0])
    r_llm = _norm([11.0, 2.0, 92.5, 29.4, 0.0])

    ax_e.set_theta_offset(np.pi / 2)
    ax_e.set_theta_direction(-1)
    ax_e.set_xticks(angles[:-1])
    ax_e.set_xticklabels(axes_lbl, fontsize=8.0, fontweight="bold", color="#222222")
    ax_e.set_yticks([0.25, 0.50, 0.75, 1.0])
    ax_e.set_yticklabels(["", "", "", ""], fontsize=7)
    ax_e.set_ylim(0, 1.08)
    ax_e.spines["polar"].set_color("#C5CCD4")
    ax_e.grid(color="#D5DCE3", ls=":", lw=0.8)

    ax_e.plot(angles, r_v51, "-", color=NAVY, lw=2.3, label="Retro-E-Plan v5.1")
    ax_e.fill(angles, r_v51, color=NAVY, alpha=0.14)
    ax_e.plot(angles, r_pure, "--", color=TERRA, lw=1.6, label="Pure-8B (RL)")
    ax_e.fill(angles, r_pure, color=TERRA, alpha=0.07)
    ax_e.plot(angles, r_llm, ":", color=TAUPE, lw=1.6, label="Best 2026 LLM")
    ax_e.fill(angles, r_llm, color=TAUPE, alpha=0.07)

    ax_e.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=3, fontsize=7.6)
    ax_e.set_title("5-Axis Capability Profile", pad=16, fontsize=10.6, fontweight="bold", color="#1A222A")
    ax_e.text(-0.12, 1.12, "e", transform=ax_e.transAxes, fontsize=14.0, fontweight="bold", color="#111111")

    # =========================================================================
    # Panel f (Row 2, cols 0..3): Raincloud Plot (Half-Violin + Box + Jitter Strip)
    # =========================================================================
    ax_f = fig.add_subplot(gs[2, 0:3])
    rc_groups = [
        ("Ours v5.1\nSAR-40", [float(x["mean_w_fg"]) for x in D["v51_sar40"]["solv2_verified_drugs_top15"]], NAVY),
        ("Ours v5.1\ndrugs-100", [float(x["mean_w_fg"]) for x in D["v51_drugs"]["solv2_verified_drugs_top15"]], STEEL),
        ("Pure RC+Retro*\ndrugs-100", [float(x["mean_w_fg"]) for x in D["pure_rc_drugs"]["solv2_verified_drugs_top15"]], SAGE),
        ("Ours v5.1\nexpert-100", [float(x["mean_w_fg"]) for x in D["v51_expert"]["solv2_verified_drugs_top15"]], "#4A7C7E"),
        ("Ours v5\ndrugs-100", [float(x["mean_w_fg"]) for x in D["v5_drugs"]["solv2_verified_drugs_top15"]], TERRA),
        ("Frontier LLMs\n(Multi-Step)", [float(x["mean_w_fg"]) for k in ("qwen397_drugs", "glm54_drugs", "minimax4_drugs", "ds4pro_drugs") for x in D[k]["solv2_verified_drugs_top15"]], TAUPE),
    ]
    positions = np.arange(len(rc_groups))
    for i, (lbl, vals, col) in enumerate(rc_groups):
        arr = np.array(vals, dtype=float)
        if len(arr) < 2:
            continue
        # Half-violin (upper side)
        vp = ax_f.violinplot([arr], positions=[i], vert=False, widths=0.68, showmeans=False, showmedians=False, showextrema=False)
        for body in vp["bodies"]:
            verts = body.get_paths()[0].vertices
            verts[:, 1] = np.clip(verts[:, 1], i, i + 0.42)
            body.set_facecolor(col)
            body.set_edgecolor(col)
            body.set_alpha(0.28)
        # Compact IQR box + median
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        ax_f.plot([q25, q75], [i - 0.14, i - 0.14], color=col, lw=4.5, solid_capstyle="round", alpha=0.85, zorder=4)
        ax_f.scatter([med], [i - 0.14], s=32, color="white", edgecolors=col, linewidths=1.5, zorder=5)
        # Jittered strip of individual verified drugs
        jy = i - 0.25 + rng.uniform(-0.07, 0.07, size=len(arr))
        ax_f.scatter(arr, jy, s=16, color=col, alpha=0.72, edgecolors="none", zorder=3)
        ax_f.text(max(arr) + 0.08, i + 0.06, f"med={med:.2f}", va="center", fontsize=7.6, fontweight="bold", color=col)

    ax_f.axvline(1.0, color=TERRA, ls="--", lw=0.95, alpha=0.7)
    ax_f.set_yticks(positions)
    ax_f.set_yticklabels([g[0] for g in rc_groups], fontsize=8.3)
    ax_f.invert_yaxis()
    ax_f.set_xlabel("Verified Route ChemCensor with_fg Score (Distribution across Top-15 Solved Drugs)")
    ax_f.set_xlim(0.7, 5.25)
    ax_f.grid(axis="x", ls=":", alpha=0.38)
    panel_title(ax_f, "f", "Raincloud Distribution of ChemCensor Safety Margins")

    # =========================================================================
    # Panel g (Row 2, cols 3..6): Directional Dumbbell / Arrow Shift (v5 -> v5.1)
    # =========================================================================
    ax_g = fig.add_subplot(gs[2, 3:6])
    rows_g = [
        ("URSA-drugs-100 · Top-1 (B=1)", 31.0, 40.0),
        ("URSA-drugs-100 · B=16 Solv-2", 43.0, 56.0),
        ("URSA-drugs-100 · S2/S1 Ret.", 63.2, 70.9),
        ("URSA-expert-100 · Top-1 (B=1)", 7.0, 16.0),
        ("URSA-expert-100 · B=16 Solv-2", 20.0, 33.0),
        ("URSA-expert-100 · B=32 Solv-2", 20.0, 36.0),
        ("URSA-expert-100 · S2/S1 Ret.", 38.5, 46.5),
    ]
    yg = np.arange(len(rows_g))
    for i, (lbl, v_old, v_new) in enumerate(rows_g):
        ax_g.annotate(
            "", xy=(v_new - 0.8, i), xytext=(v_old + 0.8, i),
            arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.45", color=NAVY, lw=1.8),
            zorder=3,
        )
        ax_g.scatter([v_old], [i], s=58, color=TERRA, marker="^", zorder=4, label="Retro-E-Plan v5 (Rank Heur.)" if i == 0 else "")
        ax_g.scatter([v_new], [i], s=68, color=NAVY, marker="o", zorder=4, label="Retro-E-Plan v5.1 (-log p + E-Critic)" if i == 0 else "")
        ax_g.text(v_new + 1.4, i, f"{v_new:.1f}%  (+{v_new - v_old:.1f} pts)", va="center", fontsize=8.0, fontweight="bold", color=SAGE)

    ax_g.set_yticks(yg)
    ax_g.set_yticklabels([r[0] for r in rows_g], fontsize=8.3)
    ax_g.invert_yaxis()
    ax_g.set_xlabel("Percentage (%)  [Directional Gain: v5 ▲ → v5.1 ●]")
    ax_g.set_xlim(0, 96)
    ax_g.grid(axis="x", ls=":", alpha=0.38)
    ax_g.legend(loc="lower right", fontsize=7.9)
    panel_title(ax_g, "g", "Head-to-Head Probabilistic Search & E-Critic Shift")

    # =========================================================================
    # Panel h-left (Row 3, cols 0..3): Lollipop Bubble Reaction Spectrum (18,330 Steps)
    # =========================================================================
    ax_h1 = fig.add_subplot(gs[3, 0:3])
    rc = D["medchem"]["v51_total_reaction_classes_240_targets"]
    items = [(k, v) for k, v in rc.items() if k != "Other C-C / C-X Construction"]
    items.sort(key=lambda t: t[1], reverse=True)
    labels_h1 = [k.replace(" (Nitro Red., Halog., etc.)", "") for k, _ in items]
    vals_h1 = [v for _, v in items]
    tot_h1 = sum(rc.values())
    yh1 = np.arange(len(vals_h1))

    for i, (lbl, v) in enumerate(zip(labels_h1, vals_h1)):
        ax_h1.hlines(i, 0, v, color=STEEL_LT, lw=2.0, alpha=0.75, zorder=2)
        sz = 40 + 180 * (v / max(vals_h1))
        col = NAVY if i < 3 else (STEEL if i < 6 else TAUPE)
        ax_h1.scatter([v], [i], s=sz, color=col, edgecolors="white", linewidths=0.8, zorder=4)
        ax_h1.text(v + 85, i, f"{v:,}  ({100.0 * v / tot_h1:.1f}%)", va="center", fontsize=8.0, fontweight="bold" if i < 3 else "normal", color="#222222")

    ax_h1.set_yticks(yh1)
    ax_h1.set_yticklabels(labels_h1, fontsize=8.1)
    ax_h1.invert_yaxis()
    ax_h1.set_xlabel("Verified Reaction Steps (B≤16, 240 Targets; Bubble Size ∝ Share)")
    ax_h1.set_xlim(0, max(vals_h1) * 1.35)
    ax_h1.grid(axis="x", ls=":", alpha=0.38)
    panel_title(ax_h1, "h", f"Organic Reaction Class Spectrum ({tot_h1:,} Audited Steps)")

    # =========================================================================
    # Panel i / h-right (Row 3, cols 3..6): Paired Dumbbell MedChem Domains & FG Stress
    # =========================================================================
    ax_h2 = fig.add_subplot(gs[3, 3:6])
    dom_rows = [
        ("High-Fsp3 / Chiral & Spiro", "High-Fsp3 / Chiral & Spiro/Bridged", "domain"),
        ("Kinase / N-Heterocycles", "Kinase / N-Heterocycles", "domain"),
        ("Poly-Functional Polar", "Poly-Functional Polar / Peptidomimetics", "domain"),
        ("Poly-Halogenated Biaryls", "Poly-Halogenated / Fluorinated Biaryls", "domain"),
        ("Covalent Warheads", "Covalent / Electrophilic Warheads", "domain"),
        ("Stress: 0–1 Competing FG", "0-1 FG", "fg"),
        ("Stress: 2 Competing FGs", "2 FGs", "fg"),
        ("Stress: 3 Competing FGs", "3 FGs", "fg"),
        ("Stress: ≥4 Competing FGs", ">=4 FGs", "fg"),
    ]
    strat_d = D["medchem"]["corpus_medchem_stratification"]["URSA-drugs-100"]
    strat_e = D["medchem"]["corpus_medchem_stratification"]["URSA-expert-100"]
    yh2 = np.arange(len(dom_rows))
    ax_h2.axhline(4.5, color="#CBD2D9", ls="--", lw=1.0)
    for i, (short_lbl, raw_key, kind) in enumerate(dom_rows):
        vd = strat_d["domains" if kind == "domain" else "fg_stress_buckets"].get(raw_key, 0)
        ve = strat_e["domains" if kind == "domain" else "fg_stress_buckets"].get(raw_key, 0)
        ax_h2.plot([vd, ve], [i, i], color="#B0BEC5", lw=2.2, zorder=2)
        ax_h2.scatter([vd], [i], s=62, color=NAVY, marker="o", zorder=4, label="URSA-drugs-100 (n=100)" if i == 0 else "")
        ax_h2.scatter([ve], [i], s=62, color=SAGE, marker="D", zorder=4, label="URSA-expert-100 (n=100)" if i == 0 else "")
        hi_v = max(vd, ve)
        ax_h2.text(hi_v + 2.0, i, f"{vd:.0f}% / {ve:.0f}%", va="center", fontsize=7.6, color="#333333")

    ax_h2.set_yticks(yh2)
    ax_h2.set_yticklabels([r[0] for r in dom_rows], fontsize=8.1)
    ax_h2.invert_yaxis()
    ax_h2.set_xlabel("Target Cohort Proportion (%)  [drugs ● vs expert ◆]")
    ax_h2.set_xlim(-2, 98)
    ax_h2.grid(axis="x", ls=":", alpha=0.38)
    ax_h2.legend(loc="lower right", fontsize=7.9)
    panel_title(ax_h2, "i", "MedChem Domains & Competing-FG Stress Stratification")

    out_png = OUT_DIR / "fig2_nmi_editorial_v2.png"
    out_pdf = OUT_DIR / "fig2_nmi_editorial_v2.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    shutil.copy2(out_png, ARTIFACT_PREVIEW)
    print(f"Saved Editorial Figure 2 v2:\n  PNG: {out_png}\n  PDF: {out_pdf}\n  Preview: {ARTIFACT_PREVIEW}", flush=True)


if __name__ == "__main__":
    main()
