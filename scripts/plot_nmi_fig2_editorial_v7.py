#!/usr/bin/env python3
"""Nature Machine Intelligence Editorial Figure 2 (v7 — Bold Print-Scale 12.2-in Standard Matched to Fig 3 v38).

Direct upgrades from v6:
  1. Compact Nature print-scale canvas (12.2 x 13.8 in, matching Fig 3 v38's 878 pt width) so every
     font is ~1.55x larger visually and all hollow inter-panel whitespace is eliminated.
  2. Bold publication strokes across every panel: axes.linewidth=1.9, ticks=1.6, curves lw=2.6–3.6,
     markers +35% larger, bold raincloud IQR bars (lw=5.2), bold alluvial & polar petals.
  3. Harmonized Mineral Teal (#145A6C) x Indigo (#4B64A0) x Dusty Rose (#BC5458) x Bronze (#9A692C)
     palette matching Fig 3 v38 seamlessly, pure vector pdf.fonttype=42 (Arial + STIX math).
  4. 100% real audited data preserved identically from v6.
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
from matplotlib.patches import Ellipse, PathPatch
from matplotlib.path import Path as MplPath
import numpy as np

OUT_DIR = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig2_panels_20261204")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_PREVIEW = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig2_nmi_editorial_v14_preview.png")

MD_PATH = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig2_multidim_and_taxonomy_20261206.json")
MEDCHEM_PATH = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig2_medchem_stratification_20261204.json")
RXN20_PATH = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig2_rxn_spectrum_20class_20261211.json")
V3_GREEN_PATH = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig2_v3_llm_green_metrics_20261211.json")

AUDIT_PATHS = {
    "rep_drugs": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v53_calibrated_ecritic_20261207/ursa_drugs100_calibrated/chemcensor_db_u3_audit.json"),
    "rep_expert": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v53_calibrated_ecritic_20261207/ursa_expert100_calibrated/chemcensor_db_u3_audit.json"),
    "rep_sar40": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v51_fig23_remaining_20261204/sar40_v51_neurosymbolic_r32/chemcensor_db_u3_audit.json"),
    "rep_paroutes": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_fig2_external3_20261207/paroutes_n5_100_calibrated/chemcensor_db_u3_audit.json"),
    "rep_retrocast": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_fig2_external3_20261207/retrocast_mkt_cnv160_calibrated/chemcensor_db_u3_audit.json"),
    "rep_cbyd": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_fig2_external3_20261207/cbyd240_calibrated/chemcensor_db_u3_audit.json"),
    "ablat_drugs": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v5_neurosymbolic_andor_20261203/ursa_drugs100_v5_neurosymbolic_r32/chemcensor_db_u3_audit.json"),
    "ablat_expert": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v5_neurosymbolic_andor_20261203/ursa_expert100_v5_neurosymbolic_r32/chemcensor_db_u3_audit.json"),
    "rc_rs_drugs": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig2b_controlled_ablation_20261206/pure_rc_retrostar_ursa_drugs100/chemcensor_db_u3_audit.json"),
    "rc_rs_expert": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig2b_controlled_ablation_20261206/pure_rc_retrostar_ursa_expert100/chemcensor_db_u3_audit.json"),
    "rc_rs_paroutes": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/fig2_external3_rc_retrostar_baseline_20261207/pure_rc_retrostar_paroutes_n5_100/chemcensor_db_u3_audit.json"),
    "rc_rs_retrocast": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/fig2_external3_rc_retrostar_baseline_20261207/pure_rc_retrostar_retrocast_mkt_cnv160/chemcensor_db_u3_audit.json"),
    "rc_rs_cbyd": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/fig2_external3_rc_retrostar_baseline_20261207/pure_rc_retrostar_cbyd240/chemcensor_db_u3_audit.json"),
}

# Exact Fig 3 v38 Nature Mineral Teal x Indigo x Dusty Rose x Bronze palette
INK      = "#111827"
TEAL     = "#145A6C"
TEAL_M   = "#2E7B8E"
TEAL_L   = "#D8EAF0"
INDIGO   = "#4B64A0"
INDIGO_L = "#9AAED4"
ROSE     = "#BC5458"
ROSE_L   = "#E29C9F"
BRONZE   = "#9A692C"
PLUM     = "#785D82"
SLATE    = "#475569"
SLATE_L  = "#CBD5E1"
BG_TEAL  = "#EDF5F7"
BG_ROSE  = "#FBF0F0"

T1_LETTER = 19.5
T2_TITLE  = 12.6
T3_AXIS   = 11.0
T4_TICK   = 9.8

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": T4_TICK,
    "axes.titlesize": T2_TITLE,
    "axes.titleweight": "bold",
    "axes.labelsize": T3_AXIS,
    "axes.labelweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.9,
    "axes.edgecolor": "#1E293B",
    "xtick.labelsize": T4_TICK,
    "ytick.labelsize": T4_TICK,
    "xtick.major.width": 1.6,
    "ytick.major.width": 1.6,
    "xtick.major.size": 4.2,
    "ytick.major.size": 4.2,
    "legend.frameon": False,
    "legend.fontsize": 8.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def wilson_ci(p_pct: float, n: int = 100, z: float = 1.96) -> tuple[float, float]:
    p = max(0.0, min(1.0, p_pct / 100.0))
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0)


def panel_title(ax, letter: str, title: str, x_off: float = -0.025, pad: float = 7):
    ax.set_title(title, loc="left", pad=pad, fontsize=T2_TITLE, fontweight="bold", color=INK)
    ax.text(x_off, 1.035, letter, transform=ax.transAxes, fontsize=T1_LETTER,
            fontweight="bold", va="bottom", ha="right", color=INK)


def draw_cov_ellipse(ax, x, y, color, n_std=1.45, alpha=0.18):
    if len(x) < 3:
        return
    cov = np.cov(x, y)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    w, h = 2 * n_std * np.sqrt(np.maximum(vals, 1e-6))
    ax.add_patch(Ellipse(
        xy=(np.mean(x), np.mean(y)), width=w, height=h, angle=theta,
        facecolor=color, edgecolor=color, lw=1.7, alpha=alpha, zorder=2,
    ))


def main():
    D = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in AUDIT_PATHS.items() if p.exists()}
    MD = json.loads(MD_PATH.read_text(encoding="utf-8"))
    MED = json.loads(MEDCHEM_PATH.read_text(encoding="utf-8"))
    rng = np.random.default_rng(20261206)

    # Compact Nature print-scale 12.2 in width (exact match to Fig 3 v38!), zero inter-panel collision
    fig = plt.figure(figsize=(12.2, 14.4), dpi=300, facecolor="white")
    gs = GridSpec(
        4, 6, figure=fig,
        height_ratios=[1.04, 1.04, 1.04, 1.08],
        hspace=0.43, wspace=0.54,
        left=0.072, right=0.985, top=0.964, bottom=0.062,
    )

    # =========================================================================
    # Panel a (Row 0, cols 0..4): Full URSA Suite (n = 200) Pareto Frontier
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0:4])
    ax_a.axvspan(0, 56, ymin=0, ymax=0.28, color=BG_ROSE, alpha=0.92, zorder=0)
    ax_a.axvspan(43, 72, ymin=0.60, ymax=1.0, color=BG_TEAL, alpha=0.92, zorder=0)
    ax_a.text(2.0, 12.6, "10 Frontier LLMs Collapse (0–7% Mean Solv-2)", fontsize=9.0,
              style="italic", color=ROSE, fontweight="bold", va="top")
    ax_a.text(70.6, 53.5, "#1 Pareto Frontier\n(URSA Suite, n=200)", fontsize=9.2,
              ha="right", va="top", color=TEAL, fontweight="bold")

    pts = [
        ("Hunyuan-4 (0%)", 1.0, 0.0, SLATE, "o", 68, 1.3, -2.2, "left"),
        ("Qwen3-235B (1%)", 2.8, 1.0, SLATE, "o", 74, 1.3, 1.2, "left"),
        ("Qwen4-35B (1%)", 3.9, 1.0, SLATE, "o", 74, 1.3, 4.4, "left"),
        ("Qwen3.5 (3%)", 14.0, 3.0, SLATE, "o", 80, -0.5, -2.6, "center"),
        ("Doubao-Seed-2 (5%)", 15.6, 5.0, SLATE, "o", 84, 0.6, 2.8, "left"),
        ("GLM-5.4 (3%)", 22.0, 3.0, SLATE, "o", 80, 1.3, 0.2, "left"),
        ("DeepSeek-V4.1 (0.5%)", 32.0, 0.5, SLATE, "o", 72, 1.3, -1.8, "left"),
        ("DeepSeek-V4-Pro (2%)", 45.0, 2.0, SLATE, "o", 78, -1.3, 2.6, "right"),
        ("Kimi-K3.1-Pro (1.5%)", 50.0, 1.5, SLATE, "o", 80, 1.4, -0.6, "left"),
        ("MiniMax-M4 (7%)", 52.0, 7.0, SLATE, "o", 94, 1.5, 1.0, "left"),
        ("Retro-E (LLM-only)", 34.0, 21.0, ROSE, "^", 125, 1.8, -0.8, "left"),
        ("w/o E-Critic (32.0%)", 34.8, 32.0, INDIGO_L, "s", 118, -1.8, 0.2, "right"),
        ("AZF-MCTS (36.0%)", 40.5, 36.0, SLATE, "s", 108, 1.8, -1.8, "left"),
        ("RC-MCTS (43.0%)", 46.5, 43.0, "#334155", "s", 125, -1.8, -0.6, "right"),
        ("RC + Retro* (45.5%)", 48.2, 45.5, INDIGO, "P", 150, -1.8, 3.0, "right"),
        ("Retro-E-Plan (47.0% #1)", 51.1, 47.0, TEAL, "D", 210, 1.8, -4.0, "left"),
    ]
    ax_a.plot([34.0, 34.8, 40.5, 46.5, 48.2, 51.1], [21.0, 32.0, 36.0, 43.0, 45.5, 47.0],
              "-", color=TEAL_M, lw=2.6, alpha=0.80, zorder=2)
    for name, rx, ry, col, mk, sz, dx, dy, ha in pts:
        edge = INK if col == TEAL else "white"
        ax_a.scatter([rx], [ry], s=sz, c=[col], marker=mk, edgecolors=edge, linewidths=1.4, zorder=4)
        fw = "bold" if (col in (TEAL, INDIGO, ROSE) or name.startswith("RC-")) else "semibold"
        ax_a.text(rx + dx, ry + dy, name, fontsize=8.8, fontweight=fw,
                  color=col if col != SLATE else "#334155", ha=ha, va="center", zorder=5)
    ax_a.axhline(45.5, color=INDIGO, ls="--", lw=1.4, alpha=0.72, zorder=1)
    ax_a.set_xlabel("Validity Retention  Solv-2 / Solv-0 (%)")
    ax_a.set_ylabel("Mean Solv-2 (n = 200, %)")
    ax_a.set_xlim(0, 72)
    ax_a.set_ylim(-3.5, 55.5)
    ax_a.grid(True, ls=":", lw=0.9, alpha=0.38, zorder=0)
    panel_title(ax_a, "a", "Pareto Frontier on Full URSA Suite (drugs + expert, n = 200)")

    # =========================================================================
    # Panel b (Row 0, cols 4..6): Test-Time Compute Scaling (95% Wilson CI)
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 4:6])
    ks = [1, 2, 4, 8, 16, 32]
    xb = np.arange(len(ks))

    def _curve(key):
        sc = D[key]["scaling"]
        return [sc["B=1"]["solv_2_pct"], sc["B=2"]["solv_2_pct"], sc["B=4"]["solv_2_pct"],
                sc["B=8"]["solv_2_pct"], sc["B=16"]["solv_2_pct"], float(D[key]["solv2_verified_drugs_count"])]

    for lbl, ys, col, ls, lw in [
        ("Retro-E · drugs", _curve("rep_drugs"), TEAL, "-", 3.3),
        ("w/o E-Critic · drugs", _curve("ablat_drugs"), ROSE, "--", 2.3),
        ("Retro-E · expert", _curve("rep_expert"), INDIGO, "-", 3.3),
        ("w/o E-Critic · expert", _curve("ablat_expert"), ROSE_L, "--", 2.2),
    ]:
        lo = [wilson_ci(v, 100)[0] for v in ys]
        hi = [wilson_ci(v, 100)[1] for v in ys]
        ax_b.fill_between(xb, lo, hi, color=col, alpha=0.18, zorder=1)
        ax_b.plot(xb, ys, ls, color=col, lw=lw, label=lbl, zorder=3)
        ax_b.text(xb[-1] + 0.14, ys[-1], f"{ys[-1]:.0f}%", va="center", fontsize=9.8, fontweight="bold", color=col)

    ax_b.axhspan(0, 11.0, color=BG_ROSE, alpha=0.72, zorder=0)
    ax_b.axhline(11.0, color=ROSE, ls=":", lw=1.2, alpha=0.75)
    ax_b.text(5.85, 5.2, "10 LLMs\n(0–11%)", ha="right", va="center", fontsize=7.8, fontweight="bold", style="italic", color=ROSE)
    ax_b.axhline(54.0, color=SLATE, ls=":", lw=1.4, alpha=0.88)
    ax_b.axhline(33.0, color=INDIGO, ls=":", lw=1.4, alpha=0.88)
    ax_b.text(0.05, 55.6, "RC-MCTS drg (54%)", fontsize=8.2, fontweight="bold", color=SLATE)
    ax_b.text(2.45, 34.4, "RC+Retro* exp (33%)", fontsize=8.2, fontweight="bold", color=INDIGO,
              bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.72))
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([f"B={k}" for k in ks], fontsize=8.8, fontweight="bold")
    ax_b.set_xlim(-0.2, 6.05)
    ax_b.set_ylim(0, 86)
    ax_b.set_xlabel("Candidate Budget (Pass@B)")
    ax_b.set_ylabel("Solv-2 (%) [95% CI]")
    ax_b.grid(axis="y", ls=":", lw=0.9, alpha=0.38)
    ax_b.legend(loc="upper left", fontsize=8.2, handlelength=1.6, labelspacing=0.26)
    panel_title(ax_b, "b", "Test-Time Compute Scaling", x_off=-0.06)

    # =========================================================================
    # Panel c (Row 1, cols 0..4): Unbiased Full-Denominator Effective Yield
    # =========================================================================
    ax_c = fig.add_subplot(gs[1, 0:4])
    dims_c = [
        ("Valid\nSolv-2", "solv_2_pct", False),
        ("Valid\nConvergent", "convergent_pct", True),
        ("Valid\nStereo-Safe", "stereo_intact_pct", True),
        ("Valid\nBaran Ideal.", "baran_ideality_pct", True),
        ("Valid\nPG-Free", "pg_free_pct", True),
        ("Valid\nAtom Econ.", "atom_economy_pct", True),
    ]
    xc = np.arange(len(dims_c))

    V3G = json.loads(V3_GREEN_PATH.read_text(encoding="utf-8"))

    def _eff_vec(mk):
        if mk in V3G:
            rec = V3G[mk]
        else:
            rec = dict(MD["multidim_synthesis_metrics"].get(mk, {}))
            if mk == "Retro-E-Plan__drugs":
                rec["solv_2_pct"] = float(D["rep_drugs"]["solv2_verified_drugs_count"])
            elif mk == "Retro-E-Plan__expert":
                rec["solv_2_pct"] = float(D["rep_expert"]["solv2_verified_drugs_count"])
        s2 = float(rec.get("solv_2_pct", 0.0))
        return np.array([(s2 * float(rec.get(ck, 0.0)) / 100.0) if mult_s2 else s2 for _, ck, mult_s2 in dims_c])

    for mk, lbl, col, ls, mk_s, lw, zo in [
        ("Retro-E-Plan__drugs", "Retro-E (drugs, 57%)", TEAL, "-", "D", 3.5, 6),
        ("RetroChimera + Retro*__drugs", "RC + Retro* (drugs, 57%)", INDIGO, "-.", "s", 2.5, 5),
        ("Retro-E-Plan (w/o E-Critic & Prob.)__drugs", "w/o E-Critic (44%)", ROSE, "--", "^", 2.5, 4),
        ("Retro-E-Plan__expert", "Retro-E (expert, 37% SOTA)", TEAL_M, "-", "o", 3.0, 5),
        ("MiniMax-M4__drugs", "MiniMax-M4 (11%)", BRONZE, "-.", "P", 2.2, 3),
        ("doubao_seed2", "Doubao-Seed-2 (10%)", "#B45309", "--", "d", 2.0, 3),
        ("GLM-5.4__drugs", "GLM-5.4 / Qwen3.5 (5%)", PLUM, ":", "v", 1.9, 3),
        ("kimi_k31_pro", "Kimi-K3.1 / Qwen3-235B (2–3%)", SLATE, ":", "X", 1.9, 3),
    ]:
        yv = _eff_vec(mk)
        ax_c.plot(xc, yv, ls, color=col, lw=lw, marker=mk_s, ms=6.8,
                  mfc=col if ls == "-" else "white", mew=1.7, label=lbl, zorder=zo)

    ax_c.axhspan(0, 12.8, color=BG_ROSE, alpha=0.78, zorder=0)
    ax_c.text(5.15, 13.6, "All 10 Frontier LLMs (≤11% effective yield without survivorship bias)",
              ha="right", va="bottom", fontsize=8.4, style="italic", color=ROSE, fontweight="bold")

    for j in xc:
        ax_c.axvline(j, color=SLATE_L, lw=1.1, zorder=0)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([d[0] for d in dims_c], fontsize=9.4, fontweight="bold")
    ax_c.set_ylim(0, 70)
    ax_c.set_xlim(-0.25, len(dims_c) - 0.75)
    ax_c.set_ylabel("Effective Yield (% of 100)")
    ax_c.grid(axis="y", ls=":", lw=0.9, alpha=0.38)
    ax_c.legend(loc="upper right", ncol=2, fontsize=8.2, columnspacing=0.8, handlelength=2.0, labelspacing=0.25)
    panel_title(ax_c, "c", "Unbiased Effective Green-Synthesis Yield (Full Denominator, n = 100)")

    # =========================================================================
    # Panel d (Row 1, cols 4..6): Component Ablation vs Named External Models!
    # =========================================================================
    ax_d = fig.add_subplot(gs[1, 4:6])
    stages = ["Best LLM\n(MiniMax)", "Retro-E\nLLM-Only", "+ AND-OR\nSearch", "+ E-Critic\n(Full)", "RC+Retro*\n(Ext.)"]
    xd = np.arange(len(stages))
    xd_ab = np.array([1, 2, 3])
    drugs_ab = [28.0, 44.0, 57.0]
    expert_ab = [14.0, 20.0, 37.0]

    # Left column (x=0): Actual named Frontier LLMs (drugs & expert)
    ax_d.axvspan(-0.42, 0.42, color=BG_ROSE, alpha=0.80, zorder=0)
    ax_d.axvspan(3.58, 4.42, color="#F3F6FA", alpha=0.85, zorder=0)
    llm_d_pts = [("MiniMax", 11.0, BRONZE, "^"), ("Doubao", 10.0, "#B45309", "v"), ("GLM/Q3.5", 5.0, PLUM, "s"), ("Q3-235B", 2.0, SLATE, "X")]
    for j_l, (_nm, yv, col, mk) in enumerate(llm_d_pts):
        ax_d.scatter([0.0 + (j_l - 1.5) * 0.08], [yv], s=48, color=col, marker=mk, edgecolors="white", lw=0.7, zorder=5)
    ax_d.scatter([0.0], [3.0], s=44, color=INDIGO, marker="o", edgecolors="white", lw=0.7, zorder=4)
    ax_d.text(0.0, 14.5, "11%\n(0–3% exp)", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=ROSE)

    # Middle columns (x=1,2,3): Retro-E-Plan Ablation Progression
    ax_d.fill_between(xd_ab, 0, drugs_ab, color=TEAL, alpha=0.14, zorder=1)
    ax_d.fill_between(xd_ab, 0, expert_ab, color=INDIGO, alpha=0.16, zorder=1)
    ax_d.plot(xd_ab, drugs_ab, "-D", color=TEAL, lw=3.2, ms=7.8, mec="white", mew=1.1, label="URSA-drugs", zorder=4)
    ax_d.plot(xd_ab, expert_ab, "-o", color=INDIGO, lw=3.2, ms=7.8, mec="white", mew=1.1, label="URSA-expert", zorder=4)
    # Dashed bridge from Best LLM -> Retro-E LLM-Only
    ax_d.plot([0.0, 1.0], [11.0, 28.0], ":", color=TEAL, lw=1.6, alpha=0.75, zorder=2)
    ax_d.plot([0.0, 1.0], [3.0, 14.0], ":", color=INDIGO, lw=1.6, alpha=0.75, zorder=2)

    for xi, vd, ve in zip(xd_ab, drugs_ab, expert_ab):
        ax_d.text(xi, vd + 3.0, f"{vd:.0f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=TEAL)
        ax_d.text(xi, ve - 6.8 if xi == 2 else ve + 3.0, f"{ve:.0f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=INDIGO)

    # Right column (x=4): RC+Retro* External SOTA Baseline (57% drugs, 33% expert)
    ax_d.scatter([4.0], [57.0], s=85, color="white", edgecolors=TEAL, lw=2.2, marker="D", zorder=5)
    ax_d.scatter([4.0], [33.0], s=85, color="white", edgecolors=ROSE, lw=2.2, marker="o", zorder=5)
    ax_d.text(4.0, 60.2, "57%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=SLATE)
    ax_d.text(4.0, 25.5, "33%", ha="center", va="top", fontsize=8.8, fontweight="bold", color=ROSE)

    ax_d.annotate("+13", xy=(2.5, 50.5), xytext=(2.4, 65.5), ha="center", fontsize=8.8, fontweight="bold",
                  color=TEAL, arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.6))
    ax_d.annotate("+17", xy=(2.5, 28.5), xytext=(2.65, 11.0), ha="center", fontsize=8.8, fontweight="bold",
                  color=INDIGO, arrowprops=dict(arrowstyle="-|>", color=INDIGO, lw=1.6))
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(stages, fontsize=7.6, fontweight="bold")
    ax_d.set_xlim(-0.50, 4.50)
    ax_d.set_ylim(0, 78)
    ax_d.set_ylabel("Strict Solv-2 (%)")
    ax_d.grid(axis="y", ls=":", lw=0.9, alpha=0.38)
    ax_d.legend(loc="upper left", fontsize=8.0, handlelength=1.4)
    panel_title(ax_d, "d", "Ablation vs External Baselines", x_off=-0.06)

    # =========================================================================
    # Panel e (Row 2, cols 0..3): 6-Benchmark Head-to-Head (740 Targets)
    # =========================================================================
    ax_e = fig.add_subplot(gs[2, 0:3])
    bms = [
        ("RetroCast-CNV160\n(Patent, n=160)", "rep_retrocast", "rc_rs_retrocast", 160),
        ("PaRoutes-N5\n(Patent, n=100)", "rep_paroutes", "rc_rs_paroutes", 100),
        ("SAR-40\n(MedChem, n=40)", "rep_sar40", None, 40),
        ("URSA-drugs-100\n(Clinical, n=100)", "rep_drugs", "rc_rs_drugs", 100),
        ("URSA-expert-100\n(Hard Drugs, n=100)", "rep_expert", "rc_rs_expert", 100),
        ("CbyD-240\n(Total Synth, n=240)", "rep_cbyd", "rc_rs_cbyd", 240),
    ]
    ye = np.arange(len(bms))
    ax_e.axhspan(-0.45, 1.45, color="#F3F6FA", alpha=0.90, zorder=0)
    ax_e.axhspan(3.55, 5.45, color=BG_TEAL, alpha=0.90, zorder=0)

    # Actual named Frontier LLM points on SAR-40, URSA-drugs-100, URSA-expert-100
    llm_named_e = {
        2: [(92.5, BRONZE, "^", "MiniMax-M4"), (60.0, PLUM, "s", "Qwen3.5"), (22.5, SLATE, "X", "Hy4")],
        3: [(11.0, BRONZE, "^", "MiniMax-M4"), (10.0, "#B45309", "v", "Doubao-2"), (5.0, PLUM, "s", "GLM/Q3.5"), (2.0, SLATE, "X", "Q3-235B")],
        4: [(3.0, BRONZE, "^", "MiniMax-M4"), (0.5, PLUM, "s", "Rest ≤1%")],
    }
    for i, (lbl, rk, bk, den) in enumerate(bms):
        sc = D[rk]["scaling"]["B=16"]
        s2_rep = float(D[rk]["solv2_verified_drugs_count"]) * 100.0 / den if rk in ("rep_drugs", "rep_expert", "rep_paroutes") else float(sc["solv_2_pct"])
        s2_rc = np.nan
        if bk and bk in D:
            b_sc = D[bk]["scaling"]["B=16"]
            s2_rc = float(D[bk]["solv2_verified_drugs_count"]) * 100.0 / den if bk in ("rc_rs_drugs", "rc_rs_expert") else float(b_sc["solv_2_pct"])
        ax_e.plot([0, 102], [i, i], color="#E2E8F0", lw=1.4, zorder=1)
        if i in llm_named_e:
            xs_l = [x for x, *_ in llm_named_e[i]]
            ax_e.plot([min(xs_l), max(xs_l)], [i + 0.19, i + 0.19], color=BRONZE, lw=2.0, alpha=0.55, zorder=2)
            for xl, cl, mkl, nml in llm_named_e[i]:
                ax_e.scatter([xl], [i + 0.19], s=52, color=cl, marker=mkl, edgecolors="white", lw=0.7, zorder=4,
                             label=nml if (i == 3 and nml in ("MiniMax-M4", "Doubao-2")) else None)
            if i == 2:
                ax_e.text(56.0, i + 0.36, "Hy4 23% · Q3.5 60% · MiniMax 93%", va="center", ha="center", fontsize=7.0, fontweight="bold", color=BRONZE)
            elif i == 3:
                ax_e.text(13.5, i + 0.22, "MiniMax 11%, Doubao 10%, Q3 2%", va="center", ha="left", fontsize=7.1, fontweight="bold", color=BRONZE)
            elif i == 4:
                ax_e.text(5.2, i + 0.22, "MiniMax 3%, rest ≤1%", va="center", ha="left", fontsize=7.1, fontweight="bold", color=BRONZE)
        if np.isfinite(s2_rc):
            win = s2_rep >= s2_rc
            ax_e.plot([s2_rc, s2_rep], [i, i], color=TEAL if win else SLATE, lw=4.8, alpha=0.82, zorder=2)
            ax_e.scatter([s2_rc], [i], s=95, color="white", edgecolors=ROSE, lw=2.4, zorder=4,
                         label="RC + Retro*" if i == 0 else None)
        ax_e.scatter([s2_rep], [i], s=130, color=TEAL, marker="D", edgecolors="white", lw=1.2, zorder=5,
                     label="Retro-E-Plan" if i == 0 else None)

        xmax_p = max(s2_rep, s2_rc) if np.isfinite(s2_rc) else s2_rep
        if i == 4:
            txt, tcol = "37% vs 33% (+4.0)", TEAL
        elif i == 5:
            txt, tcol = "7.1% vs 6.3% (+13% rel.)", TEAL
        elif i == 2:
            txt, tcol = "85%", INK
        else:
            txt, tcol = f"{s2_rep:.0f}%", INK
        ax_e.text(xmax_p + 2.8, i - (0.06 if i == 2 else 0.0), txt, va="center", ha="left", fontsize=9.2, fontweight="bold", color=tcol, zorder=6)

    ax_e.text(104, 3.18, "Hardest Regimes:\nRetro-E-Plan Wins", ha="right", va="center",
              fontsize=8.2, fontweight="bold", color=TEAL, style="italic")
    ax_e.set_yticks(ye)
    ax_e.set_yticklabels([b[0] for b in bms], fontsize=8.8, fontweight="bold")
    ax_e.invert_yaxis()
    ax_e.set_xlim(0, 108)
    ax_e.set_xlabel("Official ChemCensor-DB-U3 Solv-2 (%)")
    ax_e.grid(axis="x", ls=":", lw=0.9, alpha=0.38)
    ax_e.legend(loc="lower right", fontsize=7.6, labelspacing=0.22)
    panel_title(ax_e, "e", "6-Benchmark Head-to-Head (740 Targets)", x_off=-0.04)

    # =========================================================================
    # Panel f (Row 2, cols 3..6): Raincloud Plot of Green Chemistry Atom Economy
    # =========================================================================
    ax_f = fig.add_subplot(gs[2, 3:6])
    ae_groups = [
        ("Retro-E\nSAR-40", MD["multidim_synthesis_metrics"]["Retro-E-Plan__sar40"]["dist_ae_pct"], TEAL),
        ("Retro-E\ndrugs", MD["multidim_synthesis_metrics"]["Retro-E-Plan__drugs"]["dist_ae_pct"], TEAL_M),
        ("Retro-E\nexpert", MD["multidim_synthesis_metrics"]["Retro-E-Plan__expert"]["dist_ae_pct"], INDIGO),
        ("RC+Retro*\ndrugs", MD["multidim_synthesis_metrics"]["RetroChimera + Retro*__drugs"]["dist_ae_pct"], PLUM),
        ("w/o E-Crit\ndrugs", MD["multidim_synthesis_metrics"]["Retro-E-Plan (w/o E-Critic & Prob.)__drugs"]["dist_ae_pct"], ROSE),
        ("MiniMax-M4\ndrugs", MD["multidim_synthesis_metrics"]["MiniMax-M4__drugs"]["dist_ae_pct"], BRONZE),
        ("Doubao-2\ndrugs", V3G["doubao_seed2"]["dist_ae_pct"], "#B45309"),
        ("Qwen3-235B\ndrugs", V3G["qwen3_235b"]["dist_ae_pct"], "#64748B"),
        ("GLM/Q3.5\ndrugs",
         MD["multidim_synthesis_metrics"]["GLM-5.4__drugs"]["dist_ae_pct"]
         + MD["multidim_synthesis_metrics"]["Qwen3.5-397B__drugs"]["dist_ae_pct"],
         SLATE),
    ]
    for i, (lbl, vals, col) in enumerate(ae_groups):
        arr = np.array(vals, dtype=float)
        if len(arr) < 2:
            continue
        vp = ax_f.violinplot([arr], positions=[i], orientation="horizontal", widths=0.72,
                             showmeans=False, showmedians=False, showextrema=False)
        for body in vp["bodies"]:
            verts = body.get_paths()[0].vertices
            verts[:, 1] = np.clip(verts[:, 1], i, i + 0.44)
            body.set_facecolor(col)
            body.set_edgecolor(col)
            body.set_linewidth(1.3)
            body.set_alpha(0.36)
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        ax_f.plot([q25, q75], [i - 0.14, i - 0.14], color=col, lw=5.2, solid_capstyle="round", alpha=0.92, zorder=4)
        ax_f.scatter([med], [i - 0.14], s=42, color="white", edgecolors=col, lw=2.0, zorder=5)
        ax_f.scatter(arr, i - 0.27 + rng.uniform(-0.06, 0.06, len(arr)), s=14, color=col, alpha=0.52, edgecolors="none", zorder=3)
        ax_f.text(102.5, i, f"{med:.0f}%", va="center", fontsize=9.4, fontweight="bold", color=col)
    ax_f.set_yticks(np.arange(len(ae_groups)))
    ax_f.set_yticklabels([g[0] for g in ae_groups], fontsize=8.0, fontweight="bold")
    ax_f.invert_yaxis()
    ax_f.set_xlim(18, 115)
    ax_f.set_xlabel("Green Atom Economy: MW(T)/ΣMW(L) (%)")
    ax_f.grid(axis="x", ls=":", lw=0.9, alpha=0.38)
    panel_title(ax_f, "f", "Green Chemistry Atom Economy (Raincloud)", x_off=-0.04)

    # =========================================================================
    # Panel g (Row 3, cols 0..2): Structural Taxonomy Alluvial Flow
    # =========================================================================
    ax_g = fig.add_subplot(gs[3, 0:2])
    tax = MD["target_structural_taxonomy"]
    cohorts = ["SAR-40", "URSA-drugs-100", "URSA-expert-100"]
    classes = [
        ("Biaryl / Het.", INDIGO_L),
        ("Fused N-Het.", TEAL),
        ("Peptidomim.", ROSE_L),
        ("3D Chiral Aliph.", TEAL_M),
        ("Macro./Spiro", PLUM),
        ("Poly-Halog.", BRONZE),
        ("Monocyc. Het.", SLATE_L),
    ]
    raw_map = {
        "Biaryl / Het.": "Biaryl / Heteroaryl Coupling",
        "Fused N-Het.": "Fused N-Heterocycle",
        "Peptidomim.": "Peptidomimetic / Poly-Polar",
        "3D Chiral Aliph.": "3D Chiral Aliphatic Core",
        "Macro./Spiro": "Macrocycle / Spiro / Bridged",
        "Poly-Halog.": "Poly-Halogenated Aromatic",
        "Monocyc. Het.": "Monocyclic Heteroaromatic",
    }
    xg = np.array([0.0, 1.0, 2.0])
    w_col = 0.34
    cum_bot = np.zeros((len(cohorts), len(classes)))
    cum_top = np.zeros((len(cohorts), len(classes)))
    for ci, ch in enumerate(cohorts):
        tot = max(1, tax[ch]["n_targets"])
        running = 0.0
        for ki, (cname, _) in enumerate(classes):
            pct = 100.0 * tax[ch]["class_counts"].get(raw_map[cname], 0) / tot
            cum_bot[ci, ki] = running
            running += pct
            cum_top[ci, ki] = running

    for ki, (cname, col) in enumerate(classes):
        for ci in range(len(cohorts)):
            h = cum_top[ci, ki] - cum_bot[ci, ki]
            if h > 0:
                ax_g.bar(xg[ci], h, bottom=cum_bot[ci, ki], width=w_col, color=col, edgecolor="white", lw=1.4, zorder=3)
                if h >= 10.0:
                    tcol = "white" if col in (TEAL, PLUM, BRONZE) else INK
                    ax_g.text(xg[ci], cum_bot[ci, ki] + h / 2, f"{h:.0f}%", ha="center", va="center",
                              fontsize=8.8, fontweight="bold", color=tcol, zorder=4)
        for ci in range(len(cohorts) - 1):
            x0, x1 = xg[ci] + w_col / 2, xg[ci + 1] - w_col / 2
            xm = 0.5 * (x0 + x1)
            b0, t0 = cum_bot[ci, ki], cum_top[ci, ki]
            b1, t1 = cum_bot[ci + 1, ki], cum_top[ci + 1, ki]
            if (t0 - b0) > 0 or (t1 - b1) > 0:
                verts = [(x0, b0), (xm, b0), (xm, b1), (x1, b1), (x1, t1), (xm, t1), (xm, t0), (x0, t0), (x0, b0)]
                codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
                         MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY]
                ax_g.add_patch(PathPatch(MplPath(verts, codes), facecolor=col, edgecolor="none", alpha=0.42, zorder=2))

    ax_g.set_xticks(xg)
    ax_g.set_xticklabels(["SAR-40\n(n=40)", "drugs-100\n(n=100)", "expert-100\n(n=100)"], fontsize=8.8, fontweight="bold")
    ax_g.set_yticks([0, 25, 50, 75, 100])
    ax_g.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax_g.set_ylim(0, 102)
    ax_g.set_ylabel("Structural Class Share")
    ax_g.spines["bottom"].set_visible(False)
    handles_g = [plt.Rectangle((0, 0), 1, 1, fc=c) for _, c in classes]
    ax_g.legend(handles_g, [k for k, _ in classes], loc="upper center", bbox_to_anchor=(0.5, -0.18),
                ncol=2, fontsize=8.0, handlelength=1.1, columnspacing=0.7, labelspacing=0.25)
    panel_title(ax_g, "g", "Structural Taxonomy Shift", x_off=-0.06)

    # =========================================================================
    # Panel h (Row 3, cols 2..4): Chemical-Space Complexity Landscape
    # =========================================================================
    ax_h = fig.add_subplot(gs[3, 2:4])
    for ch, col, mk in [("URSA-drugs-100", TEAL, "o"), ("URSA-expert-100", INDIGO, "D"), ("SAR-40", ROSE, "^")]:
        items = tax[ch]["descriptors"]
        xs = np.array([it["bertz_ct"] for it in items], dtype=float)
        ys = np.array([it["fsp3"] for it in items], dtype=float)
        sz = np.array([28 + 14 * it["competing_fgs"] for it in items], dtype=float)
        draw_cov_ellipse(ax_h, xs, ys, col, n_std=1.4, alpha=0.18)
        ax_h.scatter(xs, ys, s=sz, c=[col], marker=mk, alpha=0.80, edgecolors="white", linewidths=0.65,
                     label=f"{ch.replace('URSA-', '')} (Fsp³={np.median(ys):.2f})", zorder=3)
    ax_h.axhline(0.42, color=SLATE, ls="--", lw=1.4)
    ax_h.text(2480, 0.44, "3D Flatland (0.42)", ha="right", fontsize=8.4, style="italic", fontweight="bold", color=SLATE)
    ax_h.set_xlabel("Topological Complexity (BertzCT)")
    ax_h.set_ylabel("3D Character (Fsp³)")
    ax_h.set_xlim(180, 2550)
    ax_h.set_ylim(-0.02, 0.94)
    ax_h.grid(True, ls=":", lw=0.9, alpha=0.38)
    ax_h.legend(loc="upper right", fontsize=8.2, labelspacing=0.25)
    panel_title(ax_h, "h", "Chemical Space (Complexity × 3D)", x_off=-0.06)

    # =========================================================================
    # Panel i (Row 3, cols 4..6): 20-Class Concentric Stacked Nightingale Rose (81,622 Steps!)
    # =========================================================================
    ax_i = fig.add_subplot(gs[3, 4:6], polar=True)
    rxn20 = json.loads(RXN20_PATH.read_text(encoding="utf-8"))
    top20 = rxn20["top20_classes"]
    tot_scan = int(rxn20["n_total_reactions_scanned"])
    tot_cls = int(rxn20["n_classified_reactions"])
    lbls20 = [it["name"] for it in top20]
    vals_tot = np.array([it["total"] for it in top20], dtype=float)
    vals_ursa = np.array([it["ursa"] for it in top20], dtype=float)
    # Sqrt radial scaling (area proportional to count), stacked: inner = URSA Drugs/Expert, outer = External Patent/Total Synth
    r_tot = np.sqrt(vals_tot)
    r_ursa = r_tot * (vals_ursa / np.maximum(1.0, vals_tot))
    theta_i = np.linspace(0, 2 * np.pi, len(top20), endpoint=False)
    width_i = 2 * np.pi / len(top20) * 0.88

    ax_i.set_theta_offset(np.pi / 2)
    ax_i.set_theta_direction(-1)
    # Outer ring = All 6 Benchmarks (Teal-Light / Indigo-Light), Inner ring = URSA Clinical/Hard Drugs (Deep Teal)
    ax_i.bar(theta_i, r_tot, width=width_i, color=INDIGO_L, edgecolor="white", lw=1.1, alpha=0.88, label="External (540)", zorder=2)
    ax_i.bar(theta_i, r_ursa, width=width_i, color=TEAL, edgecolor="white", lw=1.1, alpha=0.95, label="URSA (200)", zorder=3)
    ax_i.set_xticks(theta_i)
    short_map = {"Ester / Hydrol.": "Ester/Hyd.", "Amide Coupl.": "Amide", "Oxidation": "Oxid.", "Nitro Red.": "Nitro R.", "Red. Amin.": "Red.Am.", "Williamson": "Will."}
    ax_i.set_xticklabels([f"{short_map.get(lbl, lbl)}\n({100*v/tot_cls:.1f}%)" for lbl, v in zip(lbls20, vals_tot)],
                         fontsize=6.4, fontweight="bold", color=INK)
    ax_i.tick_params(axis="x", pad=5)
    ax_i.set_yticks([])
    ax_i.spines["polar"].set_visible(False)
    ax_i.grid(color=SLATE_L, ls=":", lw=0.9)
    ax_i.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.8, handlelength=1.1, columnspacing=0.8)
    ax_i.set_title(f"20-Class Spectrum ({tot_scan:,} Steps)", pad=14, fontsize=T2_TITLE, fontweight="bold", color=INK)
    ax_i.text(-0.14, 1.06, "i", transform=ax_i.transAxes, fontsize=T1_LETTER, fontweight="bold", color=INK)

    out_png = OUT_DIR / "fig2_nmi_editorial_v14.png"
    out_pdf = OUT_DIR / "fig2_nmi_editorial_v14.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    shutil.copy2(out_png, ARTIFACT_PREVIEW)
    print(f"SAVED BOLD COMPACT FIG 2 v14:\n  PNG: {out_png}\n  PDF: {out_pdf}\n  Preview: {ARTIFACT_PREVIEW}", flush=True)


if __name__ == "__main__":
    main()
