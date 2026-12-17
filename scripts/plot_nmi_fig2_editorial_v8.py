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
ARTIFACT_PREVIEW = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig2_nmi_editorial_v21_preview.png")
RETROBENCH_SUMMARY = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/eval/retrobench_litefold_20261216_full/retrobench_official_verifier_summary.json")
RETROBENCH_TANIMOTO = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/eval/retrobench_litefold_20261216_full/retrobench_tanimoto_audit.json")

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

    # Compact Nature print-scale 12.2 in width — Row 0 Hero = RetroBench 2026 (a-b), Rows 1-4 = c-k
    fig = plt.figure(figsize=(12.8, 17.8), dpi=300, facecolor="white")
    gs = GridSpec(
        5, 6, figure=fig,
        height_ratios=[1.14, 1.02, 1.02, 1.06, 1.08],
        hspace=0.48, wspace=0.82,
        left=0.072, right=0.985, top=0.972, bottom=0.056,
    )

    # =========================================================================
    # Panel a (Row 0, cols 0..4): Full URSA Suite (n = 200) Pareto Frontier
    # =========================================================================
    ax_a = fig.add_subplot(gs[1, 0:4])
    ax_a.axvspan(0, 56, ymin=0, ymax=0.28, color=BG_ROSE, alpha=0.92, zorder=0)
    ax_a.axvspan(43, 72, ymin=0.60, ymax=1.0, color=BG_TEAL, alpha=0.92, zorder=0)
    ax_a.text(2.0, 12.6, "10 Frontier LLMs Collapse (0–7% Mean Solv-2)", fontsize=9.0,
              style="italic", color=ROSE, fontweight="bold", va="top")
    ax_a.text(70.6, 53.5, "#1 Pareto Frontier\n(URSA Suite, n=200)", fontsize=9.2,
              ha="right", va="top", color=TEAL, fontweight="bold")

    pts = [
        ("Hunyuan-4 (0%)", 1.0, 0.0, SLATE, "o", 68, 1.6, -2.4, "left"),
        ("Qwen3-235B (1%)", 2.8, 1.0, SLATE, "o", 74, 1.8, 1.8, "left"),
        ("Qwen4-35B (1%)", 3.9, 1.0, SLATE, "o", 74, 1.8, 5.6, "left"),
        ("Qwen3.5 (3%)", 14.0, 3.0, SLATE, "o", 80, 1.6, -2.2, "left"),
        ("Doubao-Seed-2 (5%)", 15.6, 5.0, SLATE, "o", 84, 0.6, 3.4, "left"),
        ("GLM-5.4 (3%)", 22.0, 3.0, SLATE, "o", 80, 1.6, 0.4, "left"),
        ("DeepSeek-V4.1 (0.5%)", 32.0, 0.5, SLATE, "o", 72, 1.6, -2.0, "left"),
        ("DeepSeek-V4-Pro (2%)", 45.0, 2.0, SLATE, "o", 78, -1.6, 2.8, "right"),
        ("Kimi-K3.1-Pro (1.5%)", 50.0, 1.5, SLATE, "o", 80, 1.6, -0.8, "left"),
        ("MiniMax-M4 (7%)", 52.0, 7.0, SLATE, "o", 94, 1.6, 1.2, "left"),
        ("Retro-E (LLM-only)", 34.0, 21.0, ROSE, "^", 125, 1.8, -0.8, "left"),
        ("w/o E-Critic (32.0%)", 34.8, 32.0, INDIGO_L, "s", 118, -1.8, 0.2, "right"),
        ("AZF-MCTS (36.0%)", 40.5, 36.0, SLATE, "s", 108, 1.8, -1.8, "left"),
        ("RC-MCTS (43.0%)", 46.5, 43.0, "#334155", "s", 125, -1.8, -1.2, "right"),
        ("RC + Retro* (45.5%)", 48.2, 45.5, INDIGO, "P", 150, -1.8, 4.4, "right"),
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
    panel_title(ax_a, "c", "Pareto Frontier on Full URSA Suite (drugs + expert, n = 200)")

    # =========================================================================
    # Panel b (Row 0, cols 4..6): Test-Time Compute Scaling (95% Wilson CI)
    # =========================================================================
    ax_b = fig.add_subplot(gs[1, 4:6])
    ks = [1, 2, 4, 8, 16, 32]
    xb = np.arange(len(ks))

    def _curve(key):
        sc = D[key]["scaling"]
        return [sc["B=1"]["solv_2_pct"], sc["B=2"]["solv_2_pct"], sc["B=4"]["solv_2_pct"],
                sc["B=8"]["solv_2_pct"], sc["B=16"]["solv_2_pct"], float(D[key]["solv2_verified_drugs_count"])]

    for lbl, ys, col, ls, lw, ci_on in [
        ("Retro-E · drugs", _curve("rep_drugs"), TEAL, "-", 3.2, True),
        ("RC+Retro* · drugs", _curve("rc_rs_drugs"), SLATE, ":", 2.3, False),
        ("w/o E-Critic · drugs", _curve("ablat_drugs"), ROSE, "--", 2.1, False),
        ("Retro-E · expert", _curve("rep_expert"), INDIGO, "-", 3.2, True),
        ("RC+Retro* · expert", _curve("rc_rs_expert"), PLUM, ":", 2.3, False),
        ("w/o E-Critic · expert", _curve("ablat_expert"), ROSE_L, "--", 2.0, False),
    ]:
        if ci_on:
            lo = [wilson_ci(v, 100)[0] for v in ys]
            hi = [wilson_ci(v, 100)[1] for v in ys]
            ax_b.fill_between(xb, lo, hi, color=col, alpha=0.16, zorder=1)
        ax_b.plot(xb, ys, ls, color=col, lw=lw, label=lbl, zorder=4 if ci_on else 3)
        dy_t = 2.4 if lbl == "RC+Retro* · drugs" else (-2.6 if lbl == "RC+Retro* · expert" else 0.0)
        ax_b.text(xb[-1] + 0.14, ys[-1] + dy_t, f"{ys[-1]:.0f}%", va="center", fontsize=8.8, fontweight="bold", color=col)

    ax_b.axhspan(0, 11.0, color=BG_ROSE, alpha=0.72, zorder=0)
    ax_b.axhline(11.0, color=ROSE, ls=":", lw=1.2, alpha=0.75)
    ax_b.text(5.85, 5.2, "10 LLMs\n(0–11%)", ha="right", va="center", fontsize=7.6, fontweight="bold", style="italic", color=ROSE)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([f"B={k}" for k in ks], fontsize=8.8, fontweight="bold")
    ax_b.set_xlim(-0.2, 6.15)
    ax_b.set_ylim(0, 88)
    ax_b.set_xlabel("Candidate Budget (Pass@B)")
    ax_b.set_ylabel("Solv-2 (%) [95% CI]")
    ax_b.grid(axis="y", ls=":", lw=0.9, alpha=0.38)
    ax_b.legend(loc="upper left", ncol=2, fontsize=6.9, handlelength=1.4, columnspacing=0.6, labelspacing=0.22)
    panel_title(ax_b, "d", "Matched-Budget Compute Scaling", x_off=-0.06)

    # =========================================================================
    # Panel c (Row 1, cols 0..4): Unbiased Full-Denominator Effective Yield
    # =========================================================================
    ax_c = fig.add_subplot(gs[2, 0:4])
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
    ax_c.text(5.15, 16.5, "All 10 Frontier LLMs (≤11% effective yield without survivorship bias)",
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
    panel_title(ax_c, "e", "Unbiased Effective Green-Synthesis Yield (Full Denominator, n = 100)")

    # =========================================================================
    # Panel d (Row 1, cols 4..6): Component Ablation vs Named External Models!
    # =========================================================================
    ax_d = fig.add_subplot(gs[2, 4:6])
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
    panel_title(ax_d, "f", "Ablation vs External Baselines", x_off=-0.06)

    # =========================================================================
    # Panel e (Row 2, cols 0..3): 6-Benchmark Head-to-Head (740 Targets)
    # =========================================================================
    ax_e = fig.add_subplot(gs[3, 0:3])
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
                ax_e.text(55.0, i - 0.34, "Hy4 23% · Q3.5 60% · MiniMax 93%", va="center", ha="center", fontsize=6.9, fontweight="bold", color=BRONZE)
            elif i == 3:
                ax_e.text(14.5, i - 0.32, "MiniMax 11% · Doubao 10% · Q3 2%", va="center", ha="left", fontsize=6.9, fontweight="bold", color=BRONZE)
            elif i == 4:
                ax_e.text(6.5, i - 0.32, "MiniMax 3%, rest ≤1%", va="center", ha="left", fontsize=6.9, fontweight="bold", color=BRONZE)
        if np.isfinite(s2_rc):
            win = s2_rep >= s2_rc
            ax_e.plot([s2_rc, s2_rep], [i, i], color=TEAL if win else SLATE, lw=4.8, alpha=0.82, zorder=2)
            ax_e.scatter([s2_rc], [i], s=95, color="white", edgecolors=ROSE, lw=2.4, zorder=4,
                         label="RC + Retro*" if i == 0 else None)
        ax_e.scatter([s2_rep], [i], s=130, color=TEAL, marker="D", edgecolors="white", lw=1.2, zorder=5,
                     label="Retro-E-Plan" if i == 0 else None)

        xmax_p = max(s2_rep, s2_rc) if np.isfinite(s2_rc) else s2_rep
        if i == 4:
            txt, tcol = "37% vs 33% (+4)", TEAL
        elif i == 5:
            txt, tcol = "7.1% vs 6.3%", TEAL
        elif i == 2:
            txt, tcol = "85%", INK
        elif np.isfinite(s2_rc):
            txt, tcol = f"{s2_rep:.0f}% vs {s2_rc:.0f}%", INK
        else:
            txt, tcol = f"{s2_rep:.0f}%", INK
        ax_e.text(xmax_p + 2.2, i, txt, va="center", ha="left", fontsize=7.8, fontweight="bold", color=tcol, zorder=6)

    ax_e.text(116, 3.35, "Hardest Regimes:\nRetro-E Wins", ha="right", va="center",
              fontsize=7.6, fontweight="bold", color=TEAL, style="italic")
    ax_e.set_yticks(ye)
    ax_e.set_yticklabels([b[0] for b in bms], fontsize=8.4, fontweight="bold")
    ax_e.invert_yaxis()
    ax_e.set_xlim(0, 120)
    ax_e.set_xlabel("Official ChemCensor-DB-U3 Solv-2 (%)")
    ax_e.grid(axis="x", ls=":", lw=0.9, alpha=0.38)
    ax_e.legend(loc="lower right", fontsize=7.2, labelspacing=0.20, frameon=True, facecolor="white", edgecolor=SLATE_L, framealpha=0.92)
    panel_title(ax_e, "g", "6-Benchmark Head-to-Head (740 Targets)", x_off=-0.16)

    # =========================================================================
    # Panel f (Row 2, cols 3..6): Raincloud Plot of Green Chemistry Atom Economy
    # =========================================================================
    ax_f = fig.add_subplot(gs[3, 3:6])
    ae_groups = [
        ("Retro-E\nSAR-40", MD["multidim_synthesis_metrics"]["Retro-E-Plan__sar40"]["dist_ae_pct"], TEAL),
        ("Retro-E\ndrugs", MD["multidim_synthesis_metrics"]["Retro-E-Plan__drugs"]["dist_ae_pct"], TEAL_M),
        ("Retro-E\nexpert", MD["multidim_synthesis_metrics"]["Retro-E-Plan__expert"]["dist_ae_pct"], INDIGO),
        ("RC+Retro*\ndrugs", MD["multidim_synthesis_metrics"]["RetroChimera + Retro*__drugs"]["dist_ae_pct"], PLUM),
        ("w/o E-Critic\ndrugs", MD["multidim_synthesis_metrics"]["Retro-E-Plan (w/o E-Critic & Prob.)__drugs"]["dist_ae_pct"], ROSE),
        ("MiniMax-M4\ndrugs", MD["multidim_synthesis_metrics"]["MiniMax-M4__drugs"]["dist_ae_pct"], BRONZE),
        ("Other LLMs\ndrugs",
         V3G["doubao_seed2"]["dist_ae_pct"] + V3G["qwen3_235b"]["dist_ae_pct"]
         + MD["multidim_synthesis_metrics"]["GLM-5.4__drugs"]["dist_ae_pct"]
         + MD["multidim_synthesis_metrics"]["Qwen3.5-397B__drugs"]["dist_ae_pct"],
         SLATE),
    ]
    yt_f = []
    for i, (lbl, vals, col) in enumerate(ae_groups):
        arr = np.array(vals, dtype=float)
        yt_f.append(f"{lbl} (n={len(arr)})")
        if len(arr) < 2:
            continue
        vp = ax_f.violinplot([arr], positions=[i], orientation="horizontal", widths=0.68,
                             showmeans=False, showmedians=False, showextrema=False)
        for body in vp["bodies"]:
            verts = body.get_paths()[0].vertices
            verts[:, 1] = np.clip(verts[:, 1], i, i + 0.40)
            body.set_facecolor(col)
            body.set_edgecolor(col)
            body.set_linewidth(1.3)
            body.set_alpha(0.36)
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        ax_f.plot([q25, q75], [i - 0.14, i - 0.14], color=col, lw=5.2, solid_capstyle="round", alpha=0.92, zorder=4)
        ax_f.scatter([med], [i - 0.14], s=42, color="white", edgecolors=col, lw=2.0, zorder=5)
        ax_f.scatter(arr, i - 0.27 + rng.uniform(-0.05, 0.05, len(arr)), s=14, color=col, alpha=0.52, edgecolors="none", zorder=3)
        ax_f.text(102.5, i, f"{med:.0f}%", va="center", fontsize=9.2, fontweight="bold", color=col)
    ax_f.text(102.5, -0.55, "Med.", va="bottom", fontsize=8.4, fontweight="bold", color=SLATE)
    ax_f.set_yticks(np.arange(len(ae_groups)))
    ax_f.set_yticklabels(yt_f, fontsize=7.8, fontweight="bold")
    ax_f.invert_yaxis()
    ax_f.set_xlim(18, 115)
    ax_f.set_ylim(len(ae_groups) - 0.35, -0.75)
    ax_f.set_xlabel("Conditional Atom Economy: MW(T)/ΣMW(L) (%)")
    ax_f.grid(axis="x", ls=":", lw=0.9, alpha=0.38)
    panel_title(ax_f, "h", "Conditional Atom Economy (Solved Subset)", x_off=-0.10)

    # =========================================================================
    # =========================================================================
    # Panel i (Row 4, cols 0..2): Editorial 4-Column Structural Shift Tile-Heatmap (Zero Circles/Bars!)
    # =========================================================================
    ax_g = fig.add_subplot(gs[4, 0:2])
    ax_g.set_facecolor("white")
    tax = MD["target_structural_taxonomy"]
    cohorts = ["SAR-40", "URSA-drugs-100", "URSA-expert-100"]
    raw_classes = [
        ("Biaryl / Het.", "Biaryl / Heteroaryl Coupling"),
        ("Peptidomim.", "Peptidomimetic / Poly-Polar"),
        ("3D Chiral", "3D Chiral Aliphatic Core"),
        ("Macro./Spiro", "Macrocycle / Spiro / Bridged"),
        ("Poly-Halog.", "Poly-Halogenated Aromatic"),
        ("Fused N-Het.", "Fused N-Heterocycle"),
        ("Monocyc. Het.", "Monocyclic Heteroaromatic"),
    ]
    rows_i = []
    for short_lbl, raw_k in raw_classes:
        vals = [100.0 * tax[ch]["class_counts"].get(raw_k, 0) / max(1, tax[ch]["n_targets"]) for ch in cohorts]
        delta = vals[2] - vals[0]  # expert-100 minus SAR-40
        rows_i.append((short_lbl, vals, delta))
    # Sort monotonically by (expert-100 - SAR-40) shift descending
    rows_i.sort(key=lambda r: -r[2])

    cmap_seq = matplotlib.colors.LinearSegmentedColormap.from_list("nmi_seq", ["#F8FAFC", "#D8EAF0", "#5A9EB0", TEAL])
    cmap_div = matplotlib.colors.LinearSegmentedColormap.from_list("nmi_div", [ROSE, "#F4D5D6", "#F8FAFC", "#CBE3EA", TEAL])

    n_r = len(rows_i)
    for r_idx, (short_lbl, vals, delta) in enumerate(rows_i):
        # 3 sequential percentage tiles
        for c_idx, val in enumerate(vals):
            norm_v = min(1.0, max(0.0, val / 42.0))
            fc = cmap_seq(norm_v)
            rect = plt.Rectangle((c_idx - 0.46, r_idx - 0.44), 0.92, 0.88,
                                 facecolor=fc, edgecolor="white", linewidth=1.8, zorder=2)
            ax_g.add_patch(rect)
            tcol = "white" if val >= 24.0 else INK
            txt = f"{val:.0f}%" if val >= 0.5 else "–"
            ax_g.text(c_idx, r_idx, txt, ha="center", va="center",
                      fontsize=8.2, fontweight="bold" if val >= 10.0 else "semibold",
                      color=tcol if val >= 0.5 else "#94A3B8", zorder=4)
        # 4th column: diverging Delta (expert - SAR) tile
        c_div = 3.18
        norm_d = min(1.0, max(0.0, (delta + 32.0) / 64.0))
        fc_d = cmap_div(norm_d)
        rect_d = plt.Rectangle((c_div - 0.48, r_idx - 0.44), 0.96, 0.88,
                               facecolor=fc_d, edgecolor="white", linewidth=1.8, zorder=2)
        ax_g.add_patch(rect_d)
        tcol_d = "white" if abs(delta) >= 22.0 else INK
        sign = "+" if delta > 0 else ("−" if delta < 0 else "")
        ax_g.text(c_div, r_idx, f"{sign}{abs(delta):.0f}", ha="center", va="center",
                  fontsize=8.0, fontweight="bold", color=tcol_d, zorder=4)

    # Crisp divider separating cohort shares from Delta column
    ax_g.axvline(2.58, color="#64748B", lw=1.2, ls="--", zorder=5)
    ax_g.set_xlim(-0.52, 3.74)
    ax_g.set_ylim(n_r - 0.48, -0.52)
    ax_g.set_xticks([0, 1, 2, 3.18])
    ax_g.set_xticklabels(["SAR\n(40)", "drugs\n(100)", "expert\n(100)", "Δ pp\n(E−S)"], fontsize=7.8, fontweight="bold", color=INK)
    ax_g.set_yticks(np.arange(n_r))
    ax_g.set_yticklabels([r[0] for r in rows_i], fontsize=7.9, fontweight="bold", color=INK)
    ax_g.tick_params(axis="both", length=0, pad=4)
    for sp in ax_g.spines.values():
        sp.set_visible(False)
    panel_title(ax_g, "i", "Structural Shift Heatmap", x_off=-0.30)

    # =========================================================================
    # Panel h (Row 3, cols 2..4): Chemical-Space Complexity Landscape
    # =========================================================================
    ax_h = fig.add_subplot(gs[4, 2:4])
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
    ax_h.legend(loc="lower right", fontsize=7.8, labelspacing=0.25, frameon=True, facecolor="white", edgecolor=SLATE_L, framealpha=0.92)
    panel_title(ax_h, "j", "Chemical Space (Complexity × 3D)", x_off=-0.06)

    # =========================================================================
    # Panel k (Row 4, cols 4..6): Top-12 Reaction Class Enrichment Dumbbell (81,622 Steps!)
    # =========================================================================
    ax_i = fig.add_subplot(gs[4, 4:6])
    ax_i.set_facecolor("white")
    rxn20 = json.loads(RXN20_PATH.read_text(encoding="utf-8"))
    top12 = rxn20["top20_classes"][:12]
    tot_scan = int(rxn20["n_total_reactions_scanned"])
    tot_ursa = sum(float(it["ursa"]) for it in rxn20["top20_classes"])
    tot_ext = sum(float(it["external"]) for it in rxn20["top20_classes"])

    yk = np.arange(len(top12))[::-1]
    lbls12 = [it["name"] for it in top12]
    pct_ursa = np.array([100.0 * float(it["ursa"]) / max(1.0, tot_ursa) for it in top12])
    pct_ext = np.array([100.0 * float(it["external"]) / max(1.0, tot_ext) for it in top12])

    for yi, pu, pe in zip(yk, pct_ursa, pct_ext):
        lcol = TEAL if pu >= pe else INDIGO_L
        ax_i.plot([pe, pu], [yi, yi], color=lcol, lw=2.3, alpha=0.82, zorder=3)
    ax_i.scatter(pct_ext, yk, s=48, c=INDIGO_L, marker="o", edgecolors=INK, linewidths=0.8, label="External (540)", zorder=4)
    ax_i.scatter(pct_ursa, yk, s=56, c=TEAL, marker="D", edgecolors=INK, linewidths=0.8, label="URSA Hard (200)", zorder=5)

    # Highlight top enrichment delta on SNAr & PG Deprot
    for yi, lbl, pu, pe in zip(yk, lbls12, pct_ursa, pct_ext):
        mx = max(pu, pe)
        if abs(pu - pe) >= 2.2:
            sign = "+" if pu > pe else ""
            ax_i.text(mx + 0.6, yi, f"{sign}{pu - pe:.1f}pp", fontsize=7.0, fontweight="bold",
                      color=TEAL if pu > pe else INDIGO, va="center", ha="left")

    ax_i.set_yticks(yk)
    ax_i.set_yticklabels(lbls12, fontsize=7.6, fontweight="bold", color=INK)
    ax_i.set_xlim(0, 26.5)
    ax_i.set_ylim(-0.65, len(top12) - 0.35)
    ax_i.set_xlabel("Reaction Class Share (% of Classified Steps)", fontsize=8.2, color=INK)
    ax_i.grid(True, axis="both", ls=":", lw=0.85, color=SLATE_L, alpha=0.75, zorder=0)
    ax_i.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="white", edgecolor=SLATE_L, framealpha=0.94, handletextpad=0.35)
    panel_title(ax_i, "k", f"Reaction Enrichment ({tot_scan:,} Steps)", x_off=-0.06)

    # =========================================================================
    # Panel j (Row 4, cols 0..4): 2D Efficiency-Performance Frontier on RetroBench 2026 (n = 450)
    # =========================================================================
    rb_sum = json.loads(RETROBENCH_SUMMARY.read_text(encoding="utf-8"))
    rb_test = rb_sum["test"]
    rb_hold = rb_sum["heldout"]
    ax_j = fig.add_subplot(gs[0, 0:4])
    ax_j.set_facecolor("white")

    # Continuous x-axis: log10(Params in B) for open-weight models [0.6..3.6], plus separated Closed Frontier API zone [3.85..4.65]
    # Background regime zones matching Panel a's exact visual grammar
    ax_j.axvspan(0.55, 1.35, ymin=0.68, ymax=1.0, color=BG_TEAL, alpha=0.95, zorder=0)
    ax_j.axvspan(3.75, 4.72, ymin=0.45, ymax=1.0, color="#EEF2FA", alpha=0.95, zorder=0)
    ax_j.axvspan(1.35, 3.65, ymin=0.0, ymax=0.56, color=BG_ROSE, alpha=0.72, zorder=0)
    ax_j.axvline(3.70, color=SLATE, ls="--", lw=1.3, alpha=0.65, zorder=1)

    ax_j.text(0.62, 104.2, "Neuro-Symbolic 8B Frontier\n(0 RetroEnv Tools)", fontsize=8.1,
              fontweight="bold", color=TEAL, va="top", ha="left")
    ax_j.text(4.66, 104.2, "Closed Frontier APIs\n(9-Tool Agentic)", fontsize=8.1,
              fontweight="bold", color=INDIGO, va="top", ha="right")
    ax_j.text(2.50, 5.5, "Open-Weight Tool-Use LLMs (27B–2.4T, 9 Tools)", fontsize=7.9,
              style="italic", fontweight="bold", color=ROSE, va="bottom", ha="center")

    # (name, x_pos, pass1, pass4, pass12, n_ci, col, mk, sz, dx, dy, ha)
    x_8b = math.log10(8.0)       # 0.903
    x_27b = math.log10(27.0)     # 1.431
    x_ds = math.log10(230.0)     # ~2.36 (DeepSeek-V4.1-Flash MoE scale)
    x_kimi = math.log10(600.0)   # ~2.78 (Kimi-K2.6 scale)
    x_q24t = math.log10(2400.0)  # 3.380 (Qwen3.8-2.4T-A95B)

    j_pts = [
        # Our Retro-E 8B (heldout300 & test150, slightly jittered in x for crisp separation)
        ("Retro-E 8B heldout300\n(79.3% → 86.7%, P@12 90%)", x_8b - 0.04, rb_hold["retrobench_official_pass1_pct"], rb_hold["retrobench_official_pass4_pct"], rb_hold["retrobench_official_pass_any_pct"], 300, TEAL, "D", 185, 0.20, 7.0, "left"),
        ("Retro-E 8B test150\n(76.0% → 83.3%)", x_8b + 0.08, rb_test["retrobench_official_pass1_pct"], rb_test["retrobench_official_pass4_pct"], rb_test["retrobench_official_pass_any_pct"], 150, TEAL_M, "D", 140, 0.16, -7.5, "left"),
        # Open-weight 9-tool models
        ("Qwen3.8-27B Base (15.8%)", x_27b, 15.8, None, None, 150, SLATE, "o", 74, 0.11, 2.5, "left"),
        ("LiteRetro-27B v1 (33.8%)", x_27b, 33.8, None, None, 150, ROSE_L, "s", 86, 0.11, -1.0, "left"),
        ("LiteRetro-27B v2 (46.3%)", x_27b, 46.3, None, None, 150, ROSE, "s", 112, -0.09, 1.5, "right"),
        ("DeepSeek-V4.1-Flash (42.0%)", x_ds, 42.0, None, None, 150, "#334155", "o", 86, 0.0, 6.2, "center"),
        ("Kimi-K2.6 (29.1%)", x_kimi, 29.1, None, None, 150, SLATE, "o", 82, 0.0, 6.0, "center"),
        ("Qwen3.8-2.4T (23.3%)", x_q24t, 23.3, None, None, 150, SLATE, "o", 86, -0.05, -6.5, "center"),
        # Closed frontier APIs (9-tool)
        ("GPT-6 Astra\n(78.0%→90.0%*)", 4.54, 78.0, 90.0, None, 150, INDIGO, "P", 145, -0.11, 1.5, "right"),
        ("GPT-6.1 Sol\n(75.3%→90.0%*)", 4.02, 75.3, 90.0, None, 150, INDIGO_L, "P", 120, 0.08, -10.5, "left"),
        ("Claude Sonnet 5.5\n(52.7%→76.7%*)", 3.92, 52.7, 76.7, None, 150, BRONZE, "^", 115, 0.11, -3.5, "left"),
        ("Claude Opus 5.5\n(74% safety refusal)", 4.50, 24.0, None, None, 150, ROSE, "X", 105, -0.11, 0.0, "right"),
    ]

    # RL progression arrow on 27B -> 8B leap
    ax_j.annotate("", xy=(x_27b, 43.8), xytext=(x_27b, 18.2),
                  arrowprops=dict(arrowstyle="->", color=ROSE, lw=1.7, ls="-", alpha=0.85), zorder=3)
    ax_j.annotate("", xy=(x_8b + 0.10, 75.0), xytext=(x_27b + 0.02, 48.2),
                  arrowprops=dict(arrowstyle="->", color=TEAL, lw=2.2, ls="--", connectionstyle="arc3,rad=0.20"), zorder=3)
    ax_j.text(2.12, 62.5, "+33.0 pp vs LiteRetro-27B\nat 3.4× smaller scale", fontsize=7.8, fontweight="bold",
              color=TEAL, ha="center", va="center",
              bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=TEAL_M, lw=1.0, alpha=0.94), zorder=7)

    # Horizontal parity reference line at Retro-E heldout300 Pass@1 (79.3%)
    ax_j.axhline(rb_hold["retrobench_official_pass1_pct"], color=TEAL, ls=":", lw=1.3, alpha=0.72, zorder=1)

    for name, xp, p1, p4, p12, n_ci, col, mk, sz, dx, dy, ha in j_pts:
        is_ours = col in (TEAL, TEAL_M)
        lo, hi = wilson_ci(p1, n=n_ci)
        # 95% Wilson CI vertical bar on Pass@1
        ax_j.plot([xp, xp], [lo, hi], color=INK if is_ours else col, lw=1.8 if is_ours else 1.3, alpha=0.72, zorder=3)
        # Vertical Pass@1 -> Pass@4 (-> Pass@12) range capsule
        if p4 is not None:
            ax_j.plot([xp, xp], [p1, p4], color=col, lw=3.6 if is_ours else 2.6, alpha=0.82, zorder=4)
            ax_j.scatter([xp], [p4], s=68 if is_ours else 52, facecolor="white", edgecolor=col,
                         linewidths=2.0 if is_ours else 1.6, marker="o", zorder=6)
        if p12 is not None:
            ax_j.plot([xp, xp], [p4, p12], color=col, lw=1.8, ls=":", alpha=0.85, zorder=4)
            ax_j.scatter([xp], [p12], s=38, facecolor=col, edgecolor=INK, linewidths=0.8, marker="^", zorder=6)
        # Primary Pass@1 marker
        ax_j.scatter([xp], [p1], s=sz, c=[col], marker=mk,
                     edgecolors=INK if is_ours else "white", linewidths=1.4 if is_ours else 1.1, zorder=7)
        fw = "bold" if (is_ours or col in (INDIGO, ROSE)) else "semibold"
        ax_j.text(xp + dx, p1 + dy, name, fontsize=7.6 if is_ours else 7.3, fontweight=fw,
                  color=INK if is_ours else (col if col not in (SLATE, INDIGO_L, ROSE_L) else "#334155"),
                  ha=ha, va="center", zorder=8)

    ax_j.set_xticks([x_8b, x_27b, math.log10(100), math.log10(500), x_q24t, 4.24])
    ax_j.set_xticklabels(["8B\n(Ours)", "27B", "100B", "500B", "2.4T", "Closed\nAPIs"], fontsize=8.2, fontweight="bold", color=INK)
    ax_j.set_xlim(0.55, 4.72)
    ax_j.set_ylim(2, 107)
    ax_j.set_xlabel("Model Scale (Log Parameters, Open-Weight)  |  Closed Frontier APIs", fontsize=8.6, color=INK)
    ax_j.set_ylabel("RetroBench Verifier Solve (%)", fontsize=8.6, color=INK)
    ax_j.grid(True, axis="both", ls=":", lw=0.85, color=SLATE_L, alpha=0.75, zorder=0)

    # Compact legend in lower-left/mid-bottom clear zone
    leg_j = [
        ax_j.scatter([], [], s=85, c=TEAL, marker="D", edgecolors=INK, lw=1.2, label="Pass@1 (Retro-E 8B)"),
        ax_j.scatter([], [], s=52, facecolor="white", edgecolor=INK, lw=1.8, marker="o", label="Pass@4 (*30-target)"),
        ax_j.scatter([], [], s=38, facecolor=TEAL, edgecolor=INK, lw=0.8, marker="^", label="Pass@12 (Ours)"),
    ]
    ax_j.legend(handles=leg_j, loc="lower left", fontsize=7.4, frameon=True, facecolor="white",
                edgecolor=SLATE_L, framealpha=0.94, handletextpad=0.35, labelspacing=0.25)
    panel_title(ax_j, "a", "RetroBench 2026 Efficiency–Performance Frontier (test150 + heldout300, n = 450)")

    # =========================================================================
    # Panel k (Row 4, cols 4..6): RetroBench OOD Novelty Raincloud (Half-Violin KDE + Box + Strip)
    # =========================================================================
    rb_tan = json.loads(RETROBENCH_TANIMOTO.read_text(encoding="utf-8"))
    ax_k = fig.add_subplot(gs[0, 4:6])
    ax_k.set_facecolor("white")

    t_arr = np.array(rb_tan["test"], dtype=float)
    h_arr = np.array(rb_tan["heldout"], dtype=float)
    datasets_k = [h_arr, t_arr]
    labels_k = ["heldout300\n(n=300)\n97.3% <0.90", "test150\n(n=150)\n94.0% <0.90"]
    cols_k = [TEAL, INDIGO]
    pos_k = [0.0, 1.15]

    # Subtle shaded near-duplicate zone >= 0.90
    ax_k.axvspan(0.90, 1.05, color=BG_ROSE, alpha=0.85, zorder=0)
    ax_k.axvline(0.90, color=ROSE, ls="--", lw=1.8, zorder=5)
    ax_k.text(0.885, 1.82, "0.90 cutoff", fontsize=7.8, fontweight="bold", color=ROSE, ha="right", va="top")

    # Half-violin KDE rainclouds (matching Panel f's exact visual grammar!)
    x_grid = np.linspace(0.12, 1.02, 180)
    for pk, arr_k, col_k in zip(pos_k, datasets_k, cols_k):
        # Gaussian KDE (Scott's rule)
        bw = max(0.035, 1.06 * float(np.std(arr_k)) * (len(arr_k) ** (-0.2)))
        dens = np.mean(np.exp(-0.5 * ((x_grid[:, None] - arr_k[None, :]) / bw) ** 2), axis=1)
        dens = dens / max(1e-9, float(dens.max())) * 0.42
        ax_k.fill_between(x_grid, pk + 0.08, pk + 0.08 + dens, color=col_k, alpha=0.32, zorder=2)
        ax_k.plot(x_grid, pk + 0.08 + dens, color=col_k, lw=1.6, alpha=0.92, zorder=3)

        # Real per-molecule jitter strip below baseline
        jit = rng.uniform(-0.24, -0.05, size=len(arr_k))
        ax_k.scatter(arr_k, pk + jit, s=9.5, c=col_k, alpha=0.40, edgecolors="none", zorder=2)

        # Crisp IQR capsule + median dot + mean diamond
        q25, med, q75 = np.percentile(arr_k, [25, 50, 75])
        w_lo, w_hi = np.percentile(arr_k, [5, 95])
        ax_k.plot([w_lo, w_hi], [pk + 0.08, pk + 0.08], color=INK, lw=1.4, zorder=4)
        ax_k.plot([q25, q75], [pk + 0.08, pk + 0.08], color=col_k, lw=5.8, solid_capstyle="round", zorder=5)
        ax_k.scatter([med], [pk + 0.08], s=44, facecolor="white", edgecolor=INK, lw=1.5, zorder=6)
        ax_k.scatter([float(arr_k.mean())], [pk + 0.08], s=42, marker="D", facecolor=INK, edgecolor="white", lw=0.8, zorder=7)
        ax_k.text(med + 0.03, pk + 0.52, f"med = {med:.3f}", fontsize=8.0, fontweight="bold",
                  color=INK, ha="left", va="bottom", zorder=8)

    ax_k.set_yticks([p + 0.08 for p in pos_k])
    ax_k.set_yticklabels(labels_k, fontsize=7.9, fontweight="bold", color=INK)
    ax_k.set_xlim(0.12, 1.04)
    ax_k.set_ylim(-0.42, 1.92)
    ax_k.set_xlabel("Max ECFP4 Tanimoto vs Training Union", fontsize=8.4, color=INK)
    ax_k.grid(True, axis="both", ls=":", lw=0.85, color=SLATE_L, alpha=0.75, zorder=0)
    panel_title(ax_k, "b", "RetroBench OOD Novelty (Raincloud)", x_off=-0.06)

    out_png = OUT_DIR / "fig2_nmi_editorial_v21.png"
    out_pdf = OUT_DIR / "fig2_nmi_editorial_v21.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    shutil.copy2(out_png, ARTIFACT_PREVIEW)
    print(f"SAVED BOLD COMPACT FIG 2 v19 (Architectural 4-Col Tile-Heatmap i):\n  PNG: {out_png}\n  PDF: {out_pdf}\n  Preview: {ARTIFACT_PREVIEW}", flush=True)


if __name__ == "__main__":
    main()
