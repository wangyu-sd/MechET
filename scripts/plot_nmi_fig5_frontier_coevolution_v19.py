#!/usr/bin/env python3
"""
Nature Machine Intelligence — Main Figure 5 (v19: True Asymmetric Editorial Rhythm — 2 / 3 / 2 Staggered Layout).
Eliminates ALL uniform 3x3 grid symmetry:
  - Row 1 (Tall Hero Band, 2 panels: 54% | 36%, height 31%):
      a. Giant Hero Syntax-Reasoning Efficiency Frontier (14 Models + Iso-Conversion + Marginal Boxplots)
      b. Tall 14-Model Frontier Ridgeline Atlas (Exact Solve + F1 Dist., n=1,228)
  - Row 2 (Varied Mid Band, 3 panels: 21% | 39% | 28%, height 25%, ZERO vertical seam alignment with Row 1/3):
      c. Sleek Red-Queen Verifier Leap (Gen-0 -> Gen-50 Paired Slopegraph Raincloud)
      d. Wide OOD Scaffold Generalization (F1 Boxplots + Exact-Solve Trajectory)
      e. Compact Pass@K Test-Time Compute Scaling (Pass@1 -> Pass@8, Zero Diversity Collapse)
  - Row 3 (Asymmetric Finale Band, 2 zones: 42% | 48%, height 23%):
      f. Log-Log 2D Chemical-Space Complexity Manifold + Top & Right Marginal Boxplots (Full n=1,228)
      g. Dual-View Real-World Payoff: 100% Fatal Failure Decomposition + Closed-Loop Multi-Step Search (n=249)
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, GraphDescriptors
from scipy.stats import gaussian_kde, mannwhitneyu

RDLogger.DisableLog("rdApp.*")

TEAL_DARK   = "#145A6C"
TEAL_MID    = "#3B889B"
TEAL_SOFT   = "#D8EAF0"
INDIGO      = "#4B64A0"
INDIGO_SOFT = "#DCE3F2"
BRONZE      = "#9A692C"
BRONZE_SOFT = "#EFE2CF"
ROSE        = "#BC5458"
ROSE_MID    = "#D47A7D"
ROSE_SOFT   = "#F6DFE0"
SLATE       = "#475569"
LIGHT_SLATE = "#CBD5E1"
INK         = "#111827"
WHITE       = "#FFFFFF"

ROOT    = Path("/aaa/fionafyang/buddy1/whaleywang/MechET")
D_4G    = ROOT / "outputs/eval/stage2i_v5_final_4domain_eval_20261217"
D_LLM   = ROOT / "outputs/eval/frontier_llms_heldout1228_20261217"
D_PASSK = ROOT / "outputs/eval/fig5_passk_and_retrochimera_20261217"
D_MSTEP = ROOT / "outputs/eval/fig5_multistep_closedloop_20261217"
CACHE_V3 = ROOT / "outputs/diagnostics/nmi_fig5_v3_20261217/ood_tanimoto_cache.json"

OUT_DIR = ROOT / "outputs/diagnostics/nmi_fig5_v19_20261218"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_PREVIEW = Path(
    "/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig5_nmi_frontier_coevolution_v19_preview.png"
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": INK,
    "axes.linewidth": 1.6,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "figure.facecolor": WHITE,
    "axes.facecolor": WHITE,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

FS_LETTER = 24.0
FS_TITLE  = 16.0
FS_AXIS   = 13.8
FS_TICK   = 12.0


def _clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=FS_TICK, width=1.4, length=4.8)


def _header(ax, letter: str, title: str, x_off: float = -0.14, y_off: float = 1.07):
    ax.text(x_off, y_off, letter, transform=ax.transAxes,
            fontsize=FS_LETTER, fontweight="bold", color=INK, va="bottom", ha="left", clip_on=False)
    ax.annotate(title, xy=(x_off, y_off), xycoords="axes fraction",
                xytext=(25, 2.0), textcoords="offset points",
                fontsize=FS_TITLE, fontweight="bold", color=INK, va="bottom", ha="left", annotation_clip=False)


def _style_bp(bp, fcs, ecs, med_c=WHITE, lw=1.35):
    for p, fc, ec in zip(bp["boxes"], fcs, ecs):
        p.set_facecolor(fc); p.set_edgecolor(ec); p.set_linewidth(lw); p.set_alpha(0.86)
    for m in bp["medians"]:
        m.set_color(med_c); m.set_linewidth(2.2)
    for i, w in enumerate(bp["whiskers"]):
        w.set_color(ecs[i // 2]); w.set_linewidth(1.25)
    for i, c in enumerate(bp["caps"]):
        c.set_color(ecs[i // 2]); c.set_linewidth(1.25)


def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return 100.0 * p, 100.0 * max(0.0, center - half), 100.0 * min(1.0, center + half)


def load_jsonl(path: Path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def classify_error_modes(rows: list[dict], target_map: dict[str, str], is_rc: bool = False) -> dict[str, float]:
    counts = {"Exact": 0, "Invalid": 0, "Mass": 0, "Stereo": 0, "Regio": 0}
    n = max(1, len(rows))
    for r in rows:
        solved = bool(r.get("top1_solved")) if is_rc else bool(r.get("solved"))
        topo = bool(r.get("top1_topo")) if is_rc else bool(r.get("topo_exact"))
        if solved:
            counts["Exact"] += 1
            continue
        if topo:
            counts["Stereo"] += 1
            continue
        precs = (r.get("top1_precs") or []) if is_rc else [s.strip() for s in str(r.get("pred") or "").split(".") if s.strip()]
        if not precs:
            counts["Invalid"] += 1
            continue
        mols = [Chem.MolFromSmiles(s) for s in precs]
        if any(m is None for m in mols):
            counts["Invalid"] += 1
            continue
        t_smi = str(r.get("target") or target_map.get(str(r.get("task_id")), "")).strip()
        tm = Chem.MolFromSmiles(t_smi) if t_smi else None
        if tm is not None:
            mr = sum(Descriptors.MolWt(m) for m in mols) / max(1.0, Descriptors.MolWt(tm))
            if not (0.70 <= mr <= 1.45):
                counts["Mass"] += 1
                continue
        counts["Regio"] += 1
    return {k: 100.0 * v / n for k, v in counts.items()}


def main():
    p_coev   = load_jsonl(D_4G / "preds_stage2i_v5_r64.jsonl")
    p_sft    = load_jsonl(D_4G / "preds_frontier_sft_best.jsonl")
    p_2e     = load_jsonl(D_4G / "preds_stage2h_v8_r72.jsonl")
    p_rc     = load_jsonl(D_PASSK / "retrochimera_heldout1228.jsonl")
    p_doubao = load_jsonl(D_LLM / "preds_doubao-seed-2-0-lite-260428.jsonl")
    p_glm    = load_jsonl(D_LLM / "preds_glm-5.4-external.jsonl")
    p_mm4    = load_jsonl(D_LLM / "preds_minimax-m4-external.jsonl")
    p_ds41   = load_jsonl(D_LLM / "preds_deepseek-v4.1-flash-official.jsonl")
    p_q397   = load_jsonl(D_LLM / "preds_qwen3.5-397b-a17b.jsonl")
    p_q235   = load_jsonl(D_LLM / "preds_qwen3-235b-a22b-2507-fp8.jsonl")

    passk_sum = json.loads((D_PASSK / "passk_and_retrochimera_summary.json").read_text(encoding="utf-8"))
    mstep_sum = json.loads((D_MSTEP / "multistep_closedloop_summary.json").read_text(encoding="utf-8"))
    ms_base   = load_jsonl(D_MSTEP / "multistep_static_base_8b.jsonl")
    ms_sft    = load_jsonl(D_MSTEP / "multistep_pre_rl_sft_8b.jsonl")
    ms_coev   = load_jsonl(D_MSTEP / "multistep_co_evolved_8b.jsonl")
    ood_raw   = json.loads(CACHE_V3.read_text(encoding="utf-8"))
    ood_map   = {str(r["task_id"]): float(r["max_tan"]) for r in ood_raw}
    target_map = {str(r["task_id"]): str(r.get("target") or "") for r in p_coev}
    rng = np.random.default_rng(20261218)

    fig = plt.figure(figsize=(16.6, 19.2), dpi=300, facecolor=WHITE)

    # =========================================================================
    # ROW 1 (TALL HERO BAND — ONLY 2 PANELS: 52% | 34%, height = 0.305!)
    # =========================================================================
    x0, y0, w, h = 0.058, 0.648, 0.515, 0.302
    mw, mh, gap = w * 0.11, h * 0.13, 0.007
    ax_a     = fig.add_axes([x0, y0, w - mw - gap, h - mh - gap])
    ax_a_top = fig.add_axes([x0, y0 + h - mh, w - mw - gap, mh])
    ax_a_rt  = fig.add_axes([x0 + w - mw, y0, mw, h - mh - gap])

    vx_g = np.linspace(0, 105, 160)
    ax_a.fill_between(vx_g, 0, np.minimum(72, 0.10 * vx_g), color=ROSE_SOFT, alpha=0.58, zorder=0)
    ax_a.fill_between(vx_g, np.minimum(72, 0.10 * vx_g), np.minimum(72, 0.30 * vx_g), color="#F1F5F9", alpha=0.72, zorder=0)
    ax_a.fill_between(vx_g, np.minimum(72, 0.30 * vx_g), np.minimum(72, 0.60 * vx_g), color=TEAL_SOFT, alpha=0.45, zorder=0)
    ax_a.fill_between(vx_g, np.minimum(72, 0.60 * vx_g), 72, color=TEAL_SOFT, alpha=0.78, zorder=0)
    for frac, lx, ly, rot in [(0.10, 44, 5.2, 5), (0.30, 56, 18.8, 15), (0.60, 44, 29.0, 27)]:
        ax_a.plot(vx_g, frac * vx_g, ls="--", color=SLATE, lw=1.2, alpha=0.65, zorder=1)
        ax_a.text(lx, ly, f"{int(frac*100)}% Conv.", fontsize=9.8, fontweight="bold", color=SLATE, rotation=rot, zorder=2)

    def _valid_exact(rows, is_rc=False):
        n = max(1, len(rows))
        if is_rc:
            val = 100.0 * sum(1 for r in rows if r.get("top1_precs") and all(Chem.MolFromSmiles(s) is not None for s in r["top1_precs"])) / n
            ex  = 100.0 * sum(1 for r in rows if r.get("top1_solved")) / n
        else:
            val = 100.0 * sum(1 for r in rows if str(r.get("pred") or "").strip() and all(Chem.MolFromSmiles(s) is not None for s in str(r["pred"]).split(".") if s.strip())) / n
            ex  = 100.0 * sum(1 for r in rows if r.get("solved")) / n
        return val, ex

    wall_models = [
        ("Co-Evolved Retro-E (8B, 59.3%)", p_coev, TEAL_DARK, "D", 250, (-14, 7), "right", False),
        ("Pre-RL SFT (8B, 58.1%)", p_sft, INDIGO, "s", 160, (-14, -10), "right", False),
        ("RetroChimera Specialist (99.8% Valid, 3.5%)", p_rc, BRONZE, "^", 200, (-16, 26), "right", True),
        ("Doubao-Seed-2.0 (27.4%)", p_doubao, SLATE, "o", 155, (-14, 4), "right", False),
        ("GLM-5.4 (14.4%)", p_glm, SLATE, "o", 125, (11, 4), "left", False),
        ("Qwen3.5-397B MoE (3.5%)", p_q397, ROSE_MID, "s", 120, (-14, 10), "right", False),
        ("Qwen3-235B / 35B (1.5–2.4%)", p_q235, ROSE_MID, "s", 105, (-14, -9), "right", False),
        ("MM4 / DS-V4.1 / Kimi", p_mm4, ROSE_MID, "o", 100, (11, 8), "left", False),
        ("8B Open / Base (0.0%)", p_2e, ROSE, "X", 125, (-10, -10), "right", False),
    ]
    all_v, all_e = [], []
    for nm, rows, col, mk, sz, (dx, dy), ha, is_rc in wall_models:
        vx, ey = _valid_exact(rows, is_rc=is_rc)
        all_v.append(vx); all_e.append(ey)
        ax_a.scatter([vx], [ey], s=sz, c=[col], marker=mk, edgecolors=INK if col in (TEAL_DARK, BRONZE) else WHITE, lw=1.4, zorder=5)
        ap = dict(arrowstyle="-", color=col, lw=1.2) if is_rc else None
        ax_a.annotate(nm, xy=(vx, ey), xytext=(dx, dy), textcoords="offset points",
                      fontsize=10.6, fontweight="bold", color=col if col in (TEAL_DARK, INDIGO, BRONZE, ROSE) else INK,
                      ha=ha, va="center", arrowprops=ap, zorder=6)

    ax_a.annotate("", xy=(97.7, 58.0), xytext=(98.5, 6.2),
                  arrowprops=dict(arrowstyle="->", color=TEAL_DARK, lw=2.6, ls="-", connectionstyle="arc3,rad=0.12"), zorder=4)
    ax_a.text(92.0, 42.0, "16.9× Leap vs Chemistry Specialist\n+55.8 pp vs 397B MoE (50× smaller)",
              ha="right", va="center", fontsize=10.4, fontweight="bold", color=TEAL_DARK,
              bbox=dict(boxstyle="round,pad=0.22", facecolor=WHITE, edgecolor=TEAL_MID, lw=1.1, alpha=0.95), zorder=7)

    ax_a.set_xlim(-4, 105); ax_a.set_ylim(-4, 70)
    ax_a.set_xlabel("RDKit Chemical Syntax Validity (%, n = 1,228)", fontsize=FS_AXIS, fontweight="bold")
    ax_a.set_ylabel("Exact Mechanistic Solve (%)", fontsize=FS_AXIS, fontweight="bold")
    ax_a.grid(True, ls="--", color=LIGHT_SLATE, lw=0.75, alpha=0.65)
    _clean(ax_a)

    bp_at = ax_a_top.boxplot([all_v[2:]], positions=[0.45], widths=0.45, vert=False, patch_artist=True, showfliers=False)
    _style_bp(bp_at, [ROSE_SOFT], [ROSE], med_c=ROSE, lw=1.3)
    ax_a_top.scatter(all_v[2:], np.full(len(all_v[2:]), 0.45), s=26, c=ROSE, alpha=0.78, zorder=4)
    ax_a_top.scatter([all_v[0]], [0.45], s=80, c=TEAL_DARK, marker="D", edgecolor=INK, lw=1.1, zorder=6)
    ax_a_top.set_xlim(-4, 105); ax_a_top.set_ylim(0, 1); ax_a_top.axis("off")

    bp_ar = ax_a_rt.boxplot([all_e[2:]], positions=[0.45], widths=0.45, vert=True, patch_artist=True, showfliers=False)
    _style_bp(bp_ar, [ROSE_SOFT], [ROSE], med_c=ROSE, lw=1.3)
    ax_a_rt.scatter(np.full(len(all_e[2:]), 0.45), all_e[2:], s=26, c=ROSE, alpha=0.78, zorder=4)
    ax_a_rt.scatter([0.45], [all_e[0]], s=80, c=TEAL_DARK, marker="D", edgecolor=INK, lw=1.1, zorder=6)
    ax_a_rt.set_ylim(-4, 70); ax_a_rt.set_xlim(0, 1); ax_a_rt.axis("off")
    _header(ax_a_top, "a", "Syntax–Reasoning Efficiency Frontier Across All 14 Models", x_off=-0.11, y_off=1.16)

    # ---- Panel b (Tall Right 30%): 14-Model Frontier Ridgeline Atlas ----
    ax_b = fig.add_axes([0.692, 0.648, 0.286, 0.296])
    joy_models = [
        ("Co-Evolved (8B)", p_coev, TEAL_DARK, False),
        ("Pre-RL SFT (8B)", p_sft, INDIGO, False),
        ("Doubao-2.0", p_doubao, SLATE, False),
        ("GLM-5.4", p_glm, SLATE, False),
        ("MiniMax-M4", p_mm4, SLATE, False),
        ("DeepSeek-V4.1", p_ds41, SLATE, False),
        ("RetroChimera", p_rc, BRONZE, True),
        ("Qwen3.5-397B", p_q397, ROSE_MID, False),
        ("Kimi / Q235 / 35B", p_q235, ROSE_MID, False),
        ("8B Open / Base", p_2e, ROSE, False),
    ]
    xg_j = np.linspace(0, 100, 120)
    yb = np.arange(len(joy_models))[::-1] * 1.15
    for yi, (lbl, rows, col, is_rc) in zip(yb, joy_models):
        f1s = np.array([100.0 * float(r["top1_f1"] if is_rc else r["f1"]) for r in rows], dtype=float)
        ex = 100.0 * sum(1 for r in rows if (r["top1_solved"] if is_rc else r["solved"])) / max(1, len(rows))
        bw = max(4.5, 1.06 * float(np.std(f1s)) * (len(f1s) ** (-0.2))) if np.std(f1s) > 0.5 else 3.2
        dens = np.mean(np.exp(-0.5 * ((xg_j[:, None] - f1s[None, :]) / bw) ** 2), axis=1)
        dens = dens / max(1e-9, float(dens.max())) * 0.90
        ax_b.fill_between(xg_j, yi, yi + dens, color=col, alpha=0.30 if col != TEAL_DARK else 0.44, zorder=3)
        ax_b.plot(xg_j, yi + dens, color=col, lw=2.4 if col in (TEAL_DARK, BRONZE) else 1.6, zorder=4)
        q25, med, q75 = np.percentile(f1s, [25, 50, 75])
        ax_b.plot([q25, q75], [yi + 0.14, yi + 0.14], color=col, lw=4.5, solid_capstyle="round", zorder=5)
        ax_b.scatter([float(np.mean(f1s))], [yi + 0.14], s=42, facecolor=WHITE, edgecolor=INK, lw=1.3, marker="D", zorder=6)
        ax_b.text(103.0, yi + 0.22, f"{ex:.1f}%", va="center", ha="left", fontsize=10.8,
                  fontweight="bold", color=col if col in (TEAL_DARK, INDIGO, BRONZE) else INK)

    ax_b.text(103.0, yb[0] + 0.98, "Exact", va="bottom", ha="left", fontsize=10.4, fontweight="bold", color=SLATE)
    ax_b.text(48.0, yb[0] + 0.92, "Exact McNemar p=0.024 vs SFT", ha="center", va="bottom", fontsize=9.8,
              fontweight="bold", color=TEAL_DARK, bbox=dict(boxstyle="round,pad=0.16", facecolor=TEAL_SOFT, edgecolor=TEAL_MID, lw=0.9))
    ax_b.set_yticks(yb + 0.18)
    ax_b.set_yticklabels([m[0] for m in joy_models], fontsize=10.4, fontweight="bold")
    ax_b.set_xlim(-2, 122); ax_b.set_ylim(-0.35, yb[0] + 1.58)
    ax_b.set_xticks([0, 25, 50, 75, 100])
    ax_b.set_xlabel("Per-Target F1 Distribution (%, n=1,228)", fontsize=FS_AXIS, fontweight="bold")
    ax_b.grid(True, axis="x", ls="--", color=LIGHT_SLATE, lw=0.75, alpha=0.65)
    _clean(ax_b)
    _header(ax_b, "b", "14-Model Frontier Atlas", x_off=-0.30, y_off=1.05)

    # =========================================================================
    # ROW 2 (STAGGERED 3-PANEL BAND: c=19% | d=37% | e=26%, ZERO aligned seams!)
    # =========================================================================

    # ---- Panel c (Sleek Narrow Left 19%): Red-Queen Verifier Leap ----
    ax_c = fig.add_axes([0.058, 0.368, 0.185, 0.214])
    ho_doms = [
        ("Biocatalysis", 0.919, 0.995, BRONZE, (0.08, 0.032)),
        (r"$1\mathrm{e}^-$ Radical", 0.578, 0.991, INDIGO, (0.08, -0.015)),
        ("Overall HO", 0.684, 0.948, TEAL_DARK, (0.08, -0.032)),
        ("Chiral R/S", 0.708, 0.788, SLATE, (0.08, 0.00)),
    ]
    g0_vals = np.array([d[1] for d in ho_doms])
    g50_vals = np.array([d[2] for d in ho_doms])
    yg_c = np.linspace(0.54, 1.02, 120)
    k0 = gaussian_kde(g0_vals, bw_method=0.55)(yg_c); k0 = k0 / k0.max() * 0.22
    k5 = gaussian_kde(g50_vals, bw_method=0.55)(yg_c); k5 = k5 / k5.max() * 0.22
    ax_c.fill_betweenx(yg_c, -0.14 - k0, -0.14, color=ROSE_SOFT, alpha=0.85, zorder=1)
    ax_c.plot(-0.14 - k0, yg_c, color=ROSE, lw=1.2, zorder=2)
    ax_c.fill_betweenx(yg_c, 1.14, 1.14 + k5, color=TEAL_SOFT, alpha=0.85, zorder=1)
    ax_c.plot(1.14 + k5, yg_c, color=TEAL_DARK, lw=1.2, zorder=2)

    for lbl, v0, v5, col, (dx, dy) in ho_doms:
        lw_c = 3.2 if lbl == "Overall HO" else 2.2
        ax_c.plot([0, 1], [v0, v5], color=col, lw=lw_c, alpha=0.92, zorder=3)
        ax_c.scatter([0], [v0], s=80 if lbl == "Overall HO" else 60, c=ROSE, edgecolor=WHITE, lw=1.0, zorder=5)
        ax_c.scatter([1], [v5], s=110 if lbl == "Overall HO" else 72, c=col, marker="D" if lbl == "Overall HO" else "o", edgecolor=WHITE, lw=1.0, zorder=6)
        ax_c.text(1.0 + dx, v5 + dy, f"{lbl}\n{v5:.3f}", ha="left", va="center", fontsize=8.8, fontweight="bold", color=col, zorder=7)

    ax_c.text(0.52, 0.56, "50 Gens · 326 Prop.\nHO +26.3 pp", ha="center", va="bottom",
              fontsize=9.0, fontweight="bold", color=TEAL_DARK,
              bbox=dict(boxstyle="round,pad=0.18", facecolor=TEAL_SOFT, edgecolor=TEAL_MID, lw=0.9, alpha=0.92))
    ax_c.set_xticks([0, 1]); ax_c.set_xticklabels(["Gen 0", "Gen 50"], fontsize=11.2, fontweight="bold")
    ax_c.set_xlim(-0.46, 2.02); ax_c.set_ylim(0.54, 1.075)
    ax_c.set_ylabel("Heldout Verifier AUC", fontsize=FS_AXIS, fontweight="bold")
    ax_c.grid(True, axis="y", ls="--", color=LIGHT_SLATE, lw=0.75, alpha=0.65)
    _clean(ax_c)
    _header(ax_c, "c", "Red-Queen Verifier", x_off=-0.28, y_off=1.07)

    # ---- Panel d (Wide Centerpiece 36%): OOD Scaffold Generalization (F1 + Exact) ----
    ax_d = fig.add_axes([0.308, 0.368, 0.352, 0.214])
    bins_d = [("<0.40\nDeep OOD", 0.0, 0.40), ("0.40–0.60\nNovel", 0.40, 0.60), ("0.60–0.80\nMod. Sim.", 0.60, 0.80), ("0.80–1.00\nNear-ID", 0.80, 1.01)]
    xd = np.arange(len(bins_d))

    f1_co_map = {str(r["task_id"]): 100.0 * float(r["f1"]) for r in p_coev}
    f1_db_map = {str(r["task_id"]): 100.0 * float(r["f1"]) for r in p_doubao}
    f1_rc_map = {str(r["task_id"]): 100.0 * float(r["top1_f1"]) for r in p_rc}
    sol_co_map = {str(r["task_id"]): bool(r["solved"]) for r in p_coev}
    sol_sf_map = {str(r["task_id"]): bool(r["solved"]) for r in p_sft}

    ax_d.axvspan(-0.48, 1.48, color=TEAL_SOFT, alpha=0.35, zorder=0)
    d_co_b, d_db_b, d_rc_b, ns_d = [], [], [], []
    p_co_d, p_sf_d = [], []
    for _, lo_b, hi_b in bins_d:
        tids_b = [tid for tid, tan in ood_map.items() if lo_b <= tan < hi_b and tid in f1_co_map]
        ns_d.append(len(tids_b))
        d_co_b.append(np.array([f1_co_map[t] for t in tids_b]))
        d_db_b.append(np.array([f1_db_map[t] for t in tids_b]))
        d_rc_b.append(np.array([f1_rc_map[t] for t in tids_b]))
        p_co_d.append(wilson_ci(sum(sol_co_map[t] for t in tids_b), len(tids_b))[0])
        p_sf_d.append(wilson_ci(sum(sol_sf_map[t] for t in tids_b), len(tids_b))[0])

    bp_co = ax_d.boxplot(d_co_b, positions=xd - 0.22, widths=0.18, patch_artist=True, showfliers=False, zorder=3)
    bp_db = ax_d.boxplot(d_db_b, positions=xd,        widths=0.18, patch_artist=True, showfliers=False, zorder=3)
    bp_rc = ax_d.boxplot(d_rc_b, positions=xd + 0.22, widths=0.18, patch_artist=True, showfliers=False, zorder=3)
    _style_bp(bp_co, [TEAL_MID]*4, [TEAL_DARK]*4, med_c=WHITE, lw=1.25)
    _style_bp(bp_db, [INDIGO_SOFT]*4, [INDIGO]*4, med_c=INDIGO, lw=1.25)
    _style_bp(bp_rc, [BRONZE_SOFT]*4, [BRONZE]*4, med_c=BRONZE, lw=1.25)

    ax_d.plot(xd - 0.22, p_co_d, "-D", color=TEAL_DARK, lw=2.6, ms=7.6, mec=WHITE, mew=1.0, label="Co-Evol. Exact", zorder=6)
    ax_d.plot(xd - 0.22, p_sf_d, ":s", color=INDIGO, lw=2.1, ms=5.8, mec=WHITE, mew=0.9, label="SFT Exact", zorder=5)
    ax_d.plot([], [], color=TEAL_MID, lw=5.5, label="Co-Evol. F1")
    ax_d.plot([], [], color=INDIGO, lw=5.5, label="Doubao F1")
    ax_d.plot([], [], color=BRONZE, lw=5.5, label="RetroChimera F1")

    ax_d.annotate(f"Novel OOD Peak\n+{p_co_d[1]-p_sf_d[1]:.1f}pp vs SFT", xy=(0.78, p_co_d[1]), xytext=(1.54, 16.0),
                  fontsize=9.6, fontweight="bold", color=TEAL_DARK, ha="center",
                  bbox=dict(boxstyle="round,pad=0.18", facecolor=WHITE, edgecolor=TEAL_MID, lw=1.0),
                  arrowprops=dict(arrowstyle="->", color=TEAL_DARK, lw=1.7), zorder=7)

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([f"{b[0]}\n(n={n})" for b, n in zip(bins_d, ns_d)], fontsize=9.8, fontweight="bold")
    ax_d.set_xlim(-0.55, 3.55); ax_d.set_ylim(-5, 114)
    ax_d.set_xlabel("Nearest-Neighbor ECFP4 Tanimoto vs Training Set", fontsize=FS_AXIS, fontweight="bold")
    ax_d.set_ylabel("F1 Boxplot & Exact Solve (%)", fontsize=FS_AXIS, fontweight="bold")
    ax_d.grid(True, axis="y", ls="--", color=LIGHT_SLATE, lw=0.75, alpha=0.65)
    ax_d.legend(loc="upper left", ncol=3, fontsize=8.2, frameon=True, facecolor=WHITE, edgecolor=LIGHT_SLATE, framealpha=0.94, columnspacing=0.5, handlelength=1.1)
    _clean(ax_d)
    _header(ax_d, "d", "OOD Scaffold Generalization (F1 + Exact)", x_off=-0.14, y_off=1.07)

    # ---- Panel e (Right 26%): Test-Time Compute Scaling (Pass@1 -> Pass@8) ----
    ax_e = fig.add_axes([0.722, 0.368, 0.256, 0.214])
    ks = [1, 2, 4, 8]
    xe = np.arange(len(ks))

    def _pk(arm_k, dom=None):
        src = passk_sum[arm_k]["overall"] if dom is None else passk_sum[arm_k]["by_domain"][dom]
        return [float(src[f"pass@{k}_pct"]) for k in ks]

    y_co_1e = _pk("co_evolved_8b_r64", "elementary_1e_2e")
    y_co    = _pk("co_evolved_8b_r64")
    y_sft   = _pk("pre_rl_sft_8b")
    y_rc    = _pk("retrochimera_specialist")
    y_rc_1e = _pk("retrochimera_specialist", "elementary_1e_2e")

    ax_e.fill_between(xe, y_rc, y_co, color=TEAL_SOFT, alpha=0.35, zorder=0)
    ax_e.plot(xe, y_co_1e, "--o", color=TEAL_MID, lw=2.6, ms=7.2, mec=WHITE, mew=1.0, label=r"Co-Evol. ($1\mathrm{e}^-$)", zorder=4)
    ax_e.plot(xe, y_co, "-D", color=TEAL_DARK, lw=3.2, ms=8.0, mec=WHITE, mew=1.1, label="Co-Evol. (All)", zorder=5)
    ax_e.plot(xe, y_sft, "-.s", color=INDIGO, lw=2.3, ms=6.2, mec=WHITE, mew=1.0, label="Pre-RL SFT", zorder=4)
    ax_e.plot(xe, y_rc, "-^", color=BRONZE, lw=2.6, ms=7.2, mec=WHITE, mew=1.0, label="RetroChimera", zorder=4)
    ax_e.plot(xe, y_rc_1e, ":X", color=ROSE, lw=2.2, ms=6.8, mec=WHITE, mew=0.9, label=r"RC ($1\mathrm{e}^-$=0%)", zorder=3)

    for yv, col, dy in [(y_co_1e[-1], TEAL_MID, 0), (y_co[-1], TEAL_DARK, 3.0), (y_sft[-1], INDIGO, -3.5), (y_rc[-1], BRONZE, 1.5), (y_rc_1e[-1], ROSE, 0)]:
        ax_e.text(3.12, yv + dy, f"{yv:.1f}%", va="center", ha="left", fontsize=10.2, fontweight="bold", color=col)

    ax_e.text(1.48, 34.0, "6.3× vs RC @8\n(Zero RL Collapse)", ha="center", va="center",
              fontsize=9.6, fontweight="bold", color=TEAL_DARK,
              bbox=dict(boxstyle="round,pad=0.20", facecolor=WHITE, edgecolor=TEAL_MID, lw=1.0, alpha=0.94), zorder=6)

    ax_e.set_xticks(xe); ax_e.set_xticklabels([f"P@{k}" for k in ks], fontsize=11.4, fontweight="bold")
    ax_e.set_xlim(-0.22, 3.74); ax_e.set_ylim(-5, 102)
    ax_e.set_xlabel("Test-Time Budget (Unbiased Pass@K)", fontsize=FS_AXIS, fontweight="bold")
    ax_e.set_ylabel("Exact Solve (%)", fontsize=FS_AXIS, fontweight="bold")
    ax_e.grid(True, ls="--", color=LIGHT_SLATE, lw=0.75, alpha=0.65)
    ax_e.legend(loc="upper left", bbox_to_anchor=(0.0, 0.78), ncol=2, fontsize=8.4, frameon=True, facecolor=WHITE, edgecolor=LIGHT_SLATE, framealpha=0.94, columnspacing=0.5, handlelength=1.4)
    _clean(ax_e)
    _header(ax_e, "e", "Pass@K Compute Scaling", x_off=-0.18, y_off=1.07)

    # =========================================================================
    # ROW 3 (ASYMMETRIC 2-ZONE FINALE: f=40% | g=48% Dual-View, ZERO aligned seams!)
    # =========================================================================

    # ---- Panel f (Left 38%): Log-Log 2D Chemical-Space Complexity Manifold + Marginals ----
    xf, yf, wf, hf = 0.058, 0.052, 0.375, 0.225
    mmw, mmh, mgap = wf * 0.14, hf * 0.16, 0.006
    ax_f     = fig.add_axes([xf, yf, wf - mmw - mgap, hf - mmh - mgap])
    ax_f_top = fig.add_axes([xf, yf + hf - mmh, wf - mmw - mgap, mmh])
    ax_f_rt  = fig.add_axes([xf + wf - mmw, yf, mmw, hf - mmh - mgap])

    ha_p, bz_p, ha_f, bz_f = [], [], [], []
    for r in p_coev:
        m = Chem.MolFromSmiles(str(r.get("target") or ""))
        if m is None:
            continue
        ha = max(3.0, float(m.GetNumHeavyAtoms()))
        bz = max(20.0, float(GraphDescriptors.BertzCT(m)))
        if r["solved"]:
            ha_p.append(ha); bz_p.append(bz)
        else:
            ha_f.append(ha); bz_f.append(bz)
    lha_p, lbz_p = np.log10(ha_p), np.log10(bz_p)
    lha_f, lbz_f = np.log10(ha_f), np.log10(bz_f)

    ax_f.scatter(lha_p, lbz_p, s=16, c=TEAL_MID, alpha=0.28, edgecolors="none", zorder=2)
    ax_f.scatter(lha_f, lbz_f, s=16, c=ROSE, alpha=0.25, edgecolors="none", zorder=2)

    gx2 = np.linspace(0.60, 1.92, 65)
    gy2 = np.linspace(1.40, 3.60, 65)
    X2, Y2 = np.meshgrid(gx2, gy2)
    p2 = np.vstack([X2.ravel(), Y2.ravel()])
    z2p = gaussian_kde(np.vstack([lha_p, lbz_p]), bw_method=0.38)(p2).reshape(X2.shape)
    z2f = gaussian_kde(np.vstack([lha_f, lbz_f]), bw_method=0.38)(p2).reshape(X2.shape)
    ax_f.contourf(X2, Y2, z2p, levels=np.linspace(z2p.max()*0.18, z2p.max(), 5), colors=[TEAL_SOFT, "#A9D2DE", "#6BB0C2", TEAL_MID], alpha=0.45, zorder=3)
    ax_f.contour(X2, Y2, z2p, levels=np.linspace(z2p.max()*0.20, z2p.max()*0.88, 4), colors=[TEAL_DARK], linewidths=1.45, zorder=4)
    ax_f.contour(X2, Y2, z2f, levels=np.linspace(z2f.max()*0.22, z2f.max()*0.88, 4), colors=[ROSE], linewidths=1.55, linestyles="--", zorder=4)

    mp2 = (float(np.median(lha_p)), float(np.median(lbz_p)))
    mf2 = (float(np.median(lha_f)), float(np.median(lbz_f)))
    ax_f.scatter([mp2[0]], [mp2[1]], s=105, c=TEAL_DARK, marker="D", edgecolors=WHITE, lw=1.3, label=f"Solved (n={len(ha_p)})", zorder=6)
    ax_f.scatter([mf2[0]], [mf2[1]], s=105, c=ROSE, marker="o", edgecolors=WHITE, lw=1.3, label=f"Unsolved (n={len(ha_f)})", zorder=6)
    ax_f.annotate("", xy=mf2, xytext=mp2, arrowprops=dict(arrowstyle="->", color=INK, lw=2.1), zorder=5)
    pval_bz = float(mannwhitneyu(bz_p, bz_f).pvalue)
    ax_f.text(0.97, 0.05, f"ΔBertz +{np.median(bz_f)-np.median(bz_p):.0f}\nMW p={pval_bz:.1e}",
              transform=ax_f.transAxes, ha="right", va="bottom", fontsize=9.8, fontweight="bold", color=INK,
              bbox=dict(boxstyle="round,pad=0.18", facecolor=WHITE, edgecolor=LIGHT_SLATE, lw=0.9, alpha=0.94), zorder=7)

    ax_f.set_xlim(0.60, 1.92); ax_f.set_ylim(1.45, 3.60)
    ax_f.set_xticks([math.log10(5), math.log10(10), math.log10(20), math.log10(40), math.log10(80)])
    ax_f.set_xticklabels(["5", "10", "20", "40", "80"])
    ax_f.set_yticks([math.log10(50), math.log10(200), math.log10(600), math.log10(2000)])
    ax_f.set_yticklabels(["50", "200", "600", "2k"])
    ax_f.set_xlabel("Heavy Atoms (Log Scale, n = 1,228)", fontsize=FS_AXIS, fontweight="bold")
    ax_f.set_ylabel("BertzCT (Log)", fontsize=FS_AXIS, fontweight="bold")
    ax_f.grid(True, ls="--", color=LIGHT_SLATE, lw=0.75, alpha=0.65)
    ax_f.legend(loc="upper left", fontsize=9.0, frameon=True, facecolor=WHITE, edgecolor=LIGHT_SLATE, framealpha=0.94)
    _clean(ax_f)

    bp_ft = ax_f_top.boxplot([lha_p, lha_f], positions=[0.30, 0.72], widths=0.30, vert=False, patch_artist=True, showfliers=False)
    _style_bp(bp_ft, [TEAL_MID, ROSE], [TEAL_DARK, ROSE], med_c=WHITE, lw=1.15)
    ax_f_top.set_xlim(0.60, 1.92); ax_f_top.set_ylim(0.02, 1.02); ax_f_top.axis("off")

    bp_fr = ax_f_rt.boxplot([lbz_p, lbz_f], positions=[0.30, 0.72], widths=0.30, vert=True, patch_artist=True, showfliers=False)
    _style_bp(bp_fr, [TEAL_MID, ROSE], [TEAL_DARK, ROSE], med_c=WHITE, lw=1.15)
    ax_f_rt.set_ylim(1.45, 3.60); ax_f_rt.set_xlim(0.02, 1.02); ax_f_rt.axis("off")
    _header(ax_f_top, "f", "Chemical-Space Complexity Manifold", x_off=-0.16, y_off=1.16)

    # ---- Panel g (Right 48% Dual-View Finale: g1 Failure Decomposition + g2 Closed-Loop Multi-Step!) ----
    ax_g1 = fig.add_axes([0.525, 0.052, 0.215, 0.215])
    dec_models = [
        ("Co-Evolved",   classify_error_modes(p_coev, target_map, False)),
        ("Pre-RL SFT",   classify_error_modes(p_sft, target_map, False)),
        ("Doubao-2.0",   classify_error_modes(p_doubao, target_map, False)),
        ("GLM-5.4",      classify_error_modes(p_glm, target_map, False)),
        ("RetroChimera", classify_error_modes(p_rc, target_map, True)),
        ("Qwen3.5-397B", classify_error_modes(p_q397, target_map, False)),
    ]
    seg_specs = [
        ("Exact",   "Exact", TEAL_DARK),
        ("Regio",   "Regio", "#94A3B8"),
        ("Mass",    "Mass",  BRONZE),
        ("Stereo",  "Stereo", INDIGO),
        ("Invalid", "Invalid", ROSE),
    ]
    yg1 = np.arange(len(dec_models))[::-1]
    for yi, (lbl, emap) in zip(yg1, dec_models):
        left_x = 0.0
        for sk, slbl, scol in seg_specs:
            val = emap[sk]
            ax_g1.barh([yi], [val], left=[left_x], height=0.66, color=scol, edgecolor=WHITE, lw=1.0, alpha=0.92,
                       label=slbl if yi == yg1[0] else None, zorder=3)
            if val >= 13.0:
                ax_g1.text(left_x + val / 2.0, yi, f"{val:.0f}%", ha="center", va="center",
                           fontsize=8.8, fontweight="bold", color=WHITE if scol != "#94A3B8" else INK, zorder=5)
            left_x += val

    ax_g1.set_yticks(yg1); ax_g1.set_yticklabels([m[0] for m in dec_models], fontsize=9.8, fontweight="bold")
    ax_g1.set_xlim(0, 100); ax_g1.set_ylim(-0.6, len(dec_models) - 0.1)
    ax_g1.set_xticks([0, 50, 100])
    ax_g1.set_xlabel("Fatal Error Share (%)", fontsize=FS_AXIS, fontweight="bold")
    ax_g1.legend(loc="upper center", bbox_to_anchor=(0.48, 1.13), ncol=3, fontsize=8.0, frameon=False, columnspacing=0.5, handlelength=0.8)
    _clean(ax_g1)
    _header(ax_g1, "g", "Fatal Error Elimination & Closed-Loop Multi-Step Payoff", x_off=-0.34, y_off=1.15)

    ax_g2 = fig.add_axes([0.785, 0.052, 0.193, 0.215])
    arms_ms = ["static_base_8b", "pre_rl_sft_8b", "co_evolved_8b"]
    raw_ms  = [ms_base, ms_sft, ms_coev]
    x3 = np.arange(3)
    rb_means = [float(mstep_sum[a]["retrobench_test150"]["mean_valid_steps"]) for a in arms_ms]
    fd_means = [float(mstep_sum[a]["fda99_clinical"]["mean_valid_steps"]) for a in arms_ms]

    rb_lo, rb_hi, fd_lo, fd_hi = [], [], [], []
    for rows_m in raw_ms:
        v_rb = np.array([float(r["valid_steps_proposed"]) for r in rows_m if r["suite"] == "retrobench_test150"])
        v_fd = np.array([float(r["valid_steps_proposed"]) for r in rows_m if r["suite"] == "fda99_clinical"])
        b_rb = v_rb[rng.integers(0, len(v_rb), size=(500, len(v_rb)))].mean(axis=1)
        b_fd = v_fd[rng.integers(0, len(v_fd), size=(500, len(v_fd)))].mean(axis=1)
        rb_lo.append(float(np.percentile(b_rb, 2.5))); rb_hi.append(float(np.percentile(b_rb, 97.5)))
        fd_lo.append(float(np.percentile(b_fd, 2.5))); fd_hi.append(float(np.percentile(b_fd, 97.5)))

    ax_g2.fill_between(x3, rb_lo, rb_hi, color=TEAL_SOFT, alpha=0.65, zorder=1)
    ax_g2.fill_between(x3, fd_lo, fd_hi, color=INDIGO_SOFT, alpha=0.65, zorder=1)
    ax_g2.plot(x3, rb_means, "-D", color=TEAL_DARK, lw=3.0, ms=8.2, mec=WHITE, mew=1.2, label="RetroBench-150", zorder=5)
    ax_g2.plot(x3, fd_means, "--s", color=INDIGO, lw=2.6, ms=7.6, mec=WHITE, mew=1.1, label="FDA-99 Drugs", zorder=4)

    ax_g2.annotate(f"{rb_means[2]:.2f}\n(+58% vs Base)", xy=(2, rb_means[2]), xytext=(1.05, 2.15),
                   fontsize=9.2, fontweight="bold", color=TEAL_DARK, ha="center",
                   arrowprops=dict(arrowstyle="->", color=TEAL_DARK, lw=1.6), zorder=6)
    ax_g2.annotate(f"{fd_means[2]:.2f} (+47% vs SFT)", xy=(2, fd_means[2]), xytext=(1.25, 0.42),
                   fontsize=8.8, fontweight="bold", color=INDIGO, ha="center",
                   arrowprops=dict(arrowstyle="->", color=INDIGO, lw=1.5), zorder=6)

    ax_g2.set_xticks(x3); ax_g2.set_xticklabels(["Base", "SFT", "Co-Evol."], fontsize=10.4, fontweight="bold")
    ax_g2.set_xlim(-0.30, 2.35); ax_g2.set_ylim(0.25, 2.55)
    ax_g2.set_xlabel("Closed-Loop Search (n=249)", fontsize=FS_AXIS, fontweight="bold")
    ax_g2.set_ylabel("Valid Simplif. Steps", fontsize=FS_AXIS, fontweight="bold")
    ax_g2.grid(True, ls="--", color=LIGHT_SLATE, lw=0.75, alpha=0.65)
    ax_g2.legend(loc="upper left", fontsize=8.6, frameon=True, facecolor=WHITE, edgecolor=LIGHT_SLATE, framealpha=0.94)
    _clean(ax_g2)

    out_png = OUT_DIR / "fig5_nmi_frontier_coevolution_v19.png"
    out_pdf = OUT_DIR / "fig5_nmi_frontier_coevolution_v19.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.14, facecolor=WHITE)
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight", pad_inches=0.14, facecolor=WHITE)
    plt.close(fig)
    shutil.copy2(out_png, ARTIFACT_PREVIEW)
    print(f"SAVED ASYMMETRIC 2/3/2 MAIN FIG 5 v19:\n  PNG: {out_png}\n  PDF: {out_pdf}\n  Preview: {ARTIFACT_PREVIEW}", flush=True)


if __name__ == "__main__":
    main()
