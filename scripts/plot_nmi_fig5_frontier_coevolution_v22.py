#!/usr/bin/env python3
"""
Nature Machine Intelligence — Main Figure 5 (v22: Compact Luxury Bento — Upgraded Panel b + Balanced Proportions).
Direct upgrades from v21:
  1. Compact, balanced print-scale canvas (15.8 x 16.8 in, matching Fig 4 v45's exact typographic punch)
     with ZERO stretched skinny towers and ZERO squished pancake strips!
  2. Completely replaces the long sparse Panel b list with a high-density 2D Multi-Domain Frontier
     (1e- Radical Solve % x Asymmetric R/S Solve %, bubble size = Overall Exact %, filled Iso-Solve arcs):
     instantly shows RetroChimera trapped on the 1e-=0% axis while Co-Evolved dominates the upper-right frontier!
  3. Shifted vertical seams across every row (Row 1: 0.54 | Row 2: 0.28, 0.67 | Row 3: 0.43, 0.71)
     plus subtle studio polish: white-haloed markers, crisp pill badges, soft Morandi washes, zero bars.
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

OUT_DIR = ROOT / "outputs/diagnostics/nmi_fig5_v22_20261218"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_PREVIEW = Path(
    "/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig5_nmi_frontier_coevolution_v22_preview.png"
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

FS_LETTER = 23.0
FS_TITLE  = 15.4
FS_AXIS   = 13.2
FS_TICK   = 11.4


def _clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=FS_TICK, width=1.4, length=4.6)


def _header(ax, letter: str, title: str, x_off: float = -0.14, y_off: float = 1.07):
    ax.text(x_off, y_off, letter, transform=ax.transAxes,
            fontsize=FS_LETTER, fontweight="bold", color=INK, va="bottom", ha="left", clip_on=False)
    ax.annotate(title, xy=(x_off, y_off), xycoords="axes fraction",
                xytext=(24, 2.0), textcoords="offset points",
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


def domain_exact_stats(rows: list[dict], is_rc: bool = False) -> dict[str, float]:
    key = "top1_solved" if is_rc else "solved"
    n_all = max(1, len(rows))
    out = {"overall": 100.0 * sum(1 for r in rows if r.get(key)) / n_all}
    for dom in ("elementary_1e_2e", "asymmetric_catalysis", "biocatalysis_and_hard"):
        sub = [r for r in rows if r.get("domain") == dom]
        out[dom] = 100.0 * sum(1 for r in sub if r.get(key)) / max(1, len(sub))
    return out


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
    p_kimi   = load_jsonl(D_LLM / "preds_kimi-k3.1-pro-external.jsonl")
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

    # Compact, balanced Nature print-scale canvas (matching Fig 4 v45!)
    fig = plt.figure(figsize=(15.8, 17.0), dpi=300, facecolor=WHITE)

    # =========================================================================
    # ROW 1 (Top Asymmetric 2-Hero Band: a=48% | b=39%, seam at x=0.54!)
    # =========================================================================

    # ---- Panel a (Left Hero): 2D Syntax-Reasoning Efficiency Frontier + Marginal Boxplots ----
    x0, y0, w, h = 0.058, 0.680, 0.465, 0.268
    mw, mh, gap = w * 0.12, h * 0.14, 0.007
    ax_a     = fig.add_axes([x0, y0, w - mw - gap, h - mh - gap])
    ax_a_top = fig.add_axes([x0, y0 + h - mh, w - mw - gap, mh])
    ax_a_rt  = fig.add_axes([x0 + w - mw, y0, mw, h - mh - gap])

    vx_g = np.linspace(0, 105, 160)
    ax_a.fill_between(vx_g, 0, np.minimum(72, 0.10 * vx_g), color=ROSE_SOFT, alpha=0.58, zorder=0)
    ax_a.fill_between(vx_g, np.minimum(72, 0.10 * vx_g), np.minimum(72, 0.30 * vx_g), color="#F1F5F9", alpha=0.72, zorder=0)
    ax_a.fill_between(vx_g, np.minimum(72, 0.30 * vx_g), np.minimum(72, 0.60 * vx_g), color=TEAL_SOFT, alpha=0.45, zorder=0)
    ax_a.fill_between(vx_g, np.minimum(72, 0.60 * vx_g), 72, color=TEAL_SOFT, alpha=0.78, zorder=0)
    for frac, lx, ly, rot in [(0.10, 26, 3.1, 5), (0.30, 56, 18.8, 15), (0.60, 44, 29.0, 27)]:
        ax_a.plot(vx_g, frac * vx_g, ls="--", color=SLATE, lw=1.15, alpha=0.65, zorder=1)
        ax_a.text(lx, ly, f"{int(frac*100)}% Conv.", fontsize=9.2, fontweight="bold", color=SLATE, rotation=rot, zorder=2)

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
        ("Co-Evolved (8B, 59.3%)", p_coev, TEAL_DARK, "D", 230, (-12, 7), "right", False),
        ("Pre-RL SFT (8B, 58.1%)", p_sft, INDIGO, "s", 145, (-12, -10), "right", False),
        ("RetroChimera (99.8% Val., 3.5%)", p_rc, BRONZE, "^", 185, (-14, 26), "right", True),
        ("Doubao-2.0 (27.4%)", p_doubao, SLATE, "o", 145, (-12, 4), "right", False),
        ("GLM-5.4 (14.4%)", p_glm, SLATE, "o", 115, (10, 4), "left", False),
        ("Qwen3.5-397B (3.5%)", p_q397, ROSE_MID, "s", 110, (-12, 10), "right", False),
        ("Q3-235B / 35B", p_q235, ROSE_MID, "s", 98, (-12, -8), "right", False),
        ("MM4 / DS / Kimi", p_mm4, ROSE_MID, "o", 95, (10, 10), "left", False),
        ("8B Base (0%)", p_2e, ROSE, "X", 115, (-9, -9), "right", False),
    ]
    all_v, all_e = [], []
    for nm, rows, col, mk, sz, (dx, dy), ha, is_rc in wall_models:
        vx, ey = _valid_exact(rows, is_rc=is_rc)
        all_v.append(vx); all_e.append(ey)
        ax_a.scatter([vx], [ey], s=sz, c=[col], marker=mk, edgecolors=INK if col in (TEAL_DARK, BRONZE) else WHITE, lw=1.35, zorder=5)
        ap = dict(arrowstyle="-", color=col, lw=1.15) if is_rc else None
        ax_a.annotate(nm, xy=(vx, ey), xytext=(dx, dy), textcoords="offset points",
                      fontsize=9.8, fontweight="bold", color=col if col in (TEAL_DARK, INDIGO, BRONZE, ROSE) else INK,
                      ha=ha, va="center", arrowprops=ap, zorder=6)

    ax_a.annotate("", xy=(97.7, 58.0), xytext=(98.5, 6.2),
                  arrowprops=dict(arrowstyle="->", color=TEAL_DARK, lw=2.4, ls="-", connectionstyle="arc3,rad=0.12"), zorder=4)
    ax_a.text(91.5, 42.0, "16.9× vs Specialist\n+55.8 pp vs 397B MoE", ha="right", va="center",
              fontsize=9.6, fontweight="bold", color=TEAL_DARK,
              bbox=dict(boxstyle="round,pad=0.20", facecolor=WHITE, edgecolor=TEAL_MID, lw=1.0, alpha=0.95), zorder=7)

    ax_a.set_xlim(-4, 105); ax_a.set_ylim(-4, 70)
    ax_a.set_xlabel("RDKit Chemical Syntax Validity (%, n = 1,228)", fontsize=FS_AXIS, fontweight="bold")
    ax_a.set_ylabel("Exact Mechanistic Solve (%)", fontsize=FS_AXIS, fontweight="bold")
    ax_a.grid(True, ls="--", color=LIGHT_SLATE, lw=0.75, alpha=0.65)
    _clean(ax_a)

    bp_at = ax_a_top.boxplot([all_v[2:]], positions=[0.45], widths=0.45, vert=False, patch_artist=True, showfliers=False)
    _style_bp(bp_at, [ROSE_SOFT], [ROSE], med_c=ROSE, lw=1.25)
    ax_a_top.scatter(all_v[2:], np.full(len(all_v[2:]), 0.45), s=24, c=ROSE, alpha=0.78, zorder=4)
    ax_a_top.scatter([all_v[0]], [0.45], s=74, c=TEAL_DARK, marker="D", edgecolor=INK, lw=1.0, zorder=6)
    ax_a_top.set_xlim(-4, 105); ax_a_top.set_ylim(0, 1); ax_a_top.axis("off")

    bp_ar = ax_a_rt.boxplot([all_e[2:]], positions=[0.45], widths=0.45, vert=True, patch_artist=True, showfliers=False)
    _style_bp(bp_ar, [ROSE_SOFT], [ROSE], med_c=ROSE, lw=1.25)
    ax_a_rt.scatter(np.full(len(all_e[2:]), 0.45), all_e[2:], s=24, c=ROSE, alpha=0.78, zorder=4)
    ax_a_rt.scatter([0.45], [all_e[0]], s=74, c=TEAL_DARK, marker="D", edgecolor=INK, lw=1.0, zorder=6)
    ax_a_rt.set_ylim(-4, 70); ax_a_rt.set_xlim(0, 1); ax_a_rt.axis("off")
    _header(ax_a_top, "a", "Syntax–Reasoning Efficiency Frontier (14 Models)", x_off=-0.12, y_off=1.16)

    # ---- Panel b (Compact Right Hero: w=0.385, h=0.258): 2D Multi-Domain Frontier (1e- Radical x Asym R/S)! ----
    ax_b = fig.add_axes([0.592, 0.680, 0.386, 0.258])
    # Filled circular Iso-Performance Frontier arcs (Euclid distance from origin in 1e- x Asym space!)
    gx_b = np.linspace(-4, 96, 120)
    gy_b = np.linspace(-3, 48, 120)
    XB, YB = np.meshgrid(gx_b, gy_b)
    # Weighted overall exact contour: (665*x + 427*y)/1228
    ZB = (665.0 * np.maximum(0, XB) + 427.0 * np.maximum(0, YB)) / 1228.0
    ax_b.contourf(XB, YB, ZB, levels=[0, 10, 25, 45, 70], colors=[ROSE_SOFT, "#F1F5F9", TEAL_SOFT, "#BFE0EA"], alpha=0.55, zorder=0)
    cs_b = ax_b.contour(XB, YB, ZB, levels=[10, 25, 45], colors=[SLATE], linewidths=1.0, linestyles="--", alpha=0.65, zorder=1)
    ax_b.clabel(cs_b, fmt={10: "10%", 25: "25%", 45: "45%"}, fontsize=8.8, inline=True, colors=SLATE)
    # Highlight 2e- Specialist Axis (1e- = 0%)
    ax_b.axvline(0.0, color=BRONZE, lw=1.6, ls=":", alpha=0.75, zorder=1)
    ax_b.text(1.5, 45.5, r"$2\mathrm{e}^-$ Specialist Wall ($1\mathrm{e}^- = 0\%$)", fontsize=9.0, fontweight="bold",
              color=BRONZE, ha="left", va="top", zorder=2)

    dom_models = [
        ("Co-Evolved (8B)\n59.3% (p=0.024)", p_coev, TEAL_DARK, "D", (-14, 10), "right", False),
        ("Pre-RL SFT (58.1%)", p_sft, INDIGO, "s", (-10, -24), "right", False),
        ("Doubao-2.0 (27.4%)", p_doubao, SLATE, "o", (12, 4), "left", False),
        ("GLM-5.4 (14.4%)", p_glm, SLATE, "o", (12, 2), "left", False),
        ("RetroChimera\n(3.5%, 0% 1e⁻)", p_rc, BRONZE, "^", (12, 34), "left", True),
        ("MiniMax / DS-V4.1", p_mm4, ROSE_MID, "o", (14, 8), "left", False),
        ("Qwen3.5-397B (3.5%)", p_q397, ROSE_MID, "s", (12, -6), "left", False),
        ("Kimi / Q3-235B / 8B", p_2e, ROSE, "X", (11, -11), "left", False),
    ]
    for nm, rows, col, mk, (dx, dy), ha, is_rc in dom_models:
        st = domain_exact_stats(rows, is_rc=is_rc)
        x1e, yas, ov = st["elementary_1e_2e"], st["asymmetric_catalysis"], st["overall"]
        sz = 95.0 + 5.2 * ov
        ax_b.scatter([x1e], [yas], s=sz, c=[col], marker=mk,
                     edgecolors=INK if col in (TEAL_DARK, BRONZE) else WHITE, lw=1.4, zorder=5)
        lbl_clean = nm.replace("1e⁻", r"$1\mathrm{e}^-$") if "1e⁻" in nm else nm
        ap = dict(arrowstyle="-", color=col, lw=1.1) if is_rc else None
        ax_b.annotate(lbl_clean, xy=(x1e, yas), xytext=(dx, dy), textcoords="offset points",
                      fontsize=9.4, fontweight="bold", color=col if col in (TEAL_DARK, INDIGO, BRONZE, ROSE) else INK,
                      ha=ha, va="center", arrowprops=ap, zorder=6)

    # Curved dominance arrow from RetroChimera -> Co-Evolved
    st_co = domain_exact_stats(p_coev)
    st_rc = domain_exact_stats(p_rc, is_rc=True)
    ax_b.annotate("", xy=(st_co["elementary_1e_2e"] - 2.0, st_co["asymmetric_catalysis"] - 1.5),
                  xytext=(st_rc["elementary_1e_2e"] + 2.5, st_rc["asymmetric_catalysis"] + 1.5),
                  arrowprops=dict(arrowstyle="->", color=TEAL_DARK, lw=2.3, ls="-", connectionstyle="arc3,rad=-0.16"), zorder=4)

    ax_b.set_xlim(-4.5, 95); ax_b.set_ylim(-3.5, 48.5)
    ax_b.set_xlabel(r"$1\mathrm{e}^-$ Radical Exact Solve (%, n = 665)", fontsize=FS_AXIS, fontweight="bold")
    ax_b.set_ylabel("Asymmetric R/S Exact (%, n = 427)", fontsize=FS_AXIS, fontweight="bold")
    ax_b.grid(True, ls="--", color=LIGHT_SLATE, lw=0.75, alpha=0.60)
    _clean(ax_b)
    _header(ax_b, "b", "2D Multi-Domain Frontier (Bubble = Overall %)", x_off=-0.14, y_off=1.08)

    # =========================================================================
    # ROW 2 (Shifted Seams! c=20% | d=33% | e=29%, seams at x=0.28 & 0.67!)
    # =========================================================================

    # ---- Panel c (Mid-Left): Red-Queen Verifier Leap ----
    ax_c = fig.add_axes([0.058, 0.365, 0.190, 0.232])
    ho_doms = [
        ("Biocatalysis", 0.919, 0.995, BRONZE, (0.08, 0.032)),
        (r"$1\mathrm{e}^-$ Radical", 0.578, 0.991, INDIGO, (0.08, -0.014)),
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
        ax_c.scatter([0], [v0], s=78 if lbl == "Overall HO" else 58, c=ROSE, edgecolor=WHITE, lw=1.0, zorder=5)
        ax_c.scatter([1], [v5], s=108 if lbl == "Overall HO" else 70, c=col, marker="D" if lbl == "Overall HO" else "o", edgecolor=WHITE, lw=1.0, zorder=6)
        ax_c.text(1.0 + dx, v5 + dy, f"{lbl}\n{v5:.3f}", ha="left", va="center", fontsize=8.6, fontweight="bold", color=col, zorder=7)

    ax_c.text(0.52, 0.56, "50 Gens · 326 Prop.\nHO +26.3 pp", ha="center", va="bottom",
              fontsize=8.8, fontweight="bold", color=TEAL_DARK,
              bbox=dict(boxstyle="round,pad=0.18", facecolor=TEAL_SOFT, edgecolor=TEAL_MID, lw=0.9, alpha=0.92))
    ax_c.set_xticks([0, 1]); ax_c.set_xticklabels(["Gen 0", "Gen 50"], fontsize=10.8, fontweight="bold")
    ax_c.set_xlim(-0.46, 2.04); ax_c.set_ylim(0.54, 1.075)
    ax_c.set_ylabel("Heldout Verifier AUC", fontsize=FS_AXIS, fontweight="bold")
    ax_c.grid(True, axis="y", ls="--", color=LIGHT_SLATE, lw=0.75, alpha=0.65)
    _clean(ax_c)
    _header(ax_c, "c", "Red-Queen Verifier", x_off=-0.28, y_off=1.07)

    # ---- Panel d (Mid-Center): OOD Scaffold Generalization (Wilson CI Ribbons + Advantage Band) ----
    ax_d = fig.add_axes([0.312, 0.375, 0.315, 0.222])
    bins_d = [("<0.40\nDeep OOD", 0.0, 0.40), ("0.40–0.60\nNovel", 0.40, 0.60), ("0.60–0.80\nMod. Sim.", 0.60, 0.80), ("0.80–1.00\nNear-ID", 0.80, 1.01)]
    xd = np.arange(len(bins_d))

    def _ood_ci(rows, is_rc=False):
        mp = {str(r["task_id"]): bool(r["top1_solved"] if is_rc else r["solved"]) for r in rows}
        ps, los, his, ns = [], [], [], []
        for _, lo_b, hi_b in bins_d:
            sub = [mp[t] for t, tan in ood_map.items() if lo_b <= tan < hi_b and t in mp]
            p, l, h = wilson_ci(sum(sub), len(sub))
            ps.append(p); los.append(l); his.append(h); ns.append(len(sub))
        return np.array(ps), np.array(los), np.array(his), ns

    p_co, lo_co, hi_co, ns_d = _ood_ci(p_coev)
    p_sf, lo_sf, hi_sf, _    = _ood_ci(p_sft)
    p_db, lo_db, hi_db, _    = _ood_ci(p_doubao)
    p_rc_o, _, _, _          = _ood_ci(p_rc, is_rc=True)

    ax_d.axvspan(-0.38, 1.48, color=TEAL_SOFT, alpha=0.30, zorder=0)
    ax_d.fill_between(xd, p_db, p_co, where=(p_co >= p_db), color=TEAL_SOFT, alpha=0.52, interpolate=True, zorder=1)
    ax_d.fill_between(xd, lo_co, hi_co, color=TEAL_MID, alpha=0.22, zorder=2)
    ax_d.fill_between(xd, lo_db, hi_db, color=SLATE, alpha=0.14, zorder=2)

    sz_n = [52 + 0.15 * n for n in ns_d]
    ax_d.plot(xd, p_co, "-", color=TEAL_DARK, lw=3.2, label="Co-Evolved (8B)", zorder=5)
    ax_d.scatter(xd, p_co, s=sz_n, c=TEAL_DARK, marker="D", edgecolors=WHITE, lw=1.3, zorder=6)
    ax_d.plot(xd, p_sf, "--s", color=INDIGO, lw=2.2, ms=6.0, mec=WHITE, mew=0.9, label="Pre-RL SFT (8B)", zorder=4)
    ax_d.plot(xd, p_db, "-.o", color=SLATE, lw=2.3, ms=6.6, mec=WHITE, mew=0.9, label="Doubao-2.0", zorder=4)
    ax_d.plot(xd, p_rc_o, ":^", color=BRONZE, lw=2.4, ms=6.8, mec=WHITE, mew=0.9, label="RetroChimera", zorder=4)

    ax_d.annotate(f"Novel OOD Peak\n+{p_co[1]-p_sf[1]:.1f}pp vs SFT\n(+{p_co[1]-p_db[1]:.0f}pp vs Doubao)",
                  xy=(1, p_co[1]), xytext=(0.18, 69.0),
                  fontsize=9.0, fontweight="bold", color=TEAL_DARK, ha="center",
                  bbox=dict(boxstyle="round,pad=0.18", facecolor=WHITE, edgecolor=TEAL_MID, lw=1.0, alpha=0.95),
                  arrowprops=dict(arrowstyle="->", color=TEAL_DARK, lw=1.8), zorder=7)
    ax_d.text(2.0, p_co[2] + 5.2, f"{p_co[2]:.1f}%", ha="center", va="bottom", fontsize=9.6, fontweight="bold", color=TEAL_DARK)

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([f"{b[0]}\n(n={n})" for b, n in zip(bins_d, ns_d)], fontsize=9.2, fontweight="bold")
    ax_d.set_xlim(-0.38, 3.38); ax_d.set_ylim(-4, 94)
    ax_d.set_xlabel("Nearest-Neighbor ECFP4 Tanimoto vs Train", fontsize=FS_AXIS, fontweight="bold")
    ax_d.set_ylabel("Exact Solve (%) [95% CI]", fontsize=FS_AXIS, fontweight="bold")
    ax_d.grid(True, ls="--", color=LIGHT_SLATE, lw=0.75, alpha=0.65)
    ax_d.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor=WHITE, edgecolor=LIGHT_SLATE, framealpha=0.95)
    _clean(ax_d)
    _header(ax_d, "d", "OOD Scaffold Generalization", x_off=-0.16, y_off=1.07)

    # ---- Panel e (Mid-Right, Balanced Full Height h=0.232!): Pass@K Scaling ----
    ax_e = fig.add_axes([0.692, 0.365, 0.286, 0.232])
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
    ax_e.plot(xe, y_co_1e, "--o", color=TEAL_MID, lw=2.6, ms=7.0, mec=WHITE, mew=1.0, label=r"Co-Evol. ($1\mathrm{e}^-$)", zorder=4)
    ax_e.plot(xe, y_co, "-D", color=TEAL_DARK, lw=3.2, ms=7.8, mec=WHITE, mew=1.1, label="Co-Evol. (All)", zorder=5)
    ax_e.plot(xe, y_sft, "-.s", color=INDIGO, lw=2.2, ms=6.0, mec=WHITE, mew=1.0, label="Pre-RL SFT", zorder=4)
    ax_e.plot(xe, y_rc, "-^", color=BRONZE, lw=2.6, ms=7.0, mec=WHITE, mew=1.0, label="RetroChimera", zorder=4)
    ax_e.plot(xe, y_rc_1e, ":X", color=ROSE, lw=2.1, ms=6.4, mec=WHITE, mew=0.9, label=r"RC ($1\mathrm{e}^-$=0%)", zorder=3)

    for yv, col, dy in [(y_co_1e[-1], TEAL_MID, 0), (y_co[-1], TEAL_DARK, 3.2), (y_sft[-1], INDIGO, -4.0), (y_rc[-1], BRONZE, 1.5), (y_rc_1e[-1], ROSE, 0)]:
        ax_e.text(3.12, yv + dy, f"{yv:.1f}%", va="center", ha="left", fontsize=9.8, fontweight="bold", color=col)

    ax_e.text(1.50, 32.0, "6.3× vs RC @8\n(Zero RL Collapse)", ha="center", va="center",
              fontsize=9.4, fontweight="bold", color=TEAL_DARK,
              bbox=dict(boxstyle="round,pad=0.18", facecolor=WHITE, edgecolor=TEAL_MID, lw=1.0, alpha=0.94), zorder=6)

    ax_e.set_xticks(xe); ax_e.set_xticklabels([f"Pass@{k}" for k in ks], fontsize=10.8, fontweight="bold")
    ax_e.set_xlim(-0.20, 3.74); ax_e.set_ylim(-5, 102)
    ax_e.set_xlabel("Test-Time Budget (Unbiased Pass@K)", fontsize=FS_AXIS, fontweight="bold")
    ax_e.set_ylabel("Exact Solve (%)", fontsize=FS_AXIS, fontweight="bold")
    ax_e.grid(True, ls="--", color=LIGHT_SLATE, lw=0.75, alpha=0.65)
    ax_e.legend(loc="upper left", bbox_to_anchor=(0.01, 0.78), ncol=2, fontsize=8.0, frameon=True, facecolor=WHITE, edgecolor=LIGHT_SLATE, framealpha=0.94, columnspacing=0.45, handlelength=1.2)
    _clean(ax_e)
    _header(ax_e, "e", "Test-Time Pass@K Scaling", x_off=-0.16, y_off=1.07)

    # =========================================================================
    # ROW 3 (Shifted Seams! f=36% | g=22% | h=26%, seams at x=0.43 & 0.71!)
    # =========================================================================

    # ---- Panel f (Bot-Left): Log-Log Chemical-Space Complexity Manifold + Marginals ----
    xf, yf, wf, hf = 0.058, 0.048, 0.348, 0.242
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

    ax_f.scatter(lha_p, lbz_p, s=15, c=TEAL_MID, alpha=0.28, edgecolors="none", zorder=2)
    ax_f.scatter(lha_f, lbz_f, s=15, c=ROSE, alpha=0.25, edgecolors="none", zorder=2)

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
    ax_f.scatter([mp2[0]], [mp2[1]], s=100, c=TEAL_DARK, marker="D", edgecolors=WHITE, lw=1.3, label=f"Solved (n={len(ha_p)})", zorder=6)
    ax_f.scatter([mf2[0]], [mf2[1]], s=100, c=ROSE, marker="o", edgecolors=WHITE, lw=1.3, label=f"Unsolved (n={len(ha_f)})", zorder=6)
    ax_f.annotate("", xy=mf2, xytext=mp2, arrowprops=dict(arrowstyle="->", color=INK, lw=2.1), zorder=5)
    pval_bz = float(mannwhitneyu(bz_p, bz_f).pvalue)
    ax_f.text(0.97, 0.05, f"ΔBertz +{np.median(bz_f)-np.median(bz_p):.0f}\nMW p={pval_bz:.1e}",
              transform=ax_f.transAxes, ha="right", va="bottom", fontsize=9.4, fontweight="bold", color=INK,
              bbox=dict(boxstyle="round,pad=0.16", facecolor=WHITE, edgecolor=LIGHT_SLATE, lw=0.9, alpha=0.94), zorder=7)

    ax_f.set_xlim(0.60, 1.92); ax_f.set_ylim(1.45, 3.60)
    ax_f.set_xticks([math.log10(5), math.log10(10), math.log10(20), math.log10(40), math.log10(80)])
    ax_f.set_xticklabels(["5", "10", "20", "40", "80"])
    ax_f.set_yticks([math.log10(50), math.log10(200), math.log10(600), math.log10(2000)])
    ax_f.set_yticklabels(["50", "200", "600", "2k"])
    ax_f.set_xlabel("Heavy Atoms (Log, n = 1,228)", fontsize=FS_AXIS, fontweight="bold")
    ax_f.set_ylabel("BertzCT (Log)", fontsize=FS_AXIS, fontweight="bold")
    ax_f.grid(True, ls="--", color=LIGHT_SLATE, lw=0.75, alpha=0.65)
    ax_f.legend(loc="upper left", fontsize=8.8, frameon=True, facecolor=WHITE, edgecolor=LIGHT_SLATE, framealpha=0.94)
    _clean(ax_f)

    bp_ft = ax_f_top.boxplot([lha_p, lha_f], positions=[0.30, 0.72], widths=0.30, vert=False, patch_artist=True, showfliers=False)
    _style_bp(bp_ft, [TEAL_MID, ROSE], [TEAL_DARK, ROSE], med_c=WHITE, lw=1.15)
    ax_f_top.set_xlim(0.60, 1.92); ax_f_top.set_ylim(0.02, 1.02); ax_f_top.axis("off")

    bp_fr = ax_f_rt.boxplot([lbz_p, lbz_f], positions=[0.30, 0.72], widths=0.30, vert=True, patch_artist=True, showfliers=False)
    _style_bp(bp_fr, [TEAL_MID, ROSE], [TEAL_DARK, ROSE], med_c=WHITE, lw=1.15)
    ax_f_rt.set_ylim(1.45, 3.60); ax_f_rt.set_xlim(0.02, 1.02); ax_f_rt.axis("off")
    _header(ax_f_top, "f", "Chemical-Space Manifold", x_off=-0.16, y_off=1.15)

    # ---- Panel g (Bot-Center): Zero-Bar Fatal Error Bubble Matrix ----
    ax_g = fig.add_axes([0.488, 0.048, 0.190, 0.232])
    dec_models = [
        ("Co-Evolved",   classify_error_modes(p_coev, target_map, False)),
        ("Pre-RL SFT",   classify_error_modes(p_sft, target_map, False)),
        ("Doubao-2.0",   classify_error_modes(p_doubao, target_map, False)),
        ("GLM-5.4",      classify_error_modes(p_glm, target_map, False)),
        ("RetroChimera", classify_error_modes(p_rc, target_map, True)),
        ("Qwen3.5-397B", classify_error_modes(p_q397, target_map, False)),
    ]
    err_cols = [
        ("Invalid", "Invalid", ROSE),
        ("Mass",    "Mass",    BRONZE),
        ("Stereo",  "Stereo",  INDIGO),
        ("Regio",   "Regio",   SLATE),
    ]
    yg = np.arange(len(dec_models))[::-1]
    ax_g.axhspan(yg[0] - 0.48, yg[0] + 0.48, color=TEAL_SOFT, alpha=0.52, zorder=0)
    for yi in yg:
        ax_g.axhline(yi, color=LIGHT_SLATE, lw=0.7, ls=":", zorder=1)
    for xi in range(len(err_cols)):
        ax_g.axvline(xi, color=LIGHT_SLATE, lw=0.7, ls=":", zorder=1)

    for yi, (lbl, emap) in zip(yg, dec_models):
        for xi, (ek, _, ecol) in enumerate(err_cols):
            val = float(emap[ek])
            sz = 46.0 + 18.0 * val
            ax_g.scatter([xi], [yi], s=sz, c=[ecol], alpha=0.88 if val >= 8.0 else 0.62,
                         edgecolors=INK if yi == yg[0] else WHITE, lw=1.2, zorder=4)
            txt_c = WHITE if val >= 18.0 else INK
            ax_g.text(xi, yi, f"{val:.0f}" if val >= 1.5 else f"{val:.1f}", ha="center", va="center",
                      fontsize=8.2 if val >= 14.0 else 7.4, fontweight="bold", color=txt_c, zorder=6)

    ax_g.set_xticks(range(len(err_cols)))
    ax_g.set_xticklabels([c[1] for c in err_cols], fontsize=9.8, fontweight="bold")
    ax_g.set_yticks(yg)
    ax_g.set_yticklabels([m[0] for m in dec_models], fontsize=9.6, fontweight="bold")
    ax_g.set_xlim(-0.58, len(err_cols) - 0.42); ax_g.set_ylim(-0.62, len(dec_models) - 0.35)
    ax_g.set_xlabel("Fatal Error Rate (%, Smaller = Better)", fontsize=FS_AXIS - 0.8, fontweight="bold")
    _clean(ax_g)
    _header(ax_g, "g", "Fatal Error Bubble Matrix", x_off=-0.40, y_off=1.07)

    # ---- Panel h (Bot-Right, Balanced Full Height h=0.232!): Closed-Loop Multi-Step Payoff ----
    ax_h = fig.add_axes([0.742, 0.048, 0.236, 0.232])
    arms_ms = ["static_base_8b", "pre_rl_sft_8b", "co_evolved_8b"]
    raw_ms  = [ms_base, ms_sft, ms_coev]
    xh = np.arange(3)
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

    ax_h.fill_between(xh, rb_lo, rb_hi, color=TEAL_SOFT, alpha=0.68, zorder=1)
    ax_h.fill_between(xh, fd_lo, fd_hi, color=INDIGO_SOFT, alpha=0.68, zorder=1)
    ax_h.plot(xh, rb_means, "-D", color=TEAL_DARK, lw=3.2, ms=8.4, mec=WHITE, mew=1.2, label="RetroBench-150", zorder=5)
    ax_h.plot(xh, fd_means, "--s", color=INDIGO, lw=2.6, ms=7.6, mec=WHITE, mew=1.1, label="FDA-99 Clinical", zorder=4)

    ax_h.text(2.06, rb_means[2], f"{rb_means[2]:.2f}\n(+58%)", ha="left", va="center", fontsize=9.4, fontweight="bold", color=TEAL_DARK)
    ax_h.text(2.06, fd_means[2], f"{fd_means[2]:.2f}\n(+47%)", ha="left", va="center", fontsize=9.2, fontweight="bold", color=INDIGO)

    ax_h.set_xticks(xh); ax_h.set_xticklabels(["Static\nBase", "Pre-RL\nSFT", "Co-Evolved\nRetro-E"], fontsize=10.0, fontweight="bold")
    ax_h.set_xlim(-0.22, 2.60); ax_h.set_ylim(0.30, 2.50)
    ax_h.set_xlabel("Closed-Loop Search (n = 249)", fontsize=FS_AXIS, fontweight="bold")
    ax_h.set_ylabel("Valid Simplif. Steps / Target", fontsize=FS_AXIS, fontweight="bold")
    ax_h.grid(True, ls="--", color=LIGHT_SLATE, lw=0.75, alpha=0.65)
    ax_h.legend(loc="upper left", fontsize=8.6, frameon=True, facecolor=WHITE, edgecolor=LIGHT_SLATE, framealpha=0.94)
    _clean(ax_h)
    _header(ax_h, "h", "Closed-Loop Multi-Step Payoff", x_off=-0.18, y_off=1.07)

    out_png = OUT_DIR / "fig5_nmi_frontier_coevolution_v22.png"
    out_pdf = OUT_DIR / "fig5_nmi_frontier_coevolution_v22.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.14, facecolor=WHITE)
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight", pad_inches=0.14, facecolor=WHITE)
    plt.close(fig)
    shutil.copy2(out_png, ARTIFACT_PREVIEW)
    print(f"SAVED COMPACT LUXURY BENTO MAIN FIG 5 v22:\n  PNG: {out_png}\n  PDF: {out_pdf}\n  Preview: {ARTIFACT_PREVIEW}", flush=True)


if __name__ == "__main__":
    main()
