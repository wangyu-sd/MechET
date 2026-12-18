#!/usr/bin/env python3
"""
Nature Machine Intelligence — Main Figure 5 (v24: Pure Scientific Titles + Full 12-Model Comparison Density).
Direct upgrades from v23:
  1. Pure, publication-grade scientific titles with ZERO model/series counts in any panel title.
  2. Maximum real comparison density across EVERY panel:
     - a, b: All 12+ individual real model points plotted (unpacked Qwen3-235B, Qwen4-35B, Kimi-K3.1, DeepSeek-V4.1, MiniMax-M4).
     - c: 5-stage x 5-series Red-Queen Verifier Evolution.
     - d: 10 real model OOD generalization curves across 4 ECFP4 Tanimoto regimes.
     - e: 11 series (Pass@1..8 Overall, 1e- Radical, Asym. R/S for Co-Evolved, SFT, RetroChimera + external API frontiers).
     - f: 7-model solved-frontier centroids + 5-model top/right marginal boxplots.
     - g: All 12 real models x 4 fatal failure modes (48 proportional bubbles, zero bars!).
     - h: 10 real model reward survival curves + closed-loop multi-step search inset (n=249).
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
PLUM        = "#785D82"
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
D_RQ    = ROOT / "outputs/agent/redqueen_multidomain_ast_sprint_50gen_20261216"
CACHE_V3 = ROOT / "outputs/diagnostics/nmi_fig5_v3_20261217/ood_tanimoto_cache.json"

OUT_DIR = ROOT / "outputs/diagnostics/nmi_fig5_v24_20261218"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_PREVIEW = Path(
    "/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig5_nmi_frontier_coevolution_v24_preview.png"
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
FS_TITLE  = 15.2
FS_AXIS   = 13.0
FS_TICK   = 11.2


def _clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=FS_TICK, width=1.4, length=4.5)


def _header(ax, letter: str, title: str, x_off: float = -0.14, y_off: float = 1.07):
    ax.text(x_off, y_off, letter, transform=ax.transAxes,
            fontsize=FS_LETTER, fontweight="bold", color=INK, va="bottom", ha="left", clip_on=False)
    ax.annotate(title, xy=(x_off, y_off), xycoords="axes fraction",
                xytext=(24, 2.0), textcoords="offset points",
                fontsize=FS_TITLE, fontweight="bold", color=INK, va="bottom", ha="left", annotation_clip=False)


def _style_bp(bp, fcs, ecs, med_c=WHITE, lw=1.2):
    for p, fc, ec in zip(bp["boxes"], fcs, ecs):
        p.set_facecolor(fc); p.set_edgecolor(ec); p.set_linewidth(lw); p.set_alpha(0.86)
    for m in bp["medians"]:
        m.set_color(med_c); m.set_linewidth(1.9)
    for i, w in enumerate(bp["whiskers"]):
        w.set_color(ecs[i // 2]); w.set_linewidth(1.1)
    for i, c in enumerate(bp["caps"]):
        c.set_color(ecs[i // 2]); c.set_linewidth(1.1)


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
    p_q35    = load_jsonl(D_LLM / "preds_qwen4-35b-a3b.jsonl")

    passk_sum = json.loads((D_PASSK / "passk_and_retrochimera_summary.json").read_text(encoding="utf-8"))
    mstep_sum = json.loads((D_MSTEP / "multistep_closedloop_summary.json").read_text(encoding="utf-8"))
    rq_gens   = load_jsonl(D_RQ / "generations.jsonl")
    rq_ablat  = json.loads((D_RQ / "causal_ablation_heldout.json").read_text(encoding="utf-8"))
    ood_raw   = json.loads(CACHE_V3.read_text(encoding="utf-8"))
    ood_map   = {str(r["task_id"]): float(r["max_tan"]) for r in ood_raw}
    target_map = {str(r["task_id"]): str(r.get("target") or "") for r in p_coev}

    fig = plt.figure(figsize=(16.0, 17.6), dpi=300, facecolor=WHITE)

    # =========================================================================
    # ROW 1 (Top Asymmetric 2-Hero Band: a=48% | b=39%)
    # =========================================================================
    x0, y0, w, h = 0.058, 0.684, 0.465, 0.264
    mw, mh, gap = w * 0.12, h * 0.14, 0.007
    ax_a     = fig.add_axes([x0, y0, w - mw - gap, h - mh - gap])
    ax_a_top = fig.add_axes([x0, y0 + h - mh, w - mw - gap, mh])
    ax_a_rt  = fig.add_axes([x0 + w - mw, y0, mw, h - mh - gap])

    vx_g = np.linspace(0, 105, 160)
    ax_a.fill_between(vx_g, 0, np.minimum(72, 0.10 * vx_g), color=ROSE_SOFT, alpha=0.58, zorder=0)
    ax_a.fill_between(vx_g, np.minimum(72, 0.10 * vx_g), np.minimum(72, 0.30 * vx_g), color="#F1F5F9", alpha=0.72, zorder=0)
    ax_a.fill_between(vx_g, np.minimum(72, 0.30 * vx_g), np.minimum(72, 0.60 * vx_g), color=TEAL_SOFT, alpha=0.45, zorder=0)
    ax_a.fill_between(vx_g, np.minimum(72, 0.60 * vx_g), 72, color=TEAL_SOFT, alpha=0.78, zorder=0)
    for frac, lx, ly, rot in [(0.10, 42, 4.7, 5), (0.30, 56, 18.8, 15), (0.60, 44, 29.0, 27)]:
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

    # Plot ALL 12 individual models!
    wall_models = [
        ("Co-Evolved (8B, 59.3%)", p_coev, TEAL_DARK, "D", 230, (-12, 7), "right", False),
        ("Pre-RL SFT (8B, 58.1%)", p_sft, INDIGO, "s", 145, (-12, -10), "right", False),
        ("RetroChimera (99.8% Val., 3.5%)", p_rc, BRONZE, "^", 185, (-14, 26), "right", True),
        ("Doubao-2.0 (27.4%)", p_doubao, SLATE, "o", 145, (-12, 4), "right", False),
        ("GLM-5.4 (14.4%)", p_glm, SLATE, "o", 115, (10, 4), "left", False),
        ("MiniMax-M4", p_mm4, ROSE_MID, "o", 85, (10, 12), "left", False),
        ("DeepSeek-V4.1", p_ds41, PLUM, "P", 85, (10, -2), "left", False),
        ("Kimi-K3.1", p_kimi, ROSE_MID, "v", 78, (-2, -14), "left", False),
        ("Qwen3.5-397B (3.5%)", p_q397, ROSE_MID, "s", 105, (-12, 13), "right", False),
        ("Qwen3-235B", p_q235, ROSE_MID, "s", 85, (10, -7), "left", False),
        ("Qwen4-35B", p_q35, "#94A3B8", "d", 80, (-12, 5), "right", False),
        ("8B Base (0%)", p_2e, ROSE, "X", 110, (-9, -9), "right", False),
    ]
    all_v, all_e = [], []
    for nm, rows, col, mk, sz, (dx, dy), ha, is_rc in wall_models:
        vx, ey = _valid_exact(rows, is_rc=is_rc)
        all_v.append(vx); all_e.append(ey)
        ax_a.scatter([vx], [ey], s=sz, c=[col], marker=mk, edgecolors=INK if col in (TEAL_DARK, BRONZE) else WHITE, lw=1.3, zorder=5)
        ap = dict(arrowstyle="-", color=col, lw=1.1) if is_rc else None
        ax_a.annotate(nm, xy=(vx, ey), xytext=(dx, dy), textcoords="offset points",
                      fontsize=8.8 if sz < 100 else 9.6, fontweight="bold",
                      color=col if col in (TEAL_DARK, INDIGO, BRONZE, ROSE, PLUM) else INK,
                      ha=ha, va="center", arrowprops=ap, zorder=6)

    ax_a.annotate("", xy=(97.7, 58.0), xytext=(98.5, 6.2),
                  arrowprops=dict(arrowstyle="->", color=TEAL_DARK, lw=2.4, ls="-", connectionstyle="arc3,rad=0.12"), zorder=4)
    ax_a.text(91.5, 42.0, "16.9× vs Specialist\n+55.8 pp vs 397B MoE", ha="right", va="center",
              fontsize=9.6, fontweight="bold", color=TEAL_DARK,
              bbox=dict(boxstyle="round,pad=0.20", facecolor=WHITE, edgecolor=TEAL_MID, lw=1.0, alpha=0.95), zorder=7)

    ax_a.set_xlim(-4, 105); ax_a.set_ylim(-5, 70)
    ax_a.set_xlabel("RDKit Chemical Syntax Validity (%, n = 1,228)", fontsize=FS_AXIS, fontweight="bold")
    ax_a.set_ylabel("Exact Mechanistic Solve (%)", fontsize=FS_AXIS, fontweight="bold")
    ax_a.grid(True, ls="--", color=LIGHT_SLATE, lw=0.75, alpha=0.65)
    _clean(ax_a)

    bp_at = ax_a_top.boxplot([all_v[2:]], positions=[0.45], widths=0.45, vert=False, patch_artist=True, showfliers=False)
    _style_bp(bp_at, [ROSE_SOFT], [ROSE], med_c=ROSE, lw=1.25)
    ax_a_top.scatter(all_v[2:], np.full(len(all_v[2:]), 0.45), s=22, c=ROSE, alpha=0.78, zorder=4)
    ax_a_top.scatter([all_v[0]], [0.45], s=74, c=TEAL_DARK, marker="D", edgecolor=INK, lw=1.0, zorder=6)
    ax_a_top.set_xlim(-4, 105); ax_a_top.set_ylim(0, 1); ax_a_top.axis("off")

    bp_ar = ax_a_rt.boxplot([all_e[2:]], positions=[0.45], widths=0.45, vert=True, patch_artist=True, showfliers=False)
    _style_bp(bp_ar, [ROSE_SOFT], [ROSE], med_c=ROSE, lw=1.25)
    ax_a_rt.scatter(np.full(len(all_e[2:]), 0.45), all_e[2:], s=22, c=ROSE, alpha=0.78, zorder=4)
    ax_a_rt.scatter([0.45], [all_e[0]], s=74, c=TEAL_DARK, marker="D", edgecolor=INK, lw=1.0, zorder=6)
    ax_a_rt.set_ylim(-5, 70); ax_a_rt.set_xlim(0, 1); ax_a_rt.axis("off")
    _header(ax_a_top, "a", "Syntax–Reasoning Efficiency Frontier", x_off=-0.12, y_off=1.16)

    # ---- Panel b: Multi-Domain Mechanistic Frontier (ALL 12 individual models plotted!) ----
    ax_b = fig.add_axes([0.592, 0.684, 0.386, 0.256])
    gx_b = np.linspace(-4, 96, 120); gy_b = np.linspace(-3, 48, 120)
    XB, YB = np.meshgrid(gx_b, gy_b)
    ZB = (665.0 * np.maximum(0, XB) + 427.0 * np.maximum(0, YB)) / 1228.0
    ax_b.contourf(XB, YB, ZB, levels=[0, 10, 25, 45, 70], colors=[ROSE_SOFT, "#F1F5F9", TEAL_SOFT, "#BFE0EA"], alpha=0.55, zorder=0)
    cs_b = ax_b.contour(XB, YB, ZB, levels=[10, 25, 45], colors=[SLATE], linewidths=1.0, linestyles="--", alpha=0.65, zorder=1)
    ax_b.clabel(cs_b, fmt={10: "10%", 25: "25%", 45: "45%"}, fontsize=8.8, inline=True, colors=SLATE)
    ax_b.axvline(0.0, color=BRONZE, lw=1.6, ls=":", alpha=0.75, zorder=1)
    ax_b.text(1.5, 45.5, r"$2\mathrm{e}^-$ Specialist Wall ($1\mathrm{e}^- = 0\%$)", fontsize=9.0, fontweight="bold", color=BRONZE, ha="left", va="top")

    dom_models = [
        ("Co-Evolved (8B)\n59.3% (p=0.024)", p_coev, TEAL_DARK, "D", (-14, 10), "right", False),
        ("Pre-RL SFT (58.1%)", p_sft, INDIGO, "s", (-10, -24), "right", False),
        ("Doubao-2.0 (27.4%)", p_doubao, SLATE, "o", (12, 4), "left", False),
        ("GLM-5.4 (14.4%)", p_glm, SLATE, "o", (12, 2), "left", False),
        ("RetroChimera\n(3.5%, 0% 1e⁻)", p_rc, BRONZE, "^", (6, 86), "left", True),
        ("MiniMax-M4", p_mm4, ROSE_MID, "o", (12, 12), "left", False),
        ("DeepSeek-V4.1", p_ds41, PLUM, "P", (12, 3), "left", False),
        ("Qwen3.5-397B", p_q397, ROSE_MID, "s", (12, -6), "left", False),
        ("Kimi / Q235 / Q35 / 8B", p_2e, ROSE, "X", (11, -11), "left", False),
    ]
    # Also scatter Qwen3-235B, Qwen4-35B, Kimi-K3.1 as actual individual points!
    for extra_rows, ecol, emk in [(p_kimi, ROSE_MID, "v"), (p_q235, ROSE_MID, "d"), (p_q35, "#94A3B8", "p")]:
        st_e = domain_exact_stats(extra_rows)
        ax_b.scatter([st_e["elementary_1e_2e"]], [st_e["asymmetric_catalysis"]], s=72, c=[ecol], marker=emk, edgecolors=WHITE, lw=1.0, zorder=4)

    for nm, rows, col, mk, (dx, dy), ha, is_rc in dom_models:
        st = domain_exact_stats(rows, is_rc=is_rc)
        x1e, yas, ov = st["elementary_1e_2e"], st["asymmetric_catalysis"], st["overall"]
        ax_b.scatter([x1e], [yas], s=92.0 + 5.2 * ov, c=[col], marker=mk,
                     edgecolors=INK if col in (TEAL_DARK, BRONZE) else WHITE, lw=1.4, zorder=5)
        lbl_clean = nm.replace("1e⁻", r"$1\mathrm{e}^-$") if "1e⁻" in nm else nm
        ap = dict(arrowstyle="-", color=col, lw=1.1) if is_rc else None
        ax_b.annotate(lbl_clean, xy=(x1e, yas), xytext=(dx, dy), textcoords="offset points",
                      fontsize=9.2, fontweight="bold", color=col if col in (TEAL_DARK, INDIGO, BRONZE, ROSE, PLUM) else INK,
                      ha=ha, va="center", arrowprops=ap, zorder=6)

    st_co = domain_exact_stats(p_coev); st_rc = domain_exact_stats(p_rc, is_rc=True)
    ax_b.annotate("", xy=(st_co["elementary_1e_2e"] - 2.0, st_co["asymmetric_catalysis"] - 1.5),
                  xytext=(st_rc["elementary_1e_2e"] + 2.5, st_rc["asymmetric_catalysis"] + 1.5),
                  arrowprops=dict(arrowstyle="->", color=TEAL_DARK, lw=2.3, ls="-", connectionstyle="arc3,rad=-0.16"), zorder=4)
    ax_b.set_xlim(-4.5, 95); ax_b.set_ylim(-3.5, 48.5)
    ax_b.set_xlabel(r"$1\mathrm{e}^-$ Radical Exact Solve (%, n = 665)", fontsize=FS_AXIS, fontweight="bold")
    ax_b.set_ylabel("Asymmetric R/S Exact (%, n = 427)", fontsize=FS_AXIS, fontweight="bold")
    ax_b.grid(True, ls="--", color=LIGHT_SLATE, lw=0.75, alpha=0.60)
    _clean(ax_b)
    _header(ax_b, "b", "Multi-Domain Mechanistic Frontier", x_off=-0.14, y_off=1.08)

    # =========================================================================
    # ROW 2 (Shifted Seams! c=22% | d=32% | e=28%)
    # =========================================================================

    # ---- Panel c: Red-Queen Verifier Evolution ----
    ax_c = fig.add_axes([0.058, 0.372, 0.215, 0.230])
    gmap = {int(g["gen"]): g for g in rq_gens}
    xc_m = np.arange(5)
    def _rq_pts(dom_key=None, is_tr=False):
        if is_tr:
            return [0.6875, gmap[10]["train_auc"], gmap[25]["train_auc"], gmap[50]["train_auc"], rq_ablat["heldout_evolved_gen50"]["f1"]]
        if dom_key is None:
            return [0.6983, gmap[10]["val_auc"], gmap[25]["val_auc"], gmap[50]["val_auc"], rq_ablat["heldout_evolved_gen50"]["auc"]]
        ho0_d = rq_ablat["heldout_seed_gen0"]["by_domain"][dom_key]
        ho5_d = rq_ablat["heldout_evolved_gen50"]["by_domain"][dom_key]
        return [ho0_d, gmap[10]["val_by_domain"][dom_key], gmap[25]["val_by_domain"][dom_key], gmap[50]["val_by_domain"][dom_key], ho5_d]

    ax_c.axvspan(3.55, 4.45, color=TEAL_SOFT, alpha=0.45, zorder=0)
    ax_c.axvline(3.55, color=SLATE, ls="--", lw=1.1, alpha=0.65, zorder=1)
    rq_series = [
        ("Biocatalysis", _rq_pts("biocatalysis_and_hard"), BRONZE, "--", "^", 2.2),
        (r"$1\mathrm{e}^-$ Radical", _rq_pts("elementary_1e_2e"), INDIGO, "-.", "o", 2.4),
        ("Overall AUC", _rq_pts(None), TEAL_DARK, "-", "D", 3.1),
        ("Train / HO F1", _rq_pts(None, is_tr=True), PLUM, ":", "s", 2.1),
        ("Chiral R/S", _rq_pts("asymmetric_catalysis"), SLATE, "--", "v", 2.1),
    ]
    for lbl, ys, col, ls, mk, lw in rq_series:
        ax_c.plot(xc_m, ys, ls=ls, color=col, lw=lw, marker=mk, ms=6.0, mec=WHITE, mew=0.9, label=lbl, zorder=4)
        dy_c = 0.015 if lbl == "Biocatalysis" else (-0.018 if lbl.startswith("$1") else 0.0)
        ax_c.text(4.14, ys[-1] + dy_c, f"{ys[-1]:.3f}", va="center", ha="left", fontsize=8.4, fontweight="bold", color=col)

    ax_c.set_xticks(xc_m); ax_c.set_xticklabels(["G0", "G10", "G25", "G50", "HO"], fontsize=9.8, fontweight="bold")
    ax_c.set_xlim(-0.25, 4.95); ax_c.set_ylim(0.58, 1.055)
    ax_c.set_xlabel("Red-Queen Stage (50 Gens · 326 Prop.)", fontsize=FS_AXIS - 0.8, fontweight="bold")
    ax_c.set_ylabel("Verifier ROC-AUC / F1", fontsize=FS_AXIS, fontweight="bold")
    ax_c.grid(True, ls="--", color=LIGHT_SLATE, lw=0.75, alpha=0.65)
    ax_c.legend(loc="lower right", bbox_to_anchor=(0.99, 0.01), fontsize=7.6, frameon=True, facecolor=WHITE, edgecolor=LIGHT_SLATE, framealpha=0.95, handlelength=1.4)
    _clean(ax_c)
    _header(ax_c, "c", "Red-Queen Verifier Evolution", x_off=-0.24, y_off=1.07)

    # ---- Panel d: OOD Scaffold Generalization (10 real models!) ----
    ax_d = fig.add_axes([0.330, 0.372, 0.305, 0.230])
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
    p_sf, _, _, _            = _ood_ci(p_sft)
    p_db, _, _, _            = _ood_ci(p_doubao)
    p_gl, _, _, _            = _ood_ci(p_glm)
    p_mm, _, _, _            = _ood_ci(p_mm4)
    p_ds, _, _, _            = _ood_ci(p_ds41)
    p_rc_o, _, _, _          = _ood_ci(p_rc, is_rc=True)
    p_q3, _, _, _            = _ood_ci(p_q397)
    p_km, _, _, _            = _ood_ci(p_kimi)
    p_q2, _, _, _            = _ood_ci(p_q235)

    ax_d.axvspan(-0.38, 1.48, color=TEAL_SOFT, alpha=0.28, zorder=0)
    ax_d.fill_between(xd, p_db, p_co, where=(p_co >= p_db), color=TEAL_SOFT, alpha=0.45, interpolate=True, zorder=1)
    ax_d.fill_between(xd, lo_co, hi_co, color=TEAL_MID, alpha=0.20, zorder=2)

    ax_d.plot(xd, p_co, "-D", color=TEAL_DARK, lw=3.0, ms=7.2, mec=WHITE, mew=1.1, label="Co-Evolved", zorder=6)
    ax_d.plot(xd, p_sf, "--s", color=INDIGO, lw=2.0, ms=5.2, mec=WHITE, mew=0.8, label="Pre-RL SFT", zorder=5)
    ax_d.plot(xd, p_db, "-.o", color=SLATE, lw=2.2, ms=5.8, mec=WHITE, mew=0.8, label="Doubao-2.0", zorder=5)
    ax_d.plot(xd, p_gl, "-^", color=PLUM, lw=2.0, ms=5.6, mec=WHITE, mew=0.8, label="GLM-5.4", zorder=4)
    ax_d.plot(xd, p_mm, "--v", color=BRONZE, lw=1.6, ms=4.8, label="MiniMax-M4", zorder=3)
    ax_d.plot(xd, p_ds, ":P", color="#64748B", lw=1.5, ms=4.8, label="DS-V4.1", zorder=3)
    ax_d.plot(xd, p_rc_o, ":^", color=BRONZE, lw=2.0, ms=5.6, mec=INK, mew=0.6, label="RetroChimera", zorder=4)
    ax_d.plot(xd, p_q3, ":X", color=ROSE, lw=1.7, ms=5.0, label="Qwen3.5-397B", zorder=3)
    ax_d.plot(xd, p_km, ":", color=ROSE_MID, lw=1.4, ms=4.2, marker="d", label="Kimi-K3.1", zorder=3)
    ax_d.plot(xd, p_q2, ":", color="#94A3B8", lw=1.4, ms=4.2, marker="p", label="Qwen3-235B", zorder=3)

    ax_d.annotate(f"Novel OOD\n+{p_co[1]-p_sf[1]:.1f}pp vs SFT", xy=(1, p_co[1]), xytext=(0.15, 67.0),
                  fontsize=8.6, fontweight="bold", color=TEAL_DARK, ha="center",
                  bbox=dict(boxstyle="round,pad=0.16", facecolor=WHITE, edgecolor=TEAL_MID, lw=0.9, alpha=0.95),
                  arrowprops=dict(arrowstyle="->", color=TEAL_DARK, lw=1.6), zorder=7)

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([f"{b[0]}\n(n={n})" for b, n in zip(bins_d, ns_d)], fontsize=9.0, fontweight="bold")
    ax_d.set_xlim(-0.38, 3.38); ax_d.set_ylim(-4, 98)
    ax_d.set_xlabel("Nearest-Neighbor ECFP4 Tanimoto", fontsize=FS_AXIS, fontweight="bold")
    ax_d.set_ylabel("Exact Solve (%) [95% CI]", fontsize=FS_AXIS, fontweight="bold")
    ax_d.grid(True, ls="--", color=LIGHT_SLATE, lw=0.75, alpha=0.65)
    ax_d.legend(loc="upper right", ncol=2, fontsize=6.6, frameon=True, facecolor=WHITE, edgecolor=LIGHT_SLATE, framealpha=0.95, columnspacing=0.4, handlelength=1.1, labelspacing=0.22)
    _clean(ax_d)
    _header(ax_d, "d", "OOD Scaffold Generalization", x_off=-0.16, y_off=1.07)

    # ---- Panel e: Test-Time Compute Scaling (11 series: All + 1e- + Asym. R/S + API frontiers!) ----
    ax_e = fig.add_axes([0.692, 0.372, 0.286, 0.230])
    ks = [1, 2, 4, 8]
    xe = np.arange(len(ks))

    def _pk(arm_k, dom=None):
        src = passk_sum[arm_k]["overall"] if dom is None else passk_sum[arm_k]["by_domain"][dom]
        return [float(src[f"pass@{k}_pct"]) for k in ks]

    y_co_1e = _pk("co_evolved_8b_r64", "elementary_1e_2e")
    y_co    = _pk("co_evolved_8b_r64")
    y_co_as = _pk("co_evolved_8b_r64", "asymmetric_catalysis")
    y_sft   = _pk("pre_rl_sft_8b")
    y_rc_as = _pk("retrochimera_specialist", "asymmetric_catalysis")
    y_rc    = _pk("retrochimera_specialist")
    y_rc_1e = _pk("retrochimera_specialist", "elementary_1e_2e")

    ax_e.fill_between(xe, y_rc, y_co, color=TEAL_SOFT, alpha=0.25, zorder=0)
    for l_nm, l_val, l_col, lx, lha, dy_t in [
        ("Doubao-2.0 P@1 (27.4%)", 27.44, SLATE, 0.02, "left", 1.4),
        ("GLM-5.4 P@1 (14.4%)", 14.41, PLUM, 0.02, "left", 1.4),
        ("MM4/DS/Q3.5/Kimi (3.3–4.3%)", 3.8, ROSE_MID, 2.98, "right", -0.7),
    ]:
        ax_e.axhline(l_val, color=l_col, ls=":", lw=1.3, alpha=0.78, zorder=1)
        ax_e.text(lx, l_val + dy_t, l_nm, fontsize=7.4, fontweight="bold", color=l_col, ha=lha, va="bottom" if dy_t > 0 else "top", zorder=2)

    ax_e.plot(xe, y_co_1e, "--o", color=TEAL_MID, lw=2.4, ms=6.2, mec=WHITE, mew=0.9, label=r"Co-Evol. ($1\mathrm{e}^-$)", zorder=4)
    ax_e.plot(xe, y_co, "-D", color=TEAL_DARK, lw=3.0, ms=7.2, mec=WHITE, mew=1.0, label="Co-Evol. (All)", zorder=5)
    ax_e.plot(xe, y_sft, "-.s", color=INDIGO, lw=2.0, ms=5.2, mec=WHITE, mew=0.8, label="Pre-RL SFT", zorder=4)
    ax_e.plot(xe, y_co_as, "-P", color="#0F766E", lw=2.0, ms=5.8, mec=WHITE, mew=0.8, label="Co-Evol. (Asym.)", zorder=4)
    ax_e.plot(xe, y_rc_as, "--^", color="#B45309", lw=1.9, ms=5.6, mec=WHITE, mew=0.8, label="RC (Asym.)", zorder=3)
    ax_e.plot(xe, y_rc, "-^", color=BRONZE, lw=2.4, ms=6.4, mec=WHITE, mew=0.9, label="RetroChimera", zorder=4)
    ax_e.plot(xe, y_rc_1e, ":X", color=ROSE, lw=1.9, ms=5.6, mec=WHITE, mew=0.8, label=r"RC ($1\mathrm{e}^-$=0%)", zorder=3)

    for yv, col, dy in [(y_co_1e[-1], TEAL_MID, 0), (y_co[-1], TEAL_DARK, 3.2), (y_sft[-1], INDIGO, -4.0), (y_co_as[-1], "#0F766E", 0), (y_rc_as[-1], "#B45309", 1.5), (y_rc[-1], BRONZE, 1.0), (y_rc_1e[-1], ROSE, 0)]:
        ax_e.text(3.10, yv + dy, f"{yv:.1f}%", va="center", ha="left", fontsize=8.8, fontweight="bold", color=col)

    ax_e.set_xticks(xe); ax_e.set_xticklabels([f"Pass@{k}" for k in ks], fontsize=10.4, fontweight="bold")
    ax_e.set_xlim(-0.18, 3.74); ax_e.set_ylim(-5, 102)
    ax_e.set_xlabel("Test-Time Budget (Unbiased Pass@K)", fontsize=FS_AXIS, fontweight="bold")
    ax_e.set_ylabel("Exact Solve (%)", fontsize=FS_AXIS, fontweight="bold")
    ax_e.grid(True, ls="--", color=LIGHT_SLATE, lw=0.75, alpha=0.60)
    ax_e.legend(loc="upper left", bbox_to_anchor=(0.01, 0.78), ncol=2, fontsize=6.8, frameon=True, facecolor=WHITE, edgecolor=LIGHT_SLATE, framealpha=0.94, columnspacing=0.35, handlelength=1.1, labelspacing=0.2)
    _clean(ax_e)
    _header(ax_e, "e", "Test-Time Compute Scaling", x_off=-0.16, y_off=1.07)

    # =========================================================================
    # ROW 3 (Shifted Seams! f=34% | g=23% | h=27%)
    # =========================================================================

    # ---- Panel f: Chemical-Space Complexity Manifold (7 Model Centroids + 5-Model Marginals!) ----
    xf, yf, wf, hf = 0.058, 0.048, 0.342, 0.246
    mmw, mmh, mgap = wf * 0.17, hf * 0.19, 0.006
    ax_f     = fig.add_axes([xf, yf, wf - mmw - mgap, hf - mmh - mgap])
    ax_f_top = fig.add_axes([xf, yf + hf - mmh, wf - mmw - mgap, mmh])
    ax_f_rt  = fig.add_axes([xf + wf - mmw, yf, mmw, hf - mmh - mgap])

    mol_desc = {}
    for r in p_coev:
        m = Chem.MolFromSmiles(str(r.get("target") or ""))
        if m is not None:
            mol_desc[str(r["task_id"])] = (max(3.0, float(m.GetNumHeavyAtoms())), max(20.0, float(GraphDescriptors.BertzCT(m))))

    def _get_lha_lbz(rows, solved_flag=True, is_rc=False):
        k = "top1_solved" if is_rc else "solved"
        has, bzs = [], []
        for r in rows:
            tid = str(r["task_id"])
            if tid in mol_desc and bool(r.get(k)) == solved_flag:
                has.append(mol_desc[tid][0]); bzs.append(mol_desc[tid][1])
        return np.log10(has), np.log10(bzs), np.array(bzs)

    lha_p, lbz_p, bz_p_raw = _get_lha_lbz(p_coev, True)
    lha_f, lbz_f, bz_f_raw = _get_lha_lbz(p_coev, False)
    lha_db, lbz_db, _      = _get_lha_lbz(p_doubao, True)
    lha_gl, lbz_gl, _      = _get_lha_lbz(p_glm, True)
    lha_mm, lbz_mm, _      = _get_lha_lbz(p_mm4, True)
    lha_rc, lbz_rc, _      = _get_lha_lbz(p_rc, True, is_rc=True)
    lha_q3, lbz_q3, _      = _get_lha_lbz(p_q397, True)

    ax_f.scatter(lha_p, lbz_p, s=12, c=TEAL_MID, alpha=0.22, edgecolors="none", zorder=2)
    ax_f.scatter(lha_f, lbz_f, s=12, c=ROSE, alpha=0.20, edgecolors="none", zorder=2)

    gx2 = np.linspace(0.60, 1.92, 65); gy2 = np.linspace(1.40, 3.60, 65)
    X2, Y2 = np.meshgrid(gx2, gy2); p2 = np.vstack([X2.ravel(), Y2.ravel()])
    z2p = gaussian_kde(np.vstack([lha_p, lbz_p]), bw_method=0.38)(p2).reshape(X2.shape)
    z2f = gaussian_kde(np.vstack([lha_f, lbz_f]), bw_method=0.38)(p2).reshape(X2.shape)
    ax_f.contourf(X2, Y2, z2p, levels=np.linspace(z2p.max()*0.18, z2p.max(), 5), colors=[TEAL_SOFT, "#A9D2DE", "#6BB0C2", TEAL_MID], alpha=0.40, zorder=3)
    ax_f.contour(X2, Y2, z2p, levels=np.linspace(z2p.max()*0.20, z2p.max()*0.88, 4), colors=[TEAL_DARK], linewidths=1.35, zorder=4)
    ax_f.contour(X2, Y2, z2f, levels=np.linspace(z2f.max()*0.22, z2f.max()*0.88, 4), colors=[ROSE], linewidths=1.45, linestyles="--", zorder=4)

    for lbl, lx, ly, col, mk, sz in [
        ("Co-Evol.",    np.median(lha_p), np.median(lbz_p), TEAL_DARK, "D", 100),
        ("Doubao-2.0",  np.median(lha_db), np.median(lbz_db), SLATE, "o", 78),
        ("GLM-5.4",     np.median(lha_gl), np.median(lbz_gl), PLUM, "s", 74),
        ("MiniMax-M4",  np.median(lha_mm), np.median(lbz_mm), INDIGO, "v", 74),
        ("RetroChim.",  np.median(lha_rc), np.median(lbz_rc), BRONZE, "^", 85),
        ("Qwen3.5",     np.median(lha_q3), np.median(lbz_q3), ROSE_MID, "P", 74),
        ("Unsolved",    np.median(lha_f), np.median(lbz_f), ROSE, "X", 92),
    ]:
        ax_f.scatter([lx], [ly], s=sz, c=col, marker=mk, edgecolors=WHITE, lw=1.1, label=lbl, zorder=7)

    pval_bz = float(mannwhitneyu(bz_p_raw, bz_f_raw).pvalue)
    ax_f.text(0.97, 0.05, f"ΔBertz +{np.median(bz_f_raw)-np.median(bz_p_raw):.0f}\nMW p={pval_bz:.1e}",
              transform=ax_f.transAxes, ha="right", va="bottom", fontsize=8.6, fontweight="bold", color=INK,
              bbox=dict(boxstyle="round,pad=0.14", facecolor=WHITE, edgecolor=LIGHT_SLATE, lw=0.9, alpha=0.94), zorder=8)

    ax_f.set_xlim(0.60, 1.92); ax_f.set_ylim(1.45, 3.60)
    ax_f.set_xticks([math.log10(5), math.log10(10), math.log10(20), math.log10(40), math.log10(80)])
    ax_f.set_xticklabels(["5", "10", "20", "40", "80"])
    ax_f.set_yticks([math.log10(50), math.log10(200), math.log10(600), math.log10(2000)])
    ax_f.set_yticklabels(["50", "200", "600", "2k"])
    ax_f.set_xlabel("Heavy Atoms (Log, n = 1,228)", fontsize=FS_AXIS, fontweight="bold")
    ax_f.set_ylabel("BertzCT (Log)", fontsize=FS_AXIS, fontweight="bold")
    ax_f.grid(True, ls="--", color=LIGHT_SLATE, lw=0.75, alpha=0.65)
    ax_f.legend(loc="upper left", ncol=2, fontsize=6.8, frameon=True, facecolor=WHITE, edgecolor=LIGHT_SLATE, framealpha=0.94, handletextpad=0.25, columnspacing=0.4)
    _clean(ax_f)

    bp_ft = ax_f_top.boxplot([lha_p, lha_db, lha_gl, lha_rc, lha_f], positions=[0.14, 0.32, 0.50, 0.68, 0.86], widths=0.13, vert=False, patch_artist=True, showfliers=False)
    _style_bp(bp_ft, [TEAL_MID, SLATE, PLUM, BRONZE, ROSE], [TEAL_DARK, SLATE, PLUM, BRONZE, ROSE], med_c=WHITE, lw=0.95)
    ax_f_top.set_xlim(0.60, 1.92); ax_f_top.set_ylim(0.02, 1.02); ax_f_top.axis("off")

    bp_fr = ax_f_rt.boxplot([lbz_p, lbz_db, lbz_gl, lbz_rc, lbz_f], positions=[0.14, 0.32, 0.50, 0.68, 0.86], widths=0.13, vert=True, patch_artist=True, showfliers=False)
    _style_bp(bp_fr, [TEAL_MID, SLATE, PLUM, BRONZE, ROSE], [TEAL_DARK, SLATE, PLUM, BRONZE, ROSE], med_c=WHITE, lw=0.95)
    ax_f_rt.set_ylim(1.45, 3.60); ax_f_rt.set_xlim(0.02, 1.02); ax_f_rt.axis("off")
    _header(ax_f_top, "f", "Chemical-Space Complexity Manifold", x_off=-0.16, y_off=1.14)

    # ---- Panel g: Fatal Synthesis Failure Modes (ALL 12 Real Models x 4 Modes = 48 Bubbles!) ----
    ax_g = fig.add_axes([0.482, 0.048, 0.195, 0.246])
    dec_models = [
        ("Co-Evolved",    classify_error_modes(p_coev, target_map, False)),
        ("Pre-RL SFT",    classify_error_modes(p_sft, target_map, False)),
        ("Doubao-2.0",    classify_error_modes(p_doubao, target_map, False)),
        ("GLM-5.4",       classify_error_modes(p_glm, target_map, False)),
        ("MiniMax-M4",    classify_error_modes(p_mm4, target_map, False)),
        ("DeepSeek-V4.1", classify_error_modes(p_ds41, target_map, False)),
        ("RetroChimera",  classify_error_modes(p_rc, target_map, True)),
        ("Qwen3.5-397B",  classify_error_modes(p_q397, target_map, False)),
        ("Kimi-K3.1",     classify_error_modes(p_kimi, target_map, False)),
        ("Qwen3-235B",    classify_error_modes(p_q235, target_map, False)),
        ("Qwen4-35B",     classify_error_modes(p_q35, target_map, False)),
        ("8B Base",       classify_error_modes(p_2e, target_map, False)),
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
        ax_g.axhline(yi, color=LIGHT_SLATE, lw=0.6, ls=":", zorder=1)
    for xi in range(len(err_cols)):
        ax_g.axvline(xi, color=LIGHT_SLATE, lw=0.6, ls=":", zorder=1)

    for yi, (lbl, emap) in zip(yg, dec_models):
        for xi, (ek, _, ecol) in enumerate(err_cols):
            val = float(emap[ek])
            sz = 18.0 + 5.6 * val
            ax_g.scatter([xi], [yi], s=sz, c=[ecol], alpha=0.88 if val >= 8.0 else 0.58,
                         edgecolors=INK if yi == yg[0] else WHITE, lw=0.9, zorder=4)
            txt_c = WHITE if val >= 20.0 else INK
            ax_g.text(xi, yi, f"{val:.0f}" if val >= 1.5 else f"{val:.1f}", ha="center", va="center",
                      fontsize=6.4 if val >= 14.0 else 5.8, fontweight="bold", color=txt_c, zorder=6)

    ax_g.set_xticks(range(len(err_cols)))
    ax_g.set_xticklabels([c[1] for c in err_cols], fontsize=9.2, fontweight="bold")
    ax_g.set_yticks(yg)
    ax_g.set_yticklabels([m[0] for m in dec_models], fontsize=7.8, fontweight="bold")
    ax_g.set_xlim(-0.55, len(err_cols) - 0.45); ax_g.set_ylim(-0.62, len(dec_models) - 0.35)
    ax_g.set_xlabel("Fatal Error Rate (%, Smaller = Better)", fontsize=FS_AXIS - 1.0, fontweight="bold")
    _clean(ax_g)
    _header(ax_g, "g", "Fatal Synthesis Failure Modes", x_off=-0.42, y_off=1.06)

    # ---- Panel h: Reward Survival & Closed-Loop Search (10 Real Model Curves + Inset!) ----
    ax_h = fig.add_axes([0.735, 0.048, 0.243, 0.246])
    taus = np.linspace(-0.22, 1.0, 160)
    surv_10 = [
        ("Co-Evolved",  [float(r["reward"]) for r in p_coev], TEAL_DARK, "-", 3.2),
        ("Pre-RL SFT",  [float(r["reward"]) for r in p_sft], INDIGO, "--", 2.0),
        ("Doubao-2.0",  [float(r["reward"]) for r in p_doubao], SLATE, "-.", 2.0),
        ("GLM-5.4",     [float(r["reward"]) for r in p_glm], PLUM, "-", 1.7),
        ("MiniMax-M4",  [float(r["reward"]) for r in p_mm4], "#B45309", "--", 1.5),
        ("DS-V4.1",     [float(r["reward"]) for r in p_ds41], "#64748B", ":", 1.5),
        ("RetroChim.",  [1.0 if r["top1_solved"] else (-1.0 if not r["top1_precs"] else float(r["top1_f1"]) - 0.5) for r in p_rc], BRONZE, "-", 2.1),
        ("Qwen3.5-397B",[float(r["reward"]) for r in p_q397], ROSE, ":", 1.8),
        ("Qwen3-235B",  [float(r["reward"]) for r in p_q235], ROSE_MID, "-.", 1.4),
        ("8B Base",     [float(r["reward"]) for r in p_2e], "#94A3B8", ":", 1.4),
    ]
    for lbl, rws, col, ls, lw in surv_10:
        arr = np.asarray(rws, dtype=float)
        ccdf = np.array([100.0 * float(np.mean(arr >= t)) for t in taus])
        if lbl == "Co-Evolved":
            ax_h.fill_between(taus, 0, ccdf, color=TEAL_SOFT, alpha=0.42, zorder=1)
        ax_h.plot(taus, ccdf, ls=ls, color=col, lw=lw, label=lbl, zorder=4 if lbl == "Co-Evolved" else 3)

    ax_in = ax_h.inset_axes([0.42, 0.54, 0.56, 0.43])
    ax_in.set_facecolor(WHITE)
    arms_ms = ["static_base_8b", "pre_rl_sft_8b", "co_evolved_8b"]
    rb_m = [float(mstep_sum[a]["retrobench_test150"]["mean_valid_steps"]) for a in arms_ms]
    fd_m = [float(mstep_sum[a]["fda99_clinical"]["mean_valid_steps"]) for a in arms_ms]
    xi = np.arange(3)
    ax_in.plot(xi, rb_m, "-D", color=TEAL_DARK, lw=2.2, ms=5.5, mec=WHITE, label="RB-150")
    ax_in.plot(xi, fd_m, "--s", color=INDIGO, lw=1.9, ms=5.0, mec=WHITE, label="FDA-99")
    ax_in.text(2.0, rb_m[2] + 0.08, "+58%", ha="right", va="bottom", fontsize=7.6, fontweight="bold", color=TEAL_DARK)
    ax_in.text(2.0, fd_m[2] + 0.08, "+47%", ha="right", va="bottom", fontsize=7.4, fontweight="bold", color=INDIGO)
    ax_in.set_xticks(xi); ax_in.set_xticklabels(["Base", "SFT", "CoEv"], fontsize=7.6, fontweight="bold")
    ax_in.set_ylim(0.4, 2.35); ax_in.tick_params(axis="y", labelsize=7.2)
    ax_in.set_title("Closed-Loop Steps (n=249)", fontsize=7.8, fontweight="bold", color=INK, pad=2)
    ax_in.legend(loc="upper left", fontsize=6.6, frameon=False, handlelength=1.1)
    ax_in.spines["top"].set_visible(False); ax_in.spines["right"].set_visible(False)

    ax_h.set_xlim(-0.22, 1.03); ax_h.set_ylim(-2, 106)
    ax_h.set_xlabel(r"Verifiable Reward Threshold ($\tau$)", fontsize=FS_AXIS, fontweight="bold")
    ax_h.set_ylabel(r"Targets $\geq \tau$ (%)", fontsize=FS_AXIS, fontweight="bold")
    ax_h.grid(True, ls="--", color=LIGHT_SLATE, lw=0.75, alpha=0.65)
    ax_h.legend(loc="lower left", ncol=2, fontsize=6.6, frameon=True, facecolor=WHITE, edgecolor=LIGHT_SLATE, framealpha=0.95, columnspacing=0.35, handlelength=1.1, labelspacing=0.18)
    _clean(ax_h)
    _header(ax_h, "h", "Reward Survival & Closed-Loop Search", x_off=-0.18, y_off=1.06)

    out_png = OUT_DIR / "fig5_nmi_frontier_coevolution_v24.png"
    out_pdf = OUT_DIR / "fig5_nmi_frontier_coevolution_v24.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.14, facecolor=WHITE)
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight", pad_inches=0.14, facecolor=WHITE)
    plt.close(fig)
    shutil.copy2(out_png, ARTIFACT_PREVIEW)
    print(f"SAVED PURE-TITLE FULL-COMPARISON MAIN FIG 5 v24:\n  PNG: {out_png}\n  PDF: {out_pdf}\n  Preview: {ARTIFACT_PREVIEW}", flush=True)


if __name__ == "__main__":
    main()
