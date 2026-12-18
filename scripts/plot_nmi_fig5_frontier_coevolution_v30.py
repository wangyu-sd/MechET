#!/usr/bin/env python3
"""
Nature Machine Intelligence — Main Figure 5 (v25: High-Density Multi-Model Comparisons + Bold Lines + Enlarged Typography).
Direct upgrades from v24:
  1. Pure scientific panel titles with ZERO model/series counts.
  2. Dramatically enlarged typography (+20-35% across titles, axes, ticks, legends, direct labels, and bubbles)
     and much bolder line weights (lw=2.4-4.6, axes lw=2.0, markers ms=7-10).
  3. Maximized real comparison density in EVERY panel (especially c, d, e, f, g, h):
     - a, b: All 12 individual real models with larger markers, bolder arrows, and crisp labels.
     - c: 7-stage Red-Queen trajectory (G0, G5, G10, G20, G35, G50, HO) x 5 curves + 2 static baselines (Seed Gen-0, Unverified).
     - d: All 12 real models on a square-root y-scale so every baseline fans out cleanly instead of crowding the floor.
     - e: 9 unbiased Pass@1..8 curves (Overall, 1e- Radical, Asym. R/S, Biocatalysis) + 5 individual frontier API baselines on sqrt y-scale.
     - f: 10 real model centroids + 8-model top/right marginal boxplots + bold 2D KDE contours.
     - g: All 12 real models x 6 orthogonal fatal failure modes (Invalid, Mass, Stereo, Regio, 1e- Fail, Asym Fail = 72 bold bubbles).
     - h: All 12 real model reward survival curves (CCDF) with thick lines + bold closed-loop multi-step search inset.
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.scale import FuncScale
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, GraphDescriptors
from scipy.stats import gaussian_kde, mannwhitneyu

RDLogger.DisableLog("rdApp.*")

TEAL_DARK   = "#145A6C"
TEAL_MID    = "#2E7D90"
TEAL_SOFT   = "#D8EAF0"
INDIGO      = "#3F5AA0"
INDIGO_SOFT = "#DCE3F2"
BRONZE      = "#9A6222"
BRONZE_SOFT = "#EFE2CF"
PLUM        = "#734F82"
ROSE        = "#BC484C"
ROSE_MID    = "#D46E72"
ROSE_SOFT   = "#F6DFE0"
SLATE       = "#334155"
MUTED_SLATE = "#64748B"
LIGHT_SLATE = "#CBD5E1"
INK         = "#0F172A"
WHITE       = "#FFFFFF"

ROOT    = Path("/aaa/fionafyang/buddy1/whaleywang/MechET")
D_4G    = ROOT / "outputs/eval/stage2i_v5_final_4domain_eval_20261217"
D_LLM      = ROOT / "outputs/eval/frontier_llms_heldout1228_20261217"
D_LLM_FAIR = ROOT / "outputs/eval/frontier_llms_heldout1228_v2_fair_20261218"
D_PASSK    = ROOT / "outputs/eval/fig5_passk_and_retrochimera_20261217"
D_MSTEP    = ROOT / "outputs/eval/fig5_multistep_closedloop_v2_fixed_20261218"
D_RQ       = ROOT / "outputs/agent/redqueen_multidomain_ast_sprint_50gen_20261216"
CACHE_V3   = ROOT / "outputs/diagnostics/nmi_fig5_v3_20261217/ood_tanimoto_cache.json"

OUT_DIR = ROOT / "outputs/diagnostics/nmi_fig5_v30_20261218"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_PREVIEW = Path(
    "/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig5_nmi_frontier_coevolution_v30_preview.png"
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": INK,
    "axes.linewidth": 2.0,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "figure.facecolor": WHITE,
    "axes.facecolor": WHITE,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

FS_LETTER = 34.0
FS_TITLE  = 21.2
FS_AXIS   = 18.0
FS_TICK   = 15.2


def _clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=FS_TICK, width=2.2, length=6.0)


def _header(ax, letter: str, title: str, x_off: float = -0.14, y_off: float = 1.075):
    ax.text(x_off, y_off, letter, transform=ax.transAxes,
            fontsize=FS_LETTER, fontweight="bold", color=INK, va="bottom", ha="left")
    ax.text(x_off + 0.095, y_off + 0.008, title, transform=ax.transAxes,
            fontsize=FS_TITLE, fontweight="bold", color=INK, va="bottom", ha="left")


def _load_jsonl(path: Path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def wilson_ci(k: int, n: int, z: float = 1.96):
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return 100.0 * p, 100.0 * max(0.0, center - half), 100.0 * min(1.0, center + half)


def _smiles_mass(smi_str: str):
    parts = [s.strip() for s in str(smi_str).split(".") if s.strip()]
    if not parts:
        return None
    tot = 0.0
    for s in parts:
        m = Chem.MolFromSmiles(s)
        if m is None:
            return None
        tot += Descriptors.ExactMolWt(m)
    return tot


def classify_error_modes_6d(rows, target_smi_map, is_rc: bool = False):
    n = max(1, len(rows))
    c_inv = c_mass = c_ste = c_reg = 0
    n_1e = f_1e = n_as = f_as = 0
    for r in rows:
        dom = r.get("domain", "")
        solved = bool(r.get("top1_solved") if is_rc else r.get("solved"))
        topo = bool(r.get("top1_topo") if is_rc else r.get("topo_exact"))
        if dom == "elementary_1e_2e":
            n_1e += 1
            if not solved:
                f_1e += 1
        elif dom == "asymmetric_catalysis":
            n_as += 1
            if not solved:
                f_as += 1

        if solved:
            continue
        if topo:
            c_ste += 1
            continue
        precs = (r.get("top1_precs") or []) if is_rc else [s.strip() for s in str(r.get("pred") or "").split(".") if s.strip()]
        if not precs:
            c_inv += 1
            continue
        mols = [Chem.MolFromSmiles(s) for s in precs]
        if any(m is None for m in mols):
            c_inv += 1
            continue
        t_smi = str(r.get("target") or target_smi_map.get(str(r.get("task_id")), "")).strip()
        tm = Chem.MolFromSmiles(t_smi) if t_smi else None
        if tm is not None:
            mr = sum(Descriptors.MolWt(m) for m in mols) / max(1.0, Descriptors.MolWt(tm))
            if not (0.70 <= mr <= 1.45):
                c_mass += 1
                continue
        c_reg += 1
    return {
        "Invalid":   100.0 * c_inv / n,
        "Mass":      100.0 * c_mass / n,
        "Stereo":    100.0 * c_ste / n,
        "Regio":     100.0 * c_reg / n,
        "1e- Fail":  100.0 * f_1e / max(1, n_1e),
        "Asym Fail": 100.0 * f_as / max(1, n_as),
    }


def domain_exact_stats(rows, is_rc: bool = False):
    out = {}
    for dom in ["elementary_1e_2e", "asymmetric_catalysis", "biocatalysis_and_hard"]:
        sub = [r for r in rows if r.get("domain") == dom]
        ok = sum(1 for r in sub if (r.get("top1_solved") if is_rc else r.get("solved")))
        out[dom] = 100.0 * ok / max(1, len(sub))
    ok_all = sum(1 for r in rows if (r.get("top1_solved") if is_rc else r.get("solved")))
    out["overall"] = 100.0 * ok_all / max(1, len(rows))
    return out


def _style_bp(bp, fcs, ecs, med_c=WHITE, lw=1.6):
    for patch, fc, ec in zip(bp["boxes"], fcs, ecs):
        patch.set_facecolor(fc)
        patch.set_edgecolor(ec)
        patch.set_linewidth(lw)
    for w in bp["whiskers"]:
        w.set_color(SLATE)
        w.set_linewidth(lw)
    for c in bp["caps"]:
        c.set_color(SLATE)
        c.set_linewidth(lw)
    for m in bp["medians"]:
        m.set_color(med_c)
        m.set_linewidth(lw + 0.6)


def _sqrt_fwd(y):
    y = np.asarray(y, dtype=float)
    return np.sign(y) * np.sqrt(np.abs(y))


def _sqrt_inv(y):
    y = np.asarray(y, dtype=float)
    return np.sign(y) * (y ** 2)


def main():
    p_coev   = _load_jsonl(D_4G / "preds_stage2i_v5_r64.jsonl")
    p_sft    = _load_jsonl(D_4G / "preds_frontier_sft_best.jsonl")
    p_2e     = _load_jsonl(D_4G / "preds_stage2h_v8_r72.jsonl")
    p_doubao = _load_jsonl(D_LLM / "preds_doubao-seed-2-0-lite-260428.jsonl")
    p_glm    = _load_jsonl(D_LLM / "preds_glm-5.4-external.jsonl")
    p_mm4    = _load_jsonl(D_LLM_FAIR / "preds_minimax-m4-external.jsonl")
    p_ds41   = _load_jsonl(D_LLM_FAIR / "preds_deepseek-v4.1-flash-official.jsonl")
    p_q397   = _load_jsonl(D_LLM / "preds_qwen3.5-397b-a17b.jsonl")
    p_kimi   = _load_jsonl(D_LLM_FAIR / "preds_kimi-k3.1-pro-external.jsonl")
    p_q235   = _load_jsonl(D_LLM / "preds_qwen3-235b-a22b-2507-fp8.jsonl")
    p_q35    = _load_jsonl(D_LLM / "preds_qwen4-35b-a3b.jsonl")
    p_rc     = _load_jsonl(D_PASSK / "retrochimera_heldout1228.jsonl")

    passk_sum = json.load(open(D_PASSK / "passk_and_retrochimera_summary.json"))
    mstep_sum = json.load(open(D_MSTEP / "multistep_closedloop_summary.json"))
    rq_gens   = _load_jsonl(D_RQ / "generations.jsonl")
    rq_ablat  = json.load(open(D_RQ / "causal_ablation_heldout.json"))
    ood_raw   = json.load(open(CACHE_V3))
    ood_map   = {str(r["task_id"]): float(r["max_tan"]) for r in ood_raw}

    target_smi_map, ha_map, bz_map = {}, {}, {}
    for r in p_coev:
        tid = str(r["task_id"])
        target_smi_map[tid] = str(r.get("target") or "")
        m = Chem.MolFromSmiles(r["target"])
        if m is not None:
            ha_map[tid] = float(m.GetNumHeavyAtoms())
            bz_map[tid] = float(max(1.0, GraphDescriptors.BertzCT(m)))

    # =========================================================================
    # CANVAS: 17.6 x 19.4 in (Generous room for bold lines & large typography!)
    # =========================================================================
    fig = plt.figure(figsize=(17.6, 19.4), dpi=300, facecolor=WHITE)

    # =========================================================================
    # ROW 1: Shifted asymmetric 2-panel hero (a: 48.5% | b: 39.5%)
    # =========================================================================
    x0, y0, w, h = 0.056, 0.712, 0.464, 0.244
    mw, mh, gap = w * 0.115, h * 0.135, 0.008
    ax_a     = fig.add_axes([x0, y0, w - mw - gap, h - mh - gap])
    ax_a_top = fig.add_axes([x0, y0 + h - mh, w - mw - gap, mh])
    ax_a_rt  = fig.add_axes([x0 + w - mw, y0, mw, h - mh - gap])

    vx_g = np.linspace(0, 105, 160)
    ax_a.fill_between(vx_g, 0, np.minimum(72, 0.10 * vx_g), color=ROSE_SOFT, alpha=0.58, zorder=0)
    ax_a.fill_between(vx_g, np.minimum(72, 0.10 * vx_g), np.minimum(72, 0.30 * vx_g), color="#F1F5F9", alpha=0.72, zorder=0)
    ax_a.fill_between(vx_g, np.minimum(72, 0.30 * vx_g), np.minimum(72, 0.60 * vx_g), color=TEAL_SOFT, alpha=0.45, zorder=0)
    ax_a.fill_between(vx_g, np.minimum(72, 0.60 * vx_g), 72, color=TEAL_SOFT, alpha=0.78, zorder=0)
    for frac, lx, ly, rot in [(0.10, 31, 3.8, 5), (0.30, 56, 19.3, 15), (0.60, 38, 26.0, 27)]:
        ax_a.plot(vx_g, frac * vx_g, ls="--", color=SLATE, lw=1.7, alpha=0.72, zorder=1)
        ax_a.text(lx, ly, f"{int(frac*100)}% Conv.", fontsize=14.4, fontweight="bold", color=INK, rotation=rot, zorder=2)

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
        ("Co-Evolved (8B, 59.3%)", p_coev, TEAL_DARK, "D", 320, (-14, 9), "right", False),
        ("Pre-RL SFT (8B, 58.1%)", p_sft, INDIGO, "s", 200, (-14, -14), "right", False),
        ("RetroChimera (100%, 3.5%)", p_rc, BRONZE, "^", 245, (-8, 52), "right", True),
        ("Doubao-2.0 (27.4%)", p_doubao, SLATE, "o", 200, (-14, 4), "right", False),
        ("GLM-5.4 (14.4%)", p_glm, SLATE, "o", 160, (10, 12), "left", False),
        ("MiniMax-M4 (11.2%)", p_mm4, ROSE_MID, "o", 125, (-8, 18), "right", False),
        ("DS-V4.1 (9.8%)", p_ds41, PLUM, "P", 125, (8, -2), "left", False),
        ("Kimi-K3.1 (9.1%)", p_kimi, ROSE_MID, "v", 120, (-10, -14), "right", False),
        ("Qwen3.5-397B", p_q397, ROSE_MID, "s", 145, (-12, 16), "right", False),
        ("Qwen3-235B", p_q235, ROSE_MID, "s", 120, (10, -10), "left", False),
        ("Qwen4-35B", p_q35, MUTED_SLATE, "d", 115, (-12, 4), "right", False),
        ("8B Base (0%)", p_2e, ROSE, "X", 150, (-11, -13), "right", False),
    ]
    all_v, all_e = [], []
    for nm, rows, col, mk, sz, (dx, dy), ha, is_rc in wall_models:
        vx, ey = _valid_exact(rows, is_rc=is_rc)
        all_v.append(vx); all_e.append(ey)
        ax_a.scatter([vx], [ey], s=sz, c=[col], marker=mk, edgecolors=INK if col in (TEAL_DARK, BRONZE) else WHITE, lw=1.8, zorder=5)
        ap = dict(arrowstyle="-", color=col, lw=1.8) if is_rc else None
        ax_a.annotate(nm, xy=(vx, ey), xytext=(dx, dy), textcoords="offset points",
                      fontsize=13.6 if sz < 145 else 14.8, fontweight="bold",
                      color=TEAL_DARK if col == TEAL_DARK else INK,
                      ha=ha, va="center", arrowprops=ap, zorder=6)

    ax_a.annotate("", xy=(97.7, 57.6), xytext=(98.5, 6.6),
                  arrowprops=dict(arrowstyle="->", color=TEAL_DARK, lw=3.6, ls="-", connectionstyle="arc3,rad=0.12"), zorder=4)
    ax_a.text(90.5, 42.0, "16.9× vs Specialist\n+55.8 pp vs 397B MoE", ha="right", va="center",
              fontsize=14.6, fontweight="bold", color=TEAL_DARK,
              bbox=dict(boxstyle="round,pad=0.26", facecolor=WHITE, edgecolor=TEAL_MID, lw=1.8, alpha=0.96), zorder=7)

    ax_a.set_xlim(-4, 105); ax_a.set_ylim(-6, 71)
    ax_a.set_xlabel("RDKit Chemical Syntax Validity (%, n = 1,228)", fontsize=FS_AXIS, fontweight="bold")
    ax_a.set_ylabel("Exact Mechanistic Solve (%)", fontsize=FS_AXIS, fontweight="bold")
    ax_a.grid(True, ls="--", color=LIGHT_SLATE, lw=1.0, alpha=0.70)
    _clean(ax_a)

    bp_at = ax_a_top.boxplot([all_v[2:]], positions=[0.45], widths=0.48, vert=False, patch_artist=True, showfliers=False)
    _style_bp(bp_at, [ROSE_SOFT], [ROSE], med_c=ROSE, lw=1.7)
    ax_a_top.scatter(all_v[2:], np.full(len(all_v[2:]), 0.45), s=32, c=ROSE, alpha=0.82, zorder=4)
    ax_a_top.scatter([all_v[0]], [0.45], s=96, c=TEAL_DARK, marker="D", edgecolor=INK, lw=1.4, zorder=6)
    ax_a_top.set_xlim(-4, 105); ax_a_top.set_ylim(0, 1); ax_a_top.axis("off")

    bp_ar = ax_a_rt.boxplot([all_e[2:]], positions=[0.45], widths=0.48, vert=True, patch_artist=True, showfliers=False)
    _style_bp(bp_ar, [ROSE_SOFT], [ROSE], med_c=ROSE, lw=1.7)
    ax_a_rt.scatter(np.full(len(all_e[2:]), 0.45), all_e[2:], s=32, c=ROSE, alpha=0.82, zorder=4)
    ax_a_rt.scatter([0.45], [all_e[0]], s=96, c=TEAL_DARK, marker="D", edgecolor=INK, lw=1.4, zorder=6)
    ax_a_rt.set_ylim(-6, 71); ax_a_rt.set_xlim(0, 1); ax_a_rt.axis("off")
    _header(ax_a_top, "a", "Syntax–Reasoning Efficiency Frontier", x_off=-0.12, y_off=1.18)

    # ---- Panel b: Multi-Domain Mechanistic Frontier ----
    ax_b = fig.add_axes([0.602, 0.712, 0.382, 0.232])
    gx_b = np.linspace(-4, 96, 120); gy_b = np.linspace(-3, 48, 120)
    XB, YB = np.meshgrid(gx_b, gy_b)
    ZB = (665.0 * np.maximum(0, XB) + 427.0 * np.maximum(0, YB)) / 1228.0
    ax_b.contourf(XB, YB, ZB, levels=[0, 10, 25, 45, 70], colors=[ROSE_SOFT, "#F1F5F9", TEAL_SOFT, "#BFE0EA"], alpha=0.55, zorder=0)
    cs_b = ax_b.contour(XB, YB, ZB, levels=[10, 25, 45], colors=[SLATE], linewidths=1.5, linestyles="--", alpha=0.72, zorder=1)
    ax_b.clabel(cs_b, fmt={10: "10%", 25: "25%", 45: "45%"}, fontsize=13.5, inline=True, colors=INK)
    ax_b.axvline(0.0, color=BRONZE, lw=2.6, ls=":", alpha=0.82, zorder=1)
    ax_b.text(1.8, 46.5, r"$2\mathrm{e}^-$ Specialist Wall ($1\mathrm{e}^- = 0\%$)", fontsize=14.4, fontweight="bold", color=BRONZE, ha="left", va="top")

    dom_models = [
        ("Co-Evolved (8B)\n59.3% (p=0.024)", p_coev, TEAL_DARK, "D", (-16, 12), "right", False),
        ("Pre-RL SFT (58.1%)", p_sft, INDIGO, "s", (-8, -32), "right", False),
        ("Doubao-2.0 (27.4%)", p_doubao, SLATE, "o", (15, 4), "left", False),
        ("GLM-5.4 (14.4%)", p_glm, SLATE, "o", (16, 2), "left", False),
        ("RetroChimera\n(3.5%, 0% 1e⁻)", p_rc, BRONZE, "^", (16, 40), "left", True),
        ("MiniMax-M4 (11.2%)", p_mm4, ROSE_MID, "o", (14, 6), "left", False),
        ("DeepSeek-V4.1 / Kimi", p_ds41, PLUM, "P", (14, 0), "left", False),
        ("Qwen3.5-397B", p_q397, ROSE_MID, "s", (14, -10), "left", False),
        ("Q235 / Q35 / 8B Base", p_2e, ROSE, "X", (13, -12), "left", False),
    ]
    for extra_rows, ecol, emk in [(p_kimi, ROSE_MID, "v"), (p_q235, ROSE_MID, "d"), (p_q35, MUTED_SLATE, "p")]:
        st_e = domain_exact_stats(extra_rows)
        ax_b.scatter([st_e["elementary_1e_2e"]], [st_e["asymmetric_catalysis"]], s=95, c=[ecol], marker=emk, edgecolors=WHITE, lw=1.3, zorder=4)

    for nm, rows, col, mk, (dx, dy), ha, is_rc in dom_models:
        st = domain_exact_stats(rows, is_rc=is_rc)
        x1e, yas, ov = st["elementary_1e_2e"], st["asymmetric_catalysis"], st["overall"]
        ax_b.scatter([x1e], [yas], s=125.0 + 6.0 * ov, c=[col], marker=mk,
                     edgecolors=INK if col in (TEAL_DARK, BRONZE) else WHITE, lw=1.7, zorder=5)
        lbl_clean = nm.replace("1e⁻", r"$1\mathrm{e}^-$") if "1e⁻" in nm else nm
        ap = dict(arrowstyle="-", color=col, lw=1.6) if is_rc else None
        bb = dict(boxstyle="round,pad=0.14", facecolor=WHITE, edgecolor="none", alpha=0.88) if is_rc else None
        ax_b.annotate(lbl_clean, xy=(x1e, yas), xytext=(dx, dy), textcoords="offset points",
                      fontsize=14.2, fontweight="bold", color=TEAL_DARK if col == TEAL_DARK else INK,
                      ha=ha, va="center", arrowprops=ap, bbox=bb, zorder=6)

    st_co = domain_exact_stats(p_coev); st_rc = domain_exact_stats(p_rc, is_rc=True)
    ax_b.annotate("", xy=(st_co["elementary_1e_2e"] - 2.2, st_co["asymmetric_catalysis"] - 1.5),
                  xytext=(st_rc["elementary_1e_2e"] + 2.5, st_rc["asymmetric_catalysis"] + 1.5),
                  arrowprops=dict(arrowstyle="->", color=TEAL_DARK, lw=3.2, ls="-", connectionstyle="arc3,rad=-0.16"), zorder=4)
    ax_b.set_xlim(-4.5, 95); ax_b.set_ylim(-3.8, 49.0)
    ax_b.set_xlabel(r"$1\mathrm{e}^-$ Radical Exact Solve (%, n = 665)", fontsize=FS_AXIS, fontweight="bold")
    ax_b.set_ylabel("Asymmetric R/S Exact (%, n = 427)", fontsize=FS_AXIS, fontweight="bold")
    ax_b.grid(True, ls="--", color=LIGHT_SLATE, lw=1.0, alpha=0.65)
    _clean(ax_b)
    _header(ax_b, "b", "Multi-Domain Mechanistic Frontier", x_off=-0.14, y_off=1.08)

    # =========================================================================
    # ROW 2 (Shifted Seams! c=23.5% | d=31.0% | e=28.0%)
    # =========================================================================

    # ---- Panel c: Red-Queen Verifier Evolution (7 Stages x 5 Curves + 2 Static Baselines!) ----
    ax_c = fig.add_axes([0.056, 0.398, 0.222, 0.218])
    gmap = {int(g["gen"]): g for g in rq_gens}
    stage_gens = [5, 10, 20, 35, 50]
    xc_m = np.arange(len(stage_gens) + 2)
    def _rq_pts(dom_key=None, is_tr=False):
        if is_tr:
            return [0.6875] + [gmap[g]["train_auc"] for g in stage_gens] + [rq_ablat["heldout_evolved_gen50"]["f1"]]
        if dom_key is None:
            return [0.6983] + [gmap[g]["val_auc"] for g in stage_gens] + [rq_ablat["heldout_evolved_gen50"]["auc"]]
        ho0_d = rq_ablat["heldout_seed_gen0"]["by_domain"][dom_key]
        ho5_d = rq_ablat["heldout_evolved_gen50"]["by_domain"][dom_key]
        return [ho0_d] + [gmap[g]["val_by_domain"][dom_key] for g in stage_gens] + [ho5_d]

    ax_c.axvspan(5.55, 6.48, color=TEAL_SOFT, alpha=0.45, zorder=0)
    ax_c.axvline(5.55, color=SLATE, ls="--", lw=1.6, alpha=0.72, zorder=1)
    # Static rule baselines
    ax_c.axhline(0.6845, color=ROSE, ls="--", lw=2.3, alpha=0.82, zorder=2)
    ax_c.text(0.08, 0.662, "Static Seed (0.684)", fontsize=13.2, fontweight="bold", color=INK, ha="left", va="top")
    ax_c.axhline(0.500, color=MUTED_SLATE, ls=":", lw=2.2, alpha=0.75, zorder=1)
    ax_c.text(0.08, 0.514, "Unverified (0.500)", fontsize=12.4, fontweight="bold", color=INK, ha="left", va="bottom")

    rq_series = [
        ("Biocatalysis", _rq_pts("biocatalysis_and_hard"), BRONZE, "--", "^", 2.9),
        (r"$1\mathrm{e}^-$ Radical", _rq_pts("elementary_1e_2e"), INDIGO, "-.", "o", 3.1),
        ("Overall AUC", _rq_pts(None), TEAL_DARK, "-", "D", 4.2),
        ("Train / HO F1", _rq_pts(None, is_tr=True), PLUM, ":", "s", 2.9),
        ("Chiral R/S", _rq_pts("asymmetric_catalysis"), SLATE, "--", "v", 2.9),
    ]
    for lbl, ys, col, ls, mk, lw in rq_series:
        ax_c.plot(xc_m, ys, ls=ls, color=col, lw=lw, marker=mk, ms=7.2, mec=WHITE, mew=1.1, label=lbl, zorder=4)
        dy_c = 0.018 if lbl == "Biocatalysis" else (-0.022 if lbl.startswith("$1") else 0.0)
        ax_c.text(6.18, ys[-1] + dy_c, f"{ys[-1]:.3f}", va="center", ha="left", fontsize=13.8, fontweight="bold", color=TEAL_DARK if col == TEAL_DARK else INK)

    ax_c.set_xticks(xc_m); ax_c.set_xticklabels(["G0", "G5", "G10", "G20", "G35", "G50", "HO"], fontsize=13.6, fontweight="bold")
    ax_c.set_xlim(-0.30, 7.62); ax_c.set_ylim(0.47, 1.075)
    ax_c.set_xlabel("Red-Queen Stage (50 Gens)", fontsize=FS_AXIS - 1.2, fontweight="bold")
    ax_c.set_ylabel("Verifier ROC-AUC / F1", fontsize=FS_AXIS - 0.6, fontweight="bold")
    ax_c.grid(True, ls="--", color=LIGHT_SLATE, lw=0.95, alpha=0.68)
    ax_c.legend(loc="lower right", bbox_to_anchor=(0.99, 0.01), fontsize=12.6, frameon=True, facecolor=WHITE, edgecolor=LIGHT_SLATE, framealpha=0.96, handlelength=1.4, labelspacing=0.18)
    _clean(ax_c)
    _header(ax_c, "c", "Red-Queen Verifier Evolution", x_off=-0.24, y_off=1.085)

    # ---- Panel d: OOD Scaffold Generalization (ALL 12 REAL MODELS on Sqrt Y-Scale!) ----
    ax_d = fig.add_axes([0.354, 0.398, 0.286, 0.218])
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

    ood_specs = [
        ("Co-Evol.",  p_coev,   False, TEAL_DARK,   "-",  "D", 4.6, 9.4, 8),
        ("SFT",       p_sft,    False, INDIGO,      "--", "s", 3.2, 7.6, 7),
        ("Doubao",    p_doubao, False, SLATE,       "-.", "o", 3.4, 8.0, 6),
        ("GLM-5.4",   p_glm,    False, PLUM,        "-",  "^", 3.1, 7.6, 5),
        ("MM4",       p_mm4,    False, BRONZE,      "--", "v", 2.7, 7.2, 4),
        ("DS-V4.1",   p_ds41,   False, "#0D9488",   ":",  "P", 2.7, 7.2, 4),
        ("RC",        p_rc,     True,  "#B45309",   "-.", "^", 2.8, 7.4, 4),
        ("Q3.5-397",  p_q397,   False, ROSE,        ":",  "s", 2.6, 6.8, 3),
        ("Kimi",      p_kimi,   False, ROSE_MID,    "--", "d", 2.4, 6.6, 3),
        ("Q3-235",    p_q235,   False, MUTED_SLATE, ":",  "o", 2.4, 6.4, 3),
        ("Q4-35",     p_q35,    False, "#94A3B8",   "-.", "p", 2.3, 6.4, 3),
        ("8B Base",   p_2e,     False, "#991B1B",   ":",  "X", 2.3, 6.6, 3),
    ]
    p_co, lo_co, hi_co, ns_d = _ood_ci(p_coev)
    p_sf, _, _, _            = _ood_ci(p_sft)
    p_db, _, _, _            = _ood_ci(p_doubao)

    ax_d.set_yscale(FuncScale(ax_d, (_sqrt_fwd, _sqrt_inv)))
    ax_d.axvspan(-0.36, 1.48, color=TEAL_SOFT, alpha=0.30, zorder=0)
    ax_d.fill_between(xd, p_db, p_co, where=(p_co >= p_db), color=TEAL_SOFT, alpha=0.45, interpolate=True, zorder=1)
    ax_d.fill_between(xd, lo_co, hi_co, color=TEAL_MID, alpha=0.22, zorder=2)

    for nm, rows, is_rc, col, ls, mk, lw, ms, zo in ood_specs:
        ps, _, _, _ = _ood_ci(rows, is_rc=is_rc)
        ax_d.plot(xd, ps, ls=ls, color=col, lw=lw, marker=mk, ms=ms, mec=WHITE, mew=1.0, label=nm, zorder=zo)

    ax_d.annotate(f"Novel OOD\n+{p_co[1]-p_sf[1]:.1f}pp vs SFT", xy=(1.0, p_co[1]), xytext=(0.14, 76),
                  fontsize=13.4, fontweight="bold", color=TEAL_DARK, ha="center",
                  bbox=dict(boxstyle="round,pad=0.22", facecolor=WHITE, edgecolor=TEAL_MID, lw=1.6),
                  arrowprops=dict(arrowstyle="->", color=TEAL_DARK, lw=2.4), zorder=9)

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([f"{lbl}\n(n={n})" for (lbl, _, _), n in zip(bins_d, ns_d)], fontsize=12.6, fontweight="bold")
    ax_d.set_yticks([0, 2, 5, 10, 20, 40, 60, 80])
    ax_d.set_yticklabels(["0", "2", "5", "10", "20", "40", "60", "80"])
    ax_d.set_xlim(-0.36, 3.36); ax_d.set_ylim(-0.2, 145)
    ax_d.set_xlabel("Nearest-Neighbor ECFP4 Tanimoto", fontsize=FS_AXIS - 1.2, fontweight="bold")
    ax_d.set_ylabel("Exact Solve (%) [Sqrt]", fontsize=FS_AXIS - 1.0, fontweight="bold")
    ax_d.grid(True, ls="--", color=LIGHT_SLATE, lw=0.95, alpha=0.68)
    ax_d.legend(loc="upper right", ncol=2, fontsize=11.6, frameon=True, facecolor=WHITE, edgecolor=LIGHT_SLATE, framealpha=0.96, handlelength=1.2, columnspacing=0.32, labelspacing=0.12)
    _clean(ax_d)
    _header(ax_d, "d", "OOD Scaffold Generalization", x_off=-0.18, y_off=1.085)

    # ---- Panel e: Test-Time Compute Scaling (9 Pass@K Curves + 5 Individual API Baselines on Sqrt Scale!) ----
    ax_e = fig.add_axes([0.714, 0.398, 0.270, 0.218])
    ks = [1, 2, 4, 8]
    xe = np.arange(len(ks))

    def _pk(arm_k, dom=None):
        src = passk_sum[arm_k]["overall"] if dom is None else passk_sum[arm_k]["by_domain"][dom]
        return [float(src[f"pass@{k}_pct"]) for k in ks]

    y_co_1e  = _pk("co_evolved_8b_r64", "elementary_1e_2e")
    y_co     = _pk("co_evolved_8b_r64")
    y_sft    = _pk("pre_rl_sft_8b")
    y_co_as  = _pk("co_evolved_8b_r64", "asymmetric_catalysis")
    y_rc_as  = _pk("retrochimera_specialist", "asymmetric_catalysis")
    y_rc     = _pk("retrochimera_specialist")
    y_co_bio = _pk("co_evolved_8b_r64", "biocatalysis_and_hard")
    y_rc_bio = _pk("retrochimera_specialist", "biocatalysis_and_hard")
    y_rc_1e  = _pk("retrochimera_specialist", "elementary_1e_2e")

    ax_e.set_yscale(FuncScale(ax_e, (_sqrt_fwd, _sqrt_inv)))
    ax_e.fill_between(xe, y_rc, y_co, color=TEAL_SOFT, alpha=0.25, zorder=0)

    api_refs = [
        ("Doubao-2.0 (27.4%)", 27.44, SLATE, 0.02, "left", 1.8),
        ("GLM-5.4 (14.4%)",    14.41, PLUM,  0.02, "left", 1.3),
        ("MM4/DS/Kimi (9.1–11.2%)", 10.04, ROSE_MID, 0.02, "left", 0.9),
        ("Q3.5-397B (3.5%)", 3.50, MUTED_SLATE, 2.98, "right", -0.8),
    ]
    for l_nm, l_val, l_col, lx, lha, dy_t in api_refs:
        ax_e.axhline(l_val, color=l_col, ls=":", lw=2.0, alpha=0.82, zorder=1)
        ax_e.text(lx, l_val + dy_t, l_nm, fontsize=12.6, fontweight="bold", color=INK, ha=lha, va="bottom" if dy_t > 0 else "top",
                  bbox=dict(boxstyle="round,pad=0.06", facecolor=WHITE, edgecolor="none", alpha=0.88), zorder=7)

    ax_e.plot(xe, y_co_1e,  "--o", color=TEAL_MID,  lw=3.2, ms=7.6, mec=WHITE, mew=1.0, label=r"Co-Evol. ($1\mathrm{e}^-$)", zorder=5)
    ax_e.plot(xe, y_co,     "-D",  color=TEAL_DARK, lw=4.2, ms=8.8, mec=WHITE, mew=1.1, label="Co-Evol. (All)", zorder=6)
    ax_e.plot(xe, y_sft,    "-.s", color=INDIGO,    lw=2.8, ms=6.6, mec=WHITE, mew=0.9, label="Pre-RL SFT", zorder=5)
    ax_e.plot(xe, y_co_as,  "-P",  color="#0F766E", lw=2.9, ms=7.2, mec=WHITE, mew=0.9, label="Co-Evol. (Asym.)", zorder=5)
    ax_e.plot(xe, y_rc_as,  "--^", color="#B45309", lw=2.8, ms=7.0, mec=WHITE, mew=0.9, label="RC (Asym.)", zorder=4)
    ax_e.plot(xe, y_rc,     "-^",  color=BRONZE,    lw=3.2, ms=7.8, mec=WHITE, mew=1.0, label="RetroChimera", zorder=5)
    ax_e.plot(xe, y_co_bio, ":v",  color="#2563EB", lw=2.4, ms=6.6, mec=WHITE, mew=0.9, label="Co-Evol. (Bio.)", zorder=4)
    ax_e.plot(xe, y_rc_bio, ":d",  color="#92400E", lw=2.1, ms=6.0, mec=WHITE, mew=0.8, label="RC (Bio.)", zorder=3)
    ax_e.plot(xe, y_rc_1e,  ":X",  color=ROSE,      lw=2.5, ms=7.0, mec=WHITE, mew=0.9, label=r"RC ($1\mathrm{e}^-$=0%)", zorder=4)

    end_lbls = [
        (y_co_1e[-1],  TEAL_MID,  0.0),
        (y_co[-1],     TEAL_DARK, 3.6),
        (y_sft[-1],    INDIGO,   -4.2),
        (y_co_as[-1],  "#0F766E", 0.0),
        (y_rc_as[-1],  "#B45309", 0.0),
        (y_rc[-1],     BRONZE,    0.6),
        (y_co_bio[-1], "#2563EB", 0.0),
        (y_rc_bio[-1], "#92400E", -0.2),
        (y_rc_1e[-1],  ROSE,      0.0),
    ]
    for yv, col, dy in end_lbls:
        txt_col = TEAL_DARK if col in (TEAL_DARK, TEAL_MID) else (ROSE if col == ROSE else INK)
        ax_e.text(3.10, max(0.0, yv + dy), f"{yv:.1f}%", va="center", ha="left", fontsize=13.4, fontweight="bold", color=txt_col)

    ax_e.set_xticks(xe); ax_e.set_xticklabels([f"Pass@{k}" for k in ks], fontsize=13.8, fontweight="bold")
    ax_e.set_yticks([0, 2, 5, 10, 20, 40, 60, 90])
    ax_e.set_yticklabels(["0", "2", "5", "10", "20", "40", "60", "90"])
    ax_e.set_xlim(-0.18, 4.10); ax_e.set_ylim(-0.2, 138)
    ax_e.set_xlabel("Test-Time Budget (Pass@K)", fontsize=FS_AXIS - 1.0, fontweight="bold")
    ax_e.set_ylabel("Exact Solve (%) [Sqrt]", fontsize=FS_AXIS - 1.0, fontweight="bold")
    ax_e.grid(True, ls="--", color=LIGHT_SLATE, lw=0.95, alpha=0.65)
    ax_e.legend(loc="upper left", bbox_to_anchor=(0.01, 0.995), ncol=2, fontsize=11.2, frameon=True, facecolor=WHITE, edgecolor=LIGHT_SLATE, framealpha=0.96, columnspacing=0.28, handlelength=1.1, labelspacing=0.12)
    _clean(ax_e)
    _header(ax_e, "e", "Test-Time Compute Scaling", x_off=-0.18, y_off=1.085)

    # =========================================================================
    # ROW 3 (Shifted Seams! f=32.5% | g=25.5% | h=26.5%)
    # =========================================================================

    # ---- Panel f: Chemical-Space Complexity Manifold (10 Model Centroids + 8-Model Marginals!) ----
    xf, yf, wf, hf = 0.056, 0.048, 0.294, 0.236
    mmw, mmh, mgap = wf * 0.19, hf * 0.21, 0.006
    ax_f     = fig.add_axes([xf, yf, wf - mmw - mgap, hf - mmh - mgap])
    ax_f_top = fig.add_axes([xf, yf + hf - mmh, wf - mmw - mgap, mmh])
    ax_f_rt  = fig.add_axes([xf + wf - mmw, yf, mmw, hf - mmh - mgap])

    def _solved_log(rows, is_rc=False):
        tids = [str(r["task_id"]) for r in rows if (r.get("top1_solved") if is_rc else r.get("solved")) and str(r["task_id"]) in ha_map]
        return np.log10([ha_map[t] for t in tids]), np.log10([bz_map[t] for t in tids])

    lha_p,  lbz_p  = _solved_log(p_coev)
    lha_sf, lbz_sf = _solved_log(p_sft)
    lha_db, lbz_db = _solved_log(p_doubao)
    lha_gl, lbz_gl = _solved_log(p_glm)
    lha_mm, lbz_mm = _solved_log(p_mm4)
    lha_ds, lbz_ds = _solved_log(p_ds41)
    lha_rc, lbz_rc = _solved_log(p_rc, is_rc=True)
    lha_q3, lbz_q3 = _solved_log(p_q397)
    lha_km, lbz_km = _solved_log(p_kimi)
    lha_q2, lbz_q2 = _solved_log(p_q235)

    f_tids = [str(r["task_id"]) for r in p_coev if not r["solved"] and str(r["task_id"]) in ha_map]
    lha_f = np.log10([ha_map[t] for t in f_tids])
    lbz_f = np.log10([bz_map[t] for t in f_tids])
    bz_p_raw = [bz_map[str(r["task_id"])] for r in p_coev if r["solved"] and str(r["task_id"]) in bz_map]
    bz_f_raw = [bz_map[t] for t in f_tids]

    ax_f.scatter(lha_f, lbz_f, s=16, c=ROSE_MID, alpha=0.26, edgecolors="none", zorder=1)
    ax_f.scatter(lha_p, lbz_p, s=16, c=TEAL_MID, alpha=0.22, edgecolors="none", zorder=1)

    gx_f, gy_f = np.mgrid[0.60:1.92:100j, 1.45:3.60:100j]
    gp = np.vstack([gx_f.ravel(), gy_f.ravel()])
    kde_p = gaussian_kde(np.vstack([lha_p, lbz_p]))(gp).reshape(gx_f.shape)
    kde_f = gaussian_kde(np.vstack([lha_f, lbz_f]))(gp).reshape(gx_f.shape)
    ax_f.contour(gx_f, gy_f, kde_f, levels=np.percentile(kde_f[kde_f > 0], [55, 76, 90]), colors=[ROSE], linewidths=[2.0, 2.5, 3.0], linestyles="--", zorder=3)
    ax_f.contour(gx_f, gy_f, kde_p, levels=np.percentile(kde_p[kde_p > 0], [55, 76, 90]), colors=[TEAL_DARK], linewidths=[2.0, 2.5, 3.0], linestyles="-", zorder=4)

    centroids_f = [
        ("Co-Evol.",    lha_p,  lbz_p,  TEAL_DARK,   "D", 140),
        ("Pre-RL SFT",  lha_sf, lbz_sf, INDIGO,      "s", 110),
        ("Doubao-2.0",  lha_db, lbz_db, SLATE,       "o", 120),
        ("GLM-5.4",     lha_gl, lbz_gl, PLUM,        "^", 115),
        ("MiniMax-M4",  lha_mm, lbz_mm, BRONZE,      "v", 110),
        ("DS-V4.1",     lha_ds, lbz_ds, "#0D9488",   "P", 110),
        ("RetroChim.",  lha_rc, lbz_rc, "#B45309",   "^", 115),
        ("Qwen3.5",     lha_q3, lbz_q3, ROSE_MID,    "s", 105),
        ("Kimi-K3.1",   lha_km, lbz_km, MUTED_SLATE, "d", 100),
        ("Unsolved",    lha_f,  lbz_f,  ROSE,        "X", 145),
    ]
    for nm, xarr, yarr, col, mk, sz in centroids_f:
        ax_f.scatter([np.median(xarr)], [np.median(yarr)], s=sz, c=[col], marker=mk, edgecolors=WHITE, lw=1.4, label=nm, zorder=7)

    pval_bz = float(mannwhitneyu(bz_p_raw, bz_f_raw).pvalue)
    ax_f.text(0.97, 0.05, f"ΔBertz +{np.median(bz_f_raw)-np.median(bz_p_raw):.0f}\nMW p={pval_bz:.1e}",
              transform=ax_f.transAxes, ha="right", va="bottom", fontsize=14.4, fontweight="bold", color=INK,
              bbox=dict(boxstyle="round,pad=0.22", facecolor=WHITE, edgecolor=LIGHT_SLATE, lw=1.4, alpha=0.96), zorder=8)

    ax_f.set_xlim(0.60, 1.92); ax_f.set_ylim(1.45, 3.60)
    ax_f.set_xticks([math.log10(5), math.log10(10), math.log10(20), math.log10(40), math.log10(80)])
    ax_f.set_xticklabels(["5", "10", "20", "40", "80"])
    ax_f.set_yticks([math.log10(50), math.log10(200), math.log10(600), math.log10(2000)])
    ax_f.set_yticklabels(["50", "200", "600", "2k"])
    ax_f.set_xlabel("Heavy Atoms (Log, n = 1,228)", fontsize=FS_AXIS - 1.0, fontweight="bold")
    ax_f.set_ylabel("BertzCT (Log)", fontsize=FS_AXIS - 0.6, fontweight="bold")
    ax_f.grid(True, ls="--", color=LIGHT_SLATE, lw=0.95, alpha=0.68)
    ax_f.legend(loc="upper left", ncol=2, fontsize=11.4, frameon=True, facecolor=WHITE, edgecolor=LIGHT_SLATE, framealpha=0.96, handletextpad=0.18, columnspacing=0.28, labelspacing=0.12)
    _clean(ax_f)

    marg_x = [lha_p, lha_sf, lha_db, lha_gl, lha_mm, lha_rc, lha_q3, lha_f]
    marg_y = [lbz_p, lbz_sf, lbz_db, lbz_gl, lbz_mm, lbz_rc, lbz_q3, lbz_f]
    marg_fc = [TEAL_MID, INDIGO, SLATE, PLUM, BRONZE, "#B45309", ROSE_MID, ROSE]
    marg_ec = [TEAL_DARK, INDIGO, SLATE, PLUM, BRONZE, "#B45309", ROSE_MID, ROSE]
    pos_m = np.linspace(0.09, 0.91, len(marg_x))

    bp_ft = ax_f_top.boxplot(marg_x, positions=pos_m, widths=0.088, vert=False, patch_artist=True, showfliers=False)
    _style_bp(bp_ft, marg_fc, marg_ec, med_c=WHITE, lw=1.15)
    ax_f_top.set_xlim(0.60, 1.92); ax_f_top.set_ylim(0.0, 1.0); ax_f_top.axis("off")

    bp_fr = ax_f_rt.boxplot(marg_y, positions=pos_m, widths=0.088, vert=True, patch_artist=True, showfliers=False)
    _style_bp(bp_fr, marg_fc, marg_ec, med_c=WHITE, lw=1.15)
    ax_f_rt.set_ylim(1.45, 3.60); ax_f_rt.set_xlim(0.0, 1.0); ax_f_rt.axis("off")
    _header(ax_f_top, "f", "Chemical-Space Complexity Manifold", x_off=-0.18, y_off=1.14)

    # ---- Panel g: Fatal Synthesis Failure Modes (ALL 12 Models x 6 Failure Modes = 72 Bold Bubbles!) ----
    ax_g = fig.add_axes([0.462, 0.048, 0.228, 0.236])
    dec_models = [
        ("Co-Evolved",    classify_error_modes_6d(p_coev, target_smi_map, False)),
        ("Pre-RL SFT",    classify_error_modes_6d(p_sft, target_smi_map, False)),
        ("Doubao-2.0",    classify_error_modes_6d(p_doubao, target_smi_map, False)),
        ("GLM-5.4",       classify_error_modes_6d(p_glm, target_smi_map, False)),
        ("MiniMax-M4",    classify_error_modes_6d(p_mm4, target_smi_map, False)),
        ("DeepSeek-V4.1", classify_error_modes_6d(p_ds41, target_smi_map, False)),
        ("RetroChimera",  classify_error_modes_6d(p_rc, target_smi_map, True)),
        ("Qwen3.5-397B",  classify_error_modes_6d(p_q397, target_smi_map, False)),
        ("Kimi-K3.1",     classify_error_modes_6d(p_kimi, target_smi_map, False)),
        ("Qwen3-235B",    classify_error_modes_6d(p_q235, target_smi_map, False)),
        ("Qwen4-35B",     classify_error_modes_6d(p_q35, target_smi_map, False)),
        ("8B Base",       classify_error_modes_6d(p_2e, target_smi_map, False)),
    ]
    err_cols = [
        ("Invalid",   "Inval.",  ROSE),
        ("Mass",      "Mass",    BRONZE),
        ("Stereo",    "Stereo",  INDIGO),
        ("Regio",     "Regio",   SLATE),
        ("1e- Fail",  r"$1\mathrm{e}^-$F", TEAL_DARK),
        ("Asym Fail", "AsymF",   PLUM),
    ]
    yg = np.arange(len(dec_models))[::-1]
    ax_g.axhspan(yg[0] - 0.48, yg[0] + 0.48, color=TEAL_SOFT, alpha=0.58, zorder=0)
    for yi in yg:
        ax_g.axhline(yi, color=LIGHT_SLATE, lw=0.85, ls=":", zorder=1)
    for xi in range(len(err_cols)):
        ax_g.axvline(xi, color=LIGHT_SLATE, lw=0.85, ls=":", zorder=1)

    for yi, (lbl, emap) in zip(yg, dec_models):
        for xi, (ek, _, ecol) in enumerate(err_cols):
            val = float(emap[ek])
            sz = 72.0 + 5.6 * val
            ax_g.scatter([xi], [yi], s=sz, c=[ecol], alpha=0.88 if val >= 10.0 else 0.35,
                         edgecolors=INK if yi == yg[0] else WHITE, lw=1.2, zorder=4)
            txt_c = WHITE if val >= 20.0 else INK
            ax_g.text(xi, yi, f"{val:.0f}" if val >= 1.5 else f"{val:.1f}", ha="center", va="center",
                      fontsize=12.2 if val >= 18.0 else 11.4, fontweight="bold", color=txt_c, zorder=6)

    ax_g.set_xticks(range(len(err_cols)))
    ax_g.set_xticklabels([c[1] for c in err_cols], fontsize=13.4, fontweight="bold")
    ax_g.set_yticks(yg)
    ax_g.set_yticklabels([m[0] for m in dec_models], fontsize=13.2, fontweight="bold")
    ax_g.set_xlim(-0.62, len(err_cols) - 0.38); ax_g.set_ylim(-0.62, len(dec_models) - 0.38)
    ax_g.set_xlabel("Failure Rate (%, Smaller = Better)", fontsize=FS_AXIS - 2.0, fontweight="bold")
    _clean(ax_g)
    _header(ax_g, "g", "Fatal Synthesis Failure Modes", x_off=-0.46, y_off=1.075)

    # ---- Panel h: Reward Survival & Closed-Loop Search (ALL 12 Real Models + Bold Inset!) ----
    ax_h = fig.add_axes([0.754, 0.048, 0.230, 0.236])
    taus = np.linspace(-0.20, 1.00, 140)

    def _ccdf(rows, is_rc=False):
        if is_rc:
            vals = np.array([1.0 if r.get("top1_solved") else (0.65 * float(r.get("best_f1@1", 0.0)) if r.get("top1_precs") else -0.1) for r in rows])
        else:
            vals = np.array([float(r.get("reward", 0.0)) for r in rows])
        return np.array([100.0 * np.mean(vals >= t) for t in taus])

    surv_specs = [
        ("Co-Evol.",  p_coev,   False, TEAL_DARK,   "-",  4.4, 8),
        ("SFT",       p_sft,    False, INDIGO,      "--", 3.2, 7),
        ("Doubao",    p_doubao, False, SLATE,       "-.", 3.2, 6),
        ("GLM-5.4",   p_glm,    False, PLUM,        "-",  3.0, 5),
        ("MM4",       p_mm4,    False, BRONZE,      ":",  2.7, 4),
        ("DS-V4.1",   p_ds41,   False, "#0D9488",   "--", 2.6, 4),
        ("RC",        p_rc,     True,  "#B45309",   "-.", 3.0, 5),
        ("Q3.5-397",  p_q397,   False, ROSE,        ":",  2.6, 4),
        ("Kimi",      p_kimi,   False, ROSE_MID,    "--", 2.4, 3),
        ("Q3-235",    p_q235,   False, MUTED_SLATE, ":",  2.4, 3),
        ("Q4-35",     p_q35,    False, "#94A3B8",   "-.", 2.2, 3),
        ("8B Base",   p_2e,     False, "#991B1B",   "-",  2.4, 3),
    ]
    for nm, rows, is_rc, col, ls, lw, zo in surv_specs:
        ax_h.plot(taus, _ccdf(rows, is_rc=is_rc), ls=ls, color=col, lw=lw, label=nm, zorder=zo)

    ax_h.set_xlim(-0.20, 1.02); ax_h.set_ylim(-2, 106)
    ax_h.set_xlabel(r"Verifiable Reward ($\tau$)", fontsize=FS_AXIS - 1.0, fontweight="bold")
    ax_h.set_ylabel(r"Targets $\geq \tau$ (%)", fontsize=FS_AXIS - 0.6, fontweight="bold")
    ax_h.grid(True, ls="--", color=LIGHT_SLATE, lw=0.95, alpha=0.68)
    ax_h.legend(loc="lower left", ncol=2, fontsize=11.4, frameon=True, facecolor=WHITE, edgecolor=LIGHT_SLATE, framealpha=0.96, handlelength=1.1, columnspacing=0.28, labelspacing=0.10)
    _clean(ax_h)
    _header(ax_h, "h", "Reward Survival & Closed-Loop", x_off=-0.20, y_off=1.075)

    # Bold Closed-Loop Multi-Step Search Inset (opaque background, lifted clear of CoEv curve!)
    ax_ins = ax_h.inset_axes([0.40, 0.56, 0.58, 0.42])
    ax_ins.set_facecolor(WHITE)
    ax_ins.patch.set_alpha(0.95)
    x_ms = np.arange(3)
    rb_v = [mstep_sum[k]["retrobench_test150"]["mean_valid_steps"] for k in ["static_base_8b", "pre_rl_sft_8b", "co_evolved_8b"]]
    fd_v = [mstep_sum[k]["fda99_clinical"]["mean_valid_steps"] for k in ["static_base_8b", "pre_rl_sft_8b", "co_evolved_8b"]]
    ax_ins.plot(x_ms, rb_v, "-D", color=TEAL_DARK, lw=3.6, ms=8.4, mec=WHITE, mew=1.1, label="RB-150")
    ax_ins.plot(x_ms, fd_v, "--s", color=INDIGO, lw=3.2, ms=7.8, mec=WHITE, mew=1.0, label="FDA-99")
    ax_ins.text(2.0, rb_v[2] + 0.14, "+44% vs SFT", fontsize=11.4, fontweight="bold", color=TEAL_DARK, ha="right")
    ax_ins.text(2.0, fd_v[2] + 0.14, "+50% vs SFT", fontsize=11.4, fontweight="bold", color=INK, ha="right")
    ax_ins.set_xticks(x_ms); ax_ins.set_xticklabels(["Base", "SFT", "CoEv"], fontsize=13.0, fontweight="bold")
    ax_ins.tick_params(axis="y", labelsize=12.4, width=1.8)
    ax_ins.set_ylim(0.42, 2.65)
    ax_ins.set_title("Closed-Loop Steps (n=249)", fontsize=13.0, fontweight="bold", pad=4)
    ax_ins.grid(True, ls=":", color=LIGHT_SLATE, lw=0.8)
    ax_ins.legend(loc="upper left", fontsize=11.6, frameon=False, handlelength=1.15, borderpad=0.1)
    ax_ins.spines["top"].set_visible(False); ax_ins.spines["right"].set_visible(False)
    ax_ins.spines["left"].set_linewidth(1.8); ax_ins.spines["bottom"].set_linewidth(1.8)

    out_png = OUT_DIR / "fig5_nmi_frontier_coevolution_v30.png"
    out_pdf = OUT_DIR / "fig5_nmi_frontier_coevolution_v30.pdf"
    fig.savefig(out_png, dpi=300, facecolor=WHITE)
    fig.savefig(out_pdf, facecolor=WHITE)
    plt.close(fig)
    shutil.copy2(out_png, ARTIFACT_PREVIEW)
    print(f"SAVED FAIR-PROTOCOL MAIN FIG 5 v30:\n  PNG: {out_png}\n  PDF: {out_pdf}\n  Preview: {ARTIFACT_PREVIEW}")


if __name__ == "__main__":
    main()
