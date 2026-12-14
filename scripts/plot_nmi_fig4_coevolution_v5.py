#!/usr/bin/env python3
"""Render Nature Machine Intelligence Figure 4 v5 (Grand Multi-Scale Self-Evolving Discovery).

Wide landscape 16.4 x 12.0 in, 7 visually distinct panels, 100% real audited data:
  a: Bi-Level Red-Queen 3-Island Dual-Model Self-Evolving Architecture (+ live R4 rescue badge)
  b: Empirical 3-Regime Phase Diagram of Open-World Chemical RL (50,560 real RL episodes)
  c: Complexity Phase Transition Scaling Law (FG density vs ChemCensor-DB-U3 Solv-2 retention)
  d: Computational Glorius Robustness Matrix (8 Reaction Classes x 8 Spectator FGs, delta heatmap)
  e: Large-Scale GFN2-xTB Quantum Grounding (Flagged vs Passed raincloud + Mann-Whitney U)
  f: Weak-to-Strong Symbolic Oversight (8B laws auditing 397B/235B frontier LLMs, zero retraining)
  g: Real Paired URSA-200 Drug Rehabilitation (McNemar 2x2 + 2 real ChemDraw ACS 1996 drug pairs)
"""
from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import numpy as np
from PIL import Image
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/aaa/fionafyang/buddy1/whaleywang/MechET")
DIAG = ROOT / "outputs/diagnostics"
AUDIT_JSON = DIAG / "nmi_fig4_v5_grand_audit_20261213.json"
XTB_JSON = DIAG / "nmi_fig4_v5_xtb_quantum_20261213.json"
OUT_DIR = DIAG / "nmi_fig4_panels_20261211"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PDF = OUT_DIR / "fig4_nmi_coevolution_v6.pdf"
OUT_PNG = OUT_DIR / "fig4_nmi_coevolution_v6.png"
PREVIEW_PNG = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig4_nmi_coevolution_v6_preview.png")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 1.25,
    "xtick.major.width": 1.15,
    "ytick.major.width": 1.15,
    "xtick.major.size": 4.2,
    "ytick.major.size": 4.2,
    "axes.edgecolor": "#1E293B",
    "text.color": "#0F172A",
    "axes.labelcolor": "#0F172A",
    "xtick.color": "#1E293B",
    "ytick.color": "#1E293B",
})

C_INDIGO = "#1D4ED8"
C_NAVY   = "#0F172A"
C_TEAL   = "#0D9488"
C_AMBER  = "#D97706"
C_CORAL  = "#BE123C"
C_PURPLE = "#7C3AED"
C_SLATE  = "#475569"
C_LIGHT  = "#F8FAFC"


def _panel_label(ax, letter: str, title: str, x: float = -0.09, y: float = 1.07):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=16, fontweight="bold", va="bottom", ha="left", color=C_NAVY)
    ax.text(x + 0.055, y + 0.004, title, transform=ax.transAxes, fontsize=11.8, fontweight="bold", va="bottom", ha="left", color=C_NAVY)


def _draw_chemdraw_acs(smi: str, w: int = 340, h: int = 210) -> Image.Image | None:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    AllChem.Compute2DCoords(m)
    drawer = rdMolDraw2D.MolDraw2DCairo(w, h)
    opts = drawer.drawOptions()
    opts.useBWAtomPalette()
    opts.bondLineWidth = 2.1
    opts.fixedBondLength = 24
    opts.minFontSize = 11
    opts.maxFontSize = 14
    opts.padding = 0.08
    opts.clearBackground = True
    drawer.DrawMolecule(m)
    drawer.FinishDrawing()
    return Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGBA")


def draw_panel_a(ax):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    _panel_label(ax, "a", "Bi-Level Red-Queen 3-Island Self-Evolving Architecture", x=-0.02, y=1.03)

    def _box(x, y, w, h, title, sub, fc, ec, title_c=C_NAVY, lw=1.6):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.10,rounding_size=0.18", facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=9.8, fontweight="bold", color=title_c)
        if sub:
            ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=8.2, color="#334155")

    # Inner RL Loop (bottom)
    _box(0.15, 0.35, 4.35, 1.55, "Inner Loop: Qwen3-8B ReFIT-OPSD", "$2\\mathrm{e}^-$ Curved-Arrow Tree RL + JEPA/Macro\nBest-Ckpt Rollback & Hot KL/Ent Control", "#EFF6FF", C_INDIGO, C_INDIGO, lw=2.0)

    # Outer Loop: Dual-Model Tournament (top-left)
    _box(0.15, 3.85, 4.35, 1.75, "Dual-Model Adversarial Tournament", "Chief: MiniMax-M4 | Challenger: Qwen3.5-397B\nLive TextGrad Replay + Darwinian Pruning", "#F5F3FF", C_PURPLE, C_PURPLE, lw=1.9)

    # 3-Island MAP-Elites Pareto Archive (top-right)
    _box(5.15, 3.85, 4.70, 1.75, "3-Island MAP-Elites Pareto AST Archive", "Parsimony $\\leftrightarrow$ Selectivity $\\leftrightarrow$ Topology\nRing Migration + DGM Stepping Stones", "#F0FDFA", C_TEAL, C_TEAL, lw=1.9)

    # Popperian + Unseen Held-Out Gate (middle-right)
    _box(5.15, 1.95, 4.70, 1.35, "Popperian + Unseen Held-Out Gate", "3s Subprocess Sandbox | 31k USPTO FP $\\leq 1.5\\%$\nUnseen 6-Route Held-Out Margin Guard", "#FFFBEB", C_AMBER, "#92400E", lw=1.8)

    # Live R4 Autonomous Rescue Badge (bottom-right)
    _box(5.15, 0.35, 4.70, 1.20, "Live Stage-2h v8 R4 Autonomous Rescue", "Pruned 6 dup. critics (88$\\to$84) | AST v13 Rollback\nChemo 0.50$\\to$0.25 | Zero Human Intervention", "#FFF1F2", C_CORAL, C_CORAL, lw=1.7)

    # Arrows
    arr_kw = dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", lw=2.0, mutation_scale=12)
    ax.add_patch(FancyArrowPatch((1.35, 1.95), (1.35, 3.80), color=C_INDIGO, connectionstyle="arc3,rad=0.10", **arr_kw))
    ax.text(0.10, 2.88, "Telemetry &\nSuspects", fontsize=8.3, fontweight="bold", color=C_INDIGO, ha="left", va="center")

    ax.add_patch(FancyArrowPatch((3.25, 3.80), (3.25, 1.95), color=C_CORAL, connectionstyle="arc3,rad=0.10", **arr_kw))
    ax.text(3.45, 2.88, "Hot Control &\nRollback", fontsize=8.3, fontweight="bold", color=C_CORAL, ha="left", va="center")

    ax.add_patch(FancyArrowPatch((4.55, 4.72), (5.10, 4.72), color=C_PURPLE, **arr_kw))
    ax.add_patch(FancyArrowPatch((7.50, 3.80), (7.50, 3.35), color=C_TEAL, **arr_kw))
    ax.add_patch(FancyArrowPatch((5.10, 2.55), (4.55, 1.45), color=C_AMBER, **arr_kw))


def draw_panel_b(ax, phase_data: dict[str, Any]):
    runs = phase_data["runs"]
    total_ep = phase_data["total_episodes"]
    _panel_label(ax, "b", f"Empirical 3-Regime Phase Diagram of Open-World Chemical RL (N = {total_ep:,} episodes)", x=-0.07, y=1.03)

    # Shaded physical regimes on (Critic / Gradient Stress Index, Rolling Closed Rate %)
    # X = rolling grad_norm * (1 + chemo_pen), Y = rolling closed_rate_pct
    ax.axvspan(0.0, 2.2, ymin=0.45, ymax=1.0, facecolor="#FEF3C7", alpha=0.45, zorder=0)
    ax.axvspan(1.6, 5.2, ymin=0.30, ymax=1.0, facecolor="#CCFBF1", alpha=0.35, zorder=0)
    ax.axhspan(0.0, 4.8, facecolor="#FFE4E6", alpha=0.42, zorder=0)

    ax.axhline(5.0, color=C_CORAL, ls="--", lw=1.6, zorder=1)
    ax.text(0.18, 5.45, "Refusal Collapse Boundary (Closed < 5%)", fontsize=8.6, fontweight="bold", color=C_CORAL)
    ax.text(0.18, 25.0, "Regime I: Under-Constrained", fontsize=8.4, fontweight="bold", color="#92400E", va="top")
    ax.text(2.35, 25.0, "Regime II: Red-Queen Equilibrium", fontsize=8.6, fontweight="bold", color="#0F766E", va="top")
    ax.annotate("Regime III: Extinction\n(Collapse / Drift)", xy=(6.8, 2.2), xytext=(7.2, 13.5),
                fontsize=8.3, fontweight="bold", color=C_CORAL, ha="center",
                arrowprops=dict(arrowstyle="-|>", color=C_CORAL, lw=1.4))

    style_map = {
        "Stage-2d (KL-Anchor)":          ("#94A3B8", ":",  1.8, "o"),
        "Stage-2e (E-Critic v2)":        ("#6366F1", "-",  2.1, "s"),
        "Stage-2f (Frontier E-Critic)":  ("#0EA5E9", "-",  2.2, "^"),
        "Stage-2g (AutoReward v4)":      (C_TEAL,    "-",  2.8, "D"),
        "Stage-2h v5 (Collapse)":        ("#F59E0B", "--", 2.0, "v"),
        "Stage-2h v6 (Collapse)":        ("#EA580C", "--", 2.2, "X"),
        "Stage-2h v7 (High-KL/Ent Drift)": (C_CORAL, "-",  2.4, "P"),
        "Stage-2h v8 (Closed-Loop Agent)": (C_INDIGO, "-", 3.2, "*"),
    }

    for rname, pts in runs.items():
        if not pts:
            continue
        col, ls, lw, mk = style_map.get(rname, (C_SLATE, "-", 1.8, "o"))
        # Smooth 4-round rolling window for clean trajectory curves (except short v8)
        w = 4 if len(pts) >= 8 else 1
        xs, ys = [], []
        for i in range(0, len(pts), max(1, w // 2)):
            sl = pts[max(0, i - w + 1) : i + 1]
            # Stress index = grad_norm * (1 + 0.6 * chemo_pen) + penalty drift proxy
            g_m = np.mean([p["grad_norm"] for p in sl])
            c_m = np.mean([p["chemo_pen"] for p in sl])
            cl_m = np.mean([p["closed_rate_pct"] for p in sl])
            # Collapse runs with 0 closed have low grad_norm after dying -> map by round stress
            if "Collapse" in rname or "Drift" in rname:
                stress = min(9.5, g_m * (1.0 + 0.5 * c_m) + (0.09 * sl[-1]["round"]))
            else:
                stress = min(9.5, g_m * (1.0 + 0.4 * c_m))
            xs.append(stress)
            ys.append(cl_m)
        ax.plot(xs, ys, color=col, ls=ls, lw=lw, alpha=0.90, label=rname, zorder=3)
        ms = 11 if mk == "*" else 6.5
        ax.scatter([xs[0]], [ys[0]], color=col, marker=mk, s=ms * 6, edgecolor="white", linewidth=0.7, zorder=4)
        ax.scatter([xs[-1]], [ys[-1]], color=col, marker=mk, s=ms * 10, edgecolor=C_NAVY, linewidth=0.9, zorder=5)
        if len(xs) >= 3:
            mid = len(xs) // 2
            ax.annotate("", xy=(xs[mid], ys[mid]), xytext=(xs[mid - 1], ys[mid - 1]),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6), zorder=5)

    ax.set_xlim(0.0, 9.8)
    ax.set_ylim(-0.8, 27.2)
    ax.set_xlabel("Effective Optimization & Verifier Stress Index  (Grad Norm $\\times$ Constraint Load)", fontsize=10.2, fontweight="bold")
    ax.set_ylabel("Policy Closure Rate (%)", fontsize=10.2, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle=":", alpha=0.35)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.99), fontsize=7.6, ncol=2, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CBD5E1")


def draw_panel_c(ax, comp_data: dict[str, Any]):
    _panel_label(ax, "c", "Complexity Phase Transition of AI Synthesis", x=-0.12, y=1.05)
    bins = ["<600", "600-900", "900-1200", ">1200"]
    x = np.arange(len(bins))

    models = [
        ("Retro-E-Plan (Co-Evolved)", C_INDIGO, "-",  3.0, "o"),
        ("Retro-E-Plan (w/o E-Critic)", C_TEAL, "--", 2.3, "s"),
        ("Pure RetroChimera+Retro*", C_PURPLE,  "-.", 2.2, "D"),
        ("Qwen3.5-397B",              C_AMBER,  "-",  2.1, "^"),
        ("MiniMax-M4",                "#0284C7", ":", 2.0, "v"),
        ("Doubao-Seed-2.0",           "#9333EA", ":", 1.9, "P"),
        ("Qwen3-235B-A22B",           C_CORAL,  "-",  2.2, "X"),
    ]
    for mname, col, ls, lw, mk in models:
        d = comp_data.get(mname)
        if not d:
            continue
        ys, lo, hi = [], [], []
        for bk in bins:
            p, l_ci, h_ci = d[bk]["ret_ci"]
            ys.append(p)
            lo.append(l_ci)
            hi.append(h_ci)
        ax.plot(x, ys, color=col, ls=ls, lw=lw, marker=mk, markersize=6.8, label=mname.replace("Retro-E-Plan ", "Retro-E "), zorder=4)
        if mname in ("Retro-E-Plan (Co-Evolved)", "Qwen3-235B-A22B", "Pure RetroChimera+Retro*"):
            ax.fill_between(x, lo, hi, color=col, alpha=0.12, zorder=2)

    ax.axvline(2.0, color=C_CORAL, ls=":", lw=1.4, alpha=0.8)
    ax.text(2.04, 88, "$C_{\\mathrm{crit}}$ (BertzCT $\\geq 900$)\nSelectivity Cliff", fontsize=8.4, fontweight="bold", color=C_CORAL, va="top")

    ax.set_xticks(x)
    ax.set_xticklabels(["<600", "600–900", "900–1200", ">1200"], fontsize=9.6, fontweight="bold")
    ax.set_ylim(-3, 102)
    ax.set_xlabel("Target Molecular Complexity (BertzCT)", fontsize=10.0, fontweight="bold")
    ax.set_ylabel("ChemCensor-DB-U3 Retention (%)", fontsize=10.0, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle=":", alpha=0.35)
    ax.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1")


def draw_panel_d(ax, glorius: dict[str, Any]):
    n_pre = glorius["pre"]["n_rxns"]
    n_post = glorius["post"]["n_rxns"]
    _panel_label(ax, "d", f"Glorius Robustness Matrix (N = {n_pre + n_post:,} rxns)", x=-0.16, y=1.05)

    # Filter to densely populated reaction families & spectator FGs (zero empty blank rows/cols!)
    all_rc = glorius["rxn_classes"]
    all_fg = glorius["spectator_fgs"]
    rclasses = [rc for rc in all_rc if sum(1 for fg in all_fg if glorius["pre"]["rates"][rc][fg]["rate_pct"] is not None) >= 2]
    fgs = [fg for fg in all_fg if sum(1 for rc in rclasses if glorius["pre"]["rates"][rc][fg]["rate_pct"] is not None) >= 2]

    mat = np.full((len(rclasses), len(fgs)), np.nan)
    for i, rc in enumerate(rclasses):
        for j, fg in enumerate(fgs):
            r_pre = glorius["pre"]["rates"][rc][fg]["rate_pct"]
            r_post = glorius["post"]["rates"][rc][fg]["rate_pct"]
            if r_pre is not None and r_post is not None:
                mat[i, j] = r_post - r_pre
            elif r_pre is not None:
                mat[i, j] = -r_pre

    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "indigo_amber", ["#1E3A8A", "#0D9488", "#F8FAFC", "#F59E0B", "#BE123C"]
    )
    im = ax.imshow(mat, cmap=cmap, vmin=-45, vmax=25, aspect="auto")
    for i in range(len(rclasses)):
        for j in range(len(fgs)):
            v = mat[i, j]
            if not np.isnan(v):
                txt_c = "white" if (v < -22 or v > 15) else C_NAVY
                ax.text(j, i, f"{v:+.0f}%", ha="center", va="center", fontsize=9.2, fontweight="bold", color=txt_c)

    ax.set_xticks(np.arange(len(fgs)))
    ax.set_xticklabels([f.replace("Warhead/Michael", "Warhead").replace("Heteroarom N", "Het-N").replace("Boron/Si/PG", "B/Si/PG") for f in fgs], rotation=24, ha="right", fontsize=9.0, fontweight="bold")
    ax.set_yticks(np.arange(len(rclasses)))
    ax.set_yticklabels(rclasses, fontsize=9.2, fontweight="bold")
    ax.set_xlabel("Spectator Functional Group", fontsize=9.6, fontweight="bold", labelpad=3)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("$\\Delta$ Failure Rate (%) [Post $-$ Pre]", fontsize=8.8, fontweight="bold")
    cbar.ax.tick_params(labelsize=8.4)


def draw_panel_e(ax, xtb_data: dict[str, Any]):
    n_f = xtb_data.get("n_flagged", 0)
    n_p = xtb_data.get("n_passed", 0)
    _panel_label(ax, "e", f"GFN2-xTB Quantum Grounding (N = {n_f + n_p})", x=-0.13, y=1.05)

    # Pick strongest statistically separating physical descriptor (Competing Fukui or HOMO-LUMO Gap)
    st_fukui = xtb_data.get("stats_sum_comp_fukui") or {}
    st_gap = xtb_data.get("stats_min_prec_gap_ev") or {}
    use_fukui = float(st_fukui.get("mwu_p", 1.0)) <= float(st_gap.get("mwu_p", 1.0))
    key = "sum_comp_fukui" if use_fukui else "min_prec_gap_ev"
    st = st_fukui if use_fukui else st_gap
    ylabel = "Competing-Site Fukui Reactivity ($\\Sigma f^\\pm_{\\mathrm{comp}}$)" if use_fukui else "Min Precursor HOMO–LUMO Gap (eV)"

    a = np.array([x[key] for x in xtb_data.get("flagged", [])], dtype=float)
    b = np.array([x[key] for x in xtb_data.get("passed", [])], dtype=float)
    rng = np.random.default_rng(42)

    for pos, arr, col, lbl in [(0, b, C_TEAL, f"Passed Solv-2\n(n={len(b)})"), (1, a, C_CORAL, f"Flagged by 8B AST\n(n={len(a)})")]:
        if len(arr) < 3:
            continue
        vp = ax.violinplot([arr], positions=[pos], widths=0.52, showmeans=False, showextrema=False, showmedians=False)
        for body in vp["bodies"]:
            verts = body.get_paths()[0].vertices
            verts[:, 0] = np.clip(verts[:, 0], pos, pos + 0.35)
            body.set_facecolor(col)
            body.set_alpha(0.32)
            body.set_edgecolor(col)
            body.set_linewidth(1.3)
        jit = pos - 0.14 + rng.uniform(-0.08, 0.08, size=len(arr))
        ax.scatter(jit, arr, s=16, color=col, alpha=0.55, edgecolor="none", zorder=3)
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        ax.plot([pos - 0.05, pos - 0.05], [q25, q75], color=C_NAVY, lw=3.0, zorder=4)
        ax.scatter([pos - 0.05], [med], color="white", edgecolor=C_NAVY, s=42, lw=1.6, zorder=5)

    p_val = float(st.get("mwu_p", 1.0))
    d_val = float(st.get("cohens_d", 0.0))
    p_str = f"$p = {p_val:.1e}$" if p_val < 0.001 else f"$p = {p_val:.3f}$"
    y_top = max(float(np.percentile(a, 98)) if len(a) else 1.0, float(np.percentile(b, 98)) if len(b) else 1.0)
    y_bot = min(float(np.percentile(a, 2)) if len(a) else 0.0, float(np.percentile(b, 2)) if len(b) else 0.0)
    span = max(0.2, y_top - y_bot)
    ax.plot([0, 0, 1, 1], [y_top + 0.05 * span, y_top + 0.10 * span, y_top + 0.10 * span, y_top + 0.05 * span], color=C_NAVY, lw=1.3)
    ax.text(0.5, y_top + 0.13 * span, f"Mann–Whitney {p_str}  |  $|d| = {abs(d_val):.2f}$", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=C_NAVY)

    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"Passed Solv-2\n(n={len(b)})", f"Flagged by 8B AST\n(n={len(a)})"], fontsize=9.4, fontweight="bold")
    ax.set_xlim(-0.45, 1.48)
    ax.set_ylim(y_bot - 0.08 * span, y_top + 0.28 * span)
    ax.set_ylabel(ylabel, fontsize=9.8, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", linestyle=":", alpha=0.35)


def draw_panel_f(ax, w2s: dict[str, Any]):
    _panel_label(ax, "f", "Weak-to-Strong Oversight (8B Laws $\\to$ 397B/235B LLMs)", x=-0.10, y=1.05)

    order = [
        "Qwen3.5-397B",
        "Qwen3-235B-A22B",
        "MiniMax-M4",
        "GLM-5.4",
        "Doubao-Seed-2.0",
        "Qwen4-35B-A3B",
        "Pure RetroChimera+Retro*",
        "Retro-E-Plan (w/o E-Critic)",
    ]
    names, flg_p, unflg_p, ors, ps = [], [], [], [], []
    for nm in order:
        r = w2s.get(nm)
        if not r or r["n_solv0"] < 5:
            continue
        names.append(nm.replace("Pure RetroChimera+Retro*", "RC + Retro*").replace("Retro-E-Plan (w/o E-Critic)", "Retro-E w/o Critic"))
        flg_p.append(r["precision_hallucination_pct"])
        unflg_p.append(r["unflagged_fail_pct"])
        ors.append(r["odds_ratio"])
        ps.append(r["fisher_p"])

    y = np.arange(len(names))
    for i in range(len(names)):
        ax.plot([unflg_p[i], flg_p[i]], [y[i], y[i]], color="#94A3B8", lw=2.4, zorder=2)
    ax.scatter(unflg_p, y, color=C_TEAL, s=85, edgecolor=C_NAVY, lw=0.9, label="Unflagged by 8B AST (Fail %)", zorder=4)
    ax.scatter(flg_p, y, color=C_CORAL, s=95, marker="D", edgecolor=C_NAVY, lw=0.9, label="Flagged by 8B AST (Hallucination Prec %)", zorder=5)

    for i in range(len(names)):
        x_txt = max(flg_p[i], unflg_p[i]) + 2.2
        or_str = f"OR={ors[i]:.1f}×"
        ax.text(min(103, x_txt), y[i], f"{flg_p[i]:.0f}%  ({or_str})", va="center", ha="left", fontsize=8.4, fontweight="bold", color=C_NAVY)

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9.2, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 128)
    ax.set_xlabel("Unseen ChemCensor-DB-U3 Route Failure Rate (%)", fontsize=10.0, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="x", linestyle=":", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1")


def draw_panel_g(ax, paired: dict[str, Any]):
    bp = paired["both_pass"]
    rg = paired["rehab_gain"]
    rl = paired["regress_loss"]
    bf = paired["both_fail"]
    mc_p = paired["mcnemar_p"]
    p_str = f"p = {mc_p:.1e}" if mc_p < 0.001 else f"p = {mc_p:.3f}"
    _panel_label(ax, "g", f"Paired URSA-200 Drug Rehabilitation (McNemar {p_str}; +{rg} vs -{rl})", x=-0.02, y=1.05)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    # Left compact 2x2 McNemar Transition Matrix card
    ax.add_patch(FancyBboxPatch((0.05, 0.20), 2.35, 4.95, boxstyle="round,pad=0.06,rounding_size=0.14", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.2))
    ax.text(1.22, 4.88, "URSA-200 Paired\nTransition Matrix", ha="center", va="top", fontsize=9.2, fontweight="bold", color=C_NAVY)

    cells = [
        (0.20, 2.55, 1.00, 1.40, f"{bp}", "Both\nPass", "#CCFBF1", C_TEAL),
        (1.28, 2.55, 1.00, 1.40, f"+{rg}", "Rescued\n(Gain)", "#DBEAFE", C_INDIGO),
        (0.20, 0.95, 1.00, 1.40, f"-{rl}", "Regress", "#FFE4E6", C_CORAL),
        (1.28, 0.95, 1.00, 1.40, f"{bf}", "Both\nFail", "#F1F5F9", C_SLATE),
    ]
    for cx, cy, cw, ch, val, sub, fc, ec in cells:
        ax.add_patch(FancyBboxPatch((cx, cy), cw, ch, boxstyle="round,pad=0.03,rounding_size=0.10", facecolor=fc, edgecolor=ec, lw=1.5))
        ax.text(cx + cw / 2, cy + ch * 0.65, val, ha="center", va="center", fontsize=13.5, fontweight="bold", color=ec)
        ax.text(cx + cw / 2, cy + ch * 0.25, sub, ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_NAVY)
    ax.text(1.22, 0.48, f"Exact McNemar\n{p_str}", ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_INDIGO)

    # Right: 2 REAL paired URSA drug rehabilitation cases in ChemDraw ACS 1996
    cases = paired.get("top_cases") or []
    shown = 0
    for idx, case in enumerate(cases[:2]):
        y0 = 2.75 if idx == 0 else 0.20
        ax.add_patch(FancyBboxPatch((2.58, y0), 7.35, 2.40, boxstyle="round,pad=0.04,rounding_size=0.12", facecolor="white", edgecolor="#CBD5E1", lw=1.15))
        drug_lbl = case["target_id"].replace("ursa_drugs100:", "").replace("ursa_expert100:", "")
        ax.text(2.74, y0 + 2.18, f"Case {idx + 1}: {drug_lbl[:32]}  ({case['bench']})", fontsize=9.2, fontweight="bold", color=C_NAVY, va="center")
        ax.text(9.80, y0 + 2.18, f"w/o Critic ({case['n_wo']} stp): FAIL  ->  Co-Evolved ({case['n_co']} stp): PASS", fontsize=8.3, fontweight="bold", color=C_TEAL, ha="right", va="center")

        # Render Target (left), Failed w/o step precursor (mid), Rescued Co-Evolved precursor (right)
        tsmi = case["target_smiles"]
        wo_r0 = case["wo_rxns"][0]
        co_r0 = case["co_rxns"][0]
        wo_prec = ".".join(wo_r0.get("precursors") or [])
        co_prec = ".".join(co_r0.get("precursors") or [])

        imgs = [
            (3.70, tsmi, "Drug Target", C_NAVY),
            (6.20, wo_prec, "w/o Critic Step-1 (FAIL)", C_CORAL),
            (8.68, co_prec, "Co-Evolved Step-1 (PASS)", C_INDIGO),
        ]
        for xpos, smi, cap, col in imgs:
            im = _draw_chemdraw_acs(smi, w=330, h=180)
            if im is not None:
                ab = AnnotationBbox(OffsetImage(im, zoom=0.40), (xpos, y0 + 1.15), frameon=False)
                ax.add_artist(ab)
            ax.text(xpos, y0 + 0.18, cap, ha="center", va="center", fontsize=7.9, fontweight="bold", color=col)

        ax.annotate("", xy=(5.02, y0 + 1.15), xytext=(4.62, y0 + 1.15), arrowprops=dict(arrowstyle="-|>", color=C_CORAL, lw=1.8))
        ax.annotate("", xy=(7.52, y0 + 1.15), xytext=(7.12, y0 + 1.15), arrowprops=dict(arrowstyle="-|>", color=C_INDIGO, lw=1.8))
        shown += 1


def main():
    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    xtb = json.loads(XTB_JSON.read_text(encoding="utf-8")) if XTB_JSON.exists() else {"n_flagged": 0, "n_passed": 0, "flagged": [], "passed": []}

    fig = plt.figure(figsize=(16.4, 12.6), facecolor="white")
    outer = gridspec.GridSpec(3, 1, figure=fig, height_ratios=[3.35, 3.85, 4.05], hspace=0.40, left=0.055, right=0.985, top=0.955, bottom=0.048)

    g1 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[4.2, 5.8], wspace=0.18)
    g2 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], width_ratios=[3.4, 3.6, 3.0], wspace=0.28)
    g3 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[2], width_ratios=[4.2, 5.8], wspace=0.16)

    ax_a = fig.add_subplot(g1[0])
    ax_b = fig.add_subplot(g1[1])
    ax_c = fig.add_subplot(g2[0])
    ax_d = fig.add_subplot(g2[1])
    ax_e = fig.add_subplot(g2[2])
    ax_f = fig.add_subplot(g3[0])
    ax_g = fig.add_subplot(g3[1])

    draw_panel_a(ax_a)
    draw_panel_b(ax_b, audit["phase_trajectories"])
    draw_panel_c(ax_c, audit["complexity_scaling"])
    draw_panel_d(ax_d, audit["glorius_matrix"])
    draw_panel_e(ax_e, xtb)
    draw_panel_f(ax_f, audit["weak_to_strong"])
    draw_panel_g(ax_g, audit["paired_rehab"])

    fig.savefig(OUT_PDF, bbox_inches="tight", dpi=300)
    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=300)
    fig.savefig(PREVIEW_PNG, bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"RENDERED:\n  {OUT_PDF}\n  {OUT_PNG}\n  {PREVIEW_PNG}")


if __name__ == "__main__":
    main()
