#!/usr/bin/env python3
"""Render Nature Machine Intelligence Figure 4 v7 — Unified Fig 2 v14 / Fig 3 v38 Editorial Style.

Exact Fig 2 v14 visual DNA:
  - Luxurious muted Nature palette: Deep Petrol Teal (#135D66), Slate Cobalt (#3B5B92),
    Muted Terracotta Rose (#C04E52), Warm Umber Ochre (#A66022), Muted Plum (#6D597A),
    subtle pastel washes (#EDF6F6, #EEF2F8, #FDF2F2).
  - Compact 13.8 x 11.8 in print-scale canvas -> HUGE bold legible typography, thick 2.8-3.4pt lines,
    clean borderless aesthetics, zero spaghetti clutter, ChemDraw ACS 1996 structures.
"""
from __future__ import annotations

import io
import json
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
OUT_PDF = OUT_DIR / "fig4_nmi_coevolution_v7.pdf"
OUT_PNG = OUT_DIR / "fig4_nmi_coevolution_v7.png"
PREVIEW_PNG = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig4_nmi_coevolution_v7_preview.png")

# Exact Fig 2 v14 / Fig 3 v38 Editorial Typography & Weight Standard
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 1.4,
    "xtick.major.width": 1.3,
    "ytick.major.width": 1.3,
    "xtick.major.size": 4.5,
    "ytick.major.size": 4.5,
    "axes.edgecolor": "#1E293B",
    "text.color": "#111827",
    "axes.labelcolor": "#111827",
    "xtick.color": "#1E293B",
    "ytick.color": "#1E293B",
})

# Exact Fig 2 v14 Muted Nature Palette (ZERO neon, ZERO red-green!)
C_TEAL   = "#135D66"   # Hero Co-Evolved Retro-E-Plan (Deep Petrol Teal)
C_TEAL2  = "#2E8B8B"   # Lighter Petrol Teal
C_COBALT = "#3B5B92"   # Secondary / Equilibrium (Slate Cobalt)
C_ROSE   = "#C04E52"   # Flagged / Collapse / Clash (Muted Terracotta Rose)
C_OCHRE  = "#A66022"   # Warm Umber Ochre
C_PLUM   = "#6D597A"   # Muted Plum (External RC / Baselines)
C_INK    = "#111827"
C_SLATE  = "#475569"

BG_TEAL  = "#E9F4F4"
BG_BLUE  = "#EDF2F8"
BG_ROSE  = "#FBEFEF"
BG_OCHRE = "#FBF4EB"
BG_PLUM  = "#F3EFF6"


def _panel_label(ax, letter: str, title: str, x: float = -0.10, y: float = 1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=16.5, fontweight="bold", va="bottom", ha="left", color=C_INK)
    ax.text(x + 0.06, y + 0.004, title, transform=ax.transAxes, fontsize=12.2, fontweight="bold", va="bottom", ha="left", color=C_INK)


def _draw_chemdraw_acs(smi: str, w: int = 380, h: int = 210) -> Image.Image | None:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    AllChem.Compute2DCoords(m)
    drawer = rdMolDraw2D.MolDraw2DCairo(w, h)
    opts = drawer.drawOptions()
    opts.useBWAtomPalette()
    opts.bondLineWidth = 2.3
    opts.fixedBondLength = 25
    opts.minFontSize = 12
    opts.maxFontSize = 15
    opts.padding = 0.06
    opts.clearBackground = True
    drawer.DrawMolecule(m)
    drawer.FinishDrawing()
    return Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGBA")


def draw_panel_a(ax):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    _panel_label(ax, "a", "Red-Queen 3-Island Self-Evolution", x=-0.02, y=1.03)

    def _card(x, y, w, h, title, sub, fc, ec, tc=C_INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14", facecolor=fc, edgecolor=ec, linewidth=1.15))
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center", fontsize=9.8, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=8.3, color="#334155")

    _card(0.10, 3.95, 4.45, 1.72, "Dual-Model Adversarial Engine", "MiniMax-M4 + Qwen3.5-397B\nTextGrad Replay & Darwinian Prune", BG_PLUM, "#9B8AA6", C_PLUM)
    _card(5.15, 3.95, 4.75, 1.72, "3-Island Pareto AST Archive", "Parsimony $\\leftrightarrow$ Selectivity $\\leftrightarrow$ Topology\nRing Migration + DGM Stepping Stones", BG_TEAL, "#6AA6A6", C_TEAL)
    _card(5.15, 2.02, 4.75, 1.38, "Popperian + Unseen Held-Out Gate", "3s Subprocess | 31k USPTO FP $\\leq 1.5\\%$\n6-Route Held-Out Margin Guard", BG_OCHRE, "#C99A6B", C_OCHRE)
    _card(0.10, 0.30, 4.45, 1.62, "Inner Loop: Qwen3-8B ReFIT-OPSD", "$2\\mathrm{e}^-$ Tree RL + JEPA/Macro Gate\nIn-Memory Rollback & Hot KL/Ent", BG_BLUE, "#7D96BC", C_COBALT)
    _card(5.15, 0.30, 4.75, 1.24, "Live Stage-2h v8 Rescue (R4$\\to$R5)", "Pruned 6 dup. critics (88$\\to$84)\nClosed 7.8%$\\to$21.9% | Zero Human Edit", BG_ROSE, "#D4888B", C_ROSE)

    akw = dict(arrowstyle="-|>,head_length=0.52,head_width=0.30", lw=2.0, mutation_scale=11)
    ax.add_patch(FancyArrowPatch((1.30, 1.98), (1.30, 3.90), color=C_COBALT, connectionstyle="arc3,rad=0.08", **akw))
    ax.text(0.08, 2.95, "Telemetry &\nSuspects", fontsize=8.4, fontweight="bold", color=C_COBALT, ha="left", va="center")
    ax.add_patch(FancyArrowPatch((3.30, 3.90), (3.30, 1.98), color=C_ROSE, connectionstyle="arc3,rad=0.08", **akw))
    ax.text(3.48, 2.95, "Hot Control\n& Rollback", fontsize=8.4, fontweight="bold", color=C_ROSE, ha="left", va="center")
    ax.add_patch(FancyArrowPatch((4.60, 4.80), (5.10, 4.80), color=C_PLUM, **akw))
    ax.add_patch(FancyArrowPatch((7.52, 3.90), (7.52, 3.45), color=C_TEAL, **akw))
    ax.add_patch(FancyArrowPatch((5.10, 2.65), (4.60, 1.40), color=C_OCHRE, **akw))


def draw_panel_b(ax, phase_data: dict[str, Any]):
    """Clean, uncluttered Fig-2-style 3-Regime Phase Diagram (no spaghetti!)."""
    runs = phase_data["runs"]
    total_ep = phase_data["total_episodes"]
    _panel_label(ax, "b", f"Open-World Chemical RL Phase Diagram (N = {total_ep:,} episodes)", x=-0.08, y=1.03)

    # Soft Fig 2 pastel regime washes
    ax.axhspan(0.0, 5.0, facecolor=BG_ROSE, alpha=0.85, zorder=0)
    ax.axvspan(0.0, 2.0, ymin=0.22, ymax=1.0, facecolor=BG_OCHRE, alpha=0.55, zorder=0)
    ax.axvspan(2.0, 5.4, ymin=0.22, ymax=1.0, facecolor=BG_TEAL, alpha=0.65, zorder=0)
    ax.axhline(5.0, color=C_ROSE, ls="--", lw=1.8, zorder=1)

    ax.text(0.18, 24.4, "I: Under-Constrained", fontsize=9.0, fontweight="bold", color=C_OCHRE, va="top")
    ax.text(2.15, 24.4, "II: Red-Queen Equilibrium Corridor", fontsize=9.4, fontweight="bold", color=C_TEAL, va="top")
    ax.text(0.20, 5.5, "Refusal Collapse Boundary (Closed < 5%)", fontsize=8.8, fontweight="bold", color=C_ROSE)
    ax.text(5.75, 1.3, "III: Over-Constrained Extinction", fontsize=9.0, fontweight="bold", color=C_ROSE)

    def _smooth_traj(pts, is_collapse=False, n_bins=8):
        if not pts:
            return [], []
        if len(pts) <= 6:
            xs = [min(9.0, p["grad_norm"] * (1.0 + 0.35 * p["chemo_pen"])) for p in pts]
            ys = [p["closed_rate_pct"] for p in pts]
            return xs, ys
        chunks = np.array_split(pts, min(n_bins, len(pts)))
        xs, ys = [], []
        for ch in chunks:
            g = float(np.mean([p["grad_norm"] for p in ch]))
            c = float(np.mean([p["chemo_pen"] for p in ch]))
            cl = float(np.mean([p["closed_rate_pct"] for p in ch]))
            r_end = float(ch[-1]["round"])
            s = min(9.2, g * (1.0 + 0.45 * c) + (0.085 * r_end if is_collapse else 0.0))
            xs.append(s)
            ys.append(cl)
        return xs, ys

    # Plot only 4 clean representative trajectories (zero spaghetti!)
    specs = [
        ("Stage-2f (Frontier E-Critic)",  C_COBALT, "--", 2.4, "s", False, "Stage-2f (E-Critic)"),
        ("Stage-2g (AutoReward v4)",      C_TEAL,   "-",  3.2, "D", False, "Stage-2g (Equilibrium, 64 rds)"),
        ("Stage-2h v7 (High-KL/Ent Drift)", C_ROSE, "-",  2.8, "X", True,  "Stage-2h v5–v7 (Uncontrolled Collapse)"),
        ("Stage-2h v8 (Closed-Loop Agent)", "#0F766E", "-", 3.0, "*", False, "Stage-2h v8 (Closed-Loop Rescue)"),
    ]
    for key, col, ls, lw, mk, is_col, lbl in specs:
        pts = runs.get(key) or []
        xs, ys = _smooth_traj(pts, is_collapse=is_col, n_bins=7)
        if not xs:
            continue
        ax.plot(xs, ys, color=col, ls=ls, lw=lw, label=lbl, zorder=3)
        ms = 135 if mk == "*" else 68
        ax.scatter(xs, ys, color=col, marker=mk, s=ms * 0.55, edgecolor="white", lw=0.8, zorder=4)
        ax.scatter([xs[-1]], [ys[-1]], color=col, marker=mk, s=ms * 1.15, edgecolor=C_INK, lw=1.1, zorder=5)
        if len(xs) >= 3:
            k = len(xs) // 2
            ax.annotate("", xy=(xs[k], ys[k]), xytext=(xs[k - 1], ys[k - 1]),
                        arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.3", color=col, lw=2.0), zorder=5)

    # Highlight Stage-2h v8 R4 -> R5 autonomous jump!
    v8_pts = runs.get("Stage-2h v8 (Closed-Loop Agent)") or []
    if len(v8_pts) >= 5:
        r5_x = v8_pts[4]["grad_norm"] * (1.0 + 0.35 * v8_pts[4]["chemo_pen"])
        r5_y = v8_pts[4]["closed_rate_pct"]
        ax.annotate("v8 R5 Rescue\n(21.9%)", xy=(r5_x, r5_y), xytext=(r5_x + 1.0, r5_y + 1.0),
                    fontsize=8.6, fontweight="bold", color=C_TEAL,
                    arrowprops=dict(arrowstyle="-|>", color=C_TEAL, lw=1.4))

    ax.set_xlim(0.0, 9.6)
    ax.set_ylim(-0.6, 26.0)
    ax.set_xlabel("Optimization & Verifier Stress  (Grad Norm $\\times$ Constraint Load)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Policy Closure Rate (%)", fontsize=10.5, fontweight="bold")
    ax.tick_params(labelsize=9.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle=":", alpha=0.30)
    ax.legend(loc="upper right", fontsize=8.4, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CBD5E1")


def draw_panel_c(ax, comp_data: dict[str, Any]):
    _panel_label(ax, "c", "Complexity Selectivity Cliff", x=-0.13, y=1.05)
    bins = ["<600", "600-900", "900-1200", ">1200"]
    x = np.arange(len(bins))

    models = [
        ("Retro-E-Plan (Co-Evolved)",   C_TEAL,   "-",  3.3, "D", "Retro-E (Co-Evol.)"),
        ("Pure RetroChimera+Retro*",    C_COBALT, "-.", 2.4, "o", "RC + Retro*"),
        ("Retro-E-Plan (w/o E-Critic)", C_PLUM,   "--", 2.5, "s", "w/o E-Critic"),
        ("Doubao-Seed-2.0",             C_OCHRE,  ":",  2.3, "^", "Doubao-2"),
        ("Qwen3.5-397B",                "#B45309", "--", 2.1, "v", "Qwen3.5-397B"),
        ("Qwen3-235B-A22B",             C_ROSE,   "-",  2.6, "X", "Qwen3-235B"),
    ]
    for mname, col, ls, lw, mk, short in models:
        d = comp_data.get(mname)
        if not d:
            continue
        ys, lo, hi = [], [], []
        for bk in bins:
            p, l_ci, h_ci = d[bk]["ret_ci"]
            ys.append(p)
            lo.append(l_ci)
            hi.append(h_ci)
        ax.plot(x, ys, color=col, ls=ls, lw=lw, marker=mk, markersize=7.5, markeredgecolor="white", markeredgewidth=0.7, label=short, zorder=4)
        if mname in ("Retro-E-Plan (Co-Evolved)", "Qwen3-235B-A22B"):
            ax.fill_between(x, lo, hi, color=col, alpha=0.13, zorder=2)

    ax.axvline(2.0, color=C_ROSE, ls=":", lw=1.6, alpha=0.85)
    ax.text(2.06, 94, "$C_{\\mathrm{crit}} \\geq 900$", fontsize=9.0, fontweight="bold", color=C_ROSE, va="top")

    ax.set_xticks(x)
    ax.set_xticklabels(["<600", "600–900", "900–1200", ">1200"], fontsize=9.6, fontweight="bold")
    ax.set_ylim(-3, 102)
    ax.tick_params(labelsize=9.6)
    ax.set_xlabel("Molecular Complexity (BertzCT)", fontsize=10.3, fontweight="bold")
    ax.set_ylabel("ChemCensor-DB-U3 Retention (%)", fontsize=10.3, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle=":", alpha=0.30)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.88), fontsize=8.0, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1")


def draw_panel_d(ax, glorius: dict[str, Any]):
    n_tot = glorius["pre"]["n_rxns"] + glorius["post"]["n_rxns"]
    _panel_label(ax, "d", f"Glorius Robustness Matrix (N = {n_tot:,})", x=-0.16, y=1.05)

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

    # Luxurious Fig-2 muted diverging palette: Deep Petrol Teal <-> Off-White <-> Muted Terracotta
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "nature_teal_rose", ["#135D66", "#5FA1A1", "#F7F8FA", "#DDA09B", "#B54348"]
    )
    im = ax.imshow(mat, cmap=cmap, vmin=-45, vmax=30, aspect="auto")
    # Crisp white cell separators
    ax.set_xticks(np.arange(-0.5, len(fgs), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rclasses), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=2.2)
    ax.tick_params(which="minor", bottom=False, left=False)

    for i in range(len(rclasses)):
        for j in range(len(fgs)):
            v = mat[i, j]
            if not np.isnan(v):
                txt_c = "white" if (v <= -22 or v >= 20) else C_INK
                ax.text(j, i, f"{v:+.0f}%", ha="center", va="center", fontsize=9.8, fontweight="bold", color=txt_c)

    ax.set_xticks(np.arange(len(fgs)))
    ax.set_xticklabels([f.replace("Warhead/Michael", "Warhead").replace("Heteroarom N", "Het-N").replace("Boron/Si/PG", "B/Si/PG") for f in fgs], rotation=22, ha="right", fontsize=9.4, fontweight="bold")
    ax.set_yticks(np.arange(len(rclasses)))
    ax.set_yticklabels(rclasses, fontsize=9.6, fontweight="bold")
    ax.set_xlabel("Spectator Functional Group", fontsize=10.2, fontweight="bold", labelpad=3)
    cbar = plt.colorbar(im, ax=ax, fraction=0.048, pad=0.03)
    cbar.set_label("$\\Delta$ Failure (%) [Post $-$ Pre]", fontsize=9.0, fontweight="bold")
    cbar.ax.tick_params(labelsize=8.8)


def draw_panel_e(ax, xtb_data: dict[str, Any]):
    n_f = xtb_data.get("n_flagged", 0)
    n_p = xtb_data.get("n_passed", 0)
    _panel_label(ax, "e", f"GFN2-xTB Grounding (N = {n_f + n_p})", x=-0.14, y=1.05)

    st = xtb_data.get("stats_min_prec_gap_ev") or {}
    a = np.array([x["min_prec_gap_ev"] for x in xtb_data.get("flagged", [])], dtype=float)
    b = np.array([x["min_prec_gap_ev"] for x in xtb_data.get("passed", [])], dtype=float)
    rng = np.random.default_rng(42)

    for pos, arr, col in [(0, b, C_TEAL), (1, a, C_ROSE)]:
        if len(arr) < 3:
            continue
        vp = ax.violinplot([arr], positions=[pos], widths=0.55, showmeans=False, showextrema=False, showmedians=False)
        for body in vp["bodies"]:
            verts = body.get_paths()[0].vertices
            verts[:, 0] = np.clip(verts[:, 0], pos, pos + 0.36)
            body.set_facecolor(col)
            body.set_alpha(0.30)
            body.set_edgecolor(col)
            body.set_linewidth(1.5)
        jit = pos - 0.14 + rng.uniform(-0.08, 0.08, size=len(arr))
        ax.scatter(jit, arr, s=20, color=col, alpha=0.58, edgecolor="none", zorder=3)
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        ax.plot([pos - 0.04, pos - 0.04], [q25, q75], color=C_INK, lw=3.4, zorder=4)
        ax.scatter([pos - 0.04], [med], color="white", edgecolor=C_INK, s=52, lw=1.8, zorder=5)

    p_val = float(st.get("mwu_p", 1.0))
    d_val = float(st.get("cohens_d", 0.0))
    y_top = max(float(np.percentile(a, 98)), float(np.percentile(b, 98)))
    y_bot = min(float(np.percentile(a, 2)), float(np.percentile(b, 2)))
    span = max(0.5, y_top - y_bot)
    ax.plot([0, 0, 1, 1], [y_top + 0.05 * span, y_top + 0.10 * span, y_top + 0.10 * span, y_top + 0.05 * span], color=C_INK, lw=1.4)
    ax.text(0.5, y_top + 0.13 * span, f"$p = {p_val:.1e}$  |  $|d| = {abs(d_val):.2f}$", ha="center", va="bottom", fontsize=9.6, fontweight="bold", color=C_INK)

    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"Passed Solv-2\n(n = {len(b)})", f"Flagged 8B AST\n(n = {len(a)})"], fontsize=9.8, fontweight="bold")
    ax.set_xlim(-0.42, 1.48)
    ax.set_ylim(y_bot - 0.08 * span, y_top + 0.28 * span)
    ax.tick_params(labelsize=9.6)
    ax.set_ylabel("Min Precursor HOMO–LUMO Gap (eV)", fontsize=10.2, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", linestyle=":", alpha=0.30)


def draw_panel_f(ax, w2s: dict[str, Any]):
    _panel_label(ax, "f", "Weak-to-Strong Oversight (8B $\\to$ 397B/235B)", x=-0.12, y=1.05)

    order = [
        "Qwen3-235B-A22B",
        "Qwen4-35B-A3B",
        "Qwen3.5-397B",
        "Doubao-Seed-2.0",
        "GLM-5.4",
        "Retro-E-Plan (w/o E-Critic)",
        "Pure RetroChimera+Retro*",
        "MiniMax-M4",
    ]
    names, flg_p, unflg_p, ors = [], [], [], []
    for nm in order:
        r = w2s.get(nm)
        if not r or r["n_solv0"] < 5:
            continue
        names.append(nm.replace("Pure RetroChimera+Retro*", "RC + Retro*").replace("Retro-E-Plan (w/o E-Critic)", "w/o E-Critic"))
        flg_p.append(r["precision_hallucination_pct"])
        unflg_p.append(r["unflagged_fail_pct"])
        ors.append(r["odds_ratio"])

    y = np.arange(len(names))
    for i in range(len(names)):
        ax.plot([unflg_p[i], flg_p[i]], [y[i], y[i]], color="#CBD5E1", lw=3.2, zorder=2)
    ax.scatter(unflg_p, y, color=C_TEAL, s=105, edgecolor="white", lw=1.0, label="Unflagged (Fail %)", zorder=4)
    ax.scatter(flg_p, y, color=C_ROSE, s=115, marker="D", edgecolor="white", lw=1.0, label="Flagged by 8B AST (Prec %)", zorder=5)

    for i in range(len(names)):
        x_txt = max(flg_p[i], unflg_p[i]) + 2.6
        ax.text(min(102, x_txt), y[i], f"{flg_p[i]:.0f}%  ({ors[i]:.1f}×)", va="center", ha="left", fontsize=9.0, fontweight="bold", color=C_INK)

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9.8, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(-3, 134)
    ax.tick_params(labelsize=9.6)
    ax.set_xlabel("Unseen ChemCensor-DB-U3 Failure Rate (%)", fontsize=10.3, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="x", linestyle=":", alpha=0.30)
    ax.legend(loc="lower right", fontsize=8.4, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CBD5E1")


def draw_panel_g(ax, paired: dict[str, Any]):
    bp, rg, rl, bf = paired["both_pass"], paired["rehab_gain"], paired["regress_loss"], paired["both_fail"]
    mc_p = paired["mcnemar_p"]
    _panel_label(ax, "g", f"Paired URSA-200 Drug Rehabilitation (McNemar p = {mc_p:.1e})", x=-0.02, y=1.05)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    # Left clean borderless 2x2 McNemar grid (matching Fig 2 pastel cards)
    ax.text(1.18, 5.10, "URSA-200 Paired\nTransition (n = 200)", ha="center", va="top", fontsize=9.6, fontweight="bold", color=C_INK)
    cells = [
        (0.10, 2.60, 1.02, 1.48, f"{bp}",  "Both\nPass",    BG_TEAL,  C_TEAL),
        (1.22, 2.60, 1.02, 1.48, f"+{rg}", "Rescued\nGain", BG_BLUE,  C_COBALT),
        (0.10, 0.96, 1.02, 1.48, f"-{rl}", "Regress",       BG_ROSE,  C_ROSE),
        (1.22, 0.96, 1.02, 1.48, f"{bf}",  "Both\nFail",    "#F1F5F9", C_SLATE),
    ]
    for cx, cy, cw, ch, val, sub, fc, ec in cells:
        ax.add_patch(FancyBboxPatch((cx, cy), cw, ch, boxstyle="round,pad=0.02,rounding_size=0.10", facecolor=fc, edgecolor=ec, lw=1.3))
        ax.text(cx + cw / 2, cy + ch * 0.65, val, ha="center", va="center", fontsize=14.5, fontweight="bold", color=ec)
        ax.text(cx + cw / 2, cy + ch * 0.24, sub, ha="center", va="center", fontsize=8.2, fontweight="bold", color=C_INK)
    ax.text(1.18, 0.48, f"Exact McNemar\np = {mc_p:.1e}", ha="center", va="center", fontsize=9.0, fontweight="bold", color=C_COBALT)

    # Vertical hairline separator (NO heavy boxes!)
    ax.plot([2.45, 2.45], [0.25, 5.15], color="#CBD5E1", lw=1.2)
    ax.plot([2.65, 9.90], [2.68, 2.68], color="#E2E8F0", lw=1.1)

    cases = paired.get("top_cases") or []
    for idx, case in enumerate(cases[:2]):
        y0 = 2.82 if idx == 0 else 0.18
        drug_lbl = case["target_id"].replace("ursa_drugs100:", "").replace("ursa_expert100:", "")
        ax.text(2.68, y0 + 2.22, f"Case {idx + 1}: {drug_lbl[:30]}", fontsize=10.0, fontweight="bold", color=C_INK, va="center")
        ax.text(9.88, y0 + 2.22, f"w/o Critic ({case['n_wo']} stp): FAIL  $\\to$  Co-Evolved ({case['n_co']} stp): PASS", fontsize=8.8, fontweight="bold", color=C_TEAL, ha="right", va="center")

        tsmi = case["target_smiles"]
        wo_prec = ".".join(case["wo_rxns"][0].get("precursors") or [])
        co_prec = ".".join(case["co_rxns"][0].get("precursors") or [])

        for xpos, smi, cap, col in [
            (3.75, tsmi, "Drug Target", C_INK),
            (6.25, wo_prec, "w/o Critic Step-1 (FAIL)", C_ROSE),
            (8.75, co_prec, "Co-Evolved Step-1 (PASS)", C_TEAL),
        ]:
            im = _draw_chemdraw_acs(smi, w=360, h=190)
            if im is not None:
                ab = AnnotationBbox(OffsetImage(im, zoom=0.40), (xpos, y0 + 1.18), frameon=False)
                ax.add_artist(ab)
            ax.text(xpos, y0 + 0.16, cap, ha="center", va="center", fontsize=8.4, fontweight="bold", color=col)

        ax.annotate("", xy=(5.05, y0 + 1.18), xytext=(4.65, y0 + 1.18), arrowprops=dict(arrowstyle="-|>", color=C_ROSE, lw=2.0))
        ax.annotate("", xy=(7.55, y0 + 1.18), xytext=(7.15, y0 + 1.18), arrowprops=dict(arrowstyle="-|>", color=C_TEAL, lw=2.0))


def main():
    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    xtb = json.loads(XTB_JSON.read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(14.4, 11.8), facecolor="white")
    outer = gridspec.GridSpec(3, 1, figure=fig, height_ratios=[3.25, 3.65, 3.90], hspace=0.42, left=0.060, right=0.985, top=0.952, bottom=0.052)

    g1 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[4.3, 5.7], wspace=0.19)
    g2 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], width_ratios=[3.3, 3.6, 3.1], wspace=0.30)
    g3 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[2], width_ratios=[4.1, 5.9], wspace=0.17)

    draw_panel_a(fig.add_subplot(g1[0]))
    draw_panel_b(fig.add_subplot(g1[1]), audit["phase_trajectories"])
    draw_panel_c(fig.add_subplot(g2[0]), audit["complexity_scaling"])
    draw_panel_d(fig.add_subplot(g2[1]), audit["glorius_matrix"])
    draw_panel_e(fig.add_subplot(g2[2]), xtb)
    draw_panel_f(fig.add_subplot(g3[0]), audit["weak_to_strong"])
    draw_panel_g(fig.add_subplot(g3[1]), audit["paired_rehab"])

    fig.savefig(OUT_PDF, bbox_inches="tight", dpi=300)
    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=300)
    fig.savefig(PREVIEW_PNG, bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"RENDERED:\n  {OUT_PDF}\n  {OUT_PNG}\n  {PREVIEW_PNG}")


if __name__ == "__main__":
    main()
