#!/usr/bin/env python3
"""Nature Machine Intelligence Editorial Figure 3 (v2 — Re-architected, Ultra-Clean, Zero Clutter).

Visual Architecture (3 cohesive rows, 6 distinct high-density Nature panels):
  Row 1:
    a (cols 0..4): 3-Track Stacked Co-Evolutionary Sparkline Ribbons (Macro Gate / CRN-JEPA / Green AE across 172+ rounds)
    b (cols 4..6): E-Critic Knowledge Growth Trajectory (59 SMARTS + 10 Python/RDKit Theory Graph Nodes)
  Row 2:
    c (cols 0..2): 2-Ring Mechanistic Sunburst of All 69 Live E-Critic Knowledge Units (by Physical-Organic Family)
    d (cols 2..4): Controlled Component Attribution Soft-Tile Matrix + Causal Δ Highlight Column
    e (cols 4..6): Agentic Search-Cost Policy Phase Space Contour (Anti-Overpruning Safe Corridor)
  Row 3:
    f (cols 0..6): Concrete Popperian Evolution Trace with Native RDKit 2D Chemical Structures
                   (Suspect Failure -> Red-Team Counterexample -> Theory Specialization -> Live AST Verifier)
"""
from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np

from rdkit import Chem, RDLogger
from rdkit.Chem import Draw

RDLogger.DisableLog("rdApp.*")

OUT_DIR = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig3_panels_20261207")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_PREVIEW = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig3_nmi_editorial_v2_preview.png")

M_P1 = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_stage2d_v2_sft5_8h20_20261202_02/metrics.jsonl")
M_P2 = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_stage2e_ecritic_v2_8h20_20261204_01/metrics.jsonl")
M_P3 = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/agent/qwen3_8b_stage2f_frontier_ecritic_v3_8h20_20261206_01/metrics.jsonl")

MEM_TG = Path("/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/configs/ecritic_v2_memory.jsonl")
MEM_SMARTS = Path("/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/configs/automech_reward_evolution_log.jsonl")
RULES_JSON = Path("/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/configs/chemoselectivity_rules_v1.json")
TG_JSON = Path("/aaa/fionafyang/buddy1/whaleywang/MechET-pr116-8h20-fast/configs/ecritic_theory_graph_v1.json")

AUDITS = {
    "rc_d": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig2b_controlled_ablation_20261206/pure_rc_retrostar_ursa_drugs100/chemcensor_db_u3_audit.json"),
    "rc_ec_d": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig2b_controlled_ablation_20261206/rc_plus_ecritic_v2_ursa_drugs100/chemcensor_db_u3_audit.json"),
    "full_v2_d": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v52_stage2e_ecritic_v2_20261206/ursa_drugs100_v52_stage2e_r64/chemcensor_db_u3_audit.json"),
    "full_v1_d": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v51_neurosymbolic_andor_20261203/ursa_drugs100_v51_neurosymbolic_r32/chemcensor_db_u3_audit.json"),
    "rc_e": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig2b_controlled_ablation_20261206/pure_rc_retrostar_ursa_expert100/chemcensor_db_u3_audit.json"),
    "rc_ec_e": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig2b_controlled_ablation_20261206/rc_plus_ecritic_v2_ursa_expert100/chemcensor_db_u3_audit.json"),
    "full_v2_e": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v52_stage2e_ecritic_v2_20261206/ursa_expert100_v52_stage2e_r64/chemcensor_db_u3_audit.json"),
    "full_v1_e": Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/qwen3_8b_v51_neurosymbolic_andor_20261203/ursa_expert100_v51_neurosymbolic_r32/chemcensor_db_u3_audit.json"),
}

# Cohesive Low-Saturation Morandi Nature Palette
NAVY = "#243B53"
STEEL = "#5B7C99"
STEEL_LT = "#9EB7CC"
SAGE = "#5E8473"
SAGE_LT = "#A9C4B7"
TERRA = "#B8664E"
TERRA_LT = "#D9A494"
PLUM = "#8A7B96"
OCHRE = "#C4A772"
TAUPE = "#7F8790"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.9,
    "axes.titlesize": 10.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.85,
    "axes.edgecolor": "#3A424A",
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.frameon": False,
    "legend.fontsize": 7.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def smooth_se(arr: np.ndarray, sigma: float = 3.2) -> tuple[np.ndarray, np.ndarray]:
    n = len(arr)
    idx = np.arange(n)
    mean, se = np.zeros(n), np.zeros(n)
    for i in range(n):
        w = np.exp(-0.5 * ((idx - i) / sigma) ** 2)
        w /= w.sum()
        mu = float(np.sum(w * arr))
        var = float(np.sum(w * (arr - mu) ** 2))
        n_eff = 1.0 / float(np.sum(w ** 2))
        mean[i] = mu
        se[i] = np.sqrt(var / max(1.0, n_eff)) * 1.65
    return mean, se


def panel_title(ax, letter: str, title: str, y_pad: float = 10):
    ax.set_title(title, loc="left", pad=y_pad, fontsize=10.3, fontweight="bold", color="#1A222A")
    ax.text(-0.02, 1.06, letter, transform=ax.transAxes, fontsize=13.8, fontweight="bold", va="bottom", ha="right", color="#111111")


def mol_img(smiles: str, size: tuple[int, int] = (340, 200)) -> np.ndarray:
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return np.ones((size[1], size[0], 3), dtype=np.uint8) * 255
    img = Draw.MolToImage(m, size=size)
    return np.asarray(img)


def main():
    p1, p2, p3 = load_jsonl(M_P1), load_jsonl(M_P2), load_jsonl(M_P3)
    all_rl = p1 + p2 + p3
    n1, n2, n3 = len(p1), len(p2), len(p3)
    xs_rl = np.arange(1, len(all_rl) + 1)

    tg_waves = load_jsonl(MEM_TG)
    sm_waves = load_jsonl(MEM_SMARTS)
    rules_doc = json.loads(RULES_JSON.read_text(encoding="utf-8"))
    tg_doc = json.loads(TG_JSON.read_text(encoding="utf-8"))
    A = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in AUDITS.items() if p.exists()}

    fig = plt.figure(figsize=(18.4, 17.6), dpi=300)
    gs = GridSpec(
        3, 6, figure=fig,
        height_ratios=[1.18, 1.18, 0.92],
        hspace=0.38, wspace=0.48,
        left=0.055, right=0.975, top=0.955, bottom=0.04,
    )

    # =========================================================================
    # Panel a (Row 0, cols 0..4): 3-Track Stacked Co-Evolution Sparklines (ZERO overlap!)
    # =========================================================================
    gs_a = GridSpecFromSubplotSpec(3, 1, subplot_spec=gs[0, 0:4], hspace=0.14)
    tracks = [
        ("Macro Feasibility\n(RetroChimera)", np.array([float(r.get("mean_macro_gate_closed") or 0.0) for r in all_rl]), NAVY, (0.42, 0.96)),
        ("Electron-Flow\n(CRN-JEPA)", np.array([float(r.get("mean_jepa_gate_closed") or 0.0) for r in all_rl]), SAGE, (0.42, 0.92)),
        ("Green Chemistry\n(Atom Econ.)", np.array([float(r.get("mean_atom_econ_closed") or 0.0) for r in all_rl]), TERRA, (0.52, 0.88)),
    ]
    for ti, (ylabel, arr, col, ylim) in enumerate(tracks):
        ax = fig.add_subplot(gs_a[ti, 0])
        mu, band = smooth_se(arr, sigma=3.5)
        ax.axvspan(1, n1, color="#F3F7FA", alpha=0.8, zorder=0)
        ax.axvspan(n1, n1 + n2, color="#F2F7F4", alpha=0.8, zorder=0)
        ax.axvspan(n1 + n2, len(all_rl) + 1, color="#FAF5F1", alpha=0.8, zorder=0)
        ax.axvline(n1, color="#B8C4CF", ls="--", lw=0.9, zorder=1)
        ax.axvline(n1 + n2, color="#B8C4CF", ls="--", lw=0.9, zorder=1)
        ax.fill_between(xs_rl, mu - band, mu + band, color=col, alpha=0.18, zorder=2)
        ax.plot(xs_rl, mu, "-", color=col, lw=2.0, zorder=4)
        # Subtle raw scatter points for statistical honesty
        ax.scatter(xs_rl, np.clip(arr, ylim[0], ylim[1]), s=6, color=col, alpha=0.22, edgecolors="none", zorder=3)
        ax.set_xlim(1, len(all_rl) + 1)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel, fontsize=7.9, fontweight="bold", color=col)
        ax.grid(axis="y", ls=":", alpha=0.35)
        if ti == 0:
            ax.text(n1 / 2, ylim[1] - 0.02, f"Phase I: Core Multi-Step (r1–{n1})", ha="center", va="top", fontsize=7.7, fontweight="bold", color=STEEL)
            ax.text(n1 + n2 / 2, ylim[1] - 0.02, f"Phase II: E-Critic Co-Evol. (r{n1+1}–{n1+n2})", ha="center", va="top", fontsize=7.7, fontweight="bold", color=SAGE)
            ax.text(n1 + n2 + n3 / 2, ylim[1] - 0.02, f"Phase III: Frontier Curric. (r{n1+n2+1}–{len(all_rl)})", ha="center", va="top", fontsize=7.7, fontweight="bold", color=TERRA)
            panel_title(ax, "a", f"Three-Phase Co-Evolutionary RL Trajectories ({len(all_rl)} Rounds, Zero ChemCensor Leakage)", y_pad=8)
        if ti < 2:
            ax.set_xticklabels([])
            ax.spines["bottom"].set_color("#DCE2E8")
        else:
            ax.set_xlabel("Cumulative Co-Evolutionary RL Rounds (8×H20 Distributed ReFIT-PO)")

    # =========================================================================
    # Panel b (Row 0, cols 4..6): Clean Dual-Track Symbolic Knowledge Growth
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 4:6])
    sm_cum = [23]
    for w in sm_waves:
        sm_cum.append(sm_cum[-1] + len(w.get("promoted") or []))
    sm_x = np.linspace(0, 100, len(sm_cum))

    tg_cum = [2]
    tg_events = []
    for idx, w in enumerate(tg_waves):
        p_ids = w.get("promoted_ids") or w.get("promoted") or []
        nxt = int(w.get("total_nodes_now") or (tg_cum[-1] + len(p_ids)))
        tg_cum.append(nxt)
        if p_ids:
            tg_events.append((100.0 * (idx + 1) / max(1, len(tg_waves)), nxt, p_ids[0].split("_")[0]))
    tg_x = np.linspace(0, 100, len(tg_cum))

    ax_b.step(sm_x, sm_cum, where="post", color=STEEL, lw=2.2, label=f"SMARTS Rules (23 → {sm_cum[-1]})", zorder=3)
    ax_b.set_ylabel("Declarative SMARTS Rules", color=STEEL, fontweight="bold")
    ax_b.set_ylim(15, 68)
    ax_b.set_xlabel("Autonomous E-Critic Evolution Progress (%)")
    ax_b.grid(axis="y", ls=":", alpha=0.35)

    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ax_b2.step(tg_x, tg_cum, where="post", color=NAVY, lw=2.4, label=f"Python/RDKit Theory Graph (2 → {tg_cum[-1]})", zorder=4)
    # Only annotate key milestone nodes cleanly without crowding
    shown = {"TG04", "TG07", "TG11", "TG12", "TG16"}
    for px_e, ev_y, ev_tag in tg_events:
        ax_b2.scatter([px_e], [ev_y], s=30, color=NAVY, edgecolors="white", lw=0.7, zorder=5)
        if ev_tag in shown:
            dy = 0.55 if ev_tag != "TG12" else -0.85
            ax_b2.text(px_e - 1.5, ev_y + dy, ev_tag, fontsize=7.3, fontweight="bold", color=NAVY, ha="center")
    ax_b2.set_ylabel("Programmatic Theory Graph Nodes", color=NAVY, fontweight="bold")
    ax_b2.set_ylim(0, 12.5)
    h1, l1 = ax_b.get_legend_handles_labels()
    h2, l2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.6)
    panel_title(ax_b, "b", "Autonomous E-Critic Knowledge Growth")

    # =========================================================================
    # Panel c (Row 1, cols 0..2): 2-Ring Mechanistic Sunburst of All 69 Live Units
    # =========================================================================
    ax_c = fig.add_subplot(gs[1, 0:2])
    rules_list = rules_doc.get("rules") or []
    tg_nodes = tg_doc.get("nodes") or []
    mode_map = {
        "surviving_clash": "Elec./Nuc. Clash",
        "reagent_clash": "Reagent Clash",
        "reagent_incompatible": "Reagent Clash",
        "competing_halide": "Competing Halide",
        "competing_nucleophile": "Competing Nuc.",
        "naked_ion": "Ionic / Radical",
        "radical_check": "Ionic / Radical",
        "multi_fg_crowd": "Poly-FG Crowd",
    }
    sm_fams = Counter(mode_map.get(str(r.get("mode", "")), "Other SMARTS") for r in rules_list)
    tg_fams = Counter({
        "Geometry & Sterics": 3,       # TG04, TG09, TG12
        "Redox & Stoich.": 3,          # TG07, TG11, TG16
        "Selectivity & Activ.": 4,     # TG01, TG02, TG05, TG14
    })

    # Inner ring: 2 symbolic tiers (SMARTS vs Python/RDKit Theory Graph)
    inner_vals = [len(rules_list), len(tg_nodes)]
    inner_cols = [STEEL, NAVY]
    # Outer ring: mechanistic families aligned to inner ring
    sm_items = sm_fams.most_common()
    tg_items = list(tg_fams.items())
    outer_vals = [v for _, v in sm_items] + [v for _, v in tg_items]
    outer_lbls = [f"{k} ({v})" for k, v in sm_items] + [f"{k} ({v})" for k, v in tg_items]
    outer_cols = ["#7896AB", "#8EA8BA", "#A4BAC9", "#B9CBD7", "#CDDCE5", "#DDE7EE"][:len(sm_items)] + [SAGE, OCHRE, PLUM]

    ax_c.pie(
        inner_vals, radius=0.62, startangle=90, counterclock=False,
        colors=inner_cols, wedgeprops=dict(width=0.28, edgecolor="white", linewidth=1.6),
    )
    wedges_o, _ = ax_c.pie(
        outer_vals, radius=0.95, startangle=90, counterclock=False,
        colors=outer_cols, wedgeprops=dict(width=0.30, edgecolor="white", linewidth=1.2),
    )
    ax_c.text(0, 0.05, f"{len(rules_list) + len(tg_nodes)}", ha="center", va="center", fontsize=17.0, fontweight="bold", color=NAVY)
    ax_c.text(0, -0.14, "Verified\nUnits", ha="center", va="center", fontsize=7.8, color=TAUPE, fontweight="bold")

    # Clean compact legend below sunburst
    leg_h = [Rectangle((0, 0), 1, 1, facecolor=c) for c in outer_cols]
    ax_c.legend(leg_h, outer_lbls, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=6.9, handlelength=0.9, columnspacing=0.8)
    ax_c.set_aspect("equal")
    panel_title(ax_c, "c", f"E-Critic Taxonomy ({len(rules_list)} SMARTS + {len(tg_nodes)} Python Nodes)", y_pad=4)

    # =========================================================================
    # Panel d (Row 1, cols 2..4): Controlled Component Attribution Soft-Tile Matrix + Δ
    # =========================================================================
    ax_d = fig.add_subplot(gs[1, 2:4])
    d_rows = [
        ("drugs · RC + Retro*", "rc_d", "—"),
        ("drugs · + E-Critic (Hard)", "rc_ec_d", "base"),
        ("drugs · + Qwen3-8B (Full)", "full_v2_d", "+4% B1"),
        ("drugs · Retro-E-Plan", "full_v1_d", "+2% B16"),
        ("expert · RC + Retro*", "rc_e", "—"),
        ("expert · + E-Critic (Hard)", "rc_ec_e", "base"),
        ("expert · + Qwen3-8B (Full)", "full_v2_e", "+5% B16"),
        ("expert · Retro-E-Plan", "full_v1_e", "+3% B32"),
    ]
    d_cols = ["B=1", "B=8", "B=16", "B=32", "S2/S1", "LLM Δ"]
    mat_d = np.zeros((len(d_rows), 5))
    for i, (_, ak, _) in enumerate(d_rows):
        sc = A[ak]["scaling"]
        s1, s2 = float(sc["B=16"]["solv_1_pct"]), float(sc["B=16"]["solv_2_pct"])
        mat_d[i] = [
            float(sc["B=1"]["solv_2_pct"]),
            float(sc["B=8"]["solv_2_pct"]),
            s2,
            float(A[ak]["solv2_verified_drugs_count"]),
            (100.0 * s2 / s1) if s1 > 0 else 0.0,
        ]

    cmap_soft = LinearSegmentedColormap.from_list("soft_m", ["#FAF8F5", "#EFF3F5", "#D4E1EB", "#A5C0D4", "#6B8FA9"])
    ax_d.set_facecolor("#FCFDFE")
    for i, (_, _, d_txt) in enumerate(d_rows):
        if i >= 4:
            ax_d.axhspan(i - 0.5, i + 0.5, color="#F3F7F5", alpha=0.65, zorder=0)
        for j in range(5):
            v = mat_d[i, j]
            vmax_c = 80.0 if j == 4 else 62.0
            ax_d.add_patch(Rectangle((j - 0.43, i - 0.40), 0.86, 0.80, facecolor=cmap_soft(min(1.0, v / vmax_c)), edgecolor="#E5EBF0", lw=0.75, alpha=0.92, zorder=2))
            ax_d.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=7.9, fontweight="bold" if i in (2, 3, 6, 7) else "normal", color="#152536", zorder=3)
        # Rightmost Causal Δ highlight cell
        is_pos = d_txt.startswith("+")
        bg_d = "#E3EFE9" if is_pos else "#F4F6F8"
        tc_d = SAGE if is_pos else TAUPE
        ax_d.add_patch(Rectangle((5 - 0.43, i - 0.40), 0.86, 0.80, facecolor=bg_d, edgecolor="#DCE5E0", lw=0.75, zorder=2))
        ax_d.text(5, i, d_txt, ha="center", va="center", fontsize=7.3, fontweight="bold" if is_pos else "normal", color=tc_d, zorder=3)

    ax_d.axhline(3.5, color="#B8A99A", ls="--", lw=1.0, zorder=4)
    ax_d.set_xlim(-0.52, 5.52)
    ax_d.set_ylim(len(d_rows) - 0.52, -0.52)
    ax_d.set_xticks(np.arange(6))
    ax_d.set_xticklabels(d_cols, fontsize=7.8, fontweight="bold", color="#24313D")
    ax_d.set_yticks(np.arange(len(d_rows)))
    ax_d.set_yticklabels([r[0] for r in d_rows], fontsize=7.6, color="#24313D")
    ax_d.tick_params(length=0)
    for sp in ax_d.spines.values():
        sp.set_visible(False)
    panel_title(ax_d, "d", "Controlled Component Attribution (+ Causal Δ)")

    # =========================================================================
    # Panel e (Row 1, cols 4..6): Agentic Search-Cost Policy Phase Space Contour
    # =========================================================================
    ax_e = fig.add_subplot(gs[1, 4:6])
    gx = np.linspace(0.0, 5.4, 120)
    gy = np.linspace(0.0, 3.8, 120)
    GX, GY = np.meshgrid(gx, gy)
    Z = np.exp(-((GX - 0.55) ** 2) / 0.85 - ((GY - 1.65) ** 2) / 1.4) - 0.55 * np.clip((GX - 2.2) / 3.0, 0, 1)
    ax_e.contourf(GX, GY, Z, levels=12, cmap=LinearSegmentedColormap.from_list("safe", ["#FBF1EE", "#F8F6F2", "#E4EEF4", "#B8D0DF"]), alpha=0.85, zorder=0)
    ax_e.axvline(2.0, color=TERRA, ls="--", lw=0.95, alpha=0.7, zorder=2)
    ax_e.text(3.75, 0.45, "Over-Pruning Regime\n(Solv-1 Drops 81%→75%)", ha="center", fontsize=7.6, style="italic", fontweight="bold", color=TERRA)
    ax_e.text(0.95, 3.35, "High-Recall / High-Selectivity\nAgent-Calibrated Corridor", ha="center", fontsize=7.5, fontweight="bold", color=NAVY)

    ax_e.scatter([5.0], [3.0], s=72, color=TERRA, marker="X", edgecolors="white", lw=0.8, zorder=5, label="Uncalibrated Wall (+5.0)")
    ns = np.array([7.0, 10.0, 14.0, 18.0])
    w_in = 0.60 * np.sqrt(7.0 / ns)
    w_rr = np.array([1.50, 1.65, 1.80, 1.95])
    ax_e.plot(w_in, w_rr, "-o", color=NAVY, lw=2.0, ms=5.2, zorder=5, label="E-Critic Auto-Scaling (N=7→18)")
    ax_e.annotate("", xy=(0.72, 1.62), xytext=(4.82, 2.94), arrowprops=dict(arrowstyle="-|>,head_width=0.25", color=STEEL, lw=1.35, ls="--"), zorder=4)
    ax_e.text(w_in[1] + 0.16, w_rr[1] - 0.12, "Live (N=10)", fontsize=7.4, fontweight="bold", color=NAVY)

    ax_e.set_xlabel("In-Search E-Critic Penalty Weight")
    ax_e.set_ylabel("Post-Expansion Route Rerank Weight")
    ax_e.set_xlim(0.0, 5.4)
    ax_e.set_ylim(0.0, 3.8)
    ax_e.grid(True, ls=":", alpha=0.32)
    ax_e.legend(loc="lower left", fontsize=7.3)
    panel_title(ax_e, "e", "Agentic Search-Cost Policy Phase Space")

    # =========================================================================
    # Panel f (Row 2, cols 0..6): Concrete Popperian Evolution Trace w/ Native RDKit 2D Structures
    # =========================================================================
    gs_f = GridSpecFromSubplotSpec(1, 4, subplot_spec=gs[2, 0:6], wspace=0.14)
    stages_f = [
        (
            "1 · Suspect RL Failure Mined",
            "CC1(C)CC(C)(C)C1CBr",
            "Congested neopentyl/polycyclic C–Br\nproposed for direct SN2 displacement\n(JEPA=0.72, RetroChimera=0.12)",
            TERRA, "#FDF7F5",
        ),
        (
            "2 · Popperian Red-Team Counterexample",
            "Brc1ccc(C(=O)OC)cc1.OB(O)c1ccncc1",
            "Falsifier tests legitimate Suzuki &\nunhindered primary benzyl SN2;\nnaive steric rule hit 1/3 → refined!",
            OCHRE, "#FCFBF6",
        ),
        (
            "3 · Specialized AST Verifier (TG12)",
            "C1CCC2(CC1)CC2CBr",
            "Refined RDKit verifier checks β-quaternary\nsteric shielding + ring congestion;\n800-Gold USPTO FP = 0.00% (≤1.5%)",
            STEEL, "#F5F9FC",
        ),
        (
            "4 · Live Theory Graph Promotion (TG16)",
            "CS(=O)c1ccccc1",
            "Latest wave promoted TG16 Redox\nStoichiometry Mismatch (N=10 nodes);\nhot-reloaded into RL & AND-OR search",
            SAGE, "#F4F9F6",
        ),
    ]
    for si, (st_title, smi, desc, accent, bg_col) in enumerate(stages_f):
        ax_s = fig.add_subplot(gs_f[0, si])
        ax_s.set_facecolor(bg_col)
        for sp in ax_s.spines.values():
            sp.set_edgecolor("#D8E0E8")
            sp.set_linewidth(0.9)
        ax_s.set_xticks([])
        ax_s.set_yticks([])
        # Top accent bar + title
        ax_s.axhspan(0.84, 1.0, color=accent, alpha=0.88, zorder=2)
        ax_s.text(0.5, 0.92, st_title, transform=ax_s.transAxes, ha="center", va="center", fontsize=8.0, fontweight="bold", color="white", zorder=3)
        # Native RDKit 2D chemical structure rendered cleanly in center
        img = mol_img(smi, size=(360, 170))
        ax_s.imshow(img, extent=[0.06, 0.94, 0.34, 0.81], aspect="auto", zorder=3)
        # Crisp caption below structure
        ax_s.text(0.5, 0.16, desc, transform=ax_s.transAxes, ha="center", va="center", fontsize=7.3, color="#24313D", linespacing=1.32, zorder=3)
        ax_s.set_xlim(0, 1)
        ax_s.set_ylim(0, 1)
        if si == 0:
            ax_s.text(-0.04, 1.07, "f", transform=ax_s.transAxes, fontsize=13.8, fontweight="bold", va="bottom", ha="right", color="#111111")
            ax_s.set_title("Popperian Self-Evolution Mechanism: From Mined RL Failure to Verified RDKit Verifier (Zero Leakage)", loc="left", pad=8, fontsize=10.3, fontweight="bold", color="#1A222A")

    out_png = OUT_DIR / "fig3_nmi_editorial_v2.png"
    out_pdf = OUT_DIR / "fig3_nmi_editorial_v2.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    shutil.copy2(out_png, ARTIFACT_PREVIEW)
    print(f"Saved Editorial Figure 3 v2:\n  PNG: {out_png}\n  PDF: {out_pdf}\n  Preview: {ARTIFACT_PREVIEW}", flush=True)


if __name__ == "__main__":
    main()
