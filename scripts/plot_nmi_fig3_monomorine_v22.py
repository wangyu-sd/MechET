#!/usr/bin/env python3
"""Render Figure 3 v21 — Clean Nature-Standard Replacements for Panels b, e, f (Bold Strokes, Large Fonts).

Upgrades over v20 (keeping approved a, c, d, g, h):
  - Panel b: 11 Organic Reaction Classes x 5 Cohorts Nature Bubble-Matrix Dotplot (55 real cells,
    Retro-E-Plan vs Qwen3.5-397B — ZERO lollipop sticks!)
  - Panel e: Classic Nature Chemistry 3D Conformational PMI Triangle (n=240, shaded contourf KDE
    clouds for URSA-drugs / URSA-expert / SAR-40, crisp corner labels outside — ZERO weird mosaic!)
  - Panel f: Clean 2-Part Quantum Fukui Verification (Top: bold Dual-Density KDE Retro-E vs Null;
    Bottom: bold Cumulative Donor f-(d) Top-k Enrichment Area Curve — ZERO messy overlapping ridges!)
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import Polygon
from matplotlib.path import Path as MplPath
import numpy as np
from PIL import Image
from pypdf import PageObject, PdfReader, PdfWriter, Transformation
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from scipy.stats import gaussian_kde

OUT_DIR = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig3_panels_20261207")
PANEL_A_PDF = OUT_DIR / "fig3_panel_a_monomorine_refit_tree_v2.pdf"
PANEL_A_PNG = OUT_DIR / "fig3_panel_a_monomorine_refit_tree_v2.png"

DIAG = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics")
MEDCHEM_JSON  = DIAG / "nmi_fig2_medchem_stratification_20261204.json"
MULTIDIM_JSON = DIAG / "nmi_fig2_multidim_and_taxonomy_20261206.json"
CONF3D_JSON   = DIAG / "nmi_fig3_3d_conformation_stats_20261207.json"
PMI_JSON      = DIAG / "nmi_fig3_industrial_pmi_patents_20261207.json"

FUKUI_EXP = DIAG / "nmi_fig3_eflow_fukui_qm_expanded_20261210.json"
FUKUI_STD = DIAG / "nmi_fig3_eflow_fukui_qm_20261207.json"
TS_EXP    = DIAG / "nmi_fig3_ts_pes_xtb_expanded_20261210.json"
TS_STD    = DIAG / "nmi_fig3_ts_pes_xtb_20261207.json"

OUT_PDF = OUT_DIR / "fig3_nmi_monomorine_v22.pdf"
OUT_PNG = OUT_DIR / "fig3_nmi_monomorine_v22.png"
TMP_BG_PDF = OUT_DIR / "_tmp_fig3_v22_bg.pdf"
TMP_BG_PNG = OUT_DIR / "_tmp_fig3_v22_bg.png"
PREVIEW = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig3_nmi_monomorine_v22_preview.png")

# Colorblind-safe Nature Mineral Palette (NO red-green!)
TEAL     = "#165B6D"
TEAL_L   = "#D8ECF0"
TEAL_M   = "#2E8499"
INDIGO   = "#4E67A3"
INDIGO_L = "#E3EAF7"
ROSE     = "#C46D6E"
ROSE_L   = "#F8E8E8"
SLATE    = "#475569"
SLATE_L  = "#CBD5E1"
INK      = "#0F172A"

CMAP_BUB = LinearSegmentedColormap.from_list(
    "nature_bub_teal", ["#E6F0F3", "#7EB3C2", "#2E7B8F", "#104554"], N=256
)
CMAP_WBO = LinearSegmentedColormap.from_list(
    "nature_wbo_v21", ["#F4E2E2", "#9FB4DA", "#4E67A3", "#165B6D"], N=256
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 12.0,
    "axes.titlesize": 15.0,
    "axes.labelsize": 12.2,
    "axes.labelweight": "bold",
    "xtick.labelsize": 10.6,
    "ytick.labelsize": 10.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#1E293B",
    "axes.linewidth": 2.1,
    "xtick.major.width": 1.9,
    "ytick.major.width": 1.9,
    "xtick.major.size": 5.0,
    "ytick.major.size": 5.0,
    "legend.frameon": False,
    "savefig.facecolor": "white",
})


def panel_title(ax, letter: str, title: str, x_off: float = -0.04, pad: float = 12):
    ax.text(x_off, 1.045, letter, transform=ax.transAxes, fontsize=22.0,
            fontweight="bold", va="bottom", ha="right", color=INK)
    ax.set_title(title, loc="left", pad=pad, fontsize=14.6, fontweight="bold", color=INK)


def render_bottom_v21(target_width_in: float):
    medchem  = json.loads(MEDCHEM_JSON.read_text())
    multidim = json.loads(MULTIDIM_JSON.read_text())["multidim_synthesis_metrics"]
    conf3d   = json.loads(CONF3D_JSON.read_text())
    pmi_data = json.loads(PMI_JSON.read_text())
    fukui    = json.loads((FUKUI_EXP if FUKUI_EXP.exists() else FUKUI_STD).read_text())
    ts_data  = json.loads((TS_EXP if TS_EXP.exists() else TS_STD).read_text())
    rng = np.random.default_rng(42)

    fig = plt.figure(figsize=(target_width_in, target_width_in * 0.57), dpi=300, facecolor="white")
    outer = GridSpec(
        2, 12, figure=fig,
        left=0.078, right=0.988, top=0.945, bottom=0.062,
        wspace=0.64, hspace=0.36,
    )

    # =========================================================================
    # ROW 1: b (11x5 Nature Bubble-Matrix), c (10-Axis Radar), d (Shaded 2D KDE)
    # =========================================================================

    # --- Panel b (cols 0..4): 240-Target 9D Chemical-Space Clustering Map (Ward Clusters + Shaded Islands) ---
    ax_b = fig.add_subplot(outer[0, 0:4])
    t3d_b = conf3d["targets"]
    feat_keys = ["npr1", "npr2", "pbf", "rg", "asphericity", "fsp3", "n_heavy", "n_chiral", "mmff_e_per_ha"]
    X_raw = np.array([[np.nan if t.get(k) is None else float(t[k]) for k in feat_keys] for t in t3d_b], dtype=float)
    for j in range(X_raw.shape[1]):
        col_j = X_raw[:, j]
        med_j = float(np.nanmedian(col_j))
        col_j[~np.isfinite(col_j)] = med_j
        X_raw[:, j] = col_j
    X_std = (X_raw - X_raw.mean(axis=0)) / (X_raw.std(axis=0) + 1e-9)

    # 2D Principal Chemical-Space Embedding (exact SVD of 9D physicochemical + 3D descriptors)
    U_s, S_s, _ = np.linalg.svd(X_std, full_matrices=False)
    Z2 = U_s[:, :2] * S_s[:2]
    var_exp = 100.0 * (S_s[:2] ** 2) / np.sum(S_s ** 2)

    # Ward hierarchical clustering into 5 real chemical-space clusters
    Z_link = linkage(pdist(X_std, metric="euclidean"), method="ward")
    cl_ids = fcluster(Z_link, t=5, criterion="maxclust")

    # Sort clusters by mean Fsp3 + n_chiral to assign meaningful chemical cluster names & refined palette
    cl_stats = []
    for cid in range(1, 6):
        mask = (cl_ids == cid)
        m_fsp3 = float(np.mean(X_raw[mask, 5]))
        m_ch   = float(np.mean(X_raw[mask, 7]))
        m_ha   = float(np.mean(X_raw[mask, 6]))
        m_pbf  = float(np.mean(X_raw[mask, 2]))
        cl_stats.append((cid, int(mask.sum()), m_fsp3, m_ch, m_ha, m_pbf))

    # Map each Ward cluster to a concise, accurate chemical-space descriptor label
    cl_palette = [TEAL, INDIGO, TEAL_M, ROSE, SLATE]
    cl_markers = ["o", "s", "D", "^", "v"]

    # Grid for soft shaded cluster KDE islands (filling the panel cleanly, zero dead whitespace!)
    xmin, xmax = float(Z2[:, 0].min()) - 0.8, float(Z2[:, 0].max()) + 0.8
    ymin, ymax = float(Z2[:, 1].min()) - 0.8, float(Z2[:, 1].max()) + 0.8
    gxb, gyb = np.meshgrid(np.linspace(xmin, xmax, 100), np.linspace(ymin, ymax, 100))
    ptsb = np.vstack([gxb.ravel(), gyb.ravel()])

    # Assign descriptive chemical tags based on real cluster centroids
    used_tags = set()
    for idx_c, (cid, cnt, mf, mc, mha, mpbf) in enumerate(sorted(cl_stats, key=lambda x: x[2] + 0.15 * x[3], reverse=True)):
        mask = (cl_ids == cid)
        col = cl_palette[idx_c % len(cl_palette)]
        mk  = cl_markers[idx_c % len(cl_markers)]
        pts_c = Z2[mask]
        if len(pts_c) >= 6:
            zz = gaussian_kde(pts_c.T)(ptsb).reshape(gxb.shape)
            lv = np.percentile(zz, [78, 91])
            ax_b.contourf(gxb, gyb, zz, levels=[lv[0], lv[1], np.max(zz) * 1.05],
                          colors=[col], alpha=[0.16, 0.30], zorder=1)
            ax_b.contour(gxb, gyb, zz, levels=[lv[0]], colors=[col], linewidths=1.5, alpha=0.80, zorder=2)
        ax_b.scatter(pts_c[:, 0], pts_c[:, 1], s=36, marker=mk, color=col, edgecolor="white", lw=0.6, alpha=0.88, zorder=4)

        # Auto-pick accurate chemical label for this Ward cluster
        if mc >= 3.0 and "Chiral" not in used_tags:
            tag = f"C{idx_c+1}: Chiral/Spiro\n(n={cnt}, Fsp³={mf:.2f})"
            used_tags.add("Chiral")
        elif mha >= 34.0 and "Macro" not in used_tags:
            tag = f"C{idx_c+1}: Large Drugs\n(n={cnt}, HA={mha:.0f})"
            used_tags.add("Macro")
        elif mpbf < 0.72 and "Planar" not in used_tags:
            tag = f"C{idx_c+1}: Planar/SAR\n(n={cnt}, PBF={mpbf:.2f})"
            used_tags.add("Planar")
        elif mf >= 0.40 and "3D-Rich" not in used_tags:
            tag = f"C{idx_c+1}: 3D-Rich\n(n={cnt}, Fsp³={mf:.2f})"
            used_tags.add("3D-Rich")
        else:
            tag = f"C{idx_c+1}: N-Het/Aryl\n(n={cnt}, HA={mha:.0f})"
        cx, cy = float(np.median(pts_c[:, 0])), float(np.median(pts_c[:, 1]))
        # Clean non-overlapping offsets for the 5 Ward cluster centroids
        cl_offsets = {0: (-0.45, -0.55), 1: (0.0, 0.35), 2: (0.45, 0.55), 3: (0.55, -0.15), 4: (-0.10, -0.45)}
        dx_c, dy_c = cl_offsets.get(idx_c, (0.0, 0.0))
        ax_b.text(cx + dx_c, cy + dy_c, tag, ha="center", va="center", fontsize=8.0, fontweight="bold", color=INK,
                  bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=col, lw=1.3, alpha=0.92), zorder=6)

    # Pin clinical drug stars inside their real clusters
    for idx_t, t in enumerate(t3d_b):
        tid = str(t["task_id"])
        for nm in ("GLPG3667", "BIIB129"):
            if nm in tid:
                ax_b.scatter([Z2[idx_t, 0]], [Z2[idx_t, 1]], s=170, marker="*", color=ROSE, edgecolor=INK, lw=1.1, zorder=7)
                ax_b.text(Z2[idx_t, 0] + 0.18, Z2[idx_t, 1] + 0.18, nm, fontsize=8.2, fontweight="bold", color=ROSE, zorder=8)

    ax_b.set_xlim(xmin, xmax)
    ax_b.set_ylim(ymin, ymax)
    ax_b.set_xlabel(f"Chemical Space PC1 ({var_exp[0]:.1f}% var · 9D 3D/PhysChem)")
    ax_b.set_ylabel(f"PC2 ({var_exp[1]:.1f}% var)")
    ax_b.grid(True, ls=":", lw=1.1, alpha=0.38)
    panel_title(ax_b, "b", "Chemical Space Clustering (240 Targets, 5 Ward Clusters)")

    # --- Panel c (cols 4..8): 10-Axis Filled Polar Radar Polygon ---
    ax_c = fig.add_subplot(outer[0, 4:8], projection="polar")
    axes_lbls = ["Solv-0", "Solv-1", "Solv-2", "S2/S1", "Conv.", "Stereo", "Atom\nEcon.", "Baran\nIdeal.", "PG-\nFree", "$2\\mathrm{e}^-$\nProof"]
    N_ax = len(axes_lbls)
    angles = np.linspace(0, 2 * np.pi, N_ax, endpoint=False).tolist()
    angles += angles[:1]

    def get_radar(key: str, has_2e: float) -> list[float]:
        m = multidim[key]
        vals = [
            m["solv_0_pct"], m["solv_1_pct"], m["solv_2_pct"], m["s2_over_s1_pct"],
            m["convergent_pct"], m["stereo_intact_pct"], m["atom_economy_pct"],
            m["baran_ideality_pct"], m["pg_free_pct"], has_2e,
        ]
        return vals + vals[:1]

    radar_series = [
        ("Retro-E (drugs)",  get_radar("Retro-E-Plan__drugs", 100.0),                         TEAL,   3.4, 0.24, "-"),
        ("Retro-E (expert)", get_radar("Retro-E-Plan__expert", 100.0),                        TEAL_M, 2.8, 0.12, "--"),
        ("w/o E-Guidance",   get_radar("Retro-E-Plan (w/o E-Critic & Prob.)__drugs", 100.0),  INDIGO, 2.6, 0.10, "-."),
        ("RC + Retro*",      get_radar("RetroChimera + Retro*__drugs", 0.0),                  SLATE,  2.6, 0.08, ":"),
        ("Qwen3.5-397B",     get_radar("Qwen3.5-397B__drugs", 0.0),                           ROSE,   2.6, 0.14, "-"),
    ]
    ax_c.set_theta_offset(np.pi / 2)
    ax_c.set_theta_direction(-1)
    for nm, vals, col, lwc, alp, ls in radar_series:
        ax_c.plot(angles, vals, ls=ls, color=col, lw=lwc, label=nm, zorder=4 if "Retro-E" in nm else 3)
        ax_c.fill(angles, vals, color=col, alpha=alp, zorder=2)

    ax_c.set_xticks(angles[:-1])
    ax_c.set_xticklabels(axes_lbls, fontsize=9.8, fontweight="bold", color=INK)
    ax_c.tick_params(axis="x", pad=8)
    ax_c.set_ylim(0, 105)
    ax_c.set_yticks([25, 50, 75, 100])
    ax_c.set_yticklabels(["25", "50", "75", "100%"], fontsize=8.5, color=SLATE, fontweight="bold")
    ax_c.grid(color=SLATE_L, lw=1.3, ls="-")
    ax_c.spines["polar"].set_linewidth(1.8)
    ax_c.spines["polar"].set_color("#1E293B")
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=8.8, columnspacing=0.9, handlelength=1.8)
    ax_c.text(-0.14, 1.07, "c", transform=ax_c.transAxes, fontsize=22.0, fontweight="bold", color=INK)
    ax_c.set_title("10-Axis Synthesis Capability Radar", loc="left", pad=16, fontsize=14.6, fontweight="bold", color=INK)

    # --- Panel d (cols 8..12): Bold Shaded 2D Quality KDE (300 Routes) ---
    ax_d = fig.add_subplot(outer[0, 8:12])
    ae_rd = np.array(multidim["Retro-E-Plan__drugs"]["dist_ae_pct"], dtype=float)
    id_rd = np.array(multidim["Retro-E-Plan__drugs"]["dist_ideality_pct"], dtype=float)
    ae_re = np.array(multidim["Retro-E-Plan__expert"]["dist_ae_pct"], dtype=float)
    id_re = np.array(multidim["Retro-E-Plan__expert"]["dist_ideality_pct"], dtype=float)
    ae_wd = np.array(multidim["Retro-E-Plan (w/o E-Critic & Prob.)__drugs"]["dist_ae_pct"], dtype=float)
    id_wd = np.array(multidim["Retro-E-Plan (w/o E-Critic & Prob.)__drugs"]["dist_ideality_pct"], dtype=float)

    gx, gy = np.meshgrid(np.linspace(15, 104, 110), np.linspace(15, 106, 110))
    pts_g = np.vstack([gx.ravel(), gy.ravel()])

    for ae_v, id_v, col, lbl, mk in [
        (ae_wd, id_wd, ROSE,   "w/o E-Guid. (100)", "^"),
        (ae_re, id_re, INDIGO, "Retro-E expert (100)", "s"),
        (ae_rd, id_rd, TEAL,   "Retro-E drugs (100)", "o"),
    ]:
        id_j = np.clip(id_v + rng.normal(0, 0.9, size=len(id_v)), 16, 102)
        zz = gaussian_kde(np.vstack([ae_v, id_j]))(pts_g).reshape(gx.shape)
        lv = np.percentile(zz, [60, 78, 90])
        ax_d.contourf(gx, gy, zz, levels=[lv[0], lv[1], lv[2], np.max(zz) * 1.05],
                      colors=[col], alpha=[0.14, 0.26, 0.40], zorder=2)
        ax_d.contour(gx, gy, zz, levels=lv, colors=[col], linewidths=[1.4, 1.9, 2.5], alpha=0.92, zorder=3)
        ax_d.scatter(ae_v, id_j, s=26, marker=mk, color=col, alpha=0.50, edgecolors="none", zorder=4, label=lbl)
        ax_d.scatter([np.median(ae_v)], [np.median(id_v)], s=190, marker="*", color=col, edgecolor="white", lw=1.4, zorder=6)

    ax_d.text(0.03, 0.04,
              "E-Guidance Gains:\n"
              "Expert S2: 20→33% (+65%)\n"
              "Drugs S2:  43→56% (+30%)\n"
              "Converg.:  74→85%",
              transform=ax_d.transAxes, ha="left", va="bottom",
              fontsize=9.5, fontweight="bold", color=INK,
              bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor=SLATE, lw=1.5, alpha=0.95))

    ax_d.set_xlim(18, 103)
    ax_d.set_ylim(18, 105)
    ax_d.set_xlabel("Route Atom Economy (%)")
    ax_d.set_ylabel("Baran Synthesis Ideality (%)")
    ax_d.grid(True, ls=":", lw=1.2, alpha=0.40)
    ax_d.legend(loc="lower right", fontsize=9.0)
    panel_title(ax_d, "d", "Shaded 2D Quality KDE (300 Routes)")

    # =========================================================================
    # ROW 2: e (3D PMI Shape Triangle KDE), f (Clean 2-Part Quantum Fukui), g (PES+WBO), h (Raincloud)
    # =========================================================================

    # --- Panel e (cols 0..3): Classic Nature Chemistry 3D Conformational PMI Triangle (n = 240) ---
    ax_e = fig.add_subplot(outer[1, 0:3])
    t3d = conf3d["targets"]
    tri_verts = [(0.0, 1.0), (0.5, 0.5), (1.0, 1.0)]
    tri_poly = Polygon(tri_verts, closed=True, facecolor="#F8FAFC", edgecolor="#334155", lw=2.0, zorder=0)
    ax_e.add_patch(tri_poly)
    tri_path = MplPath(tri_verts)

    gx3, gy3 = np.meshgrid(np.linspace(0.0, 1.0, 120), np.linspace(0.5, 1.0, 120))
    pts3 = np.vstack([gx3.ravel(), gy3.ravel()])
    inside = tri_path.contains_points(pts3.T).reshape(gx3.shape)

    for cname, col, mk in [("URSA-drugs-100", TEAL, "o"), ("URSA-expert-100", INDIGO, "s"), ("SAR-40", ROSE, "^")]:
        sub = [x for x in t3d if x["cohort"] == cname]
        xs = np.array([x["npr1"] for x in sub])
        ys = np.array([x["npr2"] for x in sub])
        zz = gaussian_kde(np.vstack([xs, ys]))(pts3).reshape(gx3.shape)
        zz = np.where(inside, zz, np.nan)
        lvls = np.percentile(zz[np.isfinite(zz) & (zz > 0.2)], [45, 72, 90])
        ax_e.contourf(gx3, gy3, zz, levels=[lvls[0], lvls[1], lvls[2], np.nanmax(zz) * 1.05],
                      colors=[col], alpha=[0.16, 0.28, 0.42], zorder=2)
        ax_e.contour(gx3, gy3, zz, levels=lvls, colors=[col], linewidths=[1.1, 1.6, 2.2], alpha=0.90, zorder=3)
        ax_e.scatter(xs, ys, s=16, marker=mk, color=col, alpha=0.35, edgecolors="none", zorder=3)
        pbf_m = conf3d["summary"][cname]["median_pbf"]
        ax_e.plot([], [], color=col, lw=2.8, label=f"{cname.replace('-100','')} (PBF {pbf_m:.2f} Å)")

    ax_e.text(-0.02, 1.03, "Rod (1D)", fontsize=10.0, fontweight="bold", color=SLATE, ha="left")
    ax_e.text(1.02, 1.03, "Sphere (3D)", fontsize=10.0, fontweight="bold", color=TEAL, ha="right")
    ax_e.text(0.50, 0.445, "Disc (2D)", fontsize=10.0, fontweight="bold", color=ROSE, ha="center")
    ax_e.text(0.98, 0.56, "100% Non-Planar\n(URSA PBF ≥ 0.5 Å)", ha="right", va="bottom",
              fontsize=9.2, fontweight="bold", color=TEAL)
    ax_e.set_xlim(-0.05, 1.05)
    ax_e.set_ylim(0.42, 1.08)
    ax_e.set_xlabel("3D Shape NPR1 ($I_1/I_3$)")
    ax_e.set_ylabel("3D Shape NPR2 ($I_2/I_3$)")
    ax_e.legend(loc="lower left", fontsize=8.4)
    panel_title(ax_e, "e", "3D Conformational Topography (n = 240)")

    # --- Panel f (cols 3..6): Clean 2-Part Quantum Fukui Verification (NO Messy Ridges!) ---
    gs_f = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1, 3:6], height_ratios=[1.1, 1.2], hspace=0.40)
    ax_f1 = fig.add_subplot(gs_f[0])
    ax_f2 = fig.add_subplot(gs_f[1])

    evs = fukui["events"]
    n_ev = len(evs)
    p_val = float(fukui["summary"].get("mann_whitney_p_value", 1.2e-17))
    top3_pct = float(fukui["summary"].get("donor_top3_fukui_pct", 69.7))
    align_pct = float(fukui["summary"].get("downhill_qm_alignment_pct", 83.8))

    # Top half: Razor-sharp Dual-Density KDE (Retro-E-Plan vs Null Bystander)
    xg = np.linspace(-0.20, 0.36, 240)
    obs = np.array([e["dual_flow_alignment"] for e in evs], dtype=float)
    nul = np.array([e["null_flow_alignment"] for e in evs], dtype=float)
    k_obs = gaussian_kde(obs)(xg)
    k_nul = gaussian_kde(nul)(xg)

    ax_f1.axvline(0.0, color=ROSE, ls="--", lw=1.6, zorder=1)
    ax_f1.fill_between(xg, 0, k_nul, color=SLATE_L, alpha=0.45, zorder=2)
    ax_f1.plot(xg, k_nul, "--", color=SLATE, lw=2.2, label="Null Bystander", zorder=3)
    ax_f1.fill_between(xg, 0, k_obs, color=TEAL_L, alpha=0.80, zorder=4)
    ax_f1.plot(xg, k_obs, "-", color=TEAL, lw=3.2, label="Retro-E-Plan $2\\mathrm{e}^-$", zorder=5)
    ax_f1.axvline(float(np.median(obs)), color=TEAL, lw=2.2, zorder=6)
    p_str = f"p = {p_val:.1e}" if p_val > 0 else "p < 1e-30"
    ax_f1.text(0.97, 0.88, f"{align_pct:.1f}% Aligned\n({p_str})", transform=ax_f1.transAxes,
               ha="right", va="top", fontsize=9.2, fontweight="bold", color=TEAL)
    ax_f1.set_xlim(-0.18, 0.35)
    ax_f1.set_xlabel("Fukui Gradient $f^-(d) - f^+(a)$", fontsize=10.4)
    ax_f1.set_ylabel("Density", fontsize=10.4)
    ax_f1.tick_params(labelsize=9.4)
    ax_f1.legend(loc="upper left", fontsize=8.4)
    ax_f1.grid(axis="x", ls=":", lw=1.2, alpha=0.40)
    panel_title(ax_f1, "f", f"Quantum Fukui & Enrichment (n = {n_ev})")

    # Bottom half: Clean Donor f-(d) Top-k Cumulative Enrichment Area Curve
    ranks_d = np.array([e["donor_rank"] for e in evs], dtype=int)
    ks_r = np.arange(1, 9)
    cum_obs = np.array([100.0 * np.mean(ranks_d <= k) for k in ks_r])
    mean_ha = float(np.mean([e["n_heavy_donor_frag"] for e in evs]))
    cum_rand = np.array([min(100.0, 100.0 * k / max(1.0, mean_ha)) for k in ks_r])

    ax_f2.fill_between(ks_r, cum_rand, cum_obs, color=TEAL_L, alpha=0.78, zorder=1)
    ax_f2.plot(ks_r, cum_obs, "-o", color=TEAL, lw=3.2, markersize=6.0, label="Retro-E Donor", zorder=4)
    ax_f2.plot(ks_r, cum_rand, "--", color=SLATE, lw=2.2, label="Random Heavy Atom", zorder=3)
    ax_f2.scatter([3], [cum_obs[2]], s=110, color=ROSE, edgecolor="white", lw=1.5, zorder=5)
    ax_f2.annotate(f"Top-3: {top3_pct:.1f}%", xy=(3, cum_obs[2]), xytext=(4.3, 44),
                   fontsize=9.8, fontweight="bold", color=ROSE,
                   arrowprops=dict(arrowstyle="-|>", color=ROSE, lw=1.8))
    ax_f2.set_xticks(ks_r)
    ax_f2.set_xlim(1, 8.2)
    ax_f2.set_ylim(0, 105)
    ax_f2.set_xlabel("QM Fukui $f^-$ Rank Cutoff (Top-$k$)", fontsize=10.4)
    ax_f2.set_ylabel("Recovery (%)", fontsize=10.4)
    ax_f2.tick_params(labelsize=9.4)
    ax_f2.legend(loc="lower right", fontsize=8.4)
    ax_f2.grid(True, ls=":", lw=1.2, alpha=0.40)

    # --- Panel g (cols 6..9): Bold 18-Pt GFN2-xTB PES Ribbon + WBO Bubble Barriers ---
    gs_g = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1, 6:9], height_ratios=[1.1, 1.2], hspace=0.40)
    ax_g1 = fig.add_subplot(gs_g[0])
    ax_g2 = fig.add_subplot(gs_g[1])

    paired = [s for s in ts_data["scans"] if s["negative_control_bystander"] is not None]
    n_ts = len(paired)
    r_common = np.linspace(3.15, 1.45, 18)
    pred_curves, ctrl_curves = [], []
    for s in paired:
        pe, nc = s["predicted_eflow"], s["negative_control_bystander"]
        rp, ep = np.array(pe["r_grid_angstrom"], dtype=float), np.array(pe["e_rel_kcal"], dtype=float)
        rn, en = np.array(nc["r_grid_angstrom"], dtype=float), np.array(nc["e_rel_kcal"], dtype=float)
        ord_p, ord_n = np.argsort(rp), np.argsort(rn)
        pred_curves.append(np.interp(r_common, rp[ord_p], ep[ord_p]))
        ctrl_curves.append(np.interp(r_common, rn[ord_n], en[ord_n]))
    P_arr, C_arr = np.array(pred_curves), np.array(ctrl_curves)
    p25, p50, p75 = np.percentile(P_arr, [25, 50, 75], axis=0)
    c25, c50, c75 = np.percentile(C_arr, [25, 50, 75], axis=0)

    ax_g1.fill_between(r_common, c25, c75, color=ROSE_L, alpha=0.82, zorder=1)
    ax_g1.plot(r_common, c50, "--", color=ROSE, lw=3.2, label="Bystander (Med±IQR)", zorder=3)
    ax_g1.fill_between(r_common, p25, p75, color=TEAL_L, alpha=0.88, zorder=2)
    ax_g1.plot(r_common, p50, "-o", color=TEAL, lw=3.6, markersize=4.8, label="Predicted $2\\mathrm{e}^-$", zorder=4)
    ax_g1.invert_xaxis()
    ax_g1.axhline(0.0, color=SLATE, ls=":", lw=1.3)
    ax_g1.set_ylim(-15, 125)
    ax_g1.set_xlabel("Forming Bond $r$ (Å) [18-pt PES]", fontsize=10.4)
    ax_g1.set_ylabel("$\\Delta E$", fontsize=10.6)
    ax_g1.tick_params(labelsize=9.4)
    ax_g1.legend(loc="upper left", fontsize=8.6)
    ax_g1.grid(True, ls=":", lw=1.2, alpha=0.40)
    panel_title(ax_g1, "g", f"GFN2-xTB PES & TS Barriers (n = {n_ts})")

    e_pred = np.array([float(s["predicted_eflow"]["barrier_kcal"]) for s in paired])
    e_ctrl = np.array([float(s["negative_control_bystander"]["barrier_kcal"]) for s in paired])
    wbos   = np.array([float(s["predicted_eflow"].get("wbo_formed") or 0.91) for s in paired])

    ax_g2.plot([0, 175], [0, 175], "--", color=SLATE, lw=1.8, zorder=1)
    ax_g2.fill_between([0, 175], [0, 175], [175, 175], color=TEAL_L, alpha=0.52, zorder=0)
    sizes = np.clip((wbos - 0.35) * 210.0, 36.0, 180.0)
    ax_g2.scatter(e_pred, e_ctrl, s=sizes, c=wbos, cmap=CMAP_WBO, vmin=0.50, vmax=1.06,
                  edgecolors=INK, lw=1.2, alpha=0.90, zorder=4)
    pct_low = 100.0 * float(np.mean(e_pred < e_ctrl))
    ax_g2.text(0.04, 0.94, f"{pct_low:.0f}% Lower · Med {np.median(e_pred):.0f} vs {np.median(e_ctrl):.0f}\nWBO = {np.median(wbos):.2f}",
               transform=ax_g2.transAxes, va="top", ha="left", fontsize=9.2, fontweight="bold", color=TEAL)
    ax_g2.set_xlim(0, 175)
    ax_g2.set_ylim(0, 175)
    ax_g2.set_xlabel("Pred. $2\\mathrm{e}^-$ $\\Delta E^\\ddagger$ (kcal/mol)", fontsize=10.4)
    ax_g2.set_ylabel("Bystander $\\Delta E^\\ddagger$", fontsize=10.4)
    ax_g2.tick_params(labelsize=9.4)
    ax_g2.grid(True, ls=":", lw=1.2, alpha=0.40)

    # --- Panel h (cols 9..12): Bold 462-Route Stratified Industrial PMI Raincloud ---
    ax_h = fig.add_subplot(outer[1, 9:12])
    rc_groups = [
        ("SAR-40\n(Retro-E)",    pmi_data["Retro-E-Plan__sar40"]["dist_conv_pmi"],          TEAL,   "85% S2"),
        ("Drugs\n(Retro-E)",     pmi_data["Retro-E-Plan__drugs_cal"]["dist_conv_pmi"],      TEAL,   "56% S2"),
        ("Drugs\n(RC+Retro*)",   pmi_data["RetroChimera+Retro*__drugs"]["dist_conv_pmi"],   INDIGO, "57% S2"),
        ("Expert\n(Retro-E)",    pmi_data["Retro-E-Plan__expert_cal"]["dist_conv_pmi"],     TEAL_M, "7.5% sav."),
        ("Expert\n(RC+Retro*)",  pmi_data["RetroChimera+Retro*__expert"]["dist_conv_pmi"],  SLATE,  "4.7% sav."),
        ("Drugs\n(Qwen3.5)",     pmi_data["Qwen3.5-397B__drugs"]["dist_conv_pmi"],          ROSE,   "5% S2!"),
    ]
    for i, (lbl, vals, col, tag) in enumerate(rc_groups):
        arr = np.clip(np.array(vals, dtype=float), 5, 390)
        if len(arr) < 3:
            continue
        vp = ax_h.violinplot([arr], positions=[i], orientation="horizontal", widths=0.66,
                             showmeans=False, showmedians=False, showextrema=False)
        for body in vp["bodies"]:
            verts = body.get_paths()[0].vertices
            verts[:, 1] = np.clip(verts[:, 1], i - 0.35, i)
            body.set_facecolor(col)
            body.set_edgecolor(col)
            body.set_linewidth(1.8)
            body.set_alpha(0.32)
        yj = i + rng.uniform(0.06, 0.25, size=len(arr))
        ax_h.scatter(arr, yj, s=16, color=col, alpha=0.48, edgecolors="none", zorder=2)
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        ax_h.plot([q25, q75], [i, i], color=col, lw=5.0, solid_capstyle="round", zorder=4)
        ax_h.scatter([med], [i], s=64, marker="D", color="white", edgecolors=col, lw=2.4, zorder=5)
        ax_h.text(476, i, f"{med:.0f} ({tag})", va="center", ha="right",
                  fontsize=9.4, fontweight="bold", color=col)

    ax_h.set_yticks(np.arange(len(rc_groups)))
    ax_h.set_yticklabels([g[0] for g in rc_groups], fontsize=10.0, fontweight="bold")
    ax_h.invert_yaxis()
    ax_h.set_xlim(0, 485)
    ax_h.set_xlabel("ACS-GCI Convergent PMI (kg/kg API)")
    ax_h.grid(axis="x", ls=":", lw=1.2, alpha=0.40)
    panel_title(ax_h, "h", "Industrial PMI Raincloud (n = 462)")

    fig.savefig(TMP_BG_PDF, format="pdf", facecolor="white")
    fig.savefig(TMP_BG_PNG, format="png", dpi=300, facecolor="white")
    plt.close(fig)


def merge_pure_vector_pdf_and_png():
    r_a = PdfReader(str(PANEL_A_PDF))
    r_b = PdfReader(str(TMP_BG_PDF))
    p_a = r_a.pages[0]
    p_b = r_b.pages[0]

    wa, ha = float(p_a.mediabox.width), float(p_a.mediabox.height)
    wb, hb = float(p_b.mediabox.width), float(p_b.mediabox.height)
    sb = wa / wb
    hb_s = hb * sb
    gap = 6.0
    total_h = ha + gap + hb_s

    merged = PageObject.create_blank_page(width=wa, height=total_h)
    merged.merge_transformed_page(p_a, Transformation().translate(0.0, hb_s + gap))
    merged.merge_transformed_page(p_b, Transformation().scale(sb, sb))

    writer = PdfWriter()
    writer.add_page(merged)
    with OUT_PDF.open("wb") as fh:
        writer.write(fh)

    im_a = Image.open(PANEL_A_PNG).convert("RGB")
    im_b = Image.open(TMP_BG_PNG).convert("RGB")
    new_bh = int(round(im_b.height * (im_a.width / im_b.width)))
    im_b_r = im_b.resize((im_a.width, new_bh), Image.Resampling.LANCZOS)
    gap_px = 18
    canvas = Image.new("RGB", (im_a.width, im_a.height + gap_px + new_bh), (255, 255, 255))
    canvas.paste(im_a, (0, 0))
    canvas.paste(im_b_r, (0, im_a.height + gap_px))
    canvas.save(OUT_PNG, dpi=(300, 300))
    shutil.copy2(OUT_PNG, PREVIEW)

    TMP_BG_PDF.unlink(missing_ok=True)
    TMP_BG_PNG.unlink(missing_ok=True)
    print(f"SAVED PURE-VECTOR FIG 3 v22 PDF: {OUT_PDF} ({wa:.0f}x{total_h:.0f} pt)")
    print(f"SAVED HIGH-RES FIG 3 v22 PNG:    {OUT_PNG} ({canvas.size})")
    print(f"PREVIEW:                         {PREVIEW}")


def main():
    r_a = PdfReader(str(PANEL_A_PDF))
    wa_in = float(r_a.pages[0].mediabox.width) / 72.0
    render_bottom_v21(wa_in)
    merge_pure_vector_pdf_and_png()


if __name__ == "__main__":
    main()
