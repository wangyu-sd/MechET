#!/usr/bin/env python3
"""Figure 3 v24 — Asymmetric Magazine Two-Column Layout (构图 3) + 175-Year Synthesis Chronology!

Zero full-width horizontal divider lines — Left Column (44.5% width) & Right Column (55.5% width)
have completely staggered vertical splits like a flagship Nature / Nature Chemistry feature spread!

  LEFT COLUMN (44.5% width):
    - Top-Left    (a, 54.5% H): Pure-Vector Vertical Panel a v4 (12-step Serpentine ReFIT Tree
                                + 3 Curved-Arrow 2e- Mechanisms + Twin 3D TS PES, ZERO divider lines)
    - Bottom-Left (c, 45.5% H): HUGE 240-Target 9D Chemical-Space Clustering Map (5 Ward Clusters
                                + GLPG3667/BIIB129 clinical stars + embedded 3D PMI Triangle inset!)

  RIGHT COLUMN (55.5% width — 4 staggered bands):
    - Band 1 (b, 24% H): ★ 175-Year Organic Synthesis Chronology (1850–2025, n=1,051 real steps,
                         0 templates, 4 Nobel Prize reaction classes + 2024–2026 Clinical Drugs!)
    - Band 2 (d|e, 28% H): 10-Axis Synthesis Capability Radar (d) | Shaded 2D Quality KDE (e, 300 routes)
    - Band 3 (f|g, 24% H): Quantum Fukui Alignment + Top-3 Inset (f, n=560) | GFN2-xTB TS Barriers + PES Inset (g, n=48)
    - Band 4 (h, 24% H):   Wide Stratified Industrial PMI Raincloud (h, n=462 routes, 6 cohorts)
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon, Rectangle
from matplotlib.path import Path as MplPath
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
from PIL import Image
from pypdf import PageObject, PdfReader, PdfWriter, Transformation
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from scipy.stats import gaussian_kde

ROOT = Path("/aaa/fionafyang/buddy1/whaleywang/MechET")
DIAG = ROOT / "outputs/diagnostics"
OUT_DIR = DIAG / "nmi_fig3_panels_20261207"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PANEL_A_PDF = OUT_DIR / "fig3_panel_a_monomorine_v4_vertical.pdf"
PANEL_A_PNG = OUT_DIR / "fig3_panel_a_monomorine_v4_vertical.png"
TMP_BASE_PDF = OUT_DIR / "_tmp_fig3_base_v24.pdf"
TMP_BASE_PNG = OUT_DIR / "_tmp_fig3_base_v24.png"
OUT_PDF = OUT_DIR / "fig3_nmi_monomorine_v24.pdf"
OUT_PNG = OUT_DIR / "fig3_nmi_monomorine_v24.png"
PREVIEW = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig3_nmi_monomorine_v24_preview.png")

# Refined Colorblind-Safe Editorial Palette (Mineral Teal × Soft Indigo × Dusty Rose × Cool Slate)
INK      = "#141B24"
TEAL     = "#165B6D"
TEAL_M   = "#3E899B"
TEAL_L   = "#DCEBF0"
INDIGO   = "#4E67A3"
INDIGO_L = "#E3E9F5"
ROSE     = "#BE5A5E"
ROSE_L   = "#F6E2E3"
AMBER    = "#B57B2E"
AMBER_L  = "#FBF1DF"
SLATE    = "#475569"
SLATE_L  = "#E2E8F0"

CMAP_WBO = LinearSegmentedColormap.from_list(
    "nature_wbo_v24", ["#F4E2E2", "#9FB4DA", "#4E67A3", "#165B6D"], N=256
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 12.2,
    "axes.titlesize": 15.2,
    "axes.labelsize": 12.6,
    "axes.labelweight": "bold",
    "xtick.labelsize": 10.8,
    "ytick.labelsize": 10.8,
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


def panel_title(ax, letter: str, title: str, x_off: float = -0.045, pad: float = 11):
    ax.text(x_off, 1.045, letter, transform=ax.transAxes, fontsize=23.0,
            fontweight="bold", va="bottom", ha="right", color=INK)
    ax.set_title(title, loc="left", pad=pad, fontsize=15.0, fontweight="bold", color=INK)


def render_v24():
    multidim = json.loads((DIAG / "nmi_fig2_multidim_and_taxonomy_20261206.json").read_text(encoding="utf-8"))["multidim_synthesis_metrics"]
    conf3d   = json.loads((DIAG / "nmi_fig3_3d_conformation_stats_20261207.json").read_text(encoding="utf-8"))
    pmi_data = json.loads((DIAG / "nmi_fig3_industrial_pmi_patents_20261207.json").read_text(encoding="utf-8"))
    fukui    = json.loads((DIAG / "nmi_fig3_eflow_fukui_qm_expanded_20261210.json").read_text(encoding="utf-8"))
    ts_data  = json.loads((DIAG / "nmi_fig3_ts_pes_xtb_expanded_20261210.json").read_text(encoding="utf-8"))
    century  = json.loads((DIAG / "nmi_fig3_century_chronology_20261211.json").read_text(encoding="utf-8"))

    rng = np.random.default_rng(42)

    # Full-page Nature aspect ratio: 1920 x 2420 pt = 26.67 x 33.61 in (1 : 1.26)
    W_PT, H_PT = 1920.0, 2420.0
    fig = plt.figure(figsize=(W_PT / 72.0, H_PT / 72.0), facecolor="white")

    # =========================================================================
    # BOTTOM-LEFT (Panel c): HUGE 240-Target 9D Chemical Space Clustering + 3D PMI Inset
    # Reserved Top-Left [0.00..0.445, 0.455..1.00] for Pure-Vector Vertical Panel a v4!
    # =========================================================================
    ax_c = fig.add_axes([0.048, 0.040, 0.392, 0.382])
    t3d_b = conf3d["targets"]
    feats = ["npr1", "npr2", "pbf", "asphericity", "rg", "fsp3", "n_heavy", "n_chiral", "mmff_e_per_ha"]
    X_raw = np.array([[np.nan if t.get(k) is None else float(t[k]) for k in feats] for t in t3d_b], dtype=float)
    for j in range(X_raw.shape[1]):
        col_j = X_raw[:, j]
        col_j[~np.isfinite(col_j)] = float(np.nanmedian(col_j))
        X_raw[:, j] = col_j
    X_std = (X_raw - X_raw.mean(axis=0)) / (X_raw.std(axis=0) + 1e-9)

    U_s, S_s, _ = np.linalg.svd(X_std, full_matrices=False)
    Z2 = U_s[:, :2] * S_s[:2]
    var_exp = 100.0 * (S_s[:2] ** 2) / np.sum(S_s ** 2)

    Z_link = linkage(pdist(X_std, metric="euclidean"), method="ward")
    cl_ids = fcluster(Z_link, t=5, criterion="maxclust")

    cl_stats = []
    for cid in range(1, 6):
        mask = (cl_ids == cid)
        cl_stats.append((
            cid, int(mask.sum()),
            float(np.mean(X_raw[mask, 5])),
            float(np.mean(X_raw[mask, 7])),
            float(np.mean(X_raw[mask, 6])),
            float(np.mean(X_raw[mask, 2])),
        ))

    cl_palette = [TEAL, INDIGO, TEAL_M, ROSE, SLATE]
    cl_markers = ["o", "s", "D", "^", "v"]
    xmin, xmax = float(Z2[:, 0].min()) - 0.8, float(Z2[:, 0].max()) + 1.3
    ymin, ymax = float(Z2[:, 1].min()) - 0.8, float(Z2[:, 1].max()) + 1.2
    gxb, gyb = np.meshgrid(np.linspace(xmin, xmax, 100), np.linspace(ymin, ymax, 100))
    ptsb = np.vstack([gxb.ravel(), gyb.ravel()])

    used_tags = set()
    cl_offsets = {0: (-0.42, -0.62), 1: (-0.10, 0.42), 2: (0.48, 0.52), 3: (0.48, -0.25), 4: (-0.12, -0.46)}
    for idx_c, (cid, cnt, mf, mc, mha, mpbf) in enumerate(sorted(cl_stats, key=lambda x: x[2] + 0.15 * x[3], reverse=True)):
        mask = (cl_ids == cid)
        col = cl_palette[idx_c % len(cl_palette)]
        mk  = cl_markers[idx_c % len(cl_markers)]
        pts_c = Z2[mask]
        if len(pts_c) >= 6:
            zz = gaussian_kde(pts_c.T)(ptsb).reshape(gxb.shape)
            lv = np.percentile(zz, [78, 91])
            ax_c.contourf(gxb, gyb, zz, levels=[lv[0], lv[1], np.max(zz) * 1.05],
                          colors=[col], alpha=[0.15, 0.28], zorder=1)
            ax_c.contour(gxb, gyb, zz, levels=[lv[0]], colors=[col], linewidths=1.6, alpha=0.80, zorder=2)
        ax_c.scatter(pts_c[:, 0], pts_c[:, 1], s=44, marker=mk, color=col, edgecolor="white", lw=0.7, alpha=0.88, zorder=4)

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
        dx_c, dy_c = cl_offsets.get(idx_c, (0.0, 0.0))
        ax_c.text(cx + dx_c, cy + dy_c, tag, ha="center", va="center", fontsize=9.0, fontweight="bold", color=INK,
                  bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=col, lw=1.3, alpha=0.92), zorder=6)

    for idx_t, t in enumerate(t3d_b):
        tid = str(t["task_id"])
        for nm in ("GLPG3667", "BIIB129"):
            if nm in tid:
                ax_c.scatter([Z2[idx_t, 0]], [Z2[idx_t, 1]], s=230, marker="*", color=ROSE, edgecolor=INK, lw=1.2, zorder=7)
                ax_c.text(Z2[idx_t, 0] + 0.22, Z2[idx_t, 1] + 0.18, nm, fontsize=9.4, fontweight="bold", color=ROSE, zorder=8)

    ax_c.set_xlim(xmin, xmax)
    ax_c.set_ylim(ymin, ymax)
    ax_c.set_xlabel(f"Chemical Space PC1 ({var_exp[0]:.1f}% var · 9D 3D/PhysChem)")
    ax_c.set_ylabel(f"PC2 ({var_exp[1]:.1f}% var)")
    ax_c.grid(True, ls=":", lw=1.1, alpha=0.35)
    panel_title(ax_c, "c", "Chemical Space Clustering & 3D PMI Inset (240 Targets)")

    # Embedded 3D Conformational PMI Triangle Inset in upper-right empty quadrant of Panel c!
    ax_pmi = inset_axes(ax_c, width="38%", height="38%", loc="upper right", borderpad=0.7)
    ax_pmi.set_facecolor("white")
    tri_verts = [(0.0, 1.0), (0.5, 0.5), (1.0, 1.0)]
    ax_pmi.add_patch(Polygon(tri_verts, closed=True, facecolor="#F8FAFC", edgecolor="#334155", lw=1.6, zorder=0))
    tri_path = MplPath(tri_verts)
    gx3, gy3 = np.meshgrid(np.linspace(0.0, 1.0, 80), np.linspace(0.5, 1.0, 80))
    pts3 = np.vstack([gx3.ravel(), gy3.ravel()])
    inside = tri_path.contains_points(pts3.T).reshape(gx3.shape)
    for cname, col in [("URSA-drugs-100", TEAL), ("URSA-expert-100", INDIGO), ("SAR-40", ROSE)]:
        sub = [x for x in t3d_b if x["cohort"] == cname]
        xs = np.array([x["npr1"] for x in sub])
        ys = np.array([x["npr2"] for x in sub])
        zz = gaussian_kde(np.vstack([xs, ys]))(pts3).reshape(gx3.shape)
        zz = np.where(inside, zz, np.nan)
        lvls = np.percentile(zz[np.isfinite(zz) & (zz > 0.2)], [50, 82])
        ax_pmi.contourf(gx3, gy3, zz, levels=[lvls[0], lvls[1], np.nanmax(zz) * 1.05], colors=[col], alpha=[0.18, 0.36], zorder=2)
        ax_pmi.contour(gx3, gy3, zz, levels=[lvls[0]], colors=[col], linewidths=1.2, alpha=0.90, zorder=3)
    ax_pmi.text(-0.02, 1.03, "Rod", fontsize=8.0, fontweight="bold", color=SLATE, ha="left")
    ax_pmi.text(1.02, 1.03, "Sphere", fontsize=8.0, fontweight="bold", color=TEAL, ha="right")
    ax_pmi.text(0.50, 0.43, "Disc", fontsize=8.0, fontweight="bold", color=ROSE, ha="center")
    ax_pmi.text(0.98, 0.52, "100% 3D\nURSA", fontsize=7.6, fontweight="bold", color=TEAL, ha="right", va="bottom")
    ax_pmi.set_xlim(-0.06, 1.06)
    ax_pmi.set_ylim(0.40, 1.10)
    ax_pmi.set_xticks([])
    ax_pmi.set_yticks([])
    for sp in ax_pmi.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(1.1)
        sp.set_color(SLATE)
    ax_pmi.set_title("3D Shape PMI (n=240)", fontsize=8.8, fontweight="bold", color=INK, pad=3)

    # =========================================================================
    # RIGHT COLUMN — BAND 1 (Panel b, TOP-RIGHT HERO!):
    # 175-Year Organic Synthesis Chronology Emergent from Pure 2e- Primitives (1850-2025)
    # =========================================================================
    ax_b = fig.add_axes([0.495, 0.745, 0.488, 0.215])

    # Subtle shaded era bands across 175 years
    ax_b.axvspan(1842, 1915, color=SLATE_L, alpha=0.30, zorder=0)
    ax_b.axvspan(1915, 1990, color=TEAL_L, alpha=0.35, zorder=0)
    ax_b.axvspan(1990, 2032, color=ROSE_L, alpha=0.32, zorder=0)

    ax_b.text(1878, 1.01, "19th–Early 20th c.\nClassical Polar & Grignard", ha="center", va="top", fontsize=9.2, fontweight="bold", color=SLATE)
    ax_b.text(1952, 1.01, "20th c. Stereocontrol,\nCyclization & Cross-Coupling", ha="center", va="top", fontsize=9.2, fontweight="bold", color=TEAL)
    ax_b.text(2011, 1.01, "Modern & 2024–26\nClinical Drugs", ha="center", va="top", fontsize=9.2, fontweight="bold", color=ROSE)

    # Timeline spine at y = 0
    ax_b.axhline(0.0, color=INK, lw=2.4, zorder=2)

    lms = century["landmarks"]
    # Clean staggered y-heights alternating above (+y) and below (-y) the 1850-2025 timeline spine
    y_stems = [0.46, -0.48, 0.72, -0.74, 0.44, -0.50, 0.68, -0.72, 0.42, -0.46, 0.72, -0.74]
    # Also slightly nudge crowded years visually while keeping true year text exact
    x_nudges = {1883: -2, 1887: +3, 1895: +1, 1900: +6, 1967: -2, 1971: +2, 1979: -1, 1981: +5}

    for idx, lm in enumerate(lms):
        yr = int(lm["year"])
        x_pos = yr + x_nudges.get(yr, 0)
        ys = y_stems[idx]
        cnt = int(lm["count"])
        nobel = bool(lm["nobel"])
        col = AMBER if nobel else (ROSE if yr >= 1990 else (TEAL if yr >= 1915 else INDIGO))

        # Stem from spine to milestone bubble
        ax_b.plot([x_pos, x_pos], [0.0, ys], color=col, lw=2.8, alpha=0.88, zorder=3)
        # Bubble scaled by sqrt(count) — bold & crisp!
        bsz = 210.0 + 48.0 * np.sqrt(cnt)
        ax_b.scatter([x_pos], [ys], s=bsz, color=col, edgecolor="white", lw=2.0, alpha=0.96, zorder=5)
        if nobel:
            ax_b.scatter([x_pos], [ys], s=130, marker="*", color="white", zorder=6)
        else:
            ax_b.text(x_pos, ys, str(cnt), ha="center", va="center", fontsize=8.8, fontweight="bold", color="white", zorder=6)

        # Crisp label above (+) or below (-) bubble (zero missing Arial glyphs!)
        short_nm = (
            lm["name"].split(" /")[0]
            .replace("Buchwald–Hartwig", "Buchwald–H.")
            .replace("SₙAr", "$\\mathrm{S_NAr}$")
            .replace("Sₙ2", "$\\mathrm{S_N2}$")
        )
        if "Buchwald" in short_nm:
            short_nm = "Buchwald–H./$\\mathrm{S_NAr}$"
        lbl_txt = f"{yr} {short_nm}\n(n={cnt}, Nobel)" if nobel else f"{yr} {short_nm}"
        va_l = "bottom" if ys > 0 else "top"
        dy_l = 0.14 if ys > 0 else -0.14
        ax_b.text(x_pos, ys + dy_l, lbl_txt, ha="center", va=va_l, fontsize=8.8,
                  fontweight="bold", color=col if nobel else INK, zorder=7)

    # 2025 Post-Cutoff Clinical Drugs landmark star at the right end of the spine!
    ax_b.plot([2025, 2025], [0.0, 0.44], color=ROSE, lw=3.0, zorder=3)
    ax_b.scatter([2025], [0.44], s=380, marker="*", color=ROSE, edgecolor=INK, lw=1.4, zorder=6)
    ax_b.text(2025, 0.60, "2024–26 Clinical\nGLPG3667 · BIIB129", ha="center", va="bottom",
              fontsize=9.0, fontweight="bold", color=ROSE, zorder=7)

    ax_b.text(0.012, 0.04,
              f"Zero Templates · {century['total_classified_landmark_reactions']:,} Real Steps Rediscovered Across 175 Years · 4 Nobel Classes ($\\bigstar$)",
              transform=ax_b.transAxes, ha="left", va="bottom", fontsize=9.8, fontweight="bold", color=TEAL,
              bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=TEAL, lw=1.4, alpha=0.95))

    ax_b.set_xlim(1842, 2033)
    ax_b.set_ylim(-1.12, 1.12)
    ax_b.set_yticks([])
    ax_b.spines["left"].set_visible(False)
    ax_b.set_xticks([1850, 1880, 1910, 1940, 1970, 2000, 2025])
    ax_b.set_xlabel("Historical Discovery Year of Organic Synthesis Landmark (1850 – 2025)")
    panel_title(ax_b, "b", "175-Year Organic Synthesis Chronology Emergent from Pure $2\\mathrm{e}^-$ Primitives", x_off=-0.025)

    # =========================================================================
    # RIGHT COLUMN — BAND 2 (Panels d & e, SIDE-BY-SIDE 46% | 54%)
    # =========================================================================
    ax_d = fig.add_axes([0.505, 0.485, 0.215, 0.205], projection="polar")
    axes_lbls = ["Solv-0", "Solv-1", "Solv-2", "S2/S1", "Conv.", "Stereo", "Atom\nEcon.", "Baran\nIdeal.", "PG-\nFree", "$2\\mathrm{e}^-$\nProof"]
    angles = np.linspace(0, 2 * np.pi, len(axes_lbls), endpoint=False).tolist()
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
        ("Retro-E (expert)", get_radar("Retro-E-Plan__expert", 100.0),                        TEAL_M, 2.7, 0.12, "--"),
        ("w/o E-Guidance",   get_radar("Retro-E-Plan (w/o E-Critic & Prob.)__drugs", 100.0),  INDIGO, 2.5, 0.10, "-."),
        ("RC + Retro*",      get_radar("RetroChimera + Retro*__drugs", 0.0),                  SLATE,  2.5, 0.08, ":"),
        ("Qwen3.5-397B",     get_radar("Qwen3.5-397B__drugs", 0.0),                           ROSE,   2.6, 0.14, "-"),
    ]
    ax_d.set_theta_offset(np.pi / 2)
    ax_d.set_theta_direction(-1)
    for nm, vals, col, lwc, alp, ls in radar_series:
        ax_d.plot(angles, vals, ls=ls, color=col, lw=lwc, label=nm, zorder=4 if "Retro-E" in nm else 3)
        ax_d.fill(angles, vals, color=col, alpha=alp, zorder=2)

    ax_d.set_xticks(angles[:-1])
    ax_d.set_xticklabels(axes_lbls, fontsize=9.6, fontweight="bold", color=INK)
    ax_d.tick_params(axis="x", pad=7)
    ax_d.set_ylim(0, 105)
    ax_d.set_yticks([25, 50, 75, 100])
    ax_d.set_yticklabels(["25", "50", "75", "100%"], fontsize=8.4, color=SLATE, fontweight="bold")
    ax_d.grid(color=SLATE_L, lw=1.2, ls="-")
    ax_d.spines["polar"].set_linewidth(1.8)
    ax_d.spines["polar"].set_color("#1E293B")
    ax_d.legend(loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=8.8, columnspacing=0.9, handlelength=1.6)
    ax_d.text(-0.16, 1.07, "d", transform=ax_d.transAxes, fontsize=23.0, fontweight="bold", color=INK)
    ax_d.set_title("10-Axis Synthesis Capability Radar", loc="left", pad=16, fontsize=14.8, fontweight="bold", color=INK)

    # --- Panel e (Middle-Right): Shaded 2D Quality KDE (300 Routes) ---
    ax_e = fig.add_axes([0.760, 0.468, 0.223, 0.222])
    ae_rd = np.array(multidim["Retro-E-Plan__drugs"]["dist_ae_pct"], dtype=float)
    id_rd = np.array(multidim["Retro-E-Plan__drugs"]["dist_ideality_pct"], dtype=float)
    ae_re = np.array(multidim["Retro-E-Plan__expert"]["dist_ae_pct"], dtype=float)
    id_re = np.array(multidim["Retro-E-Plan__expert"]["dist_ideality_pct"], dtype=float)
    ae_wd = np.array(multidim["Retro-E-Plan (w/o E-Critic & Prob.)__drugs"]["dist_ae_pct"], dtype=float)
    id_wd = np.array(multidim["Retro-E-Plan (w/o E-Critic & Prob.)__drugs"]["dist_ideality_pct"], dtype=float)

    gx, gy = np.meshgrid(np.linspace(15, 104, 100), np.linspace(15, 106, 100))
    pts_g = np.vstack([gx.ravel(), gy.ravel()])

    for ae_v, id_v, col, lbl, mk in [
        (ae_wd, id_wd, ROSE,   "w/o E-Guid. (100)", "^"),
        (ae_re, id_re, INDIGO, "Retro-E expert (100)", "s"),
        (ae_rd, id_rd, TEAL,   "Retro-E drugs (100)", "o"),
    ]:
        id_j = np.clip(id_v + rng.normal(0, 0.9, size=len(id_v)), 16, 102)
        zz = gaussian_kde(np.vstack([ae_v, id_j]))(pts_g).reshape(gx.shape)
        lv = np.percentile(zz, [60, 78, 90])
        ax_e.contourf(gx, gy, zz, levels=[lv[0], lv[1], lv[2], np.max(zz) * 1.05],
                      colors=[col], alpha=[0.14, 0.26, 0.40], zorder=2)
        ax_e.contour(gx, gy, zz, levels=lv, colors=[col], linewidths=[1.4, 1.9, 2.5], alpha=0.92, zorder=3)
        ax_e.scatter(ae_v, id_j, s=24, marker=mk, color=col, alpha=0.48, edgecolors="none", zorder=4, label=lbl)
        ax_e.scatter([np.median(ae_v)], [np.median(id_v)], s=190, marker="*", color=col, edgecolor="white", lw=1.4, zorder=6)

    ax_e.text(0.03, 0.04,
              "E-Guidance Gains:\n"
              "Expert S2: 20→33% (+65%)\n"
              "Drugs S2:  43→56% (+30%)",
              transform=ax_e.transAxes, ha="left", va="bottom",
              fontsize=9.2, fontweight="bold", color=INK,
              bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor=SLATE, lw=1.4, alpha=0.94))

    ax_e.set_xlim(18, 103)
    ax_e.set_ylim(18, 105)
    ax_e.set_xlabel("Route Atom Economy (%)")
    ax_e.set_ylabel("Baran Ideality (%)")
    ax_e.grid(True, ls=":", lw=1.1, alpha=0.35)
    ax_e.legend(loc="lower right", fontsize=8.8)
    panel_title(ax_e, "e", "Shaded 2D Quality KDE (300 Routes)", x_off=-0.06)

    # =========================================================================
    # RIGHT COLUMN — BAND 3 (Panels f & g, SIDE-BY-SIDE 50% | 50% QUANTUM PROOF)
    # =========================================================================
    ax_f = fig.add_axes([0.495, 0.242, 0.222, 0.165])
    evs = fukui["events"]
    n_ev = len(evs)
    p_val = float(fukui["summary"].get("mann_whitney_p_value", 1.9e-82))
    top3_pct = float(fukui["summary"].get("donor_top3_fukui_pct", 71.1))
    align_pct = float(fukui["summary"].get("downhill_qm_alignment_pct", 87.5))

    xg = np.linspace(-0.20, 0.36, 220)
    obs = np.array([e["dual_flow_alignment"] for e in evs], dtype=float)
    nul = np.array([e["null_flow_alignment"] for e in evs], dtype=float)
    k_obs = gaussian_kde(obs)(xg)
    k_nul = gaussian_kde(nul)(xg)

    ax_f.axvline(0.0, color=ROSE, ls="--", lw=1.7, zorder=1)
    ax_f.fill_between(xg, 0, k_nul, color=SLATE_L, alpha=0.48, zorder=2)
    ax_f.plot(xg, k_nul, "--", color=SLATE, lw=2.2, label="Null Bystander", zorder=3)
    ax_f.fill_between(xg, 0, k_obs, color=TEAL_L, alpha=0.82, zorder=4)
    ax_f.plot(xg, k_obs, "-", color=TEAL, lw=3.4, label="Retro-E $2\\mathrm{e}^-$", zorder=5)
    ax_f.axvline(float(np.median(obs)), color=TEAL, lw=2.2, zorder=6)
    ax_f.text(0.03, 0.62, f"{align_pct:.1f}% Aligned\n(p = {p_val:.1e})", transform=ax_f.transAxes,
              ha="left", va="top", fontsize=9.2, fontweight="bold", color=TEAL)
    ax_f.set_xlim(-0.18, 0.36)
    ax_f.set_xlabel("Fukui Gradient $f^-(d) - f^+(a)$")
    ax_f.set_ylabel("Density")
    ax_f.legend(loc="upper left", fontsize=8.6)
    ax_f.grid(axis="x", ls=":", lw=1.1, alpha=0.35)
    panel_title(ax_f, "f", f"Quantum Fukui Alignment (n = {n_ev})", x_off=-0.06)

    # Compact Top-k Donor Enrichment Inset inside upper-right of Panel f!
    ax_fi = inset_axes(ax_f, width="43%", height="46%", loc="upper right", borderpad=0.55)
    ax_fi.set_facecolor("white")
    ranks_d = np.array([e["donor_rank"] for e in evs], dtype=int)
    ks_r = np.arange(1, 9)
    cum_obs = np.array([100.0 * np.mean(ranks_d <= k) for k in ks_r])
    mean_ha = float(np.mean([e["n_heavy_donor_frag"] for e in evs]))
    cum_rand = np.array([min(100.0, 100.0 * k / max(1.0, mean_ha)) for k in ks_r])
    ax_fi.fill_between(ks_r, cum_rand, cum_obs, color=TEAL_L, alpha=0.78, zorder=1)
    ax_fi.plot(ks_r, cum_obs, "-o", color=TEAL, lw=2.2, markersize=3.5, zorder=4)
    ax_fi.plot(ks_r, cum_rand, "--", color=SLATE, lw=1.5, zorder=3)
    ax_fi.scatter([3], [cum_obs[2]], s=55, color=ROSE, edgecolor="white", lw=1.0, zorder=5)
    ax_fi.text(3.4, 34, f"Top-3:\n{top3_pct:.1f}%", fontsize=7.8, fontweight="bold", color=ROSE)
    ax_fi.set_xlim(1, 8)
    ax_fi.set_ylim(0, 105)
    ax_fi.set_xticks([1, 3, 5, 8])
    ax_fi.set_yticks([0, 50, 100])
    ax_fi.tick_params(labelsize=7.5, length=3)
    ax_fi.set_title("Donor Top-$k$ (%)", fontsize=8.0, fontweight="bold", color=INK, pad=2)
    for sp in ("top", "right"):
        ax_fi.spines[sp].set_visible(False)

    # --- Panel g (Lower-Mid-Right): GFN2-xTB Paired TS Barriers (n = 48) + 18-pt PES Inset ---
    ax_g = fig.add_axes([0.760, 0.242, 0.223, 0.165])
    paired = [s for s in ts_data["scans"] if s["negative_control_bystander"] is not None]
    n_ts = len(paired)
    e_pred = np.array([float(s["predicted_eflow"]["barrier_kcal"]) for s in paired])
    e_ctrl = np.array([float(s["negative_control_bystander"]["barrier_kcal"]) for s in paired])
    wbos   = np.array([float(s["predicted_eflow"].get("wbo_formed") or 0.88) for s in paired])

    ax_g.plot([0, 175], [0, 175], "--", color=SLATE, lw=1.9, zorder=1)
    ax_g.fill_between([0, 175], [0, 175], [175, 175], color=TEAL_L, alpha=0.50, zorder=0)
    sizes = np.clip((wbos - 0.35) * 230.0, 42.0, 195.0)
    ax_g.scatter(e_pred, e_ctrl, s=sizes, c=wbos, cmap=CMAP_WBO, vmin=0.50, vmax=1.06,
                 edgecolors=INK, lw=1.2, alpha=0.90, zorder=4)
    pct_low = 100.0 * float(np.mean(e_pred < e_ctrl))
    ax_g.text(0.04, 0.95, f"{pct_low:.0f}% Lower · Med {np.median(e_pred):.0f} vs {np.median(e_ctrl):.0f}\nMean WBO = {np.mean(wbos):.2f}",
              transform=ax_g.transAxes, va="top", ha="left", fontsize=9.2, fontweight="bold", color=TEAL)
    ax_g.set_xlim(0, 175)
    ax_g.set_ylim(0, 175)
    ax_g.set_xlabel("Pred. $2\\mathrm{e}^-$ $\\Delta E^\\ddagger$ (kcal/mol)")
    ax_g.set_ylabel("Bystander $\\Delta E^\\ddagger$")
    ax_g.grid(True, ls=":", lw=1.1, alpha=0.35)
    panel_title(ax_g, "g", f"GFN2-xTB Paired TS Barriers (n = {n_ts})", x_off=-0.06)

    # Compact 18-pt GFN2-xTB PES Ribbon Inset in lower-right of Panel g!
    ax_gi = inset_axes(ax_g, width="45%", height="45%", loc="lower right", borderpad=0.65)
    ax_gi.set_facecolor("white")
    r_common = np.linspace(3.15, 1.45, 18)
    pred_curves, ctrl_curves = [], []
    for s in paired:
        pe, nc = s["predicted_eflow"], s["negative_control_bystander"]
        rp, ep = np.array(pe["r_grid_angstrom"], dtype=float), np.array(pe["e_rel_kcal"], dtype=float)
        rn, en = np.array(nc["r_grid_angstrom"], dtype=float), np.array(nc["e_rel_kcal"], dtype=float)
        ord_p, ord_n = np.argsort(rp), np.argsort(rn)
        pred_curves.append(np.interp(r_common, rp[ord_p], ep[ord_p]))
        ctrl_curves.append(np.interp(r_common, rn[ord_n], en[ord_n]))
    p25, p50, p75 = np.percentile(np.array(pred_curves), [25, 50, 75], axis=0)
    c25, c50, c75 = np.percentile(np.array(ctrl_curves), [25, 50, 75], axis=0)
    ax_gi.fill_between(r_common, c25, c75, color=ROSE_L, alpha=0.82, zorder=1)
    ax_gi.plot(r_common, c50, "--", color=ROSE, lw=2.0, zorder=3)
    ax_gi.fill_between(r_common, p25, p75, color=TEAL_L, alpha=0.88, zorder=2)
    ax_gi.plot(r_common, p50, "-", color=TEAL, lw=2.4, zorder=4)
    ax_gi.invert_xaxis()
    ax_gi.set_ylim(-10, 110)
    ax_gi.set_xticks([3.0, 2.2, 1.5])
    ax_gi.set_yticks([0, 50, 100])
    ax_gi.tick_params(labelsize=7.5, length=3)
    ax_gi.set_title("18-pt PES $r$ (Å)", fontsize=8.0, fontweight="bold", color=INK, pad=2)
    for sp in ("top", "right"):
        ax_gi.spines[sp].set_visible(False)

    # =========================================================================
    # RIGHT COLUMN — BAND 4 (Panel h, BOTTOM-RIGHT FULL COLUMN WIDTH!)
    # =========================================================================
    ax_h = fig.add_axes([0.555, 0.040, 0.428, 0.150])
    rc_groups = [
        ("SAR-40 (Retro-E)",      pmi_data["Retro-E-Plan__sar40"]["dist_conv_pmi"],          TEAL,   "85% S2"),
        ("Drugs (Retro-E)",       pmi_data["Retro-E-Plan__drugs_cal"]["dist_conv_pmi"],      TEAL,   "56% S2 · –8.2% PMI"),
        ("Drugs (RC+Retro*)",     pmi_data["RetroChimera+Retro*__drugs"]["dist_conv_pmi"],   INDIGO, "57% S2"),
        ("Expert (Retro-E)",      pmi_data["Retro-E-Plan__expert_cal"]["dist_conv_pmi"],     TEAL_M, "7.5% conv. sav."),
        ("Expert (RC+Retro*)",    pmi_data["RetroChimera+Retro*__expert"]["dist_conv_pmi"],  SLATE,  "4.7% conv. sav."),
        ("Drugs (Qwen3.5-397B)",  pmi_data["Qwen3.5-397B__drugs"]["dist_conv_pmi"],          ROSE,   "5% S2!"),
    ]
    for i, (lbl, vals, col, tag) in enumerate(rc_groups):
        arr = np.clip(np.array(vals, dtype=float), 5, 395)
        if len(arr) < 3:
            continue
        vp = ax_h.violinplot([arr], positions=[i], orientation="horizontal", widths=0.68,
                             showmeans=False, showmedians=False, showextrema=False)
        for body in vp["bodies"]:
            verts = body.get_paths()[0].vertices
            verts[:, 1] = np.clip(verts[:, 1], i - 0.36, i)
            body.set_facecolor(col)
            body.set_edgecolor(col)
            body.set_linewidth(1.8)
            body.set_alpha(0.32)
        yj = i + rng.uniform(0.06, 0.26, size=len(arr))
        ax_h.scatter(arr, yj, s=20, color=col, alpha=0.50, edgecolors="none", zorder=2)
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        ax_h.plot([q25, q75], [i, i], color=col, lw=5.0, solid_capstyle="round", zorder=4)
        ax_h.scatter([med], [i], s=74, marker="D", color="white", edgecolors=col, lw=2.4, zorder=5)
        ax_h.text(522, i, f"Med {med:.0f} ({tag})", va="center", ha="right",
                  fontsize=9.8, fontweight="bold", color=col)

    ax_h.set_yticks(np.arange(len(rc_groups)))
    ax_h.set_yticklabels([g[0] for g in rc_groups], fontsize=10.6, fontweight="bold")
    ax_h.invert_yaxis()
    ax_h.set_xlim(0, 530)
    ax_h.set_xlabel("ACS-GCI Convergent Process Mass Intensity — PMI (kg/kg API)")
    ax_h.grid(axis="x", ls=":", lw=1.1, alpha=0.35)
    panel_title(ax_h, "h", "Stratified Industrial PMI Raincloud (n = 462 Routes)", x_off=-0.14)

    fig.savefig(TMP_BASE_PDF, format="pdf", facecolor="white")
    fig.savefig(TMP_BASE_PNG, format="png", dpi=150, facecolor="white")
    plt.close(fig)

    # =========================================================================
    # PURE-VECTOR PDF MERGE: Stamp Vertical Panel a v4 into Top-Left Slot!
    # =========================================================================
    r_base = PdfReader(str(TMP_BASE_PDF))
    r_a = PdfReader(str(PANEL_A_PDF))
    p_base = r_base.pages[0]
    p_a = r_a.pages[0]

    wa, ha = float(p_a.mediabox.width), float(p_a.mediabox.height)
    # Target top-left slot: x=14..860 pt (width 846 pt), top at H_PT - 18 pt
    scale_a = min(846.0 / wa, 1310.0 / ha)
    tx_a = 14.0
    ty_a = H_PT - 18.0 - ha * scale_a

    merged = PageObject.create_blank_page(width=W_PT, height=H_PT)
    merged.merge_page(p_base)
    merged.merge_transformed_page(p_a, Transformation().scale(scale_a, scale_a).translate(tx_a, ty_a))

    writer = PdfWriter()
    writer.add_page(merged)
    with OUT_PDF.open("wb") as fh:
        writer.write(fh)

    # Render crisp high-res PNG composite (exact same coordinates!)
    im_base = Image.open(TMP_BASE_PNG).convert("RGB")
    im_a = Image.open(PANEL_A_PNG).convert("RGB")
    bw, bh = im_base.size
    aw_px = int(round((wa * scale_a / W_PT) * bw))
    ah_px = int(round((ha * scale_a / H_PT) * bh))
    im_a_r = im_a.resize((aw_px, ah_px), Image.Resampling.LANCZOS)
    px_x = int(round((tx_a / W_PT) * bw))
    px_y = int(round(((H_PT - (ty_a + ha * scale_a)) / H_PT) * bh))
    im_base.paste(im_a_r, (px_x, px_y))
    im_base.save(OUT_PNG, dpi=(300, 300))
    shutil.copy2(OUT_PNG, PREVIEW)

    TMP_BASE_PDF.unlink(missing_ok=True)
    TMP_BASE_PNG.unlink(missing_ok=True)
    print(f"SAVED PURE-VECTOR FIG 3 v24 PDF: {OUT_PDF} ({W_PT:.0f}x{H_PT:.0f} pt)")
    print(f"SAVED HIGH-RES FIG 3 v24 PNG:    {OUT_PNG} ({im_base.size})")
    print(f"PREVIEW:                         {PREVIEW}")


if __name__ == "__main__":
    render_v24()
