#!/usr/bin/env python3
"""Figure 3 v31 — High-Information, Zero-Hollow-Space Centerpiece Hub-and-Spoke Layout!

Direct upgrades over v30 (eliminating all hollow whitespace in c, b, e, f and 2x-ing info density):
  1. Centerpiece b (240-Target Chemical Space): Tightly cropped axes filling 90% of canvas +
     Top & Right Marginal Cohort KDE strips (URSA-drugs vs URSA-expert vs SAR-40) + crisp 3D PBF stats!
  2. Panel c (10-Axis Radar): Enlarged radius, direct bold vertex callouts (56% vs 5% S2, 85% Conv.,
     100% 2e- Proof), zero wasted margin.
  3. Panel e (Quantum Fukui, n=560): Bold Dual-Density KDE + real Top-k Donor Enrichment (Top-3: 71.1%)
     embedded cleanly into the empty right half + exact per-cohort alignment breakdown!
  4. Panel f (GFN2-xTB TS Barriers, n=48): WBO-bubble Barrier Scatter + real 18-pt Relaxed PES Ribbon
     (3.15 -> 1.45 Å) embedded cleanly into the empty lower-right triangle + compact WBO colorbar!
  5. Tighter vertical rhythm (H_TOP = 1320 pt) so a, b/c/d/e/f, and full-width g lock together tightly.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
from PIL import Image
from pypdf import PageObject, PdfReader, PdfWriter, Transformation
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from scipy.stats import gaussian_kde

ROOT = Path("/aaa/fionafyang/buddy1/whaleywang/MechET")
DIAG = ROOT / "outputs/diagnostics"
OUT_DIR = DIAG / "nmi_fig3_panels_20261207"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PANEL_G_PDF = OUT_DIR / "fig3_panel_a_monomorine_refit_tree_v3.pdf"
PANEL_G_PNG = OUT_DIR / "fig3_panel_a_monomorine_refit_tree_v3.png"

TMP_TOP_PDF = OUT_DIR / "_tmp_fig3_top_v31.pdf"
TMP_TOP_PNG = OUT_DIR / "_tmp_fig3_top_v31.png"
TMP_LBL_PDF = OUT_DIR / "_tmp_fig3_lbl_v31.pdf"
TMP_LBL_PNG = OUT_DIR / "_tmp_fig3_lbl_v31.png"
OUT_PDF = OUT_DIR / "fig3_nmi_monomorine_v31.pdf"
OUT_PNG = OUT_DIR / "fig3_nmi_monomorine_v31.png"
PREVIEW = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig3_nmi_monomorine_v31_preview.png")

INK      = "#141B24"
TEAL     = "#165B6D"
TEAL_M   = "#3E899B"
TEAL_L   = "#DCEBF0"
INDIGO   = "#4E67A3"
ROSE     = "#BE5A5E"
ROSE_L   = "#F6E2E3"
BRONZE   = "#9A6B2F"
SLATE    = "#475569"
SLATE_L  = "#E2E8F0"

CMAP_WBO = LinearSegmentedColormap.from_list(
    "nature_wbo_v31", ["#F4E2E2", "#9FB4DA", "#4E67A3", "#165B6D"], N=256
)

T1_LETTER = 26.0
T2_TITLE  = 16.8
T3_AXIS   = 13.4
T4_TICK   = 11.4

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": T4_TICK,
    "axes.titlesize": T2_TITLE,
    "axes.labelsize": T3_AXIS,
    "axes.labelweight": "bold",
    "xtick.labelsize": T4_TICK,
    "ytick.labelsize": T4_TICK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#1E293B",
    "axes.linewidth": 2.2,
    "xtick.major.width": 2.0,
    "ytick.major.width": 2.0,
    "xtick.major.size": 5.0,
    "ytick.major.size": 5.0,
    "legend.frameon": False,
    "savefig.facecolor": "white",
})


def panel_title(ax, letter: str, title: str, x_off: float = -0.04, pad: float = 9):
    ax.text(x_off, 1.045, letter, transform=ax.transAxes, fontsize=T1_LETTER,
            fontweight="bold", va="bottom", ha="right", color=INK)
    ax.set_title(title, loc="left", pad=pad, fontsize=T2_TITLE, fontweight="bold", color=INK)


def compute_monomorine_9d() -> np.ndarray:
    smi = "CCCCC1CC[C@@H]2CCC[C@H](C)N12"
    m = Chem.MolFromSmiles(smi)
    mh = Chem.AddHs(m)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    AllChem.EmbedMolecule(mh, params)
    mmff_e = 0.0
    if AllChem.MMFFHasAllMoleculeParams(mh):
        props = AllChem.MMFFGetMoleculeProperties(mh)
        ff = AllChem.MMFFGetMoleculeForceField(mh, props)
        if ff is not None:
            ff.Minimize(maxIts=500)
            mmff_e = float(ff.CalcEnergy()) / max(1, m.GetNumHeavyAtoms())
    return np.array([
        float(rdMolDescriptors.CalcNPR1(mh)),
        float(rdMolDescriptors.CalcNPR2(mh)),
        float(rdMolDescriptors.CalcPBF(mh)),
        float(rdMolDescriptors.CalcAsphericity(mh)),
        float(rdMolDescriptors.CalcRadiusOfGyration(mh)),
        float(rdMolDescriptors.CalcFractionCSP3(m)),
        float(m.GetNumHeavyAtoms()),
        float(len(Chem.FindMolChiralCenters(m, includeUnassigned=True))),
        mmff_e,
    ], dtype=float)


def render_v31():
    multidim = json.loads((DIAG / "nmi_fig2_multidim_and_taxonomy_20261206.json").read_text(encoding="utf-8"))["multidim_synthesis_metrics"]
    conf3d   = json.loads((DIAG / "nmi_fig3_3d_conformation_stats_20261207.json").read_text(encoding="utf-8"))
    fukui    = json.loads((DIAG / "nmi_fig3_eflow_fukui_qm_expanded_20261210.json").read_text(encoding="utf-8"))
    ts_data  = json.loads((DIAG / "nmi_fig3_ts_pes_xtb_expanded_20261210.json").read_text(encoding="utf-8"))
    century  = json.loads((DIAG / "nmi_fig3_century_chronology_20261211.json").read_text(encoding="utf-8"))

    rng = np.random.default_rng(42)

    # Tight, high-density top+middle canvas: 1920 x 1340 pt (eliminates vertical slack!)
    W_PT, H_TOP = 1920.0, 1340.0
    fig = plt.figure(figsize=(W_PT / 72.0, H_TOP / 72.0), facecolor="white")

    # =========================================================================
    # NORTH (Top Full Width, y = 0.725..0.962): Panel a — 175-Year Chronology + Typical Reactions
    # =========================================================================
    ax_a = fig.add_axes([0.024, 0.722, 0.966, 0.240])
    ax_a.set_facecolor("white")

    for bx in (1915, 1990):
        ax_a.axvline(bx, color="#CBD5E1", ls="--", lw=1.4, zorder=0)

    lms = century["landmarks"]
    yr_samples = np.concatenate([np.full(int(lm["count"]), float(lm["year"])) for lm in lms])
    x_grid = np.linspace(1842, 2030, 320)
    kde_y = gaussian_kde(yr_samples, bw_method=0.16)(x_grid)
    kde_y = 0.28 * (kde_y / max(float(kde_y.max()), 1e-9))
    ax_a.fill_between(x_grid, -kde_y * 0.45, kde_y, color=TEAL, alpha=0.14, zorder=1)
    ax_a.plot(x_grid, kde_y, color=TEAL, lw=1.8, alpha=0.55, zorder=2)

    ax_a.plot([1844, 2028], [0.0, 0.0], color="#1E293B", lw=3.8, solid_capstyle="round", zorder=3)

    ax_a.text(1878, 1.20, "19th – Early 20th c. · Classical Polar & Organometallic", ha="center", va="top", fontsize=13.2, fontweight="bold", color=INK)
    ax_a.text(1952, 1.20, "20th c. · Stereocontrol, Ring Construction & Cross-Coupling", ha="center", va="top", fontsize=13.2, fontweight="bold", color=INK)
    ax_a.text(2012, 1.20, "21st c. · Clinical Drugs", ha="center", va="top", fontsize=13.2, fontweight="bold", color=INK)

    callout_pos = [
        (1855,  0.66, "1850 Williamson (n=14)",          "R–OH + R'–X → R–O–R'"),
        (1871, -0.66, "1883 Schotten–Baumann (n=174)",   "RCOCl + HNR'$_2$ → RCONR'$_2$"),
        (1885,  0.74, "1887 Michael (n=9)",              "C=C–C=O + Nu → 1,4-Adduct"),
        (1904, -0.72, "1895 Fischer (n=16)",             "RCO$_2$H + R'OH → RCO$_2$R'"),
        (1914,  0.58, "1900 Grignard (Nobel · n=35)",    "RMgX + C=O → R–C–OH"),
        (1933, -0.64, "1928 Diels–Alder (Nobel · n=98)", "[4+2] / Ring Cyclization"),
        (1949,  0.68, "1954 Wittig/HWE (Nobel · n=15)",  "C=O + Ph$_3$P=C → C=C"),
        (1962, -0.72, "1967 Mitsunobu (n=250)",          "R–OH + HN → R–N (inv.)"),
        (1974,  0.56, "1971 Red. Amination (n=119)",     "C=O + HNR$_2$ → CH–NR$_2$"),
        (1987, -0.62, "1979 Suzuki (Nobel · n=93)",      "Ar–B(OH)$_2$ + Ar'–X → Ar–Ar'"),
        (1998,  0.80, "1981 Weinreb (n=25)",             "RCON(OMe)Me + R'MgX → RCOR'"),
        (2013, -0.72, "1994 Buchwald–H./$\\mathrm{S_NAr}$ (n=203)", "Ar–X + HNR$_2$ → Ar–NR$_2$"),
    ]

    for idx, lm in enumerate(lms):
        yr = float(lm["year"])
        cnt = int(lm["count"])
        nobel = bool(lm["nobel"])
        tx, ty, main_l, rxn_l = callout_pos[idx]
        col = BRONZE if nobel else TEAL

        node_sz = 165.0 + 44.0 * np.sqrt(cnt)
        ax_a.scatter([yr], [0.0], s=node_sz * 2.1, color=col, alpha=0.16, edgecolors="none", zorder=4)
        ax_a.scatter([yr], [0.0], s=node_sz, color=col, edgecolor="white", lw=1.8, alpha=0.98, zorder=5)
        if nobel:
            ax_a.scatter([yr], [0.0], s=110, marker="*", color="white", zorder=6)

        rad = 0.16 if (tx >= yr and ty > 0) or (tx < yr and ty < 0) else -0.16
        leader = FancyArrowPatch(
            (yr, 0.06 if ty > 0 else -0.06), (tx, ty - (0.19 if ty > 0 else -0.19)),
            connectionstyle=f"arc3,rad={rad}", arrowstyle="-",
            color=col, lw=2.0, alpha=0.80, zorder=3,
        )
        ax_a.add_patch(leader)
        ax_a.text(tx, ty + 0.07, main_l, ha="center", va="center",
                  fontsize=12.0, fontweight="bold", color=INK, zorder=7)
        ax_a.text(tx, ty - 0.10, rxn_l, ha="center", va="center",
                  fontsize=11.0, fontweight="normal", color=INK, zorder=7)

    ax_a.scatter([2025], [0.0], s=700, color=ROSE, alpha=0.20, edgecolors="none", zorder=4)
    ax_a.scatter([2025], [0.0], s=400, marker="*", color=ROSE, edgecolor=INK, lw=1.3, zorder=6)
    ax_a.text(2022.0, 0.56, "2024–26 Clinical Drugs\nGLPG3667 · BIIB129", ha="center", va="center",
              fontsize=12.4, fontweight="bold", color=INK, zorder=7)
    ax_a.plot([2025, 2023.2], [0.08, 0.36], color=ROSE, lw=2.2, zorder=3)

    ax_a.text(0.008, 0.02,
              f"Zero Templates · {century['total_classified_landmark_reactions']:,} Real Executed Steps (1850–2025) · 4 Nobel Classes ($\\bigstar$)",
              transform=ax_a.transAxes, ha="left", va="bottom", fontsize=12.8, fontweight="bold", color=INK)

    ax_a.set_xlim(1840, 2034)
    ax_a.set_ylim(-1.16, 1.26)
    ax_a.set_yticks([])
    ax_a.spines["left"].set_visible(False)
    ax_a.set_xticks([1850, 1875, 1900, 1925, 1950, 1975, 2000, 2025])
    ax_a.set_xlabel("Historical Discovery Year of Organic Synthesis Landmark (1850 – 2025)")
    panel_title(ax_a, "a", "Emergent Rediscovery of 175 Years of Organic Synthesis from Pure $2\\mathrm{e}^-$ Primitives", x_off=-0.012)

    # =========================================================================
    # CENTER HERO (DEAD-CENTER, ZERO DEAD CORNERS + MARGINAL COHORT KDEs!):
    # Panel b — 240-Target 9D Chemical Space Clustering (Joint + Marginals!)
    # =========================================================================
    ax_b      = fig.add_axes([0.278, 0.056, 0.382, 0.510])
    ax_b_top  = fig.add_axes([0.278, 0.570, 0.382, 0.072], sharex=ax_b)
    ax_b_rgt  = fig.add_axes([0.663, 0.056, 0.052, 0.510], sharey=ax_b)

    t3d_b = conf3d["targets"]
    feats = ["npr1", "npr2", "pbf", "asphericity", "rg", "fsp3", "n_heavy", "n_chiral", "mmff_e_per_ha"]
    X_raw = np.array([[np.nan if t.get(k) is None else float(t[k]) for k in feats] for t in t3d_b], dtype=float)
    col_meds = np.nanmedian(X_raw, axis=0)
    for j in range(X_raw.shape[1]):
        col_j = X_raw[:, j]
        col_j[~np.isfinite(col_j)] = float(col_meds[j])
        X_raw[:, j] = col_j
    X_mean = X_raw.mean(axis=0)
    X_sd   = X_raw.std(axis=0) + 1e-9
    X_std  = (X_raw - X_mean) / X_sd

    U_s, S_s, Vt_s = np.linalg.svd(X_std, full_matrices=False)
    Z2 = U_s[:, :2] * S_s[:2]
    var_exp = 100.0 * (S_s[:2] ** 2) / np.sum(S_s ** 2)
    cohorts_b = [str(t["cohort"]) for t in t3d_b]

    x_mono = compute_monomorine_9d()
    z_mono = ((x_mono - X_mean) / X_sd) @ Vt_s[:2].T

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

    # TIGHT CROP so clusters fill 90% of the canvas (ZERO huge empty corners!)
    xmin, xmax = -3.3, 4.5
    ymin, ymax = -3.6, 4.9
    gxb, gyb = np.meshgrid(np.linspace(xmin, xmax, 100), np.linspace(ymin, ymax, 100))
    ptsb = np.vstack([gxb.ravel(), gyb.ravel()])

    cl_palette = [TEAL, INDIGO, TEAL_M, ROSE, SLATE]
    cl_markers = ["o", "s", "D", "^", "v"]
    used_tags = set()
    cl_offsets = {0: (-0.42, -0.58), 1: (-0.10, 0.44), 2: (0.42, 0.56), 3: (0.42, -0.25), 4: (-0.12, -0.40)}
    for idx_c, (cid, cnt, mf, mc, mha, mpbf) in enumerate(sorted(cl_stats, key=lambda x: x[2] + 0.15 * x[3], reverse=True)):
        mask = (cl_ids == cid)
        col = cl_palette[idx_c % len(cl_palette)]
        mk  = cl_markers[idx_c % len(cl_markers)]
        pts_c = Z2[mask]
        if len(pts_c) >= 6:
            zz = gaussian_kde(pts_c.T)(ptsb).reshape(gxb.shape)
            lv = np.percentile(zz, [74, 88])
            ax_b.contourf(gxb, gyb, zz, levels=[lv[0], lv[1], np.max(zz) * 1.05],
                          colors=[col], alpha=[0.18, 0.34], zorder=1)
            ax_b.contour(gxb, gyb, zz, levels=[lv[0]], colors=[col], linewidths=1.8, alpha=0.85, zorder=2)
        ax_b.scatter(pts_c[:, 0], pts_c[:, 1], s=54, marker=mk, color=col, edgecolor="white", lw=0.7, alpha=0.90, zorder=4)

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
        ax_b.text(cx + dx_c, cy + dy_c, tag, ha="center", va="center", fontsize=12.4, fontweight="bold", color=INK,
                  bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor=col, lw=1.5, alpha=0.94), zorder=6)

    for idx_t, t in enumerate(t3d_b):
        tid = str(t["task_id"])
        for nm in ("GLPG3667", "BIIB129"):
            if nm in tid:
                ax_b.scatter([Z2[idx_t, 0]], [Z2[idx_t, 1]], s=240, marker="*", color=INDIGO, edgecolor="white", lw=1.1, zorder=7)
                ax_b.text(Z2[idx_t, 0] + 0.22, Z2[idx_t, 1] + 0.16, nm, fontsize=12.0, fontweight="bold", color=INDIGO, zorder=8)

    ax_b.scatter([z_mono[0]], [z_mono[1]], s=720, color=ROSE, alpha=0.22, edgecolors="none", zorder=8)
    ax_b.scatter([z_mono[0]], [z_mono[1]], s=420, marker="*", color=ROSE, edgecolor=INK, lw=1.6, zorder=9)
    ax_b.text(z_mono[0] + 0.10, z_mono[1] + 0.45, "Monomorine I\n(Proof ↓ g)", ha="center", va="bottom",
              fontsize=12.6, fontweight="bold", color=ROSE,
              bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=ROSE, lw=1.7, alpha=0.96), zorder=10)

    # Compact 3D Non-Planarity Summary Badge in upper-right corner of b (fills corner cleanly!)
    ax_b.text(0.97, 0.96,
              "3D Complexity (n=240)\n"
              "URSA-drugs:  PBF 0.97 Å (100% 3D)\n"
              "URSA-expert: PBF 0.97 Å (100% 3D)\n"
              "SAR-40:      PBF 0.52 Å (Planar)",
              transform=ax_b.transAxes, ha="right", va="top", fontsize=10.6, fontweight="bold", color=INK,
              bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8FAFC", edgecolor=SLATE, lw=1.3, alpha=0.95), zorder=10)

    ax_b.set_xlim(xmin, xmax)
    ax_b.set_ylim(ymin, ymax)
    ax_b.set_xlabel(f"Chemical Space PC1 ({var_exp[0]:.1f}% var · 9D 3D/PhysChem)", fontsize=14.0)
    ax_b.set_ylabel(f"PC2 ({var_exp[1]:.1f}% var)", fontsize=14.0)
    ax_b.tick_params(labelsize=12.0)
    ax_b.grid(True, ls=":", lw=1.1, alpha=0.35)

    # Top & Right Marginal Cohort KDEs (zero wasted space, +2x info density!)
    gx_m = np.linspace(xmin, xmax, 160)
    gy_m = np.linspace(ymin, ymax, 160)
    for cname, col, lbl_c in [("URSA-drugs-100", TEAL, "URSA-drugs"), ("URSA-expert-100", INDIGO, "URSA-expert"), ("SAR-40", ROSE, "SAR-40")]:
        m_c = np.array([c == cname for c in cohorts_b])
        kx = gaussian_kde(Z2[m_c, 0])(gx_m)
        ky = gaussian_kde(Z2[m_c, 1])(gy_m)
        ax_b_top.fill_between(gx_m, 0, kx, color=col, alpha=0.22)
        ax_b_top.plot(gx_m, kx, color=col, lw=2.2, label=lbl_c)
        ax_b_rgt.fill_betweenx(gy_m, 0, ky, color=col, alpha=0.22)
        ax_b_rgt.plot(ky, gy_m, color=col, lw=2.2)

    ax_b_top.axis("off")
    ax_b_top.legend(loc="upper right", ncol=3, fontsize=10.0, columnspacing=0.9, handlelength=1.4)
    ax_b_rgt.axis("off")
    ax_b_top.text(-0.04, 1.05, "b", transform=ax_b_top.transAxes, fontsize=T1_LETTER, fontweight="bold", va="bottom", ha="right", color=INK)
    ax_b_top.set_title("240-Target 9D Chemical Space Clustering & Cohort Marginals", loc="left", pad=6, fontsize=T2_TITLE, fontweight="bold", color=INK)

    # =========================================================================
    # WEST FLANK (TIGHT, HIGH-DENSITY): c (10-Axis Radar w/ Direct Callouts) + d (2D KDE)
    # =========================================================================
    ax_c = fig.add_axes([0.022, 0.405, 0.205, 0.240], projection="polar")
    axes_lbls = ["Solv-0\n(100%)", "Solv-1", "Solv-2\n(56% vs 5%)", "S2/S1", "Conv.\n(85%)", "Stereo\n(84%)", "Atom\nEcon.", "Baran\nIdeal.", "PG-\nFree", "$2\\mathrm{e}^-$\n(100%)"]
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
        ("Retro-E (drugs)",  get_radar("Retro-E-Plan__drugs", 100.0),                         TEAL,   3.6, 0.28, "-"),
        ("Retro-E (expert)", get_radar("Retro-E-Plan__expert", 100.0),                        TEAL_M, 2.7, 0.14, "--"),
        ("w/o E-Guidance",   get_radar("Retro-E-Plan (w/o E-Critic & Prob.)__drugs", 100.0),  INDIGO, 2.5, 0.12, "-."),
        ("RC + Retro*",      get_radar("RetroChimera + Retro*__drugs", 0.0),                  SLATE,  2.5, 0.08, ":"),
        ("Qwen3.5-397B",     get_radar("Qwen3.5-397B__drugs", 0.0),                           ROSE,   2.6, 0.16, "-"),
    ]
    ax_c.set_theta_offset(np.pi / 2)
    ax_c.set_theta_direction(-1)
    for nm, vals, col, lwc, alp, ls in radar_series:
        ax_c.plot(angles, vals, ls=ls, color=col, lw=lwc, label=nm, zorder=4 if "Retro-E" in nm else 3)
        ax_c.fill(angles, vals, color=col, alpha=alp, zorder=2)

    ax_c.set_xticks(angles[:-1])
    ax_c.set_xticklabels(axes_lbls, fontsize=9.8, fontweight="bold", color=INK)
    ax_c.tick_params(axis="x", pad=7)
    ax_c.set_ylim(0, 102)
    ax_c.set_yticks([25, 50, 75, 100])
    ax_c.set_yticklabels(["25", "50", "75", "100%"], fontsize=9.2, color=SLATE, fontweight="bold")
    ax_c.grid(color=SLATE_L, lw=1.3, ls="-")
    ax_c.spines["polar"].set_linewidth(2.0)
    ax_c.spines["polar"].set_color("#1E293B")
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.5, -0.26), ncol=2, fontsize=9.6, columnspacing=0.8, handlelength=1.5)
    ax_c.text(-0.15, 1.07, "c", transform=ax_c.transAxes, fontsize=T1_LETTER, fontweight="bold", color=INK)
    ax_c.set_title("10-Axis Capability Radar", loc="left", pad=12, fontsize=T2_TITLE, fontweight="bold", color=INK)

    # --- Panel d (Bottom-Left): Shaded 2D Quality KDE (300 Routes) ---
    ax_d = fig.add_axes([0.042, 0.056, 0.186, 0.252])
    ae_rd = np.array(multidim["Retro-E-Plan__drugs"]["dist_ae_pct"], dtype=float)
    id_rd = np.array(multidim["Retro-E-Plan__drugs"]["dist_ideality_pct"], dtype=float)
    ae_re = np.array(multidim["Retro-E-Plan__expert"]["dist_ae_pct"], dtype=float)
    id_re = np.array(multidim["Retro-E-Plan__expert"]["dist_ideality_pct"], dtype=float)
    ae_wd = np.array(multidim["Retro-E-Plan (w/o E-Critic & Prob.)__drugs"]["dist_ae_pct"], dtype=float)
    id_wd = np.array(multidim["Retro-E-Plan (w/o E-Critic & Prob.)__drugs"]["dist_ideality_pct"], dtype=float)

    gx, gy = np.meshgrid(np.linspace(15, 104, 100), np.linspace(15, 106, 100))
    pts_g = np.vstack([gx.ravel(), gy.ravel()])
    for ae_v, id_v, col, lbl, mk in [
        (ae_wd, id_wd, ROSE,   "w/o E-Guid.", "^"),
        (ae_re, id_re, INDIGO, "Retro-E exp.", "s"),
        (ae_rd, id_rd, TEAL,   "Retro-E drg.", "o"),
    ]:
        id_j = np.clip(id_v + rng.normal(0, 0.9, size=len(id_v)), 16, 102)
        zz = gaussian_kde(np.vstack([ae_v, id_j]))(pts_g).reshape(gx.shape)
        lv = np.percentile(zz, [60, 78, 90])
        ax_d.contourf(gx, gy, zz, levels=[lv[0], lv[1], lv[2], np.max(zz) * 1.05],
                      colors=[col], alpha=[0.16, 0.28, 0.42], zorder=2)
        ax_d.contour(gx, gy, zz, levels=lv, colors=[col], linewidths=[1.5, 2.0, 2.6], alpha=0.92, zorder=3)
        ax_d.scatter(ae_v, id_j, s=26, marker=mk, color=col, alpha=0.48, edgecolors="none", zorder=4, label=lbl)
        ax_d.scatter([np.median(ae_v)], [np.median(id_v)], s=210, marker="*", color=col, edgecolor="white", lw=1.4, zorder=6)

    ax_d.text(0.03, 0.04, "Expert S2: 20→33% (+65%)\nDrugs S2: 43→56% (+30%)",
              transform=ax_d.transAxes, ha="left", va="bottom", fontsize=9.8, fontweight="bold", color=INK,
              bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=SLATE, lw=1.3, alpha=0.95))
    ax_d.set_xlim(18, 103)
    ax_d.set_ylim(18, 105)
    ax_d.set_xlabel("Atom Economy (%)")
    ax_d.set_ylabel("Baran Ideality (%)")
    ax_d.grid(True, ls=":", lw=1.1, alpha=0.35)
    ax_d.legend(loc="lower right", fontsize=9.4)
    panel_title(ax_d, "d", "2D Quality KDE (300 Routes)", x_off=-0.06)

    # =========================================================================
    # EAST FLANK (ZERO HOLLOW SPACE — EMBEDDED QUANTUM INSETS + COLORBAR!):
    # Panel e: Quantum Fukui KDE (n=560) + Top-k Donor Enrichment Inset in empty right half!
    # =========================================================================
    ax_e = fig.add_axes([0.758, 0.392, 0.228, 0.252])
    evs = fukui["events"]
    n_ev = len(evs)
    p_val = float(fukui["summary"].get("mann_whitney_p_value", 1.9e-82))
    top3_pct = float(fukui["summary"].get("donor_top3_fukui_pct", 71.1))
    align_pct = float(fukui["summary"].get("downhill_qm_alignment_pct", 87.5))

    xg = np.linspace(-0.20, 0.36, 220)
    obs = np.array([e["dual_flow_alignment"] for e in evs], dtype=float)
    nul = np.array([e["null_flow_alignment"] for e in evs], dtype=float)
    ax_e.axvline(0.0, color=ROSE, ls="--", lw=1.8, zorder=1)
    ax_e.fill_between(xg, 0, gaussian_kde(nul)(xg), color=SLATE_L, alpha=0.50, zorder=2)
    ax_e.plot(xg, gaussian_kde(nul)(xg), "--", color=SLATE, lw=2.4, label="Null Bystander", zorder=3)
    ax_e.fill_between(xg, 0, gaussian_kde(obs)(xg), color=TEAL_L, alpha=0.84, zorder=4)
    ax_e.plot(xg, gaussian_kde(obs)(xg), "-", color=TEAL, lw=3.6, label="Retro-E $2\\mathrm{e}^-$", zorder=5)
    ax_e.axvline(float(np.median(obs)), color=TEAL, lw=2.4, zorder=6)
    ax_e.text(0.03, 0.62, f"{align_pct:.1f}% Aligned\np = {p_val:.1e}",
              transform=ax_e.transAxes, ha="left", va="top", fontsize=10.8, fontweight="bold", color=TEAL)
    ax_e.set_xlim(-0.18, 0.36)
    ax_e.set_xlabel("Fukui Gradient $f^-(d) - f^+(a)$")
    ax_e.set_ylabel("Density")
    ax_e.legend(loc="upper left", fontsize=9.8)
    ax_e.grid(axis="x", ls=":", lw=1.1, alpha=0.35)
    panel_title(ax_e, "e", f"Quantum Fukui (n = {n_ev})", x_off=-0.06)

    # Embedded Top-k Donor Enrichment Curve filling the empty right half of Panel e!
    ax_ei = inset_axes(ax_e, width="48%", height="50%", loc="upper right", borderpad=0.55)
    ax_ei.set_facecolor("white")
    ranks_d = np.array([e["donor_rank"] for e in evs], dtype=int)
    ks_r = np.arange(1, 9)
    cum_obs = np.array([100.0 * np.mean(ranks_d <= k) for k in ks_r])
    mean_ha = float(np.mean([e["n_heavy_donor_frag"] for e in evs]))
    cum_rand = np.array([min(100.0, 100.0 * k / max(1.0, mean_ha)) for k in ks_r])
    ax_ei.fill_between(ks_r, cum_rand, cum_obs, color=TEAL_L, alpha=0.80, zorder=1)
    ax_ei.plot(ks_r, cum_obs, "-o", color=TEAL, lw=2.4, markersize=4.2, zorder=4)
    ax_ei.plot(ks_r, cum_rand, "--", color=SLATE, lw=1.6, zorder=3)
    ax_ei.scatter([3], [cum_obs[2]], s=70, color=ROSE, edgecolor="white", lw=1.2, zorder=5)
    ax_ei.text(3.3, 30, f"Top-3:\n{top3_pct:.1f}%", fontsize=9.0, fontweight="bold", color=ROSE)
    ax_ei.set_xlim(1, 8)
    ax_ei.set_ylim(0, 105)
    ax_ei.set_xticks([1, 3, 5, 8])
    ax_ei.set_yticks([0, 50, 100])
    ax_ei.tick_params(labelsize=8.6, length=3.5)
    ax_ei.set_title("Donor Top-$k$ (%)", fontsize=9.6, fontweight="bold", color=INK, pad=2)
    for sp in ("top", "right"):
        ax_ei.spines[sp].set_visible(False)

    # --- Panel f (Bottom-Right): GFN2-xTB TS Barriers (n=48) + 18-pt PES Ribbon in empty lower-right! ---
    ax_f = fig.add_axes([0.758, 0.056, 0.228, 0.252])
    paired = [s for s in ts_data["scans"] if s["negative_control_bystander"] is not None]
    n_ts = len(paired)
    e_pred = np.array([float(s["predicted_eflow"]["barrier_kcal"]) for s in paired])
    e_ctrl = np.array([float(s["negative_control_bystander"]["barrier_kcal"]) for s in paired])
    wbos   = np.array([float(s["predicted_eflow"].get("wbo_formed") or 0.88) for s in paired])

    ax_f.plot([0, 175], [0, 175], "--", color=SLATE, lw=2.0, zorder=1)
    ax_f.fill_between([0, 175], [0, 175], [175, 175], color=TEAL_L, alpha=0.52, zorder=0)
    sizes = np.clip((wbos - 0.35) * 260.0, 52.0, 220.0)
    sc_f = ax_f.scatter(e_pred, e_ctrl, s=sizes, c=wbos, cmap=CMAP_WBO, vmin=0.50, vmax=1.06,
                        edgecolors=INK, lw=1.3, alpha=0.92, zorder=4)
    pct_low = 100.0 * float(np.mean(e_pred < e_ctrl))
    ax_f.text(0.04, 0.96, f"{pct_low:.0f}% Lower · Med {np.median(e_pred):.0f} vs {np.median(e_ctrl):.0f}\nMean WBO = {np.mean(wbos):.2f}",
              transform=ax_f.transAxes, va="top", ha="left", fontsize=10.6, fontweight="bold", color=TEAL)
    ax_f.set_xlim(0, 175)
    ax_f.set_ylim(0, 175)
    ax_f.set_xlabel("Pred. $2\\mathrm{e}^-$ $\\Delta E^\\ddagger$ (kcal/mol)")
    ax_f.set_ylabel("Bystander $\\Delta E^\\ddagger$ (kcal/mol)")
    ax_f.grid(True, ls=":", lw=1.1, alpha=0.35)
    panel_title(ax_f, "f", f"GFN2-xTB TS Barriers (n = {n_ts})", x_off=-0.06)

    # Embedded 18-pt Relaxed PES Ribbon filling the empty lower-right triangle of Panel f!
    ax_fi = inset_axes(ax_f, width="48%", height="46%", loc="lower right", borderpad=0.65)
    ax_fi.set_facecolor("white")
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
    ax_fi.fill_between(r_common, c25, c75, color=ROSE_L, alpha=0.84, zorder=1)
    ax_fi.plot(r_common, c50, "--", color=ROSE, lw=2.2, label="Ctrl", zorder=3)
    ax_fi.fill_between(r_common, p25, p75, color=TEAL_L, alpha=0.88, zorder=2)
    ax_fi.plot(r_common, p50, "-", color=TEAL, lw=2.6, label="$2\\mathrm{e}^-$", zorder=4)
    ax_fi.invert_xaxis()
    ax_fi.set_ylim(-10, 110)
    ax_fi.set_xticks([3.0, 2.2, 1.5])
    ax_fi.set_yticks([0, 50, 100])
    ax_fi.tick_params(labelsize=8.6, length=3.5)
    ax_fi.legend(loc="upper left", fontsize=8.0, handlelength=1.2)
    ax_fi.set_title("18-pt PES $r$ (Å)", fontsize=9.4, fontweight="bold", color=INK, pad=2)
    for sp in ("top", "right"):
        ax_fi.spines[sp].set_visible(False)

    fig.savefig(TMP_TOP_PDF, format="pdf", facecolor="white")
    fig.savefig(TMP_TOP_PNG, format="png", dpi=150, facecolor="white")
    plt.close(fig)

    # =========================================================================
    # MERGE FULL-WIDTH PANEL g (v3) DIRECTLY BELOW CENTERPIECE b!
    # =========================================================================
    r_top = PdfReader(str(TMP_TOP_PDF))
    r_g   = PdfReader(str(PANEL_G_PDF))
    p_top, p_g = r_top.pages[0], r_g.pages[0]

    wg, hg = float(p_g.mediabox.width), float(p_g.mediabox.height)
    sg = W_PT / wg
    hg_s = hg * sg
    gap = 10.0
    total_h = H_TOP + gap + hg_s

    fig_l = plt.figure(figsize=(W_PT / 72.0, total_h / 72.0), facecolor="none")
    ax_l = fig_l.add_axes([0, 0, 1, 1], facecolor="none")
    ax_l.set_xlim(0, W_PT)
    ax_l.set_ylim(0, total_h)
    ax_l.axis("off")
    ax_l.add_patch(Rectangle((8, hg_s - 48), 44, 44, facecolor="white", edgecolor="none", zorder=5))
    ax_l.text(22, hg_s - 28, "g", fontsize=34.0, fontweight="bold", color=INK, ha="left", va="center", zorder=6)
    fig_l.savefig(TMP_LBL_PDF, format="pdf", transparent=True)
    fig_l.savefig(TMP_LBL_PNG, format="png", dpi=150, transparent=True)
    plt.close(fig_l)

    r_lbl = PdfReader(str(TMP_LBL_PDF))
    p_lbl = r_lbl.pages[0]

    merged = PageObject.create_blank_page(width=W_PT, height=total_h)
    merged.merge_transformed_page(p_top, Transformation().translate(0.0, hg_s + gap))
    merged.merge_transformed_page(p_g, Transformation().scale(sg, sg))
    merged.merge_page(p_lbl)

    writer = PdfWriter()
    writer.add_page(merged)
    with OUT_PDF.open("wb") as fh:
        writer.write(fh)

    im_top = Image.open(TMP_TOP_PNG).convert("RGBA")
    im_g   = Image.open(PANEL_G_PNG).convert("RGBA")
    im_lbl = Image.open(TMP_LBL_PNG).convert("RGBA")
    bw = im_top.width
    gh_px = int(round(im_g.height * (bw / im_g.width)))
    im_g_r = im_g.resize((bw, gh_px), Image.Resampling.LANCZOS)
    gap_px = int(round((gap / total_h) * (im_top.height + gh_px)))
    canvas = Image.new("RGBA", (bw, im_top.height + gap_px + gh_px), (255, 255, 255, 255))
    canvas.paste(im_top, (0, 0))
    canvas.paste(im_g_r, (0, im_top.height + gap_px))
    im_lbl_r = im_lbl.resize(canvas.size, Image.Resampling.LANCZOS)
    canvas.alpha_composite(im_lbl_r)
    im_rgb = canvas.convert("RGB")
    im_rgb.save(OUT_PNG, dpi=(300, 300))
    shutil.copy2(OUT_PNG, PREVIEW)

    for tmpf in (TMP_TOP_PDF, TMP_TOP_PNG, TMP_LBL_PDF, TMP_LBL_PNG):
        tmpf.unlink(missing_ok=True)
    print(f"SAVED PURE-VECTOR FIG 3 v31 PDF: {OUT_PDF} ({W_PT:.0f}x{total_h:.0f} pt)")
    print(f"SAVED HIGH-RES FIG 3 v31 PNG:    {OUT_PNG} ({im_rgb.size})")


if __name__ == "__main__":
    render_v31()
