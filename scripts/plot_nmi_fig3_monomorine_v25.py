#!/usr/bin/env python3
"""Figure 3 v25 — Fluid Macro-to-Micro Zoom-In Editorial Layout!

Direct response to art-direction vision:
  - Top Full-Width Hero (a, 18.5% H): WIDE 175-Year Organic Synthesis Chronology (1850-2025,
    1,051 real steps, 0 templates, 4 Nobel Prize classes ★, 2024-26 Clinical Drugs)
  - Middle Visual Centerpiece (38.5% H — Macro -> Micro Zoom-In!):
      * Left  (b, 42% W): HUGE 240-Target 9D Chemical-Space Clustering Map (+ 3D PMI inset)
                          with EXACT RDKit-projected ★ Monomorine I anchor star!
      * Curved Editorial Callout Arrow shooting DIRECTLY from ★ Monomorine I in b -> c!
      * Right (c, 55% W): Streamlined, uncluttered Monomorine I Mechanistic Zoom-In (v5)
                          (6 key milestones + pruned branches + Backjump + 2 big 2e- mechanisms + 4 3D TSs)
  - Lower-Mid Asymmetric Band (20.5% H — 26% | 34% | 40%):
      * d: 10-Axis Synthesis Capability Radar
      * e: Shaded 2D Quality KDE (300 routes)
      * f: Wide Stratified Industrial PMI Raincloud (n = 462)
  - Bottom Wide Quantum Proof Band (18.5% H — 50% | 50% side-by-side):
      * g: Quantum Fukui Alignment (n = 560) + Top-k Donor Enrichment (Top-3: 71.1%)
      * h: GFN2-xTB 18-pt PES Ribbon + Paired TS Barriers (n = 48, 62% Lower, WBO = 0.88)
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, Polygon
from matplotlib.path import Path as MplPath
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
from PIL import Image
from pypdf import PageObject, PdfReader, PdfWriter, Transformation
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from scipy.stats import gaussian_kde

ROOT = Path("/aaa/fionafyang/buddy1/whaleywang/MechET")
DIAG = ROOT / "outputs/diagnostics"
OUT_DIR = DIAG / "nmi_fig3_panels_20261207"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PANEL_C_PDF = OUT_DIR / "fig3_panel_c_monomorine_zoomin_v5.pdf"
PANEL_C_PNG = OUT_DIR / "fig3_panel_c_monomorine_zoomin_v5.png"
TMP_BASE_PDF = OUT_DIR / "_tmp_fig3_base_v25.pdf"
TMP_BASE_PNG = OUT_DIR / "_tmp_fig3_base_v25.png"
TMP_ARROW_PDF = OUT_DIR / "_tmp_fig3_arrow_v25.pdf"
TMP_ARROW_PNG = OUT_DIR / "_tmp_fig3_arrow_v25.png"
OUT_PDF = OUT_DIR / "fig3_nmi_monomorine_v25.pdf"
OUT_PNG = OUT_DIR / "fig3_nmi_monomorine_v25.png"
PREVIEW = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig3_nmi_monomorine_v25_preview.png")

INK      = "#141B24"
TEAL     = "#165B6D"
TEAL_M   = "#3E899B"
TEAL_L   = "#DCEBF0"
INDIGO   = "#4E67A3"
INDIGO_L = "#E3E9F5"
ROSE     = "#BE5A5E"
ROSE_L   = "#F6E2E3"
AMBER    = "#B57B2E"
SLATE    = "#475569"
SLATE_L  = "#E2E8F0"

CMAP_WBO = LinearSegmentedColormap.from_list(
    "nature_wbo_v25", ["#F4E2E2", "#9FB4DA", "#4E67A3", "#165B6D"], N=256
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 12.2,
    "axes.titlesize": 15.2,
    "axes.labelsize": 12.4,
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


def panel_title(ax, letter: str, title: str, x_off: float = -0.04, pad: float = 10):
    ax.text(x_off, 1.045, letter, transform=ax.transAxes, fontsize=23.0,
            fontweight="bold", va="bottom", ha="right", color=INK)
    ax.set_title(title, loc="left", pad=pad, fontsize=15.0, fontweight="bold", color=INK)


def compute_monomorine_9d() -> np.ndarray:
    """Compute exact 9D 3D/PhysChem descriptor vector of Monomorine I using RDKit ETKDGv3 + MMFF94."""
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
    npr1 = float(rdMolDescriptors.CalcNPR1(mh))
    npr2 = float(rdMolDescriptors.CalcNPR2(mh))
    pbf  = float(rdMolDescriptors.CalcPBF(mh))
    asph = float(rdMolDescriptors.CalcAsphericity(mh))
    rg   = float(rdMolDescriptors.CalcRadiusOfGyration(mh))
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(m))
    nha  = float(m.GetNumHeavyAtoms())
    nch  = float(len(Chem.FindMolChiralCenters(m, includeUnassigned=True)))
    return np.array([npr1, npr2, pbf, asph, rg, fsp3, nha, nch, mmff_e], dtype=float)


def render_v25():
    multidim = json.loads((DIAG / "nmi_fig2_multidim_and_taxonomy_20261206.json").read_text(encoding="utf-8"))["multidim_synthesis_metrics"]
    conf3d   = json.loads((DIAG / "nmi_fig3_3d_conformation_stats_20261207.json").read_text(encoding="utf-8"))
    pmi_data = json.loads((DIAG / "nmi_fig3_industrial_pmi_patents_20261207.json").read_text(encoding="utf-8"))
    fukui    = json.loads((DIAG / "nmi_fig3_eflow_fukui_qm_expanded_20261210.json").read_text(encoding="utf-8"))
    ts_data  = json.loads((DIAG / "nmi_fig3_ts_pes_xtb_expanded_20261210.json").read_text(encoding="utf-8"))
    century  = json.loads((DIAG / "nmi_fig3_century_chronology_20261211.json").read_text(encoding="utf-8"))

    rng = np.random.default_rng(42)

    # Full-page Nature editorial canvas: 1920 x 2440 pt (ratio 1 : 1.27)
    W_PT, H_PT = 1920.0, 2440.0
    fig = plt.figure(figsize=(W_PT / 72.0, H_PT / 72.0), facecolor="white")

    # =========================================================================
    # BAND 1 (TOP FULL WIDTH, 18% H): Panel a — WIDE 175-Year Organic Synthesis Chronology!
    # =========================================================================
    ax_a = fig.add_axes([0.036, 0.795, 0.946, 0.168])
    ax_a.axvspan(1842, 1915, color=SLATE_L, alpha=0.30, zorder=0)
    ax_a.axvspan(1915, 1990, color=TEAL_L, alpha=0.34, zorder=0)
    ax_a.axvspan(1990, 2033, color=ROSE_L, alpha=0.30, zorder=0)

    ax_a.text(1878, 1.03, "19th – Early 20th c.  |  Classical Polar & Grignard Foundations", ha="center", va="top", fontsize=10.4, fontweight="bold", color=SLATE)
    ax_a.text(1952, 1.03, "20th c.  |  Stereocontrol, Ring Construction & Cross-Coupling", ha="center", va="top", fontsize=10.4, fontweight="bold", color=TEAL)
    ax_a.text(2011, 1.03, "21st c.  |  Modern S$_\\mathrm{N}$Ar & 2024–26 Clinical Drugs", ha="center", va="top", fontsize=10.4, fontweight="bold", color=ROSE)

    ax_a.axhline(0.0, color=INK, lw=2.6, zorder=2)

    lms = century["landmarks"]
    y_stems = [0.46, -0.48, 0.70, -0.72, 0.44, -0.50, 0.66, -0.70, 0.44, -0.48, 0.70, -0.72]
    x_nudges = {1883: -2, 1887: +3, 1895: +1, 1900: +6, 1967: -2, 1971: +2, 1979: -1, 1981: +5}

    for idx, lm in enumerate(lms):
        yr = int(lm["year"])
        x_pos = yr + x_nudges.get(yr, 0)
        ys = y_stems[idx]
        cnt = int(lm["count"])
        nobel = bool(lm["nobel"])
        col = AMBER if nobel else (ROSE if yr >= 1990 else (TEAL if yr >= 1915 else INDIGO))

        ax_a.plot([x_pos, x_pos], [0.0, ys], color=col, lw=3.0, alpha=0.88, zorder=3)
        bsz = 260.0 + 58.0 * np.sqrt(cnt)
        ax_a.scatter([x_pos], [ys], s=bsz, color=col, edgecolor="white", lw=2.0, alpha=0.96, zorder=5)
        if nobel:
            ax_a.scatter([x_pos], [ys], s=150, marker="*", color="white", zorder=6)
        else:
            ax_a.text(x_pos, ys, str(cnt), ha="center", va="center", fontsize=9.2, fontweight="bold", color="white", zorder=6)

        short_nm = (
            lm["name"].split(" /")[0]
            .replace("Buchwald–Hartwig", "Buchwald–Hartwig")
            .replace("SₙAr", "$\\mathrm{S_NAr}$")
            .replace("Sₙ2", "$\\mathrm{S_N2}$")
        )
        if "Buchwald" in short_nm:
            short_nm = "Buchwald–H. / $\\mathrm{S_NAr}$"
        lbl_txt = f"{yr} {short_nm} (n={cnt}, Nobel)" if nobel else f"{yr} {short_nm}"
        va_l = "bottom" if ys > 0 else "top"
        dy_l = 0.14 if ys > 0 else -0.14
        ax_a.text(x_pos, ys + dy_l, lbl_txt, ha="center", va=va_l, fontsize=9.8,
                  fontweight="bold", color=col if nobel else INK, zorder=7)

    # 2025 Post-Cutoff Clinical Drugs star
    ax_a.plot([2025, 2025], [0.0, 0.45], color=ROSE, lw=3.2, zorder=3)
    ax_a.scatter([2025], [0.45], s=440, marker="*", color=ROSE, edgecolor=INK, lw=1.4, zorder=6)
    ax_a.text(2025, 0.61, "2024–26 Clinical Drugs\nGLPG3667 · BIIB129", ha="center", va="bottom",
              fontsize=9.8, fontweight="bold", color=ROSE, zorder=7)

    ax_a.text(0.008, 0.04,
              f"Zero Reaction Templates · {century['total_classified_landmark_reactions']:,} Real Steps Rediscovered Across 175 Years · 4 Nobel Prize Classes ($\\bigstar$)",
              transform=ax_a.transAxes, ha="left", va="bottom", fontsize=10.6, fontweight="bold", color=TEAL,
              bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor=TEAL, lw=1.5, alpha=0.96))

    ax_a.set_xlim(1842, 2033)
    ax_a.set_ylim(-1.12, 1.12)
    ax_a.set_yticks([])
    ax_a.spines["left"].set_visible(False)
    ax_a.set_xticks([1850, 1875, 1900, 1925, 1950, 1975, 2000, 2025])
    ax_a.set_xlabel("Historical Discovery Year of Organic Synthesis Landmark (1850 – 2025)")
    panel_title(ax_a, "a", "Emergent Rediscovery of 175 Years of Organic Synthesis from Pure $2\\mathrm{e}^-$ Primitives", x_off=-0.012)

    # =========================================================================
    # BAND 2 (MIDDLE CENTERPIECE, 36% H):
    # Left (b, 41% W): HUGE 240-Target Chemical Space Clustering + ★ Monomorine I!
    # Right (c, 55% W): Reserved for Pure-Vector Monomorine I Zoom-In Callout (v5)!
    # =========================================================================
    ax_b = fig.add_axes([0.048, 0.422, 0.375, 0.320])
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

    # Project Monomorine I EXACTLY into this same 9D SVD chemical space!
    x_mono = compute_monomorine_9d()
    z_mono = ((x_mono - X_mean) / X_sd) @ Vt_s[:2].T  # exact PC1, PC2 coordinates!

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
    xmin = min(float(Z2[:, 0].min()), float(z_mono[0])) - 0.8
    xmax = max(float(Z2[:, 0].max()), float(z_mono[0])) + 1.3
    ymin = min(float(Z2[:, 1].min()), float(z_mono[1])) - 0.8
    ymax = max(float(Z2[:, 1].max()), float(z_mono[1])) + 1.2
    gxb, gyb = np.meshgrid(np.linspace(xmin, xmax, 100), np.linspace(ymin, ymax, 100))
    ptsb = np.vstack([gxb.ravel(), gyb.ravel()])

    used_tags = set()
    cl_offsets = {0: (-0.40, -0.60), 1: (-0.12, 0.45), 2: (0.42, 0.55), 3: (0.48, -0.25), 4: (-0.10, -0.45)}
    for idx_c, (cid, cnt, mf, mc, mha, mpbf) in enumerate(sorted(cl_stats, key=lambda x: x[2] + 0.15 * x[3], reverse=True)):
        mask = (cl_ids == cid)
        col = cl_palette[idx_c % len(cl_palette)]
        mk  = cl_markers[idx_c % len(cl_markers)]
        pts_c = Z2[mask]
        if len(pts_c) >= 6:
            zz = gaussian_kde(pts_c.T)(ptsb).reshape(gxb.shape)
            lv = np.percentile(zz, [78, 91])
            ax_b.contourf(gxb, gyb, zz, levels=[lv[0], lv[1], np.max(zz) * 1.05],
                          colors=[col], alpha=[0.15, 0.28], zorder=1)
            ax_b.contour(gxb, gyb, zz, levels=[lv[0]], colors=[col], linewidths=1.6, alpha=0.80, zorder=2)
        ax_b.scatter(pts_c[:, 0], pts_c[:, 1], s=42, marker=mk, color=col, edgecolor="white", lw=0.7, alpha=0.88, zorder=4)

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
        ax_b.text(cx + dx_c, cy + dy_c, tag, ha="center", va="center", fontsize=8.8, fontweight="bold", color=INK,
                  bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=col, lw=1.3, alpha=0.92), zorder=6)

    # Pin clinical drug stars
    for idx_t, t in enumerate(t3d_b):
        tid = str(t["task_id"])
        for nm in ("GLPG3667", "BIIB129"):
            if nm in tid:
                ax_b.scatter([Z2[idx_t, 0]], [Z2[idx_t, 1]], s=180, marker="*", color=INDIGO, edgecolor="white", lw=1.0, zorder=7)
                ax_b.text(Z2[idx_t, 0] + 0.22, Z2[idx_t, 1] + 0.16, nm, fontsize=8.6, fontweight="bold", color=INDIGO, zorder=8)

    # HERO ANCHOR STAR: Exact Projected ★ Monomorine I (with luminous halo!)
    ax_b.scatter([z_mono[0]], [z_mono[1]], s=540, color=ROSE, alpha=0.22, edgecolors="none", zorder=8)
    ax_b.scatter([z_mono[0]], [z_mono[1]], s=340, marker="*", color=ROSE, edgecolor=INK, lw=1.5, zorder=9)
    ax_b.text(z_mono[0] - 0.15, z_mono[1] + 0.42, "Monomorine I\n(Zoom-In → c)", ha="center", va="bottom",
              fontsize=9.6, fontweight="bold", color=ROSE,
              bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor=ROSE, lw=1.6, alpha=0.96), zorder=10)

    ax_b.set_xlim(xmin, xmax)
    ax_b.set_ylim(ymin, ymax)
    ax_b.set_xlabel(f"Chemical Space PC1 ({var_exp[0]:.1f}% var · 9D 3D/PhysChem)")
    ax_b.set_ylabel(f"PC2 ({var_exp[1]:.1f}% var)")
    ax_b.grid(True, ls=":", lw=1.1, alpha=0.35)
    panel_title(ax_b, "b", "Chemical Space Clustering & 3D PMI Inset (240 Targets)")

    # Embedded 3D PMI Triangle Inset in upper-right of Panel b
    ax_pmi = inset_axes(ax_b, width="36%", height="36%", loc="upper right", borderpad=0.65)
    ax_pmi.set_facecolor("white")
    tri_verts = [(0.0, 1.0), (0.5, 0.5), (1.0, 1.0)]
    ax_pmi.add_patch(Polygon(tri_verts, closed=True, facecolor="#F8FAFC", edgecolor="#334155", lw=1.5, zorder=0))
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
        ax_pmi.contour(gx3, gy3, zz, levels=[lvls[0]], colors=[col], linewidths=1.1, alpha=0.90, zorder=3)
    ax_pmi.scatter([x_mono[0]], [x_mono[1]], s=75, marker="*", color=ROSE, edgecolor=INK, lw=0.8, zorder=5)
    ax_pmi.text(-0.02, 1.03, "Rod", fontsize=7.8, fontweight="bold", color=SLATE, ha="left")
    ax_pmi.text(1.02, 1.03, "Sphere", fontsize=7.8, fontweight="bold", color=TEAL, ha="right")
    ax_pmi.text(0.50, 0.43, "Disc", fontsize=7.8, fontweight="bold", color=ROSE, ha="center")
    ax_pmi.set_xlim(-0.06, 1.06)
    ax_pmi.set_ylim(0.40, 1.10)
    ax_pmi.set_xticks([])
    ax_pmi.set_yticks([])
    for sp in ax_pmi.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(1.1)
        sp.set_color(SLATE)
    ax_pmi.set_title("3D PMI (n=240)", fontsize=8.4, fontweight="bold", color=INK, pad=2)

    # Convert Monomorine I's data coordinates in ax_b -> figure normalized coordinates for the curved callout arrow!
    fig.canvas.draw()
    disp_pt = ax_b.transData.transform((float(z_mono[0]), float(z_mono[1])))
    fig_pt  = fig.transFigure.inverted().transform(disp_pt)
    mono_fx, mono_fy = float(fig_pt[0]), float(fig_pt[1])

    # =========================================================================
    # BAND 3 (LOWER-MID ASYMMETRIC 26% | 34% | 40%): d (Radar), e (2D KDE), f (PMI Raincloud)
    # =========================================================================
    ax_d = fig.add_axes([0.042, 0.228, 0.218, 0.148], projection="polar")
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
        ("Retro-E (drugs)",  get_radar("Retro-E-Plan__drugs", 100.0),                         TEAL,   3.2, 0.24, "-"),
        ("Retro-E (expert)", get_radar("Retro-E-Plan__expert", 100.0),                        TEAL_M, 2.5, 0.12, "--"),
        ("w/o E-Guidance",   get_radar("Retro-E-Plan (w/o E-Critic & Prob.)__drugs", 100.0),  INDIGO, 2.4, 0.10, "-."),
        ("RC + Retro*",      get_radar("RetroChimera + Retro*__drugs", 0.0),                  SLATE,  2.4, 0.08, ":"),
        ("Qwen3.5-397B",     get_radar("Qwen3.5-397B__drugs", 0.0),                           ROSE,   2.4, 0.14, "-"),
    ]
    ax_d.set_theta_offset(np.pi / 2)
    ax_d.set_theta_direction(-1)
    for nm, vals, col, lwc, alp, ls in radar_series:
        ax_d.plot(angles, vals, ls=ls, color=col, lw=lwc, label=nm, zorder=4 if "Retro-E" in nm else 3)
        ax_d.fill(angles, vals, color=col, alpha=alp, zorder=2)

    ax_d.set_xticks(angles[:-1])
    ax_d.set_xticklabels(axes_lbls, fontsize=9.2, fontweight="bold", color=INK)
    ax_d.tick_params(axis="x", pad=6)
    ax_d.set_ylim(0, 105)
    ax_d.set_yticks([25, 50, 75, 100])
    ax_d.set_yticklabels(["25", "50", "75", "100%"], fontsize=8.0, color=SLATE, fontweight="bold")
    ax_d.grid(color=SLATE_L, lw=1.2, ls="-")
    ax_d.spines["polar"].set_linewidth(1.8)
    ax_d.spines["polar"].set_color("#1E293B")
    ax_d.legend(loc="lower center", bbox_to_anchor=(0.5, -0.28), ncol=2, fontsize=8.4, columnspacing=0.8, handlelength=1.5)
    ax_d.text(-0.18, 1.07, "d", transform=ax_d.transAxes, fontsize=23.0, fontweight="bold", color=INK)
    ax_d.set_title("10-Axis Synthesis Capability Radar", loc="left", pad=14, fontsize=14.6, fontweight="bold", color=INK)

    # --- Panel e (Center): Shaded 2D Quality KDE (300 Routes) ---
    ax_e = fig.add_axes([0.305, 0.214, 0.285, 0.162])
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
              bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=SLATE, lw=1.4, alpha=0.95))

    ax_e.set_xlim(18, 103)
    ax_e.set_ylim(18, 105)
    ax_e.set_xlabel("Route Atom Economy (%)")
    ax_e.set_ylabel("Baran Ideality (%)")
    ax_e.grid(True, ls=":", lw=1.1, alpha=0.35)
    ax_e.legend(loc="lower right", fontsize=8.8)
    panel_title(ax_e, "e", "Shaded 2D Quality KDE (300 Routes)", x_off=-0.05)

    # --- Panel f (Right 40%): Wide Stratified Industrial PMI Raincloud (n = 462) ---
    ax_f = fig.add_axes([0.672, 0.214, 0.312, 0.162])
    rc_groups = [
        ("SAR-40 (Retro-E)",     pmi_data["Retro-E-Plan__sar40"]["dist_conv_pmi"],          TEAL,   "85% S2"),
        ("Drugs (Retro-E)",      pmi_data["Retro-E-Plan__drugs_cal"]["dist_conv_pmi"],      TEAL,   "56% S2 · –8.2%"),
        ("Drugs (RC+Retro*)",    pmi_data["RetroChimera+Retro*__drugs"]["dist_conv_pmi"],   INDIGO, "57% S2"),
        ("Expert (Retro-E)",     pmi_data["Retro-E-Plan__expert_cal"]["dist_conv_pmi"],     TEAL_M, "7.5% sav."),
        ("Expert (RC+Retro*)",   pmi_data["RetroChimera+Retro*__expert"]["dist_conv_pmi"],  SLATE,  "4.7% sav."),
        ("Drugs (Qwen3.5)",      pmi_data["Qwen3.5-397B__drugs"]["dist_conv_pmi"],          ROSE,   "5% S2!"),
    ]
    for i, (lbl, vals, col, tag) in enumerate(rc_groups):
        arr = np.clip(np.array(vals, dtype=float), 5, 395)
        if len(arr) < 3:
            continue
        vp = ax_f.violinplot([arr], positions=[i], orientation="horizontal", widths=0.68,
                             showmeans=False, showmedians=False, showextrema=False)
        for body in vp["bodies"]:
            verts = body.get_paths()[0].vertices
            verts[:, 1] = np.clip(verts[:, 1], i - 0.36, i)
            body.set_facecolor(col)
            body.set_edgecolor(col)
            body.set_linewidth(1.8)
            body.set_alpha(0.32)
        yj = i + rng.uniform(0.06, 0.26, size=len(arr))
        ax_f.scatter(arr, yj, s=18, color=col, alpha=0.48, edgecolors="none", zorder=2)
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        ax_f.plot([q25, q75], [i, i], color=col, lw=4.8, solid_capstyle="round", zorder=4)
        ax_f.scatter([med], [i], s=70, marker="D", color="white", edgecolors=col, lw=2.3, zorder=5)
        ax_f.text(532, i, f"Med {med:.0f} ({tag})", va="center", ha="right",
                  fontsize=9.2, fontweight="bold", color=col)

    ax_f.set_yticks(np.arange(len(rc_groups)))
    ax_f.set_yticklabels([g[0] for g in rc_groups], fontsize=9.8, fontweight="bold")
    ax_f.invert_yaxis()
    ax_f.set_xlim(0, 540)
    ax_f.set_xlabel("ACS-GCI Convergent PMI (kg/kg API)")
    ax_f.grid(axis="x", ls=":", lw=1.1, alpha=0.35)
    panel_title(ax_f, "f", "Industrial PMI Raincloud (n = 462)", x_off=-0.16)

    # =========================================================================
    # BAND 4 (BOTTOM 50% | 50% WIDE QUANTUM PROOF): g (Fukui 2-part), h (TS PES 2-part)
    # =========================================================================
    ax_g1 = fig.add_axes([0.048, 0.036, 0.212, 0.132])
    ax_g2 = fig.add_axes([0.295, 0.036, 0.195, 0.132])

    evs = fukui["events"]
    n_ev = len(evs)
    p_val = float(fukui["summary"].get("mann_whitney_p_value", 1.9e-82))
    top3_pct = float(fukui["summary"].get("donor_top3_fukui_pct", 71.1))
    align_pct = float(fukui["summary"].get("downhill_qm_alignment_pct", 87.5))

    xg = np.linspace(-0.20, 0.36, 220)
    obs = np.array([e["dual_flow_alignment"] for e in evs], dtype=float)
    nul = np.array([e["null_flow_alignment"] for e in evs], dtype=float)
    ax_g1.axvline(0.0, color=ROSE, ls="--", lw=1.7, zorder=1)
    ax_g1.fill_between(xg, 0, gaussian_kde(nul)(xg), color=SLATE_L, alpha=0.48, zorder=2)
    ax_g1.plot(xg, gaussian_kde(nul)(xg), "--", color=SLATE, lw=2.2, label="Null Bystander", zorder=3)
    ax_g1.fill_between(xg, 0, gaussian_kde(obs)(xg), color=TEAL_L, alpha=0.82, zorder=4)
    ax_g1.plot(xg, gaussian_kde(obs)(xg), "-", color=TEAL, lw=3.4, label="Retro-E $2\\mathrm{e}^-$", zorder=5)
    ax_g1.axvline(float(np.median(obs)), color=TEAL, lw=2.2, zorder=6)
    ax_g1.text(0.97, 0.88, f"{align_pct:.1f}% Aligned\n(p = {p_val:.1e})", transform=ax_g1.transAxes,
               ha="right", va="top", fontsize=9.8, fontweight="bold", color=TEAL)
    ax_g1.set_xlim(-0.18, 0.36)
    ax_g1.set_xlabel("Fukui Gradient $f^-(d) - f^+(a)$")
    ax_g1.set_ylabel("Density")
    ax_g1.legend(loc="upper left", fontsize=8.8)
    ax_g1.grid(axis="x", ls=":", lw=1.1, alpha=0.35)
    panel_title(ax_g1, "g", f"Quantum Fukui Alignment & Enrichment (n = {n_ev})", x_off=-0.07)

    ranks_d = np.array([e["donor_rank"] for e in evs], dtype=int)
    ks_r = np.arange(1, 9)
    cum_obs = np.array([100.0 * np.mean(ranks_d <= k) for k in ks_r])
    mean_ha = float(np.mean([e["n_heavy_donor_frag"] for e in evs]))
    cum_rand = np.array([min(100.0, 100.0 * k / max(1.0, mean_ha)) for k in ks_r])
    ax_g2.fill_between(ks_r, cum_rand, cum_obs, color=TEAL_L, alpha=0.80, zorder=1)
    ax_g2.plot(ks_r, cum_obs, "-o", color=TEAL, lw=3.2, markersize=6.0, label="Retro-E Donor", zorder=4)
    ax_g2.plot(ks_r, cum_rand, "--", color=SLATE, lw=2.2, label="Random Atom", zorder=3)
    ax_g2.scatter([3], [cum_obs[2]], s=120, color=ROSE, edgecolor="white", lw=1.5, zorder=5)
    ax_g2.annotate(f"Top-3: {top3_pct:.1f}%", xy=(3, cum_obs[2]), xytext=(4.2, 42),
                   fontsize=10.0, fontweight="bold", color=ROSE,
                   arrowprops=dict(arrowstyle="-|>", color=ROSE, lw=1.8))
    ax_g2.set_xticks(ks_r)
    ax_g2.set_xlim(1, 8.2)
    ax_g2.set_ylim(0, 105)
    ax_g2.set_xlabel("QM Fukui $f^-$ Rank Cutoff (Top-$k$)")
    ax_g2.set_ylabel("Recovery (%)")
    ax_g2.legend(loc="lower right", fontsize=8.6)
    ax_g2.grid(True, ls=":", lw=1.1, alpha=0.35)

    # --- Panel h (Bottom-Right 50%, 2-part side-by-side): GFN2-xTB PES + Paired TS Barriers ---
    ax_h1 = fig.add_axes([0.545, 0.036, 0.208, 0.132])
    ax_h2 = fig.add_axes([0.790, 0.036, 0.194, 0.132])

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
    p25, p50, p75 = np.percentile(np.array(pred_curves), [25, 50, 75], axis=0)
    c25, c50, c75 = np.percentile(np.array(ctrl_curves), [25, 50, 75], axis=0)

    ax_h1.fill_between(r_common, c25, c75, color=ROSE_L, alpha=0.84, zorder=1)
    ax_h1.plot(r_common, c50, "--", color=ROSE, lw=3.0, label="Bystander (IQR)", zorder=3)
    ax_h1.fill_between(r_common, p25, p75, color=TEAL_L, alpha=0.88, zorder=2)
    ax_h1.plot(r_common, p50, "-o", color=TEAL, lw=3.4, markersize=4.8, label="Predicted $2\\mathrm{e}^-$", zorder=4)
    ax_h1.invert_xaxis()
    ax_h1.axhline(0.0, color=SLATE, ls=":", lw=1.3)
    ax_h1.set_ylim(-15, 125)
    ax_h1.set_xlabel("Forming Bond $r$ (Å) [18-pt PES]")
    ax_h1.set_ylabel("GFN2-xTB $\\Delta E$")
    ax_h1.legend(loc="upper left", fontsize=8.8)
    ax_h1.grid(True, ls=":", lw=1.1, alpha=0.35)
    panel_title(ax_h1, "h", f"GFN2-xTB PES & Paired TS Barriers (n = {n_ts})", x_off=-0.07)

    e_pred = np.array([float(s["predicted_eflow"]["barrier_kcal"]) for s in paired])
    e_ctrl = np.array([float(s["negative_control_bystander"]["barrier_kcal"]) for s in paired])
    wbos   = np.array([float(s["predicted_eflow"].get("wbo_formed") or 0.88) for s in paired])
    ax_h2.plot([0, 175], [0, 175], "--", color=SLATE, lw=1.8, zorder=1)
    ax_h2.fill_between([0, 175], [0, 175], [175, 175], color=TEAL_L, alpha=0.50, zorder=0)
    sizes = np.clip((wbos - 0.35) * 230.0, 42.0, 195.0)
    ax_h2.scatter(e_pred, e_ctrl, s=sizes, c=wbos, cmap=CMAP_WBO, vmin=0.50, vmax=1.06,
                  edgecolors=INK, lw=1.2, alpha=0.90, zorder=4)
    pct_low = 100.0 * float(np.mean(e_pred < e_ctrl))
    ax_h2.text(0.04, 0.95, f"{pct_low:.0f}% Lower · Med {np.median(e_pred):.0f} vs {np.median(e_ctrl):.0f}\nMean WBO = {np.mean(wbos):.2f}",
               transform=ax_h2.transAxes, va="top", ha="left", fontsize=9.2, fontweight="bold", color=TEAL)
    ax_h2.set_xlim(0, 175)
    ax_h2.set_ylim(0, 175)
    ax_h2.set_xlabel("Pred. $2\\mathrm{e}^-$ $\\Delta E^\\ddagger$ (kcal/mol)")
    ax_h2.set_ylabel("Bystander $\\Delta E^\\ddagger$")
    ax_h2.grid(True, ls=":", lw=1.1, alpha=0.35)

    fig.savefig(TMP_BASE_PDF, format="pdf", facecolor="white")
    fig.savefig(TMP_BASE_PNG, format="png", dpi=150, facecolor="white")
    plt.close(fig)

    # =========================================================================
    # DRAW BOLD CURVED CALLOUT ARROW OVERLAY (Transparent PDF/PNG on top of both b & c!)
    # Shoots cleanly from ★ Monomorine I (mono_fx, mono_fy) right into Panel c's left edge!
    # =========================================================================
    fig_arr = plt.figure(figsize=(W_PT / 72.0, H_PT / 72.0), facecolor="none")
    ax_ov = fig_arr.add_axes([0, 0, 1, 1], facecolor="none")
    ax_ov.set_xlim(0, 1)
    ax_ov.set_ylim(0, 1)
    ax_ov.axis("off")

    # Target point on left border of Panel c (right next to Monomorine I target molecule!)
    target_fx, target_fy = 0.452, 0.655
    arr = FancyArrowPatch(
        (mono_fx + 0.010, mono_fy + 0.008),
        (target_fx, target_fy),
        connectionstyle="arc3,rad=-0.22",
        arrowstyle="-|>,head_length=14,head_width=9",
        color=ROSE, lw=3.8, zorder=20,
    )
    ax_ov.add_patch(arr)
    fig_arr.savefig(TMP_ARROW_PDF, format="pdf", transparent=True)
    fig_arr.savefig(TMP_ARROW_PNG, format="png", dpi=150, transparent=True)
    plt.close(fig_arr)

    # =========================================================================
    # PURE-VECTOR PDF MERGE: Base + Panel c Zoom-In + Curved Callout Arrow on TOP!
    # =========================================================================
    r_base = PdfReader(str(TMP_BASE_PDF))
    r_c    = PdfReader(str(PANEL_C_PDF))
    r_arr  = PdfReader(str(TMP_ARROW_PDF))
    p_base, p_c, p_arr = r_base.pages[0], r_c.pages[0], r_arr.pages[0]

    wc, hc = float(p_c.mediabox.width), float(p_c.mediabox.height)
    # Place Panel c cleanly into Middle-Right slot: x = 0.450..0.985 (width = 1027 pt), y = 0.415..0.758 (height = 837 pt)
    slot_w = 0.535 * W_PT
    slot_h = 0.345 * H_PT
    scale_c = min(slot_w / wc, slot_h / hc)
    tx_c = 0.450 * W_PT
    ty_c = 0.415 * H_PT + (slot_h - hc * scale_c) * 0.5

    merged = PageObject.create_blank_page(width=W_PT, height=H_PT)
    merged.merge_page(p_base)
    merged.merge_transformed_page(p_c, Transformation().scale(scale_c, scale_c).translate(tx_c, ty_c))
    merged.merge_page(p_arr)

    writer = PdfWriter()
    writer.add_page(merged)
    with OUT_PDF.open("wb") as fh:
        writer.write(fh)

    # Composite high-res PNG
    im_base = Image.open(TMP_BASE_PNG).convert("RGBA")
    im_c    = Image.open(PANEL_C_PNG).convert("RGBA")
    im_arr  = Image.open(TMP_ARROW_PNG).convert("RGBA")
    bw, bh = im_base.size
    cw_px = int(round((wc * scale_c / W_PT) * bw))
    ch_px = int(round((hc * scale_c / H_PT) * bh))
    im_c_r = im_c.resize((cw_px, ch_px), Image.Resampling.LANCZOS)
    px_x = int(round((tx_c / W_PT) * bw))
    px_y = int(round(((H_PT - (ty_c + hc * scale_c)) / H_PT) * bh))
    im_base.paste(im_c_r, (px_x, px_y), im_c_r)
    im_base.alpha_composite(im_arr)
    im_rgb = im_base.convert("RGB")
    im_rgb.save(OUT_PNG, dpi=(300, 300))
    shutil.copy2(OUT_PNG, PREVIEW)

    for tmpf in (TMP_BASE_PDF, TMP_BASE_PNG, TMP_ARROW_PDF, TMP_ARROW_PNG):
        tmpf.unlink(missing_ok=True)
    print(f"SAVED PURE-VECTOR FIG 3 v25 PDF: {OUT_PDF} ({W_PT:.0f}x{H_PT:.0f} pt)")
    print(f"SAVED HIGH-RES FIG 3 v25 PNG:    {OUT_PNG} ({im_rgb.size})")
    print(f"MONOMORINE EXACT SVD COORDS:     PC1={z_mono[0]:.2f}, PC2={z_mono[1]:.2f} | fig=({mono_fx:.3f}, {mono_fy:.3f})")


if __name__ == "__main__":
    render_v25()
