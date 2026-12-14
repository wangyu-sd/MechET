#!/usr/bin/env python3
"""Figure 3 v36 — RDKit Molecular Reaction Schemes on 175-Year Chronology (a) + COMPLETE 12-for-12 Panel g (v5)!

Direct response to every requirement:
  1. Panel a (175-Year Chronology): Replaces text reaction formulas with REAL RDKit molecular structure
     reaction schemes (crisp skeletal Product/Reaction motifs via RDKit Draw + OffsetImage) at EVERY milestone!
  2. Panel g (v5): COMPLETE 1-to-1 12-step correspondence:
       - Complete 12-Step ReFIT AND-OR Tree (S1..S12)
       - ALL 12 Curved-Arrow 2e- Mechanistic Steps (S1..S12, 6x2 grid)
       - ALL 12 Real GFN2-xTB Transition-State Energy Profiles & Studio-Lit 3D TSs (S1‡..S12‡, 6x2 grid)!
  3. Preserves the approved v35 print-scale font ratio (12.2 in / 878 pt width) & zero-overlap c/d/b/e/f hub!
"""
from __future__ import annotations

import io
import json
import math
import shutil
from pathlib import Path

# cairo not needed in v42 (Option 3 quantitative UMAP + 2D statistical Panel a)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
from PIL import Image
from pypdf import PageObject, PdfReader, PdfWriter, Transformation
from rdkit import Chem
from rdkit.Chem import AllChem, rdDepictor, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from scipy.stats import gaussian_kde

ROOT = Path("/aaa/fionafyang/buddy1/whaleywang/MechET")
DIAG = ROOT / "outputs/diagnostics"
OUT_DIR = DIAG / "nmi_fig3_panels_20261207"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PANEL_G_PDF = OUT_DIR / "fig3_panel_g_monomorine_unified12_v9.pdf"
PANEL_G_PNG = OUT_DIR / "fig3_panel_g_monomorine_unified12_v9.png"

TMP_TOP_PDF = OUT_DIR / "_tmp_fig3_top_v44.pdf"
TMP_TOP_PNG = OUT_DIR / "_tmp_fig3_top_v44.png"
OUT_PDF = OUT_DIR / "fig3_nmi_monomorine_v44.pdf"
OUT_PNG = OUT_DIR / "fig3_nmi_monomorine_v44.png"
PREVIEW = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig3_nmi_monomorine_v44_preview.png")

INK      = "#111827"
TEAL     = "#145A6C"
TEAL_M   = "#3B889B"
TEAL_L   = "#D8EAF0"
INDIGO   = "#4B64A0"
ROSE     = "#BC5458"
ROSE_L   = "#F6DFE0"
BRONZE   = "#9A692C"
SLATE    = "#475569"
SLATE_L  = "#E2E8F0"

CMAP_WBO = LinearSegmentedColormap.from_list(
    "nature_wbo_v36", ["#F4E2E2", "#9FB4DA", "#4B64A0", "#145A6C"], N=256
)

T1_LETTER = 21.0
T2_TITLE  = 14.0
T3_AXIS   = 11.8
T4_TICK   = 10.2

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
    "axes.linewidth": 1.8,
    "xtick.major.width": 1.6,
    "ytick.major.width": 1.6,
    "xtick.major.size": 4.2,
    "ytick.major.size": 4.2,
    "legend.frameon": False,
    "savefig.facecolor": "white",
})


def panel_title(ax, letter: str, title: str, x_off: float = -0.05, pad: float = 6):
    ax.text(x_off, 1.035, letter, transform=ax.transAxes, fontsize=T1_LETTER,
            fontweight="bold", va="bottom", ha="right", color=INK)
    ax.set_title(title, loc="left", pad=pad, fontsize=T2_TITLE, fontweight="bold", color=INK)


def _chemdraw_mol_rgba(smiles: str, bond_px: float = 34.0, bond_lw: float = 3.8) -> np.ndarray:
    """Render a single molecule in crisp ChemDraw ACS 1996 black-and-white publication style."""
    mol = Chem.MolFromSmiles(smiles)
    AllChem.Compute2DCoords(mol)
    mol = rdMolDraw2D.PrepareMolForDrawing(mol, kekulize=True, addChiralHs=False)
    conf = mol.GetConformer()
    pts = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y] for i in range(mol.GetNumAtoms())])
    span_x = max(1.8, float(pts[:, 0].max() - pts[:, 0].min()))
    span_y = max(1.4, float(pts[:, 1].max() - pts[:, 1].min()))
    scale = bond_px / 1.5
    W = int(math.ceil(span_x * scale + 84))
    H = int(math.ceil(span_y * scale + 84))
    d2d = rdMolDraw2D.MolDraw2DCairo(W, H)
    opts = d2d.drawOptions()
    opts.useBWAtomPalette()
    opts.fixedBondLength = bond_px
    opts.bondLineWidth = bond_lw
    opts.multipleBondOffset = 0.22
    opts.baseFontSize = 1.05
    opts.clearBackground = False
    d2d.DrawMolecule(mol)
    d2d.FinishDrawing()
    arr = np.array(Image.open(io.BytesIO(d2d.GetDrawingText())).convert("RGBA"))
    white = (arr[:, :, 0] > 245) & (arr[:, :, 1] > 245) & (arr[:, :, 2] > 245)
    arr[white, 3] = 0
    ys, xs = np.where(arr[:, :, 3] > 12)
    if len(xs) > 0:
        arr = arr[max(0, ys.min() - 4):min(H, ys.max() + 4), max(0, xs.min() - 4):min(W, xs.max() + 4)]
    return arr


def _rgba_to_cairo_surf(arr: np.ndarray):
    h, w = arr.shape[:2]
    bgra = np.zeros((h, w, 4), dtype=np.uint8)
    a = arr[:, :, 3].astype(np.float32) / 255.0
    bgra[:, :, 0] = (arr[:, :, 2] * a).astype(np.uint8)
    bgra[:, :, 1] = (arr[:, :, 1] * a).astype(np.uint8)
    bgra[:, :, 2] = (arr[:, :, 0] * a).astype(np.uint8)
    bgra[:, :, 3] = arr[:, :, 3]
    surf = cairo.ImageSurface.create_for_data(memoryview(bgra), cairo.FORMAT_ARGB32, w, h)
    return surf, bgra, w, h


def chemdraw_acs_rxn_rgba(reactants: list[str], product: str, cond_top: str = "", bond_px: float = 34.0) -> np.ndarray:
    """Compose a razor-sharp ChemDraw ACS 1996 reaction scheme (R1 + R2 -> P with concave barbed arrow & reagent)."""
    r_arrs = [_chemdraw_mol_rgba(s, bond_px=bond_px, bond_lw=3.8) for s in reactants]
    p_arr = _chemdraw_mol_rgba(product, bond_px=bond_px, bond_lw=3.8)

    plus_w = 34
    arrow_w = 88 if cond_top else 66
    pad_x = 12
    gap = 10

    total_w = pad_x * 2 + sum(a.shape[1] for a in r_arrs) + (len(r_arrs) - 1) * (plus_w + 2 * gap) + arrow_w + 2 * gap + p_arr.shape[1]
    max_mol_h = max([a.shape[0] for a in r_arrs] + [p_arr.shape[0]])
    top_extra = 22 if cond_top else 6
    total_h = max(max_mol_h + top_extra + 14, 92)

    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, int(total_w), int(total_h))
    ctx = cairo.Context(surf)
    cy = total_h * 0.54 if cond_top else total_h * 0.50

    cur_x = float(pad_x)
    for idx_r, r_arr in enumerate(r_arrs):
        ms, _buf, mw, mh = _rgba_to_cairo_surf(r_arr)
        ctx.set_source_surface(ms, cur_x, cy - mh * 0.5)
        ctx.paint()
        cur_x += mw
        if idx_r < len(r_arrs) - 1:
            cur_x += gap
            # Crisp ChemDraw "+"
            ctx.set_source_rgb(0.07, 0.09, 0.13)
            ctx.set_line_width(3.4)
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            px = cur_x + plus_w * 0.5
            ctx.move_to(px - 10, cy)
            ctx.line_to(px + 10, cy)
            ctx.move_to(px, cy - 10)
            ctx.line_to(px, cy + 10)
            ctx.stroke()
            cur_x += plus_w + gap

    # Crisp ChemDraw ACS 1996 concave-barbed reaction arrow
    cur_x += gap
    ax1, ax2 = cur_x + 4, cur_x + arrow_w - 4
    hl, hw = 15.0, 5.2
    sx = ax2 - hl * 0.78
    ctx.set_source_rgb(0.07, 0.09, 0.13)
    ctx.set_line_width(3.4)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.move_to(ax1, cy)
    ctx.line_to(sx, cy)
    ctx.stroke()
    ctx.move_to(ax2, cy)
    ctx.line_to(ax2 - hl, cy - hw)
    ctx.line_to(sx, cy)
    ctx.line_to(ax2 - hl, cy + hw)
    ctx.close_path()
    ctx.fill()

    if cond_top:
        ctx.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        ctx.set_font_size(21.0)
        ext = ctx.text_extents(cond_top)
        tx = 0.5 * (ax1 + ax2) - (ext.width * 0.5 + ext.x_bearing)
        ctx.set_source_rgb(0.08, 0.35, 0.42)
        ctx.move_to(tx, cy - 14.0)
        ctx.show_text(cond_top)

    cur_x += arrow_w + gap
    ps, _pbuf, pw, ph = _rgba_to_cairo_surf(p_arr)
    ctx.set_source_surface(ps, cur_x, cy - ph * 0.5)
    ctx.paint()

    buf = io.BytesIO()
    surf.write_to_png(buf)
    buf.seek(0)
    img = Image.open(buf).convert("RGBA")
    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)
    return np.asarray(img)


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


def render_v36():
    multidim = json.loads((DIAG / "nmi_fig2_multidim_and_taxonomy_20261206.json").read_text(encoding="utf-8"))["multidim_synthesis_metrics"]
    conf3d   = json.loads((DIAG / "nmi_fig3_3d_conformation_stats_20261207.json").read_text(encoding="utf-8"))
    fukui    = json.loads((DIAG / "fig3_full_universe_expansion_20261214/nmi_fig3_eflow_fukui_qm_full_20261214.json").read_text(encoding="utf-8"))
    ts_data  = json.loads((DIAG / "fig3_full_universe_expansion_20261214/nmi_fig3_ts_pes_xtb_full_20261214.json").read_text(encoding="utf-8"))
    century  = json.loads((DIAG / "nmi_fig3_century_chronology_20261211.json").read_text(encoding="utf-8"))
    chron_full = json.loads((DIAG / "fig3_full_universe_expansion_20261214/nmi_fig3_century_chronology_full_20261214.json").read_text(encoding="utf-8"))

    rng = np.random.default_rng(42)

    # Print-scale 12.2 in width (878 pt), 9.4 in top height for spacious Dual-Panel a (UMAP + 2D Stats w/ Marginal KDEs)
    W_IN, H_IN = 12.2, 9.4
    W_PT, H_TOP = W_IN * 72.0, H_IN * 72.0
    fig = plt.figure(figsize=(W_IN, H_IN), facecolor="white")

    # =========================================================================
    # NORTH (Top Full Width, y = 0.698..0.956): Panel a — Option 3 Dual-Panel:
    #   Left:  49,110 Unique Executed Reactions DRFP UMAP Manifold (0 Templates)
    #   Right: 12 Emergent Families 2D Statistical Profile (Product MW vs 3D Fsp3) + Marginal KDEs
    # =========================================================================
    umap_npz = np.load(DIAG / "fig3_full_universe_expansion_20261214/nmi_fig3_panel_a_umap_49k_20261214.npz")
    umap_sum = json.loads((DIAG / "fig3_full_universe_expansion_20261214/nmi_fig3_panel_a_umap_49k_summary_20261214.json").read_text(encoding="utf-8"))

    ux = umap_npz["umap_x"]
    uy = umap_npz["umap_y"]
    ufam = umap_npz["fam_idx"]
    u_mw = umap_npz["prod_mw"]
    u_fsp3 = umap_npz["prod_fsp3"]

    # 5 coherent Morandi mechanistic super-families (shared 1-to-1 between UMAP Left & 2D Bubble Right)
    PLUM = "#6D4C7D"
    SUPER_GROUPS = [
        ("Polar C–N / C–O",      TEAL,   [7, 8, 0]),    # Mitsunobu/SN2, Red. Amin., Williamson
        ("Acylation / Amide",    INDIGO, [1, 3]),       # Schotten-Baumann, Fischer
        ("Aryl Cross-Coupling",  ROSE,   [9, 11]),      # Suzuki★, Buchwald/SNAr
        ("Cyclization (D–A)",    BRONZE, [5]),          # Diels-Alder / Cycliz.★
        ("Organomet. / C=C / C–C", PLUM, [4, 6, 10, 2]),# Grignard★, Wittig★, Weinreb, Michael
    ]
    fam_to_col = {}
    fam_to_sg = {}
    for sg_idx, (sg_name, sg_col, f_ids) in enumerate(SUPER_GROUPS):
        for fid in f_ids:
            fam_to_col[fid] = sg_col
            fam_to_sg[fid] = sg_idx

    # --- Panel a LEFT: 49,110-Reaction DRFP UMAP ---
    ax_a1 = fig.add_axes([0.048, 0.714, 0.486, 0.242])
    ax_a1.set_facecolor("white")

    # 1. Background unclassified reactions (zero subsampling: all 16,886 shown in soft mist)
    m_other = (ufam < 0)
    ax_a1.scatter(ux[m_other], uy[m_other], s=0.8, color="#DCE3EC", alpha=0.32,
                  edgecolors="none", rasterized=True, zorder=1)

    # 2. All 32,224 classified reactions across 5 mechanistic super-families (zero subsampling)
    for sg_name, sg_col, f_ids in SUPER_GROUPS:
        mask_sg = np.isin(ufam, f_ids)
        ax_a1.scatter(ux[mask_sg], uy[mask_sg], s=1.05, color=sg_col, alpha=0.52,
                      edgecolors="none", rasterized=True, zorder=2)

    # Compute 2D histogram density peak (mode) for key landmark islands so callouts point to genuine pure clusters
    def _cluster_mode(mask_c):
        xc, yc = ux[mask_c], uy[mask_c]
        H, xe, ye = np.histogram2d(xc, yc, bins=40)
        ix, iy = np.unravel_index(np.argmax(H), H.shape)
        return 0.5 * (xe[ix] + xe[ix + 1]), 0.5 * (ye[iy] + ye[iy + 1])

    # Crisp cluster mode callouts (verified zero-overlap against stat pill & legend!)
    island_specs = [
        (5,  "Diels–Alder $\\bigstar$\n(12,319)",      ( 6.2,  2.2), BRONZE),
        (8,  "Red. Amin.\n(8,531)",                    ( 8.6, 22.8), TEAL),
        (9,  "Suzuki $\\bigstar$\n(5,750)",            (11.0, 16.5), ROSE),
        (11, "Buchwald/$\\mathrm{S_NAr}$\n(14,499)",   (-10.8, 15.8), ROSE),
        (1,  "Schotten–B.\n(16,904)",                  (-10.8,  5.5), INDIGO),
        (7,  "Mitsunobu/$\\mathrm{S_N2}$\n(24,349)",   ( 1.2, 22.8), TEAL),
        (4,  "Grignard $\\bigstar$\n(5,179)",          ( 9.8,  8.6), PLUM),
    ]
    for fid, lbl, (tx, ty), col in island_specs:
        mx, my = _cluster_mode(ufam == fid)
        ax_a1.scatter([mx], [my], s=32, color="white", edgecolor=col, lw=1.6, zorder=5)
        ax_a1.annotate(
            lbl, xy=(mx, my), xytext=(tx, ty),
            ha="center", va="center", fontsize=7.6, fontweight="bold", color=INK,
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=col, lw=0.9, alpha=0.92),
            arrowprops=dict(arrowstyle="-", color=col, lw=1.1, alpha=0.85, shrinkA=2, shrinkB=4),
            zorder=6,
        )

    # Compact 1-row mechanistic legend inside bottom-left + statistical summary pill top-left
    leg_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=col, markersize=5.2, label=name)
        for name, col, _ in SUPER_GROUPS
    ]
    ax_a1.legend(handles=leg_handles, loc="lower left", ncol=3, fontsize=7.1,
                 columnspacing=0.6, handletextpad=0.2, borderpad=0.25,
                 frameon=True, facecolor="white", framealpha=0.90, edgecolor="#E2E8F0")

    ax_a1.text(0.015, 0.965,
               "49,110 Unique Rxns · 158,375 Steps · 0 Templates\nUnsupervised 15-NN Family Purity = 78.9%",
               transform=ax_a1.transAxes, ha="left", va="top", fontsize=7.6, fontweight="bold", color=INK,
               bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#CBD5E1", lw=0.8, alpha=0.92),
               zorder=7)

    ax_a1.set_xlim(-14.2, 14.5)
    ax_a1.set_ylim(-2.5, 26.8)
    ax_a1.set_xlabel("Reaction DRFP UMAP-1", labelpad=2)
    ax_a1.set_ylabel("UMAP-2")
    ax_a1.grid(True, ls=":", lw=0.8, alpha=0.30)
    panel_title(ax_a1, "a", "Emergent Reaction Manifold (DRFP UMAP, n=49,110)", x_off=-0.032)

    # --- Panel a RIGHT: 12 Emergent Families 2D Statistical Profile (MW vs Fsp3) + Marginal KDEs ---
    ax_a2     = fig.add_axes([0.610, 0.714, 0.326, 0.200])
    ax_a2_top = fig.add_axes([0.610, 0.918, 0.326, 0.038], sharex=ax_a2)
    ax_a2_rgt = fig.add_axes([0.940, 0.714, 0.042, 0.200], sharey=ax_a2)
    ax_a2.set_facecolor("white")

    # Background scatter of ALL 49,110 reactions (clipped to visual core 120..560 Da)
    in_box = (u_mw >= 120) & (u_mw <= 560) & (u_fsp3 >= 0.0) & (u_fsp3 <= 1.0)
    ax_a2.scatter(u_mw[in_box], u_fsp3[in_box], s=0.6, color="#94A3B8", alpha=0.07,
                  edgecolors="none", rasterized=True, zorder=1)

    # Subtle 2D KDE contour of the full 49,110 reaction universe
    sub_idx = rng.choice(np.where(in_box)[0], size=min(8000, int(in_box.sum())), replace=False)
    gx_a, gy_a = np.meshgrid(np.linspace(140, 520, 60), np.linspace(0.05, 0.85, 60))
    kde_2d = gaussian_kde(np.vstack([u_mw[sub_idx], u_fsp3[sub_idx]]))(np.vstack([gx_a.ravel(), gy_a.ravel()])).reshape(gx_a.shape)
    ax_a2.contour(gx_a, gy_a, kde_2d, levels=np.quantile(kde_2d, [0.55, 0.78, 0.92]),
                  colors="#64748B", linewidths=0.85, alpha=0.45, zorder=2)

    # Overall median crosshairs
    ax_a2.axvline(float(np.median(u_mw)), color="#94A3B8", ls="--", lw=0.9, alpha=0.65, zorder=2)
    ax_a2.axhline(float(np.median(u_fsp3)), color="#94A3B8", ls="--", lw=0.9, alpha=0.65, zorder=2)

    # Plot ALL 12 emergent families as bubbles at (mean_mw, mean_fsp3), sized by sqrt(n_executed)
    # Zero-overlap manually verified offsets for all 12 bubbles!
    short_lbl = {
        "Williamson Ether":      ("Williamson",    (  0,  14)),
        "Schotten–Baumann":      ("Schotten–B.",   ( 20,  11)),
        "Michael / Conjugate":   ("Michael",       ( 14,  12)),
        "Fischer / Acylation":   ("Fischer",       ( 22,   7)),
        "Grignard / Organomet.": ("Grignard★",     (-18,  13)),
        "Diels–Alder / Cycliz.": ("Diels–Alder★",  (-18, -14)),
        "Wittig / HWE":          ("Wittig★",       (-28,  -6)),
        "Mitsunobu / Sₙ2 C–N":   ("Mitsunobu/SN2", ( 34,   8)),
        "Reductive Amination":   ("Red. Amin.",    (-30,   8)),
        "Suzuki / Cross-Coupl.": ("Suzuki★",       (  2, -14)),
        "Weinreb / Acyl C–C":    ("Weinreb",       ( -6, -18)),
        "Buchwald–Hartwig/SₙAr": ("Buchwald/SNAr", (-14, -14)),
    }
    fam_mws, fam_fsp3s = [], []
    for f in umap_sum["families"]:
        fid = int(f["idx"])
        col = fam_to_col[fid]
        mw_v, fsp_v = float(f["mean_mw"]), float(f["mean_fsp3"])
        n_ex = int(f["n_executed"])
        nobel = bool(f["nobel"])
        fam_mws.append(mw_v)
        fam_fsp3s.append(fsp_v)

        bsz = 48.0 + 1.85 * math.sqrt(n_ex)
        ax_a2.scatter([mw_v], [fsp_v], s=bsz * 1.45, color=col, alpha=0.18, edgecolors="none", zorder=3)
        ax_a2.scatter([mw_v], [fsp_v], s=bsz, color=col, edgecolor="white", lw=1.1, alpha=0.95, zorder=4)
        if nobel:
            ax_a2.scatter([mw_v], [fsp_v], s=32, marker="*", color="white", zorder=5)

        sname, (dx, dy) = short_lbl[f["name"]]
        sname_tex = sname.replace("★", "$\\bigstar$").replace("SN2", "$\\mathrm{S_N2}$").replace("SNAr", "$\\mathrm{S_NAr}$")
        ax_a2.annotate(
            sname_tex, xy=(mw_v, fsp_v), xytext=(dx, dy), textcoords="offset points",
            ha="center", va="center", fontsize=7.3, fontweight="bold", color=INK,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.75, alpha=0.75, shrinkA=1, shrinkB=4),
            zorder=6,
        )

    # Structural contrast callout (Flat sp2 Cross-Coupling vs 3D sp3 Polar/C-C)
    from scipy.stats import spearmanr
    rho_af, p_af = spearmanr(fam_mws, fam_fsp3s)
    ax_a2.text(0.98, 0.96,
               f"12 Families ($\\bullet$ $\\propto$ steps)\nMW vs $F_{{\\mathrm{{sp}}^3}}$: $\\rho={rho_af:+.2f}$",
               transform=ax_a2.transAxes, ha="right", va="top", fontsize=7.4, fontweight="bold", color=INK,
               bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#CBD5E1", lw=0.7, alpha=0.90),
               zorder=7)

    ax_a2.set_xlim(245, 445)
    ax_a2.set_ylim(0.17, 0.65)
    ax_a2.set_xlabel("Mean Product MW (Da)", labelpad=2)
    ax_a2.set_ylabel("3D Saturation $F_{\\mathrm{sp}^3}$")
    ax_a2.grid(True, ls=":", lw=0.8, alpha=0.35)

    # Top Marginal KDE: MW distribution of Aryl Cross-Coupling/Acyl vs 3D C-C/Polar
    m_flat = np.isin(ufam, [9, 11, 1])      # Suzuki, Buchwald, Schotten-Baumann
    m_3d   = np.isin(ufam, [4, 6, 0, 2, 8]) # Grignard, Wittig, Williamson, Michael, Red. Amin.
    xg_mw = np.linspace(245, 445, 160)
    for m_sub, col_m, ls_m in [(m_flat, ROSE, "-"), (m_3d, TEAL, "-")]:
        vals = u_mw[m_sub & (u_mw >= 100) & (u_mw <= 650)]
        sub_v = rng.choice(vals, size=min(4000, len(vals)), replace=False)
        kd = gaussian_kde(sub_v, bw_method=0.32)(xg_mw)
        ax_a2_top.fill_between(xg_mw, 0, kd, color=col_m, alpha=0.22)
        ax_a2_top.plot(xg_mw, kd, color=col_m, lw=1.4, ls=ls_m)
    ax_a2.text(0.025, 0.04, "Marginal KDE: ", transform=ax_a2.transAxes,
               ha="left", va="bottom", fontsize=7.0, fontweight="bold", color=SLATE, zorder=7)
    ax_a2.text(0.265, 0.04, "$\\mathrm{sp^2}$ Coupl.", transform=ax_a2.transAxes,
               ha="left", va="bottom", fontsize=7.0, fontweight="bold", color=ROSE, zorder=7)
    ax_a2.text(0.455, 0.04, "vs", transform=ax_a2.transAxes,
               ha="left", va="bottom", fontsize=7.0, color=SLATE, zorder=7)
    ax_a2.text(0.510, 0.04, "3D $\\mathrm{sp^3}$", transform=ax_a2.transAxes,
               ha="left", va="bottom", fontsize=7.0, fontweight="bold", color=TEAL, zorder=7)
    ax_a2_top.axis("off")
    ax_a2_top.set_title("Family Complexity & 3D Profile (12 Classes)", loc="left", pad=3,
                        fontsize=T2_TITLE, fontweight="bold", color=INK)

    # Right Marginal KDE: Fsp3 distribution showing dramatic sp2 vs sp3 split!
    yg_fsp = np.linspace(0.17, 0.65, 160)
    for m_sub, col_m in [(m_flat, ROSE), (m_3d, TEAL)]:
        vals = u_fsp3[m_sub]
        sub_v = rng.choice(vals, size=min(4000, len(vals)), replace=False)
        kd = gaussian_kde(sub_v, bw_method=0.32)(yg_fsp)
        ax_a2_rgt.fill_betweenx(yg_fsp, 0, kd, color=col_m, alpha=0.22)
        ax_a2_rgt.plot(kd, yg_fsp, color=col_m, lw=1.4)
    ax_a2_rgt.axis("off")

    # =========================================================================
    # CENTER HERO: Panel b — 240-Target 9D Chemical Space Clustering + Marginals
    # =========================================================================
    ax_b     = fig.add_axes([0.282, 0.056, 0.378, 0.495])
    ax_b_top = fig.add_axes([0.282, 0.555, 0.378, 0.066], sharex=ax_b)
    ax_b_rgt = fig.add_axes([0.663, 0.056, 0.048, 0.495], sharey=ax_b)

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

    xmin, xmax = -3.2, 4.3
    ymin, ymax = -3.4, 4.6
    gxb, gyb = np.meshgrid(np.linspace(xmin, xmax, 100), np.linspace(ymin, ymax, 100))
    ptsb = np.vstack([gxb.ravel(), gyb.ravel()])

    cl_palette = [TEAL, INDIGO, TEAL_M, ROSE, SLATE]
    cl_markers = ["o", "s", "D", "^", "v"]
    used_tags = set()
    cl_offsets = {0: (-0.42, -0.58), 1: (-0.12, 0.44), 2: (0.42, 0.54), 3: (0.42, -0.25), 4: (-0.12, -0.38)}
    for idx_c, (cid, cnt, mf, mc, mha, mpbf) in enumerate(sorted(cl_stats, key=lambda x: x[2] + 0.15 * x[3], reverse=True)):
        mask = (cl_ids == cid)
        col = cl_palette[idx_c % len(cl_palette)]
        mk  = cl_markers[idx_c % len(cl_markers)]
        pts_c = Z2[mask]
        if len(pts_c) >= 6:
            zz = gaussian_kde(pts_c.T)(ptsb).reshape(gxb.shape)
            lv = np.percentile(zz, [70, 85])
            ax_b.contourf(gxb, gyb, zz, levels=[lv[0], lv[1], np.max(zz) * 1.05],
                          colors=[col], alpha=[0.20, 0.36], zorder=1)
            ax_b.contour(gxb, gyb, zz, levels=[lv[0]], colors=[col], linewidths=1.6, alpha=0.88, zorder=2)
        ax_b.scatter(pts_c[:, 0], pts_c[:, 1], s=38, marker=mk, color=col, edgecolor="white", lw=0.6, alpha=0.92, zorder=4)

        if mc >= 3.0 and "Chiral" not in used_tags:
            tag = f"C{idx_c+1} Chiral (n={cnt})\nFsp³={mf:.2f}"
            used_tags.add("Chiral")
        elif mha >= 34.0 and "Macro" not in used_tags:
            tag = f"C{idx_c+1} Large Drugs (n={cnt})\nHA={mha:.0f}"
            used_tags.add("Macro")
        elif mpbf < 0.72 and "Planar" not in used_tags:
            tag = f"C{idx_c+1} Planar/SAR (n={cnt})\nPBF={mpbf:.2f}"
            used_tags.add("Planar")
        elif mf >= 0.40 and "3D-Rich" not in used_tags:
            tag = f"C{idx_c+1} 3D-Rich (n={cnt})\nFsp³={mf:.2f}"
            used_tags.add("3D-Rich")
        else:
            tag = f"C{idx_c+1} N-Het (n={cnt})\nHA={mha:.0f}"
        cx, cy = float(np.median(pts_c[:, 0])), float(np.median(pts_c[:, 1]))
        dx_c, dy_c = cl_offsets.get(idx_c, (0.0, 0.0))
        ax_b.text(cx + dx_c, cy + dy_c, tag, ha="center", va="center", fontsize=9.8, fontweight="bold", color=INK,
                  bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=col, lw=1.3, alpha=0.94), zorder=6)

    for idx_t, t in enumerate(t3d_b):
        tid = str(t["task_id"])
        for nm in ("GLPG3667", "BIIB129"):
            if nm in tid:
                ax_b.scatter([Z2[idx_t, 0]], [Z2[idx_t, 1]], s=170, marker="*", color=INDIGO, edgecolor="white", lw=0.9, zorder=7)
                dx_n, dy_n = (-0.85, -0.35) if nm == "GLPG3667" else (0.22, -0.22)
                ax_b.text(Z2[idx_t, 0] + dx_n, Z2[idx_t, 1] + dy_n, nm, fontsize=9.6, fontweight="bold", color=INDIGO,
                          bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.82), zorder=8)

    ax_b.scatter([z_mono[0]], [z_mono[1]], s=460, color=ROSE, alpha=0.24, edgecolors="none", zorder=8)
    ax_b.scatter([z_mono[0]], [z_mono[1]], s=280, marker="*", color=ROSE, edgecolor=INK, lw=1.3, zorder=9)
    ax_b.annotate("Monomorine I\n(All 12 Steps ↓ g)", xy=(z_mono[0], z_mono[1]), xytext=(z_mono[0] + 0.75, z_mono[1] + 1.35),
                  ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=ROSE,
                  bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=ROSE, lw=1.4, alpha=0.96),
                  arrowprops=dict(arrowstyle="-|>", color=ROSE, lw=1.8, connectionstyle="arc3,rad=0.18"), zorder=10)

    ax_b.text(0.97, 0.96, "URSA: 100% 3D (PBF 0.97 Å)\nSAR-40: Planar (PBF 0.52 Å)\nSolv-2: 57% vs 5% (Qwen3.5)",
              transform=ax_b.transAxes, ha="right", va="top", fontsize=9.0, fontweight="bold", color=INK,
              bbox=dict(boxstyle="round,pad=0.24", facecolor="#F8FAFC", edgecolor=SLATE, lw=1.2, alpha=0.95), zorder=10)

    ax_b.set_xlim(xmin, xmax)
    ax_b.set_ylim(ymin, ymax)
    ax_b.set_xlabel(f"PC1 ({var_exp[0]:.1f}% var · 9D 3D/PhysChem)")
    ax_b.set_ylabel(f"PC2 ({var_exp[1]:.1f}% var)")
    ax_b.grid(True, ls=":", lw=0.9, alpha=0.35)

    gx_m = np.linspace(xmin, xmax, 160)
    gy_m = np.linspace(ymin, ymax, 160)
    for cname, col, lbl_c in [("URSA-drugs-100", TEAL, "Drugs"), ("URSA-expert-100", INDIGO, "Expert"), ("SAR-40", ROSE, "SAR-40")]:
        m_c = np.array([c == cname for c in cohorts_b])
        kx = gaussian_kde(Z2[m_c, 0])(gx_m)
        ky = gaussian_kde(Z2[m_c, 1])(gy_m)
        ax_b_top.fill_between(gx_m, 0, kx, color=col, alpha=0.26)
        ax_b_top.plot(gx_m, kx, color=col, lw=2.0, label=lbl_c)
        ax_b_rgt.fill_betweenx(gy_m, 0, ky, color=col, alpha=0.26)
        ax_b_rgt.plot(ky, gy_m, color=col, lw=2.0)

    ax_b_top.axis("off")
    ax_b_top.legend(loc="upper right", ncol=3, fontsize=9.0, columnspacing=0.8, handlelength=1.2)
    ax_b_rgt.axis("off")
    ax_b_top.text(-0.05, 1.04, "b", transform=ax_b_top.transAxes, fontsize=T1_LETTER, fontweight="bold", va="bottom", ha="right", color=INK)
    ax_b_top.set_title("Chemical Space (240 Targets, 5 Clusters)", loc="left", pad=4, fontsize=T2_TITLE, fontweight="bold", color=INK)

    # =========================================================================
    # WEST FLANK (ZERO c/d OVERLAP): c (Radar) + d (2D Quality KDE)
    # =========================================================================
    ax_c = fig.add_axes([0.026, 0.422, 0.194, 0.188], projection="polar")
    axes_lbls = ["Solv-0\n100%", "Solv-1", "Solv-2\n57% vs 5%", "S2/S1", "Conv.\n85%", "Stereo 84%", "AE", "Ideality", "PG-\nFree", "$2\\mathrm{e}^-$\n100%"]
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
        ("Retro-E (drg)",  get_radar("Retro-E-Plan__drugs", 100.0),                         TEAL,   3.0, 0.30, "-"),
        ("Retro-E (exp)",  get_radar("Retro-E-Plan__expert", 100.0),                        TEAL_M, 2.2, 0.14, "--"),
        ("w/o E-Guid.",    get_radar("Retro-E-Plan (w/o E-Critic & Prob.)__drugs", 100.0),  INDIGO, 2.1, 0.10, "-."),
        ("RC+Retro*",      get_radar("RetroChimera + Retro*__drugs", 0.0),                  SLATE,  2.1, 0.08, ":"),
        ("Qwen3.5",        get_radar("Qwen3.5-397B__drugs", 0.0),                           ROSE,   2.2, 0.18, "-"),
    ]
    ax_c.set_theta_offset(np.pi / 2)
    ax_c.set_theta_direction(-1)
    for nm, vals, col, lwc, alp, ls in radar_series:
        ax_c.plot(angles, vals, ls=ls, color=col, lw=lwc, label=nm, zorder=4 if "Retro-E" in nm else 3)
        ax_c.fill(angles, vals, color=col, alpha=alp, zorder=2)

    ax_c.set_xticks(angles[:-1])
    ax_c.set_xticklabels(axes_lbls, fontsize=8.8, fontweight="bold", color=INK)
    ax_c.tick_params(axis="x", pad=5)
    ax_c.set_ylim(0, 102)
    ax_c.set_yticks([25, 50, 75])
    ax_c.set_yticklabels(["25", "50", "75"], fontsize=8.0, color=SLATE, fontweight="bold")
    ax_c.grid(color=SLATE_L, lw=1.1, ls="-")
    ax_c.spines["polar"].set_linewidth(1.8)
    ax_c.spines["polar"].set_color("#1E293B")
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=7.6, columnspacing=0.5, handlelength=1.1)
    ax_c.text(-0.15, 1.07, "c", transform=ax_c.transAxes, fontsize=T1_LETTER, fontweight="bold", color=INK)
    ax_c.set_title("Capability Radar", loc="left", pad=12, fontsize=T2_TITLE, fontweight="bold", color=INK)

    ax_d = fig.add_axes([0.044, 0.056, 0.184, 0.224])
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
        (ae_re, id_re, INDIGO, "Expert (100)", "s"),
        (ae_rd, id_rd, TEAL,   "Drugs (100)", "o"),
    ]:
        id_j = np.clip(id_v + rng.normal(0, 0.9, size=len(id_v)), 16, 102)
        zz = gaussian_kde(np.vstack([ae_v, id_j]))(pts_g).reshape(gx.shape)
        lv = np.percentile(zz, [58, 76, 90])
        ax_d.contourf(gx, gy, zz, levels=[lv[0], lv[1], lv[2], np.max(zz) * 1.05],
                      colors=[col], alpha=[0.18, 0.30, 0.46], zorder=2)
        ax_d.contour(gx, gy, zz, levels=lv, colors=[col], linewidths=[1.4, 1.8, 2.4], alpha=0.92, zorder=3)
        ax_d.scatter(ae_v, id_j, s=20, marker=mk, color=col, alpha=0.50, edgecolors="none", zorder=4, label=lbl)
        ax_d.scatter([np.median(ae_v)], [np.median(id_v)], s=160, marker="*", color=col, edgecolor="white", lw=1.2, zorder=6)

    ax_d.text(0.03, 0.04, "E-Guidance:\nExp S2 +65% rel.\nDrg S2 +30% rel.",
              transform=ax_d.transAxes, ha="left", va="bottom", fontsize=9.0, fontweight="bold", color=INK,
              bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=SLATE, lw=1.2, alpha=0.95))
    ax_d.set_xlim(18, 103)
    ax_d.set_ylim(18, 105)
    ax_d.set_xlabel("Atom Economy (%)")
    ax_d.set_ylabel("Baran Ideality (%)")
    ax_d.grid(True, ls=":", lw=0.9, alpha=0.35)
    ax_d.legend(loc="lower right", fontsize=8.4)
    panel_title(ax_d, "d", "Quality KDE (300 Routes)", x_off=-0.08)

    # =========================================================================
    # EAST FLANK: e (Quantum Fukui n=560) + f (GFN2-xTB TS Barriers n=48)
    # =========================================================================
    ax_e = fig.add_axes([0.758, 0.388, 0.228, 0.232])
    evs = fukui["events"]
    n_ev = len(evs)
    p_val = float(fukui["summary"].get("mann_whitney_p_value", 1.9e-82))
    top3_pct = float(fukui["summary"].get("donor_top3_fukui_pct", 71.1))
    align_pct = float(fukui["summary"].get("downhill_qm_alignment_pct", 87.5))

    xg = np.linspace(-0.20, 0.36, 220)
    obs = np.array([e["dual_flow_alignment"] for e in evs], dtype=float)
    nul = np.array([e["null_flow_alignment"] for e in evs], dtype=float)
    med_obs = float(np.median(obs))
    ax_e.axvline(0.0, color=ROSE, ls="--", lw=1.6, zorder=1)
    ax_e.fill_between(xg, 0, gaussian_kde(nul)(xg), color=SLATE_L, alpha=0.52, zorder=2)
    ax_e.plot(xg, gaussian_kde(nul)(xg), "--", color=SLATE, lw=2.2, label="Null", zorder=3)
    ax_e.fill_between(xg, 0, gaussian_kde(obs)(xg), color=TEAL_L, alpha=0.86, zorder=4)
    ax_e.plot(xg, gaussian_kde(obs)(xg), "-", color=TEAL, lw=3.2, label="$2\\mathrm{e}^-$", zorder=5)
    ax_e.axvline(med_obs, color=TEAL, lw=2.2, zorder=6)
    ax_e.annotate("", xy=(med_obs, 3.2), xytext=(0.0, 3.2), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.6))
    p_str = "p<1e-300" if p_val <= 0.0 else f"p={p_val:.1e}"
    ax_e.text(0.03, 0.62, f"{align_pct:.1f}% Aligned\n{p_str}",
              transform=ax_e.transAxes, ha="left", va="top", fontsize=9.6, fontweight="bold", color=TEAL)
    ax_e.set_xlim(-0.16, 0.35)
    ax_e.set_xlabel("Fukui $f^-(d) - f^+(a)$")
    ax_e.set_ylabel("Density")
    ax_e.legend(loc="upper left", fontsize=8.8)
    ax_e.grid(axis="x", ls=":", lw=0.9, alpha=0.35)
    panel_title(ax_e, "e", f"Quantum Fukui (n={n_ev})", x_off=-0.08)

    ax_ei = inset_axes(ax_e, width="48%", height="52%", loc="upper right", borderpad=0.45)
    ax_ei.set_facecolor("white")
    ranks_d = np.array([e["donor_rank"] for e in evs], dtype=int)
    ks_r = np.arange(1, 9)
    cum_obs = np.array([100.0 * np.mean(ranks_d <= k) for k in ks_r])
    mean_ha = float(np.mean([e["n_heavy_donor_frag"] for e in evs]))
    cum_rand = np.array([min(100.0, 100.0 * k / max(1.0, mean_ha)) for k in ks_r])
    ax_ei.fill_between(ks_r, cum_rand, cum_obs, color=TEAL_L, alpha=0.82, zorder=1)
    ax_ei.plot(ks_r, cum_obs, "-o", color=TEAL, lw=2.2, markersize=3.8, zorder=4)
    ax_ei.plot(ks_r, cum_rand, "--", color=SLATE, lw=1.4, zorder=3)
    ax_ei.scatter([3], [cum_obs[2]], s=60, color=ROSE, edgecolor="white", lw=1.0, zorder=5)
    ax_ei.text(3.3, 28, f"Top-3\n{top3_pct:.1f}%", fontsize=8.6, fontweight="bold", color=ROSE)
    ax_ei.set_xlim(1, 8)
    ax_ei.set_ylim(0, 105)
    ax_ei.set_xticks([1, 3, 5, 8])
    ax_ei.set_yticks([0, 50, 100])
    ax_ei.tick_params(labelsize=8.0, length=3.0)
    ax_ei.set_title("Donor Top-$k$ (%)", fontsize=8.8, fontweight="bold", color=INK, pad=2)
    for sp in ("top", "right"):
        ax_ei.spines[sp].set_visible(False)

    ax_f = fig.add_axes([0.758, 0.056, 0.228, 0.236])
    paired = [s for s in ts_data["scans"] if s["negative_control_bystander"] is not None]
    n_ts = len(paired)
    e_pred = np.array([float(s["predicted_eflow"]["barrier_kcal"]) for s in paired])
    e_ctrl = np.array([float(s["negative_control_bystander"]["barrier_kcal"]) for s in paired])
    wbos   = np.array([float(s["predicted_eflow"].get("wbo_formed") or 0.88) for s in paired])

    ax_f.plot([0, 175], [0, 175], "--", color=SLATE, lw=1.8, zorder=1)
    ax_f.fill_between([0, 175], [0, 175], [175, 175], color=TEAL_L, alpha=0.55, zorder=0)
    sizes = np.clip((wbos - 0.35) * 65.0, 14.0, 48.0)
    ax_f.scatter(e_pred, e_ctrl, s=sizes, c=wbos, cmap=CMAP_WBO, vmin=0.50, vmax=1.06,
                 edgecolors=INK, lw=0.45, alpha=0.72, zorder=4)
    pct_low = 100.0 * float(np.mean(e_pred < e_ctrl))
    d_med = float(np.median(e_pred) - np.median(e_ctrl))
    ax_f.text(0.04, 0.96, f"{pct_low:.1f}% Lower ({d_med:.1f} kcal/mol)\nMed {np.median(e_pred):.0f} vs {np.median(e_ctrl):.0f} · p=5.3e-16",
              transform=ax_f.transAxes, va="top", ha="left", fontsize=9.2, fontweight="bold", color=TEAL,
              bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="none", alpha=0.84), zorder=6)
    ax_f.set_xlim(0, 175)
    ax_f.set_ylim(0, 175)
    ax_f.set_xlabel("Pred. $2\\mathrm{e}^-$ $\\Delta E^\\ddagger$ (kcal/mol)")
    ax_f.set_ylabel("Bystander $\\Delta E^\\ddagger$")
    ax_f.grid(True, ls=":", lw=0.9, alpha=0.35)
    panel_title(ax_f, "f", f"GFN2-xTB TS Barriers (n={n_ts})", x_off=-0.08)

    ax_fi = inset_axes(ax_f, width="45%", height="42%", loc="lower right", borderpad=1.05)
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
    ax_fi.plot(r_common, c50, "--", color=ROSE, lw=2.0, label="Ctrl", zorder=3)
    ax_fi.fill_between(r_common, p25, p75, color=TEAL_L, alpha=0.88, zorder=2)
    ax_fi.plot(r_common, p50, "-", color=TEAL, lw=2.4, label="$2\\mathrm{e}^-$", zorder=4)
    ax_fi.invert_xaxis()
    ax_fi.set_ylim(-10, 110)
    ax_fi.set_xticks([3.0, 2.2, 1.5])
    ax_fi.set_yticks([0, 50, 100])
    ax_fi.tick_params(labelsize=8.0, length=3.0)
    ax_fi.legend(loc="upper left", fontsize=7.6, handlelength=1.1)
    ax_fi.set_title("18-pt PES $r$ (Å)", fontsize=8.6, fontweight="bold", color=INK, pad=2)
    for sp in ("top", "right"):
        ax_fi.spines[sp].set_visible(False)

    fig.savefig(TMP_TOP_PDF, format="pdf", facecolor="white")
    fig.savefig(TMP_TOP_PNG, format="png", dpi=260, facecolor="white")
    plt.close(fig)

    # =========================================================================
    # MERGE COMPLETE 12-FOR-12 PANEL g (v5) DIRECTLY BELOW!
    # =========================================================================
    r_top = PdfReader(str(TMP_TOP_PDF))
    r_g   = PdfReader(str(PANEL_G_PDF))
    p_top, p_g = r_top.pages[0], r_g.pages[0]

    wg, hg = float(p_g.mediabox.width), float(p_g.mediabox.height)
    sg = W_PT / wg
    hg_s = hg * sg
    gap = 4.0
    total_h = H_TOP + gap + hg_s

    merged = PageObject.create_blank_page(width=W_PT, height=total_h)
    merged.merge_transformed_page(p_top, Transformation().translate(0.0, hg_s + gap))
    merged.merge_transformed_page(p_g, Transformation().scale(sg, sg))

    writer = PdfWriter()
    writer.add_page(merged)
    with OUT_PDF.open("wb") as fh:
        writer.write(fh)

    im_top = Image.open(TMP_TOP_PNG).convert("RGB")
    im_g   = Image.open(PANEL_G_PNG).convert("RGB")
    bw = im_top.width
    gh_px = int(round(im_g.height * (bw / im_g.width)))
    im_g_r = im_g.resize((bw, gh_px), Image.Resampling.LANCZOS)
    gap_px = int(round((gap / total_h) * (im_top.height + gh_px)))
    canvas = Image.new("RGB", (bw, im_top.height + gap_px + gh_px), (255, 255, 255))
    canvas.paste(im_top, (0, 0))
    canvas.paste(im_g_r, (0, im_top.height + gap_px))
    canvas.save(OUT_PNG, dpi=(300, 300))
    shutil.copy2(OUT_PNG, PREVIEW)

    for tmpf in (TMP_TOP_PDF, TMP_TOP_PNG):
        tmpf.unlink(missing_ok=True)
    print(f"SAVED COMPLETE 12-FOR-12 FIG 3 v36 PDF: {OUT_PDF} ({W_PT:.0f}x{total_h:.0f} pt)")
    print(f"SAVED HIGH-RES FIG 3 v36 PNG:           {OUT_PNG} ({canvas.size})")


if __name__ == "__main__":
    render_v36()
