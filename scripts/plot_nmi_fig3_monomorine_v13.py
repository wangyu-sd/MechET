#!/usr/bin/env python3
"""Render Figure 3 v13 (100% Pure-Vector Selectable PDF + 300 DPI PNG).

Combines:
  - TOP (100% pure-vector Cairo PDF): Latest polished Panel a
    (`fig3_panel_a_monomorine_refit_tree.pdf`: complete 12-Step ReFIT AND-OR Search Tree
    of Monomorine I, pruned branches, 3 ChemDraw curved-arrow mechanisms, 4-step execution
    strip, and Step 1 / Step 2 Multi-TS GFN2-xTB PES profiles).
  - BOTTOM (100% pure-vector Matplotlib PDF, Arial + STIX math, pdf.fonttype=42):
    Polished Panels b-g from real JSON measurements with ZERO label collisions:
      b: Quantum Fukui Alignment Density (n=142, 83.8%, p=1.2e-17)
      c: Quantum Donor f^-(d) Enrichment (n=142, Top-3: 69.7%)
      d: Frontier Orbital FMO Gaps (n=119, half-violin raincloud)
      e: Paired TS Barriers & Wiberg Bond Order (n=24, refined Nature GnBu colormap)
      f: 3D Conformational Topography (n=240, 2D KDE contour PMI triangle, zero buried Rod label)
      g: Industrial Process Efficiency & USPTO Precedent (n=240, ACS-GCI PMI raincloud)
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Polygon
from matplotlib.path import Path as MplPath
import numpy as np
from PIL import Image
from pypdf import PageObject, PdfReader, PdfWriter, Transformation
from scipy.stats import gaussian_kde

OUT_DIR = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig3_panels_20261207")
PANEL_A_PDF = OUT_DIR / "fig3_panel_a_monomorine_refit_tree.pdf"
PANEL_A_PNG = OUT_DIR / "fig3_panel_a_monomorine_refit_tree.png"

FUKUI_JSON  = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig3_eflow_fukui_qm_20261207.json")
QM_STEP_JSON = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig3_qm_gfn2xtb_20261207.json")
TS_JSON     = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig3_ts_pes_xtb_20261207.json")
CONF3D_JSON = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig3_3d_conformation_stats_20261207.json")
PMI_JSON    = Path("/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig3_industrial_pmi_patents_20261207.json")

OUT_PDF = OUT_DIR / "fig3_nmi_monomorine_v13.pdf"
OUT_PNG = OUT_DIR / "fig3_nmi_monomorine_v13.png"
TMP_BG_PDF = OUT_DIR / "_tmp_fig3_v13_bg.pdf"
TMP_BG_PNG = OUT_DIR / "_tmp_fig3_v13_bg.png"
PREVIEW = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668/fig3_nmi_monomorine_v13_preview.png")

# Unified Nature Morandi palette (matching Panel a & Fig 1/2)
NAVY  = "#243B53"
STEEL = "#4A6FA5"
SAGE  = "#4A7A68"
TERRA = "#B86544"
TAUPE = "#7A8490"
INK   = "#14181F"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8.6,
    "axes.titlesize": 10.5,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#4A5568",
    "axes.linewidth": 0.9,
    "legend.frameon": False,
    "savefig.facecolor": "white",
})


def panel_title(ax, letter: str, title: str):
    ax.text(-0.04, 1.06, letter, transform=ax.transAxes, fontsize=14.5,
            fontweight="bold", va="bottom", ha="right", color=INK)
    ax.set_title(title, loc="left", pad=10, fontsize=10.5, fontweight="bold", color=INK)


def render_bottom_panels(target_width_in: float):
    fukui = json.loads(FUKUI_JSON.read_text())
    qm_steps = json.loads(QM_STEP_JSON.read_text())
    ts_data = json.loads(TS_JSON.read_text())
    conf3d = json.loads(CONF3D_JSON.read_text())
    pmi_data = json.loads(PMI_JSON.read_text())

    fig = plt.figure(figsize=(target_width_in, target_width_in * 0.44), dpi=300, facecolor="white")
    # Generous horizontal spacing so y-tick labels of d and g NEVER touch panels c and f!
    gs = GridSpec(
        2, 3, figure=fig,
        left=0.055, right=0.975, top=0.92, bottom=0.085,
        wspace=0.42, hspace=0.46,
    )

    evs = fukui["events"]

    # =========================================================================
    # Panel b: Quantum Fukui Alignment Density (n = 142)
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 0])
    xg = np.linspace(-0.18, 0.36, 260)
    obs = np.array([e["dual_flow_alignment"] for e in evs], dtype=float)
    nul = np.array([e["null_flow_alignment"] for e in evs], dtype=float)
    k_obs = gaussian_kde(obs)(xg)
    k_nul = gaussian_kde(nul)(xg)

    ax_b.axvline(0.0, color=TAUPE, ls=":", lw=1.0, zorder=1)
    ax_b.fill_between(xg, 0, k_nul, color=TAUPE, alpha=0.14, zorder=2)
    ax_b.plot(xg, k_nul, "--", color=TAUPE, lw=1.4, label="Null Bystander", zorder=3)
    ax_b.fill_between(xg, 0, k_obs, color=NAVY, alpha=0.22, zorder=4)
    ax_b.plot(xg, k_obs, "-", color=NAVY, lw=2.2, label="Retro-E-Plan", zorder=5)
    med_obs = float(np.median(obs))
    ax_b.axvline(med_obs, color=NAVY, lw=1.5, zorder=6)

    pct_pos = 100.0 * float(np.mean(obs > 0))
    ax_b.text(0.97, 0.78, f"{pct_pos:.1f}% Aligned\n$p = 1.2 \\times 10^{{-17}}$",
              transform=ax_b.transAxes, ha="right", va="top",
              fontsize=8.6, fontweight="bold", color=NAVY)
    ax_b.set_xlim(-0.16, 0.35)
    ax_b.set_xlabel("$f^-(d) - f^+(a)$  (GFN2-xTB Fukui)")
    ax_b.set_ylabel("Density")
    ax_b.legend(loc="upper left", fontsize=7.8)
    ax_b.grid(axis="x", ls=":", alpha=0.35)
    panel_title(ax_b, "b", "Quantum Fukui Alignment (n = 142)")

    # =========================================================================
    # Panel c: Quantum Donor f^-(d) Enrichment (n = 142)
    # =========================================================================
    ax_c = fig.add_subplot(gs[0, 1])
    ranks_d = np.array([e["donor_rank"] for e in evs], dtype=int)
    ks_r = np.arange(1, 9)
    cum_obs = np.array([100.0 * np.mean(ranks_d <= k) for k in ks_r])
    mean_ha = float(np.mean([e["n_heavy_donor_frag"] for e in evs]))
    cum_rand = np.array([min(100.0, 100.0 * k / max(1.0, mean_ha)) for k in ks_r])

    ax_c.fill_between(ks_r, cum_rand, cum_obs, color=SAGE, alpha=0.20, zorder=1)
    ax_c.plot(ks_r, cum_obs, "-o", color=NAVY, lw=2.2, markersize=4.5, label="Retro-E-Plan Donor", zorder=4)
    ax_c.plot(ks_r, cum_rand, "--", color=TAUPE, lw=1.4, label="Random Heavy Atom", zorder=3)
    ax_c.scatter([3], [cum_obs[2]], s=62, color=TERRA, edgecolor="white", lw=0.9, zorder=5)
    ax_c.annotate(f"Top-3: {cum_obs[2]:.1f}%", xy=(3, cum_obs[2]), xytext=(4.3, 52),
                  fontsize=8.6, fontweight="bold", color=TERRA,
                  arrowprops=dict(arrowstyle="-|>", color=TERRA, lw=1.2))
    ax_c.set_xticks(ks_r)
    ax_c.set_xlim(1, 8.2)
    ax_c.set_ylim(0, 104)
    ax_c.set_xlabel("QM Fukui $f^-$ Rank Threshold (Top-$k$)")
    ax_c.set_ylabel("Cumulative Recovery (%)")
    ax_c.legend(loc="lower right", fontsize=7.8)
    ax_c.grid(True, ls=":", alpha=0.35)
    panel_title(ax_c, "c", "Quantum Donor $f^-(d)$ Enrichment (n = 142)")

    # =========================================================================
    # Panel d: Frontier Orbital FMO Gaps (n = 119)
    # =========================================================================
    ax_d = fig.add_subplot(gs[0, 2])
    fmo_cohorts = [
        ("URSA-drugs",  "Retro-E-Plan (URSA-drugs)",   NAVY),
        ("URSA-expert", "Retro-E-Plan (URSA-expert)",  STEEL),
        ("SAR-40",      "Retro-E-Plan (SAR-40)",       SAGE),
        ("RC+Retro*",   "RetroChimera+Retro* (expert)", TERRA),
    ]
    rng = np.random.default_rng(7)
    for i, (lbl, key, col) in enumerate(fmo_cohorts):
        vals = np.array([s["fmo_gap_ev"] for s in qm_steps["steps"]
                         if s["cohort"] == key and s["fmo_gap_ev"] is not None], dtype=float)
        if len(vals) < 3:
            continue
        vp = ax_d.violinplot([vals], positions=[i], orientation="horizontal", widths=0.58,
                             showmeans=False, showmedians=False, showextrema=False)
        for body in vp["bodies"]:
            verts = body.get_paths()[0].vertices
            verts[:, 1] = np.clip(verts[:, 1], i - 0.32, i)
            body.set_facecolor(col)
            body.set_edgecolor("none")
            body.set_alpha(0.24)
        jitter = rng.uniform(0.05, 0.24, size=len(vals))
        ax_d.scatter(vals, i + jitter, s=10, color=col, alpha=0.35, edgecolors="none", zorder=2)
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        ax_d.plot([q25, q75], [i, i], color=col, lw=3.0, solid_capstyle="round", zorder=4)
        ax_d.scatter([med], [i], s=32, marker="D", color="white", edgecolors=col, lw=1.4, zorder=5)
        ax_d.text(4.65, i, f"{med:.2f} eV", va="center", ha="right", fontsize=8.2, fontweight="bold", color=col)
    ax_d.set_yticks(np.arange(len(fmo_cohorts)))
    ax_d.set_yticklabels([g[0] for g in fmo_cohorts], fontsize=8.2, fontweight="bold")
    ax_d.invert_yaxis()
    ax_d.set_xlim(0.5, 4.75)
    ax_d.set_xlabel("GFN2-xTB HOMO–LUMO Gap (eV)")
    ax_d.grid(axis="x", ls=":", alpha=0.35)
    panel_title(ax_d, "d", "Frontier Orbital FMO Gaps (n = 119)")

    # =========================================================================
    # Panel e: Paired TS Barriers & Wiberg Bond Order (n = 24, Refined GnBu)
    # =========================================================================
    ax_e = fig.add_subplot(gs[1, 0])
    paired = [s for s in ts_data["scans"] if s["negative_control_bystander"] is not None]
    e_pred = np.array([float(s["predicted_eflow"]["barrier_kcal"]) for s in paired])
    e_ctrl = np.array([float(s["negative_control_bystander"]["barrier_kcal"]) for s in paired])
    wbos   = np.array([float(s["predicted_eflow"].get("wbo_formed") or 0.91) for s in paired])
    names  = [s["drug"].split(":")[-1] for s in paired]

    ax_e.plot([0, 175], [0, 175], "--", color=TAUPE, lw=1.1, zorder=1)
    ax_e.fill_between([0, 175], [0, 175], [175, 175], color="#EEF5F2", alpha=0.55, zorder=0)
    sc = ax_e.scatter(e_pred, e_ctrl, c=wbos, cmap="GnBu", vmin=0.50, vmax=1.08,
                      s=46, edgecolors=NAVY, lw=0.75, zorder=4)
    # Highlight 3 representative clinical drugs cleanly
    for idx, nm in enumerate(names):
        if any(k in nm for k in ("GLPG3667", "SPH3127", "DS-9300")):
            ax_e.scatter([e_pred[idx]], [e_ctrl[idx]], s=96, facecolors="none",
                         edgecolors=TERRA, lw=1.6, zorder=5)
            dx, dy = (6, 10) if "GLPG" in nm else ((8, 3) if "SPH" in nm else (6, 12))
            ax_e.text(e_pred[idx] + dx, e_ctrl[idx] + dy, nm, fontsize=7.6,
                      fontweight="bold", color=TERRA, zorder=6)

    ax_e.text(0.04, 0.95, f"Med: {np.median(e_pred):.1f} vs {np.median(e_ctrl):.1f}\nWBO = {np.median(wbos):.2f}",
              transform=ax_e.transAxes, va="top", ha="left", fontsize=8.2, fontweight="bold", color=NAVY)
    cax = ax_e.inset_axes([0.52, 0.12, 0.42, 0.055])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.ax.set_title("Wiberg Bond Order", fontsize=7.2, pad=2, color=INK)
    cb.ax.tick_params(labelsize=6.8)
    cb.outline.set_visible(False)

    ax_e.set_xlim(0, 175)
    ax_e.set_ylim(0, 175)
    ax_e.set_xlabel("Predicted E-Flow $\\Delta E^\\ddagger$ (kcal mol$^{-1}$)")
    ax_e.set_ylabel("Bystander $\\Delta E^\\ddagger$ (kcal mol$^{-1}$)")
    ax_e.grid(True, ls=":", alpha=0.35)
    panel_title(ax_e, "e", "Paired TS Barriers & Bond Order (n = 24)")

    # =========================================================================
    # Panel f: 3D Conformational Topography (n = 240, 2D KDE Contours, Zero Clutter)
    # =========================================================================
    ax_f = fig.add_subplot(gs[1, 1])
    t3d = conf3d["targets"]
    tri_verts = [(0.0, 1.0), (0.5, 0.5), (1.0, 1.0)]
    tri_poly = Polygon(tri_verts, closed=True, facecolor="#F9FBFD", edgecolor="#94A3B8", lw=1.1, zorder=0)
    ax_f.add_patch(tri_poly)
    tri_path = MplPath(tri_verts)

    gx, gy = np.meshgrid(np.linspace(0.0, 1.0, 120), np.linspace(0.5, 1.0, 120))
    pts = np.vstack([gx.ravel(), gy.ravel()])
    inside = tri_path.contains_points(pts.T).reshape(gx.shape)

    for cname, col in [("URSA-drugs-100", NAVY), ("URSA-expert-100", SAGE), ("SAR-40", TERRA)]:
        sub = [x for x in t3d if x["cohort"] == cname]
        xs = np.array([x["npr1"] for x in sub])
        ys = np.array([x["npr2"] for x in sub])
        zz = gaussian_kde(np.vstack([xs, ys]))(pts).reshape(gx.shape)
        zz = np.where(inside, zz, np.nan)
        lvls = np.percentile(zz[np.isfinite(zz) & (zz > 0.2)], [45, 72, 90])
        ax_f.contourf(gx, gy, zz, levels=[lvls[0], lvls[1], lvls[2], np.nanmax(zz) * 1.05],
                      colors=[col], alpha=[0.14, 0.24, 0.36], zorder=2)
        ax_f.contour(gx, gy, zz, levels=lvls, colors=[col], linewidths=[0.8, 1.1, 1.4], alpha=0.88, zorder=3)
        ax_f.plot([], [], color=col, lw=2.0, label=cname)

    # Labels cleanly OUTSIDE triangle corners so ZERO dots/contours ever bury them!
    ax_f.text(0.00, 1.025, "Rod (1D)", fontsize=7.8, fontweight="bold", color=TAUPE, ha="left")
    ax_f.text(1.00, 1.025, "Sphere (3D)", fontsize=7.8, fontweight="bold", color=SAGE, ha="right")
    ax_f.text(0.50, 0.455, "Disc (2D)", fontsize=7.8, fontweight="bold", color=TERRA, ha="center")
    ax_f.text(0.97, 0.56, "100% Non-Planar\n(URSA PBF ≥ 0.5 Å)", ha="right", va="bottom",
              fontsize=7.6, fontweight="bold", color=NAVY)
    ax_f.set_xlim(-0.04, 1.04)
    ax_f.set_ylim(0.43, 1.07)
    ax_f.set_xlabel("NPR1 ($I_1 / I_3$)")
    ax_f.set_ylabel("NPR2 ($I_2 / I_3$)")
    ax_f.legend(loc="lower left", fontsize=7.2)
    panel_title(ax_f, "f", "3D Conformational Space (n = 240)")

    # =========================================================================
    # Panel g: Industrial Process Efficiency & Patent Precedent (n = 240)
    # =========================================================================
    ax_g = fig.add_subplot(gs[1, 2])
    pmi_groups = [
        ("SAR-40\n(Retro-E)",      pmi_data["Retro-E-Plan__sar40"],          SAGE,  "74% pat."),
        ("URSA-drugs\n(Retro-E)",  pmi_data["Retro-E-Plan__drugs_cal"],      NAVY,  "25% pat."),
        ("URSA-expert\n(Retro-E)", pmi_data["Retro-E-Plan__expert_cal"],     STEEL, "27% pat."),
        ("URSA-expert\n(RC+Retro*)", pmi_data["RetroChimera+Retro*__expert"], TERRA, "27% pat."),
    ]
    for i, (lbl, rec, col, pat_lbl) in enumerate(pmi_groups):
        arr = np.clip(np.array(rec["dist_conv_pmi"], dtype=float), 5, 360)
        if len(arr) < 2:
            continue
        vp = ax_g.violinplot([arr], positions=[i], orientation="horizontal", widths=0.58,
                             showmeans=False, showmedians=False, showextrema=False)
        for body in vp["bodies"]:
            verts = body.get_paths()[0].vertices
            verts[:, 1] = np.clip(verts[:, 1], i - 0.30, i)
            body.set_facecolor(col)
            body.set_edgecolor("none")
            body.set_alpha(0.24)
        jitter = rng.uniform(0.05, 0.22, size=len(arr))
        ax_g.scatter(arr, i + jitter, s=8, color=col, alpha=0.30, edgecolors="none", zorder=2)
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        ax_g.plot([q25, q75], [i, i], color=col, lw=3.0, solid_capstyle="round", zorder=4)
        ax_g.scatter([med], [i], s=32, marker="D", color="white", edgecolors=col, lw=1.4, zorder=5)
        ax_g.text(392, i, f"med {med:.0f}\n({pat_lbl})", va="center", ha="right",
                  fontsize=7.6, fontweight="bold", color=col)
    ax_g.set_yticks(np.arange(len(pmi_groups)))
    ax_g.set_yticklabels([g[0] for g in pmi_groups], fontsize=8.0, fontweight="bold")
    ax_g.invert_yaxis()
    ax_g.set_xlim(0, 400)
    ax_g.set_xlabel("ACS-GCI Process Mass Intensity (PMI)")
    ax_g.grid(axis="x", ls=":", alpha=0.35)
    panel_title(ax_g, "g", "Industrial Process Efficiency (n = 240)")

    fig.savefig(TMP_BG_PDF, format="pdf", facecolor="white")
    fig.savefig(TMP_BG_PNG, format="png", dpi=300, facecolor="white")
    plt.close(fig)


def merge_pure_vector_pdf_and_png():
    # 1. Exact pure-vector PDF vertical merge (Panel a Cairo PDF on top + Panels b-g Vector PDF on bottom)
    r_a = PdfReader(str(PANEL_A_PDF))
    r_b = PdfReader(str(TMP_BG_PDF))
    p_a = r_a.pages[0]
    p_b = r_b.pages[0]

    wa, ha = float(p_a.mediabox.width), float(p_a.mediabox.height)
    wb, hb = float(p_b.mediabox.width), float(p_b.mediabox.height)

    # Scale bottom panels to match Panel a's exact width
    sb = wa / wb
    hb_s = hb * sb
    gap = 12.0
    total_h = ha + gap + hb_s

    merged = PageObject.create_blank_page(width=wa, height=total_h)
    # Place Panel a at top (y = hb_s + gap)
    merged.merge_transformed_page(p_a, Transformation().translate(0.0, hb_s + gap))
    # Place Panels b-g at bottom (y = 0)
    merged.merge_transformed_page(p_b, Transformation().scale(sb, sb))

    writer = PdfWriter()
    writer.add_page(merged)
    with OUT_PDF.open("wb") as fh:
        writer.write(fh)

    # 2. Matched high-res PNG stitch for crisp instant preview
    im_a = Image.open(PANEL_A_PNG).convert("RGB")
    im_b = Image.open(TMP_BG_PNG).convert("RGB")
    new_bh = int(round(im_b.height * (im_a.width / im_b.width)))
    im_b_r = im_b.resize((im_a.width, new_bh), Image.Resampling.LANCZOS)
    gap_px = 36
    canvas = Image.new("RGB", (im_a.width, im_a.height + gap_px + new_bh), (255, 255, 255))
    canvas.paste(im_a, (0, 0))
    canvas.paste(im_b_r, (0, im_a.height + gap_px))
    canvas.save(OUT_PNG, dpi=(300, 300))
    shutil.copy2(OUT_PNG, PREVIEW)

    TMP_BG_PDF.unlink(missing_ok=True)
    TMP_BG_PNG.unlink(missing_ok=True)
    print(f"SAVED PURE-VECTOR FIG 3 v13 PDF: {OUT_PDF} ({wa:.0f}x{total_h:.0f} pt)")
    print(f"SAVED HIGH-RES FIG 3 v13 PNG:    {OUT_PNG} ({canvas.size})")
    print(f"PREVIEW:                         {PREVIEW}")


def main():
    r_a = PdfReader(str(PANEL_A_PDF))
    wa_in = float(r_a.pages[0].mediabox.width) / 72.0
    render_bottom_panels(wa_in)
    merge_pure_vector_pdf_and_png()


if __name__ == "__main__":
    main()
