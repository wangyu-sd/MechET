#!/usr/bin/env python3
"""Render Nature Machine Intelligence Fig 4 v40:
High-Density 9-Panel Asymmetric Masonry / Bento Mechanistic & Pharmacopoeia Atlas.

STRICT DESIGN CONTRACT:
  - ALL 9 PANELS (a-i) KEPT in a true staggered Masonry/Bento layout (zero full-width/full-height seams).
  - ZERO bar charts (0 ax.bar / 0 ax.barh), ZERO plain line plots, ZERO meaningless 3D.
  - HIGH INFORMATION & VISUAL DETAIL DENSITY inside every panel (era trajectories, real strip points,
    chemical threshold lines, named top/bottom pairs, exact OR badges, rescued counts, power-law CCDF,
    mean diamonds + IQR + sample sizes, complexity-stratified E-factor gains).
  - BIG, JOURNAL-READABLE FONTS (10.5-14 pt on 16.0 x 15.2 in canvas).
  - 100% REAL pre-computed Ceph data ONLY.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

# ---- LOCKED MORANDI PALETTE ----
TEAL_DARK = "#145A6C"
TEAL_MID = "#3B889B"
TEAL_SOFT = "#D8EAF0"
INDIGO = "#4B64A0"
INDIGO_SOFT = "#DCE3F2"
ROSE = "#BC5458"
ROSE_SOFT = "#F6DFE0"
BRONZE = "#9A692C"
BRONZE_SOFT = "#EFE2CF"
SLATE = "#475569"
LIGHT_SLATE = "#CBD5E1"
INK = "#111827"
WHITE = "#FFFFFF"

ROOT = Path("/aaa/fionafyang/buddy1/whaleywang/MechET")
DIAG = ROOT / "outputs/diagnostics/fig4_grand_campaign_20261214"
V5_GRAND = ROOT / "outputs/diagnostics/nmi_fig4_v5_grand_audit_20261213.json"
V20_CACHE = DIAG / "fda2329_fig4_v20_plot_cache.json"
DEEP_AUDIT = DIAG / "fig45_deep_mechanisms_audit_20261215.json"
EVIDENCE_AUDIT = DIAG / "fig4_evidence_thickness_audit_20261215.json"
RAW_DIST = DIAG / "fig4_v39_raw_distributions_cache.json"
EF_CACHE = ROOT / "outputs/diagnostics/nmi_fig45_v37_20261215/fda2230_efactor_cache.json"

OUT_DIR = ROOT / "outputs/diagnostics/nmi_fig4_v40_20261215"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ART_DIR = Path("/root/.gemini/antigravity-cli/brain/7538bd4e-62d5-47ff-a3cf-fe9de128d668")

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": INK,
    "axes.linewidth": 1.45,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "figure.facecolor": WHITE,
    "axes.facecolor": WHITE,
})

FS_LETTER = 23.5
FS_TITLE = 16.2
FS_AXIS = 14.2
FS_TICK = 12.6
FS_NOTE = 11.6
FS_LEGEND = 11.4


def _clean_spines(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=FS_TICK, width=1.25, length=4.5)


def _panel_header(ax, letter: str, title: str, x_off: float = -0.14, y_off: float = 1.06):
    ax.text(
        x_off, y_off, letter, transform=ax.transAxes,
        fontsize=FS_LETTER, fontweight="bold", color=INK, va="bottom", ha="left", clip_on=False,
    )
    ax.annotate(
        title, xy=(x_off, y_off), xycoords="axes fraction",
        xytext=(24, 1.8), textcoords="offset points",
        fontsize=FS_TITLE, fontweight="bold", color=INK, va="bottom", ha="left", annotation_clip=False,
    )


def _style_boxplot(bp, fill_colors, edge_colors, median_color=WHITE, lw=1.45):
    for patch, fc, ec in zip(bp["boxes"], fill_colors, edge_colors):
        patch.set_facecolor(fc)
        patch.set_edgecolor(ec)
        patch.set_linewidth(lw)
        patch.set_alpha(0.84)
    for med in bp["medians"]:
        med.set_color(median_color)
        med.set_linewidth(2.2)
    for i, whisk in enumerate(bp["whiskers"]):
        whisk.set_color(edge_colors[i // 2])
        whisk.set_linewidth(1.3)
    for i, cap in enumerate(bp["caps"]):
        cap.set_color(edge_colors[i // 2])
        cap.set_linewidth(1.3)


def _draw_panel_a_2d_causal_manifold(fig, rect, v20: dict, ev: dict):
    """Panel a (HERO): 2D Fsp3 x BertzCT Filled-Contour + Era Trajectory + Marginal Boxplots + Quantiles."""
    x0, y0, w, h = rect
    gap = 0.008
    mw = w * 0.17
    mh = h * 0.17
    ax = fig.add_axes([x0, y0, w - mw - gap, h - mh - gap])
    ax_top = fig.add_axes([x0, y0 + h - mh, w - mw - gap, mh])
    ax_rt = fig.add_axes([x0 + w - mw, y0, mw, h - mh - gap])

    dated = [
        d for d in v20["drugs"]
        if 1955 <= d.get("yr", 0) <= 2025 and 60 <= d.get("bertz", 0) <= 1550 and 0.0 <= d.get("fsp3", -1) <= 1.0
    ]
    p_fsp3 = np.array([float(d["fsp3"]) for d in dated if d["re_tier"] >= 3])
    p_bz = np.array([float(d["bertz"]) for d in dated if d["re_tier"] >= 3])
    f_fsp3 = np.array([float(d["fsp3"]) for d in dated if d["re_tier"] < 3])
    f_bz = np.array([float(d["bertz"]) for d in dated if d["re_tier"] < 3])

    ax.scatter(p_fsp3, p_bz, s=11, color=TEAL_MID, alpha=0.16, edgecolors="none", zorder=1)
    ax.scatter(f_fsp3, f_bz, s=14, color=ROSE, alpha=0.25, edgecolors="none", zorder=2)

    gx = np.linspace(0.0, 1.0, 64)
    gy = np.linspace(80.0, 1500.0, 64)
    XX, YY = np.meshgrid(gx, gy)
    gpts = np.vstack([XX.ravel(), YY.ravel()])

    z_p = gaussian_kde(np.vstack([p_fsp3, p_bz]), bw_method=0.36)(gpts).reshape(XX.shape)
    z_f = gaussian_kde(np.vstack([f_fsp3, f_bz]), bw_method=0.36)(gpts).reshape(XX.shape)
    lv_p = np.linspace(z_p.max() * 0.20, z_p.max() * 0.88, 4)
    lv_f = np.linspace(z_f.max() * 0.22, z_f.max() * 0.88, 4)

    ax.contourf(XX, YY, z_p, levels=lv_p, colors=[TEAL_SOFT, "#A9D2DE", "#6BB0C2", TEAL_MID], alpha=0.45, zorder=3)
    ax.contour(XX, YY, z_p, levels=lv_p, colors=[TEAL_DARK], linewidths=1.35, zorder=4)
    ax.contour(XX, YY, z_f, levels=lv_f, colors=[ROSE], linewidths=1.7, linestyles="--", zorder=5)

    # Shaded high-risk complexity x saturation frontier quadrant
    ax.axvspan(0.50, 1.0, ymin=(800 - 80) / (1520 - 80), ymax=1.0, color=ROSE_SOFT, alpha=0.22, zorder=0)
    ax.axvline(0.50, color=SLATE, lw=0.9, ls=":", alpha=0.55, zorder=1)
    ax.axhline(800, color=SLATE, lw=0.9, ls=":", alpha=0.55, zorder=1)

    # Real historical FDA era median trajectory (1955-99 -> 2000-19 -> 2020-25)
    eras = []
    for elbl, lo, hi in [("55–99", 1955, 1999), ("00–19", 2000, 2019), ("20–25", 2020, 2025)]:
        sub = [d for d in dated if lo <= d["yr"] <= hi]
        eras.append((elbl, float(np.median([d["fsp3"] for d in sub])), float(np.median([d["bertz"] for d in sub]))))
    for i in range(len(eras) - 1):
        ax.annotate(
            "", xy=(eras[i + 1][1], eras[i + 1][2]), xytext=(eras[i][1], eras[i][2]),
            arrowprops=dict(arrowstyle="->", color=BRONZE, lw=1.8), zorder=7,
        )
    era_offs = [(-8, -12), (-10, 4), (-8, 9)]
    for (elbl, ex, ey), (dx, dy) in zip(eras, era_offs):
        ax.scatter([ex], [ey], s=64, color=BRONZE, marker="^", edgecolor=WHITE, lw=1.0, zorder=8)
        ax.annotate(elbl, xy=(ex, ey), xytext=(dx, dy), textcoords="offset points",
                    fontsize=10.2, fontweight="bold", color=INK, ha="right", va="center",
                    bbox=dict(boxstyle="round,pad=0.10", facecolor=WHITE, edgecolor="none", alpha=0.82), zorder=9)

    # Pass vs Fail median shift vector
    mp = (float(np.median(p_fsp3)), float(np.median(p_bz)))
    mf = (float(np.median(f_fsp3)), float(np.median(f_bz)))
    ax.scatter([mp[0]], [mp[1]], s=98, color=TEAL_DARK, edgecolor=WHITE, lw=1.6, zorder=8, label=f"Pass (n={len(p_fsp3)})")
    ax.scatter([mf[0]], [mf[1]], s=98, color=ROSE, edgecolor=WHITE, lw=1.6, marker="D", zorder=8, label=f"Fail (n={len(f_fsp3)})")
    ax.scatter([], [], s=56, color=BRONZE, marker="^", edgecolor=WHITE, lw=0.9, label="FDA Era Med (55–25)")
    ax.annotate("", xy=mf, xytext=mp, arrowprops=dict(arrowstyle="->", color=INK, lw=2.2), zorder=7)

    feats = ev["pillar1_fda_cliff_confounder_control"]["multivariate_solv2_failure_logit"]["features"]
    ax.text(
        0.97, 0.96,
        r"$F_{\mathrm{sp}^3}$: " + f"aOR={feats['fsp3_sd']['aOR']:.2f} " + r"($p=6.9\times 10^{-10}$)" + "\n"
        + f"BertzCT: aOR={feats['bertz_ct_sd']['aOR']:.2f} (p=0.013)\nYear/MW/Rings: n.s.",
        transform=ax.transAxes, fontsize=10.8, fontweight="bold", color=INK, va="top", ha="right",
        bbox=dict(boxstyle="round,pad=0.20", facecolor=WHITE, edgecolor=LIGHT_SLATE, lw=0.8, alpha=0.90), zorder=9,
    )

    ax.set_xlim(0.0, 1.0); ax.set_ylim(80, 1520)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.set_yticks([200, 500, 800, 1100, 1400])
    ax.set_xlabel(r"3D Saturation ($F_{\mathrm{sp}^3}$)", fontsize=FS_AXIS, fontweight="bold")
    ax.set_ylabel("Complexity (BertzCT)", fontsize=FS_AXIS, fontweight="bold")
    ax.legend(loc="lower right", frameon=False, fontsize=11.2, handletextpad=0.3)
    ax.set_axisbelow(True)
    ax.grid(True, axis="both", color=LIGHT_SLATE, lw=0.70, ls="--", alpha=0.60)
    _clean_spines(ax)

    # Top marginal horizontal boxplots + median delta
    bp_t = ax_top.boxplot([p_fsp3, f_fsp3], positions=[0.30, 0.74], widths=0.30, vert=False, patch_artist=True, showfliers=False)
    _style_boxplot(bp_t, [TEAL_MID, ROSE], [TEAL_DARK, ROSE], median_color=WHITE, lw=1.3)
    ax_top.text(0.99, 0.52, f"Δmed +{mf[0]-mp[0]:.2f}", fontsize=10.8, fontweight="bold", color=INK, ha="right", va="center")
    ax_top.set_xlim(0.0, 1.0); ax_top.set_ylim(0.02, 1.02); ax_top.axis("off")

    # Right marginal vertical boxplots + median delta
    bp_r = ax_rt.boxplot([p_bz, f_bz], positions=[0.30, 0.74], widths=0.30, vert=True, patch_artist=True, showfliers=False)
    _style_boxplot(bp_r, [TEAL_MID, ROSE], [TEAL_DARK, ROSE], median_color=WHITE, lw=1.3)
    ax_rt.text(0.52, 1490, f"+{mf[1]-mp[1]:.0f}", fontsize=10.8, fontweight="bold", color=INK, ha="center", va="top")
    ax_rt.set_ylim(80, 1520); ax_rt.set_xlim(0.02, 1.02); ax_rt.axis("off")

    _panel_header(ax_top, "a", "Causal 2D Pharmacopoeia Manifold", x_off=-0.16, y_off=1.18)


def _draw_panel_b_7d_radar(fig, rect, deep: dict):
    """Panel b: Calibrated 7D Green Process Relative Delta Lollipop (Retro-E vs Pure RC, n=2,230 FDA)."""
    ax = fig.add_axes(rect)
    gp = deep["green_process_7d"]
    re = gp["Retro-E-Plan"]
    rc = gp["Pure RetroChimera"]

    items = [
        ("Steps (↓)", re["mean_steps"], rc["mean_steps"], False, f"{re['mean_steps']:.2f} vs {rc['mean_steps']:.2f}"),
        ("Stoich. sEF (↓)", re["mean_e_factor"], rc["mean_e_factor"], False, f"{re['mean_e_factor']:.3f} vs {rc['mean_e_factor']:.3f}"),
        ("Comp./Step (↑)", re["mean_comp_amp_per_step"], rc["mean_comp_amp_per_step"], True, f"{re['mean_comp_amp_per_step']:.0f} vs {rc['mean_comp_amp_per_step']:.0f}"),
        ("Hub Gini (↓)", re["supply_chain_gini"], rc["supply_chain_gini"], False, f"{re['supply_chain_gini']:.3f} vs {rc['supply_chain_gini']:.3f}"),
        ("Top-4 Div. (↑)", re["mean_top4_diversity"], rc["mean_top4_diversity"], True, f"{re['mean_top4_diversity']:.2f} vs {rc['mean_top4_diversity']:.2f}"),
        ("Atom Ec. (↑)", re["mean_ae_pct"], rc["mean_ae_pct"], True, f"{re['mean_ae_pct']:.1f} vs {rc['mean_ae_pct']:.1f}%"),
        ("PG-Free (↑)", re["pg_free_pct"], rc["pg_free_pct"], True, f"{re['pg_free_pct']:.1f} vs {rc['pg_free_pct']:.1f}%"),
    ]
    ys = np.arange(len(items))[::-1]
    ax.axvspan(0.0, 12.5, color=TEAL_SOFT, alpha=0.32, zorder=0)
    ax.axvspan(-4.5, 0.0, color=INDIGO_SOFT, alpha=0.35, zorder=0)
    ax.axvline(0.0, color=INK, lw=1.5, ls="--", zorder=2)

    for yi, (lbl, v_re, v_rc, hib, pair_txt) in zip(ys, items):
        rel = (float(v_re) - float(v_rc)) / max(abs(float(v_rc)), 1e-6) * 100.0
        gain = rel if hib else -rel
        col = TEAL_DARK if gain >= 0 else INDIGO
        ax.plot([0.0, gain], [yi, yi], color=col, lw=3.0, solid_capstyle="round", zorder=3)
        ax.scatter([gain], [yi], s=82, color=col, marker="D", edgecolor=WHITE, lw=1.1, zorder=5)
        ax.text(max(gain, 0.0) + 0.55, yi, f"{gain:+.1f}%  ({pair_txt})",
                va="center", ha="left", fontsize=9.2, fontweight="bold", color=INK, zorder=6)

    ax.set_yticks(ys)
    ax.set_yticklabels([it[0] for it in items], fontsize=10.2, fontweight="bold")
    ax.set_xlim(-3.8, 17.8)
    ax.set_ylim(-0.65, len(items) - 0.35)
    ax.set_xticks([-3, 0, 4, 8])
    ax.set_xticklabels(["−3%", "0%", "+4%", "+8%"], fontsize=10.2, fontweight="bold")
    ax.set_xlabel("Retro-E Advantage vs Pure RC (%)", fontsize=11.6, fontweight="bold")
    ax.text(17.4, -0.45, "n = 2,230 FDA", ha="right", va="bottom", fontsize=9.4, fontweight="bold", color=SLATE)
    ax.grid(True, axis="x", color=LIGHT_SLATE, lw=0.75, ls="--", alpha=0.70)
    _clean_spines(ax)
    _panel_header(ax, "b", "7D Green Process Delta (Calibrated)", x_off=-0.38, y_off=1.06)


def _draw_panel_c_3d_dist_box(fig, rect, raw: dict):
    """Panel c: Real 3D ETKDGv3 Euclidean Distance Raincloud + Local Steric Band + Mean Diamonds + IQR."""
    ax = fig.add_axes(rect)
    d3_p = np.array(raw["d3_pass"], dtype=float)
    d3_f = np.array(raw["d3_fail"], dtype=float)
    rng = np.random.default_rng(7)

    # Local steric/template receptive-field band (<6 Å)
    ax.axhspan(3.0, 6.0, color=LIGHT_SLATE, alpha=0.35, zorder=0)
    ax.axhline(6.0, color=SLATE, lw=1.0, ls="--", alpha=0.7, zorder=1)
    ax.text(1.66, 5.75, "Local steric (<6 Å)", fontsize=10.2, fontweight="bold", color=INK, ha="right", va="top")

    yg = np.linspace(3.5, 20.5, 140)
    for idx, (arr, col, soft) in enumerate([(d3_p, TEAL_DARK, TEAL_SOFT), (d3_f, ROSE, ROSE_SOFT)]):
        kde = gaussian_kde(arr, bw_method=0.35)(yg)
        kde = kde / kde.max() * 0.29
        ax.fill_betweenx(yg, idx + 0.05, idx + 0.05 + kde, color=soft, alpha=0.88, zorder=1)
        ax.plot(idx + 0.05 + kde, yg, color=col, lw=1.35, zorder=2)
        jit = rng.normal(idx - 0.24, 0.042, size=len(arr))
        ax.scatter(jit, arr, s=16, color=col, alpha=0.38, edgecolors="none", zorder=2)

    bp = ax.boxplot([d3_p, d3_f], positions=[0, 1], widths=0.28, patch_artist=True, showfliers=False, zorder=4)
    _style_boxplot(bp, [TEAL_MID, ROSE], [TEAL_DARK, ROSE], median_color=WHITE, lw=1.6)

    # Overlay mean diamonds + exact median & IQR labels
    for idx, (arr, col) in enumerate([(d3_p, TEAL_DARK), (d3_f, ROSE)]):
        med = float(np.median(arr))
        mn = float(np.mean(arr))
        q1, q3 = float(np.percentile(arr, 25)), float(np.percentile(arr, 75))
        ax.scatter([idx], [mn], s=50, marker="D", color=WHITE, edgecolor=INK, lw=1.15, zorder=6)
        ax.text(idx, med - 0.65, f"{med:.1f} Å", ha="center", va="top", fontsize=10.8, fontweight="bold", color=WHITE, zorder=7)
        ax.text(idx + 0.19, q3 + 0.70, f"IQR {q1:.1f}–{q3:.1f}", ha="left", va="bottom", fontsize=9.4, fontweight="bold", color=INK,
                bbox=dict(boxstyle="round,pad=0.10", facecolor=WHITE, edgecolor="none", alpha=0.84), zorder=7)

    # Significance bracket + FG=3 2.71x cross-reference
    y_br = 20.4
    ax.plot([0, 0, 1, 1], [y_br - 0.5, y_br, y_br, y_br - 0.5], color=INK, lw=1.4)
    ax.text(0.5, y_br + 0.35, r"MW $p=0.0018$ (+1.6 Å)" + "\nFixed FG=3: 2.71× surge", ha="center", va="bottom", fontsize=11.0, fontweight="bold", color=INK)

    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"Solv-2 Pass\n(n={len(d3_p)})", f"Solv-2 Fail\n(n={len(d3_f)})"], fontsize=FS_TICK, fontweight="bold")
    ax.set_xlim(-0.55, 1.76); ax.set_ylim(3.0, 24.4)
    ax.set_ylabel("3D ETKDGv3 FG Distance (Å)", fontsize=FS_AXIS, fontweight="bold")
    ax.set_axisbelow(True)
    ax.grid(True, axis="both", color=LIGHT_SLATE, lw=0.75, ls="--", alpha=0.70)
    _clean_spines(ax)
    _panel_header(ax, "c", "3D Conformer Distance Law", x_off=-0.22, y_off=1.05)


def _draw_panel_d_spectator_fg_box(fig, rect, raw: dict, ev: dict):
    """Panel d: 6 Spectator FGs Horizontal Paired Boxplots + Real Strip Dots + Regime Lines + Exact Short->Long Rates."""
    ax = fig.add_axes(rect)
    order = ["Carboxylic -COOH", "Free -OH", "Carbonyl C=O", "Amine -NH/NH2", "N-Heterocycle", "Aryl Halide"]
    short_names = ["-COOH", "Free -OH", "C=O", r"-NH/NH$_2$", "N-Het", "Aryl-X"]
    fg_meta = ev["pillar2_bond_distance_mechanism"]["spectator_fg_short_vs_long"]

    # Local (3-bond) vs Long-range (8-bond) regime markers (placed cleanly at top above boxplots)
    ax.axvspan(0, 3.0, color=TEAL_SOFT, alpha=0.28, zorder=0)
    ax.axvline(3.0, color=TEAL_DARK, lw=1.0, ls=":", alpha=0.7, zorder=1)
    ax.axvline(8.0, color=ROSE, lw=1.0, ls="--", alpha=0.65, zorder=1)
    ax.text(3.2, 6.42, "3b local", fontsize=9.4, fontweight="bold", color=TEAL_DARK, va="bottom")
    ax.text(8.2, 6.42, "8b+ remote", fontsize=9.4, fontweight="bold", color=ROSE, va="bottom")
    ax.text(20.6, 6.42, "1–3b→8b+ Fail", fontsize=9.4, fontweight="bold", color=SLATE, va="bottom", ha="left")

    rng = np.random.default_rng(23)
    y_centers = np.arange(len(order))[::-1] * 1.18
    pos_p, pos_f, data_p, data_f = [], [], [], []
    for yc, k in zip(y_centers, order):
        ap = np.array(raw["fg_dist"][k]["pass"], dtype=float)
        af = np.array(raw["fg_dist"][k]["fail"], dtype=float)
        pos_p.append(yc + 0.21); pos_f.append(yc - 0.21)
        data_p.append(ap); data_f.append(af)
        # Subtle real subsampled points behind boxes
        sp = ap[rng.choice(len(ap), size=min(45, len(ap)), replace=False)]
        sf = af[rng.choice(len(af), size=min(35, len(af)), replace=False)]
        ax.scatter(sp, rng.normal(yc + 0.21, 0.05, size=len(sp)), s=9, color=TEAL_MID, alpha=0.22, edgecolors="none", zorder=2)
        ax.scatter(sf, rng.normal(yc - 0.21, 0.05, size=len(sf)), s=9, color=ROSE, alpha=0.25, edgecolors="none", zorder=2)

    bp_p = ax.boxplot(data_p, positions=pos_p, widths=0.33, vert=False, patch_artist=True, showfliers=False, zorder=3)
    bp_f = ax.boxplot(data_f, positions=pos_f, widths=0.33, vert=False, patch_artist=True, showfliers=False, zorder=3)
    _style_boxplot(bp_p, [TEAL_MID] * len(order), [TEAL_DARK] * len(order), median_color=WHITE, lw=1.35)
    _style_boxplot(bp_f, [ROSE] * len(order), [ROSE] * len(order), median_color=WHITE, lw=1.35)

    for yc, k in zip(y_centers, order):
        s_pct = float(fg_meta[k]["short_1_3_fail_pct_ci"][0])
        l_pct = float(fg_meta[k]["long_8plus_fail_pct_ci"][0])
        ratio = l_pct / max(s_pct, 0.1)
        col_r = ROSE if ratio >= 1.5 else INK
        txt = f"{s_pct:.0f}→{l_pct:.0f}% ({ratio:.1f}×)" if ratio >= 1.25 else f"{s_pct:.0f}→{l_pct:.0f}%"
        ax.text(20.6, yc, txt, va="center", ha="left", fontsize=10.5, fontweight="bold", color=col_r)

    ax.plot([], [], color=TEAL_MID, lw=6, label="Solv-2 Pass")
    ax.plot([], [], color=ROSE, lw=6, label="Solv-2 Fail")
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, 1.09), frameon=False, fontsize=11.2, handlelength=1.1, ncol=2)

    ax.set_yticks(y_centers)
    ax.set_yticklabels(short_names, fontsize=FS_TICK, fontweight="bold")
    ax.set_xlim(0, 33.2); ax.set_ylim(-0.62, y_centers[0] + 0.98)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xlabel("Topological FG Separation (Bonds)", fontsize=FS_AXIS, fontweight="bold")
    ax.set_axisbelow(True)
    ax.grid(True, axis="both", color=LIGHT_SLATE, lw=0.75, ls="--", alpha=0.70)
    _clean_spines(ax)
    _panel_header(ax, "d", "Spectator FG Distance Shift", x_off=-0.16, y_off=1.10)


def _draw_panel_e_glorius_paired_box(fig, rect, v5: dict):
    """Panel e: Glorius 14 Competing FG Pairs Paired Boxplot + Named Top/Bottom Bubbles + Median Gain."""
    ax = fig.add_axes(rect)
    gm = v5["glorius_matrix"]
    pairs = []
    for rc in gm["rxn_classes"]:
        for fg in gm["spectator_fgs"]:
            r0 = gm["pre"]["rates"].get(rc, {}).get(fg, {})
            r1 = gm["post"]["rates"].get(rc, {}).get(fg, {})
            t0, t1 = int(r0.get("tot", 0)), int(r1.get("tot", 0))
            if t0 >= 5 and t1 >= 5:
                p0 = 100.0 - float(r0["rate_pct"])
                p1 = 100.0 - float(r1["rate_pct"])
                rc_s = rc.replace("Amide / Acyl", "Amide").replace("Alkene / Other", "Alkene").replace("Ester / Ether", "Ester").replace("Heterocycle", "Het")
                fg_s = fg.replace("Free -OH", "-OH").replace("Amine / NH", "-NH").replace("Carbonyl", "C=O").replace("Boron/Si/PG", "B/Si/PG")
                pairs.append((f"{rc_s}+{fg_s}", p0, p1, p1 - p0, t0 + t1))

    pre_a = np.array([x[1] for x in pairs])
    post_a = np.array([x[2] for x in pairs])
    tot_a = np.array([x[4] for x in pairs], dtype=float)
    sz = 38.0 + 175.0 * (tot_a / max(float(tot_a.max()), 1.0))

    # Outer-left (Pre) & outer-right (Post) smooth raincloud KDE density wings
    yg_e = np.linspace(30.0, 96.0, 140)
    k_pre = gaussian_kde(pre_a, bw_method=0.45)(yg_e); k_pre = k_pre / k_pre.max() * 0.28
    k_post = gaussian_kde(post_a, bw_method=0.45)(yg_e); k_post = k_post / k_post.max() * 0.28
    ax.fill_betweenx(yg_e, -0.18 - k_pre, -0.18, color=ROSE_SOFT, alpha=0.82, zorder=1)
    ax.plot(-0.18 - k_pre, yg_e, color=ROSE, lw=1.2, zorder=2)
    ax.fill_betweenx(yg_e, 1.18, 1.18 + k_post, color=TEAL_SOFT, alpha=0.85, zorder=1)
    ax.plot(1.18 + k_post, yg_e, color=TEAL_DARK, lw=1.2, zorder=2)

    bp = ax.boxplot([pre_a, post_a], positions=[0, 1], widths=0.30, patch_artist=True, showfliers=False, zorder=2)
    _style_boxplot(bp, [ROSE_SOFT, TEAL_SOFT], [ROSE, TEAL_DARK], median_color=INK, lw=1.6)

    rng = np.random.default_rng(11)
    j0 = rng.uniform(-0.06, 0.06, size=len(pre_a))
    j1 = rng.uniform(-0.06, 0.06, size=len(post_a))
    for i in range(len(pre_a)):
        col_seg = TEAL_MID if post_a[i] >= pre_a[i] else ROSE
        ax.plot([0 + j0[i], 1 + j1[i]], [pre_a[i], post_a[i]], color=col_seg, lw=1.35, alpha=0.62, zorder=3)
    ax.scatter(0 + j0, pre_a, s=sz, color=ROSE, alpha=0.84, edgecolor=WHITE, lw=0.9, zorder=4)
    ax.scatter(1 + j1, post_a, s=sz, color=TEAL_DARK, alpha=0.88, edgecolor=WHITE, lw=0.9, zorder=4)

    # Label top-2 gainers & sole negative pair directly!
    gains = [x[3] for x in pairs]
    order_g = np.argsort(gains)
    top_idx = int(order_g[-1])
    top2_idx = int(order_g[-2])
    min_idx = int(order_g[0])
    ax.annotate(
        f"{pairs[top_idx][0]}\n(+{pairs[top_idx][3]:.1f}pp)",
        xy=(1 + j1[top_idx], post_a[top_idx]), xytext=(1.12, post_a[top_idx] + 6.5),
        fontsize=9.6, fontweight="bold", color=INK, ha="left", va="center",
        arrowprops=dict(arrowstyle="-", color=INK, lw=1.0), zorder=7,
    )
    ax.annotate(
        f"{pairs[top2_idx][0]} (+{pairs[top2_idx][3]:.1f}pp)",
        xy=(1 + j1[top2_idx], post_a[top2_idx]), xytext=(0.52, 91.5),
        fontsize=9.4, fontweight="bold", color=INK, ha="center", va="bottom",
        arrowprops=dict(arrowstyle="->", color=INK, lw=1.0), zorder=7,
    )
    ax.annotate(
        f"{pairs[min_idx][0]}\n({pairs[min_idx][3]:.1f}pp)",
        xy=(1 + j1[min_idx], post_a[min_idx]), xytext=(0.28, 41.0),
        fontsize=9.6, fontweight="bold", color=ROSE, ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=ROSE, lw=1.0), zorder=7,
    )

    pr = v5["paired_rehab"]
    ax.text(
        0.04, 0.98,
        f"13/14 Pairs (+12.6 pp, binom. p=0.0018)\nMed: {np.median(pre_a):.1f}→{np.median(post_a):.1f}% | URSA +{pr['rehab_gain']}/−{pr['regress_loss']}\n"
        + r"Paired McNemar $p=5.4\times 10^{-4}$",
        transform=ax.transAxes, fontsize=10.3, fontweight="bold", color=INK, ha="left", va="top",
    )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Pre-Evo\n(14 Pairs)", "Post-Evo\n(14 Pairs)"], fontsize=FS_TICK, fontweight="bold")
    ax.set_xlim(-0.56, 1.66); ax.set_ylim(28, 118)
    ax.set_yticks([30, 50, 70, 90, 110])
    ax.set_ylabel("Glorius Competing-FG Pass (%)", fontsize=FS_AXIS, fontweight="bold")
    ax.set_axisbelow(True)
    ax.grid(True, axis="both", color=LIGHT_SLATE, lw=0.75, ls="--", alpha=0.70)
    _clean_spines(ax)
    _panel_header(ax, "e", "Glorius Selectivity Evolution", x_off=-0.22, y_off=1.06)


def _draw_panel_f_8model_pareto(fig, rect, v5: dict):
    """Panel f: 8-Model Hallucination Iso-OR Filled-Contour Pareto + Exact OR Badges + Ablation Arrow."""
    ax = fig.add_axes(rect)
    wts = v5["weak_to_strong"]
    p0 = np.linspace(0.01, 0.99, 200)
    or_curves = {or_v: (or_v * p0) / (1.0 - p0 + or_v * p0) * 100.0 for or_v in (1.0, 2.0, 5.0, 15.0)}

    ax.fill_between(p0 * 100, or_curves[1.0], or_curves[2.0], color=LIGHT_SLATE, alpha=0.30, zorder=0)
    ax.fill_between(p0 * 100, or_curves[2.0], or_curves[5.0], color=TEAL_SOFT, alpha=0.36, zorder=0)
    ax.fill_between(p0 * 100, or_curves[5.0], or_curves[15.0], color=TEAL_SOFT, alpha=0.62, zorder=0)
    ax.fill_between(p0 * 100, or_curves[15.0], 100.0, color=TEAL_MID, alpha=0.22, zorder=0)
    for or_v, lx, dy in [(2.0, 74, -12.5), (5.0, 52, -9.5), (15.0, 11, -13.0)]:
        ax.plot(p0 * 100, or_curves[or_v], color=SLATE, lw=1.0, ls="--", alpha=0.65, zorder=1)
        yl = (or_v * (lx / 100.0)) / (1.0 - (lx / 100.0) + or_v * (lx / 100.0)) * 100.0
        ax.text(lx, yl + dy, f"OR={int(or_v)}", fontsize=10.2, color=INK, fontweight="bold", zorder=1)
    ax.plot([0, 100], [0, 100], color=SLATE, lw=1.2, ls=":", zorder=1)

    short_lbl = {
        "Qwen3-235B-A22B": "Qwen3-235B (45×)", "Qwen3.5-397B": "Qwen3.5 (3.2×)",
        "GLM-5.4": "GLM-5.4 (14×)", "MiniMax-M4": "MiniMax (2.8×)",
        "Doubao-Seed-2.0": "Doubao (4.7×)", "Qwen4-35B-A3B": "Qwen4-35B (32×)",
        "Pure RetroChimera+Retro*": "Pure RC (2.3×)", "Retro-E-Plan (w/o E-Critic)": "w/o Critic (4.1×)",
    }
    col_map = {
        "Qwen3-235B-A22B": TEAL_DARK, "Qwen3.5-397B": TEAL_MID, "GLM-5.4": INDIGO,
        "Doubao-Seed-2.0": TEAL_DARK, "Qwen4-35B-A3B": INDIGO, "MiniMax-M4": BRONZE,
        "Pure RetroChimera+Retro*": ROSE, "Retro-E-Plan (w/o E-Critic)": SLATE,
    }
    label_offs = {
        "Qwen3-235B-A22B": (9, -10), "Qwen3.5-397B": (7, -12),
        "GLM-5.4": (8, 8), "MiniMax-M4": (9, 0),
        "Doubao-Seed-2.0": (-9, 10), "Qwen4-35B-A3B": (-10, 9),
        "Pure RetroChimera+Retro*": (9, -8), "Retro-E-Plan (w/o E-Critic)": (-8, -13),
    }

    # Curved ablation arrow from w/o Critic -> Qwen3-235B E-Critic Frontier
    x0_ab = float(wts["Retro-E-Plan (w/o E-Critic)"]["unflagged_fail_pct"])
    y0_ab = float(wts["Retro-E-Plan (w/o E-Critic)"]["precision_hallucination_pct"])
    x1_ab = float(wts["Qwen3-235B-A22B"]["unflagged_fail_pct"])
    y1_ab = float(wts["Qwen3-235B-A22B"]["precision_hallucination_pct"])
    ax.annotate(
        "", xy=(x1_ab - 2.0, y1_ab - 3.5), xytext=(x0_ab + 1.5, y0_ab + 3.0),
        arrowprops=dict(arrowstyle="->", color=TEAL_DARK, lw=1.6, ls="-", connectionstyle="arc3,rad=-0.18"), zorder=4,
    )

    for mname, rec in wts.items():
        x = float(rec["unflagged_fail_pct"])
        y = float(rec["precision_hallucination_pct"])
        or_v = float(rec.get("odds_ratio") or 1.0)
        sz = 68 + 52 * np.log1p(min(or_v, 50.0))
        col = col_map.get(mname, TEAL_DARK)
        ax.scatter([x], [y], s=sz, color=col, alpha=0.92, edgecolor=WHITE, lw=1.2, zorder=5)
        dx, dy = label_offs.get(mname, (6, 4))
        ax.annotate(
            short_lbl.get(mname, mname), xy=(x, y), xytext=(dx, dy), textcoords="offset points",
            fontsize=10.2, fontweight="bold", color=(ROSE if mname == "Pure RetroChimera+Retro*" else INK),
            ha=("right" if dx < 0 else "left"), va="center", zorder=6,
        )

    ax.text(
        98, 4, "6-LLM MH OR = 8.77\n" + r"Fisher $p=6.9\times 10^{-6}$",
        fontsize=11.0, fontweight="bold", color=INK, ha="right", va="bottom",
    )
    ax.set_xlim(-6, 106); ax.set_ylim(0, 110)
    ax.set_xlabel("Unflagged Failure (%)", fontsize=FS_AXIS, fontweight="bold")
    ax.set_ylabel("Flagged Precision (%)", fontsize=FS_AXIS, fontweight="bold")
    ax.set_axisbelow(True)
    ax.grid(True, axis="both", color=LIGHT_SLATE, lw=0.70, ls="--", alpha=0.60)
    _clean_spines(ax)
    _panel_header(ax, "f", "Hallucination Pareto", x_off=-0.22, y_off=1.06)


def _draw_panel_g_supply_chain_box(fig, rect, raw: dict, v20: dict):
    """Panel g: 4-Topology Supply-Chain 100-Seed Boxplots (Top-1 vs Pure RC Top-4 vs Retro-E Top-4) + Power-Law Inset."""
    ax = fig.add_axes(rect)
    sc = raw["supply_chain_dist"]
    rc_sc = json.loads((DIAG / "fig4g_pure_rc_top4_shock_20261217.json").read_text(encoding="utf-8"))
    groups = [
        ("Top-200\nHubs", np.array(sc["deg200_boot_t1"]), np.array(rc_sc["deg200_rc_t4"]), np.array(rc_sc["deg200_re_t4"]), "+27.0pp\n(+1.1 vs RC)"),
        ("Top-100\nHubs", np.array(sc["deg100_boot_t1"]), np.array(rc_sc["deg100_rc_t4"]), np.array(sc["deg100_boot_t4"]), "+25.2pp\n(+1.0 vs RC)"),
        ("MC 200\nRand.", np.array(sc["mc200_seed_t1"]), np.array(rc_sc["mc200_rc_t4"]), np.array(sc["mc200_seed_t4"]), "+9.8pp\n(Parity RC)"),
        ("BTX 100\nArom.", np.array(sc["btx100_boot_t1"]), np.array(rc_sc["btx100_rc_t4"]), np.array(sc["btx100_boot_t4"]), "+5.6pp\n(+0.3 vs RC)"),
    ]
    rng = np.random.default_rng(19)
    pos_1, pos_rc, pos_4, d1, drc, d4 = [], [], [], [], [], []
    for i, (_, a1, arc, a4, _) in enumerate(groups):
        pos_1.append(i - 0.24); pos_rc.append(i); pos_4.append(i + 0.24)
        d1.append(a1); drc.append(arc); d4.append(a4)
        ax.scatter(rng.normal(i - 0.24, 0.028, size=len(a1)), a1, s=9, color=ROSE, alpha=0.24, edgecolors="none", zorder=2)
        ax.scatter(rng.normal(i, 0.028, size=len(arc)), arc, s=9, color=INDIGO, alpha=0.24, edgecolors="none", zorder=2)
        ax.scatter(rng.normal(i + 0.24, 0.028, size=len(a4)), a4, s=9, color=TEAL_DARK, alpha=0.24, edgecolors="none", zorder=2)

    bp1 = ax.boxplot(d1, positions=pos_1, widths=0.19, patch_artist=True, showfliers=False, zorder=4)
    bprc = ax.boxplot(drc, positions=pos_rc, widths=0.19, patch_artist=True, showfliers=False, zorder=4)
    bp4 = ax.boxplot(d4, positions=pos_4, widths=0.19, patch_artist=True, showfliers=False, zorder=4)
    _style_boxplot(bp1, [ROSE] * 4, [ROSE] * 4, median_color=WHITE, lw=1.3)
    _style_boxplot(bprc, [INDIGO] * 4, [INDIGO] * 4, median_color=WHITE, lw=1.3)
    _style_boxplot(bp4, [TEAL_DARK] * 4, [TEAL_DARK] * 4, median_color=WHITE, lw=1.3)

    for i, (_, a1, arc, a4, lbl_g) in enumerate(groups):
        ymax = max(float(np.percentile(a4, 98)), float(np.percentile(arc, 98)))
        ax.text(i + 0.08, ymax + 1.8, lbl_g, ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=INK)

    # Power-law hub degree CCDF inset cleanly in open upper-left sky!
    pl = v20["v14_net"]["power_law"]
    ccdf = pl.get("ccdf") or []
    if ccdf:
        ax_in = ax.inset_axes([0.08, 0.65, 0.34, 0.28])
        xs = np.array([float(p["k"]) for p in ccdf if p["k"] > 0 and p["p_ge_k"] > 0])
        ys = np.array([float(p["p_ge_k"]) for p in ccdf if p["k"] > 0 and p["p_ge_k"] > 0])
        ax_in.loglog(xs, ys, color=INDIGO, lw=1.7)
        ax_in.fill_between(xs, ys.min(), ys, color=INDIGO_SOFT, alpha=0.65)
        ax_in.text(0.95, 0.92, rf"Hub $\alpha={abs(pl['slope']):.2f}$", transform=ax_in.transAxes,
                   fontsize=9.0, fontweight="bold", color=INK, ha="right", va="top")
        ax_in.set_xlabel("Degree k", fontsize=7.6, fontweight="bold", labelpad=1)
        ax_in.set_ylabel("P(≥k)", fontsize=7.6, fontweight="bold", labelpad=1)
        ax_in.tick_params(labelsize=6.8, length=2.2, pad=1)
        ax_in.spines["top"].set_visible(False); ax_in.spines["right"].set_visible(False)
        ax_in.patch.set_alpha(0.95)

    ax.plot([], [], color=ROSE, lw=5.5, label="Retro-E Top-1")
    ax.plot([], [], color=INDIGO, lw=5.5, label="Pure RC Top-4")
    ax.plot([], [], color=TEAL_DARK, lw=5.5, label="Retro-E Top-4")
    ax.legend(loc="lower right", frameon=False, fontsize=9.2, handlelength=1.0, labelspacing=0.22)

    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels([g[0] for g in groups], fontsize=11.0, fontweight="bold")
    ax.set_xlim(-0.55, 3.55); ax.set_ylim(34, 114)
    ax.set_yticks([40, 55, 70, 85, 100])
    ax.set_ylabel("FDA Solvability (%)", fontsize=FS_AXIS, fontweight="bold")
    ax.set_axisbelow(True)
    ax.grid(True, axis="both", color=LIGHT_SLATE, lw=0.75, ls="--", alpha=0.70)
    _clean_spines(ax)
    _panel_header(ax, "g", "Supply-Chain Shock Dist.", x_off=-0.20, y_off=1.06)


def _draw_panel_h_subgroup_boxcloud(fig, rect, v20: dict):
    """Panel h: 4-Subgroup Paired Boxplots + Mean Diamonds + Subsampled Points + Sample Sizes."""
    ax = fig.add_axes(rect)
    drugs = v20["drugs"]
    p_all = [d for d in drugs if d["re_steps"] > 0 and d["rc_steps"] > 0]
    p_j = [d for d in p_all if d.get("atc") == "J"]
    p_l = [d for d in p_all if d.get("atc") == "L"]
    p_gw = [d for d in drugs if d.get("gw_re", 0) > 0 and d.get("gw_rc", 0) > 0]

    groups = [
        (f"ATC J\n(n={len(p_j)})", np.array([d["re_steps"] for d in p_j], float), np.array([d["rc_steps"] for d in p_j], float), "Δ−0.41\np=4e-5"),
        (f"ATC L\n(n={len(p_l)})", np.array([d["re_steps"] for d in p_l], float), np.array([d["rc_steps"] for d in p_l], float), "Δ−0.30\np=1e-3"),
        (f"FDA All\n(n={len(p_all)})", np.array([d["re_steps"] for d in p_all], float), np.array([d["rc_steps"] for d in p_all], float), "Δ−0.21\np=7e-20"),
        (f"Green\n(n={len(p_gw)})", np.array([d["gw_re"] for d in p_gw], float), np.array([d["gw_rc"] for d in p_gw], float), "Δ−0.11\np=2e-5"),
    ]

    rng = np.random.default_rng(31)
    pos_re, pos_rc, d_re, d_rc = [], [], [], []
    for i, (_, a_re, a_rc, note) in enumerate(groups):
        pos_re.append(i - 0.17); pos_rc.append(i + 0.17)
        d_re.append(a_re); d_rc.append(a_rc)
        lo_y = max(0.5, min(float(a_re.min()), float(a_rc.min())) - 0.5)
        hi_y = min(9.4, max(float(np.percentile(a_re, 95)), float(np.percentile(a_rc, 95))) + 0.5)
        yg = np.linspace(lo_y, hi_y, 120)
        k1 = gaussian_kde(a_re, bw_method=0.55)(yg); k1 = k1 / k1.max() * 0.24
        k2 = gaussian_kde(a_rc, bw_method=0.55)(yg); k2 = k2 / k2.max() * 0.24
        ax.fill_betweenx(yg, i - 0.17 - k1, i - 0.17, color=TEAL_SOFT, alpha=0.75, zorder=1)
        ax.fill_betweenx(yg, i + 0.17, i + 0.17 + k2, color=INDIGO_SOFT, alpha=0.80, zorder=1)
        # Subtle real drug points inside half-clouds
        s1 = a_re[rng.choice(len(a_re), size=min(40, len(a_re)), replace=False)]
        s2 = a_rc[rng.choice(len(a_rc), size=min(40, len(a_rc)), replace=False)]
        ax.scatter(rng.uniform(i - 0.36, i - 0.22, size=len(s1)), np.clip(s1, 0.8, 9.2), s=7, color=TEAL_MID, alpha=0.28, edgecolors="none", zorder=2)
        ax.scatter(rng.uniform(i + 0.22, i + 0.36, size=len(s2)), np.clip(s2, 0.8, 9.2), s=7, color=INDIGO, alpha=0.28, edgecolors="none", zorder=2)
        ax.text(i, 13.3, note, ha="center", va="top", fontsize=10.4, fontweight="bold", color=INK)

    bp1 = ax.boxplot(d_re, positions=pos_re, widths=0.25, patch_artist=True, showfliers=False, zorder=4)
    bp2 = ax.boxplot(d_rc, positions=pos_rc, widths=0.25, patch_artist=True, showfliers=False, zorder=4)
    _style_boxplot(bp1, [TEAL_DARK] * 4, [TEAL_DARK] * 4, median_color=WHITE, lw=1.4)
    _style_boxplot(bp2, [INDIGO] * 4, [INDIGO] * 4, median_color=WHITE, lw=1.4)

    # Mean diamonds inside each box (shows exact mean shift alongside integer medians!)
    for i, (_, a_re, a_rc, _) in enumerate(groups):
        ax.scatter([i - 0.17], [float(np.mean(a_re))], s=42, marker="D", color=WHITE, edgecolor=INK, lw=1.1, zorder=6)
        ax.scatter([i + 0.17], [float(np.mean(a_rc))], s=42, marker="D", color=WHITE, edgecolor=INK, lw=1.1, zorder=6)

    ax.plot([], [], color=TEAL_DARK, lw=6, label="Retro-E")
    ax.plot([], [], color=INDIGO, lw=6, label="Pure RC")
    ax.scatter([], [], s=38, marker="D", color=WHITE, edgecolor=INK, lw=1.1, label="Mean")
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 1.07), ncol=3, frameon=False, fontsize=10.6, handlelength=0.9, columnspacing=0.7)

    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups], fontsize=11.0, fontweight="bold")
    ax.set_xlim(-0.58, 3.58); ax.set_ylim(0.5, 14.3)
    ax.set_yticks([1, 3, 5, 7, 9])
    ax.set_ylabel("Synthesis Route Steps", fontsize=FS_AXIS, fontweight="bold")
    ax.set_axisbelow(True)
    ax.grid(True, axis="both", color=LIGHT_SLATE, lw=0.75, ls="--", alpha=0.70)
    _clean_spines(ax)
    _panel_header(ax, "h", "Subgroup Step Boxplots", x_off=-0.20, y_off=1.07)


def _draw_panel_i_efactor_manifold(fig, rect, ef_list: list[dict]):
    """Panel i: 2D BertzCT x E-Factor Filled-Contour + Subtle Real Scatter + Complexity-Bin Gains + Marginal Box."""
    x0, y0, w, h = rect
    gap = 0.008
    mw = w * 0.18
    mh = h * 0.17
    ax = fig.add_axes([x0, y0, w - mw - gap, h - mh - gap])
    ax_top = fig.add_axes([x0, y0 + h - mh, w - mw - gap, mh])
    ax_rt = fig.add_axes([x0 + w - mw, y0, mw, h - mh - gap])

    pts = [
        r for r in ef_list
        if r.get("bertz") is not None and r.get("re_ef") is not None and r.get("rc_ef") is not None
        and 50 <= r["bertz"] <= 1500 and 0.0 <= r["re_ef"] <= 1.5 and 0.0 <= r["rc_ef"] <= 1.5
    ]
    bx = np.array([float(r["bertz"]) for r in pts])
    re_ef = np.array([float(r["re_ef"]) for r in pts])
    rc_ef = np.array([float(r["rc_ef"]) for r in pts])

    # Subtle real scatter points beneath contours
    ax.scatter(bx, re_ef, s=7, color=TEAL_MID, alpha=0.14, edgecolors="none", zorder=0)

    gx = np.linspace(80, 1480, 65)
    gy = np.linspace(0.0, 1.35, 65)
    XX, YY = np.meshgrid(gx, gy)
    gpts = np.vstack([XX.ravel(), YY.ravel()])

    z_re = gaussian_kde(np.vstack([bx, re_ef]), bw_method=0.35)(gpts).reshape(XX.shape)
    z_rc = gaussian_kde(np.vstack([bx, rc_ef]), bw_method=0.35)(gpts).reshape(XX.shape)

    lv_re = np.linspace(z_re.max() * 0.15, z_re.max() * 0.92, 5)
    lv_rc = np.linspace(z_rc.max() * 0.22, z_rc.max() * 0.85, 4)

    ax.contourf(XX, YY, z_re, levels=lv_re, colors=[TEAL_SOFT, "#A9D2DE", "#6BB0C2", TEAL_MID, TEAL_DARK], alpha=0.58, zorder=1)
    ax.contour(XX, YY, z_re, levels=lv_re, colors=[TEAL_DARK], linewidths=1.35, zorder=2)
    ax.contour(XX, YY, z_rc, levels=lv_rc, colors=[INDIGO], linewidths=1.45, linestyles="--", zorder=3)

    ax.axhline(float(np.mean(re_ef)), color=TEAL_DARK, lw=1.6, zorder=4)
    ax.axhline(float(np.mean(rc_ef)), color=INDIGO, lw=1.5, ls="--", zorder=4)
    ax.axvline(800, color=SLATE, lw=0.9, ls=":", alpha=0.6, zorder=1)

    ax.text(
        1440, 1.31,
        f"Mean sEF: −7.3% (n=2,230)\nBertz<500: −8.7%\nBertz≥800: −6.6%",
        fontsize=10.2, fontweight="bold", color=INK, ha="right", va="top",
    )
    ax.set_xlim(80, 1480); ax.set_ylim(0.0, 1.35)
    ax.set_xticks([300, 700, 1100, 1450])
    ax.set_xlabel("Complexity (BertzCT)", fontsize=FS_AXIS, fontweight="bold")
    ax.set_ylabel("Stoich. E-Factor (sEF)", fontsize=FS_AXIS, fontweight="bold")
    ax.set_axisbelow(True)
    ax.grid(True, axis="both", color=LIGHT_SLATE, lw=0.70, ls="--", alpha=0.60)
    _clean_spines(ax)

    kb = gaussian_kde(bx, bw_method=0.3)(gx)
    ax_top.fill_between(gx, 0, kb, color=TEAL_SOFT, alpha=0.85)
    ax_top.plot(gx, kb, color=TEAL_DARK, lw=1.4)
    ax_top.set_xlim(80, 1480); ax_top.axis("off")

    bp_r = ax_rt.boxplot([re_ef, rc_ef], positions=[0.30, 0.74], widths=0.30, vert=True, patch_artist=True, showfliers=False)
    _style_boxplot(bp_r, [TEAL_MID, INDIGO], [TEAL_DARK, INDIGO], median_color=WHITE, lw=1.3)
    ax_rt.text(0.52, 1.32, f"Med\n{np.median(re_ef):.2f} vs\n{np.median(rc_ef):.2f}", fontsize=9.2, fontweight="bold", color=INK, ha="center", va="top")
    ax_rt.set_ylim(0.0, 1.35); ax_rt.set_xlim(0.02, 1.02); ax_rt.axis("off")

    _panel_header(ax_top, "i", "Stoich. E-Factor (sEF)", x_off=-0.22, y_off=1.22)



def _draw_panel_j_fda99_boundary(fig, rect):
    """Panel j: Closing the 2e- Clinical Physics Boundary on 99 Unsolved FDA Drugs (Raincloud + 2D KDE Manifold + Marginal Boxplots)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog("rdApp.*")

    ev_dir = ROOT / "outputs/eval/stage2i_v5_final_4domain_eval_20261217"
    sweep_dir = ROOT / "outputs/eval/fig5_local8b_and_stage2i_sweep_20261217"
    fda_s2h = [json.loads(l) for l in (ev_dir / "fda99_stage2h_v8_r72.jsonl").read_text().splitlines() if l.strip()]
    fda_s2i = [json.loads(l) for l in (sweep_dir / "fda99_stage2i_v5_r64.jsonl").read_text().splitlines() if l.strip()]
    val_h = 100.0 * sum(1 for x in fda_s2h if x["valid"]) / max(1, len(fda_s2h))
    val_i = 100.0 * sum(1 for x in fda_s2i if x["valid"]) / max(1, len(fda_s2i))
    ch_h = 100.0 * sum(1 for x in fda_s2h if x.get("preserves_chiral")) / max(1, len(fda_s2h))
    ch_i = 100.0 * sum(1 for x in fda_s2i if x.get("preserves_chiral")) / max(1, len(fda_s2i))
    rng = np.random.default_rng(20261217)

    x0, y0, w, h = rect
    # Left 32%: Valid Mass-Conservation Raincloud; Right 64%: 2D (MW x Mass Ratio) KDE Manifold + Right Marginal Boxplots
    ax_left = fig.add_axes([x0, y0, w * 0.305, h])
    ax_main = fig.add_axes([x0 + w * 0.375, y0, w * 0.515, h])
    ax_marg = fig.add_axes([x0 + w * 0.898, y0, w * 0.102, h], sharey=ax_main)

    # ---- Left: Conservation Raincloud (Valid Drugs) ----
    mr_s2h = np.array([float(x["mass_ratio"]) for x in fda_s2h if x["valid"] and 0.1 < x["mass_ratio"] < 2.2], dtype=float)
    mr_s2i = np.array([float(x["mass_ratio"]) for x in fda_s2i if x["valid"] and 0.1 < x["mass_ratio"] < 2.2], dtype=float)

    ax_left.axvspan(0.95, 1.25, color=TEAL_SOFT, alpha=0.55, zorder=0)
    ax_left.axvline(1.0, color=TEAL_DARK, ls="--", lw=1.5, zorder=2)
    ax_left.text(1.05, 2.04, "Stoich. ≥1.0", fontsize=9.4, fontweight="bold", color=TEAL_DARK, ha="left", va="top")

    xg = np.linspace(0.25, 1.85, 130)
    for pk, arr, col in [(0.0, mr_s2h, ROSE), (1.02, mr_s2i, TEAL_MID)]:
        bw = max(0.05, 1.06 * float(np.std(arr)) * (len(arr) ** (-0.2)))
        dens = np.mean(np.exp(-0.5 * ((xg[:, None] - arr[None, :]) / bw) ** 2), axis=1)
        dens = dens / max(1e-9, float(dens.max())) * 0.44
        ax_left.fill_between(xg, pk + 0.08, pk + 0.08 + dens, color=col, alpha=0.25, zorder=2)
        ax_left.plot(xg, pk + 0.08 + dens, color=col, lw=1.6, zorder=3)
        jit = rng.uniform(-0.22, -0.05, size=len(arr))
        ax_left.scatter(arr, pk + jit, s=15, c=col, alpha=0.45, edgecolors="none", zorder=3)
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        ax_left.add_patch(plt.Rectangle((q25, pk + 0.01), max(0.04, q75 - q25), 0.15,
                                        facecolor=col, edgecolor="none", alpha=0.90, zorder=5))
        ax_left.plot([med, med], [pk + 0.01, pk + 0.16], color=WHITE, lw=2.2, zorder=6)
        ax_left.text(q75 + 0.06, pk + (0.42 if pk < 0.5 else 0.30), f"med={med:.2f}", fontsize=9.4, fontweight="bold", color=INK)

    ax_left.set_yticks([0.08, 1.10])
    ax_left.set_yticklabels([r"$2\mathrm{e}^-$ Base" + f"\n{val_h:.1f}%", f"Co-Evol.\n{val_i:.1f}%\n(+{val_i - val_h:.0f}pp)"], fontsize=10.2, fontweight="bold")
    ax_left.set_xlim(0.25, 1.85)
    ax_left.set_ylim(-0.34, 2.12)
    ax_left.set_xlabel("Valid Mass Ratio", fontsize=FS_AXIS, fontweight="bold")
    ax_left.grid(True, axis="both", color=LIGHT_SLATE, lw=0.70, ls="--", alpha=0.60)
    _clean_spines(ax_left)

    # ---- Middle: 2D KDE Physical-Validity Manifold (Drug MW x Mass Ratio) ----
    ax_main.axhspan(0.95, 1.25, color=TEAL_SOFT, alpha=0.55, zorder=0)
    ax_main.axhline(1.0, color=TEAL_DARK, ls="--", lw=1.6, zorder=2)
    ax_main.axhspan(-0.08, 0.20, color=ROSE_SOFT, alpha=0.65, zorder=0)
    ax_main.axhline(0.20, color=ROSE, ls=":", lw=1.2, zorder=2)

    mws_all, y0_all, y2_all, rescued_cnt = [], [], [], 0
    for a, b in zip(fda_s2h, fda_s2i):
        m = Chem.MolFromSmiles(b["target"])
        mw = Descriptors.MolWt(m) if m is not None else 400.0
        mw_plot = min(1050.0, mw)
        v0 = float(a["mass_ratio"]) if (a["valid"] and 0.22 <= a["mass_ratio"] <= 1.85) else 0.06
        v2 = float(b["mass_ratio"]) if (b["valid"] and 0.22 <= b["mass_ratio"] <= 1.85) else 0.06
        if (not a["valid"]) and b["valid"] and (0.90 <= b["mass_ratio"] <= 1.10):
            rescued_cnt += 1
        mws_all.append(mw_plot); y0_all.append(v0); y2_all.append(v2)

    mws_arr, y0_arr, y2_arr = np.array(mws_all), np.array(y0_all), np.array(y2_all)
    xh = np.linspace(150, 1060, 65)
    yh = np.linspace(-0.05, 1.80, 65)
    XH, YH = np.meshgrid(xh, yh)
    ph = np.vstack([XH.ravel(), YH.ravel()])
    Zh0 = gaussian_kde(np.vstack([mws_arr, y0_arr + rng.normal(0, 0.02, len(y0_arr))]), bw_method=0.45)(ph).reshape(XH.shape)
    Zh2 = gaussian_kde(np.vstack([mws_arr, y2_arr + rng.normal(0, 0.02, len(y2_arr))]), bw_method=0.40)(ph).reshape(XH.shape)

    ax_main.contourf(XH, YH, Zh2, levels=np.linspace(Zh2.max() * 0.16, Zh2.max(), 5), colors=TEAL_SOFT, alpha=0.50, zorder=1)
    ax_main.contour(XH, YH, Zh2, levels=np.linspace(Zh2.max() * 0.20, Zh2.max() * 0.88, 4), colors=TEAL_DARK, linewidths=1.35, zorder=3)
    ax_main.contour(XH, YH, Zh0, levels=np.linspace(Zh0.max() * 0.22, Zh0.max() * 0.88, 4), colors=ROSE, linewidths=1.35, linestyles="--", zorder=3)

    jit_h = rng.uniform(-0.02, 0.02, size=len(y0_arr))
    ax_main.scatter(mws_arr, np.where(y0_arr < 0.15, y0_arr + jit_h, y0_arr), s=32, c=ROSE, alpha=0.50, edgecolor=WHITE, lw=0.5,
                    marker="o", label=r"$2\mathrm{e}^-$ Baseline (" + f"{val_h:.1f}% Valid)", zorder=4)
    ax_main.scatter(mws_arr, np.where(y2_arr < 0.15, y2_arr - jit_h, y2_arr), s=40, c=TEAL_DARK, alpha=0.85, edgecolor=WHITE, lw=0.6,
                    marker="D", label=f"Co-Evolved Retro-E ({val_i:.1f}% Valid)", zorder=5)

    ax_main.text(1055, 1.28, "Mass Balance [0.95, 1.25]", ha="right", va="bottom", fontsize=9.2, fontweight="bold", color=TEAL_DARK,
                 bbox=dict(boxstyle="round,pad=0.14", facecolor=WHITE, edgecolor=TEAL_SOFT, lw=0.9, alpha=0.94), zorder=6)
    ax_main.text(1055, 0.05, "Invalid SMILES", ha="right", va="center", fontsize=9.0, fontweight="bold", color=ROSE,
                 bbox=dict(boxstyle="round,pad=0.12", facecolor=WHITE, edgecolor=ROSE_SOFT, lw=0.8, alpha=0.94), zorder=6)
    ax_main.text(145, 1.72, f"{rescued_cnt} Invalid Drugs Rescued to [0.90, 1.10] Mass Band · Chiral {ch_h:.1f}%→{ch_i:.1f}%",
                 ha="left", va="top", fontsize=9.6, fontweight="bold", color=INK,
                 bbox=dict(boxstyle="round,pad=0.20", facecolor=WHITE, edgecolor=TEAL_MID, lw=1.0, alpha=0.95), zorder=7)

    ax_main.set_xlim(130, 1080)
    ax_main.set_ylim(-0.08, 1.84)
    ax_main.set_xlabel("Unsolved Clinical Drug Molecular Weight (Da)", fontsize=FS_AXIS, fontweight="bold")
    ax_main.set_ylabel("Mass Ratio", fontsize=FS_AXIS, fontweight="bold")
    ax_main.grid(True, axis="both", color=LIGHT_SLATE, lw=0.70, ls="--", alpha=0.60)
    ax_main.legend(loc="upper right", fontsize=9.0, frameon=True, facecolor=WHITE, edgecolor=LIGHT_SLATE)
    _clean_spines(ax_main)

    # ---- Right: Borderless All-99 Marginal Boxplots ----
    ax_marg.axhspan(0.95, 1.25, color=TEAL_SOFT, alpha=0.55, zorder=0)
    ax_marg.axhline(1.0, color=TEAL_DARK, ls="--", lw=1.4, zorder=1)
    ax_marg.axhspan(-0.08, 0.20, color=ROSE_SOFT, alpha=0.65, zorder=0)
    bp_m = ax_marg.boxplot([y0_all, y2_all], positions=[0.0, 1.0], widths=0.52, vert=True, patch_artist=True, showfliers=False)
    _style_boxplot(bp_m, [ROSE, TEAL_MID], [ROSE, TEAL_DARK], median_color=WHITE, lw=1.3)
    ax_marg.scatter(rng.uniform(-0.18, 0.18, len(y0_all)), y0_all, s=11, c=ROSE, alpha=0.35, edgecolors="none", zorder=2)
    ax_marg.scatter(1.0 + rng.uniform(-0.18, 0.18, len(y2_all)), y2_all, s=11, c=TEAL_MID, alpha=0.35, edgecolors="none", zorder=2)
    ax_marg.set_xlim(-0.58, 1.58)
    ax_marg.set_xticks([0.0, 1.0])
    ax_marg.set_xticklabels([r"$2\mathrm{e}^-$", "Co-Evol."], fontsize=9.6, fontweight="bold")
    ax_marg.tick_params(axis="y", labelleft=False)
    ax_marg.set_xlabel("All 99", fontsize=10.2, fontweight="bold")
    ax_marg.grid(True, axis="y", color=LIGHT_SLATE, lw=0.70, ls="--", alpha=0.60)
    _clean_spines(ax_marg)

    _panel_header(ax_left, "j", r"Resolving the $2\mathrm{e}^-$ Clinical Physics Boundary: 99 Unsolved FDA Drugs (Co-Evolved Retro-E vs $2\mathrm{e}^-$ Baseline)", x_off=-0.18, y_off=1.10)


def main():
    v5 = json.loads(V5_GRAND.read_text(encoding="utf-8"))
    v20 = json.loads(V20_CACHE.read_text(encoding="utf-8"))
    deep = json.loads(DEEP_AUDIT.read_text(encoding="utf-8"))
    ev = json.loads(EVIDENCE_AUDIT.read_text(encoding="utf-8"))
    raw = json.loads(RAW_DIST.read_text(encoding="utf-8"))
    ef_list = json.loads(EF_CACHE.read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(15.4, 18.2), dpi=300)

    def _r(x, y, w, h):
        return [x, 0.215 + y * 0.785, w, h * 0.785]

    rect_a = _r(0.062, 0.642, 0.334, 0.290)
    rect_b = _r(0.495, 0.680, 0.215, 0.245)
    rect_c = _r(0.778, 0.646, 0.206, 0.286)

    rect_d = _r(0.062, 0.354, 0.334, 0.200)
    rect_e = _r(0.460, 0.384, 0.212, 0.218)
    rect_f = _r(0.772, 0.350, 0.212, 0.214)

    rect_g = _r(0.062, 0.056, 0.252, 0.210)
    rect_h = _r(0.382, 0.056, 0.260, 0.222)
    rect_i = _r(0.712, 0.056, 0.272, 0.210)
    rect_j = [0.062, 0.042, 0.922, 0.162]

    _draw_panel_a_2d_causal_manifold(fig, rect_a, v20, ev)
    _draw_panel_b_7d_radar(fig, rect_b, deep)
    _draw_panel_c_3d_dist_box(fig, rect_c, raw)
    _draw_panel_d_spectator_fg_box(fig, rect_d, raw, ev)
    _draw_panel_e_glorius_paired_box(fig, rect_e, v5)
    _draw_panel_f_8model_pareto(fig, rect_f, v5)
    _draw_panel_g_supply_chain_box(fig, rect_g, raw, v20)
    _draw_panel_h_subgroup_boxcloud(fig, rect_h, v20)
    _draw_panel_i_efactor_manifold(fig, rect_i, ef_list)
    _draw_panel_j_fda99_boundary(fig, rect_j)

    out_v43 = ROOT / "outputs/diagnostics/nmi_fig4_v45_20261217"
    out_v43.mkdir(parents=True, exist_ok=True)
    pdf_path = out_v43 / "fig4_nmi_mechanistic_v45.pdf"
    png_path = out_v43 / "fig4_nmi_mechanistic_v45.png"
    art_png = ART_DIR / "fig4_nmi_mechanistic_v45_preview.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.14)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(art_png, format="png", dpi=220, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"[DONE] Saved:\n  PDF: {pdf_path}\n  PNG: {png_path}\n  ART: {art_png}")


if __name__ == "__main__":
    main()
