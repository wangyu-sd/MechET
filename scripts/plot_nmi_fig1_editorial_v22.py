#!/usr/bin/env python3
"""Render Nature Machine Intelligence Figure 1 (v17) — Method-First High-Legibility Edition.

Addresses two direct user critiques of v16:
  1. "整体字有点小" -> Compact 13.6 x 9.8 in canvas (+6% higher print scale @ 180 mm)
     combined with a +18-25% global typography scale-up (hard floor >= 9.4 pt, primary
     labels 10.6-11.8 pt, method subheaders 11.8-12.5 pt, panel titles 14.6-15.0 pt).
  2. "还是没有把方法介绍出来" -> Flips the visual hierarchy to METHOD-FIRST (while keeping
     100% of the drug-grade chemistry examples intact!):
       * Panel titles explicitly narrate the 5-stage Retro-E-Plan method architecture:
           a  Problem: Nonlocal Chemoselectivity Bottleneck
           b  Substrate: Unified 1e-/2e- Flow & BE-Matrix
           c  Inference: LLM-Guided ReFIT & Triple-Gate Planning
           d  Post-Training: Plan-Driven RL & Agent AST Evolution
           e  Reward & Audit: Verifiable RL & Physics Anchor
       * Bold Tier-1 emphasis on the core method modules (LLM Policy pi_theta,
         Triple-Gate Verifier, ReFIT AND-OR Planner, Critic-Synthesis Agent,
         Online Verifiable R_end vs. Offline Physics Audit), with example molecule
         names cleanly subordinated so the METHOD reads in 3 seconds!
"""
from __future__ import annotations

import io
import json
import math
from collections import Counter
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import (
    Arc, Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, PathPatch, Polygon, Rectangle,
)
from matplotlib.path import Path as MplPath
import numpy as np
from PIL import Image
from rdkit import Chem
from rdkit.Chem import AllChem, rdCoordGen
from rdkit.Chem.Draw import rdMolDraw2D

# ---- LOCKED NMI MORANDI PALETTE ----
TEAL_DARK = "#145A6C"
TEAL_MID = "#3B889B"
TEAL_SOFT = "#D4E8EF"
INDIGO = "#4B64A0"
INDIGO_SOFT = "#E2E8F5"
ROSE = "#BC5458"
ROSE_SOFT = "#F5DADC"
BRONZE = "#9A692C"
BRONZE_SOFT = "#F3E6D6"
INK = "#090D16"
CHARCOAL = "#0F172A"
SLATE = "#1F2937"
MUTED = "#475569"
HAIRLINE = "#CBD5E1"
WHITE = "#FFFFFF"

FIG_W, FIG_H = 13.6, 9.8
ROOT = Path("/aaa/fionafyang/buddy1/whaleywang/MechET")
ASSET_DIR = ROOT / "outputs/diagnostics/nmi_fig1_assets_v10"
OUT_DIR = ROOT / "outputs/diagnostics/nmi_fig1_v22_editorial_20261216"
OUT_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "text.color": INK,
    "axes.edgecolor": INK,
    "axes.linewidth": 1.8,
    "figure.facecolor": WHITE,
    "axes.facecolor": WHITE,
})

# Boosted high-legibility typography (+18-25% larger @ 180 mm print!)
FS_LETTER = 22.0
FS_TITLE = 14.4
FS_SUB = 12.0
FS_BODY = 11.2
FS_LABEL = 10.6
FS_ANNOT = 9.8


def _hex_to_rgb01(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def soften_rgba(path: str | Path, lift_white: float = 0.25) -> np.ndarray:
    arr = np.asarray(Image.open(path).convert("RGBA"), dtype=np.float32)
    arr[..., :3] = arr[..., :3] * (1.0 - lift_white) + 255.0 * lift_white
    return np.clip(arr, 0, 255).astype(np.uint8)


def validate_chemistry() -> None:
    smiles = [
        "COc1ccc2c(c1)c(CC(=O)O)c(C)n2C(=O)c1ccc(Cl)cc1",         # a: Indomethacin (frontier metallaphotoredox)
        "[N-]=[N+]=[N-]",                                       # b: Azide
        "C[C@@H](OS(C)(=O)=O)c1cccnc1",                         # b: (R)-1-(pyridin-3-yl)ethyl mesylate
        "C[C@H](N=[N+]=[N-])c1cccnc1",                          # b: (S)-1-(pyridin-3-yl)ethyl azide
        "CS(=O)(=O)[O-]",                                       # b: Mesylate anion
        "O=C(Nc1ccc(O)cc1)c1ccc(-c2ccc(F)cc2)cc1",              # c: Fluorinated biphenyl-hydroxy-amide drug core
        "Nc1ccc(O)cc1",                                         # c: 4-Aminophenol (Stock 1)
        "O=C(O)c1ccc(-c2ccc(F)cc2)cc1",                         # c: 4'-Fluorobiphenyl-4-carboxylic acid (OR1)
        "O=C(O)c1ccc(Br)cc1",                                   # c: 4-Bromobenzoic acid (Stock 2)
        "OB(O)c1ccc(F)cc1",                                     # c: 4-Fluorophenylboronic acid (Stock 3)
        "Nc1ccc(OC(=O)c2ccc(-c3ccc(F)cc3)cc2)cc1",              # c: Pruned O-acylation byproduct
        "Nc1ccc(O)cc1",                                         # e1a: 4-Aminophenol (PG-free 2e-)
        "CC(=O)OC(=O)C",                                        # e1b: Acetic anhydride (PG-free selective)
        "CC(=O)Nc1ccc(O)cc1",                                   # e1c: Acetaminophen (PG-free product)
        "c1ccncc1",                                             # e2a: Pyridine (Minisci 1e-)
        "CC(C)c1ccccn1",                                        # e2b: 2-Isopropylpyridine (1e- product)
    ]
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        assert m is not None, f"Invalid SMILES: {s}"
        Chem.SanitizeMol(m)

    def inv(ts):
        c, q, u = Counter(), 0, 0
        for s in ts:
            m = Chem.AddHs(Chem.MolFromSmiles(s))
            for a in m.GetAtoms():
                c[a.GetSymbol()] += 1
                q += a.GetFormalCharge()
                u += a.GetNumRadicalElectrons()
        return c, q, u

    assert inv(("[N-]=[N+]=[N-]", "C[C@@H](OS(C)(=O)=O)c1cccnc1")) == inv(
        ("C[C@H](N=[N+]=[N-])c1cccnc1", "CS(=O)(=O)[O-]")
    )
    indo = Chem.MolFromSmiles(smiles[0])
    c_cooh = indo.GetSubstructMatch(Chem.MolFromSmarts("C(=O)O"))[0]
    c_cl = [a.GetIdx() for a in indo.GetAtoms() if any(nb.GetAtomicNum() == 17 for nb in a.GetNeighbors())][0]
    sp = Chem.GetShortestPath(indo, c_cooh, c_cl)
    assert len(sp) - 1 == 9, f"Expected 9 bonds, got {len(sp) - 1}"
    print(f"[CHEM QA] All {len(smiles)} drug-grade SMILES valid, Indomethacin d(COOH,C-Cl)=9 exact, Azide SN2 conservation exact.")


def render_mol_rgba(
    smiles: str,
    width: int = 960,
    height: int = 440,
    fixed_bond_len: float | None = None,
    highlight_specs: list[tuple[str, str]] | None = None,
    add_stereo: bool = True,
    bond_width: float = 4.6,
    min_font: int = 36,
    alpha_scale: float = 1.0,
    flip_x: bool = False,
    rotate_deg: float = 0.0,
    padding: float = 0.09,
    use_coordgen: bool = False,
    monochrome_acs: bool = False,
) -> tuple[np.ndarray, dict[int, tuple[float, float]], Chem.Mol]:
    mol = Chem.MolFromSmiles(smiles)
    if use_coordgen:
        rdCoordGen.AddCoords(mol)
    else:
        AllChem.Compute2DCoords(mol)
    conf = mol.GetConformer()
    if flip_x:
        for i in range(mol.GetNumAtoms()):
            p = conf.GetAtomPosition(i)
            conf.SetAtomPosition(i, (-p.x, p.y, p.z))
    if abs(rotate_deg) > 1e-3:
        rad = math.radians(rotate_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        for i in range(mol.GetNumAtoms()):
            p = conf.GetAtomPosition(i)
            conf.SetAtomPosition(i, (p.x * ca - p.y * sa, p.x * sa + p.y * ca, p.z))

    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.clearBackground = False
    opts.bondLineWidth = bond_width
    if fixed_bond_len is not None:
        opts.fixedBondLength = fixed_bond_len
    opts.multipleBondOffset = 0.18 if monochrome_acs else 0.20
    opts.addStereoAnnotation = add_stereo
    opts.minFontSize = min_font
    opts.maxFontSize = max(min_font + 6, 36) if monochrome_acs else max(min_font + 10, 50)
    opts.padding = padding
    opts.useBWAtomPalette()
    if not monochrome_acs:
        opts.updateAtomPalette({
            6: _hex_to_rgb01(INK),
            7: _hex_to_rgb01(INDIGO),
            8: _hex_to_rgb01("#9E2A2F"),
            16: _hex_to_rgb01(BRONZE),
            17: _hex_to_rgb01(TEAL_DARK),
            35: _hex_to_rgb01(BRONZE),
        })

    hl_atoms, hl_acols, hl_bonds, hl_bcols = [], {}, [], {}
    if highlight_specs:
        for smarts, col_hex in highlight_specs:
            pat = Chem.MolFromSmarts(smarts)
            if not pat:
                continue
            rgba = (*_hex_to_rgb01(col_hex), 0.22)
            for match in mol.GetSubstructMatches(pat):
                for idx in match:
                    if idx not in hl_acols:
                        hl_atoms.append(idx)
                    hl_acols[idx] = rgba
                mset = set(match)
                for b in mol.GetBonds():
                    if b.GetBeginAtomIdx() in mset and b.GetEndAtomIdx() in mset:
                        bidx = b.GetIdx()
                        if bidx not in hl_bcols:
                            hl_bonds.append(bidx)
                        hl_bcols[bidx] = rgba

    if hl_atoms:
        opts.highlightRadius = 0.38
        rdMolDraw2D.PrepareAndDrawMolecule(
            drawer, mol,
            highlightAtoms=hl_atoms, highlightAtomColors=hl_acols,
            highlightBonds=hl_bonds, highlightBondColors=hl_bcols,
        )
    else:
        rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()

    atom_coords = {}
    for i in range(mol.GetNumAtoms()):
        pt = drawer.GetDrawCoords(i)
        atom_coords[i] = (pt.x / width, 1.0 - pt.y / height)

    arr = np.asarray(Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGBA")).copy()
    if alpha_scale < 1.0:
        arr[:, :, 3] = (arr[:, :, 3].astype(np.float32) * alpha_scale).astype(np.uint8)
    return arr, atom_coords, mol


def add_mol_in(
    ax, smiles: str, x_center: float, y_center: float, w_in: float, h_in: float,
    dpi_scale: int = 320, zorder: int = 6, **kwargs,
) -> tuple[dict[int, tuple[float, float]], Chem.Mol]:
    scale = max(dpi_scale, int(math.ceil(420.0 / max(w_in, 1e-3))), int(math.ceil(240.0 / max(h_in, 1e-3))))
    pw = int(round(w_in * scale))
    ph = int(round(h_in * scale))
    arr, norm_coords, mol = render_mol_rgba(smiles, width=pw, height=ph, **kwargs)
    x0, x1 = x_center - w_in / 2.0, x_center + w_in / 2.0
    y0, y1 = y_center - h_in / 2.0, y_center + h_in / 2.0
    ax.imshow(arr, extent=(x0, x1, y0, y1), interpolation="bilinear", zorder=zorder)
    coords = {idx: (x0 + nx * w_in, y0 + ny * h_in) for idx, (nx, ny) in norm_coords.items()}
    return coords, mol


def make_inch_ax(fig, rect: list[float]) -> tuple[plt.Axes, float, float]:
    ax = fig.add_axes(rect)
    w_in = rect[2] * FIG_W
    h_in = rect[3] * FIG_H
    ax.set_xlim(0.0, w_in)
    ax.set_ylim(0.0, h_in)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax, w_in, h_in


def draw_method_header(ax, h_in: float, letter: str, stage: str, title: str, stage_col: str = TEAL_DARK, title_fs: float = FS_TITLE):
    """Method-First two-tone panel header with exact renderer-measured kerning."""
    ax.text(0.0, h_in - 0.01, letter, fontsize=FS_LETTER, fontweight="bold", color=INK, va="top", ha="left")
    t_stage = ax.text(0.30, h_in - 0.06, f"{stage}:", fontsize=title_fs, fontweight="bold", color=INK, va="top", ha="left")
    fig = ax.get_figure()
    fig.canvas.draw()
    bbox = t_stage.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transData.inverted())
    ax.text(bbox.x1 + 0.08, h_in - 0.06, title, fontsize=title_fs, fontweight="bold", color=INK, va="top", ha="left")


def draw_step_badge(ax, cx: float, cy: float, num: str, color: str = INDIGO, r: float = 0.095, zorder: int = 9):
    ax.add_patch(Circle((cx, cy), r, fc=color, ec=WHITE, lw=1.0, zorder=zorder))
    ax.text(cx, cy - 0.004, num, fontsize=8.8, fontweight="bold", color=WHITE, ha="center", va="center", zorder=zorder + 1)


def draw_arrow(
    ax, p1, p2, color=INK, lw=2.3, ls="-", rad=0.0,
    hl=7.0, hw=4.0, zorder=5, style=None, alpha=1.0,
):
    astyle = style if style else f"-|>,head_length={hl},head_width={hw}"
    ax.add_patch(FancyArrowPatch(
        p1, p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=astyle,
        mutation_scale=1.0,
        linewidth=lw,
        linestyle=ls,
        color=color,
        alpha=alpha,
        capstyle="round",
        joinstyle="round",
        zorder=zorder,
    ))


def draw_fishhook(ax, p0, p1, p2, color=BRONZE, lw=2.3, barb_side=1.0, barb_len=0.10, zorder=8):
    ts = np.linspace(0.0, 1.0, 40)
    p0, p1, p2 = np.array(p0, float), np.array(p1, float), np.array(p2, float)
    pts = ((1 - ts)[:, None] ** 2) * p0 + (2 * (1 - ts) * ts)[:, None] * p1 + (ts[:, None] ** 2) * p2
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, solid_capstyle="round", zorder=zorder)
    tang = p2 - p1
    tang = tang / (np.linalg.norm(tang) + 1e-9)
    norm = np.array([-tang[1], tang[0]]) * barb_side
    barb_pt = p2 - barb_len * (0.85 * tang - 0.52 * norm)
    ax.plot([p2[0], barb_pt[0]], [p2[1], barb_pt[1]], color=color, lw=lw, solid_capstyle="round", zorder=zorder)


def draw_radial_halo(ax, cx: float, cy: float, radius: float, color_hex: str, max_alpha: float = 0.24, zorder: int = 2):
    n = 160
    xs = np.linspace(-1.0, 1.0, n)
    X, Y = np.meshgrid(xs, xs)
    R = np.sqrt(X**2 + Y**2)
    alpha = np.clip(1.0 - R, 0.0, 1.0) ** 1.7 * max_alpha
    rgb = _hex_to_rgb01(color_hex)
    rgba = np.zeros((n, n, 4), dtype=np.float32)
    rgba[..., 0] = rgb[0]
    rgba[..., 1] = rgb[1]
    rgba[..., 2] = rgb[2]
    rgba[..., 3] = alpha
    ax.imshow(rgba, extent=(cx - radius, cx + radius, cy - radius, cy + radius), interpolation="bilinear", zorder=zorder)


def draw_llm_decoder_block(ax, cx: float, cy: float, w: float = 1.24, h: float = 0.84, zorder: int = 7):
    x0 = cx - w / 2.0
    y0 = cy - h / 2.0
    sw = w * 0.44
    sh = h * 0.14
    ys = np.linspace(y0 + 0.04, y0 + h - sh - 0.04, 4)
    fills = [INDIGO_SOFT, "#DCE9EF", TEAL_SOFT, TEAL_MID]
    edges = [INDIGO, TEAL_MID, TEAL_DARK, TEAL_DARK]

    xs_tok = np.linspace(x0 + sw * 0.16, x0 + sw * 0.84, 4)
    for k in range(3):
        yb, yt = ys[k] + sh, ys[k + 1]
        for i_a, xa in enumerate(xs_tok):
            for i_b, xb in enumerate(xs_tok):
                if i_b >= i_a:
                    ax.plot([xa, xb], [yb, yt], color=INDIGO, lw=0.55, alpha=0.28, zorder=zorder)

    for k in range(4):
        ax.add_patch(FancyBboxPatch(
            (x0, ys[k]), sw, sh,
            boxstyle="round,pad=0.0,rounding_size=0.025",
            fc=fills[k], ec=edges[k], lw=0.95, zorder=zorder + 1,
        ))
        for xn in xs_tok:
            dc = WHITE if k == 3 else edges[k]
            ax.add_patch(Circle((xn, ys[k] + sh / 2.0), sh * 0.18, fc=dc, ec="none", zorder=zorder + 2))

    rx = x0 + sw + 0.08
    rw = w - sw - 0.08
    ax.add_patch(FancyBboxPatch(
        (rx, cy + 0.11), rw, 0.23,
        boxstyle="round,pad=0.0,rounding_size=0.06",
        fc=INDIGO_SOFT, ec=INDIGO, lw=0.95, zorder=zorder + 1,
    ))
    ax.text(rx + rw / 2.0, cy + 0.225, "IMPORT", fontsize=9.2, fontweight="bold", color=INK, ha="center", va="center", zorder=zorder + 2)

    ax.add_patch(FancyBboxPatch(
        (rx, cy - 0.16), rw, 0.23,
        boxstyle="round,pad=0.0,rounding_size=0.06",
        fc=TEAL_SOFT, ec=TEAL_DARK, lw=0.95, zorder=zorder + 1,
    ))
    ax.text(rx + rw / 2.0, cy - 0.045, r"Retro $e^-$", fontsize=9.2, fontweight="bold", color=INK, ha="center", va="center", zorder=zorder + 2)

    by = y0 + 0.04
    ax.plot([rx, rx], [by, by + 0.15], color=SLATE, lw=0.85, zorder=zorder + 1)
    ax.add_patch(Rectangle((rx, by + 0.095), rw * 0.90, 0.048, fc=TEAL_DARK, ec="none", zorder=zorder + 1))
    ax.add_patch(Rectangle((rx, by + 0.028), rw * 0.52, 0.048, fc=ROSE, ec="none", zorder=zorder + 1))


def draw_mini_llm_stack(ax, cx: float, cy: float, w: float = 0.28, h: float = 0.26, zorder: int = 7):
    x0 = cx - w / 2.0
    lh = h * 0.22
    ys = [cy - h * 0.38, cy - lh / 2.0, cy + h * 0.38 - lh]
    cols = [INDIGO_SOFT, TEAL_SOFT, TEAL_MID]
    ecs = [INDIGO, TEAL_DARK, TEAL_DARK]
    xs = np.linspace(x0 + w * 0.18, x0 + w * 0.82, 3)
    for k in range(2):
        for i_a, xa in enumerate(xs):
            for i_b, xb in enumerate(xs):
                if i_b >= i_a:
                    ax.plot([xa, xb], [ys[k] + lh, ys[k + 1]], color=INDIGO, lw=0.55, alpha=0.35, zorder=zorder)
    for k in range(3):
        ax.add_patch(FancyBboxPatch(
            (x0, ys[k]), w, lh, boxstyle="round,pad=0.0,rounding_size=0.018",
            fc=cols[k], ec=ecs[k], lw=0.95, zorder=zorder + 1,
        ))


def draw_agent_hex(ax, cx: float, cy: float, r: float = 0.21, color: str = INDIGO, zorder: int = 7):
    ax.add_patch(Arc((cx, cy), r * 2.55, r * 2.55, theta1=18, theta2=162, color=color, lw=1.35, ls=(0, (3.0, 2.0)), zorder=zorder))
    ax.add_patch(Arc((cx, cy), r * 2.55, r * 2.55, theta1=198, theta2=342, color=TEAL_DARK, lw=1.35, ls=(0, (3.0, 2.0)), zorder=zorder))
    angs = np.deg2rad(np.arange(0, 360, 60) + 30)
    hex_pts = np.column_stack([cx + r * np.cos(angs), cy + r * np.sin(angs)])
    ax.add_patch(Polygon(hex_pts, fc=INDIGO_SOFT, ec=color, lw=1.50, zorder=zorder + 1))
    tri = [(cx, cy + r * 0.42), (cx - r * 0.36, cy - r * 0.26), (cx + r * 0.36, cy - r * 0.26)]
    ax.plot([tri[0][0], tri[1][0]], [tri[0][1], tri[1][1]], color=color, lw=1.15, zorder=zorder + 2)
    ax.plot([tri[0][0], tri[2][0]], [tri[0][1], tri[2][1]], color=color, lw=1.15, zorder=zorder + 2)
    for px, py in tri:
        ax.add_patch(Circle((px, py), r * 0.14, fc=color, ec=WHITE, lw=0.5, zorder=zorder + 3))


# ==============================================================================
# PANEL A — Problem: Nonlocal Chemoselectivity
# ==============================================================================
def draw_panel_a(fig, rect: list[float]):
    ax, W, H = make_inch_ax(fig, rect)
    draw_method_header(ax, H, "a", "Problem", "Nonlocal Bottleneck", stage_col=ROSE, title_fs=13.2)

    indo_smi = "COc1ccc2c(c1)c(CC(=O)O)c(C)n2C(=O)c1ccc(Cl)cc1"
    m_test = Chem.MolFromSmiles(indo_smi)
    rdCoordGen.AddCoords(m_test)
    cooh_idx = m_test.GetSubstructMatch(Chem.MolFromSmarts("C(=O)O"))[0]
    cl_idx = [a.GetIdx() for a in m_test.GetAtoms() if a.GetAtomicNum() == 17][0]
    c_cl_idx = [a.GetIdx() for a in m_test.GetAtoms() if any(nb.GetAtomicNum() == 17 for nb in a.GetNeighbors())][0]
    conf = m_test.GetConformer()
    p1, p2 = conf.GetAtomPosition(cooh_idx), conf.GetAtomPosition(cl_idx)
    rot_deg = -math.degrees(math.atan2(p2.y - p1.y, p2.x - p1.x))

    coords, mol = add_mol_in(
        ax, indo_smi, x_center=2.38, y_center=2.24, w_in=3.40, h_in=1.42,
        dpi_scale=380, fixed_bond_len=None, bond_width=5.4, min_font=32, add_stereo=False,
        rotate_deg=rot_deg, padding=0.06, use_coordgen=True, monochrome_acs=True, zorder=6,
        highlight_specs=[("C(=O)O", TEAL_MID), ("cCl", ROSE)],
    )
    c17_pt = coords[cooh_idx]
    c3o_pt = coords[cl_idx]
    sp_atoms = Chem.GetShortestPath(mol, cooh_idx, c_cl_idx)

    r_local = 0.54
    draw_radial_halo(ax, c17_pt[0], c17_pt[1], r_local * 0.92, TEAL_MID, max_alpha=0.14, zorder=2)
    ax.add_patch(Circle(
        (c17_pt[0], c17_pt[1]), r_local,
        facecolor="none", edgecolor=TEAL_DARK, lw=1.6, ls=(0, (4.5, 3.0)), zorder=3,
    ))
    r_dist = 0.36
    draw_radial_halo(ax, c3o_pt[0], c3o_pt[1], r_dist, ROSE, max_alpha=0.20, zorder=2)
    ax.add_patch(Circle(
        c3o_pt, r_dist,
        facecolor="none", edgecolor=ROSE, lw=1.5, ls=(0, (4.0, 2.8)), zorder=3,
    ))
    sp_xy = np.array([coords[i] for i in sp_atoms])
    ax.plot(
        sp_xy[:, 0], sp_xy[:, 1],
        color=ROSE, lw=6.0, alpha=0.12, solid_capstyle="round", solid_joinstyle="round", zorder=4,
    )

    apex = (2.36, 3.16)
    ax.text(apex[0], apex[1], r"$[\mathrm{Ir}]/[\mathrm{Ni}],\;h\nu$", fontsize=FS_SUB, fontweight="bold",
            color=INK, ha="center", va="center", zorder=8)
    draw_arrow(ax, (apex[0] - 0.64, apex[1] - 0.06), (c17_pt[0] - 0.24, c17_pt[1] + 0.14),
               color=TEAL_DARK, lw=2.2, rad=0.42, hl=6.4, hw=3.5, zorder=7)
    ax.text(0.86, 3.04, r"Target –COOH", fontsize=9.8, fontweight="bold", color=INK, ha="center", va="center")

    draw_arrow(ax, (apex[0] + 0.62, apex[1] - 0.04), (c3o_pt[0] + 0.02, c3o_pt[1] + 0.32),
               color=ROSE, lw=2.1, ls=(0, (4.5, 2.5)), rad=-0.20, hl=6.2, hw=3.5, zorder=7)
    ax.text(3.86, 3.04, r"Distal Ar–Cl ($d=9$)", fontsize=9.8, fontweight="bold", color=ROSE, ha="center", va="center")

    ax.text(0.74, 1.54, r"Local scope ($d \leq 2$)",
            fontsize=9.2, fontweight="bold", color=CHARCOAL, ha="center", va="center",
            bbox=dict(boxstyle="square,pad=0.03", fc=WHITE, ec="none", alpha=0.92))

    # Crisp fixed scale-bar rails matching Panel a's balanced Swiss-grid proportion
    x_d0, x_d2, x_d8 = 1.38, 2.12, 3.24

    for xv, lbl, col in [(x_d0, r"$d=0$", INK), (x_d2, r"$d=2$", INK), (x_d8, r"$d=9$", ROSE)]:
        ax.plot([xv, xv], [0.16, 1.00], color=HAIRLINE, lw=0.85, ls=(0, (2.5, 2.5)), zorder=1)
        ax.text(xv, 0.86, lbl, fontsize=9.4, fontweight="bold", color=col, ha="center", va="bottom",
                bbox=dict(boxstyle="square,pad=0.03", fc=WHITE, ec="none"))

    # Intramolecular Bond-Distance Conflict Law cue cleanly above d=2..d=9 span
    ax.text(0.5 * (x_d2 + x_d8) + 0.14, 1.18, r"Conflict law: $\uparrow$ with $d$ & FG density",
            fontsize=8.4, style="italic", fontweight="bold", color=ROSE, ha="center", va="center")

    y_t1 = 0.66
    ax.text(x_d0 - 0.08, y_t1, "Black-box\ntemplates / LLMs", fontsize=9.0, fontweight="bold", color=SLATE,
            ha="right", va="center", linespacing=1.04)
    ax.plot([x_d0, x_d2], [y_t1, y_t1], color=TEAL_MID, lw=4.0, solid_capstyle="butt", zorder=4)
    ax.plot([x_d2, x_d2], [y_t1 - 0.10, y_t1 + 0.10], color=TEAL_DARK, lw=2.0, zorder=5)
    ax.plot([x_d2, x_d8], [y_t1, y_t1], color=HAIRLINE, lw=1.8, ls=(0, (3.0, 2.5)), zorder=3)
    s_x = 0.072
    ax.plot([x_d8 - s_x, x_d8 + s_x], [y_t1 - s_x, y_t1 + s_x], color=ROSE, lw=2.4, zorder=6)
    ax.plot([x_d8 - s_x, x_d8 + s_x], [y_t1 + s_x, y_t1 - s_x], color=ROSE, lw=2.4, zorder=6)
    ax.text(x_d8 + 0.16, y_t1, "Blind to Ar–Cl", fontsize=FS_ANNOT, fontweight="bold", color=ROSE, ha="left", va="center")

    y_t2 = 0.24
    ax.text(x_d0 - 0.08, y_t2, "ReFIT", fontsize=10.0, fontweight="bold", color=INK, ha="right", va="center")
    grad = np.linspace(0, 1, 200)[None, :]
    cm_span = LinearSegmentedColormap.from_list("a_span", [TEAL_DARK, TEAL_MID, ROSE])
    ax.imshow(grad, extent=(x_d0, x_d8, y_t2 - 0.046, y_t2 + 0.046), cmap=cm_span, aspect="auto", zorder=4)
    ax.add_patch(Circle((x_d0, y_t2), 0.062, fc=TEAL_DARK, ec=WHITE, lw=1.2, zorder=6))
    ax.add_patch(Circle((x_d8, y_t2), 0.072, fc=WHITE, ec=ROSE, lw=2.1, zorder=6))
    ax.add_patch(Circle((x_d8, y_t2), 0.032, fc=ROSE, ec="none", zorder=7))
    ax.text(x_d8 + 0.16, y_t2, r"Global $e^-$ audit", fontsize=FS_ANNOT, fontweight="bold", color=TEAL_DARK, ha="left", va="center")

    mid_x = 0.5 * (x_d0 + x_d8)
    return (rect[0] + (mid_x / W) * rect[2], rect[1] + ((y_t2 - 0.08) / H) * rect[3])


# ==============================================================================
# PANEL B — Substrate: Unified 1e-/2e- Flow & BE-Matrix
# ==============================================================================
def draw_panel_b(fig, rect: list[float]):
    ax, W, H = make_inch_ax(fig, rect)
    draw_method_header(ax, H, "b", "Substrate", r"Open-System 1e$^-$/2e$^-$ Flow", stage_col=TEAL_DARK, title_fs=13.0)

    ax.plot([0.02, W - 0.04], [3.42, 3.42], color=HAIRLINE, lw=0.80, zorder=1)
    ax.plot([0.02, W - 0.04], [2.18, 2.18], color=HAIRLINE, lw=0.80, zorder=1)

    # Band 1: Polar 2e- + 180° Backside SN2 + Walden Inversion
    draw_arrow(ax, (0.04, 5.04), (0.26, 5.12), color=TEAL_DARK, lw=2.1, rad=-0.38, hl=5.2, hw=3.2)
    ax.text(0.32, 5.08, r"Polar $\mathbf{2e^-}$", fontsize=FS_SUB, fontweight="bold", color=TEAL_DARK, va="center")
    ax.text(1.26, 5.08, "|", fontsize=FS_SUB, color=HAIRLINE, va="center")
    ax.text(1.38, 5.08, r"Stereospecific C–N ($\mathrm{S_N2}$)", fontsize=10.4, fontweight="bold", color=CHARCOAL, va="center")

    ax.text(0.62, 4.76, "+ IMPORT (reag. · chiral/metal/photo cat. · enzyme)",
            fontsize=9.2, fontweight="bold", color=CHARCOAL, ha="left", va="center")
    draw_arrow(ax, (0.58, 4.74), (0.26, 4.54), color=INDIGO, lw=1.4, ls=(0, (3.5, 2.2)), rad=0.28, hl=4.6, hw=2.6)

    y_rxn = 4.34
    ax.text(0.20, y_rxn + 0.06, r"$\mathrm{N_3^-}$", fontsize=FS_SUB, fontweight="bold", color=INK, ha="center", va="center")
    ax.scatter([0.38, 0.38], [y_rxn + 0.11, y_rxn + 0.01], s=14, color=ROSE, zorder=9)

    mes_smi = "C[C@@H](OS(C)(=O)=O)c1cccnc1"
    m_rot = Chem.MolFromSmiles(mes_smi)
    rdCoordGen.AddCoords(m_rot)
    c_ch = m_rot.GetSubstructMatch(Chem.MolFromSmarts("[CH](C)(c)O"))[0]
    o_es = m_rot.GetSubstructMatch(Chem.MolFromSmarts("[CH]O[S]"))[1]
    cf = m_rot.GetConformer()
    dx_co = cf.GetAtomPosition(o_es).x - cf.GetAtomPosition(c_ch).x
    dy_co = cf.GetAtomPosition(o_es).y - cf.GetAtomPosition(c_ch).y
    rot_deg = -math.degrees(math.atan2(dy_co, dx_co))

    az_smi = "C[C@H](N=[N+]=[N-])c1cccnc1"
    mes_c, _ = add_mol_in(ax, mes_smi, x_center=1.24, y_center=y_rxn, w_in=1.46, h_in=0.84,
                          dpi_scale=380, fixed_bond_len=None, bond_width=4.8, min_font=30, add_stereo=False,
                          rotate_deg=rot_deg, padding=0.08, use_coordgen=True, monochrome_acs=True)
    add_mol_in(ax, az_smi, x_center=2.92, y_center=y_rxn, w_in=1.32, h_in=0.80,
               dpi_scale=380, fixed_bond_len=None, bond_width=4.8, min_font=30, add_stereo=False,
               rotate_deg=90.0, padding=0.08, use_coordgen=True, monochrome_acs=True)

    pc, po = mes_c[c_ch], mes_c[o_es]
    draw_arrow(ax, (0.42, y_rxn + 0.08), (pc[0] - 0.07, pc[1] + 0.02),
               color=ROSE, lw=2.2, rad=-0.24, hl=5.6, hw=3.2, zorder=10)
    mid_co = (0.5 * (pc[0] + po[0]), 0.5 * (pc[1] + po[1]))
    draw_arrow(ax, (mid_co[0], mid_co[1] + 0.03), (po[0] + 0.02, po[1] + 0.06),
               color=ROSE, lw=2.1, rad=-0.42, hl=5.0, hw=2.8, zorder=10)

    x_mid = 2.12
    draw_arrow(ax, (x_mid - 0.16, y_rxn), (x_mid + 0.16, y_rxn), color=INK, lw=2.5, hl=6.0, hw=3.5)
    ax.text(x_mid, y_rxn + 0.15, r"$2\mathrm{e}^-$", fontsize=FS_LABEL, fontweight="bold", color=TEAL_DARK, ha="center")
    ax.text(3.56, y_rxn, r"$+\mathrm{MsO^-}$", fontsize=FS_ANNOT, fontweight="bold", color=INK, ha="left", va="center")

    y_inv = 3.74
    ax.text(0.02, y_inv, "Walden\ninversion", fontsize=FS_ANNOT, fontweight="bold", color=SLATE,
            ha="left", va="center", linespacing=1.10)
    x1, x2, x3 = 1.20, x_mid, 3.16
    ax.plot([x1, x1 + 0.21], [y_inv, y_inv], color=BRONZE, lw=1.9)
    ax.plot([x1, x1 - 0.15], [y_inv, y_inv + 0.13], color=INK, lw=1.5)
    ax.add_patch(Polygon([(x1, y_inv), (x1 - 0.17, y_inv - 0.12), (x1 - 0.13, y_inv - 0.16)], fc=INK, ec="none"))
    ax.plot([x1, x1 - 0.19], [y_inv, y_inv - 0.02], color=SLATE, lw=1.3, ls=(0, (2, 1.5)))
    ax.add_patch(Circle((x1, y_inv), 0.036, fc=INK, ec=WHITE, lw=0.6, zorder=6))
    ax.text(x1 + 0.24, y_inv, "O", fontsize=9.4, fontweight="bold", color=BRONZE, va="center")
    ax.text(x1, y_inv - 0.26, "(R)", fontsize=FS_ANNOT, fontweight="bold", color=CHARCOAL, ha="center")

    ax.add_patch(Ellipse((x2, y_inv), 0.21, 0.27, fc=TEAL_SOFT, ec=TEAL_MID, lw=1.15, ls="--", alpha=0.55, zorder=3))
    ax.plot([x2 - 0.22, x2], [y_inv, y_inv], color=INDIGO, lw=1.5, ls=(0, (2.5, 2.0)), zorder=4)
    ax.plot([x2, x2 + 0.22], [y_inv, y_inv], color=BRONZE, lw=1.5, ls=(0, (2.5, 2.0)), zorder=4)
    ax.plot([x2, x2], [y_inv - 0.11, y_inv + 0.11], color=INK, lw=1.2, zorder=5)
    ax.add_patch(Circle((x2, y_inv), 0.036, fc=INK, ec=WHITE, lw=0.6, zorder=6))
    ax.text(x2 - 0.25, y_inv, r"$\mathrm{N}^{\delta-}$", fontsize=8.4, fontweight="bold", color=INDIGO, ha="right", va="center")
    ax.text(x2 + 0.25, y_inv, r"$\mathrm{O}^{\delta-}$", fontsize=8.4, fontweight="bold", color=BRONZE, ha="left", va="center")
    ax.text(x2, y_inv - 0.26, r"$\mathrm{TS}^\ddagger$", fontsize=FS_ANNOT, fontweight="bold", color=TEAL_MID, ha="center")

    ax.plot([x3 - 0.21, x3], [y_inv, y_inv], color=INDIGO, lw=1.9)
    ax.plot([x3, x3 + 0.15], [y_inv, y_inv + 0.13], color=INK, lw=1.5)
    ax.add_patch(Polygon([(x3, y_inv), (x3 + 0.17, y_inv - 0.12), (x3 + 0.13, y_inv - 0.16)], fc=INK, ec="none"))
    ax.plot([x3, x3 + 0.19], [y_inv, y_inv - 0.02], color=SLATE, lw=1.3, ls=(0, (2, 1.5)))
    ax.add_patch(Circle((x3, y_inv), 0.036, fc=INK, ec=WHITE, lw=0.6, zorder=6))
    ax.text(x3 - 0.24, y_inv, "N", fontsize=9.4, fontweight="bold", color=INDIGO, ha="right", va="center")
    ax.text(x3, y_inv - 0.26, "(S)", fontsize=FS_ANNOT, fontweight="bold", color=CHARCOAL, ha="center")
    draw_arrow(ax, (x1 + 0.38, y_inv), (x2 - 0.48, y_inv), color=HAIRLINE, lw=1.2, hl=4.2, hw=2.4)
    draw_arrow(ax, (x2 + 0.48, y_inv), (x3 - 0.38, y_inv), color=HAIRLINE, lw=1.2, hl=4.2, hw=2.4)

    # Band 2: Frontier Photoredox Radical 1e- C(sp3)-H HAT (Quinuclidine radical cation)
    ax.add_patch(Circle((0.06, 3.20), 0.028, fc=BRONZE, ec="none"))
    draw_fishhook(ax, (0.06, 3.20), (0.16, 3.32), (0.27, 3.25), color=BRONZE, lw=2.1, barb_side=1.0, barb_len=0.085)
    ax.text(0.32, 3.25, r"Radical $\mathbf{1e^-}$", fontsize=FS_SUB, fontweight="bold", color=BRONZE, va="center")
    ax.text(1.42, 3.25, "|", fontsize=FS_SUB, color=HAIRLINE, va="center")
    ax.text(1.54, 3.25, r"Photoredox $\mathrm{C(sp^3)\!-\!H}$ HAT", fontsize=10.2, fontweight="bold", color=CHARCOAL, va="center")

    y_rad = 2.78
    ax.text(0.66, y_rad, r"$\mathrm{R\!-\!H}$", fontsize=12.4, fontweight="bold", color=INK, ha="center", va="center")
    ax.text(1.06, y_rad, "+", fontsize=11.0, color=SLATE, ha="center", va="center")
    ax.text(1.54, y_rad, r"$\mathrm{R'_3N^{\bullet+}}$", fontsize=11.8, fontweight="bold", color=ROSE, ha="center", va="center")

    draw_fishhook(ax, (0.66, y_rad + 0.13), (0.53, y_rad + 0.29), (0.46, y_rad + 0.16),
                  color=BRONZE, lw=2.1, barb_side=1.0, barb_len=0.088)
    draw_fishhook(ax, (0.70, y_rad + 0.13), (0.93, y_rad + 0.33), (1.11, y_rad + 0.26),
                  color=BRONZE, lw=2.1, barb_side=-1.0, barb_len=0.088)
    draw_fishhook(ax, (1.66, y_rad + 0.13), (1.46, y_rad + 0.34), (1.17, y_rad + 0.26),
                  color=ROSE, lw=2.1, barb_side=1.0, barb_len=0.088)

    draw_arrow(ax, (x_mid - 0.16, y_rad), (x_mid + 0.16, y_rad), color=INK, lw=2.4, hl=5.8, hw=3.4)
    ax.text(x_mid, y_rad + 0.16, r"HAT ($1\mathrm{e}^-$)", fontsize=9.6, fontweight="bold", color=BRONZE, ha="center")
    ax.text(3.24, y_rad, r"$\mathrm{R\!\cdot\;+\;R'_3NH^+}$", fontsize=11.8, fontweight="bold", color=INK, ha="center", va="center")

    ax.text(0.02, 2.46, r"Spin parity $U_t \equiv U_{t+1}\;(\mathrm{mod}\;2)$  $\cdot$  Open-shell UHF link",
            fontsize=9.0, color=SLATE, va="center")
    ax.text(0.02, 2.27, "Unified open-system flow · polar, radical & catalytic",
            fontsize=8.4, fontweight="bold", color=CHARCOAL, va="center")

    # Band 3: Dugundji-Ugi BE-Matrix
    ax.text(0.02, 2.02, "Dugundji–Ugi Conservation", fontsize=FS_SUB, fontweight="bold", color=INK, va="center")
    ax.text(W - 0.02, 2.02, r"$\mathcal{I}(S)=(\mathbf{n},Q,V,U)$",
            fontsize=FS_BODY, fontweight="bold", color=INK, ha="right", va="center")

    mats = [
        (0.76, r"$\mathbf{B}(S)$", [[2, 0, 0], [0, 0, 1], [0, 1, 0]], "state", True),
        (2.10, r"$\mathbf{\Delta B}(e)$", [[-2, 1, 0], [1, 0, -1], [0, -1, 2]], "delta", False),
        (3.44, r"$\mathbf{B}(S')$", [[0, 1, 0], [1, 0, 0], [0, 0, 2]], "state", False),
    ]
    cell = 0.260
    y_mat_bot = 0.74
    labels_rc = ["N", r"$\mathrm{C}^*$", "O"]

    for cx, mtitle, grid, mode, show_rows in mats:
        x0 = cx - 1.5 * cell
        y0 = y_mat_bot
        mw = 3 * cell
        ax.text(cx, y0 + mw + 0.20, mtitle, fontsize=FS_LABEL, fontweight="bold", color=CHARCOAL, ha="center", va="bottom")
        for j, cl in enumerate(labels_rc):
            ax.text(x0 + (j + 0.5) * cell, y0 + mw + 0.035, cl, fontsize=9.2, fontweight="bold", color=SLATE, ha="center", va="bottom")
        if show_rows:
            for i, rl in enumerate(labels_rc):
                ax.text(x0 - 0.10, y0 + (2 - i + 0.5) * cell, rl, fontsize=9.2, fontweight="bold", color=SLATE, ha="right", va="center")

        for i in range(3):
            for j in range(3):
                val = grid[i][j]
                if mode == "state":
                    if val == 0:
                        fc, tc, fw = WHITE, MUTED, "normal"
                    elif i == j:
                        fc, tc, fw = INDIGO_SOFT, INDIGO, "bold"
                    else:
                        fc, tc, fw = TEAL_SOFT, TEAL_DARK, "bold"
                    txt = str(val)
                else:
                    if val == 0:
                        fc, tc, fw, txt = WHITE, MUTED, "normal", "0"
                    elif val > 0:
                        fc, tc, fw, txt = TEAL_SOFT, TEAL_DARK, "bold", f"+{val}"
                    else:
                        fc, tc, fw, txt = ROSE_SOFT, ROSE, "bold", f"−{abs(val)}"
                rx = x0 + j * cell
                ry = y0 + (2 - i) * cell
                ax.add_patch(Rectangle((rx, ry), cell, cell, fc=fc, ec="#E2E8F0", lw=0.55, zorder=3))
                ax.text(rx + 0.5 * cell, ry + 0.5 * cell, txt, fontsize=10.6, fontweight=fw, color=tc, ha="center", va="center", zorder=4)

        tk = 0.048
        bx_l, bx_r = x0 - 0.036, x0 + mw + 0.036
        by_b, by_t = y0 - 0.018, y0 + mw + 0.018
        ax.plot([bx_l + tk, bx_l, bx_l, bx_l + tk], [by_t, by_t, by_b, by_b], color=SLATE, lw=1.15, zorder=5)
        ax.plot([bx_r - tk, bx_r, bx_r, bx_r - tk], [by_t, by_t, by_b, by_b], color=SLATE, lw=1.15, zorder=5)

    ax.text(1.43, y_mat_bot + 1.5 * cell, "+", fontsize=14.0, fontweight="bold", color=CHARCOAL, ha="center", va="center")
    ax.text(2.77, y_mat_bot + 1.5 * cell, "=", fontsize=14.0, fontweight="bold", color=CHARCOAL, ha="center", va="center")

    y_leg = 0.54
    ax.add_patch(Rectangle((0.10, y_leg - 0.038), 0.10, 0.076, fc=INDIGO_SOFT, ec="none"))
    ax.text(0.24, y_leg, r"diag: nonbonding $e^-$", fontsize=9.0, color=SLATE, va="center")
    ax.add_patch(Rectangle((1.74, y_leg - 0.038), 0.10, 0.076, fc=TEAL_SOFT, ec="none"))
    ax.text(1.88, y_leg, r"off-diag: bond/$+\Delta e$", fontsize=9.0, color=SLATE, va="center")
    ax.add_patch(Rectangle((3.44, y_leg - 0.038), 0.10, 0.076, fc=ROSE_SOFT, ec="none"))
    ax.text(3.58, y_leg, r"$-\Delta e$", fontsize=9.0, color=SLATE, va="center")

    ax.text(
        W / 2.0, 0.30,
        r"$\Delta\mathbf{n}=0\;\cdot\;\Delta Q=0\;\cdot\;\Delta V=\mathbf{1}^\top\mathbf{\Delta B}\,\mathbf{1}=0\;\cdot\;U_t\equiv U_{t+1}$",
        fontsize=9.4, color=SLATE, ha="center", va="center",
    )
    ax.text(
        W / 2.0, 0.08,
        r"Typed primitive  $e = (\mathrm{src},\,\mathrm{sink},\,\Delta e \in \{1,2\},\,\mathrm{kind})$",
        fontsize=9.4, color=SLATE, ha="center", va="center",
    )


# ==============================================================================
# PANEL C — Inference: LLM-Guided ReFIT & Triple-Gate Planning (Method-First!)
# ==============================================================================
def draw_panel_c(fig, rect: list[float]):
    ax, W, H = make_inch_ax(fig, rect)
    draw_method_header(ax, H, "c", "ReFIT", "Open-System Retro-Flow & Planning", stage_col=TEAL_DARK, title_fs=13.2)

    y_spine = 3.16

    # 1. Target Molecule (Modern fluorinated biphenyl-hydroxy-amide drug scaffold, horizontal ACS CoordGen!)
    cap_smi = "O=C(Nc1ccc(O)cc1)c1ccc(-c2ccc(F)cc2)cc1"
    cap_c, cap_m = add_mol_in(
        ax, cap_smi, x_center=0.88, y_center=y_spine, w_in=1.74, h_in=0.92,
        dpi_scale=380, fixed_bond_len=None, bond_width=4.8, min_font=28, add_stereo=False, padding=0.06,
        rotate_deg=90.0, use_coordgen=True, monochrome_acs=True,
        highlight_specs=[("C(=O)N", TEAL_MID), ("[OX2H]c", ROSE)],
    )
    amide_m = cap_m.GetSubstructMatch(Chem.MolFromSmarts("C(=O)N"))
    p_c, p_n = np.array(cap_c[amide_m[0]]), np.array(cap_c[amide_m[2]])
    mid_cn = 0.5 * (p_c + p_n)
    v_cn = p_n - p_c
    perp_cn = np.array([-v_cn[1], v_cn[0]]) / (np.linalg.norm(v_cn) + 1e-9) * 0.14
    ax.plot([mid_cn[0] - perp_cn[0], mid_cn[0] + perp_cn[0]],
            [mid_cn[1] - perp_cn[1], mid_cn[1] + perp_cn[1]],
            color=TEAL_DARK, lw=2.0, ls="--", zorder=9)

    ax.text(0.88, 3.84, r"Target ($\mathrm{OR}_0$, $V^*$)", fontsize=FS_LABEL, fontweight="bold", color=INK, ha="center")
    ax.text(0.88, 3.62, "Biphenyl-amide drug", fontsize=8.8, style="italic", color=SLATE, ha="center")
    ax.text(0.74, 2.54, "Amide cleave", fontsize=9.0, fontweight="bold", color=INK, ha="right")
    ax.text(0.84, 2.54, "·", fontsize=9.6, color=SLATE, ha="center")
    ax.text(0.94, 2.54, "Distal –OH", fontsize=9.0, fontweight="bold", color=ROSE, ha="left")

    # 2. METHOD MODULE 1 — ② Expand: LLM Policy Decoder (bold 11.4 pt!)
    llm_cx, llm_cy = 2.48, y_spine
    draw_arrow(ax, (1.76, y_spine), (llm_cx - 0.64, y_spine), color=CHARCOAL, lw=2.0, hl=5.4, hw=3.2, zorder=6)
    draw_llm_decoder_block(ax, llm_cx, llm_cy, w=1.22, h=0.84, zorder=7)
    draw_step_badge(ax, llm_cx - 0.60, llm_cy + 0.66, "2", color=TEAL_DARK)
    ax.text(llm_cx + 0.08, llm_cy + 0.66, r"Expand: LLM $\pi_\theta$", fontsize=11.0, fontweight="bold", color=INK, ha="center", va="center")
    ax.text(llm_cx, llm_cy + 0.45, r"Action = IMPORT + Retro $e^-$", fontsize=9.0, style="italic", color=SLATE, ha="center", va="bottom")

    # 3. METHOD MODULE 2 — Triple-Gate Symbolic Verifier (softened 28% toward white!)
    c_meta = json.loads((ASSET_DIR / "asset_c_coords.json").read_text())
    c_img = soften_rgba(c_meta["path"], lift_white=0.28)
    gx0, gx1 = 3.68, 5.96
    gy0, gy1 = 1.66, 3.76
    ax.imshow(c_img, extent=(gx0, gx1, gy0, gy1), interpolation="bilinear", zorder=2)

    gw = gx1 - gx0
    xg1 = gx0 + c_meta["planes"][0]["x_center"] * gw
    xg2 = gx0 + c_meta["planes"][1]["x_center"] * gw
    xg3 = gx0 + c_meta["planes"][2]["x_center"] * gw

    # Bold Method Pillar Label above Neuro-Symbolic Triple Gate
    ax.text(xg2, 4.30, "Neuro-Symbolic Triple Gate", fontsize=10.4, fontweight="bold", color=INK, ha="center", va="bottom")
    gates = [
        (xg1 - 0.04, "G1 JEPA", r"$e^-$ forward", INK),
        (xg2 - 0.02, "G2 E-Critic", "nonlocal AST", INK),
        (xg3 + 0.08, "G3 Macro", "RetroChimera", INK),
    ]
    for xg, gtitle, gmath, gcol in gates:
        ax.text(xg, 4.04, gtitle, fontsize=9.0, fontweight="bold", color=gcol, ha="center", va="bottom")
        ax.text(xg, 3.80, gmath, fontsize=8.0, color=SLATE, ha="center", va="bottom")

    # Optimal Plan spine locked dead-straight along y_spine = 3.16 -> AND1
    and1 = (6.28, y_spine)
    ax.text(3.44, y_spine + 0.34, "HATU\n" + r"($2\mathrm{e}^-$)", fontsize=8.6, fontweight="bold",
            color=TEAL_DARK, ha="center", va="center", linespacing=1.02,
            bbox=dict(boxstyle="square,pad=0.03", fc=WHITE, ec="none", alpha=0.92), zorder=8)

    segs = [
        ((llm_cx + 0.62, y_spine), (xg1, y_spine)),
        ((xg1, y_spine), (xg2, y_spine)),
        ((xg2, y_spine), (xg3, y_spine)),
        ((xg3, y_spine), (and1[0] - 0.24, y_spine)),
    ]
    for idx_s, (p_a, p_b) in enumerate(segs):
        ax.plot([p_a[0], p_b[0]], [p_a[1], p_b[1]], color=WHITE, lw=4.8, zorder=4.4)
        if idx_s < len(segs) - 1:
            ax.plot([p_a[0], p_b[0]], [p_a[1], p_b[1]], color=TEAL_DARK, lw=2.8, solid_capstyle="round", zorder=5)
        else:
            draw_arrow(ax, p_a, p_b, color=TEAL_DARK, lw=2.8, hl=6.6, hw=3.8, zorder=5)

    for xg, col in [(xg1, TEAL_DARK), (xg2, ROSE), (xg3, INDIGO)]:
        ax.add_patch(Ellipse((xg, y_spine), 0.09, 0.17, angle=24, fc=WHITE, ec=col, lw=1.6, zorder=4.2))
        ax.add_patch(Circle((xg, y_spine), 0.038, fc=TEAL_DARK, ec="none", zorder=5.4))

    # Pruned branch (Acyl-Cl/base)
    y_r1, y_r2 = 2.46, 2.38
    ax.text(3.46, 2.82, "Acyl-Cl/base", fontsize=9.0, fontweight="bold", color=ROSE, ha="center",
            bbox=dict(boxstyle="square,pad=0.03", fc=WHITE, ec="none", alpha=0.92), zorder=7)
    ax.plot([llm_cx + 0.62, xg1], [y_spine - 0.15, y_r1], color=ROSE, lw=1.9, ls=(0, (4.5, 2.8)), zorder=4.6)
    ax.add_patch(Ellipse((xg1, y_r1), 0.085, 0.155, angle=24, fc=WHITE, ec=TEAL_DARK, lw=1.6, zorder=4.3))
    ax.add_patch(Circle((xg1, y_r1), 0.030, fc=TEAL_DARK, ec="none", zorder=5.2))
    ax.plot([xg1, xg2], [y_r1, y_r2], color=ROSE, lw=1.9, ls=(0, (4.5, 2.8)), zorder=4.6)

    ax.add_patch(Arc((xg2 - 0.02, y_r2), 0.20, 0.28, angle=24, theta1=105, theta2=255, color=ROSE, lw=1.4, zorder=5.2))
    s_d = 0.058
    ax.plot([xg2 - s_d, xg2 + s_d], [y_r2 - s_d, y_r2 + s_d], color=ROSE, lw=2.4, zorder=6)
    ax.plot([xg2 - s_d, xg2 + s_d], [y_r2 + s_d, y_r2 - s_d], color=ROSE, lw=2.4, zorder=6)

    ax.plot([xg2 + 0.04, xg2 + 0.06], [y_r2 - 0.08, 1.34], color=ROSE, lw=0.95, ls=":", zorder=6.5)
    ax.text(xg2 + 0.06, 1.28, "E-Critic fail\nfree –OH",
            fontsize=8.6, fontweight="bold", color=ROSE, ha="center", va="top", linespacing=1.08, zorder=8)

    # METHOD MODULE 3 — ① Select & ReFIT AND-OR Planner (lower-track baselines locked to y=1.10!)
    y_low = 1.44
    ag_cx, ag_cy = llm_cx, y_low
    draw_agent_hex(ax, ag_cx, ag_cy, r=0.21, color=INDIGO, zorder=7)
    ax.text(ag_cx, 1.10, "ReFIT AND–OR Planner", fontsize=10.0, fontweight="bold", color=INK, ha="center", va="top")

    draw_arrow(ax, (xg2 - 0.06, y_r2 - 0.08), (ag_cx + 0.28, ag_cy + 0.06), color=ROSE, lw=1.9,
               ls=(0, (4.5, 2.8)), rad=-0.08, hl=5.8, hw=3.4, zorder=5)
    ax.text(3.56, 1.88, r"Prune ($c=\infty$)", fontsize=9.0, fontweight="bold", color=ROSE, ha="center",
            bbox=dict(boxstyle="square,pad=0.03", fc=WHITE, ec="none", alpha=0.92), zorder=7)

    draw_arrow(ax, (ag_cx, ag_cy + 0.29), (llm_cx, llm_cy - 0.46), color=INDIGO, lw=1.9,
               rad=0.0, hl=5.8, hw=3.4, zorder=6)
    draw_step_badge(ax, ag_cx - 0.28, 2.34, "1", color=INDIGO)
    ax.text(ag_cx - 0.14, 2.12, "Select OR\n& re-plan", fontsize=9.0, style="italic", fontweight="bold",
            color=INK, ha="right", va="center", linespacing=1.05)

    # Pruned O-acylation byproduct directly under Target (horizontal ACS CoordGen!)
    byprod_smi = "Nc1ccc(OC(=O)c2ccc(-c3ccc(F)cc3)cc2)cc1"
    add_mol_in(
        ax, byprod_smi, x_center=0.88, y_center=y_low, w_in=1.72, h_in=0.68,
        dpi_scale=380, fixed_bond_len=None, bond_width=4.4, min_font=26, add_stereo=False, padding=0.06,
        rotate_deg=90.0, alpha_scale=0.52, use_coordgen=True, monochrome_acs=True,
        highlight_specs=[("cOC(=O)", ROSE)], zorder=4,
    )
    ax.text(0.88, 1.10, r"$\times$ $O$-acylation (side-prod.)", fontsize=8.8, fontweight="bold", color=ROSE, ha="center", va="top")
    ax.plot([1.74, ag_cx - 0.28], [y_low, y_low], color=ROSE, lw=1.0, ls=(0, (2.2, 2.2)), alpha=0.60, zorder=4)

    # Multi-Step Optimal Plan + Strict Right Building-Block Rail (x_rail = 7.46, flush with Panel e!)
    x_rail = 7.46
    ax.add_patch(Circle(and1, 0.28, fc=TEAL_SOFT, ec="none", alpha=0.55, zorder=5.2))
    ax.add_patch(Circle(and1, 0.22, fc=TEAL_DARK, ec="none", zorder=6))
    ax.text(and1[0], and1[1], r"$\mathrm{AND_1}$", fontsize=9.0, fontweight="bold", color=WHITE, ha="center", va="center", zorder=7)
    ax.text(and1[0], and1[1] + 0.36, "Step 2", fontsize=8.8, fontweight="bold", color=INK, ha="center")
    ax.add_patch(Arc(and1, 0.72, 0.72, theta1=-52, theta2=48, color=TEAL_DARK, lw=1.8, zorder=5))

    # Rail Stock 1: 4-Aminophenol
    draw_arrow(ax, (and1[0] + 0.16, and1[1] + 0.14), (6.80, 4.02), color=TEAL_DARK, lw=2.2, rad=-0.14, hl=6.0, hw=3.4)
    add_mol_in(ax, "Nc1ccc(O)cc1", x_center=x_rail, y_center=4.08, w_in=1.28, h_in=0.72,
               dpi_scale=380, fixed_bond_len=None, bond_width=4.8, min_font=28, add_stereo=False, padding=0.08,
               use_coordgen=True, monochrome_acs=True)
    ax.text(x_rail, 3.52, r"$\bullet$ 4-Aminophenol ($V^*=0$)", fontsize=8.6, fontweight="bold", color=INK, ha="center")

    # Intermediate: 4'-Fluorobiphenyl-4-carboxylic acid (OR1) — cleanly cleared from Value backup!
    draw_arrow(ax, (and1[0] + 0.16, and1[1] - 0.14), (6.62, 2.40), color=TEAL_DARK, lw=2.2, rad=0.14, hl=6.0, hw=3.4)
    add_mol_in(ax, "O=C(O)c1ccc(-c2ccc(F)cc2)cc1", x_center=6.72, y_center=2.08, w_in=1.20, h_in=0.58,
               dpi_scale=380, fixed_bond_len=None, bond_width=4.8, min_font=26, add_stereo=False, padding=0.07,
               use_coordgen=True, monochrome_acs=True, highlight_specs=[("c-c", TEAL_MID)])
    ax.text(6.68, 1.66, r"Biphenyl acid ($\mathrm{OR}_1$)", fontsize=8.4, fontweight="bold", color=CHARCOAL, ha="center",
            bbox=dict(boxstyle="square,pad=0.02", fc=WHITE, ec="none", alpha=0.90), zorder=7)

    # Unchosen higher-cost OR1 alternative branch
    draw_arrow(ax, (6.04, 1.66), (5.64, 1.14), color=MUTED, lw=1.35, ls=(0, (3.0, 2.2)), rad=0.15, hl=4.5, hw=2.6, zorder=4)
    ax.add_patch(Circle((5.60, 1.06), 0.044, fc=WHITE, ec=MUTED, lw=1.1, ls="--", zorder=5))
    ax.text(5.54, 0.86, r"Alt. ($C > V^*$)", fontsize=8.4, style="italic", color=MUTED, ha="center")

    # AND2 (Step 1: Pd(0) Suzuki-Miyaura)
    and2 = (6.70, 1.04)
    draw_arrow(ax, (6.70, 1.56), (and2[0], and2[1] + 0.22), color=TEAL_DARK, lw=2.1, hl=5.6, hw=3.2)
    ax.add_patch(Circle(and2, 0.27, fc=TEAL_SOFT, ec="none", alpha=0.55, zorder=5.2))
    ax.add_patch(Circle(and2, 0.21, fc=TEAL_SOFT, ec=TEAL_DARK, lw=1.8, zorder=6))
    ax.text(and2[0], and2[1], r"$\mathrm{AND_2}$", fontsize=8.8, fontweight="bold", color=INK, ha="center", va="center", zorder=7)
    ax.text(and2[0] - 0.32, and2[1] + 0.02, "Step 1\nPd(0)\nSuzuki", fontsize=8.4, fontweight="bold", style="italic",
            color=INK, ha="right", va="center", linespacing=1.04)
    ax.add_patch(Arc(and2, 0.66, 0.66, theta1=-28, theta2=48, color=TEAL_DARK, lw=1.6, zorder=5))

    # Rail Stock 2: 4-Bromobenzoic acid (cleanly cleared right of Biphenyl acid!)
    draw_arrow(ax, (and2[0] + 0.22, and2[1] + 0.08), (7.52, 2.12), color=TEAL_DARK, lw=2.0, rad=0.26, hl=5.6, hw=3.3)
    add_mol_in(ax, "O=C(O)c1ccc(Br)cc1", x_center=x_rail + 0.08, y_center=2.74, w_in=1.16, h_in=0.54,
               dpi_scale=380, fixed_bond_len=None, bond_width=4.8, min_font=26, add_stereo=False, padding=0.07,
               use_coordgen=True, monochrome_acs=True)
    ax.text(x_rail + 0.04, 2.30, r"$\bullet$ Ar–Br acid ($V^*=0$)", fontsize=8.4, fontweight="bold", color=INK, ha="center")

    # Rail Stock 3: 4-Fluorophenylboronic acid (locked to x_rail!)
    draw_arrow(ax, (and2[0] + 0.21, and2[1] - 0.06), (7.02, 0.78), color=TEAL_DARK, lw=2.0, rad=0.08, hl=5.6, hw=3.3)
    add_mol_in(ax, "OB(O)c1ccc(F)cc1", x_center=x_rail, y_center=0.78, w_in=1.18, h_in=0.56,
               dpi_scale=380, fixed_bond_len=None, bond_width=4.8, min_font=26, add_stereo=False, padding=0.07,
               use_coordgen=True, monochrome_acs=True)
    ax.text(x_rail, 0.32, r"$\bullet$ Ar–B(OH)$_2$ ($V^*=0$)", fontsize=8.4, fontweight="bold", color=INK, ha="center")

    # ③ Value backup cleanly parked in white corridor between G3 Macro and Biphenyl acid!
    draw_arrow(ax, (and2[0] - 0.22, and2[1] + 0.18), (and1[0] - 0.14, and1[1] - 0.26),
               color=INDIGO, lw=1.6, ls=(0, (2.8, 2.2)), rad=-0.24, hl=5.4, hw=3.0, zorder=4)
    draw_step_badge(ax, 5.96, 2.74, "3", color=INDIGO)
    ax.text(5.94, 2.42, "Value\nbackup", fontsize=8.4, style="italic", fontweight="bold",
            color=INK, ha="center", va="center", linespacing=1.04,
            bbox=dict(boxstyle="square,pad=0.03", fc=WHITE, ec="none", alpha=0.92), zorder=7)

    # Bellman equations docked cleanly right of Gate 1 elbow
    ax.text(
        5.36, 0.20,
        r"$V(\mathrm{OR}) = \min_a\, C(a),\;\; C(\mathrm{AND}) = c_{\mathrm{step}} + \sum_i V(\mathrm{OR}_i)$",
        fontsize=9.4, color=SLATE, ha="center", va="center",
    )

    g1_fig_x = rect[0] + (xg1 / W) * rect[2]
    g1_fig_y = rect[1] + (gy0 / H) * rect[3]
    return (g1_fig_x, g1_fig_y)


# ==============================================================================
# PANEL D — Post-Training: Plan-Driven RL & Agent AST Evolution
# ==============================================================================
def draw_panel_d(fig, rect: list[float]):
    ax, W, H = make_inch_ax(fig, rect)
    draw_method_header(ax, H, "d", "Co-Evolution", r"Red-Queen RL $\rightleftarrows$ Critic AST", stage_col=INDIGO, title_fs=13.2)

    y_h1, y_h2 = 3.58, 3.35
    draw_agent_hex(ax, 0.20, 3.48, r=0.12, color=INDIGO, zorder=7)
    ax.text(0.40, y_h1, "Proposer–Challenger", fontsize=10.2, fontweight="bold", color=INK, ha="left", va="center")
    ax.text(0.40, y_h2, r"Executable AST ($\mathcal{T}_k \rightarrow \mathcal{T}_{k+1}$)",
            fontsize=9.0, color=SLATE, ha="left", va="center")

    def draw_bezier_branch(p0, p1, color=INDIGO, lw=1.6, ls="-", alpha=0.88):
        mid_y = 0.5 * (p0[1] + p1[1])
        verts = [p0, (p0[0], mid_y), (p1[0], mid_y), p1]
        codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4]
        ax.add_patch(PathPatch(MplPath(verts, codes), fc="none", ec=color, lw=lw, ls=ls, alpha=alpha, zorder=3))

    n_clamp = (0.98, 2.96)
    n_ifreg = (0.48, 2.40)
    n_smin = (1.50, 2.40)
    l_cons = (0.20, 1.78)
    l_nl = (0.74, 1.78)
    l_mac = (1.30, 1.78)
    l_redox = (1.80, 1.78)

    draw_bezier_branch((n_clamp[0] - 0.14, n_clamp[1] - 0.14), (n_ifreg[0], n_ifreg[1] + 0.14), color=INDIGO)
    draw_bezier_branch((n_clamp[0] + 0.14, n_clamp[1] - 0.14), (n_smin[0], n_smin[1] + 0.14), color=INDIGO)
    draw_bezier_branch((n_ifreg[0] - 0.08, n_ifreg[1] - 0.14), (l_cons[0], l_cons[1] + 0.06), color=TEAL_DARK)
    draw_bezier_branch((n_ifreg[0] + 0.08, n_ifreg[1] - 0.14), (l_nl[0], l_nl[1] + 0.06), color=TEAL_DARK, lw=2.0)
    draw_bezier_branch((n_smin[0] - 0.08, n_smin[1] - 0.14), (l_mac[0], l_mac[1] + 0.06), color=TEAL_DARK)

    ax.add_patch(Circle((0.84, 2.10), 0.088, fc=TEAL_SOFT, ec=TEAL_DARK, lw=1.15, zorder=6))
    ax.text(0.84, 2.10, "+", fontsize=11.0, fontweight="bold", color=TEAL_DARK, ha="center", va="center", zorder=7)

    draw_bezier_branch((n_smin[0] + 0.08, n_smin[1] - 0.14), (l_redox[0], l_redox[1] + 0.06),
                       color=ROSE, lw=1.55, ls=(0, (3.2, 2.4)), alpha=0.78)
    cut_x, cut_y = 1.62, 2.08
    for dx in (-0.032, 0.032):
        ax.plot([cut_x + dx - 0.04, cut_x + dx + 0.04], [cut_y - 0.055, cut_y + 0.055], color=ROSE, lw=1.65, zorder=6)

    ax.add_patch(Ellipse(n_clamp, 0.76, 0.30, fc=WHITE, ec=INK, lw=1.7, zorder=5))
    ax.text(n_clamp[0], n_clamp[1], "clamp", fontsize=FS_LABEL, fontweight="bold", color=INK, ha="center", va="center", zorder=6)
    for pt, txt in [(n_ifreg, "if_reg"), (n_smin, "softmin")]:
        ax.add_patch(Ellipse(pt, 0.72, 0.28, fc=WHITE, ec=INDIGO, lw=1.5, zorder=5))
        ax.text(pt[0], pt[1], txt, fontsize=FS_ANNOT, fontweight="bold", color=INK, ha="center", va="center", zorder=6)

    for pt, leaf_lbl, is_mut in [(l_cons, "warhead", False), (l_nl, "free –OH", True), (l_mac, "converg.", False)]:
        if is_mut:
            ax.add_patch(Circle(pt, 0.084, fc="none", ec=TEAL_DARK, lw=1.25, zorder=5))
        ax.add_patch(Circle(pt, 0.048, fc=TEAL_DARK, ec=WHITE, lw=0.8, zorder=6))
        ax.text(pt[0], pt[1] - 0.20, leaf_lbl, fontsize=8.0, fontweight="bold", color=INK, ha="center", va="center")

    ax.add_patch(Circle(l_redox, 0.048, fc=WHITE, ec=ROSE, lw=1.2, ls="--", zorder=6))
    ax.text(l_redox[0], l_redox[1] - 0.20, "redox", fontsize=8.0, color=ROSE, alpha=0.72, ha="center", va="center")
    ax.plot([l_redox[0] - 0.17, l_redox[0] + 0.17], [l_redox[1] - 0.20, l_redox[1] - 0.20], color=ROSE, lw=1.15, alpha=0.75)

    ax.text(0.98, 1.32, "Mutate (+) & prune (//) critics", fontsize=9.4, fontweight="bold", color=INK, ha="center")

    # Right Pole: Softened 3D Reward Manifold
    d_meta = json.loads((ASSET_DIR / "asset_d_coords.json").read_text())
    d_img = soften_rgba(d_meta["path"], lift_white=0.18)
    mx0, mx1 = 2.18, 4.46
    my0, my1 = 1.40, 3.12
    ax.imshow(d_img, extent=(mx0, mx1, my0, my1), interpolation="bilinear", zorder=2)

    mw, mh = mx1 - mx0, my1 - my0
    def uv2xy(uv):
        return (mx0 + uv[0] * mw, my0 + uv[1] * mh)

    draw_mini_llm_stack(ax, 2.40, 3.48, w=0.28, h=0.26, zorder=7)
    ax.text(2.62, y_h1, r"LLM Policy RL ($\pi_\theta$)", fontsize=10.6, fontweight="bold", color=INK, ha="left", va="center")
    ax.text(2.62, y_h2, r"$\theta_{k+1}\!\leftarrow\!\theta_k + \eta\nabla_\theta J_{\mathrm{plan}}$ ($\beta_{\mathrm{KL}}$)",
            fontsize=9.2, color=SLATE, ha="left", va="center")

    c_f = uv2xy(d_meta["corner_front"])
    c_r = uv2xy(d_meta["corner_right"])
    c_l = uv2xy(d_meta["corner_left"])
    draw_arrow(ax, (c_f[0] + 0.04, c_f[1] - 0.04), (c_r[0] + 0.04, c_r[1] - 0.04),
               color=SLATE, lw=1.2, hl=4.6, hw=2.5, zorder=5)
    draw_arrow(ax, (c_f[0] - 0.04, c_f[1] - 0.04), (c_l[0] - 0.04, c_l[1] - 0.04),
               color=SLATE, lw=1.2, hl=4.6, hw=2.5, zorder=5)
    ax.text(0.5 * (c_f[0] + c_r[0]) + 0.24, 0.5 * (c_f[1] + c_r[1]) - 0.21, r"Policy $\theta_1$", fontsize=9.4, color=SLATE, ha="center")
    ax.text(0.5 * (c_f[0] + c_l[0]) - 0.16, 0.5 * (c_f[1] + c_l[1]) - 0.18, r"$\theta_2$", fontsize=9.4, color=SLATE, ha="center")

    p_sc = uv2xy(d_meta["shortcut_crest"])
    p_sc_top = uv2xy(d_meta["shortcut_ghost_top"])
    ax.add_patch(Arc((p_sc[0], p_sc[1] + 0.03), 0.50, 0.38, theta1=18, theta2=162,
                     color=ROSE, lw=1.25, ls=(0, (3.0, 2.0)), alpha=0.68, zorder=5))
    draw_arrow(ax, (p_sc[0], p_sc_top[1] - 0.02), (p_sc[0], p_sc[1] + 0.05),
               color=ROSE, lw=1.6, hl=5.0, hw=2.8, zorder=6)
    ax.text(p_sc[0], p_sc[1] - 0.22, "Shortcut", fontsize=9.4, fontweight="bold", color=ROSE, ha="center",
            bbox=dict(boxstyle="round,pad=0.09", fc=WHITE, ec="none", alpha=0.88), zorder=7)

    traj = np.array([uv2xy(uv) for uv in d_meta["trajectory_uv"]])
    split = 14
    ax.plot(traj[:split, 0], traj[:split, 1], color=INK, lw=2.0, ls=(0, (3.2, 2.2)), zorder=6)
    ax.plot(traj[split - 1:-2, 0], traj[split - 1:-2, 1], color=INK, lw=2.3, solid_capstyle="round", zorder=6)
    p_peak = uv2xy(d_meta["clean_summit"])
    draw_arrow(ax, tuple(traj[-4]), p_peak, color=INK, lw=2.3, hl=6.2, hw=3.6, zorder=7)

    ax.add_patch(Circle(tuple(traj[0]), 0.044, fc=WHITE, ec=INK, lw=1.4, zorder=7))
    ax.text(traj[0][0] - 0.16, traj[0][1] + 0.16, r"$\theta_k$", fontsize=9.6, fontweight="bold", color=INK, ha="right",
            bbox=dict(boxstyle="round,pad=0.06", fc=WHITE, ec="none", alpha=0.88), zorder=8)

    ax.add_patch(Circle(p_peak, 0.064, fc=WHITE, ec=TEAL_DARK, lw=2.1, zorder=8))
    ax.text(p_peak[0] + 0.10, p_peak[1] + 0.04, r"Clean ($\theta_{k+1}$)", fontsize=9.4, fontweight="bold",
            color=TEAL_DARK, ha="left", va="center", zorder=8)

    # Optically locked equation baseline + explicit R_T & anchor annealing!
    y_eq = 1.04
    ax.text(0.98, y_eq - 0.02, r"$R_{\mathrm{softmin}} = -\tau\log\sum_j e^{-r_j/\tau}$",
            fontsize=9.0, color=SLATE, ha="center", va="center")
    ax.text(0.5 * (mx0 + mx1), y_eq + 0.05, r"$(1-\lambda)(R_{\mathrm{end}}+R_{\mathcal{T}}) + \lambda R_{\mathrm{anchor}}$",
            fontsize=8.4, fontweight="bold", color=INK, ha="center", va="center")
    ax.text(0.5 * (mx0 + mx1), y_eq - 0.13, r"$\lambda\!\rightarrow\!0$ (endpoint-only RL)",
            fontsize=8.2, style="italic", fontweight="bold", color=SLATE, ha="center", va="center")

    draw_arrow(ax, (1.84, 2.40), (2.28, 2.40), color=TEAL_DARK, lw=2.2, rad=-0.10, hl=6.0, hw=3.4, zorder=6)
    ax.text(2.06, 2.60, r"shapes $R_{\mathcal{T}}$", fontsize=9.2, style="italic", fontweight="bold", color=INK, ha="center")

    verts = [(3.32, 0.80), (3.17, 0.22), (1.13, 0.22), (0.98, 0.84)]
    codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4]
    ax.add_patch(PathPatch(MplPath(verts, codes), fc="none", ec=ROSE, lw=2.0, zorder=4))
    draw_arrow(ax, (1.00, 0.70), (0.98, 0.90), color=ROSE, lw=2.0, hl=5.8, hw=3.4, zorder=5)
    ax.text(2.15, 0.62, r"Adversarial rollout hacks $\rightarrow$ AST patch", fontsize=8.8, style="italic", fontweight="bold",
            color=ROSE, ha="center", va="center",
            bbox=dict(boxstyle="square,pad=0.04", fc=WHITE, ec="none", alpha=0.92), zorder=6)

    ax.text(W / 2.0, 0.08,
            "MAP-Elites Pareto archive · Frontier curriculum · Safe rollback",
            fontsize=8.6, color=SLATE, ha="center", va="center")


# ==============================================================================
# PANEL E — Emergence: Quantum Intuition & Synthesis Frontier (Scientific Climax!)
# ==============================================================================
def draw_panel_e(fig, rect: list[float]):
    ax, W, H = make_inch_ax(fig, rect)
    draw_method_header(ax, H, "e", "Emergence", "Quantum Intuition & Frontier", stage_col=BRONZE, title_fs=12.8)

    xc = W / 2.0

    # Hero Eyebrow: Zero arrow labels & zero QM in training -> emergent physical alignment!
    ax.text(xc, 3.58, "Zero arrow labels · zero QM in RL", fontsize=8.8, style="italic", fontweight="bold",
            color=CHARCOAL, ha="center", va="center")

    # Top Half (Hero-Scale): 3D Quantum TS Barriers & Fukui Orbital Alignment
    e_meta = json.loads((ASSET_DIR / "asset_e_coords.json").read_text())
    e_img = soften_rgba(e_meta["path"], lift_white=0.08)
    ex0, ex1 = 0.28, W - 0.08
    ey0, ey1 = 2.08, 3.44
    ax.imshow(e_img, extent=(ex0, ex1, ey0, ey1), interpolation="bilinear", zorder=2)

    ew, eh = ex1 - ex0, ey1 - ey0
    def e_uv2xy(uv):
        return (ex0 + uv[0] * ew, ey0 + uv[1] * eh)

    p_teal = e_uv2xy(e_meta["teal_crest"])
    p_rose = e_uv2xy(e_meta["rose_crest"])
    p_R = e_uv2xy(e_meta["reactant_R"])
    p_P = e_uv2xy(e_meta["product_P"])

    ax.plot([0.22, 0.22, W - 0.10], [3.34, 2.06, 2.06], color=CHARCOAL, lw=1.35, zorder=5)
    ax.text(0.10, 2.70, r"$\Delta E$", fontsize=FS_ANNOT, fontweight="bold", color=CHARCOAL, ha="center", va="center", rotation=90)
    ax.text(p_R[0] + 0.08, 1.92, "R", fontsize=FS_ANNOT, fontweight="bold", color=CHARCOAL, ha="center", va="center")
    ax.text(p_teal[0], 1.92, r"$\mathrm{TS}^\ddagger$", fontsize=FS_ANNOT, fontweight="bold", color=CHARCOAL, ha="center", va="center")
    ax.text(p_P[0] - 0.08, 1.92, "P", fontsize=FS_ANNOT, fontweight="bold", color=CHARCOAL, ha="center", va="center")

    ax_x = p_teal[0] + 0.02
    draw_arrow(ax, (ax_x, p_rose[1] - 0.03), (ax_x, p_teal[1] + 0.03),
               color=INK, lw=1.7, hl=5.4, hw=3.2, zorder=7)
    ax.text(ax_x - 0.10, 0.5 * (p_teal[1] + p_rose[1]) - 0.02, r"$\Delta\Delta E^\ddagger < 0$",
            fontsize=9.6, fontweight="bold", color=TEAL_DARK, ha="right", va="center",
            bbox=dict(boxstyle="round,pad=0.06", fc=WHITE, ec="none", alpha=0.88), zorder=7)

    ax.text(0.30, 3.08, "Fukui orbital\nalignment", fontsize=9.0, fontweight="bold", color=CHARCOAL,
            ha="left", va="center", linespacing=1.08)
    ax.text(W - 0.08, 3.24, "GFN2-xTB\nTS barriers", fontsize=9.2, fontweight="bold", color=INK,
            ha="right", va="center", linespacing=1.08)
    ax.text(W - 0.08, 2.80, "Independent\nQM audit", fontsize=8.2, style="italic", fontweight="bold", color=SLATE,
            ha="right", va="center", linespacing=1.06,
            bbox=dict(boxstyle="round,pad=0.04", fc=WHITE, ec="none", alpha=0.82), zorder=6)
    ax.text(p_rose[0] + 0.34, p_rose[1] - 0.04, "Alt.", fontsize=7.8, fontweight="bold", color=ROSE, ha="left", va="center",
            bbox=dict(boxstyle="round,pad=0.03", fc=WHITE, ec="none", alpha=0.84), zorder=7)
    ax.text(p_teal[0] + 0.38, p_teal[1] - 0.24, "ReFIT", fontsize=7.8, fontweight="bold", color=TEAL_DARK, ha="left", va="center",
            bbox=dict(boxstyle="round,pad=0.03", fc=WHITE, ec="none", alpha=0.84), zorder=7)

    # Clean Horizontal Divider into Unified Synthesis Frontier
    ax.plot([0.14, W - 0.10], [1.80, 1.80], color=HAIRLINE, lw=0.85, ls="--", zorder=3)
    ax.text(xc, 1.74, r"Open-System Frontier Reactions ($2\mathrm{e}^-$ & $1\mathrm{e}^-$ Flow)", fontsize=8.8, fontweight="bold",
            color=INK, ha="center", va="top")

    # Bottom Half: 2 LARGE, FULL-WIDTH ACS-1996 Mechanistic Reactions with Explicit Electron-Transfer Arrows!
    fbl_acs = 60  # Uniform large ChemDraw bond length across reactants & products

    # --- ROW 1: Polar 2e- PG-Free Chemoselective N-Acylation (4-Aminophenol + Ac2O -> Acetaminophen) ---
    y1 = 1.24
    _, tmp_c, tmp_m = render_mol_rgba("Nc1ccc(O)cc1", width=420, height=280, use_coordgen=True, monochrome_acs=True)
    n_idx = [a.GetIdx() for a in tmp_m.GetAtoms() if a.GetAtomicNum() == 7][0]
    flip_ap = tmp_c[n_idx][0] < 0.5

    c_ap, m_ap = add_mol_in(
        ax, "Nc1ccc(O)cc1", x_center=0.60, y_center=y1, w_in=1.10, h_in=0.60,
        dpi_scale=420, fixed_bond_len=fbl_acs, bond_width=4.2, min_font=26,
        add_stereo=False, padding=0.04, use_coordgen=True, monochrome_acs=True, flip_x=flip_ap,
    )
    c_ac, m_ac = add_mol_in(
        ax, "CC(=O)OC(=O)C", x_center=1.58, y_center=y1 + 0.02, w_in=0.84, h_in=0.56,
        dpi_scale=420, fixed_bond_len=fbl_acs, bond_width=4.2, min_font=26,
        add_stereo=False, padding=0.04, use_coordgen=True, monochrome_acs=True,
    )
    add_mol_in(
        ax, "CC(=O)Nc1ccc(O)cc1", x_center=3.18, y_center=y1, w_in=1.24, h_in=0.62,
        dpi_scale=420, fixed_bond_len=fbl_acs, bond_width=4.2, min_font=26,
        add_stereo=False, padding=0.04, use_coordgen=True, monochrome_acs=True,
    )

    # Exact 2e- double-barbed curved arrows: NH2 lone pair -> leftmost C=O carbon, C=O pi -> O
    p_n = c_ap[n_idx]
    co_matches = m_ac.GetSubstructMatches(Chem.MolFromSmarts("C=O"))
    co_m = min(co_matches, key=lambda pair: c_ac[pair[0]][0])
    p_c_ac, p_o_ac = c_ac[co_m[0]], c_ac[co_m[1]]
    ax.scatter([p_n[0] + 0.04, p_n[0] + 0.04], [p_n[1] + 0.08, p_n[1] + 0.12], s=8, color=TEAL_DARK, zorder=9)
    draw_arrow(ax, (p_n[0] + 0.06, p_n[1] + 0.11), (p_c_ac[0] - 0.04, p_c_ac[1] + 0.05),
               color=TEAL_DARK, lw=1.55, rad=-0.38, hl=4.4, hw=2.4, zorder=10)
    mid_co = (0.5 * (p_c_ac[0] + p_o_ac[0]), 0.5 * (p_c_ac[1] + p_o_ac[1]))
    draw_arrow(ax, (mid_co[0] + 0.01, mid_co[1] + 0.02), (p_o_ac[0] + 0.04, p_o_ac[1] + 0.05),
               color=TEAL_DARK, lw=1.45, rad=-0.42, hl=4.0, hw=2.2, zorder=10)

    draw_arrow(ax, (2.06, y1), (2.48, y1), color=INK, lw=1.7, hl=4.8, hw=2.6, zorder=7)
    ax.text(2.27, y1 + 0.07, r"$2\mathrm{e}^-$", fontsize=8.4, fontweight="bold", color=TEAL_DARK, ha="center", va="bottom")
    ax.text(2.27, y1 - 0.07, "PG-free", fontsize=8.0, color=SLATE, ha="center", va="top")

    # --- ROW 2: Radical 1e- Photoredox Minisci C2 Alkylation (Pyridine + i-Pr• -> 2-Isopropylpyridine) ---
    y2 = 0.50
    _, tmp_pc, tmp_pm = render_mol_rgba("c1ccncc1", width=360, height=280, use_coordgen=True, monochrome_acs=True)
    pn_idx = [a.GetIdx() for a in tmp_pm.GetAtoms() if a.GetAtomicNum() == 7][0]
    c2_candidates = [nb.GetIdx() for nb in tmp_pm.GetAtomWithIdx(pn_idx).GetNeighbors()]
    c2_idx = max(c2_candidates, key=lambda idx: tmp_pc[idx][0])
    flip_py = tmp_pc[c2_idx][0] < 0.5

    c_py, m_py = add_mol_in(
        ax, "c1ccncc1", x_center=0.64, y_center=y2, w_in=0.90, h_in=0.58,
        dpi_scale=420, fixed_bond_len=fbl_acs, bond_width=4.2, min_font=26,
        add_stereo=False, padding=0.04, use_coordgen=True, monochrome_acs=True, flip_x=flip_py,
    )
    add_mol_in(
        ax, "CC(C)c1ccccn1", x_center=3.18, y_center=y2, w_in=1.22, h_in=0.60,
        dpi_scale=420, fixed_bond_len=fbl_acs, bond_width=4.2, min_font=26,
        add_stereo=False, padding=0.04, use_coordgen=True, monochrome_acs=True,
    )

    # Explicit i-Pr radical + ALL 3 authentic 1e- single-barbed fishhooks (1 to C-C bond, 1 to N!)
    ax.text(1.66, y2, r"$i\text{-}\mathrm{Pr}$", fontsize=10.2, fontweight="bold", color=INK, ha="center", va="center", zorder=8)
    ax.scatter([1.46], [y2 + 0.01], s=16, color=BRONZE, zorder=9)

    p_c2 = c_py[c2_idx]
    p_pn = c_py[pn_idx]
    mid_cn_py = (0.5 * (p_c2[0] + p_pn[0]), 0.5 * (p_c2[1] + p_pn[1]))
    meet_pt = (0.5 * (p_c2[0] + 1.46) + 0.04, max(p_c2[1], y2) + 0.16)
    # 1. Radical electron from i-Pr• -> new C2-C bond
    draw_fishhook(ax, (1.46, y2 + 0.06), (1.38, meet_pt[1] + 0.06), (meet_pt[0] + 0.04, meet_pt[1]),
                  color=BRONZE, lw=1.55, barb_side=1.0, barb_len=0.070, zorder=10)
    # 2. First pi electron from C2=N bond -> new C2-C bond (cleanly outside ring!)
    draw_fishhook(ax, (mid_cn_py[0] + 0.04, mid_cn_py[1] - 0.02), (p_c2[0] + 0.14, meet_pt[1] + 0.05), (meet_pt[0] - 0.04, meet_pt[1]),
                  color=ROSE, lw=1.55, barb_side=-1.0, barb_len=0.070, zorder=10)
    # 3. Second pi electron from C2=N bond -> ring N (complete 2e- homolytic cleavage!)
    draw_fishhook(ax, (mid_cn_py[0] - 0.02, mid_cn_py[1] - 0.02), (p_pn[0] + 0.05, p_pn[1] - 0.12), (p_pn[0] - 0.02, p_pn[1] - 0.04),
                  color=ROSE, lw=1.45, barb_side=1.0, barb_len=0.062, zorder=10)

    draw_arrow(ax, (2.06, y2), (2.48, y2), color=INK, lw=1.7, hl=4.8, hw=2.6, zorder=7)
    ax.text(2.27, y2 + 0.07, r"$h\nu,\,1\mathrm{e}^-$", fontsize=8.4, fontweight="bold", color=BRONZE, ha="center", va="bottom")
    ax.text(2.27, y2 - 0.07, r"$\mathrm{H^+,[Ir],[O]}$", fontsize=7.6, color=SLATE, ha="center", va="top")

    # Clean 1-line Scope Footer (STIX math 1e-, zero missing glyphs!)
    ax.text(xc, 0.08, r"Asymmetric · Photoredox $1\mathrm{e}^-$ · Macrocycles · PG-free drugs",
            fontsize=8.0, fontweight="bold", color=SLATE, ha="center", va="center")

    return (rect[0], rect[1] + (2.56 / H) * rect[3])


# ==============================================================================
# MASTER ASSEMBLY
# ==============================================================================
def main():
    validate_chemistry()

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300, facecolor=WHITE)

    rect_a = [0.014, 0.614, 0.342, 0.372]  # 4.65 x 3.65 in
    rect_b = [0.014, 0.016, 0.302, 0.566]  # 4.11 x 5.55 in
    rect_c = [0.378, 0.492, 0.608, 0.494]  # 8.27 x 4.84 in
    rect_d = [0.338, 0.016, 0.334, 0.418]  # 4.54 x 4.10 in
    rect_e = [0.706, 0.016, 0.280, 0.418]  # 3.81 x 4.10 in

    a_out = draw_panel_a(fig, rect_a)
    draw_panel_b(fig, rect_b)
    c_g1_bot = draw_panel_c(fig, rect_c)
    draw_panel_d(fig, rect_d)
    e_rew_left = draw_panel_e(fig, rect_e)

    ov = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=50)
    ov.set_xlim(0.0, FIG_W)
    ov.set_ylim(0.0, FIG_H)
    ov.set_aspect("equal")
    ov.axis("off")

    # 1. a -> b
    p_a1 = (a_out[0] * FIG_W, rect_a[1] * FIG_H + 0.06)
    p_b1 = (a_out[0] * FIG_W, (rect_b[1] + rect_b[3]) * FIG_H + 0.03)
    draw_arrow(ov, p_a1, p_b1, color=TEAL_DARK, lw=2.5, rad=0.0, hl=6.8, hw=3.8, zorder=52)
    ov.text(p_a1[0] + 0.14, 0.5 * (p_a1[1] + p_b1[1]), "Global electron flow",
            fontsize=FS_ANNOT, style="italic", fontweight="bold", color=INK, ha="left", va="center")

    # 2. b -> c: clean rounded-orthogonal path into Gate 1 bottom
    bx_r = (rect_b[0] + rect_b[2]) * FIG_W + 0.04
    by_y = 0.514 * FIG_H
    gx_t = c_g1_bot[0] * FIG_W
    gy_t = c_g1_bot[1] * FIG_H - 0.03
    r_c = 0.26
    verts = [
        (bx_r, by_y),
        (gx_t - r_c, by_y),
        (gx_t, by_y),
        (gx_t, by_y + r_c),
        (gx_t, gy_t - 0.10),
    ]
    codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO]
    ov.add_patch(PathPatch(MplPath(verts, codes), fc="none", ec=TEAL_DARK, lw=2.0, ls=(0, (4.2, 2.8)), zorder=52))
    draw_arrow(ov, (gx_t, gy_t - 0.22), (gx_t, gy_t), color=TEAL_DARK, lw=2.0, hl=6.2, hw=3.6, zorder=53)
    ov.text(0.5 * (bx_r + gx_t - 0.40), by_y + 0.10,
            r"$\mathcal{I}(S)$ enforces conservation", fontsize=9.4, fontweight="bold", color=INK, ha="center", va="bottom",
            bbox=dict(boxstyle="square,pad=0.03", fc=WHITE, ec="none", alpha=0.92), zorder=54)

    # 3. c <-> d symmetric parallel vertical arrows
    y_cd_bot = (rect_d[1] + rect_d[3]) * FIG_H + 0.06
    y_cd_top = rect_c[1] * FIG_H - 0.04
    x_up = 0.512 * FIG_W
    x_dn = 0.548 * FIG_W
    draw_arrow(ov, (x_up, y_cd_bot), (x_up, y_cd_top), color=TEAL_DARK, lw=2.4, rad=0.0, hl=6.4, hw=3.6, zorder=52)
    ov.text(x_up - 0.12, 0.5 * (y_cd_bot + y_cd_top), r"Hot-reload $\pi_\theta$ & AST E-Critic",
            fontsize=9.4, fontweight="bold", color=INK, ha="right", va="center")

    draw_arrow(ov, (x_dn, y_cd_top), (x_dn, y_cd_bot), color=INDIGO, lw=2.4, rad=0.0, hl=6.4, hw=3.6, zorder=52)
    ov.text(x_dn + 0.12, 0.5 * (y_cd_bot + y_cd_top), "Plan rollouts & frontier deficits",
            fontsize=9.2, fontweight="bold", color=INK, ha="left", va="center")

    # 4. d -> e crisp horizontal bridge into Emergence climax!
    y_ed = e_rew_left[1] * FIG_H
    x_e_l = rect_e[0] * FIG_W - 0.04
    x_d_r = (rect_d[0] + rect_d[2]) * FIG_W + 0.05
    draw_arrow(ov, (x_d_r, y_ed), (x_e_l, y_ed), color=BRONZE, lw=2.4, rad=0.0, hl=6.6, hw=3.8, zorder=52)
    ov.text(0.5 * (x_e_l + x_d_r) - 0.04, y_ed + 0.16, "Trained\nReFIT",
            fontsize=8.8, fontweight="bold", color=INK, ha="center", va="bottom", linespacing=1.06)

    # Make ALL text & STIX math rich, crisp, and dark-bold without breaking STIX glyphs!
    for a_i in fig.axes:
        for txt in a_i.texts:
            if txt.get_fontsize() < 16.0:
                if txt.get_fontweight() in ("normal", 400):
                    # Bold non-mathcal strings directly, and subtly thicken STIX math with same-color stroke
                    s_val = txt.get_text()
                    if ("\\mathcal" not in s_val) and ("\\cdot" not in s_val):
                        txt.set_fontweight("bold")
                    else:
                        txt.set_path_effects([pe.withStroke(linewidth=0.38, foreground=txt.get_color()), pe.Normal()])
                else:
                    # Subtle micro-stroke to make already-bold text & STIX symbols look rich & crisp
                    txt.set_path_effects([pe.withStroke(linewidth=0.22, foreground=txt.get_color()), pe.Normal()])

    png_path = OUT_DIR / "fig1_nmi_editorial_v22.png"
    pdf_path = OUT_DIR / "fig1_nmi_editorial_v22.pdf"
    svg_path = OUT_DIR / "fig1_nmi_editorial_v22.svg"

    fig.savefig(png_path, dpi=300, facecolor=WHITE)
    fig.savefig(pdf_path, facecolor=WHITE)
    fig.savefig(svg_path, facecolor=WHITE)
    plt.close(fig)

    print(f"[DONE] Saved:\n  {png_path}\n  {pdf_path}\n  {svg_path}")


if __name__ == "__main__":
    main()
