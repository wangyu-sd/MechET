#!/usr/bin/env python3
"""
Render & prepare the 3 L1 matte-3D scientific editorial PNG assets for
Retro-E-Plan Figure 1 (v10, Nature Machine Intelligence):

  1. asset_c_triple_gate_planes.png : Cleaned, tightly cropped, pure-white-to-alpha
     RGBA conversion of the verified Nano Banana isometric 3-plane sieve.
  2. asset_d_reward_manifold_3d.png : High-res matte-ceramic 3D scalar reward
     manifold with exact 3D->2D projected anchor coordinates (asset_d_coords.json).
  3. asset_e_fukui_ts_barrier.png   : High-res matte-ceramic 3D dual-pathway TS
     energy ribbons + analytical 3D Fukui HOMO-LUMO orbital lobes with exact
     anchor coordinates (asset_e_coords.json).

All outputs are written strictly to Ceph shared storage under:
  /aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig1_assets_v10/
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, LinearSegmentedColormap
from mpl_toolkits.mplot3d import proj3d
import numpy as np
from PIL import Image

OUT_DIR = Path(
    "/aaa/fionafyang/buddy1/whaleywang/MechET/outputs/diagnostics/nmi_fig1_assets_v10"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

RAW_ASSET_C = Path(
    "/root/.gemini/antigravity-cli/brain/216e4a5f-7085-47d6-b8c3-ace40ca8e761/"
    "asset_c_triple_gate_planes_v2_1797420926882.jpg"
)

# Locked NMI Morandi Palette
DEEP_TEAL = "#145A6C"
MID_TEAL = "#3B889B"
SOFT_TEAL = "#D8EAF0"
ROSE = "#BC5458"
SOFT_ROSE = "#F6DFE0"
INDIGO = "#4B64A0"
SOFT_INDIGO = "#E2E8F5"
BRONZE = "#9A692C"
ALABASTER = "#F3F6F8"


def prepare_asset_c() -> dict:
    """Convert raw JPG of isometric triple-gate planes to crisp RGBA PNG on Ceph."""
    img = Image.open(RAW_ASSET_C).convert("RGB")
    arr = np.asarray(img, dtype=np.float32)

    # Identify near-white background (JPG compression leaves ~249-255 white)
    dist_white = np.max(255.0 - arr, axis=2)
    mask = dist_white > 10.0

    # Tight bounding box with tiny clean padding
    ys, xs = np.where(mask)
    y0, y1 = max(0, int(ys.min()) - 8), min(arr.shape[0], int(ys.max()) + 9)
    x0, x1 = max(0, int(xs.min()) - 8), min(arr.shape[1], int(xs.max()) + 9)

    crop = arr[y0:y1, x0:x1]
    crop_dist = dist_white[y0:y1, x0:x1]

    # Clean white background to exact transparent alpha (keeping pale translucent fills!)
    # Anything with max(255-RGB) <= 7 becomes alpha=0; smooth ramp 7..16 -> 0..255
    alpha = np.clip((crop_dist - 6.0) / 10.0, 0.0, 1.0) * 255.0
    # Boost alpha slightly inside the planes so translucent fills stay crisp on white
    rgba = np.dstack([crop, alpha]).astype(np.uint8)

    out_path = OUT_DIR / "asset_c_triple_gate_planes.png"
    Image.fromarray(rgba, mode="RGBA").save(out_path)

    # Measure exact horizontal centers of the 3 planes (normalized 0..1 of cropped width)
    col_energy = (crop_dist > 14.0).mean(axis=0)
    active = col_energy > 0.08
    # Find contiguous segments
    edges = np.diff(active.astype(int))
    starts = np.where(edges == 1)[0] + 1
    ends = np.where(edges == -1)[0] + 1
    if active[0]:
        starts = np.r_[0, starts]
    if active[-1]:
        ends = np.r_[ends, len(active)]

    w = crop.shape[1]
    planes = []
    for s, e in zip(starts, ends):
        if (e - s) > w * 0.08:
            planes.append({
                "x_left": float(s / w),
                "x_center": float(0.5 * (s + e) / w),
                "x_right": float(e / w),
            })

    meta = {
        "path": str(out_path),
        "width_px": int(crop.shape[1]),
        "height_px": int(crop.shape[0]),
        "aspect": float(crop.shape[1] / crop.shape[0]),
        "planes": planes,
    }
    (OUT_DIR / "asset_c_coords.json").write_text(json.dumps(meta, indent=2))
    print(f"[Asset C] Saved {out_path} ({crop.shape[1]}x{crop.shape[0]}), planes={[round(p['x_center'], 3) for p in planes]}")
    return meta


def _project_3d_to_fig_uv(ax, fig, pts_3d):
    """Project 3D data points (N, 3) to normalized image (u, v) where u=0..1 left->right, v=0..1 bottom->top."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    w_px, h_px = fig.canvas.get_width_height()
    uvs = []
    for x, y, z in pts_3d:
        x2, y2, _ = proj3d.proj_transform(x, y, z, ax.get_proj())
        disp_x, disp_y = ax.transData.transform((x2, y2))
        uvs.append([float(disp_x / w_px), float(disp_y / h_px)])
    return uvs


def render_asset_d_reward_manifold() -> dict:
    """Render matte-ceramic 3D scalar reward manifold PNG + exact projected anchor coords."""
    fig = plt.figure(figsize=(6.0, 5.1), dpi=300)
    fig.patch.set_alpha(0.0)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor((1, 1, 1, 0))
    ax.patch.set_alpha(0.0)

    # High-resolution smooth grid
    n = 160
    x = np.linspace(-1.0, 1.0, n)
    y = np.linspace(-1.0, 1.0, n)
    X, Y = np.meshgrid(x, y)

    # Analytical scalar reward manifold:
    # - Suppressed dusty-rose Shortcut mound at (-0.42, -0.35): noticeably low & damped
    # - Prominent deep-teal Clean global peak at (+0.42, +0.36): tall & sweeping
    # - Gentle diagonal ridge connecting them
    z_shortcut = 0.28 * np.exp(-((X + 0.42) ** 2 / 0.14 + (Y + 0.36) ** 2 / 0.15))
    z_clean = 1.05 * np.exp(-((X - 0.42) ** 2 / 0.22 + (Y - 0.36) ** 2 / 0.24))
    z_saddle = 0.16 * np.exp(-((X - Y) ** 2 / 0.16 + (X + Y) ** 2 / 1.10))
    Z = 0.05 + z_shortcut + z_clean + z_saddle

    # Semantic color scalar: negative near Shortcut (-1 -> dusty rose),
    # neutral alabaster/slate in valley/saddle (0), positive near Clean peak (+1 -> deep teal)
    c_rose = np.exp(-((X + 0.42) ** 2 / 0.19 + (Y + 0.36) ** 2 / 0.19))
    c_teal = np.exp(-((X - 0.42) ** 2 / 0.34 + (Y - 0.36) ** 2 / 0.36))
    C_val = np.clip(0.5 + 0.50 * c_teal - 0.48 * c_rose, 0.0, 1.0)

    cmap = LinearSegmentedColormap.from_list(
        "nmi_manifold",
        [
            (0.00, "#B84D52"),  # muted dusty rose crest
            (0.24, "#E9C8CA"),  # soft rose slope
            (0.46, "#F1F4F7"),  # alabaster valley
            (0.56, "#DCE5EE"),  # cool slate saddle
            (0.76, "#4A95A6"),  # mid teal slope
            (1.00, "#145A6C"),  # deep petrol teal summit
        ],
    )

    # Soft matte-ceramic top-left lighting (zero harsh specular glare)
    ls = LightSource(azdeg=315, altdeg=46)
    rgb = cmap(C_val)
    shaded = ls.shade_rgb(rgb[..., :3], Z, vert_exag=1.35, blend_mode="soft", fraction=0.65)
    # Mix gently with unshaded for soft velvety porcelain look
    facecolors = np.clip(0.78 * shaded + 0.22 * rgb[..., :3], 0.0, 1.0)
    facecolors_rgba = np.dstack([facecolors, np.ones_like(Z)])

    ax.plot_surface(
        X, Y, Z,
        facecolors=facecolors_rgba,
        rstride=1, cstride=1,
        linewidth=0.0,
        antialiased=False,
        shade=False,
    )

    # Ultra-fine low-contrast topographic iso-contour lines lifted slightly above surface
    levels = np.linspace(0.14, 1.05, 11)
    ax.contour(
        X, Y, Z + 0.006,
        levels=levels,
        colors=["#111827"],
        linewidths=0.45,
        alpha=0.22,
    )

    # Subtle matte surface coordinate mesh lines (every 20th grid line)
    for idx in range(0, n, 20):
        ax.plot(X[idx, :], Y[idx, :], Z[idx, :] + 0.004, color="#111827", lw=0.32, alpha=0.11)
        ax.plot(X[:, idx], Y[:, idx], Z[:, idx] + 0.004, color="#111827", lw=0.32, alpha=0.11)

    # Crisp paper-thin perimeter rim along all 4 edges
    rim_kw = dict(color="#475569", lw=0.85, alpha=0.55)
    ax.plot(X[0, :], Y[0, :], Z[0, :] + 0.005, **rim_kw)
    ax.plot(X[-1, :], Y[-1, :], Z[-1, :] + 0.005, **rim_kw)
    ax.plot(X[:, 0], Y[:, 0], Z[:, 0] + 0.005, **rim_kw)
    ax.plot(X[:, -1], Y[:, -1], Z[:, -1] + 0.005, **rim_kw)

    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_zlim(0.0, 1.28)
    ax.set_box_aspect((1.0, 1.0, 0.56))
    ax.view_init(elev=30, azim=-136)
    ax.set_axis_off()
    plt.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)

    # Compute exact projected 2D coordinates before saving
    def z_at(xv, yv):
        zs = 0.28 * np.exp(-((xv + 0.42) ** 2 / 0.14 + (yv + 0.36) ** 2 / 0.15))
        zc = 1.05 * np.exp(-((xv - 0.42) ** 2 / 0.22 + (yv - 0.36) ** 2 / 0.24))
        zd = 0.16 * np.exp(-((xv - yv) ** 2 / 0.16 + (xv + yv) ** 2 / 1.10))
        return float(0.05 + zs + zc + zd)

    # Smooth policy ascent trajectory from Shortcut flank -> saddle -> Clean summit
    t = np.linspace(0.0, 1.0, 40)
    tx = -0.34 + 0.76 * t - 0.12 * np.sin(np.pi * t)
    ty = -0.28 + 0.64 * t + 0.14 * np.sin(np.pi * t)
    tz = np.array([z_at(xi, yi) + 0.025 for xi, yi in zip(tx, ty)])

    key_pts = [
        (-0.42, -0.36, z_at(-0.42, -0.36)),        # 0: shortcut_crest
        (0.42, 0.36, z_at(0.42, 0.36)),            # 1: clean_summit
        (-1.0, -1.0, z_at(-1.0, -1.0)),            # 2: corner_front
        (1.0, -1.0, z_at(1.0, -1.0)),              # 3: corner_right
        (-1.0, 1.0, z_at(-1.0, 1.0)),              # 4: corner_left
        (-0.42, -0.36, z_at(-0.42, -0.36) + 0.28), # 5: shortcut_ghost_top
    ]
    all_uv = _project_3d_to_fig_uv(ax, fig, key_pts + list(zip(tx, ty, tz)))
    key_uv = all_uv[:6]
    traj_uv = all_uv[6:]

    raw_path = OUT_DIR / "_tmp_asset_d.png"
    fig.savefig(raw_path, dpi=300, transparent=True)
    plt.close(fig)

    # Tightly crop transparent margins and remap (u, v) coordinates!
    im = Image.open(raw_path).convert("RGBA")
    arr = np.asarray(im)
    ys, xs = np.where(arr[..., 3] > 8)
    h_full, w_full = arr.shape[:2]
    pad = 16
    x0, x1 = max(0, int(xs.min()) - pad), min(w_full, int(xs.max()) + pad)
    y0, y1 = max(0, int(ys.min()) - pad), min(h_full, int(ys.max()) + pad)
    cropped = im.crop((x0, y0, x1, y1))
    out_path = OUT_DIR / "asset_d_reward_manifold_3d.png"
    cropped.save(out_path)
    raw_path.unlink(missing_ok=True)

    cw, ch = x1 - x0, y1 - y0
    def remap(uv):
        # uv is (u_left_to_right, v_bottom_to_top) in full image
        px = uv[0] * w_full
        py_top = (1.0 - uv[1]) * h_full
        new_u = (px - x0) / cw
        new_v = 1.0 - (py_top - y0) / ch
        return [float(new_u), float(new_v)]

    meta = {
        "path": str(out_path),
        "width_px": int(cw),
        "height_px": int(ch),
        "aspect": float(cw / ch),
        "shortcut_crest": remap(key_uv[0]),
        "clean_summit": remap(key_uv[1]),
        "corner_front": remap(key_uv[2]),
        "corner_right": remap(key_uv[3]),
        "corner_left": remap(key_uv[4]),
        "shortcut_ghost_top": remap(key_uv[5]),
        "trajectory_uv": [remap(p) for p in traj_uv],
    }
    (OUT_DIR / "asset_d_coords.json").write_text(json.dumps(meta, indent=2))
    print(f"[Asset D] Saved {out_path} ({cw}x{ch})")
    return meta


def _plot_orbital_lobe(ax, center, axis_vec, scale, color_hex, alpha=0.92, ls=None):
    """Plot a smooth 3D teardrop p-orbital lobe r(theta) = scale * cos^2(theta) with matte shading."""
    u = np.linspace(0, 2 * np.pi, 48)
    v = np.linspace(0, np.pi / 2, 36)
    U, V = np.meshgrid(u, v)

    # Teardrop lobe along +z
    r = scale * (np.cos(V) ** 1.65)
    xl = r * np.sin(V) * np.cos(U) * 0.72
    yl = r * np.sin(V) * np.sin(U) * 0.72
    zl = r * np.cos(V)

    # Rotate +z to axis_vec
    a = np.asarray(axis_vec, dtype=float)
    a = a / np.linalg.norm(a)
    z0 = np.array([0.0, 0.0, 1.0])
    cross = np.cross(z0, a)
    dot = float(np.dot(z0, a))
    if np.linalg.norm(cross) < 1e-6:
        R = np.eye(3) if dot > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        k = cross / np.linalg.norm(cross)
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        ang = np.arccos(np.clip(dot, -1.0, 1.0))
        R = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)

    pts = np.stack([xl, yl, zl], axis=-1) @ R.T
    X = pts[..., 0] + center[0]
    Y = pts[..., 1] + center[1]
    Z = pts[..., 2] + center[2]

    # Matte porcelain Lambertian shading using surface normals
    dXu, dXv = np.gradient(X)
    dYu, dYv = np.gradient(Y)
    dZu, dZv = np.gradient(Z)
    nx = dYu * dZv - dZu * dYv
    ny = dZu * dXv - dXu * dZv
    nz = dXu * dYv - dYu * dXv
    norm = np.sqrt(nx**2 + ny**2 + nz**2) + 1e-9
    nx, ny, nz = nx / norm, ny / norm, nz / norm

    # Upper-left soft studio light
    light = np.array([-0.52, -0.45, 0.72])
    light /= np.linalg.norm(light)
    ndotl = np.clip(np.abs(nx * light[0] + ny * light[1] + nz * light[2]), 0.0, 1.0)
    # Soft velvety ceramic ramp (ambient 0.56 + diffuse 0.44)
    lum = 0.54 + 0.46 * ndotl

    base_rgb = np.array(matplotlib.colors.to_rgb(color_hex))
    # Gentle pastel highlight toward white without harsh specular glare
    fc = np.clip(base_rgb * (0.65 + 0.50 * lum[..., None]) + 0.14 * (lum[..., None] ** 2), 0.0, 1.0)
    fc_rgba = np.dstack([fc, np.full_like(Z, alpha)])

    ax.plot_surface(
        X, Y, Z,
        facecolors=fc_rgba,
        rstride=1, cstride=1,
        linewidth=0.0,
        antialiased=False,
        shade=False,
    )


def render_asset_e_fukui_ts_barrier() -> dict:
    """Render matte-ceramic 3D dual-pathway TS barrier ribbons + Fukui HOMO-LUMO orbital lobes."""
    fig = plt.figure(figsize=(6.8, 3.8), dpi=300)
    fig.patch.set_alpha(0.0)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor((1, 1, 1, 0))
    ax.patch.set_alpha(0.0)

    ls = LightSource(azdeg=315, altdeg=48)

    # Reaction coordinate s in [0, 1]
    s = np.linspace(0.0, 1.0, 160)

    # 1. Higher disfavored pathway (back ribbon, dusty rose, semi-translucent matte)
    w_back = np.linspace(0.20, 0.56, 24)
    S_b, W_b = np.meshgrid(s, w_back)
    Z_back = (
        0.16
        + 0.78 * np.exp(-((S_b - 0.48) / 0.175) ** 2)
        - 0.05 * S_b
        + 0.015 * np.sin(np.pi * (W_b - 0.20) / 0.36)
    )
    cmap_rose = LinearSegmentedColormap.from_list("ts_rose", ["#E8C2C4", "#BC5458", "#9E3E43"])
    c_b = np.clip((Z_back - 0.10) / 0.85, 0.0, 1.0)
    rgb_b = cmap_rose(c_b)[..., :3]
    sh_b = ls.shade_rgb(rgb_b, Z_back, vert_exag=1.2, blend_mode="soft", fraction=0.55)
    fc_b = np.dstack([np.clip(0.75 * sh_b + 0.25 * rgb_b, 0, 1), np.full_like(Z_back, 0.76)])
    ax.plot_surface(S_b, W_b, Z_back, facecolors=fc_b, rstride=1, cstride=1, lw=0.0, antialiased=False, shade=False)
    # Crisp front/back edges on rose ribbon
    ax.plot(s, np.full_like(s, 0.20), Z_back[0, :] + 0.004, color="#BC5458", lw=1.1, alpha=0.85)
    ax.plot(s, np.full_like(s, 0.56), Z_back[-1, :] + 0.004, color="#BC5458", lw=0.7, alpha=0.45)

    # 2. Lower favored pathway (front ribbon, deep teal -> mid teal, rich matte ceramic)
    w_front = np.linspace(-0.28, 0.08, 24)
    S_f, W_f = np.meshgrid(s, w_front)
    Z_front = (
        0.16
        + 0.44 * np.exp(-((S_f - 0.48) / 0.19) ** 2)
        - 0.14 * S_f
        + 0.015 * np.sin(np.pi * (W_f + 0.28) / 0.36)
    )
    cmap_teal = LinearSegmentedColormap.from_list("ts_teal", ["#7DB6C4", "#3B889B", "#145A6C"])
    c_f = np.clip((Z_front - 0.02) / 0.60, 0.0, 1.0)
    rgb_f = cmap_teal(c_f)[..., :3]
    sh_f = ls.shade_rgb(rgb_f, Z_front, vert_exag=1.3, blend_mode="soft", fraction=0.60)
    fc_f = np.dstack([np.clip(0.76 * sh_f + 0.24 * rgb_f, 0, 1), np.full_like(Z_front, 0.96)])
    ax.plot_surface(S_f, W_f, Z_front, facecolors=fc_f, rstride=1, cstride=1, lw=0.0, antialiased=False, shade=False)
    ax.plot(s, np.full_like(s, -0.28), Z_front[0, :] + 0.004, color="#145A6C", lw=1.35, alpha=0.95)
    ax.plot(s, np.full_like(s, 0.08), Z_front[-1, :] + 0.004, color="#145A6C", lw=0.75, alpha=0.55)

    # 3. Sculptural 3D Fukui HOMO-LUMO frontier orbital lobes hovering cleanly above the central TS saddle
    # Pair 1 (left-center, constructive in-phase bonding overlap above favored teal saddle)
    _plot_orbital_lobe(ax, center=(0.35, -0.06, 1.24), axis_vec=(0.55, 0.0, 0.84), scale=0.26, color_hex=DEEP_TEAL, alpha=0.94)
    _plot_orbital_lobe(ax, center=(0.35, -0.06, 1.24), axis_vec=(-0.55, 0.0, -0.84), scale=0.20, color_hex=INDIGO, alpha=0.84)

    # Pair 2 (center-right, aligned constructive lobe pairing with Pair 1)
    _plot_orbital_lobe(ax, center=(0.58, -0.06, 1.24), axis_vec=(-0.55, 0.0, 0.84), scale=0.26, color_hex=MID_TEAL, alpha=0.94)
    _plot_orbital_lobe(ax, center=(0.58, -0.06, 1.24), axis_vec=(0.55, 0.0, -0.84), scale=0.20, color_hex=ROSE, alpha=0.80)

    # Subtle nodal-plane atoms (tiny charcoal spheres at orbital centers)
    ax.scatter([0.35, 0.58], [-0.06, -0.06], [1.24, 1.24], s=32, color="#111827", depthshade=False, zorder=10)

    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.36, 0.64)
    ax.set_zlim(-0.02, 1.56)
    ax.set_box_aspect((1.55, 0.72, 0.82))
    ax.view_init(elev=17, azim=-82)
    ax.set_axis_off()
    plt.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)

    # Project key anchor points for L2/L3 vector overlays
    z_f_peak = float(0.16 + 0.44 - 0.14 * 0.48 + 0.015)
    z_b_peak = float(0.16 + 0.78 - 0.05 * 0.48 + 0.015)
    key_pts = [
        (0.48, -0.10, z_f_peak),  # 0: teal_crest
        (0.48, 0.38, z_b_peak),   # 1: rose_crest
        (0.02, -0.10, 0.16),      # 2: reactant_R
        (0.96, -0.10, 0.03),      # 3: product_P
        (0.465, -0.06, 1.24),     # 4: orbital_center
    ]
    key_uv = _project_3d_to_fig_uv(ax, fig, key_pts)

    raw_path = OUT_DIR / "_tmp_asset_e.png"
    fig.savefig(raw_path, dpi=300, transparent=True)
    plt.close(fig)

    im = Image.open(raw_path).convert("RGBA")
    arr = np.asarray(im)
    ys, xs = np.where(arr[..., 3] > 8)
    h_full, w_full = arr.shape[:2]
    pad = 12
    x0, x1 = max(0, int(xs.min()) - pad), min(w_full, int(xs.max()) + pad)
    y0, y1 = max(0, int(ys.min()) - pad), min(h_full, int(ys.max()) + pad)
    cropped = im.crop((x0, y0, x1, y1))
    out_path = OUT_DIR / "asset_e_fukui_ts_barrier.png"
    cropped.save(out_path)
    raw_path.unlink(missing_ok=True)

    cw, ch = x1 - x0, y1 - y0
    def remap(uv):
        px = uv[0] * w_full
        py_top = (1.0 - uv[1]) * h_full
        return [float((px - x0) / cw), float(1.0 - (py_top - y0) / ch)]

    meta = {
        "path": str(out_path),
        "width_px": int(cw),
        "height_px": int(ch),
        "aspect": float(cw / ch),
        "teal_crest": remap(key_uv[0]),
        "rose_crest": remap(key_uv[1]),
        "reactant_R": remap(key_uv[2]),
        "product_P": remap(key_uv[3]),
        "orbital_center": remap(key_uv[4]),
    }
    (OUT_DIR / "asset_e_coords.json").write_text(json.dumps(meta, indent=2))
    print(f"[Asset E] Saved {out_path} ({cw}x{ch})")
    return meta


if __name__ == "__main__":
    prepare_asset_c()
    render_asset_d_reward_manifold()
    render_asset_e_fukui_ts_barrier()
    print("[ALL L1 ASSETS READY]")
