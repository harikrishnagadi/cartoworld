#!/usr/bin/env python3
"""
render_proxy_25d.py
===================
Decomposed 2.5D Cartographic Proxy Renderer for Option A (Cosmos-Transfer2.5 ControlNet on SWM):
  - ZERO fake OSM road widths / ZERO fake curbs!
  - ZERO flat-pancake tree canopies!
  - Ground Plane (z = 0): Cloud-free high-res Aerial Orthophoto (Esri Clarity z=19 / DOP20)
    with building footprints & detected tall tree canopies masked out and cleanly ground-filled,
    giving pixel-exact road widths, 4-lane vs 2-lane layouts, yellow/white lane markings,
    real curbs, sidewalks, and flat lawns directly in camera space!
  - Vertical 3D Buildings (z > 0): Exact z-buffered 3D OSM building wall shells shaded by
    surface normal + subtle aerial tint.
  - Vertical 3D Tree Canopies (z > 0): Detected overhead canopy clusters lifted into shaded
    3D volumetric ellipsoids + trunks, z-buffered against ground & 3D buildings.
"""
from __future__ import annotations

import math
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

CLARITY_TILE_URL = "https://clarity.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"


def clip_poly_near(pts_cam: np.ndarray, z_near: float = 0.6) -> np.ndarray:
    out = []
    n = len(pts_cam)
    for i in range(n):
        a = pts_cam[i]
        b = pts_cam[(i + 1) % n]
        da, db = a[2] - z_near, b[2] - z_near
        if da >= 0:
            out.append(a)
        if (da >= 0) != (db >= 0):
            t = da / (da - db + 1e-12)
            out.append(a + t * (b - a))
    if len(out) < 3:
        return np.zeros((0, 3), dtype=np.float32)
    return np.stack(out, axis=0)


def _proj_xy(pts_cam: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    u = fx * (pts_cam[:, 0] / pts_cam[:, 2]) + cx
    v = fy * (pts_cam[:, 1] / pts_cam[:, 2]) + cy
    return np.stack([u, v], axis=1)


def fetch_clarity_mosaic_enu(
    e_c: float,
    n_c: float,
    half_s: float,
    enu_to_ll_fn,
    ll_to_tile_f_fn,
    tile_dir: Path,
    z: int = 19,
    bev_px: int = 1280,
) -> np.ndarray:
    """Downloads & crops a cloud-free Esri Clarity z=19 (or z=18) orthophoto aligned to [e_c-half_s, e_c+half_s]."""
    tile_dir.mkdir(parents=True, exist_ok=True)
    lats_c, lons_c = enu_to_ll_fn(
        np.array([e_c - half_s, e_c + half_s, e_c - half_s, e_c + half_s]),
        np.array([n_c - half_s, n_c - half_s, n_c + half_s, n_c + half_s]),
    )
    xf_c, yf_c = ll_to_tile_f_fn(lats_c, lons_c, z)
    tx0, tx1 = int(math.floor(xf_c.min())), int(math.floor(xf_c.max()))
    ty0, ty1 = int(math.floor(yf_c.min())), int(math.floor(yf_c.max()))
    coords = [(tx, ty) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]

    def dl_one(xy):
        tx, ty = xy
        fp = tile_dir / f"clarity_{z}_{tx}_{ty}.jpg"
        if fp.exists() and fp.stat().st_size > 1000:
            return True
        u = CLARITY_TILE_URL.format(z=z, y=ty, x=tx)
        req = urllib.request.Request(u, headers={"User-Agent": "TUM-CartoSWM-v3/1.0"})
        for att in range(4):
            try:
                data = urllib.request.urlopen(req, timeout=20).read()
                if len(data) > 1000:
                    fp.write_bytes(data)
                    return True
            except Exception:
                if att == 3:
                    return False
                time.sleep(0.35 * (att + 1))
        return False

    with ThreadPoolExecutor(max_workers=24) as ex:
        list(ex.map(dl_one, coords))

    mosaic = np.zeros(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256, 3), dtype=np.uint8)
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            bgr = cv2.imread(str(tile_dir / f"clarity_{z}_{tx}_{ty}.jpg"), cv2.IMREAD_COLOR)
            if bgr is not None:
                mosaic[(ty - ty0) * 256 : (ty - ty0 + 1) * 256, (tx - tx0) * 256 : (tx - tx0 + 1) * 256] = bgr[:, :, ::-1]

    ee = np.linspace(e_c - half_s, e_c + half_s, bev_px, dtype=np.float64)
    nn = np.linspace(n_c + half_s, n_c - half_s, bev_px, dtype=np.float64)
    EE, NN = np.meshgrid(ee, nn)
    lats, lons = enu_to_ll_fn(EE, NN)
    xf, yf = ll_to_tile_f_fn(lats, lons, z)
    bev = cv2.remap(
        mosaic,
        ((xf - tx0) * 256.0).astype(np.float32),
        ((yf - ty0) * 256.0).astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return bev


def decompose_bev_ground_and_trees(
    bev_rgb: np.ndarray,
    buildings: List[dict],
    e_c: float,
    n_c: float,
    half_s: float,
) -> Tuple[np.ndarray, List[dict], np.ndarray, np.ndarray]:
    """
    Decomposes an overhead orthophoto into:
      1. `bev_ground_clean`: z=0 ground orthophoto with building footprints & tall tree canopies
         cleanly ground-filled (preserving razor-sharp asphalt, lane markings, curbs, sidewalks, lawns!).
      2. `trees_3d`: list of detected 3D tree canopy ellipsoids `{e, n, rx, ry, h_base, h_top, color}`.
      3. `bldg_mask_bev`, `canopy_mask_bev`: uint8 debug/QA masks.
    """
    H, W = bev_rgb.shape[:2]
    m_per_px = (2.0 * half_s) / float(W)

    def enu_to_px(pts: np.ndarray) -> np.ndarray:
        u = ((pts[:, 0] - (e_c - half_s)) / (2.0 * half_s)) * (W - 1)
        v = (((n_c + half_s) - pts[:, 1]) / (2.0 * half_s)) * (H - 1)
        return np.stack([u, v], axis=1).astype(np.int32)

    # 1) Building footprint mask on BEV (slightly dilated to remove roof eave/shadow bleed on z=0)
    bldg_mask = np.zeros((H, W), dtype=np.uint8)
    for b in buildings:
        if abs(b["cx"] - e_c) > half_s + 25.0 or abs(b["cy"] - n_c) > half_s + 25.0:
            continue
        poly_px = enu_to_px(b["pts"])
        cv2.fillPoly(bldg_mask, [poly_px], 255)
    k_dil = max(3, int(round(1.2 / m_per_px)) | 1)
    bldg_mask_dil = cv2.dilate(bldg_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dil, k_dil)))

    # 2) Separate tall 3D tree canopies from flat grass & asphalt on BEV
    # Tall trees in Clarity orthophotos exhibit:
    #   - dark-to-medium green foliage chromaticity (ExG > 4 or G >= R & G >= B with greenish hue)
    #   - lower luminance (canopy self-shadowing) OR strong local texture variance vs smooth lawns
    rgb_f = bev_rgb.astype(np.float32)
    R, G, B = rgb_f[:, :, 0], rgb_f[:, :, 1], rgb_f[:, :, 2]
    hsv = cv2.cvtColor(bev_rgb, cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    gray = cv2.cvtColor(bev_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    # Local std-dev (texture roughness of tree crowns vs smooth flat grass/asphalt)
    k_tex = max(5, int(round(2.4 / m_per_px)) | 1)
    mean_g = cv2.GaussianBlur(gray, (k_tex, k_tex), 0)
    sq_g = cv2.GaussianBlur(gray * gray, (k_tex, k_tex), 0)
    local_std = np.sqrt(np.maximum(sq_g - mean_g * mean_g, 0.0))

    exg = 2.0 * G - R - B
    is_veg_hue = (hue >= 22) & (hue <= 98) & (sat >= 24) & (exg > 5.0)
    # Dark dense tree foliage OR medium textured tree crowns (exclude bright smooth lawns: val>135 & std<14)
    is_tree_px = is_veg_hue & ((val < 112) | ((val < 155) & (local_std > 13.5)))
    is_tree_px = is_tree_px & (bldg_mask_dil == 0)

    canopy_mask = (is_tree_px.astype(np.uint8)) * 255
    k_open = max(3, int(round(1.2 / m_per_px)) | 1)
    k_close = max(5, int(round(2.0 / m_per_px)) | 1)
    canopy_mask = cv2.morphologyEx(canopy_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open)))
    canopy_mask = cv2.morphologyEx(canopy_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)))

    # 3) Extract individual 3D tree canopy ellipsoids via distance-transform peaks so big groves split cleanly!
    trees_3d: List[dict] = []
    dist = cv2.distanceTransform(canopy_mask, cv2.DIST_L2, 5) * m_per_px
    # Find local maxima of distance transform with spacing >= 4.5 m
    k_pk = max(5, int(round(5.5 / m_per_px)) | 1)
    dist_dil = cv2.dilate(dist, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_pk, k_pk)))
    peaks = (dist >= dist_dil - 1e-4) & (dist >= 1.55)
    py_arr, px_arr = np.where(peaks)

    # Sort largest canopies first and non-max suppress overlapping spheres
    order = np.argsort(-dist[py_arr, px_arr])
    kept = []
    for idx in order:
        py, px = int(py_arr[idx]), int(px_arr[idx])
        r_m = float(np.clip(dist[py, px] * 1.18, 1.8, 7.5))
        e_t = (e_c - half_s) + (px / float(W - 1)) * (2.0 * half_s)
        n_t = (n_c + half_s) - (py / float(H - 1)) * (2.0 * half_s)
        if any((e_t - ke) ** 2 + (n_t - kn) ** 2 < (0.62 * (r_m + kr)) ** 2 for ke, kn, kr in kept):
            continue
        kept.append((e_t, n_t, r_m))
        # Sample crown foliage color from orthophoto patch
        r_px = max(2, int(round(r_m / m_per_px * 0.6)))
        patch = bev_rgb[max(0, py - r_px) : min(H, py + r_px + 1), max(0, px - r_px) : min(W, px + r_px + 1)]
        col = np.median(patch.reshape(-1, 3), axis=0) if patch.size else np.array([58.0, 92.0, 48.0])
        # Slightly brighten shadowed overhead green to natural eye-level foliage tone
        col = np.clip(col * 1.18 + np.array([4.0, 12.0, 2.0]), 28.0, 175.0)
        h_top = float(np.clip(3.2 + 1.35 * r_m, 4.8, 13.0))
        h_base = float(np.clip(0.28 * h_top, 1.6, 3.4))
        trees_3d.append({
            "e": float(e_t),
            "n": float(n_t),
            "r": float(r_m),
            "h_base": h_base,
            "h_top": h_top,
            "color": col.astype(np.float32),
        })

    # 4) Clean z=0 ground orthophoto: smoothly inpaint building footprints + tree footprints
    #    (downscale 2x for fast clean Telea inpaint, then composite ONLY on masked pixels so roads stay 100% sharp!)
    elev_mask = cv2.bitwise_or(bldg_mask_dil, cv2.dilate(canopy_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))))
    s_w, s_h = W // 2, H // 2
    bev_small = cv2.resize(bev_rgb, (s_w, s_h), interpolation=cv2.INTER_AREA)
    m_small = cv2.resize(elev_mask, (s_w, s_h), interpolation=cv2.INTER_NEAREST)
    inpainted_small = cv2.inpaint(bev_small, m_small, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    inpainted = cv2.resize(inpainted_small, (W, H), interpolation=cv2.INTER_LINEAR)
    # Feather mask slightly so boundaries blend smoothly on z=0
    alpha = cv2.GaussianBlur(elev_mask.astype(np.float32) / 255.0, (7, 7), 1.5)[:, :, None]
    bev_ground_clean = np.clip(bev_rgb.astype(np.float32) * (1.0 - alpha) + inpainted.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

    return bev_ground_clean, trees_3d, bldg_mask, canopy_mask


def render_proxy_25d_frame(
    c2w: np.ndarray,
    bev_ground_clean: np.ndarray,
    e_c: float,
    n_c: float,
    half_s: float,
    nearby_bldgs: List[dict],
    trees_3d: List[dict],
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    cam_h: float,
    ray_grid: np.ndarray,
    out_w: int = 640,
    out_h: int = 352,
) -> np.ndarray:
    """
    Renders a single RGB 2.5D Decomposed Cartographic Proxy frame [out_h, out_w, 3] uint8:
      1. Natural daylight sky gradient
      2. Exact z=0 ground-plane projection of `bev_ground_clean` (true road width, lanes, curbs, grass)
      3. Exact z-buffered 3D OSM building wall shells shaded by surface normal
      4. Exact z-buffered 3D volumetric tree canopies + trunks lifted off the ground (NO flat pancakes!)
    """
    H, W = ray_grid.shape[:2]
    BH, BW = bev_ground_clean.shape[:2]
    w2c = np.linalg.inv(c2w)
    R = w2c[:3, :3].astype(np.float32)
    t = w2c[:3, 3].astype(np.float32)
    R_c2w = c2w[:3, :3].astype(np.float32)
    cam_pos = c2w[:3, 3].astype(np.float32)
    z_ground = float(cam_pos[2] - cam_h)

    # 0) Sky gradient (zenith blue -> horizon light blue-gray)
    v_norm = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None, None]
    sky_top = np.array([98.0, 146.0, 208.0], dtype=np.float32)
    sky_hor = np.array([188.0, 208.0, 228.0], dtype=np.float32)
    img = (sky_top * (1.0 - np.clip(v_norm * 1.8, 0.0, 1.0)) + sky_hor * np.clip(v_norm * 1.8, 0.0, 1.0))
    img = np.broadcast_to(img, (H, W, 3)).copy()
    z_buf = np.full((H, W), 1e6, dtype=np.float32)

    # 1) Exact analytical ground plane (z = z_ground) ray intersection -> sample bev_ground_clean!
    # World ray direction: d_w = ray_grid @ R_c2w.T
    d_wx = ray_grid[:, :, 0] * R_c2w[0, 0] + ray_grid[:, :, 1] * R_c2w[0, 1] + ray_grid[:, :, 2] * R_c2w[0, 2]
    d_wy = ray_grid[:, :, 0] * R_c2w[1, 0] + ray_grid[:, :, 1] * R_c2w[1, 1] + ray_grid[:, :, 2] * R_c2w[1, 2]
    d_wz = ray_grid[:, :, 0] * R_c2w[2, 0] + ray_grid[:, :, 1] * R_c2w[2, 1] + ray_grid[:, :, 2] * R_c2w[2, 2]

    g_hit = d_wz < -1e-3
    g_t = np.where(g_hit, np.clip(-cam_h / np.minimum(d_wz, -1e-3), 0.5, 220.0), 1e6).astype(np.float32)
    g_valid = g_hit & (g_t < 180.0)

    pe = cam_pos[0] + g_t * d_wx
    pn = cam_pos[1] + g_t * d_wy
    map_x = (((pe - (e_c - half_s)) / (2.0 * half_s)) * (BW - 1)).astype(np.float32)
    map_y = ((((n_c + half_s) - pn) / (2.0 * half_s)) * (BH - 1)).astype(np.float32)
    gnd_rgb = cv2.remap(bev_ground_clean, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)

    # Gentle atmospheric blend near distant horizon (> 95 m) to avoid ground aliasing
    haze = np.clip((g_t - 85.0) / 95.0, 0.0, 0.72)[:, :, None]
    gnd_rgb = gnd_rgb * (1.0 - haze) + sky_hor * haze
    img[g_valid] = gnd_rgb[g_valid]
    z_buf[g_valid] = g_t[g_valid]

    # 2) Exact z-buffered 3D OSM building walls (shaded by surface normal + height cue)
    walls = []
    for b in nearby_bldgs:
        dx, dy = b["cx"] - cam_pos[0], b["cy"] - cam_pos[1]
        if dx * dx + dy * dy > 165.0 ** 2:
            continue
        pts, h_m = b["pts"], b["h"]
        n_v = len(pts)
        area = sum(pts[i][0] * pts[(i + 1) % n_v][1] - pts[(i + 1) % n_v][0] * pts[i][1] for i in range(n_v))
        if area < 0:
            pts = pts[::-1]
        for i in range(n_v):
            p0, p1 = pts[i], pts[(i + 1) % n_v]
            edge = p1 - p0
            L = float(np.linalg.norm(edge))
            if L < 0.3:
                continue
            n_w = np.array([edge[1] / L, -edge[0] / L, 0.0], dtype=np.float32)
            mid = np.array([0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]), z_ground + 0.5 * h_m], dtype=np.float32)
            if float(np.dot(cam_pos - mid, n_w)) <= -0.1:
                continue
            walls.append((float(np.sum((mid - cam_pos) ** 2)), p0, p1, h_m, n_w))

    walls.sort(key=lambda w: w[0], reverse=True)
    tmp_mask = np.zeros((H, W), dtype=np.uint8)
    sun_dir = np.array([0.45, -0.35, 0.82], dtype=np.float32)
    sun_dir /= np.linalg.norm(sun_dir)

    for _, p0, p1, h_m, n_w in walls:
        quad_w = np.array([
            [p0[0], p0[1], z_ground],
            [p1[0], p1[1], z_ground],
            [p1[0], p1[1], z_ground + h_m],
            [p0[0], p0[1], z_ground + h_m],
        ], dtype=np.float32)
        qc = clip_poly_near((quad_w @ R.T) + t)
        if len(qc) < 3:
            continue
        px = _proj_xy(qc, fx, fy, cx, cy).astype(np.int32)
        x0, x1 = int(max(0, px[:, 0].min())), int(min(W - 1, px[:, 0].max()))
        y0, y1 = int(max(0, px[:, 1].min())), int(min(H - 1, px[:, 1].max()))
        if x1 <= x0 or y1 <= y0:
            continue

        n_c = R @ n_w
        n_c /= max(float(np.linalg.norm(n_c)), 1e-6)
        p0_c = (np.array([p0[0], p0[1], z_ground], dtype=np.float32) @ R.T) + t
        d_c = float(np.dot(n_c, p0_c))
        if d_c > 0:
            n_c = -n_c
            d_c = -d_c

        tmp_mask[y0 : y1 + 1, x0 : x1 + 1] = 0
        cv2.fillConvexPoly(tmp_mask, px, 255)
        sub_m = tmp_mask[y0 : y1 + 1, x0 : x1 + 1] > 0
        if not np.any(sub_m):
            continue

        rg = ray_grid[y0 : y1 + 1, x0 : x1 + 1]
        denom = rg[:, :, 0] * n_c[0] + rg[:, :, 1] * n_c[1] + rg[:, :, 2] * n_c[2]
        valid_p = sub_m & (np.abs(denom) > 1e-4)
        z_wall = np.where(valid_p, d_c / np.where(valid_p, denom, 1.0), 1e6).astype(np.float32)
        closer = valid_p & (z_wall > 0.5) & (z_wall < z_buf[y0 : y1 + 1, x0 : x1 + 1])
        if np.any(closer):
            # Directional warm architectural shading (clearly distinct from asphalt/sky/foliage!)
            ndotl = float(np.clip(np.dot(n_w, sun_dir), -1.0, 1.0))
            shade = 0.62 + 0.34 * (0.5 * ndotl + 0.5)
            wall_col = np.array([196.0 * shade, 152.0 * shade, 122.0 * shade], dtype=np.float32)
            zb_s = z_buf[y0 : y1 + 1, x0 : x1 + 1]
            im_s = img[y0 : y1 + 1, x0 : x1 + 1]
            # Depth haze for distant walls
            w_haze = np.clip((z_wall[closer] - 90.0) / 100.0, 0.0, 0.55)[:, None]
            im_s[closer] = wall_col[None, :] * (1.0 - w_haze) + sky_hor[None, :] * w_haze
            zb_s[closer] = z_wall[closer]

    # 3) Exact z-buffered 3D Volumetric Tree Canopies (ellipsoid crowns + trunks lifted off z=0!)
    # Sort trees back-to-front for crisp alpha/occlusion
    vis_trees = []
    for tr in trees_3d:
        dx, dy = tr["e"] - cam_pos[0], tr["n"] - cam_pos[1]
        d2 = dx * dx + dy * dy
        if d2 > 135.0 ** 2 or d2 < 2.2 ** 2:
            continue
        cz = z_ground + 0.5 * (tr["h_base"] + tr["h_top"])
        p_c = (np.array([tr["e"], tr["n"], cz], dtype=np.float32) @ R.T) + t
        if p_c[2] <= 1.2:
            continue
        vis_trees.append((float(p_c[2]), tr, p_c))
    vis_trees.sort(key=lambda x: x[0], reverse=True)

    for z_c, tr, p_c in vis_trees:
        r_xy = tr["r"]
        r_z = 0.5 * (tr["h_top"] - tr["h_base"])
        # Project crown center & bounding radii in screen pixels
        u_c = fx * (p_c[0] / z_c) + cx
        v_c = fy * (p_c[1] / z_c) + cy
        rad_u = fx * (r_xy / z_c)
        rad_v = fy * (r_z / z_c)
        if u_c + rad_u < 0 or u_c - rad_u >= W or v_c + rad_v < 0 or v_c - rad_v >= H:
            continue

        # Trunk (from z_ground up to crown center)
        p_bot_c = (np.array([tr["e"], tr["n"], z_ground], dtype=np.float32) @ R.T) + t
        if p_bot_c[2] > 1.0:
            u_b = int(round(fx * (p_bot_c[0] / p_bot_c[2]) + cx))
            v_b = int(round(fy * (p_bot_c[1] / p_bot_c[2]) + cy))
            tr_w = max(1, int(round(fx * (0.28 / z_c))))
            x0t, x1t = max(0, u_b - tr_w), min(W - 1, u_b + tr_w)
            y0t, y1t = max(0, int(round(v_c))), min(H - 1, v_b)
            if x1t >= x0t and y1t >= y0t:
                zb_t = z_buf[y0t : y1t + 1, x0t : x1t + 1]
                closer_t = z_c < zb_t
                if np.any(closer_t):
                    im_t = img[y0t : y1t + 1, x0t : x1t + 1]
                    im_t[closer_t] = np.array([78.0, 62.0, 48.0], dtype=np.float32)
                    zb_t[closer_t] = z_c

        # Volumetric shaded 3D ellipsoid crown with exact z-buffer comparison!
        x0 = max(0, int(math.floor(u_c - rad_u)))
        x1 = min(W - 1, int(math.ceil(u_c + rad_u)))
        y0 = max(0, int(math.floor(v_c - rad_v)))
        y1 = min(H - 1, int(math.ceil(v_c + rad_v)))
        if x1 <= x0 or y1 <= y0:
            continue
        xs = (np.arange(x0, x1 + 1, dtype=np.float32) - u_c) / max(rad_u, 1.0)
        ys = (np.arange(y0, y1 + 1, dtype=np.float32) - v_c) / max(rad_v, 1.0)
        XX, YY = np.meshgrid(xs, ys)
        rr2 = XX * XX + YY * YY
        inside = rr2 <= 1.0
        if not np.any(inside):
            continue
        # Approximate front-hemisphere depth of ellipsoid
        zz_local = np.sqrt(np.maximum(1.0 - rr2, 0.0))
        z_surf = z_c - r_xy * zz_local
        zb_s = z_buf[y0 : y1 + 1, x0 : x1 + 1]
        closer = inside & (z_surf > 0.5) & (z_surf < zb_s)
        if np.any(closer):
            # 3D spherical daylight shading (bright top-left crown, darker underside)
            shade = np.clip(0.55 + 0.45 * (0.45 * (-XX) + 0.55 * (-YY) + 0.55 * zz_local), 0.35, 1.12)
            col = tr["color"][None, :] * shade[closer, None]
            t_haze = np.clip((z_surf[closer] - 85.0) / 100.0, 0.0, 0.55)[:, None]
            im_s = img[y0 : y1 + 1, x0 : x1 + 1]
            im_s[closer] = np.clip(col * (1.0 - t_haze) + sky_hor[None, :] * t_haze, 0, 255)
            zb_s[closer] = z_surf[closer]

    out = np.clip(img, 0, 255).astype(np.uint8)
    if (out_w, out_h) != (W, H):
        out = cv2.resize(out, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)
    return out
