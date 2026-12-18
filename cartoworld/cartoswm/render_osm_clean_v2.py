#!/usr/bin/env python3
"""
render_osm_clean_v2.py
======================
Clean 6-Channel Analytical 3D Cartographic Geometry Buffer Renderer (v2 — ZERO Fake Curbs!):

Fixes the exact Gate-1 failure mode where hardcoded OSM road widths drew fake curbs inside
wide boulevards:
  - ch0     : Analytical inverse metric depth `1 / (1 + z / 15.0)` in [0, 1] (ground + 3D buildings; sky=0)
  - ch1..3  : Exact camera-space unit surface normals `(nx, ny, nz)` mapped to [0, 255]
  - ch4     : Rigid 3D building wall mask (0 or 255)
  - ch5     : Soft topology-only road CENTERLINE guidance (thin 1.2m ribbon along OSM way axis;
              ZERO hardcoded curb edges, ZERO synthetic asphalt-vs-grass boundaries!
              True road width, curbs, lanes, and trees come strictly from cloud-free Aerial BEV!)
"""
from __future__ import annotations

import math
from typing import List

import cv2
import numpy as np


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


def _proj_g(pts_cam: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    u = fx * (pts_cam[:, 0] / pts_cam[:, 2]) + cx
    v = fy * (pts_cam[:, 1] / pts_cam[:, 2]) + cy
    return np.stack([u, v], axis=1).astype(np.int32)


def render_clean_geom_buffer_u8(
    c2w: np.ndarray,
    nearby_roads: List[dict],
    nearby_bldgs: List[dict],
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    cam_h: float,
    ray_grid: np.ndarray,
) -> np.ndarray:
    """
    Returns compact uint8 [6, GH, GW] analytical 3D geometry buffer with ZERO synthetic curbs:
      0: inv_depth = 1/(1 + z/15) * 255
      1..3: camera-space unit surface normal (n*0.5 + 0.5) * 255
      4: 3D building wall mask (0 or 255)
      5: soft topology-only road centerline guidance (0..255; NO fake road widths or curbs!)
    """
    gh, gw = ray_grid.shape[:2]
    w2c = np.linalg.inv(c2w)
    R = w2c[:3, :3].astype(np.float32)
    t = w2c[:3, 3].astype(np.float32)
    R_c2w = c2w[:3, :3].astype(np.float32)
    cam_pos = c2w[:3, 3].astype(np.float32)
    z_ground = float(cam_pos[2] - cam_h)

    z_buf = np.full((gh, gw), 1e6, dtype=np.float32)
    norm_buf = np.zeros((gh, gw, 3), dtype=np.float32)
    bldg_mask = np.zeros((gh, gw), dtype=np.uint8)
    centerline_mask = np.zeros((gh, gw), dtype=np.uint8)

    # 1) Exact analytical ground plane depth & camera-space normal
    rz_vec = R_c2w[2, :]
    d_wz = ray_grid[:, :, 0] * rz_vec[0] + ray_grid[:, :, 1] * rz_vec[1] + ray_grid[:, :, 2] * rz_vec[2]
    g_hit = d_wz < -1e-3
    g_z = np.where(g_hit, np.clip(-cam_h / np.minimum(d_wz, -1e-3), 0.5, 250.0), 1e6).astype(np.float32)
    g_valid = g_hit & (g_z < 200.0)
    z_buf[g_valid] = g_z[g_valid]
    n_g_cam = R[:, 2].copy()
    n_g_cam /= max(float(np.linalg.norm(n_g_cam)), 1e-6)
    norm_buf[g_valid] = n_g_cam

    # 2) Topology-ONLY Road Centerline Direction (NO fake curb edges, NO guessed asphalt width!)
    for rd in nearby_roads:
        pts = rd["pts"]
        for i in range(len(pts) - 1):
            p0, p1 = pts[i], pts[i + 1]
            seg = p1 - p0
            L = float(np.linalg.norm(seg))
            if L < 0.2:
                continue
            n_sub = max(1, int(math.ceil(L / 6.0)))
            for s in range(n_sub):
                a = p0 + (s / n_sub) * seg
                b = p0 + ((s + 1) / n_sub) * seg
                mid = 0.5 * (a + b)
                if (mid[0] - cam_pos[0]) ** 2 + (mid[1] - cam_pos[1]) ** 2 > 140.0 ** 2:
                    continue
                pa_c = (np.array([a[0], a[1], z_ground + 0.05], dtype=np.float32) @ R.T) + t
                pb_c = (np.array([b[0], b[1], z_ground + 0.05], dtype=np.float32) @ R.T) + t
                if pa_c[2] < 0.6 and pb_c[2] < 0.6:
                    continue
                if pa_c[2] < 0.6:
                    pa_c = pa_c + ((0.6 - pa_c[2]) / (pb_c[2] - pa_c[2] + 1e-9)) * (pb_c - pa_c)
                elif pb_c[2] < 0.6:
                    pb_c = pb_c + ((0.6 - pb_c[2]) / (pa_c[2] - pb_c[2] + 1e-9)) * (pa_c - pb_c)
                p2 = _proj_g(np.stack([pa_c, pb_c], axis=0), fx, fy, cx, cy)
                cv2.line(centerline_mask, tuple(p2[0]), tuple(p2[1]), 255, 2, cv2.LINE_AA)

    # Gentle Gaussian blur so the centerline is a smooth topological directional cue (not a hard binary edge!)
    centerline_mask = cv2.GaussianBlur(centerline_mask, (5, 5), 1.1)

    # 3) Exact analytical 3D extruded building wall planes (sorted back-to-front + exact z-buffer!)
    walls = []
    for b in nearby_bldgs:
        dx, dy = b["cx"] - cam_pos[0], b["cy"] - cam_pos[1]
        if dx * dx + dy * dy > 165.0 ** 2:
            continue
        pts, h_m = b["pts"], b["h"]
        n_v = len(pts)
        # Ensure CCW for outward normals
        area = 0.0
        for i in range(n_v):
            x0, y0 = pts[i]
            x1, y1 = pts[(i + 1) % n_v]
            area += x0 * y1 - x1 * y0
        if area < 0:
            pts = pts[::-1]

        for i in range(n_v):
            p0, p1 = pts[i], pts[(i + 1) % n_v]
            edge = p1 - p0
            L = float(np.linalg.norm(edge))
            if L < 0.3:
                continue
            # Outward normal for CCW polygon
            n_w = np.array([edge[1] / L, -edge[0] / L, 0.0], dtype=np.float32)
            mid = np.array([0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]), z_ground + 0.5 * h_m], dtype=np.float32)
            # Back-face culling
            if float(np.dot(cam_pos - mid, n_w)) <= -0.1:
                continue
            dist2 = float(np.sum((mid - cam_pos) ** 2))
            walls.append((dist2, p0, p1, h_m, n_w))

    walls.sort(key=lambda w: w[0], reverse=True)
    tmp_mask = np.zeros((gh, gw), dtype=np.uint8)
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
        px = _proj_g(qc, fx, fy, cx, cy)
        x0, x1 = int(max(0, px[:, 0].min())), int(min(gw - 1, px[:, 0].max()))
        y0, y1 = int(max(0, px[:, 1].min())), int(min(gh - 1, px[:, 1].max()))
        if x1 <= x0 or y1 <= y0:
            continue

        # Plane equation in camera space: n_c . X_c = d_c
        n_c = R @ n_w
        n_c /= max(float(np.linalg.norm(n_c)), 1e-6)
        p0_c = (np.array([p0[0], p0[1], z_ground], dtype=np.float32) @ R.T) + t
        d_c = float(np.dot(n_c, p0_c))
        if d_c > 0:
            n_c = -n_c
            d_c = -d_c

        tmp_mask[y0:y1 + 1, x0:x1 + 1] = 0
        cv2.fillConvexPoly(tmp_mask, px, 255)
        sub_m = tmp_mask[y0:y1 + 1, x0:x1 + 1] > 0
        if not np.any(sub_m):
            continue

        rg = ray_grid[y0:y1 + 1, x0:x1 + 1]
        denom = rg[:, :, 0] * n_c[0] + rg[:, :, 1] * n_c[1] + rg[:, :, 2] * n_c[2]
        valid_p = sub_m & (np.abs(denom) > 1e-4)
        z_wall = np.where(valid_p, d_c / np.where(valid_p, denom, 1.0), 1e6).astype(np.float32)
        closer = valid_p & (z_wall > 0.5) & (z_wall < z_buf[y0:y1 + 1, x0:x1 + 1])
        if np.any(closer):
            zb_s = z_buf[y0:y1 + 1, x0:x1 + 1]
            nb_s = norm_buf[y0:y1 + 1, x0:x1 + 1]
            bm_s = bldg_mask[y0:y1 + 1, x0:x1 + 1]
            cm_s = centerline_mask[y0:y1 + 1, x0:x1 + 1]
            zb_s[closer] = z_wall[closer]
            nb_s[closer] = n_c
            bm_s[closer] = 255
            cm_s[closer] = 0  # Building occludes road centerline!

    inv_depth = np.where(z_buf < 500.0, 1.0 / (1.0 + z_buf / 15.0), 0.0).astype(np.float32)
    out = np.zeros((6, gh, gw), dtype=np.uint8)
    out[0] = np.clip(inv_depth * 255.0, 0, 255).astype(np.uint8)
    out[1] = np.clip((norm_buf[:, :, 0] * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    out[2] = np.clip((norm_buf[:, :, 1] * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    out[3] = np.clip((norm_buf[:, :, 2] * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    out[4] = bldg_mask
    out[5] = centerline_mask
    return out


def clean_geom_u8_to_vis_rgb(geom_u8: np.ndarray, out_w: int = 320, out_h: int = 176) -> np.ndarray:
    """Clean RGB visualization of v2 buffer: sky blue, neutral slate ground (NO fake grass/curb!), terracotta 3D buildings, soft gold centerline."""
    inv_d = geom_u8[0].astype(np.float32) / 255.0
    nx = geom_u8[1].astype(np.float32) / 127.5 - 1.0
    ny = geom_u8[2].astype(np.float32) / 127.5 - 1.0
    nz = geom_u8[3].astype(np.float32) / 127.5 - 1.0
    bldg = geom_u8[4] > 127
    cl = geom_u8[5].astype(np.float32) / 255.0

    gh, gw = inv_d.shape
    vis = np.zeros((gh, gw, 3), dtype=np.float32)
    # Sky
    vis[:, :] = (24, 38, 66)
    # Neutral ground plane (NO synthetic grass vs road!)
    gnd = (inv_d > 0.02) & (~bldg)
    vis[gnd] = (62, 66, 74)
    # Soft gold road centerline guidance
    vis[:, :, 0] = vis[:, :, 0] * (1.0 - cl) + 245.0 * cl
    vis[:, :, 1] = vis[:, :, 1] * (1.0 - cl) + 200.0 * cl
    vis[:, :, 2] = vis[:, :, 2] * (1.0 - cl) + 60.0 * cl
    # 3D buildings shaded by exact surface normal + depth
    shade = np.clip(0.55 + 0.35 * (-nx * 0.5 - ny * 0.3 + nz * 0.8), 0.35, 1.0)
    vis[bldg, 0] = 215.0 * shade[bldg]
    vis[bldg, 1] = 128.0 * shade[bldg]
    vis[bldg, 2] = 82.0 * shade[bldg]
    out = np.clip(vis, 0, 255).astype(np.uint8)
    if (out_w, out_h) != (gw, gh):
        out = cv2.resize(out, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
    return out
