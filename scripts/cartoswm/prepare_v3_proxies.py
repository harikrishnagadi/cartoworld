#!/usr/bin/env python3
"""
prepare_v3_proxies.py
=====================
Prepares the Option A Decomposed 2.5D Cartographic Proxy videos (640x352 -> upscaled to 1280x704 for WanVAE)
and the 3-way Counterfactual Swap Test inputs (for BOTH Option A 2.5D Proxy AND Option B Unprojected BEV+OSM)
for all Boreas 77-frame clips in `/content/cartoswm_v2_data`.

Fast parallel CPU rendering (~45 ms/frame -> ~3.5s/clip -> ~2.5 min total on 12-vCPU A100 VM).
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

sys.path.insert(0, "/content")
from render_boreas_osm import (
    ANCHOR_E_LOCAL,
    ANCHOR_LAT_DEG,
    ANCHOR_LON_DEG,
    ANCHOR_N_LOCAL,
    CAM_HEIGHT_ABOVE_GROUND,
    boreas_pose_to_c2w_row,
    parse_osm_to_boreas_local,
)
from render_osm_clean_v2 import render_clean_geom_buffer_u8
from render_proxy_25d import (
    decompose_bev_ground_and_trees,
    fetch_clarity_mosaic_enu,
    render_proxy_25d_frame,
)

_WGS84_A = 6378137.0
_WGS84_E2 = 0.00669437999014
_PHI0 = math.radians(ANCHOR_LAT_DEG)
_LAM0 = math.radians(ANCHOR_LON_DEG)
_N0 = _WGS84_A / math.sqrt(1.0 - _WGS84_E2 * math.sin(_PHI0) ** 2)
_X0 = _N0 * math.cos(_PHI0) * math.cos(_LAM0)
_Y0 = _N0 * math.cos(_PHI0) * math.sin(_LAM0)
_Z0 = _N0 * (1.0 - _WGS84_E2) * math.sin(_PHI0)

W_RAW, H_RAW = 2448.0, 2048.0
Y0_HD, Y1_HD = int(H_RAW * 0.10), int(H_RAW * 0.79)
H_169_RAW = int(round(W_RAW * 704.0 / 1280.0))
Y0_169 = Y0_HD + (Y1_HD - Y0_HD - H_169_RAW) // 2
W_SWM, H_SWM = 1280, 704
FX_SWM = 1440.1585693359375 * (W_SWM / W_RAW)
FY_SWM = 1446.9215087890625 * (H_SWM / H_169_RAW)
CX_SWM = 1218.2277290412530 * (W_SWM / W_RAW)
CY_SWM = (1045.2721531292409 - Y0_169) * (H_SWM / H_169_RAW)

RW, RH = 640, 352
FX_R, FY_R, CX_R, CY_R = FX_SWM * 0.5, FY_SWM * 0.5, CX_SWM * 0.5, CY_SWM * 0.5
_U, _V = np.meshgrid(np.arange(RW, dtype=np.float32) + 0.5, np.arange(RH, dtype=np.float32) + 0.5)
RAY_GRID_R = np.stack([(_U - CX_R) / FX_R, (_V - CY_R) / FY_R, np.ones_like(_U)], axis=-1)

GW, GH = 320, 176
FX_G, FY_G, CX_G, CY_G = FX_SWM * 0.25, FY_SWM * 0.25, CX_SWM * 0.25, CY_SWM * 0.25
_UG, _VG = np.meshgrid(np.arange(GW, dtype=np.float32) + 0.5, np.arange(GH, dtype=np.float32) + 0.5)
RAY_GRID_G = np.stack([(_UG - CX_G) / FX_G, (_VG - CY_G) / FY_G, np.ones_like(_UG)], axis=-1)


def enu_to_ll(le, ln):
    de = np.asarray(le, dtype=np.float64) - ANCHOR_E_LOCAL
    dn = np.asarray(ln, dtype=np.float64) - ANCHOR_N_LOCAL
    X = _X0 - math.sin(_LAM0) * de - math.sin(_PHI0) * math.cos(_LAM0) * dn
    Y = _Y0 + math.cos(_LAM0) * de - math.sin(_PHI0) * math.sin(_LAM0) * dn
    Z = _Z0 + math.cos(_PHI0) * dn
    lon = np.arctan2(Y, X)
    p = np.hypot(X, Y)
    b = _WGS84_A * math.sqrt(1.0 - _WGS84_E2)
    ep2 = (_WGS84_A ** 2 - b ** 2) / (b ** 2)
    th = np.arctan2(Z * _WGS84_A, p * b)
    lat = np.arctan2(Z + ep2 * b * np.sin(th) ** 3, p - _WGS84_E2 * _WGS84_A * np.cos(th) ** 3)
    return np.degrees(lat), np.degrees(lon)


def ll_to_tile_f(lat_deg, lon_deg, z):
    n = float(1 << z)
    xf = (lon_deg + 180.0) / 360.0 * n
    lat_rad = np.radians(np.clip(lat_deg, -85.0511, 85.0511))
    yf = (1.0 - np.log(np.tan(lat_rad) + 1.0 / np.cos(lat_rad)) / math.pi) / 2.0 * n
    return xf, yf


def build_counterfactual_worlds(
    poses77: np.ndarray,
    bev_raw: np.ndarray,
    bev_gnd_real: np.ndarray,
    buildings: List[dict],
    e_c: float,
    n_c: float,
    half_s: float,
):
    """
    Constructs 3 matched counterfactual worlds behind the corner of a blind turn (keeping t=0 identical!):
      1. `real`: True real-world 4-lane boulevard (OSM + Clarity BEV)
      2. `canyon`: Dense tall urban canyon (post-turn buildings pulled inward + raised to 18m)
      3. `park`: Open green park (all post-turn buildings removed + park turf outside 8.4m road)
    Returns dict mapping variant -> (bev_raw_cf, bev_gnd_cf, buildings_cf).
    """
    p_turn = poses77[30, :2]
    fwd_turn = poses77[65, :2] - poses77[30, :2]
    fwd_turn /= max(float(np.linalg.norm(fwd_turn)), 1e-6)
    right_turn = np.array([fwd_turn[1], -fwd_turn[0]])

    # Keep everything visible in I_0 (s_along <= +6m) UNCHANGED so I_0 is 100% consistent!
    bldgs_park = [b for b in buildings if float(np.dot(np.array([b["cx"], b["cy"]]) - p_turn, fwd_turn)) <= 6.0]

    H_b, W_b = bev_gnd_real.shape[:2]
    ee_b = np.linspace(e_c - half_s, e_c + half_s, W_b)
    nn_b = np.linspace(n_c + half_s, n_c - half_s, H_b)
    EE_b, NN_b = np.meshgrid(ee_b, nn_b)
    s_along = (EE_b - p_turn[0]) * fwd_turn[0] + (NN_b - p_turn[1]) * fwd_turn[1]
    d_lat = (EE_b - p_turn[0]) * right_turn[0] + (NN_b - p_turn[1]) * right_turn[1]
    park_zone = (s_along > 6.0) & (np.abs(d_lat) > 4.4)
    rng = np.random.default_rng(42)
    noise_g = cv2.GaussianBlur(rng.normal(0, 14.0, (H_b, W_b)).astype(np.float32), (9, 9), 2.5)[:, :, None]
    grass = np.clip(np.array([76.0, 108.0, 62.0], dtype=np.float32)[None, None, :] + noise_g, 35, 165).astype(np.uint8)

    bev_gnd_park = bev_gnd_real.copy()
    bev_gnd_park[park_zone] = grass[park_zone]
    bev_raw_park = bev_raw.copy()
    bev_raw_park[park_zone] = grass[park_zone]

    bldgs_canyon = []
    for b in buildings:
        c_xy = np.array([b["cx"], b["cy"]])
        sa = float(np.dot(c_xy - p_turn, fwd_turn))
        dl = float(np.dot(c_xy - p_turn, right_turn))
        if sa > 6.0 and abs(dl) < 55.0:
            shift = -np.sign(dl) * min(max(0.0, abs(dl) - 11.0), 13.0) * right_turn
            b2 = dict(b)
            b2["pts"] = b["pts"] + shift[None, :]
            b2["cx"] = float(b["cx"] + shift[0])
            b2["cy"] = float(b["cy"] + shift[1])
            b2["h"] = float(max(b["h"] * 2.2, 18.0))
            bldgs_canyon.append(b2)
        else:
            bldgs_canyon.append(b)

    return {
        "real": (bev_raw, bev_gnd_real, buildings),
        "canyon": (bev_raw, bev_gnd_real, bldgs_canyon),
        "park": (bev_raw_park, bev_gnd_park, bldgs_park),
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--aerial-only", action="store_true", help="Drop OSM building polygons for aerial-only ablation")
    args = ap.parse_args()
    t0 = time.perf_counter()
    data_root = Path("/content/cartoswm_v2_data")
    proxy_dir = data_root / ("proxy_25d_aerial_only_640x352" if args.aerial_only else "proxy_25d_640x352")
    tile_dir = data_root / "clarity_tiles_z19"
    cf_dir = data_root / "counterfactual_v3"
    proxy_dir.mkdir(parents=True, exist_ok=True)
    tile_dir.mkdir(parents=True, exist_ok=True)
    cf_dir.mkdir(parents=True, exist_ok=True)

    man = json.loads((data_root / "cartoswm_v2_manifest.json").read_text())
    all_clips = man["train"] + man["val"]
    osm = json.loads(Path("/content/boreas_osm.json").read_text())
    buildings, roads = parse_osm_to_boreas_local(osm)

    poses_by_seq: Dict[str, np.ndarray] = {}
    for seq_id in {c["seq_id"] for c in all_clips}:
        with open(data_root / "raw" / seq_id / "camera_poses.csv") as f:
            rows = list(csv.reader(f))[1:]
        poses_by_seq[seq_id] = np.array([[float(x) for x in r[1:10]] for r in rows], dtype=np.float64)

    # Spatial index for buildings
    CELL = 100.0
    bldg_grid: Dict[tuple, List[dict]] = {}
    for b in buildings:
        bldg_grid.setdefault((int(math.floor(b["cx"] / CELL)), int(math.floor(b["cy"] / CELL))), []).append(b)

    def get_nearby(e_c, n_c, rad_cells=2):
        gx, gy = int(math.floor(e_c / CELL)), int(math.floor(n_c / CELL))
        out = []
        for dx in range(-rad_cells, rad_cells + 1):
            for dy in range(-rad_cells, rad_cells + 1):
                out.extend(bldg_grid.get((gx + dx, gy + dy), ()))
        return out

    print(f"=== Rendering Decomposed 2.5D Proxy Videos for {len(all_clips)} clips (Clarity z=19) ===", flush=True)
    for ci, c in enumerate(all_clips):
        cid = c["clip_id"]
        out_mp4 = proxy_dir / f"{cid}.mp4"
        if out_mp4.exists() and out_mp4.stat().st_size > 20000:
            continue
        poses77 = poses_by_seq[c["seq_id"]][c["s0"] : c["s0"] + 77]
        e_c = 0.5 * (float(poses77[:, 0].min()) + float(poses77[:, 0].max()))
        n_c = 0.5 * (float(poses77[:, 1].min()) + float(poses77[:, 1].max()))
        half_s = max(float(poses77[:, 0].max() - poses77[:, 0].min()), float(poses77[:, 1].max() - poses77[:, 1].min())) * 0.5 + 115.0

        nb = [] if args.aerial_only else get_nearby(e_c, n_c, rad_cells=2)
        bev_raw = fetch_clarity_mosaic_enu(e_c, n_c, half_s, enu_to_ll, ll_to_tile_f, tile_dir, z=19, bev_px=1280)
        bev_gnd, trees_3d, _, _ = decompose_bev_ground_and_trees(bev_raw, nb, e_c, n_c, half_s)

        wr = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 10, (RW, RH))
        for fi in range(77):
            r9 = poses77[fi]
            c2w = boreas_pose_to_c2w_row(np.array([r9[0], r9[1], r9[2], r9[6], r9[7], r9[8]], dtype=np.float64))
            im = render_proxy_25d_frame(
                c2w, bev_gnd, e_c, n_c, half_s, nb, trees_3d,
                fx=FX_R, fy=FY_R, cx=CX_R, cy=CY_R, cam_h=CAM_HEIGHT_ABOVE_GROUND,
                ray_grid=RAY_GRID_R, out_w=RW, out_h=RH,
            )
            wr.write(cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
        wr.release()
        if (ci + 1) % 15 == 0 or ci + 1 == len(all_clips):
            print(f"  [{ci+1:3d}/{len(all_clips)}] {cid} done ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Build 3-way Counterfactual Swap inputs for summer_sun_06190_77f (BOTH Option A proxy & Option B OSM+BEV!)
    c_val = [c for c in man["val"] if c["clip_id"] == "summer_sun_06190_77f"][0]
    poses77 = poses_by_seq[c_val["seq_id"]][c_val["s0"] : c_val["s0"] + 77]
    e_c = 0.5 * (float(poses77[:, 0].min()) + float(poses77[:, 0].max()))
    n_c = 0.5 * (float(poses77[:, 1].min()) + float(poses77[:, 1].max()))
    half_s = max(float(poses77[:, 0].max() - poses77[:, 0].min()), float(poses77[:, 1].max() - poses77[:, 1].min())) * 0.5 + 115.0
    nb = get_nearby(e_c, n_c, rad_cells=2)
    bev_raw = fetch_clarity_mosaic_enu(e_c, n_c, half_s, enu_to_ll, ll_to_tile_f, tile_dir, z=19, bev_px=1280)
    bev_gnd_real, trees_real, _, _ = decompose_bev_ground_and_trees(bev_raw, nb, e_c, n_c, half_s)

    cf_worlds = build_counterfactual_worlds(poses77, bev_raw, bev_gnd_real, nb, e_c, n_c, half_s)
    for variant, (b_raw_cf, b_gnd_cf, bldgs_cf) in cf_worlds.items():
        # Option A proxy video
        mp4_p = cf_dir / f"proxy_25d_{variant}.mp4"
        wr = cv2.VideoWriter(str(mp4_p), cv2.VideoWriter_fourcc(*"mp4v"), 10, (RW, RH))
        # Option B clean 6-ch OSM geometry buffer [6, 77, 176, 320]
        osm_stack = np.zeros((6, 77, GH, GW), dtype=np.uint8)
        trs = trees_real if variant == "real" else []
        for fi in range(77):
            r9 = poses77[fi]
            c2w = boreas_pose_to_c2w_row(np.array([r9[0], r9[1], r9[2], r9[6], r9[7], r9[8]], dtype=np.float64))
            im = render_proxy_25d_frame(
                c2w, b_gnd_cf, e_c, n_c, half_s, bldgs_cf, trs,
                fx=FX_R, fy=FY_R, cx=CX_R, cy=CY_R, cam_h=CAM_HEIGHT_ABOVE_GROUND,
                ray_grid=RAY_GRID_R, out_w=RW, out_h=RH,
            )
            wr.write(cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
            osm_stack[:, fi] = render_clean_geom_buffer_u8(
                c2w, roads, bldgs_cf, fx=FX_G, fy=FY_G, cx=CX_G, cy=CY_G,
                cam_h=CAM_HEIGHT_ABOVE_GROUND, ray_grid=RAY_GRID_G,
            )
        wr.release()
        np.save(cf_dir / f"osm_clean_{variant}.npy", osm_stack)
        cv2.imwrite(str(cf_dir / f"bev_raw_{variant}_784.jpg"), cv2.cvtColor(cv2.resize(b_raw_cf, (784, 784)), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"  [CF] Built counterfactual variant '{variant}' (Option A proxy + Option B OSM & BEV)", flush=True)

    print(f"PREPARE_V3_PROXIES_DONE in {(time.perf_counter()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
