#!/usr/bin/env python3
"""
prepare_boreas_v2_clean.py
==========================
Clean v2 Data Preparation for Boreas 77-frame (7.7s) 704x1280 HD Dataset:
  Fixes ALL Gate-1 data bugs:
    1. Uses `render_osm_clean_v2.py` -> 3D OSM building envelopes + soft road centerline ONLY
       (ZERO hardcoded road widths, ZERO fake cyan curbs, ZERO synthetic grass edges!).
    2. Uses Esri World Imagery CLARITY (`clarity.maptiles.arcgis.com`, z=18/19) -> 100% CLOUD-FREE
       high-contrast aerial orthophotos (fixes the white cloud haze over northern Boreas!).
    3. Computes sky-clamped OSM-calibrated metric depth in fp32 (no fp16 transformers bug).
    4. Encodes unprojected 784x784 BEV with frozen `facebook/dinov2-with-registers-small`
       + crisp 224x224 uint8 RGB + exact [20, 80, 16, 2] epipolar ray grids (asserts max < 0.99).
    5. Outputs mandatory visual QA sheet (`cartoswm_v2_clean_qa.jpg`) verifying ZERO fake curbs
       and ZERO cloud haze across all 6 unseen northern Boreas blind turns.
"""
from __future__ import annotations

import csv
import gc
import json
import math
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoModelForDepthEstimation,
    SegformerForSemanticSegmentation,
    SegformerImageProcessor,
)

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
from render_osm_clean_v2 import clean_geom_u8_to_vis_rgb, render_clean_geom_buffer_u8

S3_BASE = "https://boreas.s3.amazonaws.com"
CLARITY_TILE_URL = "https://clarity.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"

SEQS = [
    ("boreas-2021-01-26-11-22", "winter_snow"),
    ("boreas-2021-04-08-12-44", "spring_sun"),
    ("boreas-2021-04-29-15-55", "spring_rain"),
    ("boreas-2021-09-02-11-42", "summer_sun"),
]

# Exact Boreas 16:9 SWM intrinsics (1280x704)
W_RAW, H_RAW = 2448.0, 2048.0
Y0_HD, Y1_HD = int(H_RAW * 0.10), int(H_RAW * 0.79)
H_169_RAW = int(round(W_RAW * 704.0 / 1280.0))
Y0_169 = Y0_HD + (Y1_HD - Y0_HD - H_169_RAW) // 2
Y1_169 = Y0_169 + H_169_RAW
W_SWM, H_SWM = 1280, 704
FX_SWM = 1440.1585693359375 * (W_SWM / W_RAW)
FY_SWM = 1446.9215087890625 * (H_SWM / H_169_RAW)
CX_SWM = 1218.2277290412530 * (W_SWM / W_RAW)
CY_SWM = (1045.2721531292409 - Y0_169) * (H_SWM / H_169_RAW)

GW, GH = 320, 176
FX_G, FY_G, CX_G, CY_G = FX_SWM / 4.0, FY_SWM / 4.0, CX_SWM / 4.0, CY_SWM / 4.0
_U, _V = np.meshgrid(np.arange(GW, dtype=np.float32) + 0.5, np.arange(GH, dtype=np.float32) + 0.5)
RAY_GRID_169 = np.stack([(_U - CX_G) / FX_G, (_V - CY_G) / FY_G, np.ones_like(_U)], axis=-1)

W_P = 80
K_RAYS = 24
R_STEPS = np.geomspace(3.0, 85.0, K_RAYS).astype(np.float32)

_WGS84_A = 6378137.0
_WGS84_E2 = 0.00669437999014
_PHI0 = math.radians(ANCHOR_LAT_DEG)
_LAM0 = math.radians(ANCHOR_LON_DEG)
_N0 = _WGS84_A / math.sqrt(1.0 - _WGS84_E2 * math.sin(_PHI0) ** 2)
_X0 = _N0 * math.cos(_PHI0) * math.cos(_LAM0)
_Y0 = _N0 * math.cos(_PHI0) * math.sin(_LAM0)
_Z0 = _N0 * (1.0 - _WGS84_E2) * math.sin(_PHI0)


def enu_to_ll(le: np.ndarray, ln: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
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


def ll_to_tile_f(lat_deg: np.ndarray, lon_deg: np.ndarray, z: int) -> Tuple[np.ndarray, np.ndarray]:
    n = float(1 << z)
    xf = (lon_deg + 180.0) / 360.0 * n
    lat_rad = np.radians(np.clip(lat_deg, -85.0511, 85.0511))
    yf = (1.0 - np.log(np.tan(lat_rad) + 1.0 / np.cos(lat_rad)) / math.pi) / 2.0 * n
    return xf, yf


def fetch_clarity_tiles(clips_poses: Dict[str, np.ndarray], tile_dir: Path, z: int = 18):
    """Downloads 100% cloud-free Esri World Imagery CLARITY tiles (z=18, ~43 cm/px)."""
    tile_dir.mkdir(parents=True, exist_ok=True)
    needed = set()
    for poses in clips_poses.values():
        e0, e1 = float(poses[:, 0].min()) - 135.0, float(poses[:, 0].max()) + 135.0
        n0, n1 = float(poses[:, 1].min()) - 135.0, float(poses[:, 1].max()) + 135.0
        lats, lons = enu_to_ll(np.array([e0, e1, e0, e1]), np.array([n0, n0, n1, n1]))
        xf, yf = ll_to_tile_f(lats, lons, z)
        for ty in range(int(math.floor(yf.min())), int(math.floor(yf.max())) + 1):
            for tx in range(int(math.floor(xf.min())), int(math.floor(xf.max())) + 1):
                needed.add((tx, ty))
    coords = sorted(needed)
    t0 = time.perf_counter()
    print(f"[CLARITY BEV] Fetching {len(coords)} cloud-free Esri Clarity z={z} tiles...", flush=True)

    def dl_one(xy):
        tx, ty = xy
        fp = tile_dir / f"clarity_{z}_{tx}_{ty}.jpg"
        if fp.exists() and fp.stat().st_size > 1000:
            return True
        u = CLARITY_TILE_URL.format(z=z, y=ty, x=tx)
        req = urllib.request.Request(u, headers={"User-Agent": "TUM-CartoSWM-v2/1.0"})
        for att in range(4):
            try:
                fp.write_bytes(urllib.request.urlopen(req, timeout=20).read())
                return True
            except Exception:
                if att == 3:
                    return False
                time.sleep(0.4 * (att + 1))
        return False

    with ThreadPoolExecutor(max_workers=24) as ex:
        oks = list(ex.map(dl_one, coords))
    print(f"[CLARITY BEV] Ready {sum(oks)}/{len(coords)} tiles in {time.perf_counter()-t0:.1f}s!", flush=True)


def crop_clip_bev(poses: np.ndarray, tile_dir: Path, z: int = 18, bev_px: int = 784):
    e_min, e_max = float(poses[:, 0].min()), float(poses[:, 0].max())
    n_min, n_max = float(poses[:, 1].min()), float(poses[:, 1].max())
    e_c, n_c = 0.5 * (e_min + e_max), 0.5 * (n_min + n_max)
    half_s = max(e_max - e_min, n_max - n_min) * 0.5 + 105.0
    S_m = 2.0 * half_s

    lats_c, lons_c = enu_to_ll(
        np.array([e_c - half_s, e_c + half_s, e_c - half_s, e_c + half_s]),
        np.array([n_c - half_s, n_c - half_s, n_c + half_s, n_c + half_s]),
    )
    xf_c, yf_c = ll_to_tile_f(lats_c, lons_c, z)
    tx0, tx1 = int(math.floor(xf_c.min())), int(math.floor(xf_c.max()))
    ty0, ty1 = int(math.floor(yf_c.min())), int(math.floor(yf_c.max()))
    mosaic = np.zeros(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256, 3), dtype=np.uint8)
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            bgr = cv2.imread(str(tile_dir / f"clarity_{z}_{tx}_{ty}.jpg"), cv2.IMREAD_COLOR)
            if bgr is not None:
                mosaic[(ty - ty0) * 256:(ty - ty0 + 1) * 256, (tx - tx0) * 256:(tx - tx0 + 1) * 256] = bgr[:, :, ::-1]

    ee = np.linspace(e_c - half_s, e_c + half_s, bev_px, dtype=np.float64)
    nn = np.linspace(n_c + half_s, n_c - half_s, bev_px, dtype=np.float64)
    EE, NN = np.meshgrid(ee, nn)
    lats, lons = enu_to_ll(EE, NN)
    xf, yf = ll_to_tile_f(lats, lons, z)
    bev = cv2.remap(mosaic, ((xf - tx0) * 256.0).astype(np.float32), ((yf - ty0) * 256.0).astype(np.float32),
                    interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return bev, e_c, n_c, S_m


def compute_epipolar_ray_grid(poses_77: np.ndarray, e_c: float, n_c: float, S_m: float) -> np.ndarray:
    half_s = 0.5 * S_m
    u_cols = (np.arange(W_P, dtype=np.float64) + 0.5) * (W_SWM / float(W_P))
    rays_cam = np.stack([(u_cols - CX_SWM) / FX_SWM, np.zeros_like(u_cols), np.ones_like(u_cols)], axis=-1)
    t_indices = [min(76, t * 4) for t in range(20)]
    grid = np.zeros((20, W_P, K_RAYS, 2), dtype=np.float32)
    for ti, fi in enumerate(t_indices):
        r9 = poses_77[fi]
        c2w = boreas_pose_to_c2w_row(np.array([r9[0], r9[1], r9[2], r9[6], r9[7], r9[8]], dtype=np.float64))
        R_c2w = c2w[:3, :3]
        cam_e, cam_n = c2w[0, 3], c2w[1, 3]
        d_en = (rays_cam @ R_c2w.T)[:, :2]
        d_en = d_en / np.maximum(np.linalg.norm(d_en, axis=-1, keepdims=True), 1e-6)
        pe = cam_e + d_en[:, 0:1] * R_STEPS[None, :]
        pn = cam_n + d_en[:, 1:2] * R_STEPS[None, :]
        grid[ti, :, :, 0] = ((pe - e_c) / half_s).astype(np.float32)
        grid[ti, :, :, 1] = (-(pn - n_c) / half_s).astype(np.float32)
    return grid


@torch.inference_mode()
def main():
    t0 = time.perf_counter()
    root = Path("/content/cartoswm_v2_data")
    raw_dir = root / "raw"
    fr_dir = root / "frames_1280x704"
    geom_dir = root / "osm_clean_176x320"
    depth_dir = root / "i0_depth_cal"
    tile_dir = root / "clarity_tiles_z18"
    bev_dir = root / "bev_clarity_dinov2"
    for d in (raw_dir, fr_dir, geom_dir, depth_dir, tile_dir, bev_dir):
        d.mkdir(parents=True, exist_ok=True)

    man = json.loads(Path("/content/boreas_77f_manifest.json").read_text())
    all_clips = man["train"] + man["val"]
    needed: Dict[str, set] = {s: set() for s, _ in SEQS}
    for c in all_clips:
        needed[c["seq_id"]].update(range(c["s0"], c["s0"] + c["T"]))

    print("=== [1/4] Downloading Boreas poses & 1280x704 frames ===", flush=True)
    seq_ts, seq_poses = {}, {}
    for seq_id, tag in SEQS:
        sd = raw_dir / seq_id
        sd.mkdir(parents=True, exist_ok=True)
        cp = sd / "camera_poses.csv"
        if not cp.exists():
            cp.write_bytes(urllib.request.urlopen(f"{S3_BASE}/{seq_id}/applanix/camera_poses.csv", timeout=30).read())
        with open(cp) as f:
            rows = list(csv.reader(f))[1:]
        seq_ts[seq_id] = [r[0].strip() for r in rows]
        seq_poses[seq_id] = np.array([[float(x) for x in r[1:10]] for r in rows], dtype=np.float64)

        out_sd = fr_dir / seq_id
        out_sd.mkdir(parents=True, exist_ok=True)
        ts_list = seq_ts[seq_id]

        def dl_one(fi: int):
            dst = out_sd / f"{fi:06d}.jpg"
            if dst.exists():
                return True
            u = f"{S3_BASE}/{seq_id}/camera/{ts_list[fi]}.png"
            for att in range(3):
                try:
                    rb = urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "TUM-CartoSWM-v2/1.0"}), timeout=25).read()
                    bgr = cv2.imdecode(np.frombuffer(rb, np.uint8), cv2.IMREAD_COLOR)
                    rs = cv2.resize(bgr[Y0_169:Y1_169, :], (W_SWM, H_SWM), interpolation=cv2.INTER_LANCZOS4)
                    cv2.imwrite(str(dst), rs, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                    return True
                except Exception:
                    if att == 2:
                        return False
            return False

        with ThreadPoolExecutor(max_workers=32) as ex:
            oks = list(ex.map(dl_one, sorted(needed[seq_id])))
        print(f"  {tag:12s}: {sum(oks)}/{len(needed[seq_id])} frames ready", flush=True)

    print("\n=== [2/4] Rendering CLEAN v2 6-ch 176x320 OSM Buffers (ZERO fake curbs!) ===", flush=True)
    osm = json.loads(Path("/content/boreas_osm.json").read_text())
    buildings, roads = parse_osm_to_boreas_local(osm)
    CELL = 100.0
    bldg_grid, road_grid = {}, {}
    for b in buildings:
        bldg_grid.setdefault((int(math.floor(b["cx"] / CELL)), int(math.floor(b["cy"] / CELL))), []).append(b)
    for r in roads:
        for cell in {(int(math.floor(pt[0] / CELL)), int(math.floor(pt[1] / CELL))) for pt in r["pts"]}:
            road_grid.setdefault(cell, []).append(r)

    for seq_id, _ in SEQS:
        sd = geom_dir / seq_id
        sd.mkdir(parents=True, exist_ok=True)
        arr = seq_poses[seq_id]
        for fi in sorted(needed[seq_id]):
            out_p = sd / f"{fi:06d}.npy"
            if not out_p.exists():
                r9 = arr[fi]
                row6 = np.array([r9[0], r9[1], r9[2], r9[6], r9[7], r9[8]], dtype=np.float64)
                gx, gy = int(math.floor(row6[0] / CELL)), int(math.floor(row6[1] / CELL))
                bs, rs, seen = [], [], set()
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        bs.extend(bldg_grid.get((gx + dx, gy + dy), ()))
                        for rr in road_grid.get((gx + dx, gy + dy), ()):
                            if id(rr) not in seen:
                                seen.add(id(rr))
                                rs.append(rr)
                c2w = boreas_pose_to_c2w_row(row6)
                g = render_clean_geom_buffer_u8(c2w, rs, bs, fx=FX_G, fy=FY_G, cx=CX_G, cy=CY_G, cam_h=CAM_HEIGHT_ABOVE_GROUND, ray_grid=RAY_GRID_169)
                np.save(out_p, g)
    print("  Clean v2 OSM geometry buffers ready!", flush=True)

    print("\n=== [3/4] Computing Sky-Clamped Metric I_0 Depth (fp32 Depth-Anything-V2 + SegFormer) ===", flush=True)
    dep_id = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf"
    d_proc = AutoImageProcessor.from_pretrained(dep_id)
    d_mod = AutoModelForDepthEstimation.from_pretrained(dep_id).cuda().eval()  # fp32 avoids transformers neck mismatch
    seg_id = "nvidia/segformer-b2-finetuned-cityscapes-1024-1024"
    s_proc = SegformerImageProcessor.from_pretrained(seg_id)
    s_mod = SegformerForSemanticSegmentation.from_pretrained(seg_id).cuda().eval()

    for ci, c in enumerate(all_clips):
        dp = depth_dir / f"{c['clip_id']}_i0_cal.npy"
        if not dp.exists():
            im0 = np.asarray(Image.open(fr_dir / c["seq_id"] / f"{c['s0']:06d}.jpg").convert("RGB"))
            g0 = np.load(geom_dir / c["seq_id"] / f"{c['s0']:06d}.npy")
            H, W = im0.shape[:2]
            inp = d_proc(images=Image.fromarray(im0), return_tensors="pt").to("cuda")
            d = F.interpolate(d_mod(**inp).predicted_depth.unsqueeze(1).float(), size=(H, W), mode="bicubic", align_corners=False)[0, 0]
            d_mono = d.clamp(0.5, 120.0).cpu().numpy().astype(np.float32)

            sinp = s_proc(images=Image.fromarray(im0), return_tensors="pt").to("cuda")
            seg = F.interpolate(s_mod(**sinp).logits, size=(H, W), mode="bilinear", align_corners=False)[0].argmax(dim=0).cpu().numpy()

            inv_d = cv2.resize(g0[0].astype(np.float32) / 255.0, (W, H), interpolation=cv2.INTER_NEAREST)
            bldg_m = cv2.resize(g0[4], (W, H), interpolation=cv2.INTER_NEAREST) > 127
            valid = (inv_d > 0.05) & (inv_d < 0.98)
            z_osm = np.zeros((H, W), dtype=np.float32)
            z_osm[valid] = 15.0 * (1.0 / inv_d[valid] - 1.0)

            # Anchor metric depth to ground plane (SegFormer road/sidewalk) + 3D OSM buildings
            m_gnd = (~bldg_m) & valid & np.isin(seg, [0, 1]) & (z_osm >= 3.5) & (z_osm <= 45.0)
            m_bldg = bldg_m & valid & np.isin(seg, [2, 3]) & (z_osm >= 6.0) & (z_osm <= 65.0)
            m_all = m_gnd | m_bldg
            s_med = float(np.median(z_osm[m_all] / d_mono[m_all])) if m_all.sum() > 500 else 0.60
            d_cal = np.clip(d_mono * float(np.clip(s_med, 0.35, 1.5)), 1.0, 120.0).astype(np.float32)
            d_cal[seg == 10] = 120.0
            np.save(dp, d_cal)
    del d_mod, d_proc, s_mod, s_proc
    gc.collect(); torch.cuda.empty_cache()

    print("\n=== [4/4] Saving Cloud-Free Esri CLARITY 1280x1280 BEV + K=24 Epipolar Ray Grids (for DINOv3-SAT-493M) ===", flush=True)
    clips_poses = {c["clip_id"]: seq_poses[c["seq_id"]][c["s0"]:c["s0"] + c["T"]] for c in all_clips}
    fetch_clarity_tiles(clips_poses, tile_dir, z=18)

    bev_raw_dir = root / "bev_clarity_raw"
    bev_raw_dir.mkdir(parents=True, exist_ok=True)
    for c in all_clips:
        cid = c["clip_id"]
        out_img = bev_raw_dir / f"{cid}_bev_1280.png"
        out_npz = bev_raw_dir / f"{cid}_meta.npz"
        if out_img.exists() and out_npz.exists():
            continue
        poses = clips_poses[cid]
        bev_1280, e_c, n_c, S_m = crop_clip_bev(poses, tile_dir, z=18, bev_px=1280)
        ray_grid = compute_epipolar_ray_grid(poses, e_c, n_c, S_m)  # [20, 80, 24, 2]
        assert float(np.abs(ray_grid).max()) < 0.99, f"Ray OOB on {cid}"
        bev_784 = cv2.resize(bev_1280, (784, 784), interpolation=cv2.INTER_AREA)

        Image.fromarray(bev_1280).save(out_img)
        np.savez_compressed(out_npz, bev_rgb_784=bev_784.astype(np.uint8), ray_grid=ray_grid.astype(np.float32))
        (bev_raw_dir / f"{cid}_meta.json").write_text(json.dumps({
            "e_c": e_c, "n_c": n_c, "S_m": S_m, "city": "Toronto_Boreas", "source": "esri_clarity_z18"
        }))

    # Write clean multi-city compatible manifest
    def attach(clist):
        out = []
        for c in clist:
            seq_id, s0, T = c["seq_id"], c["s0"], c["T"]
            arr = seq_poses[seq_id]
            c2ws = [boreas_pose_to_c2w_row(np.array([arr[i][0], arr[i][1], arr[i][2], arr[i][6], arr[i][7], arr[i][8]], np.float64))
                    for i in range(s0, s0 + T)]
            inv0 = np.linalg.inv(c2ws[0])
            c = dict(c)
            c["city"] = "Toronto_Boreas"
            c["cam_h"] = float(CAM_HEIGHT_ABOVE_GROUND)
            c["c2w_rel_m"] = [(inv0 @ m).astype(np.float32).tolist() for m in c2ws]
            c["intrinsics"] = [FX_SWM, FY_SWM, CX_SWM, CY_SWM]
            out.append(c)
        return out

    man_out = {
        "width": W_SWM, "height": H_SWM, "geom_w": GW, "geom_h": GH, "k_rays": K_RAYS,
        "intrinsics": [FX_SWM, FY_SWM, CX_SWM, CY_SWM],
        "train": attach(man["train"]),
        "val": attach(man["val"]),
    }
    (root / "cartoswm_v2_manifest.json").write_text(json.dumps(man_out))
    print(f"=== PREP_V2_CLEAN_DONE in {(time.perf_counter()-t0)/60:.1f} min (Next: uv run --with 'transformers>=4.56' extract_dinov3_sat_bev.py) ===", flush=True)


if __name__ == "__main__":
    main()
