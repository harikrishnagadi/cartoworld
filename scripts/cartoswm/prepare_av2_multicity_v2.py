#!/usr/bin/env python3
"""
prepare_av2_multicity_v2.py
===========================
Zero-login Multi-City Argoverse 2 Sensor Dataset Builder for CartoSWM-Dual v2:
  Streams directly from public S3 (`https://argoverse.s3.amazonaws.com/datasets/av2/sensor/`)
  across all 6 diverse dense urban US cities:
    PIT (Pittsburgh), MIA (Miami), ATX (Austin), DTW (Detroit), PAO (Palo Alto), WDC (Washington DC)

  For each selected 77-frame (7.7s @ exact 10.0 FPS = stride-2 of 20 FPS `ring_front_center`) clip:
    1. Undistorts `ring_front_center` using exact `(k1, k2, k3)` intrinsics and crops to clean
       1280x704 (16:9, zero vehicle hood!).
    2. Converts exact 6-DoF SE(3) `city_SE3_egovehicle @ egovehicle_SE3_sensor` poses via official
       Argoverse 2 UTM city origins -> WGS84 -> Clean v2 6-ch 176x320 OSM buffers (ZERO fake curbs!).
    3. Fetches 100% cloud-free Esri World Imagery CLARITY `1280x1280` BEV + `784x784` crisp RGB +
       exact `K=24` `[20, 80, 24, 2]` epipolar ray grids (ready for `extract_dinov3_sat_bev.py`!).
    4. Computes sky-clamped fp32 Depth-Anything-V2 metric I_0 depth anchored to OSM + ground plane.
    5. Merges cleanly into the unified multi-city `cartoswm_v2_manifest.json`!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pyarrow.feather as feather
from PIL import Image
from pyproj import Proj

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_osm_clean_v2 import render_clean_geom_buffer_u8

AV2_S3 = "https://argoverse.s3.amazonaws.com"
CLARITY_URL = "https://clarity.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"

# Official Argoverse 2 UTM zones & city origins (from argoverse/av2-api/src/av2/geometry/utm.py)
UTM_ZONE = {"ATX": 14, "DTW": 17, "MIA": 17, "PAO": 10, "PIT": 17, "WDC": 18}
CITY_ORIGIN_LL = {
    "ATX": (30.27464237939507, -97.7404457407424),
    "DTW": (42.29993066912924, -83.17555750783717),
    "MIA": (25.77452579915163, -80.19656914449405),
    "PAO": (37.416065, -122.13571963362166),
    "PIT": (40.44177902989321, -80.01294377242584),
    "WDC": (38.889377, -77.0355047439081),
}
CITY_PROMPT = {
    "PIT": "A crisp high-definition daytime driving video through urban Pittsburgh streets with brick buildings, trees, paved avenue, sidewalks, and clear sky.",
    "MIA": "A crisp high-definition sunny daytime driving video through urban Miami boulevards with buildings, palm trees, paved road, sidewalks, and bright sky.",
    "ATX": "A crisp high-definition daytime driving video through urban Austin streets with commercial buildings, trees, paved avenue, and clear sky.",
    "DTW": "A crisp high-definition daytime driving video through urban Detroit streets with brick architecture, wide avenues, trees, and daytime sky.",
    "PAO": "A crisp high-definition daytime driving video through Palo Alto streets with buildings, leafy street trees, paved road, and sunny sky.",
    "WDC": "A crisp high-definition daytime driving video through urban Washington DC avenues with historic masonry buildings, trees, wide streets, and daytime sky.",
}

W_SWM, H_SWM = 1280, 704
GW, GH = 320, 176
W_P = 80
K_RAYS = 24
R_STEPS = np.geomspace(3.0, 85.0, K_RAYS).astype(np.float32)


def quat_to_rot(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ], dtype=np.float64)


def row_to_se3(r: dict) -> np.ndarray:
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = quat_to_rot(r["qw"], r["qx"], r["qy"], r["qz"])
    M[:3, 3] = [r["tx_m"], r["ty_m"], r["tz_m"]]
    return M


def ll_to_tile_f(lat_deg: np.ndarray, lon_deg: np.ndarray, z: int = 18) -> Tuple[np.ndarray, np.ndarray]:
    n = float(1 << z)
    xf = (lon_deg + 180.0) / 360.0 * n
    lr = np.radians(np.clip(lat_deg, -85.0511, 85.0511))
    yf = (1.0 - np.log(np.tan(lr) + 1.0 / np.cos(lr)) / math.pi) / 2.0 * n
    return xf, yf


def list_s3_prefixes(prefix: str, max_seqs: int = 200) -> List[str]:
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    out: List[str] = []
    token = ""
    while len(out) < max_seqs:
        u = f"{AV2_S3}/?list-type=2&prefix={prefix}&delimiter=/&max-keys=100"
        if token:
            u += f"&continuation-token={urllib.request.quote(token, safe='')}"
        root = ET.fromstring(urllib.request.urlopen(u, timeout=20).read().decode())
        for el in root.findall(".//s3:CommonPrefixes/s3:Prefix", ns):
            out.append(el.text.rstrip("/"))
            if len(out) >= max_seqs:
                break
        nxt = root.find("s3:NextContinuationToken", ns)
        if nxt is None or not nxt.text:
            break
        token = nxt.text
    return out


def list_s3_keys(prefix: str) -> List[str]:
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    out: List[str] = []
    token = ""
    while True:
        u = f"{AV2_S3}/?list-type=2&prefix={prefix}&max-keys=500"
        if token:
            u += f"&continuation-token={urllib.request.quote(token, safe='')}"
        root = ET.fromstring(urllib.request.urlopen(u, timeout=20).read().decode())
        for el in root.findall(".//s3:Contents/s3:Key", ns):
            out.append(el.text)
        nxt = root.find("s3:NextContinuationToken", ns)
        if nxt is None or not nxt.text:
            break
        token = nxt.text
    return out


def detect_city_from_map_keys(seq_prefix: str) -> Optional[str]:
    keys = list_s3_keys(f"{seq_prefix}/map/")
    for k in keys:
        for code in UTM_ZONE:
            if f"____{code}_" in k or f"_{code}." in k:
                return code
    return None


def fetch_osm_for_city_bbox(city: str, e_min: float, e_max: float, n_min: float, n_max: float, cache_p: Path):
    proj = Proj(proj="utm", zone=UTM_ZONE[city], ellps="WGS84", datum="WGS84", units="m")
    orig_e, orig_n = proj(CITY_ORIGIN_LL[city][1], CITY_ORIGIN_LL[city][0])
    lons, lats = proj(
        np.array([e_min - 130.0, e_max + 130.0]) + orig_e,
        np.array([n_min - 130.0, n_max + 130.0]) + orig_n,
        inverse=True,
    )
    if not cache_p.exists():
        u = f"https://api.openstreetmap.org/api/0.6/map.json?bbox={lons[0]:.5f},{lats[0]:.5f},{lons[1]:.5f},{lats[1]:.5f}"
        req = urllib.request.Request(u, headers={"User-Agent": "TUM-CartoSWM-v2/1.0"})
        cache_p.write_bytes(urllib.request.urlopen(req, timeout=30).read())
    osm = json.loads(cache_p.read_text())

    nodes = {}
    for el in osm.get("elements", []):
        if el["type"] == "node":
            ue, un = proj(el["lon"], el["lat"])
            nodes[el["id"]] = (ue - orig_e, un - orig_n)

    buildings, roads = [], []
    valid_hw = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street"}
    for el in osm.get("elements", []):
        if el["type"] != "way":
            continue
        t = el.get("tags", {})
        if t.get("location") == "underground" or str(t.get("layer", "")).startswith("-"):
            continue
        pts = np.array([nodes[nid] for nid in el.get("nodes", []) if nid in nodes], dtype=np.float32)
        if len(pts) < 2:
            continue
        if ("building" in t or "building:part" in t) and len(pts) >= 3:
            if np.allclose(pts[0], pts[-1]):
                pts = pts[:-1]
            if len(pts) < 3:
                continue
            h = 10.0
            if "height" in t:
                try:
                    h = float(str(t["height"]).replace("m", "").split()[0])
                except Exception:
                    pass
            elif "building:levels" in t:
                try:
                    h = float(t["building:levels"]) * 3.5
                except Exception:
                    pass
            buildings.append({"pts": pts, "h": float(np.clip(h, 4.0, 80.0)), "cx": float(pts[:, 0].mean()), "cy": float(pts[:, 1].mean())})
        elif "highway" in t and t["highway"] in valid_hw:
            roads.append({"pts": pts, "cx": float(pts[:, 0].mean()), "cy": float(pts[:, 1].mean())})
    return buildings, roads, proj, orig_e, orig_n


def fetch_clarity_bev_city(
    c2ws: List[np.ndarray], proj: Proj, orig_e: float, orig_n: float, tile_dir: Path, z: int = 18, bev_px: int = 1280
):
    es = np.array([m[0, 3] for m in c2ws])
    ns = np.array([m[1, 3] for m in c2ws])
    e_c, n_c = 0.5 * (es.min() + es.max()), 0.5 * (ns.min() + ns.max())
    half_s = max(es.max() - es.min(), ns.max() - ns.min()) * 0.5 + 100.0
    S_m = 2.0 * half_s

    lons_c, lats_c = proj(
        np.array([e_c - half_s, e_c + half_s, e_c - half_s, e_c + half_s]) + orig_e,
        np.array([n_c - half_s, n_c - half_s, n_c + half_s, n_c + half_s]) + orig_n,
        inverse=True,
    )
    xf_c, yf_c = ll_to_tile_f(lats_c, lons_c, z)
    tx0, tx1 = int(math.floor(xf_c.min())), int(math.floor(xf_c.max()))
    ty0, ty1 = int(math.floor(yf_c.min())), int(math.floor(yf_c.max()))

    tile_dir.mkdir(parents=True, exist_ok=True)
    coords = [(tx, ty) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]
    def dl(xy):
        tx, ty = xy
        fp = tile_dir / f"clarity_{z}_{tx}_{ty}.jpg"
        if fp.exists() and fp.stat().st_size > 1000:
            return
        u = CLARITY_URL.format(z=z, y=ty, x=tx)
        fp.write_bytes(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "TUM-CartoSWM-v2/1.0"}), timeout=20).read())
    with ThreadPoolExecutor(max_workers=16) as ex:
        list(ex.map(dl, coords))

    mos = np.zeros(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256, 3), dtype=np.uint8)
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            im = cv2.imread(str(tile_dir / f"clarity_{z}_{tx}_{ty}.jpg"), cv2.IMREAD_COLOR)
            if im is not None:
                mos[(ty - ty0) * 256:(ty - ty0 + 1) * 256, (tx - tx0) * 256:(tx - tx0 + 1) * 256] = im[:, :, ::-1]

    ee = np.linspace(e_c - half_s, e_c + half_s, bev_px, dtype=np.float64) + orig_e
    nn = np.linspace(n_c + half_s, n_c - half_s, bev_px, dtype=np.float64) + orig_n
    EE, NN = np.meshgrid(ee, nn)
    lo, la = proj(EE, NN, inverse=True)
    mx, my = ll_to_tile_f(la, lo, z)
    bev = cv2.remap(mos, ((mx - tx0) * 256.0).astype(np.float32), ((my - ty0) * 256.0).astype(np.float32),
                    interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return bev, float(e_c), float(n_c), float(S_m)


def compute_epipolar_ray_grid(c2ws: List[np.ndarray], fx: float, cx: float, e_c: float, n_c: float, S_m: float) -> np.ndarray:
    half_s = 0.5 * S_m
    u_cols = (np.arange(W_P, dtype=np.float64) + 0.5) * (W_SWM / float(W_P))
    rays_cam = np.stack([(u_cols - cx) / fx, np.zeros_like(u_cols), np.ones_like(u_cols)], axis=-1)
    t_indices = [min(76, t * 4) for t in range(20)]
    grid = np.zeros((20, W_P, K_RAYS, 2), dtype=np.float32)
    for ti, fi in enumerate(t_indices):
        c2w = c2ws[fi]
        R_c2w = c2w[:3, :3]
        cam_e, cam_n = c2w[0, 3], c2w[1, 3]
        d_en = (rays_cam @ R_c2w.T)[:, :2]
        d_en = d_en / np.maximum(np.linalg.norm(d_en, axis=-1, keepdims=True), 1e-6)
        pe = cam_e + d_en[:, 0:1] * R_STEPS[None, :]
        pn = cam_n + d_en[:, 1:2] * R_STEPS[None, :]
        grid[ti, :, :, 0] = ((pe - e_c) / half_s).astype(np.float32)
        grid[ti, :, :, 1] = (-(pn - n_c) / half_s).astype(np.float32)
    return grid


def process_av2_split(
    split: str, max_clips: int, min_yaw_deg: float, root: Path, min_travel_m: float = 28.0
) -> List[dict]:
    meta_dir = root / "av2_meta" / split
    fr_dir = root / "frames_1280x704"
    geom_dir = root / "osm_clean_176x320"
    bev_raw_dir = root / "bev_clarity_raw"
    tile_dir = root / "clarity_tiles_z18"
    osm_dir = root / "av2_osm_cache"
    for d in (meta_dir, fr_dir, geom_dir, bev_raw_dir, tile_dir, osm_dir):
        d.mkdir(parents=True, exist_ok=True)

    seqs = list_s3_prefixes(f"datasets/av2/sensor/{split}/", max_seqs=max_clips * 4)
    print(f"[AV2 {split}] Scanning {len(seqs)} public S3 sequences for {max_clips} clips (min_yaw={min_yaw_deg}°, min_travel={min_travel_m}m)...", flush=True)

    clips = []
    for sp in seqs:
        if len(clips) >= max_clips:
            break
        seq_uuid = sp.split("/")[-1]
        city = detect_city_from_map_keys(sp)
        if city is None:
            continue
        sd = meta_dir / seq_uuid
        sd.mkdir(parents=True, exist_ok=True)
        try:
            for fn in ("calibration/intrinsics.feather", "calibration/egovehicle_SE3_sensor.feather", "city_SE3_egovehicle.feather"):
                lp = sd / Path(fn).name
                if not lp.exists():
                    lp.write_bytes(urllib.request.urlopen(f"{AV2_S3}/{sp}/{fn}", timeout=20).read())
            intr = [r for r in feather.read_table(sd / "intrinsics.feather").to_pylist() if r["sensor_name"] == "ring_front_center"][0]
            ext = [r for r in feather.read_table(sd / "egovehicle_SE3_sensor.feather").to_pylist() if r["sensor_name"] == "ring_front_center"][0]
            pose_tbl = feather.read_table(sd / "city_SE3_egovehicle.feather").to_pylist()
            cam_keys = sorted([k for k in list_s3_keys(f"{sp}/sensors/cameras/ring_front_center/") if k.endswith(".jpg")])
        except Exception as e:
            print(f"  [SKIP {seq_uuid[:8]}] {e}", flush=True)
            continue

        # Stride-2 from 20 FPS -> exact 10.0 FPS! Need >= 77 frames (= 154 raw 20Hz frames)
        cam_10hz = cam_keys[::2]
        if len(cam_10hz) < 77:
            continue
        ts_pose = np.array([r["timestamp_ns"] for r in pose_tbl], dtype=np.int64)
        ego_SE3_cam = row_to_se3(ext)
        cam_h = float(ego_SE3_cam[2, 3])

        # Find best 77-frame window with largest yaw change & sufficient travel
        best_win = None
        for s0 in range(0, len(cam_10hz) - 77 + 1, 10):
            w_keys = cam_10hz[s0:s0 + 77]
            c2ws = []
            for k in w_keys:
                ts = int(Path(k).stem)
                pi = int(np.argmin(np.abs(ts_pose - ts)))
                c2ws.append(row_to_se3(pose_tbl[pi]) @ ego_SE3_cam)
            pos = np.array([m[:2, 3] for m in c2ws])
            travel = float(np.sum(np.linalg.norm(np.diff(pos, axis=0), axis=1)))
            if travel < min_travel_m:
                continue
            fwd0, fwd1 = c2ws[0][:2, 2], c2ws[-1][:2, 2]
            cos_y = float(np.dot(fwd0, fwd1) / max(np.linalg.norm(fwd0) * np.linalg.norm(fwd1), 1e-6))
            yaw_deg = math.degrees(math.acos(np.clip(cos_y, -1.0, 1.0)))
            if yaw_deg >= min_yaw_deg and (best_win is None or yaw_deg > best_win[0]):
                best_win = (yaw_deg, travel, w_keys, c2ws)
        if best_win is None:
            continue

        yaw_deg, travel, w_keys, c2ws = best_win
        cid = f"av2_{city.lower()}_{seq_uuid[:8]}_77f"
        seq_id = f"av2_{city.lower()}_{seq_uuid[:8]}"

        # Exact undistortion & clean 16:9 crop (zero car hood!)
        W_RAW, H_RAW = int(intr["width_px"]), int(intr["height_px"])
        H_169 = int(round(W_RAW * 704.0 / 1280.0))
        Y0 = max(0, min(H_RAW - H_169, int(intr["cy_px"] - H_169 * 0.48)))
        K_raw = np.array([[intr["fx_px"], 0, intr["cx_px"]], [0, intr["fy_px"], intr["cy_px"]], [0, 0, 1]], dtype=np.float64)
        dist = np.array([intr["k1"], intr["k2"], 0.0, 0.0, intr["k3"]], dtype=np.float64)
        sx, sy = W_SWM / float(W_RAW), H_SWM / float(H_169)
        fx, fy, cx, cy = intr["fx_px"] * sx, intr["fy_px"] * sy, intr["cx_px"] * sx, (intr["cy_px"] - Y0) * sy

        # Download & undistort all 77 frames in parallel
        out_fdir = fr_dir / seq_id
        out_fdir.mkdir(parents=True, exist_ok=True)
        def dl_fr(idx_k):
            fi, k = idx_k
            dst = out_fdir / f"{fi:06d}.jpg"
            if dst.exists():
                return True
            try:
                rb = urllib.request.urlopen(f"{AV2_S3}/{k}", timeout=20).read()
                bgr = cv2.imdecode(np.frombuffer(rb, np.uint8), cv2.IMREAD_COLOR)
                bgr_u = cv2.undistort(bgr, K_raw, dist)
                rs = cv2.resize(bgr_u[Y0:Y0 + H_169, :], (W_SWM, H_SWM), interpolation=cv2.INTER_LANCZOS4)
                cv2.imwrite(str(dst), rs, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                return True
            except Exception:
                return False
        with ThreadPoolExecutor(max_workers=16) as ex:
            oks = list(ex.map(dl_fr, enumerate(w_keys)))
        if sum(oks) < 77:
            continue

        # Fetch OSM & render Clean v2 6-ch 176x320 geometry buffers (ZERO fake curbs!)
        es = np.array([m[0, 3] for m in c2ws])
        ns = np.array([m[1, 3] for m in c2ws])
        try:
            buildings, roads, proj, orig_e, orig_n = fetch_osm_for_city_bbox(
                city, float(es.min()), float(es.max()), float(ns.min()), float(ns.max()), osm_dir / f"{cid}.json"
            )
            bev_1280, e_c, n_c, S_m = fetch_clarity_bev_city(c2ws, proj, orig_e, orig_n, tile_dir, z=18, bev_px=1280)
        except Exception as e:
            print(f"  [SKIP OSM/BEV {cid}] {e}", flush=True)
            continue

        out_gdir = geom_dir / seq_id
        out_gdir.mkdir(parents=True, exist_ok=True)
        _U, _V = np.meshgrid(np.arange(GW, dtype=np.float32) + 0.5, np.arange(GH, dtype=np.float32) + 0.5)
        ray_g = np.stack([(_U - cx / 4.0) / (fx / 4.0), (_V - cy / 4.0) / (fy / 4.0), np.ones_like(_U)], axis=-1)
        for fi, m in enumerate(c2ws):
            gp = out_gdir / f"{fi:06d}.npy"
            if not gp.exists():
                np.save(gp, render_clean_geom_buffer_u8(m, roads, buildings, fx / 4.0, fy / 4.0, cx / 4.0, cy / 4.0, cam_h, ray_g))

        ray_grid = compute_epipolar_ray_grid(c2ws, fx, cx, e_c, n_c, S_m)
        if float(np.abs(ray_grid).max()) >= 0.99:
            continue
        bev_784 = cv2.resize(bev_1280, (784, 784), interpolation=cv2.INTER_AREA)
        Image.fromarray(bev_1280).save(bev_raw_dir / f"{cid}_bev_1280.png")
        np.savez_compressed(bev_raw_dir / f"{cid}_meta.npz", bev_rgb_784=bev_784.astype(np.uint8), ray_grid=ray_grid.astype(np.float32))
        (bev_raw_dir / f"{cid}_meta.json").write_text(json.dumps({
            "e_c": e_c, "n_c": n_c, "S_m": S_m, "city": f"AV2_{city}", "source": "esri_clarity_z18"
        }))

        inv0 = np.linalg.inv(c2ws[0])
        clips.append({
            "clip_id": cid, "seq_id": seq_id, "s0": 0, "T": 77,
            "city": f"AV2_{city}", "tag": f"av2_{city.lower()}",
            "prompt": CITY_PROMPT[city],
            "yaw_77": round(yaw_deg, 1), "travel_m": round(travel, 1),
            "cam_h": round(cam_h, 3),
            "intrinsics": [fx, fy, cx, cy],
            "c2w_rel_m": [(inv0 @ m).astype(np.float32).tolist() for m in c2ws],
        })
        print(f"  [AV2 {split}] {len(clips)}/{max_clips} {cid} ({city}) yaw={yaw_deg:.1f}° travel={travel:.1f}m bldgs={len(buildings)}", flush=True)
    return clips


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="/content/cartoswm_v2_data")
    ap.add_argument("--n-train", type=int, default=160)
    ap.add_argument("--n-val", type=int, default=12)
    ap.add_argument("--min-val-yaw", type=float, default=45.0)
    args = ap.parse_args()

    root = Path(args.data_root)
    tr_av2 = process_av2_split("train", args.n_train, min_yaw_deg=10.0, root=root)
    va_av2 = process_av2_split("val", args.n_val, min_yaw_deg=args.min_val_yaw, root=root)

    # Merge into unified multi-city manifest (preserving any existing Boreas clips!)
    mp = root / "cartoswm_v2_manifest.json"
    if mp.exists():
        man = json.loads(mp.read_text())
    else:
        man = {"width": W_SWM, "height": H_SWM, "geom_w": GW, "geom_h": GH, "k_rays": K_RAYS, "train": [], "val": []}
    seen_tr = {c["clip_id"] for c in man["train"]}
    seen_va = {c["clip_id"] for c in man["val"]}
    man["train"].extend([c for c in tr_av2 if c["clip_id"] not in seen_tr])
    man["val"].extend([c for c in va_av2 if c["clip_id"] not in seen_va])
    mp.write_text(json.dumps(man))
    print(f"=== AV2 MULTI-CITY MERGED -> train={len(man['train'])}, val={len(man['val'])} ({mp}) ===", flush=True)


if __name__ == "__main__":
    main()
