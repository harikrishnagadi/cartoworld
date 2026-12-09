#!/usr/bin/env python3
"""Prepare 12-FPS HD nuScenes clips paired with pure open Overpass 3D OpenStreetMap."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import tarfile
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

from cartoworld.cartography import OpenOSM3DProjector
from cartoworld.geometry import EARTH_RADIUS_M, NUSCENES_MAP_ORIGINS, enu_to_latlon

OVERPASS_MIRRORS = [
    "https://overpass-api.de/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
    "https://z.overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]

NUSCENES_MINI_URL = "https://d36yt3mvayqw5m.cloudfront.net/public/v1.0/v1.0-mini.tgz"


def quat_to_rotmat(q: List[float]) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def cam_pose_to_wgs84(loc: str, ego_t, ego_q, cs_t, cs_q) -> Tuple[float, float, float, float, float]:
    R_we, t_we = quat_to_rotmat(ego_q), np.array(ego_t, dtype=np.float64)
    R_ec, t_ec = quat_to_rotmat(cs_q), np.array(cs_t, dtype=np.float64)
    R_wc = R_we @ R_ec
    t_wc = R_we @ t_ec + t_we
    fwd_w = R_wc[:, 2]
    az_deg = math.degrees(math.atan2(fwd_w[0], fwd_w[1])) % 360.0
    pitch_deg = math.degrees(math.atan2(fwd_w[2], max(math.hypot(fwd_w[0], fwd_w[1]), 1e-6)))
    lat0, lon0 = NUSCENES_MAP_ORIGINS[loc]
    lat, lon = enu_to_latlon(float(t_wc[0]), float(t_wc[1]), lat0, lon0)
    return lat, lon, float(t_wc[2]), float(az_deg), float(pitch_deg)


def fetch_osm_bbox(name: str, bbox: Tuple[float, float, float, float], out_path: Path):
    if out_path.exists() and out_path.stat().st_size > 150_000:
        print(f"[OSM {name}] Cached ({out_path.stat().st_size / 1e6:.2f} MB)", flush=True)
        return
    lon0, lat0, lon1, lat1 = bbox
    q = (
        f"[out:json][timeout:60];("
        f'way["building"]({lat0},{lon0},{lat1},{lon1});'
        f'way["highway"]({lat0},{lon0},{lat1},{lon1});'
        f'node["highway"="crossing"]({lat0},{lon0},{lat1},{lon1});'
        f");(._;>;);out body;"
    )
    for _ in range(2):
        for ep in OVERPASS_MIRRORS:
            try:
                req = urllib.request.Request(ep, data=q.encode("utf-8"), headers={"User-Agent": "CartoWorld/0.1"})
                raw = urllib.request.urlopen(req, timeout=75).read()
                if len(raw) > 150_000 and raw.lstrip().startswith(b"{"):
                    d = json.loads(raw.decode("utf-8"))
                    if len(d.get("elements", [])) > 500:
                        out_path.write_bytes(raw)
                        print(f"[OSM {name}] Saved {len(raw)/1e6:.2f} MB via {ep}", flush=True)
                        return
            except Exception as exc:
                print(f"  [OSM {name}] {ep}: {exc}", flush=True)
        time.sleep(3.0)
    raise RuntimeError(f"Failed Overpass fetch for {name}")


def main():
    ap = argparse.ArgumentParser(description="Prepare 12-FPS HD nuScenes + open 3D OSM dataset for CartoWorld.")
    ap.add_argument("--data-dir", type=Path, default=Path("./data/nuscenes_mini"))
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--clip-len", type=int, default=13)
    args = ap.parse_args()

    root = args.data_dir
    root.mkdir(parents=True, exist_ok=True)
    tgz, meta_dir = root / "v1.0-mini.tgz", root / "v1.0-mini"

    if not meta_dir.exists():
        if not tgz.exists() or tgz.stat().st_size < 4_000_000_000:
            print("[1/4] Downloading nuScenes v1.0-mini (4.17 GB)...", flush=True)
            subprocess.run(["curl", "-L", "--progress-bar", "-o", str(tgz), NUSCENES_MINI_URL], check=True)
        print("[2/4] Extracting camera frames & metadata tables...", flush=True)
        with tarfile.open(tgz, "r:gz") as tf:
            members = [m for m in tf.getmembers() if m.name.startswith(("v1.0-mini/", "samples/CAM_", "sweeps/CAM_"))]
            tf.extractall(root, members=members)
        tgz.unlink(missing_ok=True)

    scenes = json.loads((meta_dir / "scene.json").read_text())
    logs = {x["token"]: x for x in json.loads((meta_dir / "log.json").read_text())}
    samples = {x["token"]: x for x in json.loads((meta_dir / "sample.json").read_text())}
    sdatas = {x["token"]: x for x in json.loads((meta_dir / "sample_data.json").read_text())}
    ego_poses = {x["token"]: x for x in json.loads((meta_dir / "ego_pose.json").read_text())}
    cal_sensors = {x["token"]: x for x in json.loads((meta_dir / "calibrated_sensor.json").read_text())}
    sensors = {x["token"]: x for x in json.loads((meta_dir / "sensor.json").read_text())}

    sample_to_scene = {}
    for sc in scenes:
        tok = sc["first_sample_token"]
        while tok:
            sample_to_scene[tok] = sc["token"]
            tok = samples[tok]["next"]

    cam_channels = ("CAM_FRONT", "CAM_BACK")
    scene_streams: Dict[str, Dict[str, List[dict]]] = defaultdict(lambda: defaultdict(list))
    loc_bounds: Dict[str, List[Tuple[float, float]]] = defaultdict(list)

    for sd in sdatas.values():
        cs = cal_sensors[sd["calibrated_sensor_token"]]
        ch = sensors[cs["sensor_token"]]["channel"]
        if ch not in cam_channels or not (root / sd["filename"]).exists():
            continue
        sc_tok = sample_to_scene.get(sd["sample_token"])
        if sc_tok is None:
            continue
        sc = next(s for s in scenes if s["token"] == sc_tok)
        loc = logs[sc["log_token"]]["location"]
        ep = ego_poses[sd["ego_pose_token"]]
        lat, lon, z_m, az, pitch = cam_pose_to_wgs84(loc, ep["translation"], ep["rotation"], cs["translation"], cs["rotation"])
        scene_streams[sc["name"]][ch].append(
            {
                "token": sd["token"],
                "scene": sc["name"],
                "loc": loc,
                "channel": ch,
                "file": sd["filename"],
                "ts": sd["timestamp"],
                "lat": lat,
                "lon": lon,
                "z_m": z_m,
                "az": az,
                "pitch": pitch,
                "K_1600x900": cs["camera_intrinsic"],
                "desc": sc["description"],
            }
        )
        loc_bounds[loc].append((lat, lon))

    for ch_map in scene_streams.values():
        for frs in ch_map.values():
            frs.sort(key=lambda x: x["ts"])

    osm_dir = root / "osm"
    osm_dir.mkdir(exist_ok=True)
    for loc, pts in loc_bounds.items():
        lats, lons = [p[0] for p in pts], [p[1] for p in pts]
        bbox = (min(lons) - 0.003, min(lats) - 0.0025, max(lons) + 0.003, max(lats) + 0.0025)
        fetch_osm_bbox(loc, bbox, osm_dir / f"osm_{loc}.json")

    val_scenes = {"scene-0103", "scene-0796"}
    all_by_loc: Dict[str, List[dict]] = defaultdict(list)
    for ch_map in scene_streams.values():
        for frs in ch_map.values():
            if "night" not in frs[0]["desc"].lower():
                all_by_loc[frs[0]["loc"]].extend(frs)

    m_per_deg = math.radians(1.0) * EARTH_RADIUS_M
    train_clips, val_clips = [], []
    T = args.clip_len
    for sc_name, ch_map in sorted(scene_streams.items()):
        for ch in cam_channels:
            frs = ch_map.get(ch, [])
            if len(frs) < T + 2 or "night" in frs[0]["desc"].lower():
                continue
            loc = frs[0]["loc"]
            pool = all_by_loc[loc]
            cos_lat = math.cos(math.radians(NUSCENES_MAP_ORIGINS[loc][0]))
            p_lats = np.array([x["lat"] for x in pool], dtype=np.float64)
            p_lons = np.array([x["lon"] for x in pool], dtype=np.float64)
            p_azs = np.array([x["az"] for x in pool], dtype=np.float32)

            stride = 10 if sc_name not in val_scenes else 20
            for s0 in range(0, len(frs) - T + 1, stride):
                sub = frs[s0 : s0 + T]
                trv = sum(
                    math.hypot((sub[k + 1]["lat"] - sub[k]["lat"]) * m_per_deg, (sub[k + 1]["lon"] - sub[k]["lon"]) * m_per_deg * cos_lat)
                    for k in range(T - 1)
                )
                if not (2.5 <= trv <= 28.0):
                    continue
                refs, used, ok_r = [], set(), True
                for wi in (0, T - 1):
                    fw = sub[wi]
                    dists = np.hypot((p_lats - fw["lat"]) * m_per_deg, (p_lons - fw["lon"]) * (m_per_deg * cos_lat))
                    best_i, best_sc = None, 1e9
                    for idx in np.where(dists <= 45.0)[0]:
                        cand = pool[idx]
                        same_sc = cand["scene"] == sc_name
                        dt_s = abs(cand["ts"] - fw["ts"]) / 1e6
                        d = float(dists[idx])
                        if same_sc and (d < 10.0 or dt_s < 2.5):
                            continue
                        da = abs(((float(p_azs[idx]) - fw["az"] + 180.0) % 360.0) - 180.0)
                        if da > 50.0:
                            continue
                        sc_v = d + 0.7 * da + (0.0 if not same_sc else 12.0) + (20.0 if cand["token"] in used else 0.0)
                        if sc_v < best_sc:
                            best_sc, best_i = sc_v, int(idx)
                    if best_i is None:
                        ok_r = False
                        break
                    used.add(pool[best_i]["token"])
                    refs.append(pool[best_i])
                if not ok_r:
                    continue
                clip_obj = {
                    "clip_id": f"{sc_name}_{ch}_{s0:04d}",
                    "scene": sc_name,
                    "loc": loc,
                    "channel": ch,
                    "travel_m": round(trv, 2),
                    "frames": sub,
                    "refs": refs,
                }
                (val_clips if sc_name in val_scenes else train_clips).append(clip_obj)

    man = {"width": args.width, "height": args.height, "clip_len": T, "train": train_clips, "val": val_clips}
    (root / "manifest.json").write_text(json.dumps(man))
    print(f"[4/4] Saved manifest: train={len(train_clips)}, val={len(val_clips)} ({args.width}x{args.height} x {T} @ 12FPS)", flush=True)


if __name__ == "__main__":
    main()
