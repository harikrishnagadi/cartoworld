"""Pure OpenStreetMap 3D perspective layout projector & GIS map-edit utilities (zero proprietary HD maps)."""

from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .geometry import latlon_to_enu

ROAD_WIDTH_BY_CLASS: Dict[str, float] = {
    "motorway": 14.0,
    "trunk": 13.0,
    "primary": 13.5,
    "secondary": 11.0,
    "tertiary": 9.0,
    "unclassified": 7.0,
    "residential": 7.0,
    "living_street": 5.5,
    "service": 4.5,
    "pedestrian": 6.0,
    "footway": 2.4,
    "cycleway": 2.2,
    "path": 2.0,
    "track": 3.0,
}

DRIVEABLE_CLASSES = {
    "motorway",
    "trunk",
    "primary",
    "secondary",
    "tertiary",
    "unclassified",
    "residential",
    "living_street",
    "service",
    "primary_link",
    "secondary_link",
    "tertiary_link",
}

_NUM_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)")


def _parse_float_tag(val: Optional[str]) -> Optional[float]:
    if not val:
        return None
    m = _NUM_RE.search(str(val))
    return float(m.group(1)) if m else None


def _clip_polygon_near_z(pts_cam: np.ndarray, z_near: float = 0.6) -> Optional[np.ndarray]:
    if len(pts_cam) < 2:
        return None
    out = []
    n = len(pts_cam)
    for i in range(n):
        a, b = pts_cam[i], pts_cam[(i + 1) % n]
        a_in, b_in = a[2] >= z_near, b[2] >= z_near
        if a_in:
            out.append(a)
        if a_in != b_in:
            t = (z_near - a[2]) / (b[2] - a[2] + 1e-12)
            out.append(a + t * (b - a))
    return np.asarray(out, dtype=np.float32) if len(out) >= 3 else None


def _clip_segment_near_z(
    a: np.ndarray, b: np.ndarray, z_near: float = 0.6
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    a_in, b_in = a[2] >= z_near, b[2] >= z_near
    if not a_in and not b_in:
        return None
    if a_in and b_in:
        return a, b
    t = (z_near - a[2]) / (b[2] - a[2] + 1e-12)
    inter = a + t * (b - a)
    return (a, inter) if a_in else (inter, b)


class OpenOSM3DProjector:
    """
    Fast 3D OpenStreetMap perspective layout renderer in metric ENU coordinates.
    Projects road surfaces, curbs, centerlines, crossings, and extruded 3D building walls
    into any target pinhole camera (lat, lon, z_m, az, pitch, K) with near-plane clipping.
    """

    def __init__(self, osm_json_path: Path, origin_lat: float, origin_lon: float):
        self.origin_lat = origin_lat
        self.origin_lon = origin_lon
        raw = json.loads(Path(osm_json_path).read_text())
        nodes: Dict[int, Tuple[float, float]] = {}
        self.crossings: List[Tuple[float, float]] = []

        for el in raw.get("elements", []):
            if el.get("type") == "node":
                ex, ey = latlon_to_enu(float(el["lat"]), float(el["lon"]), origin_lat, origin_lon)
                nodes[int(el["id"])] = (ex, ey)
                if el.get("tags", {}).get("highway") == "crossing":
                    self.crossings.append((ex, ey))

        self.roads: List[dict] = []
        self.walls: List[dict] = []

        for el in raw.get("elements", []):
            if el.get("type") != "way":
                continue
            tags = el.get("tags", {})
            pts = [nodes[nid] for nid in el.get("nodes", []) if nid in nodes]
            if len(pts) < 2:
                continue
            arr = np.asarray(pts, dtype=np.float32)

            if "building" in tags and len(pts) >= 3:
                h = _parse_float_tag(tags.get("height"))
                if h is None:
                    lvls = _parse_float_tag(tags.get("building:levels"))
                    h = (lvls * 3.6 + 2.5) if (lvls is not None and 1 <= lvls <= 40) else 17.5
                h = float(np.clip(h, 3.5, 95.0))
                for i in range(len(arr) - 1):
                    p0, p1 = arr[i], arr[i + 1]
                    d = p1 - p0
                    seg_len = float(np.hypot(d[0], d[1]))
                    if seg_len < 0.5:
                        continue
                    nx, ny = -d[1] / seg_len, d[0] / seg_len
                    self.walls.append({"p0": p0, "p1": p1, "h": h, "mid": 0.5 * (p0 + p1), "n2d": (nx, ny)})

            elif "highway" in tags:
                hw = tags["highway"]
                w = _parse_float_tag(tags.get("width"))
                if w is None:
                    lanes = _parse_float_tag(tags.get("lanes"))
                    w = lanes * 3.3 if (lanes is not None and 1 <= lanes <= 10) else ROAD_WIDTH_BY_CLASS.get(hw, 6.0)
                w = float(np.clip(w, 1.8, 28.0))
                driveable = hw in DRIVEABLE_CLASSES
                for i in range(len(arr) - 1):
                    p0, p1 = arr[i], arr[i + 1]
                    d = p1 - p0
                    seg_len = float(np.hypot(d[0], d[1]))
                    if seg_len < 0.3:
                        continue
                    n_sub = max(1, int(math.ceil(seg_len / 12.0)))
                    for s in range(n_sub):
                        a = p0 + (s / n_sub) * d
                        b = p0 + ((s + 1) / n_sub) * d
                        perp = np.array([-d[1] / seg_len, d[0] / seg_len], dtype=np.float32) * (0.5 * w)
                        quad = np.stack([a - perp, b - perp, b + perp, a + perp], axis=0)
                        self.roads.append(
                            {"quad": quad, "a": a, "b": b, "mid": 0.5 * (a + b), "driveable": driveable}
                        )

        self.wall_mids = (
            np.asarray([w["mid"] for w in self.walls], dtype=np.float32) if self.walls else np.zeros((0, 2), np.float32)
        )
        self.road_mids = (
            np.asarray([r["mid"] for r in self.roads], dtype=np.float32) if self.roads else np.zeros((0, 2), np.float32)
        )
        self.cross_arr = (
            np.asarray(self.crossings, dtype=np.float32) if self.crossings else np.zeros((0, 2), np.float32)
        )

    def render_perspective(
        self,
        lat: float,
        lon: float,
        azimuth_deg: float,
        W: int = 832,
        H: int = 480,
        K: Optional[np.ndarray] = None,
        cam_height_m: float = 1.5,
        pitch_deg: float = 0.0,
        max_range_m: float = 140.0,
    ) -> np.ndarray:
        cam_e, cam_n = latlon_to_enu(lat, lon, self.origin_lat, self.origin_lon)
        cam_pos = np.array([cam_e, cam_n, cam_height_m], dtype=np.float32)

        if K is None:
            fx = fy = 0.68 * W
            cx, cy = 0.5 * W, 0.5 * H
        else:
            fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

        psi, theta = math.radians(azimuth_deg), math.radians(pitch_deg)
        fwd = np.array(
            [math.sin(psi) * math.cos(theta), math.cos(psi) * math.cos(theta), math.sin(theta)], dtype=np.float32
        )
        right = np.array([math.cos(psi), -math.sin(psi), 0.0], dtype=np.float32)
        down = np.cross(fwd, right).astype(np.float32)
        down /= np.linalg.norm(down) + 1e-8
        R_wc = np.stack([right, down, fwd], axis=0)

        def world_to_cam(pts3: np.ndarray) -> np.ndarray:
            return (pts3 - cam_pos[None, :]) @ R_wc.T

        def cam_to_px(pts_c: np.ndarray) -> np.ndarray:
            return np.stack([fx * (pts_c[:, 0] / pts_c[:, 2]) + cx, fy * (pts_c[:, 1] / pts_c[:, 2]) + cy], axis=-1)

        canvas = np.zeros((H, W, 3), dtype=np.uint8)
        horiz_v = int(np.clip(round(cy + fy * math.tan(theta)), 0, H))
        canvas[:horiz_v, :] = (32, 52, 92)
        canvas[horiz_v:, :] = (76, 84, 78)

        c_xy, fwd_xy = np.array([cam_e, cam_n], dtype=np.float32), fwd[:2]

        if len(self.road_mids) > 0:
            diff = self.road_mids - c_xy[None, :]
            dist2 = diff[:, 0] ** 2 + diff[:, 1] ** 2
            dot_f = diff[:, 0] * fwd_xy[0] + diff[:, 1] * fwd_xy[1]
            cand_idx = np.where((dist2 < max_range_m**2) & (dot_f > -15.0))[0]
            for pass_drive in (False, True):
                for idx in cand_idx:
                    rd = self.roads[int(idx)]
                    if rd["driveable"] != pass_drive:
                        continue
                    q3 = np.concatenate([rd["quad"], np.zeros((4, 1), dtype=np.float32)], axis=1)
                    qc = world_to_cam(q3)
                    clipped = _clip_polygon_near_z(qc, 0.6)
                    if clipped is None:
                        continue
                    px = np.rint(cam_to_px(clipped)).astype(np.int32)
                    cv2.fillPoly(canvas, [px], (46, 50, 62) if pass_drive else (94, 128, 98))
                    if pass_drive:
                        for e0, e1 in ((0, 1), (2, 3)):
                            seg = _clip_segment_near_z(qc[e0], qc[e1], 0.6)
                            if seg is not None:
                                sp = np.rint(cam_to_px(np.stack(seg))).astype(np.int32)
                                cv2.line(canvas, tuple(sp[0]), tuple(sp[1]), (0, 210, 225), 2, cv2.LINE_AA)
                        a3 = np.array([rd["a"][0], rd["a"][1], 0.02], dtype=np.float32)
                        b3 = np.array([rd["b"][0], rd["b"][1], 0.02], dtype=np.float32)
                        segc = _clip_segment_near_z(world_to_cam(a3[None, :])[0], world_to_cam(b3[None, :])[0], 0.6)
                        if segc is not None:
                            sp = np.rint(cam_to_px(np.stack(segc))).astype(np.int32)
                            cv2.line(canvas, tuple(sp[0]), tuple(sp[1]), (235, 215, 50), 1, cv2.LINE_AA)

        if len(self.cross_arr) > 0:
            cdiff = self.cross_arr - c_xy[None, :]
            cd2 = cdiff[:, 0] ** 2 + cdiff[:, 1] ** 2
            cdot = cdiff[:, 0] * fwd_xy[0] + cdiff[:, 1] * fwd_xy[1]
            for idx in np.where((cd2 < 80.0**2) & (cdot > 1.0))[0]:
                cx_, cy_ = self.cross_arr[int(idx)]
                patch = np.array(
                    [
                        [cx_ - 1.8, cy_ - 1.8, 0.03],
                        [cx_ + 1.8, cy_ - 1.8, 0.03],
                        [cx_ + 1.8, cy_ + 1.8, 0.03],
                        [cx_ - 1.8, cy_ + 1.8, 0.03],
                    ],
                    dtype=np.float32,
                )
                cl = _clip_polygon_near_z(world_to_cam(patch), 0.6)
                if cl is not None:
                    cv2.fillPoly(canvas, [np.rint(cam_to_px(cl)).astype(np.int32)], (240, 240, 245))

        if len(self.wall_mids) > 0:
            wdiff = self.wall_mids - c_xy[None, :]
            wd2 = wdiff[:, 0] ** 2 + wdiff[:, 1] ** 2
            wdot = wdiff[:, 0] * fwd_xy[0] + wdiff[:, 1] * fwd_xy[1]
            cand_w = np.where((wd2 < max_range_m**2) & (wdot > -10.0))[0]
            for idx in cand_w[np.argsort(-wd2[cand_w])]:
                w = self.walls[int(idx)]
                p0, p1, h = w["p0"], w["p1"], w["h"]
                q3 = np.array(
                    [[p0[0], p0[1], 0.0], [p1[0], p1[1], 0.0], [p1[0], p1[1], h], [p0[0], p0[1], h]],
                    dtype=np.float32,
                )
                qc = world_to_cam(q3)
                clipped = _clip_polygon_near_z(qc, 0.6)
                if clipped is None:
                    continue
                px = np.rint(cam_to_px(clipped)).astype(np.int32)
                nx, ny = w["n2d"]
                shade = 0.55 + 0.45 * abs(nx * 0.7 + ny * 0.7)
                fade = float(np.clip(1.0 - math.sqrt(float(wd2[int(idx)])) / (max_range_m * 1.15), 0.35, 1.0))
                col = (
                    int(np.clip(225 * shade * fade, 60, 245)),
                    int(np.clip(110 * shade * fade, 35, 150)),
                    int(np.clip(95 * (1.2 - 0.3 * shade) * fade, 35, 140)),
                )
                cv2.fillPoly(canvas, [px], col)
                cv2.polylines(canvas, [px], True, (30, 22, 24), 1, cv2.LINE_AA)
                top_seg = _clip_segment_near_z(qc[2], qc[3], 0.6)
                if top_seg is not None:
                    tp = np.rint(cam_to_px(np.stack(top_seg))).astype(np.int32)
                    cv2.line(canvas, tuple(tp[0]), tuple(tp[1]), (255, 220, 180), 1, cv2.LINE_AA)

        return canvas


def make_osm_infill_building(
    base_osm: OpenOSM3DProjector,
    ref_lat: float,
    ref_lon: float,
    ref_az_deg: float,
    along_m: float = 32.0,
    right_m: float = 12.0,
    width_m: float = 16.0,
    depth_m: float = 18.0,
    height_m: float = 28.0,
) -> OpenOSM3DProjector:
    """Insert a parametric 3D building directly into the vector OSM scene for GIS map-editable simulation."""
    m = copy.copy(base_osm)
    m.walls = list(base_osm.walls)
    e0, n0 = latlon_to_enu(ref_lat, ref_lon, base_osm.origin_lat, base_osm.origin_lon)
    az_r = math.radians(ref_az_deg)
    fwd = np.array([math.sin(az_r), math.cos(az_r)], dtype=np.float32)
    right = np.array([math.cos(az_r), -math.sin(az_r)], dtype=np.float32)
    c_en = np.array([e0, n0], dtype=np.float32) + along_m * fwd + right_m * right
    hw, hd = width_m * 0.5, depth_m * 0.5
    corners = [
        c_en - hd * fwd - hw * right,
        c_en + hd * fwd - hw * right,
        c_en + hd * fwd + hw * right,
        c_en - hd * fwd + hw * right,
    ]
    for i in range(4):
        p0, p1 = corners[i], corners[(i + 1) % 4]
        d = p1 - p0
        seg_len = float(np.hypot(d[0], d[1]))
        nx, ny = -d[1] / seg_len, d[0] / seg_len
        m.walls.append({"p0": p0, "p1": p1, "h": height_m, "mid": 0.5 * (p0 + p1), "n2d": (nx, ny)})
    m.wall_mids = np.asarray([w["mid"] for w in m.walls], dtype=np.float32)
    return m
