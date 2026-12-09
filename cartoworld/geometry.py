"""Metric ENU/WGS84 camera geometry and Atlas-inspired SE(3) RICE ray-frame builders."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

EARTH_RADIUS_M = 6378137.0

NUSCENES_MAP_ORIGINS: Dict[str, Tuple[float, float]] = {
    "boston-seaport": (42.336849169438615, -71.05785369873047),
    "singapore-onenorth": (1.2882100868743724, 103.78475189208984),
    "singapore-hollandvillage": (1.2993652317780957, 103.78217697143555),
    "singapore-queenstown": (1.2782562240223188, 103.76741409301758),
}


def latlon_to_enu(lat: float, lon: float, origin_lat: float, origin_lon: float) -> Tuple[float, float]:
    """Convert WGS84 (lat, lon) degrees into local tangent-plane ENU meters (+X East, +Y North)."""
    m_per_deg_lat = math.radians(1.0) * EARTH_RADIUS_M
    m_per_deg_lon = m_per_deg_lat * math.cos(math.radians(origin_lat))
    return (lon - origin_lon) * m_per_deg_lon, (lat - origin_lat) * m_per_deg_lat


def enu_to_latlon(e_m: float, n_m: float, origin_lat: float, origin_lon: float) -> Tuple[float, float]:
    """Inverse local tangent-plane ENU meters -> WGS84 (lat, lon) degrees."""
    dlat = math.degrees(n_m / EARTH_RADIUS_M)
    dlon = math.degrees(e_m / (EARTH_RADIUS_M * math.cos(math.radians(origin_lat))))
    return origin_lat + dlat, origin_lon + dlon


def pose_to_c2w_3d(
    lat: float,
    lon: float,
    z_m: float,
    az_deg: float,
    pitch_deg: float,
    origin_lat: float,
    origin_lon: float,
) -> np.ndarray:
    """Build exact 4x4 ENU camera-to-world matrix (camera convention: +X right, +Y down, +Z forward)."""
    e, n = latlon_to_enu(lat, lon, origin_lat, origin_lon)
    psi = math.radians(az_deg)
    theta = math.radians(pitch_deg)
    fwd = np.array(
        [math.sin(psi) * math.cos(theta), math.cos(psi) * math.cos(theta), math.sin(theta)],
        dtype=np.float64,
    )
    right = np.array([math.cos(psi), -math.sin(psi), 0.0], dtype=np.float64)
    down = np.cross(fwd, right)
    down /= np.linalg.norm(down) + 1e-12
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = right
    T[:3, 1] = down
    T[:3, 2] = fwd
    T[:3, 3] = [e, n, z_m]
    return T


def build_clip_c2w_and_K(
    ref_frs: List[dict],
    tgt_frs: List[dict],
    origin_lat: float,
    origin_lon: float,
    sx: float,
    sy: float,
    tgt_latent_indices: Tuple[int, ...] = (0, 4, 8, 12),
    pos_scale_m: float = 20.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build clip-local SE(3) poses [N, 4, 4] and per-view scaled intrinsics [N, 3, 3] anchored at target t=0."""
    sel_tgts = [tgt_frs[i] for i in tgt_latent_indices]
    all_frs = list(ref_frs) + sel_tgts
    c2ws = [
        pose_to_c2w_3d(fr["lat"], fr["lon"], fr["z_m"], fr["az"], fr["pitch"], origin_lat, origin_lon)
        for fr in all_frs
    ]
    T_inv_orig = np.linalg.inv(c2ws[len(ref_frs)])

    rel_c2ws, Ks = [], []
    for m, fr in zip(c2ws, all_frs):
        T = (T_inv_orig @ m).astype(np.float32)
        T[:3, 3] /= pos_scale_m
        rel_c2ws.append(T)
        K = np.array(fr["K_1600x900"], dtype=np.float32).copy()
        K[0] *= sx
        K[1] *= sy
        Ks.append(K)
    return torch.from_numpy(np.stack(rel_c2ws, axis=0)), torch.from_numpy(np.stack(Ks, axis=0))


def c2w_K_to_rice_frames_gpu(
    c2w_n: torch.Tensor,
    K_n: torch.Tensor,
    W: int,
    H: int,
    hp: int,
    wp: int,
    drop_cam: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Construct SE(3)-invariant per-patch ray frames T_i^{-1} and T_i for in-attention RICE
    (inspired by World Labs Atlas, arXiv:2612.12474, Appendix A.3.1 & A.3.4), supporting
    exact per-camera intrinsics K_n and orthogonal reflection null cameras S = diag(1,1,1,-1)
    for Camera/Map CFG.
    """
    B, N = c2w_n.shape[0], c2w_n.shape[1]
    dev = c2w_n.device
    us = (torch.arange(wp, device=dev, dtype=torch.float32) + 0.5) * (W / float(wp))
    vs = (torch.arange(hp, device=dev, dtype=torch.float32) + 0.5) * (H / float(hp))
    vv, uu = torch.meshgrid(vs, us, indexing="ij")

    fx = K_n[:, :, 0, 0].view(B, N, 1, 1)
    fy = K_n[:, :, 1, 1].view(B, N, 1, 1)
    cx = K_n[:, :, 0, 2].view(B, N, 1, 1)
    cy = K_n[:, :, 1, 2].view(B, N, 1, 1)

    rx = (uu.view(1, 1, hp, wp) - cx) / fx
    ry = (vv.view(1, 1, hp, wp) - cy) / fy
    rz = torch.ones_like(rx)
    rays_c = F.normalize(torch.stack([rx, ry, rz], dim=-1), dim=-1)

    R_cam = c2w_n[:, :, :3, :3]
    c_cam = c2w_n[:, :, :3, 3]

    z_w = F.normalize(torch.einsum("bnij,bnhwj->bnhwi", R_cam, rays_c), dim=-1)
    down_w = R_cam[:, :, :, 1][:, :, None, None, :].expand_as(z_w)
    x_w = F.normalize(torch.cross(down_w, z_w, dim=-1), dim=-1)
    y_w = F.normalize(torch.cross(z_w, x_w, dim=-1), dim=-1)

    R_patch = torch.stack([x_w, y_w, z_w], dim=-1)
    c_patch = c_cam[:, :, None, None, :].expand(B, N, hp, wp, 3)

    L = N * hp * wp
    R_p = R_patch.reshape(B, L, 3, 3)
    c_p = c_patch.reshape(B, L, 3)

    T_mat = torch.eye(4, device=dev, dtype=torch.float32).view(1, 1, 4, 4).expand(B, L, 4, 4).clone()
    T_mat[:, :, :3, :3] = R_p
    T_mat[:, :, :3, 3] = c_p

    T_inv = torch.eye(4, device=dev, dtype=torch.float32).view(1, 1, 4, 4).expand(B, L, 4, 4).clone()
    Rt = R_p.transpose(-1, -2)
    T_inv[:, :, :3, :3] = Rt
    T_inv[:, :, :3, 3] = -torch.einsum("blij,blj->bli", Rt, c_p)

    # Orthogonal reflection null camera S = diag(1, 1, 1, -1) (det = -1, unreachable by SE(3))
    if drop_cam is not None and drop_cam.any():
        eye4 = torch.eye(4, device=dev, dtype=torch.float32)
        S4 = torch.diag(torch.tensor([1.0, 1.0, 1.0, -1.0], device=dev, dtype=torch.float32))
        for b in range(B):
            if drop_cam[b]:
                T_inv[b] = eye4
                T_mat[b] = S4
    return T_inv, T_mat
