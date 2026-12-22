#!/usr/bin/env python3
"""
train_v3_ab.py
==============
Head-to-Head A/B Grounding Benchmark on Frozen SWM (Cosmos-Predict2 2B):
  - Option A (`--arch opt_a`): Cosmos-Transfer2.5 Distributed ControlNet (4 cloned SWM DiT blocks
    at [0, 7, 14, 21]) driven by WanVAE-encoded Decomposed 2.5D Cartographic Proxy (exact z=0
    cloud-free orthophoto roads/lanes/curbs + z-buffered 3D OSM buildings & 3D tree canopies).
  - Option B (`--arch opt_b`): Pure Unprojected BEV (`DINOv3-SAT-493M` + 784px Clarity stem +
    Analytical Epipolar Ray Cross-Attention) + Clean 6-ch 3D OSM, distributed across [0, 7, 14, 21].

BOTH Option A and Option B share ALL 4 Grounding Fixes:
  1. 45% I_0 Dropout during training (pure Map/BEV -> Video, eliminating SWM's I_0 shortcut!).
  2. TRUE Dual Classifier-Free Guidance (`s_text`, `s_map`, `--cfg-rescale`) at inference
     (disables adapter via `clear_active()` for `v_uncond`/`v_text`; keeps `use_map=True` during
     frozen-base training to avoid zero-gradient skip-backward steps!).
  3. Distributed injection across full 28-layer DiT depth (`[0, 7, 14, 21]`).
  4. NO low-sigma shutoff; flow-matching `--sigma-shift 5.0` aligned with inference scheduler!
  5. Full optimizer & LR scheduler checkpointing for exact Spot preemption resume.
"""
from __future__ import annotations

import argparse
import copy
import gc
import importlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
if os.path.isdir("/content/swm"):
    sys.path.insert(0, "/content/swm")

NEG_PROMPT = (
    "The video captures a series of frames showing ugly scenes, static with no motion, motion blur, "
    "over-saturation, shaky footage, low resolution, grainy texture, pixelated images, poorly lit areas, "
    "underexposed and overexposed scenes, poor color balance, washed out colors, choppy sequences, "
    "jerky movements, low frame rate, artifacting, color banding, unnatural transitions, outdated special "
    "effects, fake elements, unconvincing visuals, poorly edited content, jump cuts, visual noise, and "
    "flickering. Overall, the video is of poor quality."
)

_W_RAW, _H_RAW = 2448.0, 2048.0
_Y0_HD, _Y1_HD = int(_H_RAW * 0.10), int(_H_RAW * 0.79)
_H_169_RAW = int(round(_W_RAW * 704.0 / 1280.0))
_Y0_169 = _Y0_HD + (_Y1_HD - _Y0_HD - _H_169_RAW) // 2
FY_SWM = 1446.9215087890625 * (704.0 / _H_169_RAW)
CY_SWM = (1045.2721531292409 - _Y0_169) * (704.0 / _H_169_RAW)
K_RAYS = 24
R_STEPS = np.geomspace(3.0, 85.0, K_RAYS).astype(np.float32)
T_MAIN = 20


def fourier_encode_1d(x: torch.Tensor, num_freqs: int = 8) -> torch.Tensor:
    freqs = (2.0 ** torch.arange(num_freqs, device=x.device, dtype=x.dtype)) * math.pi
    ang = x.unsqueeze(-1) * freqs
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


# ==============================================================================
# OPTION A: Cosmos-Transfer2.5 Distributed ControlNet on WanVAE 2.5D Proxy
# ==============================================================================
class DistributedControlNetSWM(nn.Module):
    """
    Clones 4 pre-trained DiT blocks from frozen SWM at distributed depths (default [0, 7, 14, 21]).
    Accepts WanVAE-encoded Decomposed 2.5D Cartographic Proxy latents [B, 16, 20, 88, 160],
    patchifies them into [B, 20, 44, 80, D], cascades through cloned DiT blocks using SWM's exact
    RoPE/AdaLN/cross-attention arguments, and injects zero-initialized residuals across full depth!
    """
    def __init__(
        self,
        swm_blocks: nn.ModuleList,
        ctrl_blocks_idx: List[int] = (0, 7, 14, 21),
        latent_ch: int = 16,
        hidden_dim: int = 2048,
    ):
        super().__init__()
        self.ctrl_blocks_idx = list(ctrl_blocks_idx)
        self.block_to_k = {bi: k for k, bi in enumerate(self.ctrl_blocks_idx)}
        self.hidden_dim = int(hidden_dim)

        # Patchify WanVAE proxy latents [B, 16, 20, 88, 160] -> [B, 20, 44, 80, D]
        self.proxy_patchify = nn.Conv3d(latent_ch, hidden_dim, kernel_size=(1, 2, 2), stride=(1, 2, 2), bias=True)
        nn.init.normal_(self.proxy_patchify.weight, 0.0, 0.02)
        nn.init.zeros_(self.proxy_patchify.bias)
        self.proxy_norm = nn.LayerNorm(hidden_dim)

        # Clone pre-trained SWM DiT blocks at distributed depths (unwrap any activation-checkpoint wrapper)!
        def _unwrap(m):
            for attr in ("_checkpoint_wrapped_module", "_fsdp_wrapped_module", "module"):
                inner = getattr(m, attr, None)
                if isinstance(inner, nn.Module):
                    return _unwrap(inner)
            return m
        self.ctrl_blocks = nn.ModuleList([copy.deepcopy(_unwrap(swm_blocks[bi])) for bi in self.ctrl_blocks_idx])
        for blk in self.ctrl_blocks:
            blk.requires_grad_(True)

        # Zero-initialized ControlNet output projections -> step 0 is BIT-EXACT identical to SWM!
        self.zero_projs = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in self.ctrl_blocks_idx])
        for zp in self.zero_projs:
            nn.init.zeros_(zp.weight)

    def encode_proxy_lat(self, proxy_lat: torch.Tensor) -> torch.Tensor:
        """proxy_lat: [B, 16, 20, 88, 160] -> [B, 20, 44, 80, D]"""
        h = self.proxy_patchify(proxy_lat.to(self.proxy_patchify.weight.dtype))  # [B, D, 20, 44, 80]
        h = h.permute(0, 2, 3, 4, 1).contiguous()  # [B, 20, 44, 80, D]
        return self.proxy_norm(h)

    def run_stage(
        self,
        k: int,
        x_in: torch.Tensor,        # [B, T_tot, 44, 80, D] input to SWM block bi
        h_ctrl_prev: Optional[torch.Tensor],
        proxy_tok: torch.Tensor,   # [B, 20, 44, 80, D]
        rest_args: tuple,
        rest_kwargs: dict,
        x_key: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Runs cloned DiT block k and returns (h_ctrl_next, zero_proj_residual_for_main)."""
        dev_type = "cuda" if x_in.is_cuda else "cpu"
        amp_dtype = torch.bfloat16 if x_in.is_cuda else torch.float32
        with torch.amp.autocast(dev_type, dtype=amp_dtype, enabled=x_in.is_cuda):
            if k == 0 or h_ctrl_prev is None:
                # Initialize control branch state: x_in + proxy_tok on main frames [:T_MAIN]
                h_in = x_in.detach().clone()
                h_in = torch.cat([h_in[:, :T_MAIN] + proxy_tok.to(h_in.dtype), h_in[:, T_MAIN:]], dim=1)
            else:
                # Cascade previous control state + gentle anchor to current main feature stream
                h_in = torch.cat([h_ctrl_prev[:, :T_MAIN] + 0.1 * x_in[:, :T_MAIN].detach(), x_in[:, T_MAIN:].detach()], dim=1)

            blk = self.ctrl_blocks[k]

            def _call(h_t):
                if x_key is None:
                    return blk(h_t, *rest_args, **rest_kwargs)
                kw = dict(rest_kwargs)
                kw[x_key] = h_t
                return blk(*rest_args, **kw)

            if self.training and torch.is_grad_enabled():
                def _run(h_t):
                    return _call(h_t)
                h_out = torch.utils.checkpoint.checkpoint(_run, h_in, use_reentrant=False)
            else:
                h_out = _call(h_in)

            res = self.zero_projs[k](h_out[:, :T_MAIN].to(self.zero_projs[k].weight.dtype))
        return h_out, res.to(x_in.dtype)


# ==============================================================================
# OPTION B: Deep Distributed Pure Unprojected BEV (DINOv3-SAT + Clean OSM)
# ==============================================================================
class DistributedCartoGate(nn.Module):
    """Clean 6-ch 3D OSM Geometry Adapter injected at distributed depths [0, 7, 14, 21] (NO low-sigma shutoff!)."""
    def __init__(self, ctrl_blocks_idx: List[int] = (0, 7, 14, 21), c_dim: int = 384, hidden_dim: int = 2048):
        super().__init__()
        self.ctrl_blocks_idx = list(ctrl_blocks_idx)
        self.block_to_k = {bi: k for k, bi in enumerate(self.ctrl_blocks_idx)}
        self.stem1 = nn.Sequential(
            nn.Conv3d(6, 128, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
            nn.SiLU(),
        )
        self.stem2 = nn.Conv3d(128, c_dim, kernel_size=(4, 2, 2), stride=(4, 2, 2))
        self.norm = nn.LayerNorm(c_dim)
        self.act = nn.SiLU()
        self.main_projs = nn.ModuleList([nn.Linear(c_dim, hidden_dim, bias=False) for _ in self.ctrl_blocks_idx])
        for m in self.main_projs:
            nn.init.zeros_(m.weight)

    def encode_geom(self, geom_u8: torch.Tensor) -> torch.Tensor:
        x = geom_u8.float() / 255.0
        x[:, 1:4] = x[:, 1:4] * 2.0 - 1.0
        h = self.stem1(x)
        pad = h[:, :, :1].expand(-1, -1, 3, -1, -1)
        h = self.stem2(torch.cat([pad, h], dim=2))
        return self.act(self.norm(h.permute(0, 2, 3, 4, 1)))

    def block_residual(self, bi: int, carto_tok: torch.Tensor, spatial_gate: torch.Tensor) -> torch.Tensor:
        k = self.block_to_k[bi]
        dev_type = "cuda" if carto_tok.is_cuda else "cpu"
        with torch.amp.autocast(dev_type, dtype=torch.bfloat16, enabled=carto_tok.is_cuda):
            h = self.main_projs[k](carto_tok)
            h = h - h.mean(dim=-1, keepdim=True)
            return h * spatial_gate


class EpipolarRayCrossAttnBlock(nn.Module):
    def __init__(self, hidden_dim: int = 2048, attn_dim: int = 512, num_heads: int = 8):
        super().__init__()
        self.attn_dim = attn_dim
        self.num_heads = num_heads
        self.head_dim = attn_dim // num_heads
        self.q_norm = nn.LayerNorm(hidden_dim)
        self.kv_norm = nn.LayerNorm(attn_dim)
        self.q_proj = nn.Linear(hidden_dim, attn_dim, bias=False)
        self.k_proj = nn.Linear(attn_dim, attn_dim, bias=False)
        self.v_proj = nn.Linear(attn_dim, attn_dim, bias=False)
        self.out_proj = nn.Linear(attn_dim, hidden_dim, bias=False)
        self.gnd_sharpness = nn.Parameter(torch.linspace(0.3, 1.4, num_heads, dtype=torch.float32))
        self.bias_mlp = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, num_heads))
        nn.init.normal_(self.bias_mlp[-1].weight, 0.0, 1e-3)
        nn.init.zeros_(self.bias_mlp[-1].bias)
        nn.init.zeros_(self.out_proj.weight)

    def forward(
        self,
        x_main: torch.Tensor,
        bev_kv: torch.Tensor,
        pe_h: torch.Tensor,
        geom_bias_in: torch.Tensor,
        spatial_gate: torch.Tensor,
    ) -> torch.Tensor:
        B, T, H, W, D = x_main.shape
        N = B * T * W
        dev_type = "cuda" if x_main.is_cuda else "cpu"
        with torch.amp.autocast(dev_type, dtype=torch.bfloat16, enabled=x_main.is_cuda):
            x_col = x_main.permute(0, 1, 3, 2, 4).reshape(N, H, D)
            q = self.q_proj(self.q_norm(x_col)) + pe_h
            kv = self.kv_norm(bev_kv)
            k = self.k_proj(kv)
            v = self.v_proj(kv)
            qh = q.view(N, H, self.num_heads, self.head_dim).transpose(1, 2)
            kh = k.view(N, -1, self.num_heads, self.head_dim).transpose(1, 2)
            vh = v.view(N, -1, self.num_heads, self.head_dim).transpose(1, 2)

            dlog_r = geom_bias_in[:, :, 0]
            is_gnd = geom_bias_in[:, :, 2]
            sharp = F.softplus(self.gnd_sharpness).view(self.num_heads, 1, 1)
            prior = -sharp * (dlog_r.unsqueeze(0) ** 2) * is_gnd.unsqueeze(0)
            res_b = self.bias_mlp(geom_bias_in).permute(2, 0, 1)
            attn_bias = (prior + res_b).unsqueeze(0).to(qh.dtype)

            ao = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=attn_bias)
            ao = ao.transpose(1, 2).reshape(N, H, self.attn_dim)
            res = self.out_proj(ao)
            res = res - res.mean(dim=-1, keepdim=True)
            res = res.view(B, T, W, H, D).permute(0, 1, 3, 2, 4)
            return (res * spatial_gate).to(x_main.dtype)


class DistributedBEVRayAttn(nn.Module):
    """Pure Unprojected DINOv3-SAT + Fine 784->196 Stem injected across distributed depths [0, 7, 14, 21]."""
    def __init__(
        self,
        ctrl_blocks_idx: List[int] = (0, 7, 14, 21),
        dino_dim: int = 1024,
        fine_dim: int = 64,
        attn_dim: int = 512,
        num_heads: int = 8,
        hidden_dim: int = 2048,
    ):
        super().__init__()
        self.ctrl_blocks_idx = list(ctrl_blocks_idx)
        self.block_to_k = {bi: k for k, bi in enumerate(self.ctrl_blocks_idx)}
        self.fine_stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, fine_dim, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, fine_dim),
            nn.SiLU(),
            nn.Conv2d(fine_dim, fine_dim, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, fine_dim),
            nn.SiLU(),
        )
        self.bev_proj = nn.Sequential(
            nn.Linear(dino_dim + fine_dim + 3 + 16, attn_dim),
            nn.LayerNorm(attn_dim),
            nn.SiLU(),
            nn.Linear(attn_dim, attn_dim),
        )
        self.elev_mlp = nn.Sequential(nn.Linear(16, attn_dim), nn.SiLU(), nn.Linear(attn_dim, attn_dim))
        r_log = (np.log(R_STEPS) - math.log(3.0)) / (math.log(85.0) - math.log(3.0)) * 2.0 - 1.0
        self.register_buffer("r_log_buf", torch.from_numpy(r_log.astype(np.float32)), persistent=False)
        self.register_buffer("r_steps_buf", torch.from_numpy(R_STEPS.astype(np.float32)), persistent=False)
        self.attn_blocks = nn.ModuleList([
            EpipolarRayCrossAttnBlock(hidden_dim=hidden_dim, attn_dim=attn_dim, num_heads=num_heads)
            for _ in self.ctrl_blocks_idx
        ])

    def build_vertical_geometry(self, fy: float, cy: float, cam_h: float, device: torch.device):
        v_rows = (torch.arange(44, device=device, dtype=torch.float32) + 0.5) * 16.0
        tan_phi = (v_rows - float(cy)) / float(fy)
        is_gnd = (tan_phi > 0.015).float()
        r_gnd = (float(cam_h) / tan_phi.clamp(min=0.015)).clamp(2.5, 95.0)
        dlog_r = torch.log(self.r_steps_buf.unsqueeze(0) / r_gnd.unsqueeze(1)).clamp(-3.0, 3.0) * is_gnd.unsqueeze(1)
        is_closer = (self.r_steps_buf.unsqueeze(0) < r_gnd.unsqueeze(1)).float() * is_gnd.unsqueeze(1)
        geom_bias_in = torch.stack([
            dlog_r, dlog_r.abs(), is_gnd.unsqueeze(1).expand(-1, self.r_steps_buf.shape[0]), is_closer
        ], dim=-1)
        pe_h = self.elev_mlp(fourier_encode_1d(tan_phi.clamp(-1.0, 1.0), num_freqs=8)).unsqueeze(0)
        return pe_h, geom_bias_in

    def encode_bev_rays(self, bev_dino: torch.Tensor, bev_rgb: torch.Tensor, ray_grid: torch.Tensor, fy: float = FY_SWM, cy: float = CY_SWM, cam_h: float = 1.85):
        B, T, W, K, _ = ray_grid.shape
        grid_flat = ray_grid.view(B, T * W, K, 2).float()
        rgb_m11 = bev_rgb.float() / 127.5 - 1.0
        f_dino = F.grid_sample(bev_dino.float(), grid_flat, mode="bilinear", padding_mode="zeros", align_corners=False)
        dev_type = "cuda" if bev_rgb.is_cuda else "cpu"
        with torch.amp.autocast(dev_type, dtype=torch.bfloat16, enabled=bev_rgb.is_cuda):
            if self.training and torch.is_grad_enabled():
                fine_map = torch.utils.checkpoint.checkpoint(self.fine_stem, rgb_m11, use_reentrant=False)
            else:
                fine_map = self.fine_stem(rgb_m11)
        f_fine = F.grid_sample(fine_map.float(), grid_flat, mode="bilinear", padding_mode="zeros", align_corners=False)
        f_rgb = F.grid_sample(rgb_m11, grid_flat, mode="bilinear", padding_mode="zeros", align_corners=False)
        feat = torch.cat([f_dino, f_fine, f_rgb], dim=1).permute(0, 2, 3, 1).reshape(B * T * W, K, -1)
        r_pe = fourier_encode_1d(self.r_log_buf, num_freqs=8).unsqueeze(0).expand(B * T * W, -1, -1)
        bev_kv = self.bev_proj(torch.cat([feat, r_pe], dim=-1))
        pe_h, geom_bias_in = self.build_vertical_geometry(fy, cy, cam_h, ray_grid.device)
        return bev_kv, pe_h, geom_bias_in

    def block_residual(self, bi: int, x_main: torch.Tensor, bev_kv: torch.Tensor, pe_h: torch.Tensor, geom_bias_in: torch.Tensor, spatial_gate: torch.Tensor) -> torch.Tensor:
        blk = self.attn_blocks[self.block_to_k[bi]]
        if self.training and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(blk, x_main, bev_kv, pe_h, geom_bias_in, spatial_gate, use_reentrant=False)
        return blk(x_main, bev_kv, pe_h, geom_bias_in, spatial_gate)


def dual_cfg_combine(
    v_uncond: torch.Tensor,
    v_text: torch.Tensor,
    v_both: torch.Tensor,
    s_text: float,
    s_map: float,
    cfg_rescale: float = 0.65,
) -> torch.Tensor:
    """True Dual CFG (NO map cancellation!) with Lin et al. std-rescaling on generated frames t>=1."""
    v_cfg = v_uncond + float(s_text) * (v_text - v_uncond) + float(s_map) * (v_both - v_text)
    if cfg_rescale <= 0.0:
        return v_cfg
    # Compute std over generated frames t>=1 only (exclude pinned GT frame t=0 when T > 1)
    if v_both.ndim == 5 and v_both.shape[2] > 1:
        std_ref = v_both[:, :, 1:].std(dim=(1, 2, 3, 4), keepdim=True)
        std_cfg = v_cfg[:, :, 1:].std(dim=(1, 2, 3, 4), keepdim=True).clamp(min=1e-6)
    else:
        std_ref = v_both.std(dim=(1, 2, 3, 4), keepdim=True)
        std_cfg = v_cfg.std(dim=(1, 2, 3, 4), keepdim=True).clamp(min=1e-6)
    v_res = v_cfg * (std_ref / std_cfg)
    return float(cfg_rescale) * v_res + (1.0 - float(cfg_rescale)) * v_cfg


def move_module(mod, device: str, _depth: int = 0):
    if mod is None or _depth > 4:
        return
    if hasattr(mod, "to") and callable(mod.to):
        try:
            mod.to(device)
            return
        except Exception:
            pass
    for attr in ("model", "vae", "encoder", "decoder", "net"):
        sub = getattr(mod, attr, None)
        if sub is not None and sub is not mod:
            move_module(sub, device, _depth + 1)


def read_mp4_rgb77(mp4_path: Path, target_w: int = 1280, target_h: int = 704) -> np.ndarray:
    cap = cv2.VideoCapture(str(mp4_path))
    frs = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if (rgb.shape[1], rgb.shape[0]) != (target_w, target_h):
            rgb = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
        frs.append(rgb)
    cap.release()
    assert len(frs) == 77, f"Expected 77 frames in {mp4_path}, got {len(frs)}"
    return np.stack(frs, axis=0)


def load_clip_geom_u8(geom_dir: Path, c: dict) -> np.ndarray:
    sd = geom_dir / c["seq_id"]
    g = np.stack([np.load(sd / f"{i:06d}.npy") for i in range(c["s0"], c["s0"] + c["T"])], axis=0)
    return np.transpose(g, (1, 0, 2, 3)).copy()


def load_clip_rgb_77(fr_dir: Path, c: dict) -> np.ndarray:
    sd = fr_dir / c["seq_id"]
    return np.stack([np.asarray(Image.open(sd / f"{i:06d}.jpg").convert("RGB")) for i in range(c["s0"], c["s0"] + c["T"])], axis=0)


def build_swm_model(sac_mode: str = "block_wise"):
    from cosmos_predict2._src.imaginaire.utils.config_helper import get_config_module, override
    from cosmos_predict2._src.predict2.utils.model_loader import create_model_from_consolidated_checkpoint_with_fsdp

    config_module = get_config_module("cosmos_predict2/_src/predict2/configs/video2world/config.py")
    config = importlib.import_module(config_module).make_config()
    overrides = [
        "--",
        "experiment=predict2_generate",
        "model.config.fsdp_shard_size=1",
        "model.config.tokenizer.temporal_window=4",
        f"model.config.net.sac_config.mode={sac_mode}",
        "checkpoint.load_path=/content/swm/checkpoints/model.pt",
        "checkpoint.strict_resume=False",
        "checkpoint.load_training_state=False",
        "job.wandb_mode=disabled",
    ]
    config = override(config, overrides)
    config.validate()
    config.freeze()
    model = create_model_from_consolidated_checkpoint_with_fsdp(config)
    model = model.to("cuda")
    model.eval()
    return model


def make_optimizer(param_groups: list):
    """Uses 8-bit AdamW if bitsandbytes is installed (saves ~2.5GB VRAM on Option A), else standard AdamW."""
    try:
        import bitsandbytes as bnb
        print("[OPT] Using bitsandbytes AdamW8bit", flush=True)
        return bnb.optim.AdamW8bit(param_groups)
    except Exception:
        print("[OPT] Using torch.optim.AdamW", flush=True)
        return torch.optim.AdamW(param_groups)


def main():
    from cosmos_oss.init import init_environment
    from cosmos_predict2._src.predict2.conditioner import DataType
    from cosmos_predict2._src.predict2.datasets.local_datasets.dataloader.utils import make_relative_extrinsics
    from cosmos_predict2._src.predict2.utils.guardrail import Guardrails

    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["opt_a", "opt_b"], required=True)
    ap.add_argument("--run-name", type=str, required=True)
    ap.add_argument("--data-root", type=str, default="/content/cartoswm_v2_data")
    ap.add_argument("--cache-dir", type=str, default="/content/cartoswm_v2_cache")
    ap.add_argument("--ctrl-blocks", type=str, default="0,7,14,21")
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--ckpt-every", type=int, default=50)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--p-drop-i0", type=float, default=0.45)
    ap.add_argument("--p-drop-map", type=float, default=0.10)
    ap.add_argument("--s-text", type=float, default=7.0)
    ap.add_argument("--s-map", type=float, default=2.5)
    ap.add_argument("--cfg-rescale", type=float, default=0.65)
    ap.add_argument("--sigma-shift", type=float, default=5.0, help="Flow-matching training shift matching inference scheduler")
    ap.add_argument("--bev-dim", type=int, default=384)
    ap.add_argument("--bev-heads", type=int, default=6)
    ap.add_argument("--sac-mode", type=str, default="block_wise")
    ap.add_argument("--num-steps-infer", type=int, default=35)
    ap.add_argument("--eval-n", type=int, default=2)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--skip-infer", action="store_true")
    ap.add_argument("--skip-cf", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    init_environment()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    t_global = time.perf_counter()

    ctrl_idx = [int(x) for x in args.ctrl_blocks.split(",") if x.strip()]
    data_root = Path(args.data_root)
    fr_dir = data_root / "frames_1280x704"
    geom_dir = data_root / "osm_clean_176x320"
    bev_dir = data_root / "bev_dinov3_sat"
    proxy_dir = data_root / "proxy_25d_640x352"
    cf_dir = data_root / "counterfactual_v3"
    cache_dir = Path(args.cache_dir)
    proxy_lat_dir = cache_dir / "proxy_25d_lat"
    proxy_lat_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path("/content/cartoswm_v3_out") / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    man = json.loads((data_root / "cartoswm_v2_manifest.json").read_text())
    train_clips, val_clips = man["train"], man["val"]
    all_clips = train_clips + val_clips
    print(f"=== V3 A/B BENCHMARK [{args.arch.upper()}] run={args.run_name} | blocks={ctrl_idx} | p_drop_i0={args.p_drop_i0} | s_map={args.s_map} ===", flush=True)

    model = build_swm_model(sac_mode=args.sac_mode)
    if hasattr(model, "net_ema") and model.net_ema is not None:
        model.net_ema = None
        gc.collect()
        torch.cuda.empty_cache()

    # 1) Cache prompts once (self-contained on fresh Colab VM!)
    pr_path = cache_dir / "prompts.pt"
    if pr_path.exists():
        prompts_emb = torch.load(pr_path, map_location="cpu", weights_only=False)
    else:
        unique_prompts = {c["tag"]: c["prompt"] for c in all_clips}
        prompts_emb = {}
        with torch.no_grad():
            for tag, ptxt in unique_prompts.items():
                emb = model.text_encoder.compute_text_embeddings_online({"ai_caption": [ptxt], "images": None}, "ai_caption")
                prompts_emb[tag] = emb[0].to(torch.bfloat16).cpu()
            neg = model.text_encoder.compute_text_embeddings_online({"ai_caption": [NEG_PROMPT], "images": None}, "ai_caption")
            prompts_emb["_neg"] = neg[0].to(torch.bfloat16).cpu()
        torch.save(prompts_emb, pr_path)
    if getattr(model, "text_encoder", None) is not None:
        model.text_encoder = None
        gc.collect()
        torch.cuda.empty_cache()

    # 2) Cache GT + warped I_0 latents once (self-contained on fresh Colab VM!)
    depth_dir = data_root / "i0_depth_cal"
    n_miss = sum(1 for c in all_clips if not (cache_dir / f"{c['clip_id']}.pt").exists())
    if n_miss > 0:
        move_module(model.net, "cpu")
        move_module(model.tokenizer.model, "cuda")
        gc.collect()
        torch.cuda.empty_cache()
        for ci, c in enumerate(all_clips):
            pt_p = cache_dir / f"{c['clip_id']}.pt"
            if pt_p.exists():
                continue
            rgb77 = load_clip_rgb_77(fr_dir, c)
            i0_dep = np.load(depth_dir / f"{c['clip_id']}_i0_cal.npy").astype(np.float32)
            fx, fy, cx, cy = c["intrinsics"]
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
            c2w = np.array(c["c2w_rel_m"], dtype=np.float64)
            w2c_4 = np.stack([np.linalg.inv(m).astype(np.float32) for m in c2w], axis=0)
            main_ext = make_relative_extrinsics(w2c_4[:, :3, :], w2c_4[0, :3, :]).astype(np.float32)
            main_K = np.tile(K[None], (77, 1, 1)).astype(np.float32)

            i0_m11 = torch.from_numpy(rgb77[0].astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1)
            tmp_batch = {
                "src_frames": i0_m11.unsqueeze(0).expand(77, -1, -1, -1).unsqueeze(0).cuda(),
                "src_depths": torch.from_numpy(i0_dep).unsqueeze(0).unsqueeze(0).expand(77, -1, -1, -1).unsqueeze(0).cuda(),
                "src_w2cs": torch.from_numpy(w2c_4[0]).unsqueeze(0).expand(77, -1, -1).unsqueeze(0).cuda(),
                "src_intrinsics": torch.from_numpy(K).unsqueeze(0).expand(77, -1, -1).unsqueeze(0).cuda(),
                "target_w2cs": torch.from_numpy(w2c_4).unsqueeze(0).cuda(),
                "mask_b1hw": torch.ones((1, 1, 704, 1280), device="cuda", dtype=torch.float32),
            }
            with torch.no_grad():
                warped_m11 = model._gpu_warp_from_ingredients(tmp_batch, torch.device("cuda"))
                warp_mask = tmp_batch["warp_mask"].to(torch.float16).cpu()[0]
                warp_lat = model.encode(warped_m11.to(torch.bfloat16))[0].to(torch.bfloat16).cpu()
                gt_t = torch.from_numpy(rgb77).permute(3, 0, 1, 2).unsqueeze(0).cuda().to(torch.bfloat16) / 127.5 - 1.0
                gt_lat = model.encode(gt_t)[0].to(torch.bfloat16).cpu()
                i0_lat = gt_lat[:, :1].clone()
            torch.save({
                "gt_lat": gt_lat, "warp_lat": warp_lat, "warp_mask": warp_mask, "i0_lat": i0_lat,
                "main_ext": torch.from_numpy(main_ext), "main_K": torch.from_numpy(main_K),
            }, pt_p)
            if (ci + 1) % 20 == 0 or ci + 1 == len(all_clips):
                print(f"  [WanVAE GT+Warp] {ci+1}/{len(all_clips)} cached", flush=True)
        move_module(model.net, "cuda")

    # For Option A: encode all 2.5D Proxy videos ONCE through frozen WanVAE into native latents!
    if args.arch == "opt_a":
        missing_p = [c for c in all_clips if not (proxy_lat_dir / f"{c['clip_id']}.pt").exists()]
        cf_variants = ["real", "canyon", "park"]
        missing_cf = [v for v in cf_variants if (cf_dir / f"proxy_25d_{v}.mp4").exists() and not (proxy_lat_dir / f"cf_{v}.pt").exists()]
        if missing_p or missing_cf:
            move_module(model.net, "cpu")
            move_module(model.tokenizer.model, "cuda")
            gc.collect()
            torch.cuda.empty_cache()
            with torch.no_grad():
                for ci, c in enumerate(missing_p):
                    cid = c["clip_id"]
                    rgb77 = read_mp4_rgb77(proxy_dir / f"{cid}.mp4", 1280, 704)
                    t_in = torch.from_numpy(rgb77).permute(3, 0, 1, 2).unsqueeze(0).cuda().to(torch.bfloat16) / 127.5 - 1.0
                    plat = model.encode(t_in)[0].to(torch.bfloat16).cpu()
                    torch.save(plat, proxy_lat_dir / f"{cid}.pt")
                    if (ci + 1) % 20 == 0 or ci + 1 == len(missing_p):
                        print(f"  [WanVAE Proxy] {ci+1}/{len(missing_p)} encoded", flush=True)
                for v in missing_cf:
                    rgb77 = read_mp4_rgb77(cf_dir / f"proxy_25d_{v}.mp4", 1280, 704)
                    t_in = torch.from_numpy(rgb77).permute(3, 0, 1, 2).unsqueeze(0).cuda().to(torch.bfloat16) / 127.5 - 1.0
                    plat = model.encode(t_in)[0].to(torch.bfloat16).cpu()
                    torch.save(plat, proxy_lat_dir / f"cf_{v}.pt")
                    print(f"  [WanVAE CF] cf_{v}.pt encoded", flush=True)
            move_module(model.net, "cuda")

    move_module(model.tokenizer.model, "cpu")
    gc.collect()
    torch.cuda.empty_cache()

    # Freeze 100% of base SWM DiT
    model.net.to(dtype=torch.bfloat16)
    model.net.requires_grad_(False)
    gc.collect()
    torch.cuda.empty_cache()

    # Instantiate Option A or Option B
    ctrl_net: Optional[DistributedControlNetSWM] = None
    carto_gate: Optional[DistributedCartoGate] = None
    bev_adapter: Optional[DistributedBEVRayAttn] = None

    active = {
        "enabled": False,
        "spatial_gate": None,
        # Option A state
        "proxy_tok": None,
        "h_ctrl": None,
        "pending_res": {},
        # Option B state
        "carto_tok": None,
        "bev_kv": None,
        "pe_h": None,
        "geom_bias_in": None,
    }

    if args.arch == "opt_a":
        ctrl_net = DistributedControlNetSWM(model.net.blocks, ctrl_blocks_idx=ctrl_idx, latent_ch=16, hidden_dim=2048).cuda()
        # fp32 master weights for cloned blocks on >=60GB GPUs (bf16 params silently drop lr=1e-4 updates);
        # bf16 fallback only on 40GB cards. Compute always runs under bf16 autocast.
        big_gpu = torch.cuda.get_device_properties(0).total_memory >= 60e9
        ctrl_net.ctrl_blocks.to(dtype=torch.float32 if big_gpu else torch.bfloat16)
        ctrl_net.proxy_patchify.float()
        ctrl_net.proxy_norm.float()
        ctrl_net.zero_projs.float()
        print(f"[OPT_A] ctrl_blocks dtype = {'fp32' if big_gpu else 'bf16'}", flush=True)

        _x_keys = ("x_B_T_H_W_D", "x", "hidden_states", "x_B_L_D")

        def _make_pre_hook_a(bi: int):
            k = ctrl_net.block_to_k[bi]
            def pre_hook(mod, b_args, b_kwargs):
                if not active["enabled"] or active["proxy_tok"] is None:
                    return
                # Cache per forward pass: if the hook re-fires during activation recompute, reuse the
                # exact residual from the original forward (keeps the control cascade order correct).
                if bi in active["pending_res"]:
                    return
                if len(b_args) > 0:
                    x_in, rest_args, rest_kwargs, x_key = b_args[0], b_args[1:], b_kwargs, None
                else:
                    x_key = next((kk for kk in _x_keys if kk in b_kwargs), None)
                    if x_key is None:
                        x_key = next(kk for kk, vv in b_kwargs.items() if torch.is_tensor(vv) and vv.dim() == 5)
                    x_in, rest_args, rest_kwargs = b_kwargs[x_key], (), b_kwargs
                h_out, res = ctrl_net.run_stage(k, x_in, active["h_ctrl"], active["proxy_tok"], rest_args, rest_kwargs, x_key=x_key)
                active["h_ctrl"] = h_out
                active["pending_res"][bi] = res
            return pre_hook

        def _make_post_hook_a(bi: int):
            def post_hook(mod, b_args, out):
                if not active["enabled"] or bi not in active["pending_res"]:
                    return out
                res = active["pending_res"][bi]
                sg = active["spatial_gate"].to(out.dtype)
                main_h = out[:, :T_MAIN] + res.to(out.dtype) * sg
                return torch.cat([main_h, out[:, T_MAIN:]], dim=1)
            return post_hook

        for bi in ctrl_idx:
            model.net.blocks[bi].register_forward_pre_hook(_make_pre_hook_a(bi), with_kwargs=True)
            model.net.blocks[bi].register_forward_hook(_make_post_hook_a(bi))

        param_groups = [
            {"params": list(ctrl_net.proxy_patchify.parameters()) + list(ctrl_net.proxy_norm.parameters()) + list(ctrl_net.zero_projs.parameters()), "lr": args.lr * 2.0, "weight_decay": 1e-4},
            {"params": list(ctrl_net.ctrl_blocks.parameters()), "lr": args.lr, "weight_decay": 1e-4},
        ]
    else:
        carto_gate = DistributedCartoGate(ctrl_blocks_idx=ctrl_idx, c_dim=384, hidden_dim=2048).cuda().float()
        bev_adapter = DistributedBEVRayAttn(ctrl_blocks_idx=ctrl_idx, dino_dim=1024, fine_dim=64, attn_dim=args.bev_dim, num_heads=args.bev_heads, hidden_dim=2048).cuda().float()

        def _make_post_hook_b(bi: int):
            def post_hook(mod, b_args, out):
                if not active["enabled"] or active["spatial_gate"] is None:
                    return out
                sg = active["spatial_gate"]
                main_h = out[:, :T_MAIN]
                if active["carto_tok"] is not None:
                    main_h = main_h + carto_gate.block_residual(bi, active["carto_tok"], sg).to(out.dtype)
                if active["bev_kv"] is not None:
                    main_h = main_h + bev_adapter.block_residual(bi, main_h, active["bev_kv"], active["pe_h"], active["geom_bias_in"], sg).to(out.dtype)
                return torch.cat([main_h, out[:, T_MAIN:]], dim=1)
            return post_hook

        for bi in ctrl_idx:
            model.net.blocks[bi].register_forward_hook(_make_post_hook_b(bi))

        param_groups = [
            {"params": list(carto_gate.parameters()), "lr": args.lr * 2.0, "weight_decay": 1e-4},
            {"params": list(bev_adapter.parameters()), "lr": args.lr * 2.0, "weight_decay": 1e-4},
        ]

    n_train = sum(p.numel() for g in param_groups for p in g["params"])
    print(f"[Params] Frozen SWM DiT + Trainable {args.arch.upper()} = {n_train/1e6:.2f}M", flush=True)

    opt = make_optimizer(param_groups)
    warmup = max(10, args.steps // 10)
    lr_sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) if s < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, args.steps - warmup)))
    )

    start_step = 0
    if args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        if args.arch == "opt_a":
            ctrl_net.load_state_dict(ck["ctrl_net"])
        else:
            carto_gate.load_state_dict(ck["carto_gate"])
            bev_adapter.load_state_dict(ck["bev_adapter"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        if "lr_sched" in ck:
            lr_sched.load_state_dict(ck["lr_sched"])
        start_step = int(ck.get("step", 0))
        print(f"[RESUME] Loaded {args.resume} at step {start_step} (exact opt + lr={lr_sched.get_last_lr()[0]:.2e})", flush=True)

    # Masks (official SWM open-world la_mask=0, ref_mask=0 + I_0-drop mask!)
    cond_mask_i0 = torch.zeros((1, 1, 20, 88, 160), device="cuda", dtype=torch.bfloat16)
    cond_mask_i0[:, :, 0] = 1.0
    cond_mask_zero = torch.zeros((1, 1, 20, 88, 160), device="cuda", dtype=torch.bfloat16)
    inv_cond_patch = torch.ones((1, 20, 44, 80, 1), device="cuda", dtype=torch.float32)
    inv_cond_patch[:, 0] = 0.0
    full_patch_ones = torch.ones((1, 20, 44, 80, 1), device="cuda", dtype=torch.float32)
    pad_mask_1 = torch.zeros((1, 1, 704, 1280), device="cuda", dtype=torch.bfloat16)
    fps_1 = torch.tensor([10.0], device="cuda", dtype=torch.float32)
    ref_mask_0 = torch.zeros((1, 5), device="cuda", dtype=torch.float32)
    ref_t_0 = torch.tensor([[3, 7, 11, 15, 19]], device="cuda", dtype=torch.long)
    la_t_0 = torch.tensor([[24]], device="cuda", dtype=torch.long)
    la_mask_0 = torch.zeros((1, 1), device="cuda", dtype=torch.float32)
    cam_mask_1 = torch.tensor([1.0], device="cuda", dtype=torch.float32)

    def build_net_kwargs(d: dict, text_emb: torch.Tensor, drop_i0: bool = False) -> dict:
        zero_lat = torch.zeros_like(d["i0_lat"].unsqueeze(0).to("cuda", torch.bfloat16))
        ref_lats = zero_lat.unsqueeze(1).expand(-1, 5, -1, -1, -1, -1).contiguous()
        la_lats = zero_lat.unsqueeze(1)
        main_ext = d["main_ext"].unsqueeze(0).cuda()
        main_K = d["main_K"].unsqueeze(0).cuda()
        wlat = torch.zeros_like(d["warp_lat"].unsqueeze(0).to("cuda", torch.bfloat16)) if drop_i0 else d["warp_lat"].unsqueeze(0).to("cuda", torch.bfloat16)
        wmsk = torch.zeros_like(d["warp_mask"].unsqueeze(0).to("cuda", torch.bfloat16)) if drop_i0 else d["warp_mask"].unsqueeze(0).to("cuda", torch.bfloat16)
        return {
            "crossattn_emb": text_emb.unsqueeze(0).to("cuda", torch.bfloat16),
            "condition_video_input_mask_B_C_T_H_W": cond_mask_zero if drop_i0 else cond_mask_i0,
            "conditional_latents_B_C_T_H_W": wlat,
            "warp_mask_B_1_T_H_W": wmsk,
            "ref_latents_B_N_C_T_H_W": ref_lats,
            "ref_mask_B_N": ref_mask_0,
            "ref_time_indices_B_N": ref_t_0,
            "la_latents_B_N_C_T_H_W": la_lats,
            "la_time_indices_B_N": la_t_0,
            "la_mask_B_N": la_mask_0,
            "main_extrinsics_B_T_3_4": main_ext,
            "main_intrinsics_B_T_3_3": main_K,
            "ref_extrinsics_B_N_3_4": main_ext[:, :1].expand(-1, 5, -1, -1),
            "ref_intrinsics_B_N_3_3": main_K[:, :1].expand(-1, 5, -1, -1),
            "la_extrinsics_B_N_3_4": main_ext[:, :1],
            "la_intrinsics_B_N_3_3": main_K[:, :1],
            "cam_mask_B": cam_mask_1,
            "fps": fps_1,
            "padding_mask": pad_mask_1,
            "data_type": DataType.VIDEO,
        }

    def compute_spatial_gate(wm: torch.Tensor, drop_i0: bool) -> torch.Tensor:
        if drop_i0:
            return full_patch_ones
        m_patch = F.avg_pool2d(wm.float()[0, 0], kernel_size=2, stride=2).unsqueeze(0).unsqueeze(-1)
        return (1.0 - m_patch.clamp(0.0, 1.0)) * inv_cond_patch

    def clear_active():
        active["enabled"] = False
        active["spatial_gate"] = None
        active["proxy_tok"] = None
        active["h_ctrl"] = None
        active["pending_res"].clear()
        active["carto_tok"] = None
        active["bev_kv"] = None
        active["pe_h"] = None
        active["geom_bias_in"] = None

    def set_cond_for_clip(c: dict, wm: torch.Tensor, drop_i0: bool, enabled: bool):
        clear_active()
        if not enabled:
            return
        active["enabled"] = True
        active["spatial_gate"] = compute_spatial_gate(wm, drop_i0)
        if args.arch == "opt_a":
            plat = torch.load(proxy_lat_dir / f"{c['clip_id']}.pt", map_location="cpu", weights_only=False).unsqueeze(0).cuda()
            active["proxy_tok"] = ctrl_net.encode_proxy_lat(plat)
        else:
            active["carto_tok"] = carto_gate.encode_geom(torch.from_numpy(load_clip_geom_u8(geom_dir, c)).unsqueeze(0).cuda())
            bd = torch.load(bev_dir / f"{c['clip_id']}.pt", map_location="cpu", weights_only=False)
            _, fy_c, _, cy_c = c["intrinsics"]
            active["bev_kv"], active["pe_h"], active["geom_bias_in"] = bev_adapter.encode_bev_rays(
                bd["bev_dino"].unsqueeze(0).cuda(), bd["bev_rgb"].unsqueeze(0).cuda(), bd["ray_grid"].unsqueeze(0).cuda(),
                fy=fy_c, cy=cy_c, cam_h=float(c.get("cam_h", 1.85)),
            )

    @torch.no_grad()
    def eval_val_fm() -> Tuple[float, float, float]:
        """Evaluates BOTH (a) standard I_0+Map blind-turn FM loss AND (b) pure Map-Only (I_0=0) FM loss!"""
        if ctrl_net is not None:
            ctrl_net.eval()
        else:
            carto_gate.eval()
            bev_adapter.eval()
        tot_blind, tot_i0drop, tot_base_i0drop = [], [], []
        for idx, c in enumerate(val_clips):
            d = torch.load(cache_dir / f"{c['clip_id']}.pt", map_location="cpu", weights_only=False)
            gt_lat = d["gt_lat"].unsqueeze(0).cuda().float()
            wm = d["warp_mask"].unsqueeze(0).cuda().float()
            gen = torch.Generator(device="cuda").manual_seed(9000 + idx)
            eps = torch.randn(gt_lat.shape, device="cuda", dtype=torch.float32, generator=gen)
            sig = torch.tensor([0.60], device="cuda", dtype=torch.float32)
            v_tgt = eps - gt_lat

            # 1) Standard blind-turn with I_0 present
            x_t = (1.0 - sig.view(1, 1, 1, 1, 1)) * gt_lat + sig.view(1, 1, 1, 1, 1) * eps
            x_t[:, :, :1] = gt_lat[:, :, :1]
            kw = build_net_kwargs(d, prompts_emb[c["tag"]], drop_i0=False)
            set_cond_for_clip(c, wm, drop_i0=False, enabled=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_pred = model.net(x_B_C_T_H_W=x_t.to(torch.bfloat16), timesteps_B_T=(sig * 1000.0).view(1, 1), **kw).float()
            err = (v_pred[:, :, 1:] - v_tgt[:, :, 1:]) ** 2
            blind = (1.0 - wm[:, :, 1:]).clamp(0.0, 1.0)
            tot_blind.append(float((err * blind).sum().item() / max(float(blind.sum().item()) * 16.0, 1.0)))

            # 2) Pure Map/BEV-Only (I_0 DROPPED!) -> directly measures whether model reads Map/BEV!
            x_t0 = (1.0 - sig.view(1, 1, 1, 1, 1)) * gt_lat + sig.view(1, 1, 1, 1, 1) * eps
            kw0 = build_net_kwargs(d, prompts_emb[c["tag"]], drop_i0=True)
            set_cond_for_clip(c, wm, drop_i0=True, enabled=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_p0 = model.net(x_B_C_T_H_W=x_t0.to(torch.bfloat16), timesteps_B_T=(sig * 1000.0).view(1, 1), **kw0).float()
            tot_i0drop.append(float(((v_p0 - v_tgt) ** 2).mean().item()))

            # Unconditional reference (I_0=0, Map=OFF)
            clear_active()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_b0 = model.net(x_B_C_T_H_W=x_t0.to(torch.bfloat16), timesteps_B_T=(sig * 1000.0).view(1, 1), **kw0).float()
            tot_base_i0drop.append(float(((v_b0 - v_tgt) ** 2).mean().item()))

        clear_active()
        if ctrl_net is not None:
            ctrl_net.train()
        else:
            carto_gate.train()
            bev_adapter.train()
        return float(np.mean(tot_blind)), float(np.mean(tot_i0drop)), float(np.mean(tot_base_i0drop))

    # Training loop
    if start_step < args.steps:
        vb, vd, vdb = eval_val_fm()
        print(f"[VAL-FM step={start_step}] blind_I0={vb:.4f} | map_only(I0=0)={vd:.4f} (uncond_base={vdb:.4f})", flush=True)
        rng = np.random.default_rng(args.seed + start_step)
        t_tr = time.perf_counter()
        acc_l, n_log = 0.0, 0

        for step in range(start_step + 1, args.steps + 1):
            opt.zero_grad(set_to_none=True)
            step_l = 0.0
            for _ in range(args.grad_accum):
                c = train_clips[int(rng.integers(0, len(train_clips)))]
                d = torch.load(cache_dir / f"{c['clip_id']}.pt", map_location="cpu", weights_only=False)
                gt_lat = d["gt_lat"].unsqueeze(0).cuda().float()
                wm = d["warp_mask"].unsqueeze(0).cuda().float()

                # Grounding Fix #1: 45% I_0 dropout. Note: base DiT is frozen, so keeping
                # use_map=True avoids zero-gradient skip-backward steps (inference Dual-CFG
                # still disables the adapter cleanly via clear_active() for v_uncond / v_text).
                drop_i0 = bool(rng.random() < args.p_drop_i0)
                use_map = True
                kw = build_net_kwargs(d, prompts_emb[c["tag"]], drop_i0=drop_i0)

                # Flow-matching shift alignment: match inference scheduler shift=5.0
                # (s * u) / (1 + (s - 1) * u) instead of flat Uniform(0.02, 0.98)!
                u0 = float(rng.uniform(0.02, 0.98))
                s_shift = float(args.sigma_shift)
                u = (s_shift * u0) / (1.0 + (s_shift - 1.0) * u0) if s_shift > 1.0 else u0
                u = float(np.clip(u, 0.02, 0.98))
                sig = torch.tensor([u], device="cuda", dtype=torch.float32)
                eps = torch.randn_like(gt_lat)
                x_t = (1.0 - sig.view(1, 1, 1, 1, 1)) * gt_lat + sig.view(1, 1, 1, 1, 1) * eps
                if not drop_i0:
                    x_t[:, :, :1] = gt_lat[:, :, :1]
                v_tgt = eps - gt_lat

                set_cond_for_clip(c, wm, drop_i0=drop_i0, enabled=use_map)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    v_pred = model.net(x_B_C_T_H_W=x_t.to(torch.bfloat16), timesteps_B_T=(sig * 1000.0).view(1, 1), **kw).float()

                if drop_i0:
                    loss = ((v_pred - v_tgt) ** 2).mean() / args.grad_accum
                else:
                    w_spatial = 1.0 + 2.5 * (1.0 - wm[:, :, 1:]).clamp(0.0, 1.0)
                    loss = (((v_pred[:, :, 1:] - v_tgt[:, :, 1:]) ** 2) * w_spatial).mean() / args.grad_accum

                # frozen base + map dropped => nothing trainable in the graph; gradient is zero, skip
                if loss.requires_grad:
                    loss.backward()
                else:
                    print(f"  [skip-backward] step={step} drop_i0={drop_i0} use_map={use_map}", flush=True)
                step_l += float(loss.item())
                clear_active()

            all_p = [p for g in param_groups for p in g["params"]]
            torch.nn.utils.clip_grad_norm_(all_p, 1.0)
            opt.step()
            lr_sched.step()
            acc_l += step_l
            n_log += 1

            if step == start_step + 1 or step % args.log_every == 0 or step == args.steps:
                if args.arch == "opt_a":
                    wn = float(np.mean([zp.weight.detach().float().norm().item() for zp in ctrl_net.zero_projs]))
                    w_str = f"zp_w={wn:.3f}"
                else:
                    cw = float(np.mean([m.weight.detach().float().norm().item() for m in carto_gate.main_projs]))
                    bw = float(np.mean([b.out_proj.weight.detach().float().norm().item() for b in bev_adapter.attn_blocks]))
                    w_str = f"carto_w={cw:.3f} bev_w={bw:.3f}"
                print(
                    f"[{args.run_name} step {step:4d}/{args.steps}] loss={acc_l/max(1,n_log):.4f} | {w_str} | "
                    f"lr={lr_sched.get_last_lr()[0]:.2e} | VRAM={torch.cuda.max_memory_allocated()/1e9:.1f}GB | t={time.perf_counter()-t_tr:.1f}s",
                    flush=True,
                )
                acc_l, n_log = 0.0, 0

            if step % args.ckpt_every == 0 or step == args.steps:
                ck_p = out_dir / f"{args.run_name}_step_{step:05d}.pt"
                payload = {
                    "step": step, "arch": args.arch, "ctrl_blocks": ctrl_idx,
                    "opt": opt.state_dict(), "lr_sched": lr_sched.state_dict(),
                }
                if args.arch == "opt_a":
                    payload["ctrl_net"] = ctrl_net.state_dict()
                else:
                    payload["carto_gate"] = carto_gate.state_dict()
                    payload["bev_adapter"] = bev_adapter.state_dict()
                torch.save(payload, ck_p)
                vb, vd, vdb = eval_val_fm()
                print(f"  [CKPT] {ck_p.name} | [VAL-FM step={step}] blind_I0={vb:.4f} | map_only(I0=0)={vd:.4f} (uncond={vdb:.4f}, delta={vd-vdb:+.4f})", flush=True)

    if args.skip_infer:
        print(f"TRAIN_V3_DONE ({args.run_name}) in {(time.perf_counter()-t_global)/60:.1f} min!", flush=True)
        return

    # HD Inference with TRUE Dual Classifier-Free Guidance (s_text, s_map)!
    if ctrl_net is not None:
        ctrl_net.eval()
    else:
        carto_gate.eval()
        bev_adapter.eval()
    model.net.eval()
    guardrails = Guardrails(offload_model_to_cpu=True)

    @torch.inference_mode()
    def sample_hd_dualcfg(
        c: dict,
        s_map: float,
        seed: int = 42,
        override_proxy_lat: Optional[torch.Tensor] = None,
        override_osm: Optional[np.ndarray] = None,
        override_bev: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> np.ndarray:
        d = torch.load(cache_dir / f"{c['clip_id']}.pt", map_location="cpu", weights_only=False)
        gt_lat = d["gt_lat"].unsqueeze(0).to("cuda", torch.float32)
        wm = d["warp_mask"].unsqueeze(0).cuda().float()
        kw_pos = build_net_kwargs(d, prompts_emb[c["tag"]], drop_i0=False)
        kw_neg = build_net_kwargs(d, prompts_emb["_neg"], drop_i0=False)
        sg = compute_spatial_gate(wm, drop_i0=False)

        # Precompute conditioning tokens once per clip
        p_tok, c_tok, b_kv, b_peh, b_gbi = None, None, None, None, None
        if s_map > 0.0:
            if args.arch == "opt_a":
                plat = override_proxy_lat if override_proxy_lat is not None else torch.load(proxy_lat_dir / f"{c['clip_id']}.pt", map_location="cpu", weights_only=False)
                p_tok = ctrl_net.encode_proxy_lat(plat.unsqueeze(0).cuda())
            else:
                osm_arr = override_osm if override_osm is not None else load_clip_geom_u8(geom_dir, c)
                c_tok = carto_gate.encode_geom(torch.from_numpy(osm_arr).unsqueeze(0).cuda())
                if override_bev is not None:
                    bd, br, rg = override_bev
                else:
                    bd_d = torch.load(bev_dir / f"{c['clip_id']}.pt", map_location="cpu", weights_only=False)
                    bd, br, rg = bd_d["bev_dino"], bd_d["bev_rgb"], bd_d["ray_grid"]
                _, fy_c, _, cy_c = c["intrinsics"]
                b_kv, b_peh, b_gbi = bev_adapter.encode_bev_rays(
                    bd.unsqueeze(0).cuda(), br.unsqueeze(0).cuda(), rg.unsqueeze(0).cuda(),
                    fy=fy_c, cy=cy_c, cam_h=float(c.get("cam_h", 1.85)),
                )

        sched = model.sample_scheduler
        sched.set_timesteps(args.num_steps_infer, device="cuda", shift=5.0, use_kerras_sigma=False)
        lat = torch.randn((1, 16, 20, 88, 160), device="cuda", dtype=torch.float32, generator=torch.Generator(device="cuda").manual_seed(seed))
        lat[:, :, :1] = gt_lat[:, :, :1]

        for t_step in sched.timesteps:
            t_bt = t_step.view(1, 1).to(device="cuda", dtype=torch.float32)
            lat[:, :, :1] = gt_lat[:, :, :1]
            # 1) Unconditional (neg text, map OFF)
            clear_active()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_uncond = model.net(x_B_C_T_H_W=lat.to(torch.bfloat16), timesteps_B_T=t_bt, **kw_neg).float()
                v_text = model.net(x_B_C_T_H_W=lat.to(torch.bfloat16), timesteps_B_T=t_bt, **kw_pos).float()
            if s_map > 0.0:
                active["enabled"] = True
                active["spatial_gate"] = sg
                active["proxy_tok"] = p_tok
                active["h_ctrl"] = None
                active["pending_res"].clear()
                active["carto_tok"] = c_tok
                active["bev_kv"], active["pe_h"], active["geom_bias_in"] = b_kv, b_peh, b_gbi
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    v_both = model.net(x_B_C_T_H_W=lat.to(torch.bfloat16), timesteps_B_T=t_bt, **kw_pos).float()
                v_cfg = dual_cfg_combine(v_uncond, v_text, v_both, s_text=args.s_text, s_map=s_map, cfg_rescale=args.cfg_rescale)
            else:
                v_cfg = v_uncond + args.s_text * (v_text - v_uncond)

            lat = sched.step(v_cfg, t_step, lat, return_dict=False)[0]
            lat[:, :, :1] = gt_lat[:, :, :1]

        clear_active()
        move_module(model.net, "cpu")
        gc.collect()
        torch.cuda.empty_cache()
        move_module(model.tokenizer.model, "cuda")
        vid_m11 = model.decode(lat.to(torch.bfloat16))
        move_module(model.tokenizer.model, "cpu")
        gc.collect()
        torch.cuda.empty_cache()
        vid_u8 = ((vid_m11[0].float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu()
        checked = guardrails.check_video(vid_u8)
        move_module(model.net, "cuda")
        return checked.permute(1, 2, 3, 0).cpu().numpy().astype(np.uint8)

    def write_mp4(frs_rgb: np.ndarray, path: Path):
        H, W = frs_rgb.shape[1], frs_rgb.shape[2]
        wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
        for fr in frs_rgb:
            wr.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        wr.release()

    # 1) Unseen Blind-Turn Eval
    for vi, c in enumerate(val_clips[: args.eval_n]):
        cid = c["clip_id"]
        guardrails.check_prompt(c["prompt"])
        gen = sample_hd_dualcfg(c, s_map=args.s_map, seed=42)
        write_mp4(gen, out_dir / f"{args.run_name}_{cid}.mp4")
        print(f"  [VAL] {vi+1}/{args.eval_n} {cid} generated!", flush=True)

    # 2) 3-Way Counterfactual Swap Test on summer_sun_06190_77f (Identical I_0, Swap ONLY Map/BEV!)
    if not args.skip_cf and cf_dir.exists():
        c_cf = [c for c in val_clips if c["clip_id"] == "summer_sun_06190_77f"][0]
        for variant in ("real", "canyon", "park"):
            if args.arch == "opt_a":
                plat = torch.load(proxy_lat_dir / f"cf_{variant}.pt", map_location="cpu", weights_only=False)
                gen_cf = sample_hd_dualcfg(c_cf, s_map=args.s_map, seed=42, override_proxy_lat=plat)
            else:
                osm_cf = np.load(cf_dir / f"osm_clean_{variant}.npy")
                bd_cf_path = cf_dir / f"bev_dinov3_{variant}.pt"
                if bd_cf_path.exists():
                    bdd = torch.load(bd_cf_path, map_location="cpu", weights_only=False)
                    ov_bev = (bdd["bev_dino"], bdd["bev_rgb"], bdd["ray_grid"])
                else:
                    ov_bev = None
                gen_cf = sample_hd_dualcfg(c_cf, s_map=args.s_map, seed=42, override_osm=osm_cf, override_bev=ov_bev)
            write_mp4(gen_cf, out_dir / f"{args.run_name}_CF_{variant}.mp4")
            print(f"  [CF] {args.run_name}_CF_{variant}.mp4 generated!", flush=True)

    print(f"ALL_V3_DONE ({args.run_name}) in {(time.perf_counter()-t_global)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
