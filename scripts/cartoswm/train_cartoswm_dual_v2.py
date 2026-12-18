#!/usr/bin/env python3
"""
train_cartoswm_dual_v2.py
=========================
Clean v2 CartoSWM-Dual Trainer & Evaluator (Fixes ALL 4 Gate-1 / Marienplatz Bugs):
  1. ZERO Fake OSM Curbs: Uses `osm_clean_176x320` (3D building envelopes + soft road centerline ONLY).
  2. ZERO Cloud Haze: Uses cloud-free Esri World Imagery CLARITY / German DOP20 orthophotos.
  3. ZERO LoRA (100% Frozen SWM DiT Backbone): Architecturally prevents memorizing single-subdivision
     utility poles / narrow suburban curbs; frees VRAM for 5-block BEV-RayAttn ([0, 2, 4, 6, 8]).
  4. Official SWM Open-World Conditioning (`la_mask=0, ref_mask=0`): Never pins I_0 as a future
     lookahead target at t=24, allowing full 90-degree blind turns in any unseen city.

Supports clean ablation via `--mode osm` vs `--mode dual`.
"""
from __future__ import annotations

import argparse
import gc
import importlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, "/content/swm")

from cosmos_oss.init import init_environment
from cosmos_predict2._src.imaginaire.utils.config_helper import get_config_module, override
from cosmos_predict2._src.predict2.conditioner import DataType
from cosmos_predict2._src.predict2.datasets.local_datasets.dataloader.utils import make_relative_extrinsics
from cosmos_predict2._src.predict2.utils.guardrail import Guardrails
from cosmos_predict2._src.predict2.utils.model_loader import (
    create_model_from_consolidated_checkpoint_with_fsdp,
)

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


def fourier_encode_1d(x: torch.Tensor, num_freqs: int = 8) -> torch.Tensor:
    freqs = (2.0 ** torch.arange(num_freqs, device=x.device, dtype=x.dtype)) * math.pi
    ang = x.unsqueeze(-1) * freqs
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class CartoGateAdapter(nn.Module):
    """Stream 1: Clean 6-ch 3D OSM Screen-Space Geometry Adapter (3D Buildings + Soft Centerline ONLY)."""
    def __init__(self, num_early: int = 10, c_dim: int = 384, hidden_dim: int = 2048, sigma0: float = 0.35, tau: float = 0.07):
        super().__init__()
        self.num_early = int(num_early)
        self.sigma0 = float(sigma0)
        self.tau = float(tau)
        self.stem1 = nn.Sequential(
            nn.Conv3d(6, 128, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
            nn.SiLU(),
        )
        self.stem2 = nn.Conv3d(128, c_dim, kernel_size=(4, 2, 2), stride=(4, 2, 2))
        self.norm = nn.LayerNorm(c_dim)
        self.act = nn.SiLU()
        self.main_projs = nn.ModuleList([nn.Linear(c_dim, hidden_dim, bias=False) for _ in range(num_early)])
        for m in self.main_projs:
            nn.init.zeros_(m.weight)

    def sigma_gate(self, sigma: torch.Tensor) -> torch.Tensor:
        g = torch.sigmoid((sigma.float() - self.sigma0) / self.tau)
        return torch.where(sigma.float() < 0.10, torch.zeros_like(g), g)

    def encode_geom(self, geom_u8: torch.Tensor) -> torch.Tensor:
        assert geom_u8.ndim == 5 and geom_u8.shape[1] == 6, f"Expected [B,6,77,176,320], got {tuple(geom_u8.shape)}"
        x = geom_u8.float() / 255.0
        x[:, 1:4] = x[:, 1:4] * 2.0 - 1.0
        h = self.stem1(x)
        pad = h[:, :, :1].expand(-1, -1, 3, -1, -1)
        h = self.stem2(torch.cat([pad, h], dim=2))
        return self.act(self.norm(h.permute(0, 2, 3, 4, 1)))

    def block_residual(self, bi: int, carto_tok: torch.Tensor, disocc_gate: torch.Tensor, sig_gate: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = self.main_projs[bi](carto_tok)
            h = h - h.mean(dim=-1, keepdim=True)
            return h * disocc_gate * sig_gate.view(-1, 1, 1, 1, 1)


class EpipolarRayCrossAttnBlock(nn.Module):
    """Column-Wise Epipolar Ray Cross-Attention (44 vertical queries x K=24 BEV ray keys) with Analytical Ground-Plane Bias."""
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
        # Per-head learnable ground-plane attention bias strength & residual MLP over [dlog_r, |dlog_r|, is_gnd, is_closer]
        self.gnd_sharpness = nn.Parameter(torch.linspace(0.3, 1.4, num_heads, dtype=torch.float32))
        self.bias_mlp = nn.Sequential(
            nn.Linear(4, 16),
            nn.SiLU(),
            nn.Linear(16, num_heads),
        )
        nn.init.normal_(self.bias_mlp[-1].weight, 0.0, 1e-3)
        nn.init.zeros_(self.bias_mlp[-1].bias)
        nn.init.zeros_(self.out_proj.weight)  # Strict Zero-Init -> Step 0 identical to SWM!

    def forward(
        self,
        x_main: torch.Tensor,       # [B, T=20, H=44, W=80, 2048]
        bev_kv: torch.Tensor,       # [B*T*W, K=24, attn_dim]
        pe_h: torch.Tensor,         # [1, H=44, attn_dim]
        geom_bias_in: torch.Tensor, # [H=44, K=24, 4] = [dlog_r, |dlog_r|, is_gnd, is_closer]
        disocc_gate: torch.Tensor,  # [B, T, H, W, 1]
        sig_gate: torch.Tensor,     # [B]
    ) -> torch.Tensor:
        B, T, H, W, D = x_main.shape
        N = B * T * W
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x_col = x_main.permute(0, 1, 3, 2, 4).reshape(N, H, D)
            q = self.q_proj(self.q_norm(x_col)) + pe_h
            kv = self.kv_norm(bev_kv)
            k = self.k_proj(kv)
            v = self.v_proj(kv)
            qh = q.view(N, H, self.num_heads, self.head_dim).transpose(1, 2)
            kh = k.view(N, -1, self.num_heads, self.head_dim).transpose(1, 2)
            vh = v.view(N, -1, self.num_heads, self.head_dim).transpose(1, 2)

            # Analytical ground-plane Gaussian prior + learnable residual bias: [1, num_heads, H, K]
            dlog_r = geom_bias_in[:, :, 0]        # [H, K]
            is_gnd = geom_bias_in[:, :, 2]        # [H, K] in {0, 1}
            sharp = F.softplus(self.gnd_sharpness).view(self.num_heads, 1, 1)
            prior = -sharp * (dlog_r.unsqueeze(0) ** 2) * is_gnd.unsqueeze(0)
            res_b = self.bias_mlp(geom_bias_in).permute(2, 0, 1)  # [num_heads, H, K]
            attn_bias = (prior + res_b).unsqueeze(0).to(qh.dtype)

            ao = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=attn_bias)
            ao = ao.transpose(1, 2).reshape(N, H, self.attn_dim)
            res = self.out_proj(ao)
            res = res - res.mean(dim=-1, keepdim=True)
            res = res.view(B, T, W, H, D).permute(0, 1, 3, 2, 4)
            return (res * disocc_gate * sig_gate.view(-1, 1, 1, 1, 1)).to(x_main.dtype)


class BEVRayAttnAdapter(nn.Module):
    """
    Stream 2 (v2): Unprojected Cloud-Free Aerial Orthophoto Multi-Scale BEV-RayAttn:
      - Frozen DINOv3-SAT-493M (1024-dim, 80x80 grid, Gram-anchored satellite semantics)
      - Trainable Fine Orthophoto Curb/Lane Conv Stem (784x784 -> 196x196 x 64, ~1.4 m/px!)
      - Analytical Ground-Plane Epipolar Attention Bias (r_ground(h) = cam_h / tan(phi_h), K=24 rays)
    """
    def __init__(
        self,
        bev_blocks: List[int] = (0, 2, 4, 6, 8),
        dino_dim: int = 1024,
        fine_dim: int = 64,
        attn_dim: int = 512,
        num_heads: int = 8,
        hidden_dim: int = 2048,
    ):
        super().__init__()
        self.bev_blocks = list(bev_blocks)
        self.block_to_idx = {bi: idx for idx, bi in enumerate(self.bev_blocks)}
        # Lightweight trainable 784x784 -> 196x196 fine orthophoto stem for crisp curbs, lanes & crosswalks!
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
        self.elev_mlp = nn.Sequential(
            nn.Linear(16, attn_dim),
            nn.SiLU(),
            nn.Linear(attn_dim, attn_dim),
        )
        r_log = (np.log(R_STEPS) - math.log(3.0)) / (math.log(85.0) - math.log(3.0)) * 2.0 - 1.0
        self.register_buffer("r_log_buf", torch.from_numpy(r_log.astype(np.float32)), persistent=False)
        self.register_buffer("r_steps_buf", torch.from_numpy(R_STEPS.astype(np.float32)), persistent=False)
        self.attn_blocks = nn.ModuleList([
            EpipolarRayCrossAttnBlock(hidden_dim=hidden_dim, attn_dim=attn_dim, num_heads=num_heads)
            for _ in self.bev_blocks
        ])

    def build_vertical_geometry(self, fy: float, cy: float, cam_h: float, device: torch.device):
        """Computes exact per-row elevation tan(phi_h) and analytical ground-plane hit distance bias features."""
        v_rows = (torch.arange(44, device=device, dtype=torch.float32) + 0.5) * 16.0
        tan_phi = (v_rows - float(cy)) / float(fy)  # >0 below horizon, <0 above horizon
        is_gnd = (tan_phi > 0.015).float()
        r_gnd = (float(cam_h) / tan_phi.clamp(min=0.015)).clamp(2.5, 95.0)  # [44]
        dlog_r = torch.log(self.r_steps_buf.unsqueeze(0) / r_gnd.unsqueeze(1))  # [44, K]
        dlog_r = dlog_r.clamp(-3.0, 3.0) * is_gnd.unsqueeze(1)
        is_closer = ((self.r_steps_buf.unsqueeze(0) < r_gnd.unsqueeze(1)).float()) * is_gnd.unsqueeze(1)
        geom_bias_in = torch.stack([
            dlog_r,
            dlog_r.abs(),
            is_gnd.unsqueeze(1).expand(-1, self.r_steps_buf.shape[0]),
            is_closer,
        ], dim=-1)  # [44, K, 4]
        pe_h = self.elev_mlp(fourier_encode_1d(tan_phi.clamp(-1.0, 1.0), num_freqs=8)).unsqueeze(0)  # [1, 44, attn_dim]
        return pe_h, geom_bias_in

    def encode_bev_rays(
        self,
        bev_dino: torch.Tensor,   # [B, 1024, 80, 80] fp16 (DINOv3-SAT-493M)
        bev_rgb: torch.Tensor,    # [B, 3, 784, 784] uint8 (cloud-free orthophoto)
        ray_grid: torch.Tensor,   # [B, 20, 80, 24, 2] fp32
        fy: float = FY_SWM,
        cy: float = CY_SWM,
        cam_h: float = 1.85,
    ):
        assert bev_rgb.dtype == torch.uint8, f"bev_rgb must be uint8 [0..255], got {bev_rgb.dtype}"
        B, T, W, K, _ = ray_grid.shape
        grid_flat = ray_grid.view(B, T * W, K, 2).float()
        rgb_m11 = bev_rgb.float() / 127.5 - 1.0
        # 1) Sample frozen DINOv3-SAT-493M (80x80)
        f_dino = F.grid_sample(bev_dino.float(), grid_flat, mode="bilinear", padding_mode="zeros", align_corners=False)
        # 2) Run trainable fine curb/lane stem (784x784 -> 196x196) with checkpointing in bf16!
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if self.training and torch.is_grad_enabled():
                fine_map = torch.utils.checkpoint.checkpoint(self.fine_stem, rgb_m11, use_reentrant=False)
            else:
                fine_map = self.fine_stem(rgb_m11)
        f_fine = F.grid_sample(fine_map.float(), grid_flat, mode="bilinear", padding_mode="zeros", align_corners=False)
        # 3) Sample raw crisp RGB
        f_rgb = F.grid_sample(rgb_m11, grid_flat, mode="bilinear", padding_mode="zeros", align_corners=False)

        feat = torch.cat([f_dino, f_fine, f_rgb], dim=1).permute(0, 2, 3, 1).reshape(B * T * W, K, -1)
        r_pe = fourier_encode_1d(self.r_log_buf, num_freqs=8).unsqueeze(0).expand(B * T * W, -1, -1)
        bev_kv = self.bev_proj(torch.cat([feat, r_pe], dim=-1))
        pe_h, geom_bias_in = self.build_vertical_geometry(fy, cy, cam_h, ray_grid.device)
        return bev_kv, pe_h, geom_bias_in

    def block_residual(
        self, bi: int, x_main: torch.Tensor, bev_kv: torch.Tensor, pe_h: torch.Tensor,
        geom_bias_in: torch.Tensor, disocc_gate: torch.Tensor, sig_gate: torch.Tensor,
    ) -> torch.Tensor:
        blk = self.attn_blocks[self.block_to_idx[bi]]
        if self.training and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(
                blk, x_main, bev_kv, pe_h, geom_bias_in, disocc_gate, sig_gate, use_reentrant=False
            )
        return blk(x_main, bev_kv, pe_h, geom_bias_in, disocc_gate, sig_gate)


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


def build_swm_model(sac_mode: str = "mm_only"):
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


def load_clip_rgb_77(fr_dir: Path, c: dict) -> np.ndarray:
    sd = fr_dir / c["seq_id"]
    return np.stack([np.asarray(Image.open(sd / f"{i:06d}.jpg").convert("RGB")) for i in range(c["s0"], c["s0"] + c["T"])], axis=0)


def load_clip_geom_u8(geom_dir: Path, c: dict) -> np.ndarray:
    sd = geom_dir / c["seq_id"]
    g = np.stack([np.load(sd / f"{i:06d}.npy") for i in range(c["s0"], c["s0"] + c["T"])], axis=0)  # [77, 6, 176, 320]
    return np.transpose(g, (1, 0, 2, 3)).copy()  # [6, 77, 176, 320]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["osm", "dual"], default="dual")
    ap.add_argument("--run-name", type=str, default="dual_v2_nolora")
    ap.add_argument("--data-root", type=str, default="/content/cartoswm_v2_data")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--ckpt-every", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--lr-carto", type=float, default=2.0e-4)
    ap.add_argument("--lr-bev", type=float, default=2.0e-4)
    ap.add_argument("--num-early", type=int, default=10)
    ap.add_argument("--bev-blocks", type=str, default="0,2,4,6,8")
    ap.add_argument("--bev-dim", type=int, default=512)
    ap.add_argument("--bev-heads", type=int, default=8)
    ap.add_argument("--sigma0", type=float, default=0.35)
    ap.add_argument("--tau", type=float, default=0.07)
    ap.add_argument("--sac-mode", type=str, default="mm_only")
    ap.add_argument("--eval-n", type=int, default=6)
    ap.add_argument("--num-steps-infer", type=int, default=35)
    ap.add_argument("--guidance", type=float, default=7.0)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--skip-baseline-swm", action="store_true")
    ap.add_argument("--skip-infer", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    init_environment()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    t_global = time.perf_counter()

    data_root = Path(args.data_root)
    fr_dir = data_root / "frames_1280x704"
    geom_dir = data_root / "osm_clean_176x320"
    depth_dir = data_root / "i0_depth_cal"
    bev_dir = data_root / "bev_dinov3_sat"
    cache_dir = Path("/content/cartoswm_v2_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path("/content/cartoswm_v2_out") / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    man = json.loads((data_root / "cartoswm_v2_manifest.json").read_text())
    train_clips, val_clips = man["train"], man["val"]
    all_clips = train_clips + val_clips
    bev_blocks = [int(x) for x in args.bev_blocks.split(",") if x.strip()]
    print(f"=== CARTOSWM-V2 ZERO-LORA [{args.mode.upper()}] run={args.run_name} | bev_blocks={bev_blocks} | steps={args.steps} ===", flush=True)

    model = build_swm_model(sac_mode=args.sac_mode)
    if hasattr(model, "net_ema") and model.net_ema is not None:
        model.net_ema = None
        gc.collect(); torch.cuda.empty_cache()

    # 1) Cache prompts once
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
        gc.collect(); torch.cuda.empty_cache()

    # 2) Cache GT + warped I_0 latents once
    n_miss = sum(1 for c in all_clips if not (cache_dir / f"{c['clip_id']}.pt").exists())
    if n_miss > 0:
        move_module(model.net, "cpu"); gc.collect(); torch.cuda.empty_cache()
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
        move_module(model.net, "cuda")
    move_module(model.tokenizer.model, "cpu"); gc.collect(); torch.cuda.empty_cache()

    # 3) 100% FROZEN SWM DiT (ZERO LoRA!) + Clean Dual Adapters
    model.net.to(dtype=torch.bfloat16)
    model.net.requires_grad_(False)
    gc.collect(); torch.cuda.empty_cache()

    carto_gate = CartoGateAdapter(num_early=args.num_early, sigma0=args.sigma0, tau=args.tau).cuda().float()
    bev_adapter: Optional[BEVRayAttnAdapter] = None
    if args.mode == "dual":
        bev_adapter = BEVRayAttnAdapter(
            bev_blocks=bev_blocks, dino_dim=1024, fine_dim=64, attn_dim=args.bev_dim, num_heads=args.bev_heads
        ).cuda().float()

    T_MAIN = 20
    active = {
        "carto_tok": None, "disocc_gate": None,
        "sig_gate_osm": None, "sig_gate_bev": None,
        "bev_kv": None, "pe_h": None, "geom_bias_in": None, "enabled": True,
    }

    def _make_block_hook(bi: int):
        def hook(mod, inp, out):
            if not active["enabled"] or active["disocc_gate"] is None:
                return out
            dg = active["disocc_gate"]
            main_h = out[:, :T_MAIN]
            ct, sg_osm = active["carto_tok"], active["sig_gate_osm"]
            if ct is not None and sg_osm is not None and bi < carto_gate.num_early:
                main_h = main_h + carto_gate.block_residual(bi, ct, dg, sg_osm).to(out.dtype)
            if bev_adapter is not None and bi in bev_adapter.block_to_idx:
                bkv, peh, gbi, sg_bev = active["bev_kv"], active["pe_h"], active["geom_bias_in"], active["sig_gate_bev"]
                if bkv is not None and sg_bev is not None:
                    main_h = main_h + bev_adapter.block_residual(bi, main_h, bkv, peh, gbi, dg, sg_bev).to(out.dtype)
            return torch.cat([main_h, out[:, T_MAIN:]], dim=1)
        return hook

    for bi in range(args.num_early):
        model.net.blocks[bi].register_forward_hook(_make_block_hook(bi))

    # Official SWM open-world single-image exploration masks (la_mask=0, ref_mask=0!)
    cond_mask_1 = torch.zeros((1, 1, 20, 88, 160), device="cuda", dtype=torch.bfloat16)
    cond_mask_1[:, :, 0] = 1.0
    inv_cond_patch = torch.ones((1, 20, 44, 80, 1), device="cuda", dtype=torch.float32)
    inv_cond_patch[:, 0] = 0.0
    pad_mask_1 = torch.zeros((1, 1, 704, 1280), device="cuda", dtype=torch.bfloat16)
    fps_1 = torch.tensor([10.0], device="cuda", dtype=torch.float32)
    ref_mask_0 = torch.zeros((1, 5), device="cuda", dtype=torch.float32)
    ref_t_0 = torch.tensor([[3, 7, 11, 15, 19]], device="cuda", dtype=torch.long)
    la_t_0 = torch.tensor([[24]], device="cuda", dtype=torch.long)
    la_mask_0 = torch.zeros((1, 1), device="cuda", dtype=torch.float32)
    cam_mask_1 = torch.tensor([1.0], device="cuda", dtype=torch.float32)

    def build_net_kwargs(d: dict, text_emb: torch.Tensor) -> dict:
        zero_lat = torch.zeros_like(d["i0_lat"].unsqueeze(0).to("cuda", torch.bfloat16))
        ref_lats = zero_lat.unsqueeze(1).expand(-1, 5, -1, -1, -1, -1).contiguous()
        la_lats = zero_lat.unsqueeze(1)
        main_ext = d["main_ext"].unsqueeze(0).cuda()
        main_K = d["main_K"].unsqueeze(0).cuda()
        return {
            "crossattn_emb": text_emb.unsqueeze(0).to("cuda", torch.bfloat16),
            "condition_video_input_mask_B_C_T_H_W": cond_mask_1,
            "conditional_latents_B_C_T_H_W": d["warp_lat"].unsqueeze(0).to("cuda", torch.bfloat16),
            "warp_mask_B_1_T_H_W": d["warp_mask"].unsqueeze(0).to("cuda", torch.bfloat16),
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

    def compute_disocc_gate(wm: torch.Tensor) -> torch.Tensor:
        m_patch = F.avg_pool2d(wm.float()[0, 0], kernel_size=2, stride=2).unsqueeze(0).unsqueeze(-1)
        return (1.0 - m_patch.clamp(0.0, 1.0)) * inv_cond_patch

    def load_bev_tensors(cid: str):
        bd = torch.load(bev_dir / f"{cid}.pt", map_location="cpu", weights_only=False)
        return bd["bev_dino"].unsqueeze(0).cuda(), bd["bev_rgb"].unsqueeze(0).cuda(), bd["ray_grid"].unsqueeze(0).cuda()

    param_groups = [{"params": list(carto_gate.parameters()), "lr": args.lr_carto, "weight_decay": 1e-4}]
    if bev_adapter is not None:
        param_groups.append({"params": list(bev_adapter.parameters()), "lr": args.lr_bev, "weight_decay": 1e-4})
    n_train_params = sum(p.numel() for g in param_groups for p in g["params"])
    print(f"[Params] 100% Frozen SWM DiT (ZERO LoRA!) | Trainable adapters = {n_train_params/1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW(param_groups)
    warmup = max(10, args.steps // 10)
    lr_sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) if s < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, args.steps - warmup)))
    )

    start_step = 0
    if args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        carto_gate.load_state_dict(ck["carto_gate"])
        if bev_adapter is not None and ck.get("bev_adapter") is not None:
            bev_adapter.load_state_dict(ck["bev_adapter"])
        start_step = int(ck.get("step", 0))
        print(f"[RESUME] Loaded {args.resume} at step {start_step}", flush=True)

    @torch.no_grad()
    def eval_val_fm(use_osm: bool, use_bev: bool) -> tuple[float, float]:
        carto_gate.eval()
        if bev_adapter is not None:
            bev_adapter.eval()
        tot_all, tot_blind = [], []
        for idx, c in enumerate(val_clips):
            d = torch.load(cache_dir / f"{c['clip_id']}.pt", map_location="cpu", weights_only=False)
            gt_lat = d["gt_lat"].unsqueeze(0).cuda().float()
            wm = d["warp_mask"].unsqueeze(0).cuda().float()
            kw = build_net_kwargs(d, prompts_emb[c["tag"]])
            gen = torch.Generator(device="cuda").manual_seed(9000 + idx)
            eps = torch.randn(gt_lat.shape, device="cuda", dtype=torch.float32, generator=gen)
            sig = torch.tensor([0.65], device="cuda", dtype=torch.float32)
            x_t = (1.0 - sig.view(1, 1, 1, 1, 1)) * gt_lat + sig.view(1, 1, 1, 1, 1) * eps
            x_t[:, :, :1] = gt_lat[:, :, :1]
            v_tgt = eps - gt_lat

            sg = carto_gate.sigma_gate(sig)
            active["enabled"] = (use_osm or (use_bev and bev_adapter is not None))
            active["carto_tok"] = carto_gate.encode_geom(torch.from_numpy(load_clip_geom_u8(geom_dir, c)).unsqueeze(0).cuda()) if use_osm else None
            active["disocc_gate"] = compute_disocc_gate(wm) if active["enabled"] else None
            active["sig_gate_osm"] = sg if use_osm else None
            if use_bev and bev_adapter is not None:
                bd, br, rg = load_bev_tensors(c["clip_id"])
                _, fy_c, _, cy_c = c["intrinsics"]
                active["bev_kv"], active["pe_h"], active["geom_bias_in"] = bev_adapter.encode_bev_rays(
                    bd, br, rg, fy=fy_c, cy=cy_c, cam_h=float(c.get("cam_h", 1.85))
                )
                active["sig_gate_bev"] = sg
            else:
                active["bev_kv"], active["pe_h"], active["geom_bias_in"], active["sig_gate_bev"] = None, None, None, None

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_pred = model.net(x_B_C_T_H_W=x_t.to(torch.bfloat16), timesteps_B_T=(sig * 1000.0).view(1, 1), **kw).float()
            err = (v_pred[:, :, 1:] - v_tgt[:, :, 1:]) ** 2
            tot_all.append(float(err.mean().item()))
            blind = (1.0 - wm[:, :, 1:]).clamp(0.0, 1.0)
            tot_blind.append(float((err * blind).sum().item() / max(float(blind.sum().item()) * 16.0, 1.0)))
        for k in ("carto_tok", "disocc_gate", "sig_gate_osm", "sig_gate_bev", "bev_kv", "pe_h", "geom_bias_in"):
            active[k] = None
        carto_gate.train()
        if bev_adapter is not None:
            bev_adapter.train()
        return float(np.mean(tot_all)), float(np.mean(tot_blind))

    # 4) Train loop (zero-init step-0 check!)
    if start_step < args.steps:
        v0a, v0b = eval_val_fm(use_osm=True, use_bev=(bev_adapter is not None))
        print(f"[VAL-FM step={start_step}] all={v0a:.4f} | blind_holes={v0b:.4f}", flush=True)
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
                kw = build_net_kwargs(d, prompts_emb[c["tag"]])

                # Sample sigma biased to structural regime (sigma > 0.35) where adapters act
                u = float(rng.uniform(0.35, 0.96)) if rng.random() < 0.85 else float(rng.uniform(0.08, 0.35))
                sig = torch.tensor([u], device="cuda", dtype=torch.float32)
                eps = torch.randn_like(gt_lat)
                x_t = (1.0 - sig.view(1, 1, 1, 1, 1)) * gt_lat + sig.view(1, 1, 1, 1, 1) * eps
                x_t[:, :, :1] = gt_lat[:, :, :1]
                v_tgt = eps - gt_lat

                sg = carto_gate.sigma_gate(sig)
                active["enabled"] = True
                active["carto_tok"] = carto_gate.encode_geom(torch.from_numpy(load_clip_geom_u8(geom_dir, c)).unsqueeze(0).cuda())
                active["disocc_gate"] = compute_disocc_gate(wm)
                active["sig_gate_osm"] = sg
                if bev_adapter is not None:
                    bd, br, rg = load_bev_tensors(c["clip_id"])
                    _, fy_c, _, cy_c = c["intrinsics"]
                    active["bev_kv"], active["pe_h"], active["geom_bias_in"] = bev_adapter.encode_bev_rays(
                        bd, br, rg, fy=fy_c, cy=cy_c, cam_h=float(c.get("cam_h", 1.85))
                    )
                    active["sig_gate_bev"] = sg

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    v_pred = model.net(x_B_C_T_H_W=x_t.to(torch.bfloat16), timesteps_B_T=(sig * 1000.0).view(1, 1), **kw).float()
                w_spatial = 1.0 + 2.0 * (1.0 - wm[:, :, 1:]).clamp(0.0, 1.0)
                loss = (((v_pred[:, :, 1:] - v_tgt[:, :, 1:]) ** 2) * w_spatial).mean() / args.grad_accum
                loss.backward()
                step_l += float(loss.item())
                for k in ("carto_tok", "disocc_gate", "sig_gate_osm", "sig_gate_bev", "bev_kv", "pe_h", "geom_bias_in"):
                    active[k] = None

            all_p = [p for g in param_groups for p in g["params"]]
            torch.nn.utils.clip_grad_norm_(all_p, 1.0)
            opt.step(); lr_sched.step()
            acc_l += step_l; n_log += 1

            if step == start_step + 1 or step % args.log_every == 0 or step == args.steps:
                cw = float(np.mean([m.weight.detach().float().norm().item() for m in carto_gate.main_projs]))
                bw_s = f" | bev_w={float(np.mean([b.out_proj.weight.detach().float().norm().item() for b in bev_adapter.attn_blocks])):.3f}" if bev_adapter is not None else ""
                print(
                    f"[{args.run_name} step {step:4d}/{args.steps}] loss={acc_l/max(1,n_log):.4f} | "
                    f"carto_w={cw:.3f}{bw_s} | lr={lr_sched.get_last_lr()[0]:.2e} | "
                    f"VRAM={torch.cuda.max_memory_allocated()/1e9:.1f}GB | t={time.perf_counter()-t_tr:.1f}s",
                    flush=True,
                )
                acc_l = 0.0; n_log = 0

            if step % args.ckpt_every == 0 or step == args.steps:
                ck_p = out_dir / f"{args.run_name}_step_{step:05d}.pt"
                torch.save({
                    "step": step, "mode": args.mode, "zero_lora": True,
                    "num_early": args.num_early, "bev_blocks": bev_blocks,
                    "bev_dim": args.bev_dim, "bev_heads": args.bev_heads,
                    "sigma0": args.sigma0, "tau": args.tau,
                    "carto_gate": carto_gate.state_dict(),
                    "bev_adapter": bev_adapter.state_dict() if bev_adapter is not None else None,
                }, ck_p)
                va, vb = eval_val_fm(use_osm=True, use_bev=(bev_adapter is not None))
                print(f"  [CKPT] Saved {ck_p} | [VAL-FM step={step}] all={va:.4f} | blind_holes={vb:.4f}", flush=True)

    if args.skip_infer:
        print(f"\nTRAIN_V2_DONE ({args.run_name}) in {(time.perf_counter()-t_global)/60:.1f} min!", flush=True)
        return

    # 5) Official 704x1280 HD Inference (la_mask=0, ref_mask=0, full Cosmos-Guardrail1!)
    carto_gate.eval(); model.net.eval()
    if bev_adapter is not None:
        bev_adapter.eval()
    guardrails = Guardrails(offload_model_to_cpu=True)

    @torch.inference_mode()
    def sample_clip_704x1280(c: dict, use_osm: bool, use_bev: bool, seed: int = 42) -> np.ndarray:
        d = torch.load(cache_dir / f"{c['clip_id']}.pt", map_location="cpu", weights_only=False)
        gt_lat = d["gt_lat"].unsqueeze(0).to("cuda", torch.float32)
        wm = d["warp_mask"].unsqueeze(0).cuda().float()
        kw_pos = build_net_kwargs(d, prompts_emb[c["tag"]])
        kw_neg = build_net_kwargs(d, prompts_emb["_neg"])
        carto_tok = carto_gate.encode_geom(torch.from_numpy(load_clip_geom_u8(geom_dir, c)).unsqueeze(0).cuda()) if use_osm else None
        dis_gate = compute_disocc_gate(wm) if (use_osm or use_bev) else None
        bev_kv, pe_h, geom_bias_in = (None, None, None)
        if use_bev and bev_adapter is not None:
            bd, br, rg = load_bev_tensors(c["clip_id"])
            _, fy_c, _, cy_c = c["intrinsics"]
            bev_kv, pe_h, geom_bias_in = bev_adapter.encode_bev_rays(
                bd, br, rg, fy=fy_c, cy=cy_c, cam_h=float(c.get("cam_h", 1.85))
            )

        sched = model.sample_scheduler
        sched.set_timesteps(args.num_steps_infer, device="cuda", shift=5.0, use_kerras_sigma=False)
        lat = torch.randn((1, 16, 20, 88, 160), device="cuda", dtype=torch.float32, generator=torch.Generator(device="cuda").manual_seed(seed))
        lat[:, :, :1] = gt_lat[:, :, :1]
        for t_step in sched.timesteps:
            sig = float(t_step.item()) / 1000.0
            sg = carto_gate.sigma_gate(torch.tensor([sig], device="cuda", dtype=torch.float32))
            t_bt = t_step.view(1, 1).to(device="cuda", dtype=torch.float32)
            lat[:, :, :1] = gt_lat[:, :, :1]
            active["enabled"] = (use_osm or (use_bev and bev_adapter is not None))
            active["carto_tok"] = carto_tok
            active["disocc_gate"] = dis_gate
            active["sig_gate_osm"] = sg if use_osm else None
            active["bev_kv"], active["pe_h"], active["geom_bias_in"] = bev_kv, pe_h, geom_bias_in
            active["sig_gate_bev"] = sg if (use_bev and bev_adapter is not None) else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_pos = model.net(x_B_C_T_H_W=lat.to(torch.bfloat16), timesteps_B_T=t_bt, **kw_pos).float()
                v_neg = model.net(x_B_C_T_H_W=lat.to(torch.bfloat16), timesteps_B_T=t_bt, **kw_neg).float()
            lat = sched.step(v_neg + args.guidance * (v_pos - v_neg), t_step, lat, return_dict=False)[0]
            lat[:, :, :1] = gt_lat[:, :, :1]

        active["enabled"] = False
        move_module(model.net, "cpu"); gc.collect(); torch.cuda.empty_cache()
        move_module(model.tokenizer.model, "cuda")
        vid_m11 = model.decode(lat.to(torch.bfloat16))
        move_module(model.tokenizer.model, "cpu"); gc.collect(); torch.cuda.empty_cache()
        vid_u8_cthw = ((vid_m11[0].float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu()
        checked = guardrails.check_video(vid_u8_cthw)
        move_module(model.net, "cuda")
        return checked.permute(1, 2, 3, 0).cpu().numpy().astype(np.uint8)

    def write_mp4(frs_rgb: np.ndarray, path: Path):
        H, W = frs_rgb.shape[1], frs_rgb.shape[2]
        wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
        for fr in frs_rgb:
            wr.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        wr.release()

    for vi, c in enumerate(val_clips[: args.eval_n]):
        cid = c["clip_id"]
        guardrails.check_prompt(c["prompt"])
        gt_p = out_dir.parent / f"gt_{cid}.mp4"
        if not gt_p.exists():
            write_mp4(load_clip_rgb_77(fr_dir, c), gt_p)
        gen = sample_clip_704x1280(c, use_osm=True, use_bev=(bev_adapter is not None), seed=42)
        write_mp4(gen, out_dir / f"{args.run_name}_{cid}.mp4")
        if not args.skip_baseline_swm:
            base_p = out_dir.parent / f"swm_base_{cid}.mp4"
            if not base_p.exists():
                write_mp4(sample_clip_704x1280(c, use_osm=False, use_bev=False, seed=42), base_p)
        print(f"  [EVAL] {vi+1}/{args.eval_n} {cid} done", flush=True)


if __name__ == "__main__":
    main()
