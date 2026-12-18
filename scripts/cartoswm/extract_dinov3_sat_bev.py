#!/usr/bin/env python3
"""
extract_dinov3_sat_bev.py
=========================
Isolated DINOv3-SAT-493M (`facebook/dinov3-vitl16-pretrain-sat493m`) offline BEV feature extractor.

Why isolated?
  SWM's `.venv` pins `transformers==4.51.3`, whereas `DINOv3ViTModel` requires `transformers>=4.56`.
  Running this standalone script via:
      uv run --with "transformers>=4.56" --with torch --with pillow --with numpy extract_dinov3_sat_bev.py ...
  extracts razor-sharp 80x80 x 1024 (from 1280x1280 orthophotos, patch=16, 2D RoPE + Gram anchored!)
  satellite-native foundation tokens ONCE offline per clip with ZERO dependency conflict with SWM!

Inputs:
  --bev-dir  Directory containing `{clip_id}_bev_1280.png` (and `{clip_id}_meta.npz` with `bev_rgb_784`, `ray_grid`, `meta`)
Outputs:
  Writes `{clip_id}.pt` containing:
    - `bev_dino`: fp16 `[1024, 80, 80]` L2-normalized DINOv3-SAT-493M spatial tokens
    - `bev_rgb` : uint8 `[3, 784, 784]` full-res cloud-free orthophoto for the trainable 196x196 fine curb stem
    - `ray_grid`: fp32 `[20, 80, 24, 2]` normalized epipolar ray coordinates (K=24)
    - `meta`    : dict (`e_c`, `n_c`, `S_m`, `city`, `source`)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel

MODEL_ID = "facebook/dinov3-vitl16-pretrain-sat493m"
IMG_SIZE = 1280   # 1280 / 16 = 80x80 dense satellite token grid!
GRID_SIZE = 80


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bev-dir", type=str, required=True, help="Folder containing *_bev_1280.png + *_meta.npz")
    ap.add_argument("--out-dir", type=str, required=True, help="Output folder for final {clip_id}.pt files")
    ap.add_argument("--model-id", type=str, default=MODEL_ID)
    args = ap.parse_args()

    bev_dir = Path(args.bev_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    imgs = sorted(bev_dir.glob("*_bev_1280.png"))
    todo = []
    for p in imgs:
        cid = p.name.replace("_bev_1280.png", "")
        if not (out_dir / f"{cid}.pt").exists():
            todo.append((cid, p))
    print(f"[DINOv3-SAT] Found {len(imgs)} BEV orthophotos ({len(todo)} pending) in {bev_dir}", flush=True)
    if not todo:
        return

    t0 = time.perf_counter()
    print(f"[DINOv3-SAT] Loading frozen `{args.model_id}` (bfloat16)...", flush=True)
    model = AutoModel.from_pretrained(args.model_id).cuda().to(torch.bfloat16).eval()
    n_reg = int(getattr(model.config, "num_register_tokens", 4))
    hidden_size = int(getattr(model.config, "hidden_size", 1024))
    patch_size = int(getattr(model.config, "patch_size", 16))
    assert patch_size == 16 and IMG_SIZE // patch_size == GRID_SIZE, f"Unexpected patch_size={patch_size}"
    print(f"  hidden_size={hidden_size}, patch_size={patch_size}, num_register_tokens={n_reg}, grid={GRID_SIZE}x{GRID_SIZE}", flush=True)

    # Standard ImageNet / SAT normalization used by DINOv3
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda", dtype=torch.bfloat16).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda", dtype=torch.bfloat16).view(1, 3, 1, 1)

    for idx, (cid, img_p) in enumerate(todo):
        meta_p = bev_dir / f"{cid}_meta.npz"
        meta_j = bev_dir / f"{cid}_meta.json"
        if not meta_p.exists():
            print(f"  [WARN] Missing {meta_p}, skipping {cid}", flush=True)
            continue

        im1280 = np.asarray(Image.open(img_p).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR))
        x = torch.from_numpy(im1280).permute(2, 0, 1).unsqueeze(0).cuda().to(torch.bfloat16) / 255.0
        x = (x - mean) / std
        hs = model(pixel_values=x).last_hidden_state  # [1, 1 + n_reg + 80*80, 1024]
        patch_tok = hs[0, 1 + n_reg :, :].float()
        assert patch_tok.shape == (GRID_SIZE * GRID_SIZE, hidden_size), f"Unexpected DINOv3 shape: {patch_tok.shape}"
        patch_tok = F.normalize(patch_tok, dim=-1)
        bev_dino = patch_tok.view(GRID_SIZE, GRID_SIZE, hidden_size).permute(2, 0, 1).to(torch.float16).cpu()

        npz = np.load(meta_p)
        bev_rgb_784 = npz["bev_rgb_784"]   # [784, 784, 3] uint8
        ray_grid = npz["ray_grid"]         # [20, 80, 24, 2] fp32
        assert bev_rgb_784.dtype == np.uint8 and bev_rgb_784.shape == (784, 784, 3)
        assert ray_grid.shape == (20, 80, 24, 2) and float(np.abs(ray_grid).max()) < 0.99
        meta = json.loads(meta_j.read_text()) if meta_j.exists() else {}

        torch.save({
            "bev_dino": bev_dino,                                             # [1024, 80, 80] fp16
            "bev_rgb": torch.from_numpy(bev_rgb_784).permute(2, 0, 1).contiguous(),  # [3, 784, 784] uint8
            "ray_grid": torch.from_numpy(ray_grid.astype(np.float32)),        # [20, 80, 24, 2] fp32
            "meta": meta,
            "encoder": args.model_id,
        }, out_dir / f"{cid}.pt")

        if (idx + 1) % 25 == 0 or (idx + 1) == len(todo):
            print(f"  [DINOv3-SAT] {idx+1}/{len(todo)} done ({time.perf_counter()-t0:.1f}s)", flush=True)

    print(f"=== DINOV3-SAT-493M EXTRACTION DONE ({len(todo)} clips in {time.perf_counter()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
