#!/usr/bin/env python3
"""Extracts DINOv3-SAT-493M (80x80x1024) tensors for the 3 Counterfactual Swap BEV variants (real, canyon, park)."""
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel

MODEL_ID = "facebook/dinov3-vitl16-pretrain-sat493m"

@torch.inference_mode()
def main():
    data_root = Path("/content/cartoswm_v2_data")
    cf_dir = data_root / "counterfactual_v3"
    ref_bd = torch.load(data_root / "bev_dinov3_sat" / "summer_sun_06190_77f.pt", map_location="cpu", weights_only=False)
    ray_grid = ref_bd["ray_grid"]

    mod = AutoModel.from_pretrained(MODEL_ID).cuda().to(torch.bfloat16).eval()
    n_reg = int(getattr(mod.config, "num_register_tokens", 4))
    hidden_size = int(getattr(mod.config, "hidden_size", 1024))
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda", dtype=torch.bfloat16).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda", dtype=torch.bfloat16).view(1, 3, 1, 1)

    for variant in ("real", "canyon", "park"):
        img = Image.open(cf_dir / f"bev_raw_{variant}_784.jpg").convert("RGB")
        im1280 = np.asarray(img.resize((1280, 1280), Image.Resampling.BILINEAR))
        x = torch.from_numpy(im1280).permute(2, 0, 1).unsqueeze(0).cuda().to(torch.bfloat16) / 255.0
        x = (x - mean) / std
        hs = mod(pixel_values=x).last_hidden_state
        patch_tok = F.normalize(hs[0, 1 + n_reg :, :].float(), dim=-1)
        bev_dino = patch_tok.view(80, 80, hidden_size).permute(2, 0, 1).to(torch.float16).cpu()
        rgb784 = torch.from_numpy(np.asarray(img.resize((784, 784), Image.Resampling.BILINEAR))).permute(2, 0, 1).contiguous()
        torch.save({"bev_dino": bev_dino, "bev_rgb": rgb784, "ray_grid": ray_grid}, cf_dir / f"bev_dinov3_{variant}.pt")
        print(f"  [CF DINOv3-SAT] Saved bev_dinov3_{variant}.pt | shape={tuple(bev_dino.shape)}", flush=True)

if __name__ == "__main__":
    main()
