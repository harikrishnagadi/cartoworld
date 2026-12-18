#!/usr/bin/env python3
"""
compute_i0_depths_v2.py
=======================
Universal sky-clamped OSM-calibrated metric depth generator for ALL cities in `cartoswm_v2_manifest.json`
(Boreas Toronto + Argoverse 2 PIT/MIA/ATX/DTW/PAO/WDC + KITTI-360 + Munich):
  - Loads Depth-Anything-V2-Metric-Outdoor-Large in fp32 (no transformers fp16 neck mismatch!)
  - Anchors metric depth scale to analytical 3D OSM walls + flat ground plane (SegFormer road/sidewalk)
  - Clamps SegFormer sky pixels (class 10) to 120.0 m
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModelForDepthEstimation,
    SegformerForSemanticSegmentation,
    SegformerImageProcessor,
)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="/content/cartoswm_v2_data")
    args = ap.parse_args()

    root = Path(args.data_root)
    fr_dir = root / "frames_1280x704"
    geom_dir = root / "osm_clean_176x320"
    depth_dir = root / "i0_depth_cal"
    depth_dir.mkdir(parents=True, exist_ok=True)

    man = json.loads((root / "cartoswm_v2_manifest.json").read_text())
    all_clips = man["train"] + man["val"]
    todo = [c for c in all_clips if not (depth_dir / f"{c['clip_id']}_i0_cal.npy").exists()]
    print(f"[I0-Depth-v2] {len(all_clips)} total clips ({len(todo)} pending)", flush=True)
    if not todo:
        return

    t0 = time.perf_counter()
    dep_id = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf"
    d_proc = AutoImageProcessor.from_pretrained(dep_id)
    d_mod = AutoModelForDepthEstimation.from_pretrained(dep_id).cuda().eval()
    seg_id = "nvidia/segformer-b2-finetuned-cityscapes-1024-1024"
    s_proc = SegformerImageProcessor.from_pretrained(seg_id)
    s_mod = SegformerForSemanticSegmentation.from_pretrained(seg_id).cuda().eval()

    for idx, c in enumerate(todo):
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

        m_gnd = (~bldg_m) & valid & np.isin(seg, [0, 1]) & (z_osm >= 3.5) & (z_osm <= 45.0)
        m_bldg = bldg_m & valid & np.isin(seg, [2, 3]) & (z_osm >= 6.0) & (z_osm <= 65.0)
        m_all = m_gnd | m_bldg
        s_med = float(np.median(z_osm[m_all] / d_mono[m_all])) if m_all.sum() > 500 else 0.65
        d_cal = np.clip(d_mono * float(np.clip(s_med, 0.35, 1.6)), 1.0, 120.0).astype(np.float32)
        d_cal[seg == 10] = 120.0
        np.save(depth_dir / f"{c['clip_id']}_i0_cal.npy", d_cal)
        if (idx + 1) % 25 == 0 or (idx + 1) == len(todo):
            print(f"  [I0-Depth-v2] {idx+1}/{len(todo)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    del d_mod, d_proc, s_mod, s_proc
    gc.collect(); torch.cuda.empty_cache()
    print(f"=== I0-DEPTH-V2 DONE in {time.perf_counter()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
