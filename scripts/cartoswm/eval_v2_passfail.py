#!/usr/bin/env python3
"""
eval_v2_passfail.py
===================
Strict Pass/Fail Evaluator for CartoSWM-Dual v2 vs SWM_Base (matched la_mask=0, ref_mask=0, seed=42)
on unseen Boreas blind turns (`summer_sun_06190` 98.3 deg & `spring_sun_05230` 82.3 deg):
  Computes PSNR-S, SSIM-S, LPIPS-S, Road/Bldg/Veg IoU, VGGT-1B RotErr & TransErr,
  and outputs 3-row HD storyboards (`SHOWDOWN_V2_{cid}.jpg`) + `v2_passfail_metrics.json`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict

import cv2
import lpips
import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

sys.path.insert(0, "/content")
from eval_cartoswm_3way import align_vggt_to_gt, compute_ssim_masked, load_video_rgb, run_vggt_poses


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", type=str, default="dual_v2_nolora")
    ap.add_argument("--data-root", type=str, default="/content/cartoswm_v2_data")
    ap.add_argument("--out-root", type=str, default="/content/cartoswm_v2_out")
    ap.add_argument("--eval-n", type=int, default=2)
    args = ap.parse_args()

    out_root = Path(args.out_root)
    run_dir = out_root / args.run_name
    eval_dir = out_root / "eval_v2"
    eval_dir.mkdir(parents=True, exist_ok=True)

    man = json.loads((Path(args.data_root) / "cartoswm_v2_manifest.json").read_text())
    val_clips = man["val"][: args.eval_n]

    s_proc = SegformerImageProcessor.from_pretrained("nvidia/segformer-b2-finetuned-cityscapes-1024-1024")
    s_mod = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b2-finetuned-cityscapes-1024-1024").cuda().eval()
    lp_fn = lpips.LPIPS(net="alex").cuda().eval()
    vggt_mod = None
    try:
        from vggt.models.vggt import VGGT
        vggt_mod = VGGT.from_pretrained("facebook/VGGT-1B").cuda().eval()
    except Exception as e:
        print(f"[WARN] VGGT-1B unavailable: {e}", flush=True)

    def seg_video(vid: np.ndarray, stride: int = 2) -> Dict[int, np.ndarray]:
        out = {}
        H, W = vid.shape[1], vid.shape[2]
        idxs = list(range(1, len(vid), stride))
        for b0 in range(0, len(idxs), 8):
            chunk = idxs[b0:b0 + 8]
            inp = s_proc(images=[Image.fromarray(vid[i]) for i in chunk], return_tensors="pt").to("cuda")
            logits = torch.nn.functional.interpolate(s_mod(**inp).logits, size=(H // 2, W // 2), mode="bilinear", align_corners=False)
            for i, p in zip(chunk, logits.argmax(dim=1).cpu().numpy().astype(np.uint8)):
                out[i] = p
        return out

    def eval_pair(gt, pred, seg_gt, seg_pr, c2w_gt):
        res = {}
        for split_name, f_lo, f_hi in [("early_t01_24", 1, 24), ("blind_t25_76", 25, 76), ("full_t01_76", 1, 76)]:
            psnrs, ssims, lpipss, r_i, r_u, b_i, b_u, v_i, v_u = [], [], [], 0, 0, 0, 0, 0, 0
            for fi in sorted(seg_gt.keys()):
                if not (f_lo <= fi <= f_hi):
                    continue
                sg, sp = seg_gt[fi], seg_pr[fi]
                stat = (sg < 11) & (sp < 11)
                g_rs = cv2.resize(gt[fi], (sg.shape[1], sg.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                p_rs = cv2.resize(pred[fi], (sg.shape[1], sg.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                if stat.sum() > 100:
                    mse = float(np.mean((g_rs[stat] - p_rs[stat]) ** 2))
                    psnrs.append(-10.0 * math.log10(max(mse, 1e-8)))
                    ssims.append(compute_ssim_masked(g_rs, p_rs, stat))
                tg = torch.from_numpy(g_rs * stat[..., None]).permute(2, 0, 1).unsqueeze(0).cuda() * 2.0 - 1.0
                tp = torch.from_numpy(p_rs * stat[..., None]).permute(2, 0, 1).unsqueeze(0).cuda() * 2.0 - 1.0
                lpipss.append(float(lp_fn(tg, tp).item()))
                for cls_set, k in [((0, 1), "r"), ((2, 3, 4), "b"), ((8,), "v")]:
                    mg, mp = np.isin(sg, cls_set), np.isin(sp, cls_set)
                    inter, union = int((mg & mp).sum()), int((mg | mp).sum())
                    if k == "r": r_i += inter; r_u += union
                    elif k == "b": b_i += inter; b_u += union
                    else: v_i += inter; v_u += union
            rot_e, tr_e = 0.0, 0.0
            if vggt_mod is not None:
                v_idxs = np.linspace(f_lo, f_hi, 12).round().astype(int).tolist()
                rot_e, tr_e = align_vggt_to_gt(run_vggt_poses(vggt_mod, pred, v_idxs), c2w_gt[v_idxs])
            res[split_name] = {
                "psnr_s": round(float(np.mean(psnrs)), 2),
                "ssim_s": round(float(np.mean(ssims)), 4) if ssims else 0.0,
                "lpips_s": round(float(np.mean(lpipss)), 4),
                "road_iou": round(r_i / max(r_u, 1), 4),
                "bldg_iou": round(b_i / max(b_u, 1), 4),
                "veg_iou": round(v_i / max(v_u, 1), 4),
                "rot_err_deg": round(rot_e, 2),
                "trans_err": round(tr_e, 4),
            }
        return res

    all_m = {}
    for c in val_clips:
        cid = c["clip_id"]
        c2w_gt = np.array(c["c2w_rel_m"], dtype=np.float64)
        gt = load_video_rgb(out_root / f"gt_{cid}.mp4")
        swm = load_video_rgb(out_root / f"swm_base_{cid}.mp4")
        v2 = load_video_rgb(run_dir / f"{args.run_name}_{cid}.mp4")
        sg, s_swm, s_v2 = seg_video(gt), seg_video(swm), seg_video(v2)
        all_m[cid] = {
            "SWM_Base": eval_pair(gt, swm, sg, s_swm, c2w_gt),
            "CartoSWM_Dual_v2": eval_pair(gt, v2, sg, s_v2, c2w_gt),
        }
        # 3-row HD storyboard
        idxs = [0, 15, 30, 45, 60, 76]
        Wt, Ht, lm, tb, gap = 400, 220, 265, 46, 4
        b0, b1 = all_m[cid]["SWM_Base"]["blind_t25_76"], all_m[cid]["CartoSWM_Dual_v2"]["blind_t25_76"]
        rows = [
            ("Row 1: Real Unseen GT\n(7.7s Boreas Northern\nBlind Turn)", gt, (255, 255, 255)),
            (f"Row 2: SWM Base (la=0)\nPSNR={b0['psnr_s']:.2f} SSIM={b0['ssim_s']:.3f}\nRd={b0['road_iou']*100:.1f}% Bg={b0['bldg_iou']*100:.1f}%\nVg={b0['veg_iou']*100:.1f}% Rot={b0['rot_err_deg']:.1f}°", swm, (255, 145, 145)),
            (f"Row 3: CartoSWM-Dual v2\n(CleanOSM+DINOv3-SAT+0LoRA)\nPSNR={b1['psnr_s']:.2f} SSIM={b1['ssim_s']:.3f}\nRd={b1['road_iou']*100:.1f}% Bg={b1['bldg_iou']*100:.1f}%\nVg={b1['veg_iou']*100:.1f}% Rot={b1['rot_err_deg']:.1f}°", v2, (115, 255, 165)),
        ]
        canvas = Image.new("RGB", (lm + len(idxs) * (Wt + gap), tb + len(rows) * (Ht + gap) + 8), (14, 16, 22))
        dr = ImageDraw.Draw(canvas)
        dr.text((14, 14), f"CARTOSWM-DUAL V2 PASS/FAIL TEST (704x1280 HD, Clean OSM + DINOv3-SAT-493M + Zero LoRA) — {cid}", fill=(245, 248, 255))
        for ci, fi in enumerate(idxs):
            x = lm + ci * (Wt + gap)
            dr.text((x + 8, 29), f"t={fi:02d} ({fi/10:.1f}s)" + (" [BLIND]" if fi >= 25 else ""), fill=(255, 130, 130) if fi >= 25 else (160, 230, 255))
        for ri, (lbl, vid, col) in enumerate(rows):
            y = tb + ri * (Ht + gap)
            dr.rectangle((4, y, lm - 6, y + Ht), fill=(22, 26, 36))
            dr.multiline_text((12, y + 32), lbl, fill=col, spacing=5)
            for ci, fi in enumerate(idxs):
                canvas.paste(Image.fromarray(vid[fi]).resize((Wt, Ht), Image.Resampling.LANCZOS), (lm + ci * (Wt + gap), y))
        canvas.save(eval_dir / f"SHOWDOWN_V2_{cid}.jpg", quality=94)
        print(f"=== {cid} BLIND(t25..76) ===", flush=True)
        print("  SWM_Base :", b0, flush=True)
        print("  Dual_v2  :", b1, flush=True)

    summary = {}
    for mk in ("SWM_Base", "CartoSWM_Dual_v2"):
        summary[mk] = {}
        for sp in ("early_t01_24", "blind_t25_76", "full_t01_76"):
            keys = list(all_m[val_clips[0]["clip_id"]][mk][sp].keys())
            summary[mk][sp] = {k: round(float(np.mean([all_m[c["clip_id"]][mk][sp][k] for c in val_clips])), 4) for k in keys}
    (eval_dir / "v2_passfail_metrics.json").write_text(json.dumps({"summary": summary, "per_clip": all_m}, indent=2))
    print("\n=== EVAL_V2_PASSFAIL_DONE ===", flush=True)
    print(json.dumps(summary["SWM_Base"]["blind_t25_76"]), flush=True)
    print(json.dumps(summary["CartoSWM_Dual_v2"]["blind_t25_76"]), flush=True)


if __name__ == "__main__":
    main()
