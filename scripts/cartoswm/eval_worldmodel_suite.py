#!/usr/bin/env python3
"""
eval_worldmodel_suite.py
========================
Unified evaluation harness matching BOTH:
  - Seoul World Model (SWM, arXiv:2603.15583): FID, FVD*, Img.Q.*, RotErr/TransErr, mPSNR, mLPIPS
  - CityRAG (arXiv:2604.19741): PSNR, SSIM, LPIPS, PSNR-S, SSIM-S, LPIPS-S, FID, Static DINO, RPE(1s)
Plus CartoWorld's semantic adherence (Road / Bldg / Veg / Sky IoU) & exposure diagnostics (Luma, Crush<0.08).

(*FVD requires I3D weights; VBench Img.Q. requires pyiqa/vbench; marked N/A cleanly when absent.
 Note: SWM masks static regions with SAM3 and runs on Busan/Ann-Arbor; CityRAG runs on 100 scenes.
 When N < 20 clips, FID is flagged as diagnostic-only small-sample.)
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import lpips
import numpy as np
import scipy.linalg
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms
from transformers import (
    AutoImageProcessor,
    AutoModel,
    SegformerForSemanticSegmentation,
    SegformerImageProcessor,
)

# Exact Boreas 1280x704 16:9 intrinsics (from prepare_boreas_v2_clean.py)
W_RAW, H_RAW = 2448.0, 2048.0
Y0_HD, Y1_HD = int(H_RAW * 0.10), int(H_RAW * 0.79)
H_169_RAW = int(round(W_RAW * 704.0 / 1280.0))
Y0_169 = Y0_HD + (Y1_HD - Y0_HD - H_169_RAW) // 2
W_SWM, H_SWM = 1280.0, 704.0
K_BOREAS = np.array([
    [1440.1585693359375 * (W_SWM / W_RAW), 0.0, 1218.2277290412530 * (W_SWM / W_RAW)],
    [0.0, 1446.9215087890625 * (H_SWM / H_169_RAW), (1045.2721531292409 - Y0_169) * (H_SWM / H_169_RAW)],
    [0.0, 0.0, 1.0],
], dtype=np.float64)


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_rgb(path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(frames, axis=0)


def compute_ssim_map(g: np.ndarray, p: np.ndarray) -> np.ndarray:
    gy = 0.299 * g[..., 0] + 0.587 * g[..., 1] + 0.114 * g[..., 2]
    py = 0.299 * p[..., 0] + 0.587 * p[..., 1] + 0.114 * p[..., 2]
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    mg = cv2.GaussianBlur(gy, (11, 11), 1.5)
    mp = cv2.GaussianBlur(py, (11, 11), 1.5)
    sg2 = np.maximum(cv2.GaussianBlur(gy * gy, (11, 11), 1.5) - mg * mg, 0.0)
    sp2 = np.maximum(cv2.GaussianBlur(py * py, (11, 11), 1.5) - mp * mp, 0.0)
    sgp = cv2.GaussianBlur(gy * py, (11, 11), 1.5) - mg * mp
    return ((2 * mg * mp + C1) * (2 * sgp + C2)) / np.maximum(
        (mg * mg + mp * mp + C1) * (sg2 + sp2 + C2), 1e-12
    )


def frechet_distance(f1: np.ndarray, f2: np.ndarray) -> float:
    f1 = np.asarray(f1, dtype=np.float64)
    f2 = np.asarray(f2, dtype=np.float64)
    mu1, mu2 = f1.mean(axis=0), f2.mean(axis=0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    diff = mu1 - mu2
    # Small jitter for numerical stability on low-sample covariance matrices
    eps = 1e-6 * np.eye(s1.shape[0], dtype=np.float64)
    covmean = scipy.linalg.sqrtm((s1 + eps) @ (s2 + eps))
    if isinstance(covmean, tuple):
        covmean = covmean[0]
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(s1 + s2 - 2.0 * covmean))


def rot_angle_deg(R_err: np.ndarray) -> float:
    tr = float(np.clip((np.trace(R_err) - 1.0) * 0.5, -1.0, 1.0))
    return math.degrees(math.acos(tr))


def relative_pose_sift(img1: np.ndarray, img2: np.ndarray, K: np.ndarray) -> Tuple[np.ndarray | None, np.ndarray | None]:
    g1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY)
    g2 = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create(nfeatures=1500)
    k1, d1 = sift.detectAndCompute(g1, None)
    k2, d2 = sift.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(k1) < 20 or len(k2) < 20:
        return None, None
    bf = cv2.BFMatcher(cv2.NORM_L2)
    matches = bf.knnMatch(d1, d2, k=2)
    good = [m for m, n in matches if m.distance < 0.75 * n.distance]
    if len(good) < 16:
        return None, None
    p1 = np.float64([k1[m.queryIdx].pt for m in good])
    p2 = np.float64([k2[m.trainIdx].pt for m in good])
    try:
        E, mask = cv2.findEssentialMat(p1, p2, K, method=cv2.RANSAC, prob=0.999, threshold=1.5)
        if E is None or E.shape != (3, 3):
            return None, None
        ninl, R, t, _ = cv2.recoverPose(E, p1, p2, K, mask=mask)
    except cv2.error:
        return None, None
    if ninl < 12:
        return None, None
    return R, t.reshape(3)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-dir", default="/Volumes/SSD/world_model_project/brain_scratch/cartoswm_v2_clean/results")
    ap.add_argument("--opta-dir", default="/Volumes/SSD/world_model_project/cartoworld/gcp_backup/opt_a_ctrlnet")
    ap.add_argument("--sweep-dir", default="")
    ap.add_argument("--clips", nargs="+", default=["summer_sun_06190_77f", "spring_sun_05230_77f"])
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--out", default="/Volumes/SSD/world_model_project/cartoworld/assets/cartoswm/v3_swm_cityrag_metrics.json")
    args = ap.parse_args()

    dev = pick_device()
    print(f"[eval] device={dev} | clips={args.clips} | stride={args.stride}", flush=True)
    v2_dir, opta_dir = Path(args.v2_dir), Path(args.opta_dir)

    t0 = time.time()
    s_proc = SegformerImageProcessor.from_pretrained("nvidia/segformer-b2-finetuned-cityscapes-1024-1024")
    s_mod = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b2-finetuned-cityscapes-1024-1024").to(dev).eval()
    _orig_torch_load = torch.load
    torch.load = functools.partial(_orig_torch_load, weights_only=False)
    try:
        lp_sp = lpips.LPIPS(net="alex", spatial=True).to(dev).eval()
    finally:
        torch.load = _orig_torch_load
    dino_id = "facebook/dinov2-base"
    d_proc = AutoImageProcessor.from_pretrained(dino_id)
    d_mod = AutoModel.from_pretrained(dino_id).to(dev).eval()
    inc = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT, transform_input=False)
    inc.fc = torch.nn.Identity()
    inc = inc.to(dev).eval()
    inc_tf = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    print(f"[eval] loaded SegFormer-B2, LPIPS-Alex, DINOv2-base, Inception-V3 in {time.time()-t0:.1f}s", flush=True)

    # Check optional FVD / VBench Img.Q. availability (never fake missing metrics!)
    has_vbench = False
    try:
        import pyiqa  # noqa: F401
        has_vbench = True
    except Exception:
        pass
    print(f"[eval] optional: FVD=N/A (no I3D weights) | VBench_ImgQ(MUSIQ)={'OK' if has_vbench else 'N/A (no pyiqa)'}", flush=True)

    def seg_video(vid: np.ndarray, stride: int) -> Dict[int, np.ndarray]:
        out = {}
        H, W = vid.shape[1], vid.shape[2]
        idxs = list(range(1, len(vid), stride))
        for b0 in range(0, len(idxs), 4):
            chunk = idxs[b0:b0 + 4]
            inp = s_proc(images=[Image.fromarray(vid[i]) for i in chunk], return_tensors="pt").to(dev)
            logits = F.interpolate(s_mod(**inp).logits.float(), size=(H // 2, W // 2), mode="bilinear", align_corners=False)
            for i, p in zip(chunk, logits.argmax(dim=1).cpu().numpy().astype(np.uint8)):
                out[i] = p
        return out

    def dino_patches(vid: np.ndarray, idxs: List[int]) -> Dict[int, Tuple[np.ndarray, int, int]]:
        out = {}
        for b0 in range(0, len(idxs), 4):
            chunk = idxs[b0:b0 + 4]
            inp = d_proc(images=[Image.fromarray(vid[i]) for i in chunk], return_tensors="pt").to(dev)
            hs = d_mod(**inp).last_hidden_state[:, 1:, :].float()  # drop CLS
            # Infer patch grid from pixel_values (patch=14)
            hp = inp["pixel_values"].shape[-2] // 14
            wp = inp["pixel_values"].shape[-1] // 14
            hs = F.normalize(hs, dim=-1).cpu().numpy()
            for i, feat in zip(chunk, hs):
                out[i] = (feat, hp, wp)
        return out

    def inception_feats(vid: np.ndarray, idxs: List[int]) -> np.ndarray:
        feats = []
        for b0 in range(0, len(idxs), 8):
            chunk = idxs[b0:b0 + 8]
            x = torch.stack([inc_tf(Image.fromarray(vid[i])) for i in chunk]).to(dev)
            feats.append(inc(x).float().cpu().numpy())
        return np.concatenate(feats, axis=0)

    def eval_clip_method(gt, pred, sg_d, sp_d, dg_d, dp_d, f_lo, f_hi):
        psnr_u, psnr_s, ssim_u, ssim_s, lp_u, lp_s, sdino = [], [], [], [], [], [], []
        ri = ru = roi = rou = swi = swu = bi = bu = vi = vu = si = su = 0
        lg, lp_, crg, crp = [], [], [], []
        for fi in sorted(sg_d.keys()):
            if not (f_lo <= fi <= f_hi):
                continue
            sg, sp = sg_d[fi], sp_d[fi]
            # Static mask strictly from GT (no gaming by hallucinating dynamic objects!)
            stat = sg < 11
            H2, W2 = sg.shape
            g_rs = cv2.resize(gt[fi], (W2, H2), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            p_rs = cv2.resize(pred[fi], (W2, H2), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            # Luminance / crush
            gy = 0.299 * g_rs[..., 0] + 0.587 * g_rs[..., 1] + 0.114 * g_rs[..., 2]
            py = 0.299 * p_rs[..., 0] + 0.587 * p_rs[..., 1] + 0.114 * p_rs[..., 2]
            lg.append(float(gy.mean())); lp_.append(float(py.mean()))
            crg.append(float((gy < 0.08).mean())); crp.append(float((py < 0.08).mean()))
            # Unmasked & static-masked PSNR/SSIM
            mse_u = float(np.mean((g_rs - p_rs) ** 2))
            psnr_u.append(-10.0 * math.log10(max(mse_u, 1e-8)))
            sm = compute_ssim_map(g_rs, p_rs)
            ssim_u.append(float(sm.mean()))
            if stat.sum() > 100:
                mse_s = float(np.mean((g_rs[stat] - p_rs[stat]) ** 2))
                psnr_s.append(-10.0 * math.log10(max(mse_s, 1e-8)))
                ssim_s.append(float(sm[stat].mean()))
            # Unmasked & spatial static-masked LPIPS (AlexNet)
            tg = torch.from_numpy(g_rs).permute(2, 0, 1).unsqueeze(0).to(dev) * 2.0 - 1.0
            tp = torch.from_numpy(p_rs).permute(2, 0, 1).unsqueeze(0).to(dev) * 2.0 - 1.0
            lmap = lp_sp(tg, tp).float().squeeze().cpu().numpy()
            lp_u.append(float(lmap.mean()))
            if stat.sum() > 100:
                lp_s.append(float(lmap[stat].mean()))
            # Static DINOv2 cosine similarity
            if fi in dg_d and fi in dp_d:
                fg, hp, wp = dg_d[fi]
                fp, _, _ = dp_d[fi]
                sm_d = cv2.resize(stat.astype(np.float32), (wp, hp), interpolation=cv2.INTER_AREA) > 0.5
                mf = sm_d.reshape(-1)
                if mf.sum() > 5 and mf.shape[0] == fg.shape[0]:
                    sdino.append(float(np.sum(fg[mf] * fp[mf], axis=1).mean()))
            # Semantic IoU (report Road-Only & Sidewalk separately in addition to combined Road+SW!)
            for cls_set, k in [((0, 1), "r"), ((0,), "ro"), ((1,), "sw"), ((2, 3, 4), "b"), ((8,), "v"), ((10,), "s")]:
                mg, mp = np.isin(sg, cls_set), np.isin(sp, cls_set)
                inter, union = int((mg & mp).sum()), int((mg | mp).sum())
                if k == "r": ri += inter; ru += union
                elif k == "ro": roi += inter; rou += union
                elif k == "sw": swi += inter; swu += union
                elif k == "b": bi += inter; bu += union
                elif k == "v": vi += inter; vu += union
                else: si += inter; su += union
        # 1-second RPE via SIFT + Essential Matrix (matches CityRAG's 1 s RPE window at 10 FPS!)
        rpe_rot_errs, rpe_tdir_errs = [], []
        for fi in range(max(1, f_lo), f_hi - 9, 5):
            Rg, tg = relative_pose_sift(gt[fi], gt[fi + 10], K_BOREAS)
            Rp, tp = relative_pose_sift(pred[fi], pred[fi + 10], K_BOREAS)
            if Rg is not None and Rp is not None:
                rpe_rot_errs.append(rot_angle_deg(Rg.T @ Rp))
                if np.linalg.norm(tg) > 1e-6 and np.linalg.norm(tp) > 1e-6:
                    c = float(np.clip(np.dot(tg, tp) / (np.linalg.norm(tg) * np.linalg.norm(tp)), -1.0, 1.0))
                    rpe_tdir_errs.append(math.degrees(math.acos(c)))
        return {
            "psnr": round(float(np.mean(psnr_u)), 2),
            "ssim": round(float(np.mean(ssim_u)), 4),
            "lpips": round(float(np.mean(lp_u)), 4),
            "psnr_s": round(float(np.mean(psnr_s)), 2),
            "ssim_s": round(float(np.mean(ssim_s)), 4),
            "lpips_s": round(float(np.mean(lp_s)), 4),
            "static_dino": round(float(np.mean(sdino)), 4) if sdino else None,
            "road_iou": round(ri / max(ru, 1), 4),
            "road_only_iou": round(roi / max(rou, 1), 4),
            "sidewalk_iou": round(swi / max(swu, 1), 4),
            "bldg_iou": round(bi / max(bu, 1), 4),
            "veg_iou": round(vi / max(vu, 1), 4),
            "sky_iou": round(si / max(su, 1), 4),
            "rpe_rot_1s_deg_emat": round(float(np.mean(rpe_rot_errs)), 2) if rpe_rot_errs else None,
            "rpe_tdir_1s_deg_emat": round(float(np.mean(rpe_tdir_errs)), 2) if rpe_tdir_errs else None,
            "rpe_n_pairs": len(rpe_rot_errs),
            "luma_pred": round(float(np.mean(lp_)), 3),
            "luma_gt": round(float(np.mean(lg)), 3),
            "crush_lt08_pred": round(float(np.mean(crp)), 3),
            "crush_lt08_gt": round(float(np.mean(crg)), 3),
        }

    methods = ["SWM_Base", "Dual_v2", "OPT_A_CtrlNet"]
    sweep_dir = Path(args.sweep_dir) if args.sweep_dir else None
    if sweep_dir and sweep_dir.exists():
        for tag, lbl in [("s1p5_r0p65", "OPT_A_s1p5_r065"), ("s1p0_r0p65", "OPT_A_s1p0_r065")]:
            if all((sweep_dir / f"opt_a_{tag}_{c}.mp4").exists() for c in args.clips):
                methods.append(lbl)
    inc_gt_all, inc_pred_all = [], {m: [] for m in methods}
    inc_gt_b, inc_pred_b = [], {m: [] for m in methods}
    per_clip = {}
    for cid in args.clips:
        gt = load_rgb(v2_dir / f"gt_{cid}.mp4")
        vids = {
            "SWM_Base": load_rgb(v2_dir / f"swm_base_{cid}.mp4"),
            "Dual_v2": load_rgb(v2_dir / f"dual_v2_nolora_{cid}.mp4"),
            "OPT_A_CtrlNet": load_rgb(opta_dir / f"opt_a_ctrlnet_{cid}.mp4"),
        }
        if "OPT_A_s1p5_r065" in methods:
            vids["OPT_A_s1p5_r065"] = load_rgb(sweep_dir / f"opt_a_s1p5_r0p65_{cid}.mp4")
        if "OPT_A_s1p0_r065" in methods:
            vids["OPT_A_s1p0_r065"] = load_rgb(sweep_dir / f"opt_a_s1p0_r0p65_{cid}.mp4")
        sg = seg_video(gt, args.stride)
        dino_idxs = sorted(sg.keys())[::2]  # every 4th frame
        dg = dino_patches(gt, dino_idxs)
        inc_idxs_all = list(range(1, len(gt)))
        inc_idxs_b = list(range(25, len(gt)))
        inc_gt_all.append(inception_feats(gt, inc_idxs_all))
        inc_gt_b.append(inception_feats(gt, inc_idxs_b))
        per_clip[cid] = {}
        for m in methods:
            sp = seg_video(vids[m], args.stride)
            dp = dino_patches(vids[m], dino_idxs)
            inc_pred_all[m].append(inception_feats(vids[m], inc_idxs_all))
            inc_pred_b[m].append(inception_feats(vids[m], inc_idxs_b))
            per_clip[cid][m] = {
                "early_t01_24": eval_clip_method(gt, vids[m], sg, sp, dg, dp, 1, 24),
                "blind_t25_76": eval_clip_method(gt, vids[m], sg, sp, dg, dp, 25, 76),
                "full_t01_76": eval_clip_method(gt, vids[m], sg, sp, dg, dp, 1, 76),
            }
        print(f"[{cid}] DONE", flush=True)

    f_gt_all = np.concatenate(inc_gt_all, axis=0)
    f_gt_b = np.concatenate(inc_gt_b, axis=0)
    summary = {}
    for m in methods:
        summary[m] = {}
        for sp in ("early_t01_24", "blind_t25_76", "full_t01_76"):
            keys = list(per_clip[args.clips[0]][m][sp].keys())
            d_sp = {}
            for k in keys:
                vals = [per_clip[c][m][sp][k] for c in args.clips if per_clip[c][m][sp][k] is not None]
                d_sp[k] = round(float(np.mean(vals)), 4) if vals else None
            summary[m][sp] = d_sp
        summary[m]["fid_full_smallN"] = round(frechet_distance(f_gt_all, np.concatenate(inc_pred_all[m], axis=0)), 2)
        summary[m]["fid_blind_smallN"] = round(frechet_distance(f_gt_b, np.concatenate(inc_pred_b[m], axis=0)), 2)

    out = {
        "meta": {
            "n_clips": len(args.clips),
            "n_frames_full": int(f_gt_all.shape[0]),
            "n_frames_blind": int(f_gt_b.shape[0]),
            "fid_warning": "Diagnostic relative ranking only when n_clips < 20 (SWM/CityRAG report on ~100 scenes).",
            "static_mask": "SegFormer-B2 Cityscapes IDs < 11 (SWM uses SAM3).",
            "lpips_trunk": "alex",
            "dino_model": dino_id,
            "rpe_estimator": "SIFT + EssentialMatrix (1s=10 frames; local CPU proxy vs VGGT-1B on Colab)",
            "fvd": "N/A (requires I3D weights)",
            "vbench_imgq": "N/A (requires pyiqa/vbench)",
        },
        "summary": summary,
        "per_clip": per_clip,
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print("\n=== FULL METRIC SUMMARY (FULL t=01..76) ===")
    for m in methods:
        s = summary[m]["full_t01_76"]
        print(f"  {m:<14} | PSNR={s['psnr']:.2f} SSIM={s['ssim']:.3f} LPIPS={s['lpips']:.3f} | "
              f"PSNR-S={s['psnr_s']:.2f} SSIM-S={s['ssim_s']:.3f} LPIPS-S={s['lpips_s']:.3f} | "
              f"DINO={s['static_dino']:.3f} | FID*={summary[m]['fid_full_smallN']:.1f} | "
              f"RPE_r={s['rpe_rot_1s_deg_emat']}deg RPE_t={s['rpe_tdir_1s_deg_emat']}deg")
    print("\n=== FULL METRIC SUMMARY (BLIND t=25..76) ===")
    for m in methods:
        s = summary[m]["blind_t25_76"]
        print(f"  {m:<14} | PSNR={s['psnr']:.2f} SSIM={s['ssim']:.3f} LPIPS={s['lpips']:.3f} | "
              f"PSNR-S={s['psnr_s']:.2f} SSIM-S={s['ssim_s']:.3f} LPIPS-S={s['lpips_s']:.3f} | "
              f"DINO={s['static_dino']:.3f} | FID*={summary[m]['fid_blind_smallN']:.1f} | "
              f"RPE_r={s['rpe_rot_1s_deg_emat']}deg RPE_t={s['rpe_tdir_1s_deg_emat']}deg | "
              f"Rd={s['road_iou']*100:.1f}% Bg={s['bldg_iou']*100:.1f}% Sky={s['sky_iou']*100:.1f}%")
    print(f"\nSaved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
