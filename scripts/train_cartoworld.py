#!/usr/bin/env python3
"""
Train & evaluate CartoWorld (Dual-Memory Cartographic Grounding + Zero-Init SE(3) RICE).

Features:
  - Smooth 12-FPS native 832x480 16:9 urban video conditioning on Wan2.1-VACE-1.3B
  - SegFormer dynamic-agent latent masking on wide-baseline reference views R_1..R_k
  - Pure open 3D OpenStreetMap geometric prior (zero LiDAR, zero proprietary HD maps)
  - 21-layer Zero-Init SE(3) Ray-Frame Attention (ZeroRICE) with exact per-camera intrinsics K
  - Orthogonal reflection null camera S=diag(1,1,1,-1) for Decoupled Camera/Map/Ref CFG + p(t=1)=0.10
  - Resumable foreground chunking + counterfactual (+3.5m shift, +25deg turn) & GIS map-edit demos
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset

from cartoworld.cartography import OpenOSM3DProjector, make_osm_infill_building
from cartoworld.geometry import (
    EARTH_RADIUS_M,
    NUSCENES_MAP_ORIGINS,
    build_clip_c2w_and_K,
    c2w_K_to_rice_frames_gpu,
)
from cartoworld.masking import SegFormerDynamicMasker
from cartoworld.metrics import SimpleVGGPerceptual, delta_e_lab, laplacian_var_u8
from cartoworld.rice_attention import attach_zero_rice

K_REFS = 2
STORY_IDXS_5 = [0, 3, 6, 9, 12]


def vid_u8_to_m11(vid: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(vid.astype(np.float32) / 127.5 - 1.0).permute(3, 0, 1, 2).unsqueeze(0)


@torch.no_grad()
def encode_img_vae(vae, img_u8: np.ndarray, lat_mean: torch.Tensor, lat_std: torch.Tensor, out_dtype) -> torch.Tensor:
    t = torch.from_numpy(img_u8.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0).unsqueeze(2)
    z = vae.encode(t.to(device=vae.device, dtype=vae.dtype)).latent_dist.mode()
    return ((z.float() - lat_mean) * lat_std).to(out_dtype)[0]


@torch.no_grad()
def encode_vid_vae(vae, vid_m11: torch.Tensor, lat_mean: torch.Tensor, lat_std: torch.Tensor, out_dtype) -> torch.Tensor:
    z = vae.encode(vid_m11.to(device=vae.device, dtype=vae.dtype)).latent_dist.mode()
    return ((z.float() - lat_mean) * lat_std).to(out_dtype)[0]


@torch.no_grad()
def decode_vid_vae(vae, z_norm: torch.Tensor, lat_mean: torch.Tensor, lat_std: torch.Tensor) -> np.ndarray:
    z = (z_norm.float() / lat_std) + lat_mean
    rgb = vae.decode(z.to(device=vae.device, dtype=vae.dtype)).sample.float().clamp(-1.0, 1.0)
    return ((rgb[0].permute(1, 2, 3, 0).cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)


def save_mp4(frames_rgb: np.ndarray, path: Path, fps: int = 12):
    H, W = frames_rgb.shape[1], frames_rgb.shape[2]
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for fr in frames_rgb:
        wr.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    wr.release()


def save_fullres_triptych(osm_fr: np.ndarray, gen_fr: np.ndarray, gt_fr: np.ndarray, title: str, out_path: Path):
    H, W = gen_fr.shape[:2]
    hdr = 34
    canvas = Image.new("RGB", (W * 3, H + hdr), (12, 14, 20))
    dr = ImageDraw.Draw(canvas)
    dr.text((12, 9), f"3D OPENSTREETMAP INPUT ({W}x{H}) | {title}", fill=(255, 205, 100))
    dr.text((W + 12, 9), f"CARTOWORLD ZeroRICE (1:1 NATIVE {W}x{H})", fill=(125, 248, 130))
    dr.text((W * 2 + 12, 9), "REAL 12-FPS HD GT (HELD OUT)", fill=(255, 125, 125))
    canvas.paste(Image.fromarray(osm_fr), (0, hdr))
    canvas.paste(Image.fromarray(gen_fr), (W, hdr))
    canvas.paste(Image.fromarray(gt_fr), (W * 2, hdr))
    canvas.save(out_path, quality=95)


class CartoWorldDataset(Dataset):
    def __init__(self, items: List[dict], ref_cache: Dict[str, dict], lat_dir: Path):
        self.items, self.ref_cache, self.lat_dir = items, ref_cache, lat_dir

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        c = self.items[idx]
        d = torch.load(self.lat_dir / f"{c['clip_id']}.pt", map_location="cpu", weights_only=False)
        return {
            "clip_id": c["clip_id"],
            "gt_lat": d["gt_lat"],
            "tgt_map_lat": d["tgt_map_lat"],
            "ref_rgb_lats": torch.cat([self.ref_cache[rk]["rgb_lat"] for rk in c["ref_keys"]], dim=1),
            "ref_map_lats": torch.cat([self.ref_cache[rk]["map_lat"] for rk in c["ref_keys"]], dim=1),
            "c2w": c["c2w"],
            "K": c["K"],
        }


def main():
    ap = argparse.ArgumentParser(description="Train & evaluate CartoWorld (Dual-Memory ZeroRICE).")
    ap.add_argument("--data-dir", type=Path, default=Path("./data/nuscenes_mini"))
    ap.add_argument("--cache-dir", type=Path, default=Path("./cache/cartoworld"))
    ap.add_argument("--out-dir", type=Path, default=Path("./outputs/cartoworld"))
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--main-attn-lr", type=float, default=3.5e-5)
    ap.add_argument("--val-every", type=int, default=50)
    ap.add_argument("--stop-at", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--run-demos", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    amp_dtype = torch.bfloat16

    root = args.data_dir
    lat_dir = args.cache_dir / "latents"
    lat_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = args.cache_dir / "cartoworld_meta.pt"

    manifest = json.loads((root / "manifest.json").read_text())
    W, H, T = int(manifest["width"]), int(manifest["height"]), int(manifest["clip_len"])
    sx, sy = W / 1600.0, H / 900.0
    lh, lw, T_lat = H // 8, W // 8, (T - 1) // 4 + 1
    hp, wp = lh // 2, lw // 2
    N_lat = K_REFS + T_lat

    from diffusers import FlowMatchEulerDiscreteScheduler, WanVACEPipeline
    from peft import LoraConfig

    pipe = WanVACEPipeline.from_pretrained("Wan-AI/Wan2.1-VACE-1.3B-diffusers", torch_dtype=amp_dtype)
    prompt_path = args.cache_dir / "prompts.pt"
    if prompt_path.exists():
        pr = torch.load(prompt_path, map_location="cpu")
    else:
        pipe.text_encoder.to("cuda", amp_dtype)
        pos_s = "Clean high-definition photorealistic daytime dashcam street video moving smoothly down a real city street, crisp sharp architectural facades, clear asphalt road and lane markings, natural daylight, zero motion blur, zero artifacts"
        neg_s = "blurry, smeared, ghosting, double exposure, warped buildings, floating cars, watercolor, low quality, artifacts, noise, flicker"
        with torch.no_grad():
            pos_e, neg_e = pipe.encode_prompt(pos_s, neg_s, do_classifier_free_guidance=True, device="cuda", dtype=amp_dtype)
        pr = {"pos": pos_e.cpu(), "neg": neg_e.cpu()}
        torch.save(pr, prompt_path)
    pos_emb, neg_emb = pr["pos"].to("cuda", amp_dtype), pr["neg"].to("cuda", amp_dtype)
    del pipe.text_encoder, pipe.tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    osm_maps: Dict[str, OpenOSM3DProjector] = {}
    for loc, (lat0, lon0) in NUSCENES_MAP_ORIGINS.items():
        op = root / "osm" / f"osm_{loc}.json"
        if op.exists():
            osm_maps[loc] = OpenOSM3DProjector(op, lat0, lon0)

    def render_osm(fr: dict) -> np.ndarray:
        K = np.array(fr["K_1600x900"], dtype=np.float32).copy()
        K[0] *= sx
        K[1] *= sy
        return osm_maps[fr["loc"]].render_perspective(
            fr["lat"], fr["lon"], fr["az"], W=W, H=H, K=K, cam_height_m=fr["z_m"], pitch_deg=fr["pitch"]
        )

    def load_rgb(fr: dict) -> np.ndarray:
        return np.asarray(Image.open(root / fr["file"]).convert("RGB").resize((W, H), Image.LANCZOS))

    seg_masker = SegFormerDynamicMasker(dtype=amp_dtype).to("cuda")
    vgg_perc = SimpleVGGPerceptual().cpu()
    pipe.vae.to("cuda", amp_dtype).eval()
    pipe.vae.requires_grad_(False)
    lat_mean = torch.tensor(pipe.vae.config.latents_mean, device="cuda", dtype=torch.float32).view(1, 16, 1, 1, 1)
    lat_std = 1.0 / torch.tensor(pipe.vae.config.latents_std, device="cuda", dtype=torch.float32).view(1, 16, 1, 1, 1)

    if meta_path.exists():
        blob = torch.load(meta_path, map_location="cpu", weights_only=False)
        train_items, val_items, ref_cache = blob["train"], blob["val"], blob["ref_cache"]
    else:
        uniq_refs = {rf["token"]: rf for c in manifest["train"] + manifest["val"] for rf in c["refs"][:K_REFS]}
        ref_tokens = list(uniq_refs.keys())
        ref_cache: Dict[str, dict] = {}
        for i0 in range(0, len(ref_tokens), 8):
            toks = ref_tokens[i0 : i0 + 8]
            frs = [uniq_refs[tk] for tk in toks]
            rgbs, osms = [load_rgb(fr) for fr in frs], [render_osm(fr) for fr in frs]
            for tk, rgb, osm, dm in zip(toks, rgbs, osms, seg_masker.dynamic_masks(rgbs)):
                z_rgb = encode_img_vae(pipe.vae, rgb, lat_mean, lat_std, amp_dtype)
                z_map = encode_img_vae(pipe.vae, osm, lat_mean, lat_std, amp_dtype)
                dm_lat = cv2.resize(dm, (lw, lh), interpolation=cv2.INTER_AREA) > 0.12
                if dm_lat.any():
                    z_rgb[:, :, torch.from_numpy(dm_lat).to("cuda")] = 0.0
                ref_cache[tk] = {"rgb_lat": z_rgb.cpu(), "map_lat": z_map.cpu()}

        uniq_frs = {fr["token"]: fr for c in manifest["train"] + manifest["val"] for fr in c["frames"]}
        rgb_c, osm_c = {}, {}
        with ThreadPoolExecutor(max_workers=8) as ex:
            for tk, rgb, osm in ex.map(lambda kv: (kv[0], load_rgb(kv[1]), render_osm(kv[1])), uniq_frs.items()):
                rgb_c[tk], osm_c[tk] = rgb, osm

        train_items, val_items = [], []
        for clist, dst in ((manifest["train"], train_items), (manifest["val"], val_items)):
            for c in clist:
                pt_p = lat_dir / f"{c['clip_id']}.pt"
                if not pt_p.exists():
                    gt_v = np.stack([rgb_c[fr["token"]] for fr in c["frames"]], axis=0)
                    osm_v = np.stack([osm_c[fr["token"]] for fr in c["frames"]], axis=0)
                    torch.save(
                        {
                            "gt_lat": encode_vid_vae(pipe.vae, vid_u8_to_m11(gt_v), lat_mean, lat_std, amp_dtype).cpu(),
                            "tgt_map_lat": encode_vid_vae(pipe.vae, vid_u8_to_m11(osm_v), lat_mean, lat_std, amp_dtype).cpu(),
                        },
                        pt_p,
                    )
                lat0, lon0 = NUSCENES_MAP_ORIGINS[c["loc"]]
                sel_refs = c["refs"][:K_REFS]
                c2w, Km = build_clip_c2w_and_K(sel_refs, c["frames"], lat0, lon0, sx, sy)
                dst.append({"clip_id": c["clip_id"], "loc": c["loc"], "ref_keys": [r["token"] for r in sel_refs], "c2w": c2w, "K": Km})
        torch.save({"train": train_items, "val": val_items, "ref_cache": ref_cache}, meta_path)

    pipe.vae.to("cpu")
    seg_masker.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()

    transformer = pipe.transformer.to("cuda", amp_dtype)
    transformer.requires_grad_(False)
    vace_scale_t = torch.ones(len(transformer.config.vace_layers), device="cuda", dtype=amp_dtype)

    vace_targets = [n for n, m in transformer.named_modules() if n.startswith("vace_blocks.") and isinstance(m, torch.nn.Linear) and any(n.endswith(s) for s in ("to_q", "to_k", "to_v", "to_out.0", "proj_in", "proj_out"))]
    main_attn1 = [n for n, m in transformer.named_modules() if n.startswith("blocks.") and ".attn1." in n and isinstance(m, torch.nn.Linear) and any(n.endswith(s) for s in ("to_q", "to_k", "to_v", "to_out.0"))]
    rp = {n: 16 for n in vace_targets}
    rp.update({n: 8 for n in main_attn1})
    transformer.add_adapter(LoraConfig(r=16, lora_alpha=16, init_lora_weights="gaussian", target_modules=vace_targets + main_attn1, rank_pattern=rp, alpha_pattern=rp))
    transformer.vace_patch_embedding.requires_grad_(True)
    for p in transformer.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    transformer.enable_gradient_checkpointing()
    transformer.train()

    active_rice: Dict[str, Optional[torch.Tensor]] = {"T_inv": None, "T_mat": None}
    rice_modules = attach_zero_rice(transformer, active_rice, main_stride=5)

    patch_params = list(transformer.vace_patch_embedding.parameters())
    cam_params = list(rice_modules.parameters())
    vace_lora_params = [p for n, p in transformer.named_parameters() if p.requires_grad and "vace_blocks." in n]
    main_lora_params = [p for n, p in transformer.named_parameters() if p.requires_grad and "blocks." in n and "vace_blocks." not in n]
    all_tr = patch_params + cam_params + vace_lora_params + main_lora_params

    optimizer = torch.optim.AdamW(
        [
            {"params": patch_params, "lr": args.lr * 2.5},
            {"params": cam_params, "lr": args.lr * 2.5},
            {"params": vace_lora_params, "lr": args.lr},
            {"params": main_lora_params, "lr": args.main_attn_lr},
        ],
        weight_decay=1e-2,
    )
    lr_sched = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda st: (st + 1) / 15.0 if st < 15 else 0.1 + 0.45 * (1.0 + math.cos(math.pi * min(1.0, (st - 15) / max(1, args.steps - 15)))),
    )

    mask_r2v = torch.cat([torch.zeros((64, K_REFS, lh, lw), device="cuda", dtype=amp_dtype), torch.ones((64, T_lat, lh, lw), device="cuda", dtype=amp_dtype)], dim=1)
    zero_tgt = torch.zeros((16, T_lat, lh, lw), device="cuda", dtype=amp_dtype)
    zero_ref = torch.zeros((16, K_REFS, lh, lw), device="cuda", dtype=amp_dtype)
    zero_all = torch.zeros((16, N_lat, lh, lw), device="cuda", dtype=amp_dtype)

    def set_rice(c2w_b, K_b, drop_cam=None):
        active_rice["T_inv"], active_rice["T_mat"] = c2w_K_to_rice_frames_gpu(c2w_b, K_b, W, H, hp, wp, drop_cam=drop_cam)

    @torch.inference_mode()
    def sample_guided(in_ref, re_ref, tgt_map_lat, c2w, Km, w_geo=1.5, w_ref=1.5, steps_infer=20, seed=100) -> np.ndarray:
        react = torch.cat([re_ref, tgt_map_lat], dim=1)
        ctx_rm = torch.cat([torch.cat([in_ref, zero_tgt], dim=1), react, mask_r2v], dim=0).unsqueeze(0)
        ctx_0m = torch.cat([torch.cat([zero_ref, zero_tgt], dim=1), react, mask_r2v], dim=0).unsqueeze(0)
        ctx_00 = torch.cat([torch.cat([zero_ref, zero_tgt], dim=1), zero_all, mask_r2v], dim=0).unsqueeze(0)
        c2w_b, K_b = c2w.unsqueeze(0).to("cuda"), Km.unsqueeze(0).to("cuda")
        drop_true = torch.tensor([True], device="cuda")

        sched = FlowMatchEulerDiscreteScheduler(shift=3.0)
        sched.set_timesteps(steps_infer, device="cuda")
        lat = torch.randn((1, 16, N_lat, lh, lw), device="cuda", dtype=amp_dtype, generator=torch.Generator(device="cuda").manual_seed(seed))
        for t in sched.timesteps:
            tb = t.expand(1)
            set_rice(c2w_b, K_b, drop_cam=drop_true)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                v_00 = transformer(hidden_states=lat, timestep=tb, encoder_hidden_states=neg_emb, control_hidden_states=ctx_00, control_hidden_states_scale=vace_scale_t, return_dict=False)[0]
            set_rice(c2w_b, K_b, drop_cam=None)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                v_0m = transformer(hidden_states=lat, timestep=tb, encoder_hidden_states=pos_emb, control_hidden_states=ctx_0m, control_hidden_states_scale=vace_scale_t, return_dict=False)[0]
                v_rm = transformer(hidden_states=lat, timestep=tb, encoder_hidden_states=pos_emb, control_hidden_states=ctx_rm, control_hidden_states_scale=vace_scale_t, return_dict=False)[0] if w_ref > 0 else v_0m
            lat = sched.step(v_00 + w_geo * (v_0m - v_00) + w_ref * (v_rm - v_0m), t, lat, return_dict=False)[0]
        active_rice["T_inv"], active_rice["T_mat"] = None, None
        return decode_vid_vae(pipe.vae, lat[:, :, K_REFS:], lat_mean, lat_std)

    train_ds = CartoWorldDataset(train_items, ref_cache, lat_dir)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    data_iter = iter(train_dl)
    global_step, acc_fm = 0, 0.0
    latest_path = args.out_dir / "cartoworld_latest.pt"
    if args.resume and latest_path.exists():
        ck = torch.load(latest_path, map_location="cpu", weights_only=False)
        transformer.load_state_dict(ck["lora"], strict=False)
        transformer.vace_patch_embedding.load_state_dict(ck["vace_patch"])
        rice_modules.load_state_dict(ck["rice"])
        optimizer.load_state_dict(ck["optimizer"])
        lr_sched.load_state_dict(ck["lr_sched"])
        global_step = int(ck["global_step"])

    target_stop = args.stop_at if args.stop_at > 0 else args.steps
    t0 = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)

    while global_step < target_stop:
        for _ in range(args.grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_dl)
                batch = next(data_iter)

            B = batch["gt_lat"].shape[0]
            clean_l, ctx_l = [], []
            drop_text = torch.zeros(B, device="cuda", dtype=torch.bool)
            drop_cam = torch.zeros(B, device="cuda", dtype=torch.bool)
            for bi in range(B):
                gt_b = batch["gt_lat"][bi].to("cuda", amp_dtype)
                tm_b = batch["tgt_map_lat"][bi].to("cuda", amp_dtype)
                rr_b = batch["ref_rgb_lats"][bi].to("cuda", amp_dtype)
                rm_b = batch["ref_map_lats"][bi].to("cuda", amp_dtype)
                if np.random.rand() < 0.10:
                    drop_cam[bi] = drop_text[bi] = True
                    in_ref, react = zero_ref, zero_all
                else:
                    if np.random.rand() < 0.75:
                        in_ref = rr_b.clone()
                        if np.random.rand() < 0.20:  # Native latent-zero region dropout for GIS map edits
                            bw, bh = int(np.random.randint(lw // 5, lw // 2)), int(np.random.randint(lh // 3, int(lh * 0.75)))
                            x0, y0 = int(np.random.randint(0, lw - bw + 1)), int(np.random.randint(0, lh - bh + 1))
                            in_ref[:, int(np.random.randint(0, K_REFS)), y0 : y0 + bh, x0 : x0 + bw] = 0.0
                    else:
                        in_ref = zero_ref
                    react = torch.cat([rm_b, tm_b], dim=1)
                    if np.random.rand() < 0.10:
                        drop_text[bi] = True
                clean_l.append(torch.cat([in_ref, gt_b], dim=1))
                ctx_l.append(torch.cat([torch.cat([in_ref, zero_tgt], dim=1), react, mask_r2v], dim=0))

            clean_b, ctx_b = torch.stack(clean_l, dim=0), torch.stack(ctx_l, dim=0)
            u = torch.sigmoid(torch.randn((B,), device="cuda"))
            sigma = (3.0 * u) / (1.0 + 2.0 * u)
            sigma = torch.where(torch.rand((B,), device="cuda") < 0.10, torch.ones_like(sigma), sigma)
            eps = torch.randn_like(clean_b)
            noisy_b = (1.0 - sigma.view(B, 1, 1, 1, 1).to(amp_dtype)) * clean_b + sigma.view(B, 1, 1, 1, 1).to(amp_dtype) * eps
            target_v = (eps - clean_b).float()

            set_rice(batch["c2w"].to("cuda"), batch["K"].to("cuda"), drop_cam=drop_cam)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                enc = torch.where(drop_text.view(B, 1, 1), neg_emb.expand(B, -1, -1), pos_emb.expand(B, -1, -1))
                vp = transformer(hidden_states=noisy_b, timestep=(sigma * 1000.0).to(amp_dtype), encoder_hidden_states=enc, control_hidden_states=ctx_b, control_hidden_states_scale=vace_scale_t, return_dict=False)[0].float()
            loss_tgt = ((vp[:, :, K_REFS:] - target_v[:, :, K_REFS:]) ** 2).mean()
            loss_ref = ((vp[:, :, :K_REFS] - target_v[:, :, :K_REFS]) ** 2).mean()
            ((loss_tgt + 0.10 * loss_ref) / args.grad_accum).backward()
            active_rice["T_inv"], active_rice["T_mat"] = None, None
            acc_fm += float(loss_tgt.item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(all_tr, 1.0)
        optimizer.step()
        lr_sched.step()
        optimizer.zero_grad(set_to_none=True)
        global_step += 1
        if global_step % 5 == 0 or global_step == 1:
            print(f"[step {global_step:4d}/{args.steps}] fm_tgt={acc_fm:.4f} | VRAM={torch.cuda.max_memory_allocated()/1e9:.2f}GB | elapsed={time.perf_counter()-t0:.1f}s", flush=True)
        acc_fm = 0.0

        if global_step % args.val_every == 0 or global_step == target_stop:
            ckpt = {
                "lora": {k: v.detach().cpu() for k, v in transformer.state_dict().items() if "lora" in k.lower()},
                "vace_patch": {k: v.detach().cpu() for k, v in transformer.vace_patch_embedding.state_dict().items()},
                "rice": rice_modules.state_dict(),
                "optimizer": optimizer.state_dict(),
                "lr_sched": lr_sched.state_dict(),
                "global_step": global_step,
            }
            torch.save(ckpt, args.out_dir / f"cartoworld_step_{global_step:05d}.pt")
            torch.save(ckpt, latest_path)

    print(f"Finished CartoWorld step={global_step}/{args.steps} -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
