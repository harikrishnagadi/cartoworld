#!/usr/bin/env python3
"""
eval_opt_a_sweep.py
===================
Fast inference-only sweep on `opt_a_ctrlnet_step_00150.pt` testing Dual-CFG std-rescaling
(`--cfg-rescale 0.65`) and `s_map` in {1.0, 1.5, 2.5} using cached latents ONLY
(zero Boreas downloads, zero WanVAE re-encoding!).
"""
from __future__ import annotations

import argparse
import gc
import importlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

if "/content/swm" not in sys.path:
    sys.path.insert(0, "/content/swm")
if "/content" not in sys.path:
    sys.path.insert(0, "/content")

from train_v3_ab import (
    T_MAIN,
    DistributedControlNetSWM,
    build_swm_model,
    dual_cfg_combine,
    move_module,
)


def main():
    from cosmos_oss.init import init_environment
    from cosmos_predict2._src.predict2.conditioner import DataType

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--cache-dir", type=str, default="/content/cartoswm_v2_cache")
    ap.add_argument("--out-dir", type=str, default="/content/opt_a_sweep")
    ap.add_argument("--s-text", type=float, default=7.0)
    ap.add_argument("--s-maps", type=str, default="1.0,1.5,2.5")
    ap.add_argument("--cfg-rescale", type=float, default=0.65)
    ap.add_argument("--cf-s-map", type=float, default=1.5)
    ap.add_argument("--num-steps-infer", type=int, default=35)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    init_environment()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    t0 = time.perf_counter()

    cache_dir = Path(args.cache_dir)
    proxy_lat_dir = cache_dir / "proxy_25d_lat"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    s_maps = [float(x) for x in args.s_maps.split(",") if x.strip()]

    model = build_swm_model(sac_mode="mm_only" if torch.cuda.get_device_properties(0).total_memory >= 60e9 else "block_wise")
    if hasattr(model, "net_ema") and model.net_ema is not None:
        model.net_ema = None
    if getattr(model, "text_encoder", None) is not None:
        model.text_encoder = None
    move_module(model.tokenizer.model, "cpu")
    gc.collect()
    torch.cuda.empty_cache()

    model.net.to(dtype=torch.bfloat16)
    model.net.requires_grad_(False)
    model.net.eval()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ctrl_idx = list(ck.get("ctrl_blocks", [0, 7, 14, 21]))
    ctrl_net = DistributedControlNetSWM(model.net.blocks, ctrl_blocks_idx=ctrl_idx, latent_ch=16, hidden_dim=2048).cuda()
    ctrl_net.load_state_dict(ck["ctrl_net"])
    ctrl_net.ctrl_blocks.to(dtype=torch.bfloat16)
    ctrl_net.proxy_patchify.float()
    ctrl_net.proxy_norm.float()
    ctrl_net.zero_projs.float()
    ctrl_net.eval()
    print(f"[SWEEP] Loaded {args.ckpt} (step={ck.get('step')}) | blocks={ctrl_idx} | s_maps={s_maps} | cfg_rescale={args.cfg_rescale}", flush=True)

    active = {"enabled": False, "spatial_gate": None, "proxy_tok": None, "h_ctrl": None, "pending_res": {}}
    _x_keys = ("x_B_T_H_W_D", "x", "hidden_states", "x_B_L_D")

    def _make_pre(bi: int):
        k = ctrl_net.block_to_k[bi]
        def pre(mod, b_args, b_kwargs):
            if not active["enabled"] or active["proxy_tok"] is None or bi in active["pending_res"]:
                return
            if len(b_args) > 0:
                x_in, ra, rk, xk = b_args[0], b_args[1:], b_kwargs, None
            else:
                xk = next((kk for kk in _x_keys if kk in b_kwargs), None)
                if xk is None:
                    xk = next(kk for kk, vv in b_kwargs.items() if torch.is_tensor(vv) and vv.dim() == 5)
                x_in, ra, rk = b_kwargs[xk], (), b_kwargs
            h_out, res = ctrl_net.run_stage(k, x_in, active["h_ctrl"], active["proxy_tok"], ra, rk, x_key=xk)
            active["h_ctrl"] = h_out
            active["pending_res"][bi] = res
        return pre

    def _make_post(bi: int):
        def post(mod, b_args, out):
            if not active["enabled"] or bi not in active["pending_res"]:
                return out
            res = active["pending_res"][bi]
            sg = active["spatial_gate"].to(out.dtype)
            return torch.cat([out[:, :T_MAIN] + res.to(out.dtype) * sg, out[:, T_MAIN:]], dim=1)
        return post

    for bi in ctrl_idx:
        model.net.blocks[bi].register_forward_pre_hook(_make_pre(bi), with_kwargs=True)
        model.net.blocks[bi].register_forward_hook(_make_post(bi))

    prompts_emb = torch.load(cache_dir / "prompts.pt", map_location="cpu", weights_only=False)
    cond_mask_i0 = torch.zeros((1, 1, 20, 88, 160), device="cuda", dtype=torch.bfloat16)
    cond_mask_i0[:, :, 0] = 1.0
    inv_cond_patch = torch.ones((1, 20, 44, 80, 1), device="cuda", dtype=torch.float32)
    inv_cond_patch[:, 0] = 0.0
    pad_mask_1 = torch.zeros((1, 1, 704, 1280), device="cuda", dtype=torch.bfloat16)
    fps_1 = torch.tensor([10.0], device="cuda", dtype=torch.float32)
    ref_mask_0 = torch.zeros((1, 5), device="cuda", dtype=torch.float32)
    ref_t_0 = torch.tensor([[3, 7, 11, 15, 19]], device="cuda", dtype=torch.long)
    la_t_0 = torch.tensor([[24]], device="cuda", dtype=torch.long)
    la_mask_0 = torch.zeros((1, 1), device="cuda", dtype=torch.float32)
    cam_mask_1 = torch.tensor([1.0], device="cuda", dtype=torch.float32)

    def build_kw(d: dict, text_emb: torch.Tensor) -> dict:
        zl = torch.zeros_like(d["i0_lat"].unsqueeze(0).to("cuda", torch.bfloat16))
        ext, K = d["main_ext"].unsqueeze(0).cuda(), d["main_K"].unsqueeze(0).cuda()
        return {
            "crossattn_emb": text_emb.unsqueeze(0).to("cuda", torch.bfloat16),
            "condition_video_input_mask_B_C_T_H_W": cond_mask_i0,
            "conditional_latents_B_C_T_H_W": d["warp_lat"].unsqueeze(0).to("cuda", torch.bfloat16),
            "warp_mask_B_1_T_H_W": d["warp_mask"].unsqueeze(0).to("cuda", torch.bfloat16),
            "ref_latents_B_N_C_T_H_W": zl.unsqueeze(1).expand(-1, 5, -1, -1, -1, -1).contiguous(),
            "ref_mask_B_N": ref_mask_0, "ref_time_indices_B_N": ref_t_0,
            "la_latents_B_N_C_T_H_W": zl.unsqueeze(1), "la_time_indices_B_N": la_t_0, "la_mask_B_N": la_mask_0,
            "main_extrinsics_B_T_3_4": ext, "main_intrinsics_B_T_3_3": K,
            "ref_extrinsics_B_N_3_4": ext[:, :1].expand(-1, 5, -1, -1),
            "ref_intrinsics_B_N_3_3": K[:, :1].expand(-1, 5, -1, -1),
            "la_extrinsics_B_N_3_4": ext[:, :1], "la_intrinsics_B_N_3_3": K[:, :1],
            "cam_mask_B": cam_mask_1, "fps": fps_1, "padding_mask": pad_mask_1, "data_type": DataType.VIDEO,
        }

    def clear_act():
        active["enabled"] = False
        active["spatial_gate"] = None
        active["proxy_tok"] = None
        active["h_ctrl"] = None
        active["pending_res"].clear()

    @torch.inference_mode()
    def sample_one(cid: str, tag: str, proxy_name: str, s_map: float, out_mp4: Path):
        if out_mp4.exists() and out_mp4.stat().st_size > 100000:
            print(f"  [SKIP] {out_mp4.name} exists", flush=True)
            return
        ts = time.perf_counter()
        d = torch.load(cache_dir / f"{cid}.pt", map_location="cpu", weights_only=False)
        gt_lat = d["gt_lat"].unsqueeze(0).to("cuda", torch.float32)
        wm = d["warp_mask"].unsqueeze(0).cuda().float()
        m_patch = torch.nn.functional.avg_pool2d(wm[0, 0], kernel_size=2, stride=2).unsqueeze(0).unsqueeze(-1)
        sg = (1.0 - m_patch.clamp(0.0, 1.0)) * inv_cond_patch

        plat = torch.load(proxy_lat_dir / f"{proxy_name}.pt", map_location="cpu", weights_only=False)
        p_tok = ctrl_net.encode_proxy_lat(plat.unsqueeze(0).cuda())
        kw_pos = build_kw(d, prompts_emb[tag])
        kw_neg = build_kw(d, prompts_emb["_neg"])

        sched = model.sample_scheduler
        sched.set_timesteps(args.num_steps_infer, device="cuda", shift=5.0, use_kerras_sigma=False)
        lat = torch.randn((1, 16, 20, 88, 160), device="cuda", dtype=torch.float32,
                          generator=torch.Generator(device="cuda").manual_seed(args.seed))
        lat[:, :, :1] = gt_lat[:, :, :1]

        for t_step in sched.timesteps:
            t_bt = t_step.view(1, 1).to(device="cuda", dtype=torch.float32)
            lat[:, :, :1] = gt_lat[:, :, :1]
            clear_act()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_uncond = model.net(x_B_C_T_H_W=lat.to(torch.bfloat16), timesteps_B_T=t_bt, **kw_neg).float()
                v_text = model.net(x_B_C_T_H_W=lat.to(torch.bfloat16), timesteps_B_T=t_bt, **kw_pos).float()
            active["enabled"] = True
            active["spatial_gate"] = sg
            active["proxy_tok"] = p_tok
            active["h_ctrl"] = None
            active["pending_res"].clear()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_both = model.net(x_B_C_T_H_W=lat.to(torch.bfloat16), timesteps_B_T=t_bt, **kw_pos).float()
            v_cfg = dual_cfg_combine(v_uncond, v_text, v_both, s_text=args.s_text, s_map=s_map, cfg_rescale=args.cfg_rescale)
            lat = sched.step(v_cfg, t_step, lat, return_dict=False)[0]
            lat[:, :, :1] = gt_lat[:, :, :1]

        clear_act()
        move_module(model.net, "cpu")
        gc.collect(); torch.cuda.empty_cache()
        move_module(model.tokenizer.model, "cuda")
        vid = model.decode(lat.to(torch.bfloat16))
        move_module(model.tokenizer.model, "cpu")
        gc.collect(); torch.cuda.empty_cache()
        move_module(model.net, "cuda")

        u8 = ((vid[0].float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()
        wr = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 10, (u8.shape[2], u8.shape[1]))
        for fr in u8:
            wr.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        wr.release()
        print(f"  [DONE] {out_mp4.name} in {time.perf_counter()-ts:.1f}s", flush=True)

    clips = [("summer_sun_06190_77f", "summer_sun"), ("spring_sun_05230_77f", "spring_sun")]
    for sm in s_maps:
        tag_s = f"s{str(sm).replace('.', 'p')}_r{str(args.cfg_rescale).replace('.', 'p')}"
        for cid, ptag in clips:
            sample_one(cid, ptag, cid, sm, out_dir / f"opt_a_{tag_s}_{cid}.mp4")

    # 3-way Counterfactual Swap at best balanced s_map (default 1.5)
    tag_cf = f"s{str(args.cf_s_map).replace('.', 'p')}_r{str(args.cfg_rescale).replace('.', 'p')}"
    for v in ("real", "canyon", "park"):
        sample_one("summer_sun_06190_77f", "summer_sun", f"cf_{v}", args.cf_s_map, out_dir / f"opt_a_{tag_cf}_CF_{v}.mp4")

    print(f"SWEEP_ALL_DONE in {(time.perf_counter()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
