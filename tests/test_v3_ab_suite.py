#!/usr/bin/env python3
"""
Repo-relative 3-stage verification suite for CartoSWM V3 Option A vs Option B.
Run via:
  uv run --with torch --with numpy --with opencv-python-headless --with pillow tests/test_v3_ab_suite.py
"""
import py_compile
import sys
from pathlib import Path
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parent.parent
PKG_DIR = REPO / "cartoworld" / "cartoswm"
SCR_DIR = REPO / "scripts" / "cartoswm"
sys.path.insert(0, str(PKG_DIR))
sys.path.insert(0, str(SCR_DIR))

print("=== [Stage 1] py_compile syntax checks ===")
for p in (
    PKG_DIR / "render_osm_clean_v2.py",
    PKG_DIR / "render_proxy_25d.py",
    SCR_DIR / "prepare_v3_proxies.py",
    SCR_DIR / "extract_cf_dinov3.py",
    SCR_DIR / "train_v3_ab.py",
):
    py_compile.compile(str(p), doraise=True)
    print(f"  PASS py_compile: {p.relative_to(REPO)}")

print("\n=== [Stage 2] Static grounding & resume invariants ===")
src = (SCR_DIR / "train_v3_ab.py").read_text()
assert "la_mask_0 = torch.zeros" in src, "la_mask must be 0!"
assert "sigma_gate" not in src, "v3 must NOT have low-sigma shutoff!"
assert "dual_cfg_combine(" in src, "v3 must use true Dual-CFG!"
assert '"opt": opt.state_dict()' in src and '"lr_sched": lr_sched.state_dict()' in src
assert "p_drop_i0" in src and "p-drop-map" in src
print("  PASS all static grounding invariants!")

print("\n=== [Stage 3] Real PyTorch CPU forward/backward tests (Option A & Option B) ===")
import train_v3_ab as v3

v_u, v_t, v_b = torch.randn(1, 4, 2, 2, 2), torch.randn(1, 4, 2, 2, 2), torch.randn(1, 4, 2, 2, 2)
c0 = v3.dual_cfg_combine(v_u, v_t, v_b, s_text=7.0, s_map=0.0, cfg_rescale=0.0)
assert torch.allclose(c0, v_u + 7.0 * (v_t - v_u), atol=1e-6)
c2 = v3.dual_cfg_combine(v_u, v_t, v_b, s_text=7.0, s_map=2.5, cfg_rescale=0.0)
assert torch.allclose(c2 - c0, 2.5 * (v_b - v_t), atol=1e-6)
c_res = v3.dual_cfg_combine(v_u, v_t, v_b, s_text=7.0, s_map=2.5, cfg_rescale=1.0)
assert torch.allclose(c_res.std(), v_b.std(), rtol=1e-4, atol=1e-5)
c_half = v3.dual_cfg_combine(v_u, v_t, v_b, s_text=7.0, s_map=2.5, cfg_rescale=0.65)
assert c_half.std() < c2.std(), "cfg_rescale=0.65 must damp CFG variance blowup!"
print("  PASS Dual-CFG math exact (including cfg_rescale=0.65 variance damping)")

D, H_M, W_M, T_TOT = 64, 44, 8, 26

class MockSWMBlock(nn.Module):
    def __init__(self, d=D):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.proj = nn.Linear(d, d)
        self.ada = nn.Linear(d, d)

    def forward(self, x, emb, crossattn_emb=None):
        h = self.proj(self.norm(x)) + self.ada(emb).unsqueeze(2).unsqueeze(3)
        if crossattn_emb is not None:
            h = h + 0.05 * crossattn_emb.mean(dim=1, keepdim=True).unsqueeze(2).unsqueeze(3)
        return x + 0.1 * h

class MockSWMNet(nn.Module):
    def __init__(self, n_blocks=28, d=D):
        super().__init__()
        self.blocks = nn.ModuleList([MockSWMBlock(d) for _ in range(n_blocks)])

    def forward(self, x, emb, crossattn_emb=None):
        h = x
        for blk in self.blocks:
            h = blk(h, emb, crossattn_emb=crossattn_emb)
        return h

ctrl_idx = [0, 7, 14, 21]
x_in = torch.randn(1, T_TOT, H_M, W_M, D)
emb = torch.randn(1, T_TOT, D)
ctx = torch.randn(1, 12, D)

# Option A
net_a = MockSWMNet()
net_a.requires_grad_(False)
with torch.no_grad():
    base_out_a = net_a(x_in, emb, crossattn_emb=ctx)
ctrl_a = v3.DistributedControlNetSWM(net_a.blocks, ctrl_blocks_idx=ctrl_idx, latent_ch=16, hidden_dim=D)
proxy_lat = torch.randn(1, 16, 20, H_M * 2, W_M * 2)
sg_a = torch.ones(1, 20, H_M, W_M, 1)
st_a = {"enabled": True, "proxy_tok": None, "h_ctrl": None, "pending_res": {}}
for bi in ctrl_idx:
    k = ctrl_a.block_to_k[bi]
    def _pre(mod, b_args, b_kwargs, _k=k, _bi=bi):
        h_out, res = ctrl_a.run_stage(_k, b_args[0], st_a["h_ctrl"], st_a["proxy_tok"], b_args[1:], b_kwargs)
        st_a["h_ctrl"] = h_out
        st_a["pending_res"][_bi] = res
    def _post(mod, b_args, out, _bi=bi):
        res = st_a["pending_res"].pop(_bi)
        return torch.cat([out[:, :20] + res * sg_a, out[:, 20:]], dim=1)
    net_a.blocks[bi].register_forward_pre_hook(_pre, with_kwargs=True)
    net_a.blocks[bi].register_forward_hook(_post)

st_a["proxy_tok"] = ctrl_a.encode_proxy_lat(proxy_lat)
with torch.no_grad():
    assert float((net_a(x_in, emb, crossattn_emb=ctx) - base_out_a).abs().max().item()) == 0.0
with torch.no_grad():
    for zp in ctrl_a.zero_projs:
        zp.weight.normal_(0.0, 1e-3)
st_a["proxy_tok"] = ctrl_a.encode_proxy_lat(proxy_lat)
st_a["h_ctrl"] = None
(net_a(x_in, emb, crossattn_emb=ctx)[:, :20] ** 2).mean().backward()
assert all(p.grad is not None and p.grad.abs().max().item() > 0 for p in ctrl_a.parameters())
assert all(p.grad is None for p in net_a.parameters())
print("  PASS Option A zero-init + full gradient flow!")

# Option B
net_b = MockSWMNet()
net_b.requires_grad_(False)
with torch.no_grad():
    base_out_b = net_b(x_in, emb, crossattn_emb=ctx)
cg_b = v3.DistributedCartoGate(ctrl_blocks_idx=ctrl_idx, c_dim=32, hidden_dim=D)
bev_b = v3.DistributedBEVRayAttn(ctrl_blocks_idx=ctrl_idx, dino_dim=64, fine_dim=16, attn_dim=32, num_heads=4, hidden_dim=D)
geom_u8 = torch.randint(0, 256, (1, 6, 77, H_M * 4, W_M * 4), dtype=torch.uint8)
bev_dino = torch.randn(1, 64, 16, 16)
bev_rgb = torch.randint(0, 256, (1, 3, 64, 64), dtype=torch.uint8)
ray_grid = torch.rand(1, 20, W_M, 24, 2) * 1.6 - 0.8
sg_b = torch.ones(1, 20, H_M, W_M, 1)
st_b = {"carto_tok": None, "bev_kv": None, "pe_h": None, "gbi": None}
for bi in ctrl_idx:
    def _post_b(mod, b_args, out, _bi=bi):
        mh = out[:, :20]
        mh = mh + cg_b.block_residual(_bi, st_b["carto_tok"], sg_b)
        mh = mh + bev_b.block_residual(_bi, mh, st_b["bev_kv"], st_b["pe_h"], st_b["gbi"], sg_b)
        return torch.cat([mh, out[:, 20:]], dim=1)
    net_b.blocks[bi].register_forward_hook(_post_b)

st_b["carto_tok"] = cg_b.encode_geom(geom_u8)
st_b["bev_kv"], st_b["pe_h"], st_b["gbi"] = bev_b.encode_bev_rays(bev_dino, bev_rgb, ray_grid)
with torch.no_grad():
    assert float((net_b(x_in, emb, crossattn_emb=ctx) - base_out_b).abs().max().item()) == 0.0
with torch.no_grad():
    for m in cg_b.main_projs:
        m.weight.normal_(0.0, 1e-3)
    for blk in bev_b.attn_blocks:
        blk.out_proj.weight.normal_(0.0, 1e-3)
st_b["carto_tok"] = cg_b.encode_geom(geom_u8)
st_b["bev_kv"], st_b["pe_h"], st_b["gbi"] = bev_b.encode_bev_rays(bev_dino, bev_rgb, ray_grid)
(net_b(x_in, emb, crossattn_emb=ctx)[:, :20] ** 2).mean().backward()
assert all(p.grad is not None and p.grad.abs().max().item() > 0 for p in list(cg_b.parameters()) + list(bev_b.parameters()))
assert all(p.grad is None for p in net_b.parameters())
print("  PASS Option B zero-init + full gradient flow!")
print("\nALL REPO V3 A/B UNIT TESTS PASSED 100%!")
