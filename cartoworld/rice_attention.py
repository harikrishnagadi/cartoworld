"""Zero-Init SE(3) Ray-Frame Attention (ZeroRICE) adapter for frozen video diffusion transformers."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ZeroRICEProjection(nn.Module):
    """
    Lightweight zero-initialized geometric Q/K branch for SE(3)-invariant ray-frame attention.
    Computes q_i T_i^{-1} T_j k_j^T via 16 extra geometric channels per head (4 groups x 4 dims).
    Because `q_out` is initialized to exact zero, Step-0 forward behavior is 100% identical
    to the pretrained backbone (zero catastrophic forgetting).
    """

    def __init__(self, hidden_dim: int = 1536, num_heads: int = 12, rice_groups: int = 4, rank: int = 64):
        super().__init__()
        self.num_heads = num_heads
        self.rice_groups = rice_groups
        out_dim = num_heads * rice_groups * 4
        self.q_in = nn.Linear(hidden_dim, rank, bias=False)
        self.q_out = nn.Linear(rank, out_dim, bias=False)
        self.k_in = nn.Linear(hidden_dim, rank, bias=False)
        self.k_out = nn.Linear(rank, out_dim, bias=False)
        nn.init.zeros_(self.q_out.weight)

    def forward(
        self, x: torch.Tensor, T_inv: torch.Tensor, T_mat: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, _ = x.shape
        q = self.q_out(F.silu(self.q_in(x.float()))).view(B, L, self.num_heads, self.rice_groups, 4)
        k = self.k_out(F.silu(self.k_in(x.float()))).view(B, L, self.num_heads, self.rice_groups, 4)
        k = k * torch.rsqrt((k * k).mean(dim=-1, keepdim=True) + 1e-6)
        q_rot = torch.einsum("blhgm,blmn->blhgn", q, T_inv).reshape(B, L, self.num_heads, self.rice_groups * 4)
        k_rot = torch.einsum("blhgm,blnm->blhgn", k, T_mat).reshape(B, L, self.num_heads, self.rice_groups * 4)
        return q_rot.to(x.dtype), k_rot.to(x.dtype)


class ZeroRICEWanAttnProcessor:
    """
    Drop-in diffusers WanAttnProcessor injecting ZeroRICE into self-attention (`attn1`) while
    staying on native FlashSDPA (128 -> 144 head dim with zero-padded V, sliced back to 128).
    """

    def __init__(self, rice_proj: ZeroRICEProjection, active_rice_dict: Dict[str, Optional[torch.Tensor]]):
        self.rice_proj = rice_proj
        self.active_rice = active_rice_dict

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, rotary_emb=None):
        from diffusers.models.transformers.transformer_wan import _get_qkv_projections

        query, key, value = _get_qkv_projections(attn, hidden_states, encoder_hidden_states)
        query = attn.norm_q(query).unflatten(2, (attn.heads, -1))
        key = attn.norm_k(key).unflatten(2, (attn.heads, -1))
        value = value.unflatten(2, (attn.heads, -1))

        if rotary_emb is not None:
            freqs_cos, freqs_sin = rotary_emb

            def apply_rot(hs: torch.Tensor) -> torch.Tensor:
                x1, x2 = hs.unflatten(-1, (-1, 2)).unbind(-1)
                c, s = freqs_cos[..., 0::2], freqs_sin[..., 1::2]
                out = torch.empty_like(hs)
                out[..., 0::2] = x1 * c - x2 * s
                out[..., 1::2] = x1 * s + x2 * c
                return out.type_as(hs)

            query = apply_rot(query)
            key = apply_rot(key)

        if encoder_hidden_states is None and self.active_rice["T_inv"] is not None:
            q_r, k_r = self.rice_proj(hidden_states, self.active_rice["T_inv"], self.active_rice["T_mat"])
            query = torch.cat([query, q_r], dim=-1)
            key = torch.cat([key, k_r], dim=-1)
            value = F.pad(value, (0, q_r.shape[-1]))
            out = F.scaled_dot_product_attention(
                query.transpose(1, 2),
                key.transpose(1, 2),
                value.transpose(1, 2),
                attn_mask=attention_mask,
                scale=1.0 / math.sqrt(128.0),
            )[..., :128].transpose(1, 2).flatten(2, 3)
        else:
            out = F.scaled_dot_product_attention(
                query.transpose(1, 2),
                key.transpose(1, 2),
                value.transpose(1, 2),
                attn_mask=attention_mask,
            ).transpose(1, 2).flatten(2, 3)

        out = attn.to_out[0](out.type_as(hidden_states))
        out = attn.to_out[1](out)
        return out


def attach_zero_rice(
    transformer: nn.Module,
    active_rice: Dict[str, Optional[torch.Tensor]],
    main_stride: int = 5,
    hidden_dim: int = 1536,
    num_heads: int = 12,
    rice_groups: int = 4,
    rank: int = 64,
    device: str = "cuda",
) -> nn.ModuleDict:
    """Attach ZeroRICE adapters to all VACE conditioning blocks + evenly spaced main DiT blocks."""
    rice_modules = nn.ModuleDict()
    for bi, blk in enumerate(transformer.vace_blocks):
        proj = ZeroRICEProjection(hidden_dim, num_heads, rice_groups, rank).to(device)
        rice_modules[f"vace_{bi}"] = proj
        blk.attn1.set_processor(ZeroRICEWanAttnProcessor(proj, active_rice))
    for bi, blk in enumerate(transformer.blocks):
        if bi % main_stride == 0:
            proj = ZeroRICEProjection(hidden_dim, num_heads, rice_groups, rank).to(device)
            rice_modules[f"main_{bi}"] = proj
            blk.attn1.set_processor(ZeroRICEWanAttnProcessor(proj, active_rice))
    return rice_modules
