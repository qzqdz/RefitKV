"""Architecture-general backbone introspection and spherical/rotary KV geometry for EvoKV."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def exact_rope_wrap_fp32(k_pre: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Applies forward RoPE (Standard, YaRN, or Partial/Dual-theta) in FP32."""
    kf = k_pre.float()
    cf, sf = cos.float(), sin.float()
    return (kf * cf + _rotate_half(kf) * sf).to(k_pre.dtype)


def exact_rope_unwrap_fp32(k_rot: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Applies exact inverse RoPE dividing by (cos^2 + sin^2) to handle YaRN mscale != 1.0."""
    kf = k_rot.float()
    cf, sf = cos.float(), sin.float()
    denom = torch.clamp(cf * cf + sf * sf, min=1e-8)
    return ((kf * cf - _rotate_half(kf) * sf) / denom).to(k_rot.dtype)


def compute_regularized_knorm_inv(k_norm_weight: Optional[torch.Tensor], head_dim: int, device: torch.device) -> torch.Tensor:
    """Computes Tikhonov-stabilized inverse RMS weight 1 / sqrt(w^2 + (0.15 * rms(w))^2) so bfloat16 RoPE
    rounding noise on tiny k_norm channels (e.g. |w_j| = 0.013 vs max 44.0 in Qwen3) is never amplified.
    """
    if k_norm_weight is None:
        return torch.ones(head_dim, device=device, dtype=torch.float32)
    w = k_norm_weight.to(device=device, dtype=torch.float32)
    w_rms = torch.sqrt(w.pow(2).mean() + 1e-8)
    tau_sq = (0.15 * w_rms).pow(2) + 1e-8
    return torch.rsqrt(w.pow(2) + tau_sq)


def spherical_knorm_vnorm_project(
    k_pre: torch.Tensor,
    v: torch.Tensor,
    has_k_norm: bool,
    k_norm_weight: Optional[torch.Tensor],
    has_v_norm: bool,
    eps: float = 1e-6,
    k_base: Optional[torch.Tensor] = None,
    v_base: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Projects pre-RoPE K and V onto their target per-head RMSNorm manifolds (Qwen3, Gemma-4).
    When `k_base` / `v_base` are supplied, uses Ratio-Stabilized Spherical Reprojection so zero-patch
    updates preserve exact identity under bfloat16 RoPE channel mixing while clamping radial excursions.
    """
    k_out = k_pre
    if has_k_norm:
        dt = k_pre.dtype
        kf = k_pre.float()
        if k_base is not None:
            kb = k_base.float()
            inv_w = compute_regularized_knorm_inv(k_norm_weight, kf.shape[-1], kf.device).view(1, 1, 1, -1)
            msq0 = (kb * inv_w).pow(2).mean(dim=-1, keepdim=True)
            msq1 = (kf * inv_w).pow(2).mean(dim=-1, keepdim=True)
            scale_k = torch.sqrt((msq0 + eps) / (msq1 + eps))
            k_out = (kf * scale_k).to(dt)
        elif k_norm_weight is not None:
            w = k_norm_weight.float().view(1, 1, 1, -1)
            inv_w = compute_regularized_knorm_inv(k_norm_weight, kf.shape[-1], kf.device).view(1, 1, 1, -1)
            u = kf * inv_w
            rrms = torch.rsqrt(u.pow(2).mean(dim=-1, keepdim=True) + eps)
            k_out = (u * rrms * w).to(dt)
        else:
            rrms = torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + eps)
            k_out = (kf * rrms).to(dt)

    v_out = v
    if has_v_norm:
        dt = v.dtype
        vf = v.float()
        if v_base is not None:
            vb = v_base.float()
            msq0_v = vb.pow(2).mean(dim=-1, keepdim=True)
            msq1_v = vf.pow(2).mean(dim=-1, keepdim=True)
            v_out = (vf * torch.sqrt((msq0_v + eps) / (msq1_v + eps))).to(dt)
        else:
            rrms_v = torch.rsqrt(vf.pow(2).mean(dim=-1, keepdim=True) + eps)
            v_out = (vf * rrms_v).to(dt)
    return k_out, v_out


def compute_layer_rope_fp32(
    rotary_emb: nn.Module,
    seq_len: int,
    head_dim: int,
    device: torch.device,
    layer_type: Optional[str] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Queries a HuggingFace rotary_emb module for [1, 1, T, D_h] FP32 (cos, sin) tables."""
    dummy = torch.zeros((1, 1, seq_len, head_dim), device=device, dtype=torch.float32)
    pos = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
    try:
        if layer_type is not None:
            cos, sin = rotary_emb(dummy, pos, layer_type=layer_type)
        else:
            cos, sin = rotary_emb(dummy, pos)
    except TypeError:
        cos, sin = rotary_emb(dummy, pos)
    if cos.dim() == 3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    return cos.float(), sin.float()


@dataclass
class KVProducerSpec:
    cache_idx: int
    decoder_idx: int
    n_q_heads: int
    n_kv_heads: int
    head_dim: int
    d_model: int
    layer_type: Optional[str]
    has_k_norm: bool
    k_norm_weight: Optional[torch.Tensor]
    has_v_norm: bool
    consumer_decoder_indices: List[int]

    @property
    def d_kv(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def d_joint(self) -> int:
        return 2 * self.d_kv


@dataclass
class BackboneKVSpec:
    text_model: nn.Module
    lm_head: nn.Module
    rotary_emb: nn.Module
    decoder_layers: nn.ModuleList
    kv_Specs: List[KVProducerSpec]


def unwrap_text_backbone(model: nn.Module) -> Tuple[nn.Module, nn.Module]:
    """Extracts (text_model, lm_head) across Qwen3, Ministral-3 VLM, and Gemma-4 VLM."""
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        tm = model.model.language_model
        lh = getattr(model, "lm_head", getattr(model.model, "lm_head", None))
        return tm, lh
    if hasattr(model, "language_model"):
        lh = getattr(model.language_model, "lm_head", getattr(model, "lm_head", None))
        tm = getattr(model.language_model, "model", model.language_model)
        return tm, lh
    return model.model, model.lm_head


def introspect_backbone(model: nn.Module) -> BackboneKVSpec:
    """Introspects KV-producing and KV-shared decoder blocks across modern LLM/VLM families."""
    tm, lh = unwrap_text_backbone(model)
    layers: nn.ModuleList = tm.layers
    rotary_emb: nn.Module = tm.rotary_emb
    cfg = tm.config

    layer_types = getattr(cfg, "layer_types", None)
    num_kv_shared = int(getattr(cfg, "num_kv_shared_layers", 0) or 0)
    total_layers = len(layers)
    first_shared = total_layers - num_kv_shared if num_kv_shared > 0 else total_layers

    kv_specs: List[KVProducerSpec] = []
    type_to_last_cache: Dict[str, int] = {}

    for l_idx, block in enumerate(layers):
        attn = block.self_attn
        ltype = layer_types[l_idx] if layer_types is not None and l_idx < len(layer_types) else getattr(attn, "layer_type", None)
        is_kv_shared = bool(getattr(attn, "is_kv_shared_layer", l_idx >= first_shared))

        if not is_kv_shared and hasattr(attn, "k_proj") and hasattr(attn, "v_proj"):
            k_out, d_model = attn.k_proj.weight.shape
            q_out = attn.q_proj.weight.shape[0]
            h_dim = int(getattr(attn, "head_dim", getattr(cfg, "head_dim", 128)))
            n_kv = k_out // h_dim
            n_q = q_out // h_dim

            has_kn = hasattr(attn, "k_norm") and attn.k_norm is not None
            kn_w = None
            if has_kn and hasattr(attn.k_norm, "weight") and attn.k_norm.weight is not None:
                kn_w = attn.k_norm.weight.detach().float().clone()

            has_vn = hasattr(attn, "v_norm") and attn.v_norm is not None
            c_idx = len(kv_specs)
            kv_specs.append(
                KVProducerSpec(
                    cache_idx=c_idx,
                    decoder_idx=l_idx,
                    n_q_heads=n_q,
                    n_kv_heads=n_kv,
                    head_dim=h_dim,
                    d_model=d_model,
                    layer_type=ltype,
                    has_k_norm=has_kn,
                    k_norm_weight=kn_w,
                    has_v_norm=has_vn,
                    consumer_decoder_indices=[l_idx],
                )
            )
            if ltype is not None:
                type_to_last_cache[ltype] = c_idx
        else:
            src_cache = getattr(attn, "kv_shared_layer_index", None)
            if src_cache is not None and int(src_cache) < len(kv_specs):
                kv_specs[int(src_cache)].consumer_decoder_indices.append(l_idx)
            elif ltype is not None and ltype in type_to_last_cache:
                kv_specs[type_to_last_cache[ltype]].consumer_decoder_indices.append(l_idx)
            elif kv_specs:
                kv_specs[-1].consumer_decoder_indices.append(l_idx)

    return BackboneKVSpec(
        text_model=tm,
        lm_head=lh,
        rotary_emb=rotary_emb,
        decoder_layers=layers,
        kv_Specs=kv_specs,
    )
