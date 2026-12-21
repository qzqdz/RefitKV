"""Frontier Multi-Architecture & Multi-GPU Scale-Up Engine for EvoKV (26B-32B & DeepSeek-V4 MoE).

Extends EvoKV without modifying baseline 1.7B-14B modules to support:
  1. Qwen3.8-27B (`Qwen3_5ForCausalLM`): 64-layer 3:1 Hybrid Gated-DeltaNet (`LinearAttentionLayer`)
     + Gated Full Attention (`q_proj` -> `[query | gate]`), leading partial RoPE (`rot_dim=64 / 256`).
  2. Gemma-4-26B-A4B-it (`Gemma4ForConditionalGeneration`): 30-layer 128-expert Sparse MoE with
     heterogeneous per-layer `head_dim` (256 sliding + 512 global Shared `K == V` where `v_proj=None`),
     proportional partial RoPE, `k_norm` + unit `v_norm`, and `sliding_window=1024`.
  3. Qwen3-32B (`Qwen3ForCausalLM`): 64-layer Dense 8:1 GQA (`64Q / 8KV`, `d_model=5120`) across 1-2 GPUs.
  4. DeepSeek-V4-Flash-0731 (`DeepseekV4ForCausalLM`): 43-layer 256-expert FP8/NVFP4 MoE with
     Manifold-Constrained Hyper-Connections (`mHC`), Shared-KV MQA (`K == V`, `head_dim=512`),
     trailing interleaved YaRN RoPE (`qk_rope_head_dim=64`), and CSA/HCA compressed KV caches across 4 GPUs.
"""

from __future__ import annotations

import copy
import glob
import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from .backbone_introspect import compute_regularized_knorm_inv, spherical_knorm_vnorm_project
from .evokv_core import NullspaceShieldedLinear, _safe_cpu_svd
from .kv_evolution import BlockActivityMask


def _use_cpu_linalg(dev: torch.device) -> bool:
    return dev.type != "cuda" or torch.cuda.get_device_capability(dev)[0] >= 12


def _safe_cholesky_solve(gram: torch.Tensor, rhs: torch.Tensor, reg: float) -> torch.Tensor:
    d = gram.shape[0]
    if _use_cpu_linalg(gram.device):
        g_cpu = gram.float().cpu()
        r_cpu = rhs.float().cpu()
        chol = torch.linalg.cholesky(g_cpu + reg * torch.eye(d, dtype=torch.float32))
        return torch.cholesky_solve(r_cpu, chol).to(gram.device)
    chol = torch.linalg.cholesky(gram + reg * torch.eye(d, device=gram.device, dtype=gram.dtype))
    return torch.cholesky_solve(rhs, chol)


def _safe_qr_reduced(mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if _use_cpu_linalg(mat.device):
        q_c, r_c = torch.linalg.qr(mat.float().cpu(), mode="reduced")
        return q_c.to(mat.device), r_c.to(mat.device)
    return torch.linalg.qr(mat, mode="reduced")


def _safe_fast_svd(mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Runs fast cuSOLVER SVD on SM90 (H100) and falls back to CPU `_safe_cpu_svd` on SM120 (GB10)."""
    if _use_cpu_linalg(mat.device):
        return _safe_cpu_svd(mat)
    clean = torch.nan_to_num(mat.detach().float(), nan=0.0, posinf=1e4, neginf=-1e4)
    u, s, vh = torch.linalg.svd(clean, full_matrices=False)
    return u.cpu(), s.cpu(), vh.cpu()


# ===========================================================================
# 1. Generalized Partial & Interleaved RoPE Geometry (FP32 Exact)
# ===========================================================================


def _rotate_half_split(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def _rotate_interleaved(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def frontier_rope_wrap_fp32(
    k_pre: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rot_mode: str = "leading_half",
) -> torch.Tensor:
    """Applies forward RoPE (`leading_half` or `trailing_interleaved`) with `rot_dim <= head_dim` in FP32."""
    rot_dim = int(cos.shape[-1])
    if rot_dim == 0:
        return k_pre
    cf, sf = cos.float(), sin.float()
    if rot_mode == "trailing_interleaved":
        nope = k_pre[..., :-rot_dim] if rot_dim < k_pre.shape[-1] else k_pre[..., :0]
        rope = k_pre[..., -rot_dim:].float()
        rot = (rope * cf + _rotate_interleaved(rope) * sf).to(k_pre.dtype)
        return torch.cat([nope, rot], dim=-1) if nope.shape[-1] > 0 else rot

    rope = k_pre[..., :rot_dim].float()
    pas = k_pre[..., rot_dim:]
    rot = (rope * cf + _rotate_half_split(rope) * sf).to(k_pre.dtype)
    return torch.cat([rot, pas], dim=-1) if pas.shape[-1] > 0 else rot


def frontier_rope_unwrap_fp32(
    k_rot: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rot_mode: str = "leading_half",
) -> torch.Tensor:
    """Applies exact inverse RoPE dividing by `cos^2 + sin^2` (handles YaRN mscale != 1.0)."""
    rot_dim = int(cos.shape[-1])
    if rot_dim == 0:
        return k_rot
    cf, sf = cos.float(), sin.float()
    denom = torch.clamp(cf * cf + sf * sf, min=1e-8)
    if rot_mode == "trailing_interleaved":
        nope = k_rot[..., :-rot_dim] if rot_dim < k_rot.shape[-1] else k_rot[..., :0]
        rope = k_rot[..., -rot_dim:].float()
        unr = ((rope * cf - _rotate_interleaved(rope) * sf) / denom).to(k_rot.dtype)
        return torch.cat([nope, unr], dim=-1) if nope.shape[-1] > 0 else unr

    rope = k_rot[..., :rot_dim].float()
    pas = k_rot[..., rot_dim:]
    unr = ((rope * cf - _rotate_half_split(rope) * sf) / denom).to(k_rot.dtype)
    return torch.cat([unr, pas], dim=-1) if pas.shape[-1] > 0 else unr


@torch.no_grad()
def query_frontier_rope_fp32(
    rotary_emb: nn.Module,
    seq_len: int,
    head_dim: int,
    device: torch.device,
    layer_type: Optional[str] = None,
    rot_mode: str = "leading_half",
    is_mrope_3d: bool = False,
    position_ids_override: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Queries `rotary_emb` across Qwen3, Qwen3.5 (3D MRoPE), Gemma-4, and DeepSeek-V4 -> `[1, 1, T, rot_dim]` FP32."""
    emb_dev = next(rotary_emb.parameters(), next(rotary_emb.buffers(), torch.empty(0, device=device))).device
    T_q = int(position_ids_override.shape[-1]) if position_ids_override is not None else seq_len
    dummy = torch.zeros((1, T_q, head_dim), device=emb_dev, dtype=torch.float32)
    if position_ids_override is not None:
        pos = position_ids_override.to(device=emb_dev, dtype=torch.long)
    else:
        pos = torch.arange(seq_len, device=emb_dev, dtype=torch.long).unsqueeze(0)

    if is_mrope_3d and pos.dim() == 2:
        pos_in = pos.unsqueeze(0).expand(3, -1, -1)
    else:
        pos_in = pos

    try:
        if layer_type is not None:
            cos, sin = rotary_emb(dummy, pos_in, layer_type=layer_type)
        else:
            cos, sin = rotary_emb(dummy, pos_in)
    except TypeError:
        cos, sin = rotary_emb(dummy, pos_in)

    cos = cos.float().to(device)
    sin = sin.float().to(device)
    if rot_mode == "trailing_interleaved":
        # DeepSeek-V4 returns half-sized [1, T, rot_dim // 2]; expand interleaved pairs to [1, 1, T, rot_dim].
        if cos.dim() == 2:
            cos = cos.unsqueeze(0)
            sin = sin.unsqueeze(0)
        cos = cos.repeat_interleave(2, dim=-1).unsqueeze(1)
        sin = sin.repeat_interleave(2, dim=-1).unsqueeze(1)
    else:
        if cos.dim() == 2:
            cos = cos.unsqueeze(0).unsqueeze(0)
            sin = sin.unsqueeze(0).unsqueeze(0)
        elif cos.dim() == 3:
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)
    return cos.contiguous(), sin.contiguous()


# ===========================================================================
# 2. Triton Fused Sparse-Page Partial-RoPE & Shared-KV Engine
# ===========================================================================


@triton.jit
def _frontier_gather_unrope_kernel(
    k_pool_ptr,
    v_pool_ptr,
    act_phys_ptr,
    act_log_pos_ptr,
    act_valid_len_ptr,
    cos_ptr,
    sin_ptr,
    s_out_ptr,
    N_act_blocks,
    stride_kp_blk,
    stride_kp_l,
    stride_kp_off,
    stride_kp_h,
    stride_cos_t,
    stride_s_l,
    stride_s_m,
    H_KV: tl.constexpr,
    D_H: tl.constexpr,
    ROT_D: tl.constexpr,
    HALF_ROT: tl.constexpr,
    PASS_CHUNK: tl.constexpr,
    N_PASS_CHUNKS: tl.constexpr,
    ROT_MODE: tl.constexpr,   # 0: leading_half, 1: trailing_interleaved
    SHARED_KV: tl.constexpr,  # True: K==V single state d_kv; False: [K | V] 2*d_kv
    BLOCK_SIZE: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_lh = tl.program_id(1).to(tl.int64)
    if pid_b >= N_act_blocks:
        return

    l_idx = pid_lh // H_KV
    h_idx = pid_lh % H_KV

    phys_blk = tl.load(act_phys_ptr + pid_b).to(tl.int64)
    base_pos = tl.load(act_log_pos_ptr + pid_b).to(tl.int64)
    v_len = tl.load(act_valid_len_ptr + pid_b).to(tl.int64)

    offs = tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = offs < v_len
    pos_ids = base_pos + offs

    kv_off = (
        phys_blk * stride_kp_blk
        + l_idx * stride_kp_l
        + offs[:, None] * stride_kp_off
        + h_idx * stride_kp_h
    )
    d_kv = H_KV * D_H
    m_rows = pid_b * BLOCK_SIZE + offs
    s_base = l_idx * stride_s_l + m_rows[:, None] * stride_s_m
    k_col = h_idx * D_H
    v_col = d_kv + h_idx * D_H

    r_offs = tl.arange(0, HALF_ROT).to(tl.int64)
    cos_off = pos_ids[:, None] * stride_cos_t

    if ROT_MODE == 0:
        k1 = tl.load(k_pool_ptr + kv_off + r_offs[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
        k2 = tl.load(k_pool_ptr + kv_off + HALF_ROT + r_offs[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
        c1 = tl.load(cos_ptr + cos_off + r_offs[None, :], mask=mask[:, None], other=1.0).to(tl.float32)
        c2 = tl.load(cos_ptr + cos_off + HALF_ROT + r_offs[None, :], mask=mask[:, None], other=1.0).to(tl.float32)
        s1 = tl.load(sin_ptr + cos_off + r_offs[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + cos_off + HALF_ROT + r_offs[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
        denom1 = tl.maximum(c1 * c1 + s1 * s1, 1e-8)
        denom2 = tl.maximum(c2 * c2 + s2 * s2, 1e-8)
        ku1 = ((k1 * c1 + k2 * s1) / denom1).to(tl.bfloat16)
        ku2 = ((k2 * c2 - k1 * s2) / denom2).to(tl.bfloat16)
        tl.store(s_out_ptr + s_base + k_col + r_offs[None, :], ku1)
        tl.store(s_out_ptr + s_base + k_col + HALF_ROT + r_offs[None, :], ku2)
        if not SHARED_KV:
            vr1 = tl.load(v_pool_ptr + kv_off + r_offs[None, :], mask=mask[:, None], other=0.0)
            vr2 = tl.load(v_pool_ptr + kv_off + HALF_ROT + r_offs[None, :], mask=mask[:, None], other=0.0)
            tl.store(s_out_ptr + s_base + v_col + r_offs[None, :], vr1)
            tl.store(s_out_ptr + s_base + v_col + HALF_ROT + r_offs[None, :], vr2)

        p_offs = tl.arange(0, PASS_CHUNK).to(tl.int64)
        for c_i in tl.static_range(0, N_PASS_CHUNKS):
            col_d = ROT_D + c_i * PASS_CHUNK + p_offs
            kp_c = tl.load(k_pool_ptr + kv_off + col_d[None, :], mask=mask[:, None], other=0.0)
            tl.store(s_out_ptr + s_base + k_col + col_d[None, :], kp_c)
            if not SHARED_KV:
                vp_c = tl.load(v_pool_ptr + kv_off + col_d[None, :], mask=mask[:, None], other=0.0)
                tl.store(s_out_ptr + s_base + v_col + col_d[None, :], vp_c)
    else:
        # ROT_MODE == 1: trailing_interleaved (`[nope(D_H - ROT_D) | rope(ROT_D)]`)
        p_offs = tl.arange(0, PASS_CHUNK).to(tl.int64)
        for c_i in tl.static_range(0, N_PASS_CHUNKS):
            col_d = c_i * PASS_CHUNK + p_offs
            kp_c = tl.load(k_pool_ptr + kv_off + col_d[None, :], mask=mask[:, None], other=0.0)
            tl.store(s_out_ptr + s_base + k_col + col_d[None, :], kp_c)
            if not SHARED_KV:
                vp_c = tl.load(v_pool_ptr + kv_off + col_d[None, :], mask=mask[:, None], other=0.0)
                tl.store(s_out_ptr + s_base + v_col + col_d[None, :], vp_c)

        base_r = D_H - ROT_D
        ev_d = base_r + 2 * r_offs
        od_d = base_r + 2 * r_offs + 1
        ke = tl.load(k_pool_ptr + kv_off + ev_d[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
        ko = tl.load(k_pool_ptr + kv_off + od_d[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
        ce = tl.load(cos_ptr + cos_off + (2 * r_offs)[None, :], mask=mask[:, None], other=1.0).to(tl.float32)
        se = tl.load(sin_ptr + cos_off + (2 * r_offs)[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
        den = tl.maximum(ce * ce + se * se, 1e-8)
        kue = ((ke * ce + ko * se) / den).to(tl.bfloat16)
        kuo = ((ko * ce - ke * se) / den).to(tl.bfloat16)
        tl.store(s_out_ptr + s_base + k_col + ev_d[None, :], kue)
        tl.store(s_out_ptr + s_base + k_col + od_d[None, :], kuo)
        if not SHARED_KV:
            ve = tl.load(v_pool_ptr + kv_off + ev_d[None, :], mask=mask[:, None], other=0.0)
            vo = tl.load(v_pool_ptr + kv_off + od_d[None, :], mask=mask[:, None], other=0.0)
            tl.store(s_out_ptr + s_base + v_col + ev_d[None, :], ve)
            tl.store(s_out_ptr + s_base + v_col + od_d[None, :], vo)


@triton.jit
def _frontier_epilogue_scatter_kernel(
    src_phys_ptr,
    delta_s_ptr,
    layer_active_ptr,
    kn_inv_ptr,
    cos_ptr,
    sin_ptr,
    dst_phys_ptr,
    act_log_pos_ptr,
    act_valid_len_ptr,
    k_pool_ptr,
    v_pool_ptr,
    N_act_blocks,
    stride_s_l,
    stride_s_m,
    stride_kn_l,
    stride_cos_t,
    stride_kp_blk,
    stride_kp_l,
    stride_kp_off,
    stride_kp_h,
    H_KV: tl.constexpr,
    D_H: tl.constexpr,
    ROT_D: tl.constexpr,
    HALF_ROT: tl.constexpr,
    PASS_CHUNK: tl.constexpr,
    N_PASS_CHUNKS: tl.constexpr,
    ROT_MODE: tl.constexpr,
    SHARED_KV: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_K_NORM: tl.constexpr,
    HAS_V_NORM: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_lh = tl.program_id(1).to(tl.int64)
    if pid_b >= N_act_blocks:
        return

    l_idx = pid_lh // H_KV
    h_idx = pid_lh % H_KV

    is_act = tl.load(layer_active_ptr + l_idx)
    src_blk = tl.load(src_phys_ptr + pid_b).to(tl.int64)
    dst_blk = tl.load(dst_phys_ptr + pid_b).to(tl.int64)
    if is_act == 0:
        if src_blk == dst_blk:
            return

    base_pos = tl.load(act_log_pos_ptr + pid_b).to(tl.int64)
    v_len = tl.load(act_valid_len_ptr + pid_b).to(tl.int64)

    offs = tl.arange(0, BLOCK_SIZE).to(tl.int64)
    pos_ids = base_pos + offs
    write_mask = (offs < v_len) & (pos_ids > 0)

    d_kv = H_KV * D_H
    m_rows = pid_b * BLOCK_SIZE + offs
    s_base = l_idx * stride_s_l + m_rows[:, None] * stride_s_m
    k_col = h_idx * D_H
    v_col = d_kv + h_idx * D_H

    src_off = (
        src_blk * stride_kp_blk
        + l_idx * stride_kp_l
        + offs[:, None] * stride_kp_off
        + h_idx * stride_kp_h
    )
    dst_off = (
        dst_blk * stride_kp_blk
        + l_idx * stride_kp_l
        + offs[:, None] * stride_kp_off
        + h_idx * stride_kp_h
    )
    r_offs = tl.arange(0, HALF_ROT).to(tl.int64)
    cos_off = pos_ids[:, None] * stride_cos_t
    kn_row = l_idx * stride_kn_l
    act_f = 1.0 if is_act != 0 else 0.0

    # Reload pre-update physical K and V directly into FP32 registers (avoiding double-BF16 RoPE truncation!)
    scale_k = tl.full((BLOCK_SIZE, 1), 1.0, dtype=tl.float32)
    scale_v = tl.full((BLOCK_SIZE, 1), 1.0, dtype=tl.float32)

    if ROT_MODE == 0:
        kr0_1 = tl.load(k_pool_ptr + src_off + r_offs[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
        kr0_2 = tl.load(k_pool_ptr + src_off + HALF_ROT + r_offs[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
        c1 = tl.load(cos_ptr + cos_off + r_offs[None, :], mask=write_mask[:, None], other=1.0).to(tl.float32)
        c2 = tl.load(cos_ptr + cos_off + HALF_ROT + r_offs[None, :], mask=write_mask[:, None], other=1.0).to(tl.float32)
        s1 = tl.load(sin_ptr + cos_off + r_offs[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + cos_off + HALF_ROT + r_offs[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
        denom1 = tl.maximum(c1 * c1 + s1 * s1, 1e-8)
        denom2 = tl.maximum(c2 * c2 + s2 * s2, 1e-8)
        kb1 = (kr0_1 * c1 + kr0_2 * s1) / denom1
        kb2 = (kr0_2 * c2 - kr0_1 * s2) / denom2

        dk1 = tl.load(delta_s_ptr + s_base + k_col + r_offs[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32) * act_f
        dk2 = tl.load(delta_s_ptr + s_base + k_col + HALF_ROT + r_offs[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32) * act_f

        if HAS_K_NORM:
            inv1 = tl.load(kn_inv_ptr + kn_row + r_offs)[None, :].to(tl.float32)
            inv2 = tl.load(kn_inv_ptr + kn_row + HALF_ROT + r_offs)[None, :].to(tl.float32)
            u0_1, u0_2 = kb1 * inv1, kb2 * inv2
            u1_1, u1_2 = (kb1 + dk1) * inv1, (kb2 + dk2) * inv2
            msq0 = tl.sum(u0_1 * u0_1 + u0_2 * u0_2, axis=1, keep_dims=True)
            msq1 = tl.sum(u1_1 * u1_1 + u1_2 * u1_2, axis=1, keep_dims=True)
            p_offs = tl.arange(0, PASS_CHUNK).to(tl.int64)
            for c_i in tl.static_range(0, N_PASS_CHUNKS):
                col_d = ROT_D + c_i * PASS_CHUNK + p_offs
                kb_p = tl.load(k_pool_ptr + src_off + col_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
                dk_p = tl.load(delta_s_ptr + s_base + k_col + col_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32) * act_f
                inv_p = tl.load(kn_inv_ptr + kn_row + col_d)[None, :].to(tl.float32)
                u0_p = kb_p * inv_p
                u1_p = (kb_p + dk_p) * inv_p
                msq0 += tl.sum(u0_p * u0_p, axis=1, keep_dims=True)
                msq1 += tl.sum(u1_p * u1_p, axis=1, keep_dims=True)
            scale_k = tl.sqrt((msq0 / D_H + 1e-6) / (msq1 / D_H + 1e-6))

        if (not SHARED_KV) and HAS_V_NORM:
            vb1_n = tl.load(v_pool_ptr + src_off + r_offs[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
            vb2_n = tl.load(v_pool_ptr + src_off + HALF_ROT + r_offs[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
            dv1_n = tl.load(delta_s_ptr + s_base + v_col + r_offs[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32) * act_f
            dv2_n = tl.load(delta_s_ptr + s_base + v_col + HALF_ROT + r_offs[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32) * act_f
            vn1, vn2 = vb1_n + dv1_n, vb2_n + dv2_n
            msq0_v = tl.sum(vb1_n * vb1_n + vb2_n * vb2_n, axis=1, keep_dims=True)
            msq1_v = tl.sum(vn1 * vn1 + vn2 * vn2, axis=1, keep_dims=True)
            p_offs = tl.arange(0, PASS_CHUNK).to(tl.int64)
            for c_i in tl.static_range(0, N_PASS_CHUNKS):
                col_d = ROT_D + c_i * PASS_CHUNK + p_offs
                vbp = tl.load(v_pool_ptr + src_off + col_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
                dvp = tl.load(delta_s_ptr + s_base + v_col + col_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32) * act_f
                vnp = vbp + dvp
                msq0_v += tl.sum(vbp * vbp, axis=1, keep_dims=True)
                msq1_v += tl.sum(vnp * vnp, axis=1, keep_dims=True)
            scale_v = tl.sqrt((msq0_v / D_H + 1e-6) / (msq1_v / D_H + 1e-6))

        dk_r1 = dk1 * c1 - dk2 * s1
        dk_r2 = dk2 * c2 + dk1 * s2
        kr1 = ((kr0_1 + dk_r1) * scale_k).to(tl.bfloat16)
        kr2 = ((kr0_2 + dk_r2) * scale_k).to(tl.bfloat16)
        tl.store(k_pool_ptr + dst_off + r_offs[None, :], kr1, mask=write_mask[:, None])
        tl.store(k_pool_ptr + dst_off + HALF_ROT + r_offs[None, :], kr2, mask=write_mask[:, None])

        if not SHARED_KV:
            vb1 = tl.load(v_pool_ptr + src_off + r_offs[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
            vb2 = tl.load(v_pool_ptr + src_off + HALF_ROT + r_offs[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
            dv1 = tl.load(delta_s_ptr + s_base + v_col + r_offs[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32) * act_f
            dv2 = tl.load(delta_s_ptr + s_base + v_col + HALF_ROT + r_offs[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32) * act_f
            tl.store(v_pool_ptr + dst_off + r_offs[None, :], ((vb1 + dv1) * scale_v).to(tl.bfloat16), mask=write_mask[:, None])
            tl.store(v_pool_ptr + dst_off + HALF_ROT + r_offs[None, :], ((vb2 + dv2) * scale_v).to(tl.bfloat16), mask=write_mask[:, None])

        p_offs = tl.arange(0, PASS_CHUNK).to(tl.int64)
        for c_i in tl.static_range(0, N_PASS_CHUNKS):
            col_d = ROT_D + c_i * PASS_CHUNK + p_offs
            kb_p = tl.load(k_pool_ptr + src_off + col_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
            dk_p = tl.load(delta_s_ptr + s_base + k_col + col_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32) * act_f
            tl.store(k_pool_ptr + dst_off + col_d[None, :], ((kb_p + dk_p) * scale_k).to(tl.bfloat16), mask=write_mask[:, None])
            if not SHARED_KV:
                vb_p = tl.load(v_pool_ptr + src_off + col_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
                dv_p = tl.load(delta_s_ptr + s_base + v_col + col_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32) * act_f
                tl.store(v_pool_ptr + dst_off + col_d[None, :], ((vb_p + dv_p) * scale_v).to(tl.bfloat16), mask=write_mask[:, None])
    else:
        base_r = D_H - ROT_D
        ev_d = base_r + 2 * r_offs
        od_d = base_r + 2 * r_offs + 1
        kre0 = tl.load(k_pool_ptr + src_off + ev_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
        kro0 = tl.load(k_pool_ptr + src_off + od_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
        ce = tl.load(cos_ptr + cos_off + (2 * r_offs)[None, :], mask=write_mask[:, None], other=1.0).to(tl.float32)
        se = tl.load(sin_ptr + cos_off + (2 * r_offs)[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
        den = tl.maximum(ce * ce + se * se, 1e-8)
        kbe = (kre0 * ce + kro0 * se) / den
        kbo = (kro0 * ce - kre0 * se) / den
        dke = tl.load(delta_s_ptr + s_base + k_col + ev_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32) * act_f
        dko = tl.load(delta_s_ptr + s_base + k_col + od_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32) * act_f

        if HAS_K_NORM:
            inve = tl.load(kn_inv_ptr + kn_row + ev_d)[None, :].to(tl.float32)
            invo = tl.load(kn_inv_ptr + kn_row + od_d)[None, :].to(tl.float32)
            u0_e, u0_o = kbe * inve, kbo * invo
            u1_e, u1_o = (kbe + dke) * inve, (kbo + dko) * invo
            msq0 = tl.sum(u0_e * u0_e + u0_o * u0_o, axis=1, keep_dims=True)
            msq1 = tl.sum(u1_e * u1_e + u1_o * u1_o, axis=1, keep_dims=True)
            p_offs = tl.arange(0, PASS_CHUNK).to(tl.int64)
            for c_i in tl.static_range(0, N_PASS_CHUNKS):
                col_d = c_i * PASS_CHUNK + p_offs
                kb_p = tl.load(k_pool_ptr + src_off + col_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
                dk_p = tl.load(delta_s_ptr + s_base + k_col + col_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32) * act_f
                inv_p = tl.load(kn_inv_ptr + kn_row + col_d)[None, :].to(tl.float32)
                u0_p = kb_p * inv_p
                u1_p = (kb_p + dk_p) * inv_p
                msq0 += tl.sum(u0_p * u0_p, axis=1, keep_dims=True)
                msq1 += tl.sum(u1_p * u1_p, axis=1, keep_dims=True)
            scale_k = tl.sqrt((msq0 / D_H + 1e-6) / (msq1 / D_H + 1e-6))

        if (not SHARED_KV) and HAS_V_NORM:
            vbe_n = tl.load(v_pool_ptr + src_off + ev_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
            vbo_n = tl.load(v_pool_ptr + src_off + od_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
            dve_n = tl.load(delta_s_ptr + s_base + v_col + ev_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32) * act_f
            dvo_n = tl.load(delta_s_ptr + s_base + v_col + od_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32) * act_f
            vne, vno = vbe_n + dve_n, vbo_n + dvo_n
            msq0_v = tl.sum(vbe_n * vbe_n + vbo_n * vbo_n, axis=1, keep_dims=True)
            msq1_v = tl.sum(vne * vne + vno * vno, axis=1, keep_dims=True)
            p_offs = tl.arange(0, PASS_CHUNK).to(tl.int64)
            for c_i in tl.static_range(0, N_PASS_CHUNKS):
                col_d = c_i * PASS_CHUNK + p_offs
                vbp = tl.load(v_pool_ptr + src_off + col_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
                dvp = tl.load(delta_s_ptr + s_base + v_col + col_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32) * act_f
                vnp = vbp + dvp
                msq0_v += tl.sum(vbp * vbp, axis=1, keep_dims=True)
                msq1_v += tl.sum(vnp * vnp, axis=1, keep_dims=True)
            scale_v = tl.sqrt((msq0_v / D_H + 1e-6) / (msq1_v / D_H + 1e-6))

        p_offs = tl.arange(0, PASS_CHUNK).to(tl.int64)
        for c_i in tl.static_range(0, N_PASS_CHUNKS):
            col_d = c_i * PASS_CHUNK + p_offs
            kb_p = tl.load(k_pool_ptr + src_off + col_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
            dk_p = tl.load(delta_s_ptr + s_base + k_col + col_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32) * act_f
            tl.store(k_pool_ptr + dst_off + col_d[None, :], ((kb_p + dk_p) * scale_k).to(tl.bfloat16), mask=write_mask[:, None])
            if not SHARED_KV:
                vb_p = tl.load(v_pool_ptr + src_off + col_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
                dv_p = tl.load(delta_s_ptr + s_base + v_col + col_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32) * act_f
                tl.store(v_pool_ptr + dst_off + col_d[None, :], ((vb_p + dv_p) * scale_v).to(tl.bfloat16), mask=write_mask[:, None])

        dk_re = dke * ce - dko * se
        dk_ro = dko * ce + dke * se
        kre = ((kre0 + dk_re) * scale_k).to(tl.bfloat16)
        kro = ((kro0 + dk_ro) * scale_k).to(tl.bfloat16)
        tl.store(k_pool_ptr + dst_off + ev_d[None, :], kre, mask=write_mask[:, None])
        tl.store(k_pool_ptr + dst_off + od_d[None, :], kro, mask=write_mask[:, None])
        if not SHARED_KV:
            vbe = tl.load(v_pool_ptr + src_off + ev_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
            vbo = tl.load(v_pool_ptr + src_off + od_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
            dve = tl.load(delta_s_ptr + s_base + v_col + ev_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32) * act_f
            dvo = tl.load(delta_s_ptr + s_base + v_col + od_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32) * act_f
            tl.store(v_pool_ptr + dst_off + ev_d[None, :], ((vbe + dve) * scale_v).to(tl.bfloat16), mask=write_mask[:, None])
            tl.store(v_pool_ptr + dst_off + od_d[None, :], ((vbo + dvo) * scale_v).to(tl.bfloat16), mask=write_mask[:, None])


@triton.jit
def _dcache_gather_unrope_kernel(
    k_ptrs_ptr,
    v_ptrs_ptr,
    k_sh_ptr,
    k_st_ptr,
    v_sh_ptr,
    v_st_ptr,
    act_loc_blk_ptr,
    act_log_pos_ptr,
    act_valid_len_ptr,
    cos_ptr,
    sin_ptr,
    s_out_ptr,
    N_act_blocks,
    stride_cos_t,
    stride_s_l,
    stride_s_m,
    H_KV: tl.constexpr,
    D_H: tl.constexpr,
    ROT_D: tl.constexpr,
    HALF_ROT: tl.constexpr,
    PASS_CHUNK: tl.constexpr,
    N_PASS_CHUNKS: tl.constexpr,
    ROT_MODE: tl.constexpr,
    SHARED_KV: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_lh = tl.program_id(1).to(tl.int64)
    if pid_b >= N_act_blocks:
        return

    l_idx = pid_lh // H_KV
    h_idx = pid_lh % H_KV

    loc_blk = tl.load(act_loc_blk_ptr + pid_b).to(tl.int64)
    base_pos = tl.load(act_log_pos_ptr + pid_b).to(tl.int64)
    v_len = tl.load(act_valid_len_ptr + pid_b).to(tl.int64)

    offs = tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = offs < v_len
    loc_toks = loc_blk * BLOCK_SIZE + offs
    pos_ids = base_pos + offs

    k_base_ptr = tl.load(k_ptrs_ptr + l_idx).to(tl.pointer_type(tl.bfloat16))
    k_sh = tl.load(k_sh_ptr + l_idx).to(tl.int64)
    k_st = tl.load(k_st_ptr + l_idx).to(tl.int64)
    k_off = h_idx * k_sh + loc_toks[:, None] * k_st

    if not SHARED_KV:
        v_base_ptr = tl.load(v_ptrs_ptr + l_idx).to(tl.pointer_type(tl.bfloat16))
        v_sh = tl.load(v_sh_ptr + l_idx).to(tl.int64)
        v_st = tl.load(v_st_ptr + l_idx).to(tl.int64)
        v_off = h_idx * v_sh + loc_toks[:, None] * v_st
    else:
        v_base_ptr = k_base_ptr
        v_off = k_off

    d_kv = H_KV * D_H
    m_rows = pid_b * BLOCK_SIZE + offs
    s_base = l_idx * stride_s_l + m_rows[:, None] * stride_s_m
    k_col = h_idx * D_H
    v_col = d_kv + h_idx * D_H

    r_offs = tl.arange(0, HALF_ROT).to(tl.int64)
    cos_off = pos_ids[:, None] * stride_cos_t

    if ROT_MODE == 0:
        k1 = tl.load(k_base_ptr + k_off + r_offs[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
        k2 = tl.load(k_base_ptr + k_off + HALF_ROT + r_offs[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
        c1 = tl.load(cos_ptr + cos_off + r_offs[None, :], mask=mask[:, None], other=1.0).to(tl.float32)
        c2 = tl.load(cos_ptr + cos_off + HALF_ROT + r_offs[None, :], mask=mask[:, None], other=1.0).to(tl.float32)
        s1 = tl.load(sin_ptr + cos_off + r_offs[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + cos_off + HALF_ROT + r_offs[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
        denom1 = tl.maximum(c1 * c1 + s1 * s1, 1e-8)
        denom2 = tl.maximum(c2 * c2 + s2 * s2, 1e-8)
        ku1 = ((k1 * c1 + k2 * s1) / denom1).to(tl.bfloat16)
        ku2 = ((k2 * c2 - k1 * s2) / denom2).to(tl.bfloat16)
        tl.store(s_out_ptr + s_base + k_col + r_offs[None, :], ku1)
        tl.store(s_out_ptr + s_base + k_col + HALF_ROT + r_offs[None, :], ku2)
        if not SHARED_KV:
            vr1 = tl.load(v_base_ptr + v_off + r_offs[None, :], mask=mask[:, None], other=0.0)
            vr2 = tl.load(v_base_ptr + v_off + HALF_ROT + r_offs[None, :], mask=mask[:, None], other=0.0)
            tl.store(s_out_ptr + s_base + v_col + r_offs[None, :], vr1)
            tl.store(s_out_ptr + s_base + v_col + HALF_ROT + r_offs[None, :], vr2)

        p_offs = tl.arange(0, PASS_CHUNK).to(tl.int64)
        for c_i in tl.static_range(0, N_PASS_CHUNKS):
            col_d = ROT_D + c_i * PASS_CHUNK + p_offs
            kp_c = tl.load(k_base_ptr + k_off + col_d[None, :], mask=mask[:, None], other=0.0)
            tl.store(s_out_ptr + s_base + k_col + col_d[None, :], kp_c)
            if not SHARED_KV:
                vp_c = tl.load(v_base_ptr + v_off + col_d[None, :], mask=mask[:, None], other=0.0)
                tl.store(s_out_ptr + s_base + v_col + col_d[None, :], vp_c)
    else:
        p_offs = tl.arange(0, PASS_CHUNK).to(tl.int64)
        for c_i in tl.static_range(0, N_PASS_CHUNKS):
            col_d = c_i * PASS_CHUNK + p_offs
            kp_c = tl.load(k_base_ptr + k_off + col_d[None, :], mask=mask[:, None], other=0.0)
            tl.store(s_out_ptr + s_base + k_col + col_d[None, :], kp_c)
            if not SHARED_KV:
                vp_c = tl.load(v_base_ptr + v_off + col_d[None, :], mask=mask[:, None], other=0.0)
                tl.store(s_out_ptr + s_base + v_col + col_d[None, :], vp_c)

        base_r = D_H - ROT_D
        ev_d = base_r + 2 * r_offs
        od_d = base_r + 2 * r_offs + 1
        ke = tl.load(k_base_ptr + k_off + ev_d[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
        ko = tl.load(k_base_ptr + k_off + od_d[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
        ce = tl.load(cos_ptr + cos_off + (2 * r_offs)[None, :], mask=mask[:, None], other=1.0).to(tl.float32)
        se = tl.load(sin_ptr + cos_off + (2 * r_offs)[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
        den = tl.maximum(ce * ce + se * se, 1e-8)
        kue = ((ke * ce + ko * se) / den).to(tl.bfloat16)
        kuo = ((ko * ce - ke * se) / den).to(tl.bfloat16)
        tl.store(s_out_ptr + s_base + k_col + ev_d[None, :], kue)
        tl.store(s_out_ptr + s_base + k_col + od_d[None, :], kuo)
        if not SHARED_KV:
            ve = tl.load(v_base_ptr + v_off + ev_d[None, :], mask=mask[:, None], other=0.0)
            vo = tl.load(v_base_ptr + v_off + od_d[None, :], mask=mask[:, None], other=0.0)
            tl.store(s_out_ptr + s_base + v_col + ev_d[None, :], ve)
            tl.store(s_out_ptr + s_base + v_col + od_d[None, :], vo)


@triton.jit
def _dcache_epilogue_scatter_kernel(
    act_loc_blk_ptr,
    delta_s_ptr,
    layer_active_ptr,
    kn_inv_ptr,
    cos_ptr,
    sin_ptr,
    act_log_pos_ptr,
    act_valid_len_ptr,
    k_ptrs_ptr,
    v_ptrs_ptr,
    k_sh_ptr,
    k_st_ptr,
    v_sh_ptr,
    v_st_ptr,
    N_act_blocks,
    stride_s_l,
    stride_s_m,
    stride_kn_l,
    stride_cos_t,
    H_KV: tl.constexpr,
    D_H: tl.constexpr,
    ROT_D: tl.constexpr,
    HALF_ROT: tl.constexpr,
    PASS_CHUNK: tl.constexpr,
    N_PASS_CHUNKS: tl.constexpr,
    ROT_MODE: tl.constexpr,
    SHARED_KV: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_K_NORM: tl.constexpr,
    HAS_V_NORM: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_lh = tl.program_id(1).to(tl.int64)
    if pid_b >= N_act_blocks:
        return

    l_idx = pid_lh // H_KV
    h_idx = pid_lh % H_KV
    is_act = tl.load(layer_active_ptr + l_idx)
    if is_act == 0:
        return

    loc_blk = tl.load(act_loc_blk_ptr + pid_b).to(tl.int64)
    base_pos = tl.load(act_log_pos_ptr + pid_b).to(tl.int64)
    v_len = tl.load(act_valid_len_ptr + pid_b).to(tl.int64)

    offs = tl.arange(0, BLOCK_SIZE).to(tl.int64)
    loc_toks = loc_blk * BLOCK_SIZE + offs
    pos_ids = base_pos + offs
    write_mask = (offs < v_len) & (pos_ids > 0)

    k_base_ptr = tl.load(k_ptrs_ptr + l_idx).to(tl.pointer_type(tl.bfloat16))
    k_sh = tl.load(k_sh_ptr + l_idx).to(tl.int64)
    k_st = tl.load(k_st_ptr + l_idx).to(tl.int64)
    k_off = h_idx * k_sh + loc_toks[:, None] * k_st

    if not SHARED_KV:
        v_base_ptr = tl.load(v_ptrs_ptr + l_idx).to(tl.pointer_type(tl.bfloat16))
        v_sh = tl.load(v_sh_ptr + l_idx).to(tl.int64)
        v_st = tl.load(v_st_ptr + l_idx).to(tl.int64)
        v_off = h_idx * v_sh + loc_toks[:, None] * v_st
    else:
        v_base_ptr = k_base_ptr
        v_off = k_off

    d_kv = H_KV * D_H
    m_rows = pid_b * BLOCK_SIZE + offs
    s_base = l_idx * stride_s_l + m_rows[:, None] * stride_s_m
    k_col = h_idx * D_H
    v_col = d_kv + h_idx * D_H

    r_offs = tl.arange(0, HALF_ROT).to(tl.int64)
    cos_off = pos_ids[:, None] * stride_cos_t
    kn_row = l_idx * stride_kn_l

    scale_k = tl.full((BLOCK_SIZE, 1), 1.0, dtype=tl.float32)
    scale_v = tl.full((BLOCK_SIZE, 1), 1.0, dtype=tl.float32)

    if ROT_MODE == 0:
        kr0_1 = tl.load(k_base_ptr + k_off + r_offs[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
        kr0_2 = tl.load(k_base_ptr + k_off + HALF_ROT + r_offs[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
        c1 = tl.load(cos_ptr + cos_off + r_offs[None, :], mask=write_mask[:, None], other=1.0).to(tl.float32)
        c2 = tl.load(cos_ptr + cos_off + HALF_ROT + r_offs[None, :], mask=write_mask[:, None], other=1.0).to(tl.float32)
        s1 = tl.load(sin_ptr + cos_off + r_offs[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + cos_off + HALF_ROT + r_offs[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
        denom1 = tl.maximum(c1 * c1 + s1 * s1, 1e-8)
        denom2 = tl.maximum(c2 * c2 + s2 * s2, 1e-8)
        kb1 = (kr0_1 * c1 + kr0_2 * s1) / denom1
        kb2 = (kr0_2 * c2 - kr0_1 * s2) / denom2

        dk1 = tl.load(delta_s_ptr + s_base + k_col + r_offs[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
        dk2 = tl.load(delta_s_ptr + s_base + k_col + HALF_ROT + r_offs[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)

        if HAS_K_NORM:
            inv1 = tl.load(kn_inv_ptr + kn_row + r_offs)[None, :].to(tl.float32)
            inv2 = tl.load(kn_inv_ptr + kn_row + HALF_ROT + r_offs)[None, :].to(tl.float32)
            u0_1, u0_2 = kb1 * inv1, kb2 * inv2
            u1_1, u1_2 = (kb1 + dk1) * inv1, (kb2 + dk2) * inv2
            msq0 = tl.sum(u0_1 * u0_1 + u0_2 * u0_2, axis=1, keep_dims=True)
            msq1 = tl.sum(u1_1 * u1_1 + u1_2 * u1_2, axis=1, keep_dims=True)
            p_offs = tl.arange(0, PASS_CHUNK).to(tl.int64)
            for c_i in tl.static_range(0, N_PASS_CHUNKS):
                col_d = ROT_D + c_i * PASS_CHUNK + p_offs
                kb_p = tl.load(k_base_ptr + k_off + col_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
                dk_p = tl.load(delta_s_ptr + s_base + k_col + col_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
                inv_p = tl.load(kn_inv_ptr + kn_row + col_d)[None, :].to(tl.float32)
                u0_p = kb_p * inv_p
                u1_p = (kb_p + dk_p) * inv_p
                msq0 += tl.sum(u0_p * u0_p, axis=1, keep_dims=True)
                msq1 += tl.sum(u1_p * u1_p, axis=1, keep_dims=True)
            scale_k = tl.sqrt((msq0 / D_H + 1e-6) / (msq1 / D_H + 1e-6))

        if (not SHARED_KV) and HAS_V_NORM:
            vb1_n = tl.load(v_base_ptr + v_off + r_offs[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
            vb2_n = tl.load(v_base_ptr + v_off + HALF_ROT + r_offs[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
            dv1_n = tl.load(delta_s_ptr + s_base + v_col + r_offs[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
            dv2_n = tl.load(delta_s_ptr + s_base + v_col + HALF_ROT + r_offs[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
            vn1, vn2 = vb1_n + dv1_n, vb2_n + dv2_n
            msq0_v = tl.sum(vb1_n * vb1_n + vb2_n * vb2_n, axis=1, keep_dims=True)
            msq1_v = tl.sum(vn1 * vn1 + vn2 * vn2, axis=1, keep_dims=True)
            p_offs = tl.arange(0, PASS_CHUNK).to(tl.int64)
            for c_i in tl.static_range(0, N_PASS_CHUNKS):
                col_d = ROT_D + c_i * PASS_CHUNK + p_offs
                vbp = tl.load(v_base_ptr + v_off + col_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
                dvp = tl.load(delta_s_ptr + s_base + v_col + col_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
                vnp = vbp + dvp
                msq0_v += tl.sum(vbp * vbp, axis=1, keep_dims=True)
                msq1_v += tl.sum(vnp * vnp, axis=1, keep_dims=True)
            scale_v = tl.sqrt((msq0_v / D_H + 1e-6) / (msq1_v / D_H + 1e-6))

        dk_r1 = dk1 * c1 - dk2 * s1
        dk_r2 = dk2 * c2 + dk1 * s2
        kr1 = ((kr0_1 + dk_r1) * scale_k).to(tl.bfloat16)
        kr2 = ((kr0_2 + dk_r2) * scale_k).to(tl.bfloat16)
        tl.store(k_base_ptr + k_off + r_offs[None, :], kr1, mask=write_mask[:, None])
        tl.store(k_base_ptr + k_off + HALF_ROT + r_offs[None, :], kr2, mask=write_mask[:, None])

        if not SHARED_KV:
            vb1 = tl.load(v_base_ptr + v_off + r_offs[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
            vb2 = tl.load(v_base_ptr + v_off + HALF_ROT + r_offs[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
            dv1 = tl.load(delta_s_ptr + s_base + v_col + r_offs[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
            dv2 = tl.load(delta_s_ptr + s_base + v_col + HALF_ROT + r_offs[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
            tl.store(v_base_ptr + v_off + r_offs[None, :], ((vb1 + dv1) * scale_v).to(tl.bfloat16), mask=write_mask[:, None])
            tl.store(v_base_ptr + v_off + HALF_ROT + r_offs[None, :], ((vb2 + dv2) * scale_v).to(tl.bfloat16), mask=write_mask[:, None])

        p_offs = tl.arange(0, PASS_CHUNK).to(tl.int64)
        for c_i in tl.static_range(0, N_PASS_CHUNKS):
            col_d = ROT_D + c_i * PASS_CHUNK + p_offs
            kb_p = tl.load(k_base_ptr + k_off + col_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
            dk_p = tl.load(delta_s_ptr + s_base + k_col + col_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
            tl.store(k_base_ptr + k_off + col_d[None, :], ((kb_p + dk_p) * scale_k).to(tl.bfloat16), mask=write_mask[:, None])
            if not SHARED_KV:
                vb_p = tl.load(v_base_ptr + v_off + col_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
                dv_p = tl.load(delta_s_ptr + s_base + v_col + col_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
                tl.store(v_base_ptr + v_off + col_d[None, :], ((vb_p + dv_p) * scale_v).to(tl.bfloat16), mask=write_mask[:, None])
    else:
        base_r = D_H - ROT_D
        ev_d = base_r + 2 * r_offs
        od_d = base_r + 2 * r_offs + 1
        kre0 = tl.load(k_base_ptr + k_off + ev_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
        kro0 = tl.load(k_base_ptr + k_off + od_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
        ce = tl.load(cos_ptr + cos_off + (2 * r_offs)[None, :], mask=write_mask[:, None], other=1.0).to(tl.float32)
        se = tl.load(sin_ptr + cos_off + (2 * r_offs)[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
        den = tl.maximum(ce * ce + se * se, 1e-8)
        kbe = (kre0 * ce + kro0 * se) / den
        kbo = (kro0 * ce - kre0 * se) / den
        dke = tl.load(delta_s_ptr + s_base + k_col + ev_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
        dko = tl.load(delta_s_ptr + s_base + k_col + od_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)

        if HAS_K_NORM:
            inve = tl.load(kn_inv_ptr + kn_row + ev_d)[None, :].to(tl.float32)
            invo = tl.load(kn_inv_ptr + kn_row + od_d)[None, :].to(tl.float32)
            u0_e, u0_o = kbe * inve, kbo * invo
            u1_e, u1_o = (kbe + dke) * inve, (kbo + dko) * invo
            msq0 = tl.sum(u0_e * u0_e + u0_o * u0_o, axis=1, keep_dims=True)
            msq1 = tl.sum(u1_e * u1_e + u1_o * u1_o, axis=1, keep_dims=True)
            p_offs = tl.arange(0, PASS_CHUNK).to(tl.int64)
            for c_i in tl.static_range(0, N_PASS_CHUNKS):
                col_d = c_i * PASS_CHUNK + p_offs
                kb_p = tl.load(k_base_ptr + k_off + col_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
                dk_p = tl.load(delta_s_ptr + s_base + k_col + col_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
                inv_p = tl.load(kn_inv_ptr + kn_row + col_d)[None, :].to(tl.float32)
                u0_p = kb_p * inv_p
                u1_p = (kb_p + dk_p) * inv_p
                msq0 += tl.sum(u0_p * u0_p, axis=1, keep_dims=True)
                msq1 += tl.sum(u1_p * u1_p, axis=1, keep_dims=True)
            scale_k = tl.sqrt((msq0 / D_H + 1e-6) / (msq1 / D_H + 1e-6))

        if (not SHARED_KV) and HAS_V_NORM:
            vbe_n = tl.load(v_base_ptr + v_off + ev_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
            vbo_n = tl.load(v_base_ptr + v_off + od_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
            dve_n = tl.load(delta_s_ptr + s_base + v_col + ev_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
            dvo_n = tl.load(delta_s_ptr + s_base + v_col + od_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
            vne, vno = vbe_n + dve_n, vbo_n + dvo_n
            msq0_v = tl.sum(vbe_n * vbe_n + vbo_n * vbo_n, axis=1, keep_dims=True)
            msq1_v = tl.sum(vne * vne + vno * vno, axis=1, keep_dims=True)
            p_offs = tl.arange(0, PASS_CHUNK).to(tl.int64)
            for c_i in tl.static_range(0, N_PASS_CHUNKS):
                col_d = c_i * PASS_CHUNK + p_offs
                vbp = tl.load(v_base_ptr + v_off + col_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
                dvp = tl.load(delta_s_ptr + s_base + v_col + col_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
                vnp = vbp + dvp
                msq0_v += tl.sum(vbp * vbp, axis=1, keep_dims=True)
                msq1_v += tl.sum(vnp * vnp, axis=1, keep_dims=True)
            scale_v = tl.sqrt((msq0_v / D_H + 1e-6) / (msq1_v / D_H + 1e-6))

        p_offs = tl.arange(0, PASS_CHUNK).to(tl.int64)
        for c_i in tl.static_range(0, N_PASS_CHUNKS):
            col_d = c_i * PASS_CHUNK + p_offs
            kb_p = tl.load(k_base_ptr + k_off + col_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
            dk_p = tl.load(delta_s_ptr + s_base + k_col + col_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
            tl.store(k_base_ptr + k_off + col_d[None, :], ((kb_p + dk_p) * scale_k).to(tl.bfloat16), mask=write_mask[:, None])
            if not SHARED_KV:
                vb_p = tl.load(v_base_ptr + v_off + col_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
                dv_p = tl.load(delta_s_ptr + s_base + v_col + col_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
                tl.store(v_base_ptr + v_off + col_d[None, :], ((vb_p + dv_p) * scale_v).to(tl.bfloat16), mask=write_mask[:, None])

        dk_re = dke * ce - dko * se
        dk_ro = dko * ce + dke * se
        kre = ((kre0 + dk_re) * scale_k).to(tl.bfloat16)
        kro = ((kro0 + dk_ro) * scale_k).to(tl.bfloat16)
        tl.store(k_base_ptr + k_off + ev_d[None, :], kre, mask=write_mask[:, None])
        tl.store(k_base_ptr + k_off + od_d[None, :], kro, mask=write_mask[:, None])
        if not SHARED_KV:
            vbe = tl.load(v_base_ptr + v_off + ev_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
            vbo = tl.load(v_base_ptr + v_off + od_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
            dve = tl.load(delta_s_ptr + s_base + v_col + ev_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
            dvo = tl.load(delta_s_ptr + s_base + v_col + od_d[None, :], mask=write_mask[:, None], other=0.0).to(tl.float32)
            tl.store(v_base_ptr + v_off + ev_d[None, :], ((vbe + dve) * scale_v).to(tl.bfloat16), mask=write_mask[:, None])
            tl.store(v_base_ptr + v_off + od_d[None, :], ((vbo + dvo) * scale_v).to(tl.bfloat16), mask=write_mask[:, None])


# ===========================================================================
# 3. Frontier Introspection & DeepSeek-V4 4-GPU Loader
# ===========================================================================


@dataclass
class FrontierKVProducerSpec:
    cache_idx: int          # index inside DynamicCache.layers
    decoder_idx: int
    n_q_heads: int
    n_kv_heads: int
    head_dim: int
    rot_dim: int
    rot_mode: str           # "leading_half" or "trailing_interleaved"
    rope_layer_type: Optional[str]
    is_mrope_3d: bool
    d_model: int
    has_k_norm: bool
    k_norm_weight: Optional[torch.Tensor]
    has_v_norm: bool
    k_eq_v_proj: bool       # Gemma-4 global layers: v_proj is None (both K and V come from k_proj, stored separately)
    shared_kv_storage: bool # DeepSeek-V4: K and V literally alias the same 512-dim tensor (`d_state = d_kv`)
    gated_q_proj: bool      # Qwen3.5: q_proj has 2 * n_q * head_dim rows (`[query | gate]`)
    compress_rate: int      # DeepSeek-V4 CSA (4) / HCA (128), else 0
    comp_has_norm: bool
    comp_norm_weight: Optional[torch.Tensor]
    consumer_decoder_indices: List[int]

    @property
    def d_kv(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def d_state(self) -> int:
        return self.d_kv if self.shared_kv_storage else (2 * self.d_kv)


@dataclass
class FrontierBackboneSpec:
    arch_family: str        # "qwen3", "qwen3_5", "gemma4", "deepseek_v4"
    text_model: nn.Module
    lm_head: nn.Module
    rotary_emb: nn.Module
    decoder_layers: nn.ModuleList
    kv_specs: List[FrontierKVProducerSpec]


def unwrap_frontier_backbone(model: nn.Module) -> Tuple[nn.Module, nn.Module]:
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        tm = model.model.language_model
        lh = getattr(model, "lm_head", getattr(model.model, "lm_head", None))
        return tm, lh
    if hasattr(model, "language_model"):
        lh = getattr(model.language_model, "lm_head", getattr(model, "lm_head", None))
        tm = getattr(model.language_model, "model", model.language_model)
        return tm, lh
    return model.model, model.lm_head


@torch.no_grad()
def _effective_rmsnorm_weight(norm_mod: Optional[nn.Module], dim: int) -> Optional[torch.Tensor]:
    """Evaluates `norm_mod(ones)` to extract exact per-channel gain (`w` or `1 + w` for ZeroCentered RMSNorm)."""
    if norm_mod is None:
        return None
    w_attr = getattr(norm_mod, "weight", None)
    if w_attr is not None and w_attr.device.type == "meta":
        return None
    dev = w_attr.device if isinstance(w_attr, torch.Tensor) else torch.device("cpu")
    dt = w_attr.dtype if isinstance(w_attr, torch.Tensor) else torch.float32
    try:
        out = norm_mod(torch.ones((1, dim), device=dev, dtype=torch.float32))
    except Exception:
        out = norm_mod(torch.ones((1, dim), device=dev, dtype=dt))
    return out.detach().float().reshape(-1).cpu().clone()


def introspect_frontier_backbone(model: nn.Module) -> FrontierBackboneSpec:
    tm, lh = unwrap_frontier_backbone(model)
    layers: nn.ModuleList = tm.layers
    rotary_emb: nn.Module = tm.rotary_emb
    cfg = tm.config
    cls_name = type(model).__name__.lower()

    if "deepseekv4" in cls_name:
        arch_family = "deepseek_v4"
    elif "qwen3_5" in cls_name:
        arch_family = "qwen3_5"
    elif "gemma4" in cls_name:
        arch_family = "gemma4"
    else:
        arch_family = "qwen3"

    layer_types = getattr(cfg, "layer_types", None)
    num_kv_shared = int(getattr(cfg, "num_kv_shared_layers", 0) or 0)
    total_layers = len(layers)
    first_shared = total_layers - num_kv_shared if num_kv_shared > 0 else total_layers

    kv_specs: List[FrontierKVProducerSpec] = []
    type_to_last_pos: Dict[str, int] = {}

    for l_idx, block in enumerate(layers):
        ltype = layer_types[l_idx] if layer_types is not None and l_idx < len(layer_types) else None
        if not hasattr(block, "self_attn"):
            # Hybrid linear_attention block (e.g. Qwen3.5 GatedDeltaNet): occupies slot l_idx in DynamicCache
            # as LinearAttentionLayer, produces no PagedAttention KV pages.
            continue

        attn = block.self_attn
        if ltype is None:
            ltype = getattr(attn, "layer_type", None)

        if arch_family == "deepseek_v4":
            rope_ltype = getattr(attn, "rope_layer_type", "main" if ltype == "sliding_attention" else "compress")
            h_dim = int(attn.head_dim)
            rot_dim = int(getattr(cfg, "qk_rope_head_dim", 64))
            d_model = int(attn.kv_proj.in_features)
            n_q = int(attn.num_heads)
            has_kn = hasattr(attn, "kv_norm") and attn.kv_norm is not None
            kn_w = _effective_rmsnorm_weight(attn.kv_norm, h_dim) if has_kn else None
            comp = getattr(attn, "compressor", None)
            c_rate = int(getattr(comp, "compress_rate", 0)) if comp is not None else 0
            c_has_n = bool(comp is not None and hasattr(comp, "kv_norm") and comp.kv_norm is not None)
            c_nw = _effective_rmsnorm_weight(comp.kv_norm, h_dim) if c_has_n else None
            kv_specs.append(
                FrontierKVProducerSpec(
                    cache_idx=l_idx,
                    decoder_idx=l_idx,
                    n_q_heads=n_q,
                    n_kv_heads=1,
                    head_dim=h_dim,
                    rot_dim=rot_dim,
                    rot_mode="trailing_interleaved",
                    rope_layer_type=rope_ltype,
                    is_mrope_3d=False,
                    d_model=d_model,
                    has_k_norm=has_kn,
                    k_norm_weight=kn_w,
                    has_v_norm=False,
                    k_eq_v_proj=True,
                    shared_kv_storage=True,
                    gated_q_proj=False,
                    compress_rate=c_rate,
                    comp_has_norm=c_has_n,
                    comp_norm_weight=c_nw,
                    consumer_decoder_indices=[l_idx],
                )
            )
            continue

        is_kv_shared = bool(getattr(attn, "is_kv_shared_layer", l_idx >= first_shared))
        has_k = hasattr(attn, "k_proj") and attn.k_proj is not None
        has_v = hasattr(attn, "v_proj") and attn.v_proj is not None

        if not is_kv_shared and has_k:
            k_out, d_model = attn.k_proj.weight.shape
            q_out = attn.q_proj.weight.shape[0]
            h_dim = int(getattr(attn, "head_dim", 128))
            n_kv = k_out // h_dim
            gated_q = arch_family == "qwen3_5"
            n_q = (q_out // (2 * h_dim)) if gated_q else (q_out // h_dim)
            is_mrope = arch_family == "qwen3_5"
            rope_ltype = ltype if arch_family == "gemma4" else None

            # Probe exact rotary_dim once from rotary_emb
            probe_dev = attn.k_proj.weight.device
            c_probe, _ = query_frontier_rope_fp32(
                rotary_emb,
                seq_len=8,
                head_dim=h_dim,
                device=probe_dev if probe_dev.type != "meta" else torch.device("cpu"),
                layer_type=rope_ltype,
                rot_mode="leading_half",
                is_mrope_3d=is_mrope,
            )
            rot_dim = int(c_probe.shape[-1])

            has_kn = hasattr(attn, "k_norm") and attn.k_norm is not None
            kn_w = _effective_rmsnorm_weight(attn.k_norm, h_dim) if has_kn else None
            has_vn = hasattr(attn, "v_norm") and attn.v_norm is not None

            # In Qwen3_5 DynamicCache, hybrid layers keep their own decoder_idx slot (`cache.layers[l_idx]`).
            # In Gemma-4 with KV sharing, non-shared layers occupy sequential indices, or `l_idx` when non-shared prefix.
            cache_idx = l_idx if arch_family == "qwen3_5" else len(kv_specs)
            spec_pos = len(kv_specs)
            kv_specs.append(
                FrontierKVProducerSpec(
                    cache_idx=cache_idx,
                    decoder_idx=l_idx,
                    n_q_heads=n_q,
                    n_kv_heads=n_kv,
                    head_dim=h_dim,
                    rot_dim=rot_dim,
                    rot_mode="leading_half",
                    rope_layer_type=rope_ltype,
                    is_mrope_3d=is_mrope,
                    d_model=d_model,
                    has_k_norm=has_kn,
                    k_norm_weight=kn_w,
                    has_v_norm=has_vn,
                    k_eq_v_proj=(not has_v),
                    shared_kv_storage=False,
                    gated_q_proj=gated_q,
                    compress_rate=0,
                    comp_has_norm=False,
                    comp_norm_weight=None,
                    consumer_decoder_indices=[l_idx],
                )
            )
            if ltype is not None:
                type_to_last_pos[ltype] = spec_pos
        else:
            src_cache = getattr(attn, "kv_shared_layer_index", None)
            if src_cache is not None and int(src_cache) < len(kv_specs):
                kv_specs[int(src_cache)].consumer_decoder_indices.append(l_idx)
            elif ltype is not None and ltype in type_to_last_pos:
                kv_specs[type_to_last_pos[ltype]].consumer_decoder_indices.append(l_idx)
            elif kv_specs:
                kv_specs[-1].consumer_decoder_indices.append(l_idx)

    return FrontierBackboneSpec(
        arch_family=arch_family,
        text_model=tm,
        lm_head=lh,
        rotary_emb=rotary_emb,
        decoder_layers=layers,
        kv_specs=kv_specs,
    )


def clone_hybrid_cache(cache: DynamicCache) -> DynamicCache:
    """Deep-clones standard, sliding-window, Qwen3.5 LinearAttention (tensor or dict), and DeepSeek-V4 CSA/HCA caches."""
    out = copy.copy(cache)
    new_layers = []
    for lyr in cache.layers:
        nl = copy.copy(lyr)
        if hasattr(lyr, "keys") and isinstance(lyr.keys, torch.Tensor):
            nl.keys = lyr.keys.clone()
            if hasattr(lyr, "values") and isinstance(lyr.values, torch.Tensor):
                nl.values = nl.keys if (lyr.values is lyr.keys) else lyr.values.clone()
        for dname in ("conv_states", "recurrent_states", "compressed_kv", "buffer_kv", "buffer_gate", "overlap_kv", "overlap_gate"):
            dobj = getattr(lyr, dname, None)
            if isinstance(dobj, torch.Tensor):
                setattr(nl, dname, dobj.clone())
            elif isinstance(dobj, dict):
                setattr(nl, dname, {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in dobj.items()})
        for mname in ("is_conv_states_initialized", "is_recurrent_states_initialized", "has_previous_state", "entry_count"):
            mobj = getattr(lyr, mname, None)
            if isinstance(mobj, dict):
                setattr(nl, mname, dict(mobj))
        new_layers.append(nl)
    out.layers = new_layers
    return out


# ===========================================================================
# 4. DeepSeek-V4-Flash Exact 4-GPU Packed-FP4 + BF16 Streaming Loader
# ===========================================================================


_FP4_LUT_CPU = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.bfloat16,
)


def _dequant_fp8_block128(weight_fp8: torch.Tensor, scale_ue8m0: torch.Tensor, dev: torch.device) -> torch.Tensor:
    w = weight_fp8.to(dev).float()
    s = scale_ue8m0.to(dev).float()
    out_d, in_d = w.shape
    w_blk = w.view(out_d // 128, 128, in_d // 128, 128) * s[:, None, :, None]
    return w_blk.reshape(out_d, in_d).to(torch.bfloat16).contiguous()


@torch.no_grad()
def _dequant_single_fp4_matrix(q_i8: torch.Tensor, s_e8: torch.Tensor, lut_bf16: torch.Tensor) -> torch.Tensor:
    """Dequantizes 2D (`[out, in//2]`) or batched 3D (`[E, out, in//2]`) packed FP4 + UE8M0 to BF16."""
    u8 = q_i8.view(torch.uint8)
    low = (u8 & 0x0F).long()
    high = (u8 >> 4).long()
    vals = torch.stack([lut_bf16[low], lut_bf16[high]], dim=-1).flatten(-2)
    sf = s_e8.to(torch.bfloat16)
    return (vals.unflatten(-1, (-1, 32)) * sf.unsqueeze(-1)).flatten(-2)


class PackedFP4DeepseekV4Experts(nn.Module):
    """Stores 256 routed experts in native packed FP4 (`int8`) + `float8_e8m0fnu` (~2.2 GB/layer)
    and batch-dequantizes ONLY active `hit` experts on-the-fly in BF16 (100% autograd-differentiable wrt input).
    """

    def __init__(self, num_experts: int, hidden_dim: int, intermediate_dim: int, act_fn, limit: float, dev: torch.device) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.act_fn = act_fn
        self.limit = limit
        self.register_buffer("lut", _FP4_LUT_CPU.to(dev), persistent=False)
        self.register_buffer("w1_q", torch.empty((num_experts, intermediate_dim, hidden_dim // 2), dtype=torch.int8, device=dev))
        self.register_buffer("w1_s", torch.empty((num_experts, intermediate_dim, hidden_dim // 32), dtype=torch.float8_e8m0fnu, device=dev))
        self.register_buffer("w3_q", torch.empty((num_experts, intermediate_dim, hidden_dim // 2), dtype=torch.int8, device=dev))
        self.register_buffer("w3_s", torch.empty((num_experts, intermediate_dim, hidden_dim // 32), dtype=torch.float8_e8m0fnu, device=dev))
        self.register_buffer("w2_q", torch.empty((num_experts, hidden_dim, intermediate_dim // 2), dtype=torch.int8, device=dev))
        self.register_buffer("w2_s", torch.empty((num_experts, hidden_dim, intermediate_dim // 32), dtype=torch.float8_e8m0fnu, device=dev))

    def _routed_forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        final = torch.zeros_like(hidden_states)
        with torch.no_grad():
            k_top = int(top_k_index.shape[1])
            flat_exp = top_k_index.reshape(-1)
            valid_pos = torch.nonzero(flat_exp < self.num_experts, as_tuple=False).squeeze(-1)
            if valid_pos.numel() == 0:
                return final
            v_exp = flat_exp[valid_pos]
            order = torch.argsort(v_exp)
            sorted_pos = valid_pos[order]
            sorted_exp = v_exp[order]
            uniq_exp, counts = torch.unique_consecutive(sorted_exp, return_counts=True)
            tok_all = torch.div(sorted_pos, k_top, rounding_mode="floor")
            kp_all = sorted_pos % k_top
            wgt_all = top_k_weights[tok_all, kp_all].unsqueeze(-1).to(hidden_states.dtype)
            c_list = counts.tolist()

        x_sorted = hidden_states[tok_all]
        out_chunks: List[torch.Tensor] = []
        n_uniq = len(c_list)
        tok_cursor = 0
        chunk_e = 16
        for cs in range(0, n_uniq, chunk_e):
            ce = min(n_uniq, cs + chunk_e)
            u_sub = uniq_exp[cs:ce]
            w1_b = _dequant_single_fp4_matrix(self.w1_q[u_sub], self.w1_s[u_sub], self.lut)
            w3_b = _dequant_single_fp4_matrix(self.w3_q[u_sub], self.w3_s[u_sub], self.lut)
            w2_b = _dequant_single_fp4_matrix(self.w2_q[u_sub], self.w2_s[u_sub], self.lut)
            for loc_i, cnt in enumerate(c_list[cs:ce]):
                x_e = x_sorted[tok_cursor : tok_cursor + cnt]
                w_e = wgt_all[tok_cursor : tok_cursor + cnt]
                tok_cursor += cnt
                gate = F.linear(x_e, w1_b[loc_i]).float()
                up = F.linear(x_e, w3_b[loc_i]).float()
                if self.limit > 0:
                    gate = gate.clamp(max=self.limit)
                    up = up.clamp(min=-self.limit, max=self.limit)
                cur = self.act_fn(gate) * up
                out_chunks.append(F.linear(cur.to(x_e.dtype), w2_b[loc_i]) * w_e)

        out_all = torch.cat(out_chunks, dim=0)
        final.index_add_(0, tok_all, out_all.to(final.dtype))
        return final

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled() and hidden_states.requires_grad:
            return torch.utils.checkpoint.checkpoint(
                self._routed_forward, hidden_states, top_k_index, top_k_weights, use_reentrant=False
            )
        return self._routed_forward(hidden_states, top_k_index, top_k_weights)


def _move_nested_to_device(obj: Any, dev: torch.device) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.to(dev) if obj.device != dev else obj
    if isinstance(obj, tuple):
        return tuple(_move_nested_to_device(x, dev) for x in obj)
    if isinstance(obj, list):
        return [_move_nested_to_device(x, dev) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_nested_to_device(v, dev) for k, v in obj.items()}
    return obj


def attach_pipeline_device_hooks(model: nn.Module, layer_devices: Dict[int, torch.device], tail_dev: torch.device) -> None:
    """Attaches lightweight autograd-transparent pre-hooks so multi-GPU pipeline execution handles
    arbitrary nested tuples/dicts (`mHC` 4-stream residuals + DeepSeek-V4 `position_embeddings` dicts).
    """
    tm, lh = unwrap_frontier_backbone(model)
    for l_idx, blk in enumerate(tm.layers):
        dev = layer_devices[l_idx]

        def _mk_blk_hk(d: torch.device):
            def _hk(_m, args, kwargs):
                return _move_nested_to_device(args, d), _move_nested_to_device(kwargs, d)
            return _hk

        blk.register_forward_pre_hook(_mk_blk_hk(dev), with_kwargs=True)

    for tail_mod in [getattr(tm, "hc_head", None), getattr(tm, "norm", None), lh]:
        if tail_mod is not None:
            def _mk_tail_hk(d: torch.device):
                def _hk(_m, args, kwargs):
                    return _move_nested_to_device(args, d), _move_nested_to_device(kwargs, d)
                return _hk
            tail_mod.register_forward_pre_hook(_mk_tail_hk(tail_dev), with_kwargs=True)


def load_deepseek_v4_flash_multigpu(ckpt_dir: str, gpu_indices: Optional[Sequence[int]] = None) -> Tuple[nn.Module, Any]:
    """Streams `/data/mhd-models/DeepSeek-V4-Flash-0731` across 3 or 4 H100 GPUs in ~35s with exact FP8/FP4 weights."""
    if gpu_indices is None:
        gpu_indices = list(range(torch.cuda.device_count()))
    devs = [torch.device(f"cuda:{i}") for i in gpu_indices]
    n_gpus = len(devs)

    tok = AutoTokenizer.from_pretrained(ckpt_dir, local_files_only=True, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(ckpt_dir, local_files_only=True, trust_remote_code=True)

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True, attn_implementation="eager")

    tm = model.model
    n_layers = len(tm.layers)
    layer_devs: Dict[int, torch.device] = {}
    for l_idx in range(n_layers):
        g_slot = min(n_gpus - 1, (l_idx * n_gpus) // n_layers)
        layer_devs[l_idx] = devs[g_slot]
    head_dev = devs[-1]
    emb_dev = devs[0]

    def _reinit_rotary(rot_mod, target_dev):
        try:
            rot_mod.__init__(cfg, device=target_dev)
        except TypeError:
            rot_mod.__init__(cfg)
            rot_mod.to(target_dev)

    # Materialize non-expert modules on their assigned devices and swap `experts` -> `PackedFP4DeepseekV4Experts`
    tm.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, device=emb_dev, dtype=torch.bfloat16)
    tm.rotary_emb.to_empty(device=emb_dev)
    # Reinitialize rotary_emb buffers cleanly on emb_dev
    _reinit_rotary(tm.rotary_emb, emb_dev)

    for l_idx, blk in enumerate(tm.layers):
        ldev = layer_devs[l_idx]
        old_exp = blk.mlp.experts
        act_fn = old_exp.act_fn
        limit = float(old_exp.limit)
        # Temporarily detach meta experts before materializing rest of block
        blk.mlp.experts = nn.Identity()
        blk.to_empty(device=ldev)
        blk.to(dtype=torch.bfloat16)
        # Restore float32 parameters for mHC & sinks & position_bias & router
        blk.self_attn.sinks = nn.Parameter(torch.zeros(cfg.num_attention_heads, device=ldev, dtype=torch.float32))
        for hc_name in ("attn_hc", "ffn_hc"):
            hc_mod = getattr(blk, hc_name)
            hc_mod.fn = nn.Parameter(torch.zeros_like(hc_mod.fn, device=ldev, dtype=torch.float32))
            hc_mod.base = nn.Parameter(torch.zeros_like(hc_mod.base, device=ldev, dtype=torch.float32))
            hc_mod.scale = nn.Parameter(torch.zeros_like(hc_mod.scale, device=ldev, dtype=torch.float32))
        if blk.self_attn.compressor is not None:
            comp = blk.self_attn.compressor
            comp.position_bias = nn.Parameter(torch.zeros_like(comp.position_bias, device=ldev, dtype=torch.float32))
            _reinit_rotary(comp.rotary_emb, ldev)
            if hasattr(comp, "indexer") and comp.indexer is not None:
                comp.indexer.position_bias = nn.Parameter(
                    torch.zeros_like(comp.indexer.position_bias, device=ldev, dtype=torch.float32)
                )
                _reinit_rotary(comp.indexer.rotary_emb, ldev)
        if hasattr(blk.mlp.gate, "tid2eid"):
            blk.mlp.gate.tid2eid = torch.zeros_like(blk.mlp.gate.tid2eid, device=ldev, dtype=torch.long)
        if hasattr(blk.mlp.gate, "e_score_correction_bias"):
            blk.mlp.gate.e_score_correction_bias = torch.zeros_like(
                blk.mlp.gate.e_score_correction_bias, device=ldev, dtype=torch.float32
            )
        blk.mlp.experts = PackedFP4DeepseekV4Experts(
            num_experts=cfg.n_routed_experts,
            hidden_dim=cfg.hidden_size,
            intermediate_dim=cfg.moe_intermediate_size,
            act_fn=act_fn,
            limit=limit,
            dev=ldev,
        )

    tm.norm.to_empty(device=head_dev)
    tm.norm.to(dtype=torch.bfloat16)
    tm.hc_head.to_empty(device=head_dev)
    tm.hc_head.hc_fn = nn.Parameter(torch.zeros_like(tm.hc_head.hc_fn, device=head_dev, dtype=torch.float32))
    tm.hc_head.hc_base = nn.Parameter(torch.zeros_like(tm.hc_head.hc_base, device=head_dev, dtype=torch.float32))
    tm.hc_head.hc_scale = nn.Parameter(torch.zeros_like(tm.hc_head.hc_scale, device=head_dev, dtype=torch.float32))
    model.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False, device=head_dev, dtype=torch.bfloat16)

    # Stream shards sequentially; buffer any FP8 weight whose `.scale` lives in a neighbor shard
    idx_data = json.loads(open(os.path.join(ckpt_dir, "model.safetensors.index.json")).read())
    wm: Dict[str, str] = idx_data["weight_map"]
    shard_to_keys: Dict[str, List[str]] = defaultdict(list)
    for k, sf in wm.items():
        if k.startswith("mtp."):
            continue
        shard_to_keys[sf].append(k)

    pending_fp8: Dict[str, torch.Tensor] = {}

    def _assign_non_expert(hf_layer_or_root, subkey: str, tensor: torch.Tensor, dev: torch.device) -> None:
        with torch.no_grad():
            if subkey == "embed.weight":
                tm.embed_tokens.weight.copy_(tensor.to(device=emb_dev, dtype=torch.bfloat16))
            elif subkey == "norm.weight":
                tm.norm.weight.copy_(tensor.to(device=head_dev, dtype=torch.bfloat16))
            elif subkey == "head.weight":
                model.lm_head.weight.copy_(tensor.to(device=head_dev, dtype=torch.bfloat16))
            elif subkey == "hc_head_fn":
                tm.hc_head.hc_fn.copy_(tensor.to(device=head_dev, dtype=torch.float32))
            elif subkey == "hc_head_base":
                tm.hc_head.hc_base.copy_(tensor.to(device=head_dev, dtype=torch.float32))
            elif subkey == "hc_head_scale":
                tm.hc_head.hc_scale.copy_(tensor.to(device=head_dev, dtype=torch.float32))
            else:
                blk = hf_layer_or_root
                mapping_bf16 = {
                    "attn_norm.weight": blk.input_layernorm.weight,
                    "ffn_norm.weight": blk.post_attention_layernorm.weight,
                    "attn.wq_a.weight": blk.self_attn.q_a_proj.weight,
                    "attn.q_norm.weight": blk.self_attn.q_a_norm.weight,
                    "attn.wq_b.weight": blk.self_attn.q_b_proj.weight,
                    "attn.wkv.weight": blk.self_attn.kv_proj.weight,
                    "attn.kv_norm.weight": blk.self_attn.kv_norm.weight,
                    "attn.wo_a.weight": blk.self_attn.o_a_proj.weight,
                    "attn.wo_b.weight": blk.self_attn.o_b_proj.weight,
                    "ffn.gate.weight": blk.mlp.gate.weight,
                    "ffn.shared_experts.w1.weight": blk.mlp.shared_experts.gate_proj.weight,
                    "ffn.shared_experts.w3.weight": blk.mlp.shared_experts.up_proj.weight,
                    "ffn.shared_experts.w2.weight": blk.mlp.shared_experts.down_proj.weight,
                }
                if subkey in mapping_bf16:
                    tgt = mapping_bf16[subkey]
                    tgt.copy_(tensor.to(device=dev, dtype=tgt.dtype))
                    return
                mapping_f32 = {
                    "attn.attn_sink": blk.self_attn.sinks,
                    "hc_attn_fn": blk.attn_hc.fn,
                    "hc_attn_base": blk.attn_hc.base,
                    "hc_attn_scale": blk.attn_hc.scale,
                    "hc_ffn_fn": blk.ffn_hc.fn,
                    "hc_ffn_base": blk.ffn_hc.base,
                    "hc_ffn_scale": blk.ffn_hc.scale,
                }
                if subkey in mapping_f32:
                    mapping_f32[subkey].copy_(tensor.to(device=dev, dtype=torch.float32))
                    return
                if subkey == "ffn.gate.tid2eid":
                    blk.mlp.gate.tid2eid.copy_(tensor.to(device=dev, dtype=torch.long))
                    return
                if subkey == "ffn.gate.bias":
                    blk.mlp.gate.e_score_correction_bias.copy_(tensor.to(device=dev, dtype=torch.float32))
                    return
                comp = blk.self_attn.compressor
                if comp is not None:
                    comp_map = {
                        "attn.compressor.ape": (comp.position_bias, torch.float32),
                        "attn.compressor.norm.weight": (comp.kv_norm.weight, torch.bfloat16),
                        "attn.compressor.wkv.weight": (comp.kv_proj.weight, torch.bfloat16),
                        "attn.compressor.wgate.weight": (comp.gate_proj.weight, torch.bfloat16),
                    }
                    if subkey in comp_map:
                        tgt, dt = comp_map[subkey]
                        tgt.copy_(tensor.to(device=dev, dtype=dt))
                        return
                    if hasattr(comp, "indexer") and comp.indexer is not None:
                        idxr = comp.indexer
                        w_proj = idxr.scorer.weights_proj.weight if hasattr(idxr, "scorer") else idxr.weights_proj.weight
                        idx_map = {
                            "attn.indexer.compressor.ape": (idxr.position_bias, torch.float32),
                            "attn.indexer.compressor.norm.weight": (idxr.kv_norm.weight, torch.bfloat16),
                            "attn.indexer.compressor.wkv.weight": (idxr.kv_proj.weight, torch.bfloat16),
                            "attn.indexer.compressor.wgate.weight": (idxr.gate_proj.weight, torch.bfloat16),
                            "attn.indexer.wq_b.weight": (idxr.q_b_proj.weight, torch.bfloat16),
                            "attn.indexer.weights_proj.weight": (w_proj, torch.bfloat16),
                        }
                        if subkey in idx_map:
                            tgt, dt = idx_map[subkey]
                            tgt.copy_(tensor.to(device=dev, dtype=dt))
                            return
                raise KeyError(f"Unhandled DeepSeek-V4 checkpoint key: {subkey}")

    with torch.no_grad():
        for sf_name in sorted(shard_to_keys.keys()):
            sf_path = os.path.join(ckpt_dir, sf_name)
            with safe_open(sf_path, framework="pt", device="cpu") as f:
                for k in shard_to_keys[sf_name]:
                    t = f.get_tensor(k)
                    if not k.startswith("layers."):
                        _assign_non_expert(None, k, t, head_dev)
                        continue
                    parts = k.split(".", 2)
                    l_idx = int(parts[1])
                    if l_idx >= n_layers:
                        continue
                    sub = parts[2]
                    ldev = layer_devs[l_idx]
                    blk = tm.layers[l_idx]

                    if sub.startswith("ffn.experts."):
                        # ffn.experts.{e}.{w1|w2|w3}.{weight|scale}
                        eparts = sub.split(".")
                        e_idx = int(eparts[2])
                        w_tag = eparts[3]
                        kind_tag = eparts[4]
                        exp_mod: PackedFP4DeepseekV4Experts = blk.mlp.experts  # type: ignore[assignment]
                        buf = getattr(exp_mod, f"{w_tag}_{'q' if kind_tag == 'weight' else 's'}")
                        buf[e_idx].copy_(t.to(device=ldev))
                        continue

                    # Non-expert FP8 weight + UE8M0 scale pair
                    if sub.endswith(".scale") and (k[:-6] + ".weight") in wm:
                        base_k = k[:-6]
                        if base_k in pending_fp8:
                            w_fp8 = pending_fp8.pop(base_k)
                            deq = _dequant_fp8_block128(w_fp8, t, ldev)
                            _assign_non_expert(blk, sub[:-6] + ".weight", deq, ldev)
                        else:
                            pending_fp8[k] = t
                        continue
                    if sub.endswith(".weight") and (k[:-7] + ".scale") in wm:
                        sc_k = k[:-7] + ".scale"
                        base_k = k[:-7]
                        if sc_k in pending_fp8:
                            sc_t = pending_fp8.pop(sc_k)
                            deq = _dequant_fp8_block128(t, sc_t, ldev)
                            _assign_non_expert(blk, sub, deq, ldev)
                        else:
                            pending_fp8[base_k] = t
                        continue

                    _assign_non_expert(blk, sub, t, ldev)

    if pending_fp8:
        raise RuntimeError(f"Unpaired FP8 weights remaining: {list(pending_fp8.keys())[:5]}")

    # Workaround transformers 5.8.0 DeepseekV4Model.forward ordering bug (`return_cache` captured before DynamicCache init)
    _orig_tm_fwd = tm.forward
    def _patched_tm_fwd(*args, **kwargs):
        if kwargs.get("use_cache", False) and kwargs.get("past_key_values", None) is None:
            kwargs["past_key_values"] = DynamicCache(config=tm.config)
        return _orig_tm_fwd(*args, **kwargs)
    tm.forward = _patched_tm_fwd

    attach_pipeline_device_hooks(model, layer_devs, head_dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


# ===========================================================================
# 5. FrontierEvoKVManager & Multi-Device Fused Patch Engine
# ===========================================================================


@dataclass
class FrontierLayerPatchOp:
    spec_idx: int
    cache_idx: int
    device: torch.device
    n_kv_heads: int
    head_dim: int
    rot_dim: int
    rot_mode: str
    rope_layer_type: Optional[str]
    is_mrope_3d: bool
    has_k_norm: bool
    k_norm_weight: Optional[torch.Tensor]
    has_v_norm: bool
    shared_kv_storage: bool
    L_patch: torch.Tensor   # [d_state, R_tot] bf16 on `device`
    R_patch: torch.Tensor   # [R_tot, d_state] bf16 on `device`
    scale: float = 1.0
    beta_scale: Optional[float] = None
    local_rank: int = 0
    # Optional DeepSeek-V4 CSA/HCA compressed KV patch (`[512, R_c]` -> `[R_c, 512]`)
    compress_rate: int = 0
    comp_has_norm: bool = False
    comp_norm_weight: Optional[torch.Tensor] = None
    L_comp: Optional[torch.Tensor] = None
    R_comp: Optional[torch.Tensor] = None

    def negated(self) -> "FrontierLayerPatchOp":
        return FrontierLayerPatchOp(
            spec_idx=self.spec_idx,
            cache_idx=self.cache_idx,
            device=self.device,
            n_kv_heads=self.n_kv_heads,
            head_dim=self.head_dim,
            rot_dim=self.rot_dim,
            rot_mode=self.rot_mode,
            rope_layer_type=self.rope_layer_type,
            is_mrope_3d=self.is_mrope_3d,
            has_k_norm=self.has_k_norm,
            k_norm_weight=self.k_norm_weight,
            has_v_norm=self.has_v_norm,
            shared_kv_storage=self.shared_kv_storage,
            L_patch=(-self.L_patch).clone(),
            R_patch=self.R_patch.clone(),
            scale=self.scale,
            beta_scale=self.beta_scale,
            local_rank=self.local_rank,
            compress_rate=self.compress_rate,
            comp_has_norm=self.comp_has_norm,
            comp_norm_weight=self.comp_norm_weight,
            L_comp=(-self.L_comp).clone() if self.L_comp is not None else None,
            R_comp=self.R_comp.clone() if self.R_comp is not None else None,
        )


@dataclass
class FrontierPatchPlan:
    slot_name: str
    operators: List[FrontierLayerPatchOp]


@dataclass
class FrontierCompiledGroup:
    device: torch.device
    cache_indices: List[int]
    n_kv_heads: int
    head_dim: int
    rot_dim: int
    rot_mode_id: int
    rot_mode: str
    rope_layer_type: Optional[str]
    is_mrope_3d: bool
    has_k_norm: bool
    has_v_norm: bool
    shared_kv: bool
    rank_max: int
    L_batched: torch.Tensor
    R_batched: torch.Tensor
    kn_inv_weights: torch.Tensor
    layer_active: torch.Tensor
    any_active: bool = True


@dataclass
class FrontierSparsePool:
    block_size: int
    k_pools: List[torch.Tensor]
    v_pools: List[Optional[torch.Tensor]]


class FrontierFusedSparsePagedEngine:
    """Multi-GPU, Partial-RoPE, and Shared-KV Triton Sparse-Page Patch Engine."""

    def __init__(self, spec: FrontierBackboneSpec, plan: FrontierPatchPlan, max_rope_len: int = 16384) -> None:
        self.spec = spec
        self.plan = plan
        self.groups: List[FrontierCompiledGroup] = []
        self._rope_cache: Dict[Tuple[str, int, int, str, Optional[str], bool], Tuple[torch.Tensor, torch.Tensor]] = {}
        self.update_plan(plan)
        self.ensure_rope_len(min(max_rope_len, 4096))

    @torch.no_grad()
    def update_plan(self, plan: FrontierPatchPlan) -> None:
        self.plan = plan
        bucket: Dict[Tuple, List[FrontierLayerPatchOp]] = defaultdict(list)
        for op in plan.operators:
            key = (
                str(op.device),
                op.n_kv_heads,
                op.head_dim,
                op.rot_dim,
                op.rot_mode,
                op.rope_layer_type,
                op.is_mrope_3d,
                op.has_k_norm,
                op.has_v_norm,
                op.shared_kv_storage,
            )
            bucket[key].append(op)

        new_groups: List[FrontierCompiledGroup] = []
        for key, ops in bucket.items():
            _, n_kv, hd, rd, rmode, rltype, mrope, has_kn, has_vn, sh_kv = key
            dev = ops[0].device
            d_st = (n_kv * hd) if sh_kv else (2 * n_kv * hd)
            def _eff_cols(op_item: FrontierLayerPatchOp) -> int:
                ri_tot = op_item.L_patch.shape[1]
                if ri_tot == 0:
                    return 0
                a_sc = float(op_item.scale)
                if op_item.beta_scale is None:
                    return ri_tot if abs(a_sc) >= 1e-8 else 0
                b_sc = float(op_item.beta_scale)
                rl = min(max(0, op_item.local_rank), ri_tot)
                has_a = (rl > 0) and (abs(a_sc) >= 1e-8)
                has_b = (ri_tot > rl) and (abs(b_sc) >= 1e-8)
                return (rl if has_a else 0) + ((ri_tot - rl) if has_b else 0)

            r_max = max(max(1, _eff_cols(op)) for op in ops)
            Lg = len(ops)
            L_b = torch.zeros((Lg, d_st, r_max), device=dev, dtype=torch.bfloat16)
            R_b = torch.zeros((Lg, r_max, d_st), device=dev, dtype=torch.bfloat16)
            kn_list = []
            c_idx_list = []
            act_flags = []
            for i, op in enumerate(ops):
                c_idx_list.append(op.cache_idx)
                ri = op.L_patch.shape[1]
                if op.beta_scale is None:
                    is_nz = (ri > 0) and (abs(float(op.scale)) >= 1e-8)
                    act_flags.append(1 if is_nz else 0)
                    if is_nz:
                        L_b[i, :, :ri] = op.L_patch.to(device=dev, dtype=torch.bfloat16)
                        R_b[i, :ri, :] = (float(op.scale) * op.R_patch.float()).to(device=dev, dtype=torch.bfloat16)
                else:
                    a_sc = float(op.scale)
                    b_sc = float(op.beta_scale)
                    rl = min(max(0, op.local_rank), ri)
                    has_a = (rl > 0) and (abs(a_sc) >= 1e-8)
                    has_b = (ri > rl) and (abs(b_sc) >= 1e-8)
                    is_nz = has_a or has_b
                    act_flags.append(1 if is_nz else 0)
                    col_cur = 0
                    if has_a:
                        L_b[i, :, :rl] = op.L_patch[:, :rl].to(device=dev, dtype=torch.bfloat16)
                        R_b[i, :rl, :] = (a_sc * op.R_patch[:rl, :].float()).to(device=dev, dtype=torch.bfloat16)
                        col_cur = rl
                    if has_b:
                        nb_c = ri - rl
                        L_b[i, :, col_cur : col_cur + nb_c] = op.L_patch[:, rl:ri].to(device=dev, dtype=torch.bfloat16)
                        R_b[i, col_cur : col_cur + nb_c, :] = (b_sc * op.R_patch[rl:ri, :].float()).to(device=dev, dtype=torch.bfloat16)
                if has_kn:
                    kn_list.append(compute_regularized_knorm_inv(op.k_norm_weight, hd, dev))
                else:
                    kn_list.append(torch.ones(hd, device=dev, dtype=torch.float32))

            new_groups.append(
                FrontierCompiledGroup(
                    device=dev,
                    cache_indices=c_idx_list,
                    n_kv_heads=n_kv,
                    head_dim=hd,
                    rot_dim=rd,
                    rot_mode_id=1 if rmode == "trailing_interleaved" else 0,
                    rot_mode=rmode,
                    rope_layer_type=rltype,
                    is_mrope_3d=mrope,
                    has_k_norm=has_kn,
                    has_v_norm=has_vn,
                    shared_kv=sh_kv,
                    rank_max=r_max,
                    L_batched=L_b.contiguous(),
                    R_batched=R_b.contiguous(),
                    kn_inv_weights=torch.stack(kn_list, dim=0).contiguous(),
                    layer_active=torch.tensor(act_flags, device=dev, dtype=torch.int32).contiguous(),
                    any_active=any(f == 1 for f in act_flags),
                )
            )
        self.groups = new_groups

    @torch.no_grad()
    def ensure_rope_len(self, seq_len: int) -> None:
        for grp in self.groups:
            rkey = (str(grp.device), grp.head_dim, grp.rot_dim, grp.rot_mode, grp.rope_layer_type, grp.is_mrope_3d)
            cur = self._rope_cache.get(rkey)
            if cur is None or cur[0].shape[0] < seq_len:
                t_len = max(seq_len, 4096)
                c, s = query_frontier_rope_fp32(
                    self.spec.rotary_emb,
                    t_len,
                    grp.head_dim,
                    grp.device,
                    layer_type=grp.rope_layer_type,
                    rot_mode=grp.rot_mode,
                    is_mrope_3d=grp.is_mrope_3d,
                )
                self._rope_cache[rkey] = (c[0, 0].contiguous(), s[0, 0].contiguous())

    @torch.no_grad()
    def allocate_pool(self, num_blocks: int, block_size: int = 16) -> FrontierSparsePool:
        kp, vp = [], []
        for grp in self.groups:
            shape = (num_blocks, len(grp.cache_indices), block_size, grp.n_kv_heads, grp.head_dim)
            kp.append(torch.empty(shape, device=grp.device, dtype=torch.bfloat16))
            vp.append(None if grp.shared_kv else torch.empty(shape, device=grp.device, dtype=torch.bfloat16))
        return FrontierSparsePool(block_size=block_size, k_pools=kp, v_pools=vp)

    @staticmethod
    def build_sparse_dispatch_metadata(
        block_tables: torch.Tensor,
        seq_lens: Sequence[int],
        active_logical_blocks_per_seq: Sequence[Sequence[int]],
        block_size: int = 16,
        pos_offsets: Optional[Sequence[int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        dev = block_tables.device
        phys_list, pos_list, vlen_list = [], [], []
        max_pos = 1
        for b_seq, act_blks in enumerate(active_logical_blocks_per_seq):
            T = int(seq_lens[b_seq])
            p_off = int(pos_offsets[b_seq]) if pos_offsets is not None else 0
            max_pos = max(max_pos, p_off + T)
            bt_row = block_tables[b_seq]
            for lb in act_blks:
                s = lb * block_size
                if s >= T:
                    continue
                phys_list.append(int(bt_row[lb].item()))
                pos_list.append(p_off + s)
                vlen_list.append(min(block_size, T - s))
        if not phys_list:
            z = torch.empty(0, device=dev, dtype=torch.int32)
            return z, z, z, max_pos
        return (
            torch.tensor(phys_list, device=dev, dtype=torch.int32),
            torch.tensor(pos_list, device=dev, dtype=torch.int32),
            torch.tensor(vlen_list, device=dev, dtype=torch.int32),
            max_pos,
        )

    @torch.no_grad()
    def patch_sparse_pages(
        self,
        pool: FrontierSparsePool,
        act_phys_ids: torch.Tensor,
        act_log_pos: torch.Tensor,
        act_valid_len: torch.Tensor,
        max_pos: int,
        dst_phys_ids: Optional[torch.Tensor] = None,
        workspace_arenas: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> None:
        N_act = int(act_phys_ids.numel())
        if N_act == 0:
            return
        if workspace_arenas is None and N_act > 1024:
            for sb in range(0, N_act, 1024):
                eb = min(N_act, sb + 1024)
                d_sub = dst_phys_ids[sb:eb] if dst_phys_ids is not None else None
                self.patch_sparse_pages(
                    pool, act_phys_ids[sb:eb], act_log_pos[sb:eb], act_valid_len[sb:eb], max_pos, dst_phys_ids=d_sub
                )
            return

        self.ensure_rope_len(max_pos)
        bs = pool.block_size
        M_act = N_act * bs

        for g_idx, grp in enumerate(self.groups):
            if (not grp.any_active) and (dst_phys_ids is None):
                continue
            dev = grp.device
            with torch.cuda.device(dev):
                ap = act_phys_ids.to(dev)
                apos = act_log_pos.to(dev)
                avl = act_valid_len.to(dev)
                dids = dst_phys_ids.to(dev) if dst_phys_ids is not None else ap

                Lg = len(grp.cache_indices)
                d_st = (grp.n_kv_heads * grp.head_dim) if grp.shared_kv else (2 * grp.n_kv_heads * grp.head_dim)
                rkey = (str(dev), grp.head_dim, grp.rot_dim, grp.rot_mode, grp.rope_layer_type, grp.is_mrope_3d)
                cos_t, sin_t = self._rope_cache[rkey]
                kp = pool.k_pools[g_idx]
                vp = kp if grp.shared_kv else pool.v_pools[g_idx]
                assert vp is not None

                if workspace_arenas is not None and str(dev) in workspace_arenas:
                    arena_t = workspace_arenas[str(dev)]
                    wa_s, wa_z = arena_t[0], arena_t[1]
                    s_unroped = wa_s[: Lg * M_act * d_st].view(Lg, M_act, d_st)
                    z_lat = wa_z[: Lg * M_act * grp.rank_max].view(Lg, M_act, grp.rank_max)
                    delta_s = arena_t[2][: Lg * M_act * d_st].view(Lg, M_act, d_st) if len(arena_t) >= 3 else None
                else:
                    s_unroped = torch.zeros((Lg, M_act, d_st), device=dev, dtype=torch.bfloat16)
                    z_lat = None
                    delta_s = None

                pass_d = grp.head_dim - grp.rot_dim
                pass_chunk = min(64, grp.head_dim)
                n_pass_chunks = pass_d // pass_chunk
                half_rot = max(1, grp.rot_dim // 2)

                grid = (N_act, Lg * grp.n_kv_heads)
                _frontier_gather_unrope_kernel[grid](
                    kp,
                    vp,
                    ap,
                    apos,
                    avl,
                    cos_t,
                    sin_t,
                    s_unroped,
                    N_act,
                    kp.stride(0),
                    kp.stride(1),
                    kp.stride(2),
                    kp.stride(3),
                    cos_t.stride(0),
                    s_unroped.stride(0),
                    s_unroped.stride(1),
                    H_KV=grp.n_kv_heads,
                    D_H=grp.head_dim,
                    ROT_D=grp.rot_dim,
                    HALF_ROT=half_rot,
                    PASS_CHUNK=pass_chunk,
                    N_PASS_CHUNKS=n_pass_chunks,
                    ROT_MODE=grp.rot_mode_id,
                    SHARED_KV=grp.shared_kv,
                    BLOCK_SIZE=bs,
                )

                if z_lat is not None:
                    torch.bmm(s_unroped, grp.L_batched, out=z_lat)
                else:
                    z_lat = torch.bmm(s_unroped, grp.L_batched)
                if delta_s is not None:
                    torch.bmm(z_lat, grp.R_batched, out=delta_s)
                else:
                    torch.bmm(z_lat, grp.R_batched, out=s_unroped)
                    delta_s = s_unroped

                _frontier_epilogue_scatter_kernel[grid](
                    ap,
                    delta_s,
                    grp.layer_active,
                    grp.kn_inv_weights,
                    cos_t,
                    sin_t,
                    dids,
                    apos,
                    avl,
                    kp,
                    vp,
                    N_act,
                    delta_s.stride(0),
                    delta_s.stride(1),
                    grp.kn_inv_weights.stride(0),
                    cos_t.stride(0),
                    kp.stride(0),
                    kp.stride(1),
                    kp.stride(2),
                    kp.stride(3),
                    H_KV=grp.n_kv_heads,
                    D_H=grp.head_dim,
                    ROT_D=grp.rot_dim,
                    HALF_ROT=half_rot,
                    PASS_CHUNK=pass_chunk,
                    N_PASS_CHUNKS=n_pass_chunks,
                    ROT_MODE=grp.rot_mode_id,
                    SHARED_KV=grp.shared_kv,
                    BLOCK_SIZE=bs,
                    HAS_K_NORM=grp.has_k_norm,
                    HAS_V_NORM=grp.has_v_norm,
                )

    @torch.no_grad()
    def apply_to_hybrid_cache(
        self,
        base_cache: DynamicCache,
        mask: BlockActivityMask,
        total_seq_len: int,
        in_place: bool = False,
    ) -> DynamicCache:
        """Applies compiled Triton sparse-page patching onto active PagedAttention blocks of `base_cache`
        (handling sliding-window offset `pos_offset = T - L_k`, Qwen3.5 hybrid layers, and DeepSeek-V4 CSA/HCA).
        """
        out = base_cache if in_place else clone_hybrid_cache(base_cache)
        if len(mask.active_block_indices) == 0:
            return out

        bs = mask.block_size
        # 1. Patch all sliding / full KV layers via compiled Triton groups
        for g_idx, grp in enumerate(self.groups):
            if not grp.any_active:
                continue
            dev = grp.device
            with torch.cuda.device(dev):
                sample_lyr = out.layers[grp.cache_indices[0]]
                L_k = int(sample_lyr.keys.shape[2])
                pos_off = max(0, total_seq_len - L_k)
                n_blk_l = (L_k + bs - 1) // bs

                if pos_off == 0:
                    act_local = [b for b in mask.active_block_indices if b * bs < L_k]
                else:
                    # Sliding window covers `[pos_off, total_seq_len)`: map active logical blocks into local window blocks
                    act_set = set(mask.active_block_indices)
                    act_local = [
                        lb for lb in range(n_blk_l)
                        if ((pos_off + lb * bs) // bs in act_set) or ((pos_off + min(L_k - 1, (lb + 1) * bs - 1)) // bs in act_set)
                    ]
                if not act_local:
                    continue

                Lg_full = len(grp.cache_indices)
                N_act_l = len(act_local)
                bt = torch.arange(n_blk_l, device=dev, dtype=torch.int32).unsqueeze(0)
                _, apos_all, avl_all, mp = self.build_sparse_dispatch_metadata(bt, [L_k], [act_local], bs, pos_offsets=[pos_off])
                self.ensure_rope_len(mp)
                act_loc_all = torch.tensor(act_local, device=dev, dtype=torch.int32)

                # Ensure contiguous inner-dimension bfloat16 tensors for direct 64-bit pointer-array Triton access
                k_ptr_list, v_ptr_list = [], []
                k_sh_list, k_st_list, v_sh_list, v_st_list = [], [], [], []
                for c_idx in grp.cache_indices:
                    lyr_c = out.layers[c_idx]
                    if lyr_c.keys.dtype != torch.bfloat16 or lyr_c.keys.stride(-1) != 1:
                        lyr_c.keys = lyr_c.keys.to(torch.bfloat16).contiguous()
                        if grp.shared_kv:
                            lyr_c.values = lyr_c.keys
                    k_ptr_list.append(int(lyr_c.keys.data_ptr()))
                    k_sh_list.append(int(lyr_c.keys.stride(1)))
                    k_st_list.append(int(lyr_c.keys.stride(2)))
                    if grp.shared_kv:
                        v_ptr_list.append(int(lyr_c.keys.data_ptr()))
                        v_sh_list.append(int(lyr_c.keys.stride(1)))
                        v_st_list.append(int(lyr_c.keys.stride(2)))
                    else:
                        if lyr_c.values.dtype != torch.bfloat16 or lyr_c.values.stride(-1) != 1:
                            lyr_c.values = lyr_c.values.to(torch.bfloat16).contiguous()
                        v_ptr_list.append(int(lyr_c.values.data_ptr()))
                        v_sh_list.append(int(lyr_c.values.stride(1)))
                        v_st_list.append(int(lyr_c.values.stride(2)))

                k_ptrs_t = torch.tensor(k_ptr_list, device=dev, dtype=torch.int64)
                v_ptrs_t = torch.tensor(v_ptr_list, device=dev, dtype=torch.int64)
                k_sh_t = torch.tensor(k_sh_list, device=dev, dtype=torch.int64)
                k_st_t = torch.tensor(k_st_list, device=dev, dtype=torch.int64)
                v_sh_t = torch.tensor(v_sh_list, device=dev, dtype=torch.int64)
                v_st_t = torch.tensor(v_st_list, device=dev, dtype=torch.int64)

                d_st = (grp.n_kv_heads * grp.head_dim) if grp.shared_kv else (2 * grp.n_kv_heads * grp.head_dim)
                rkey = (str(dev), grp.head_dim, grp.rot_dim, grp.rot_mode, grp.rope_layer_type, grp.is_mrope_3d)
                cos_t, sin_t = self._rope_cache[rkey]
                pass_d = grp.head_dim - grp.rot_dim
                pass_chunk = min(64, grp.head_dim)
                n_pass_chunks = pass_d // pass_chunk
                half_rot = max(1, grp.rot_dim // 2)

                blk_chunk = int(os.environ.get("LTKV_WRITEBACK_CHUNK", "1024"))
                for b_start in range(0, N_act_l, blk_chunk):
                    b_end = min(N_act_l, b_start + blk_chunk)
                    n_sub_b = b_end - b_start
                    m_sub = n_sub_b * bs
                    loc_sub = act_loc_all[b_start:b_end]
                    apos_sub = apos_all[b_start:b_end]
                    avl_sub = avl_all[b_start:b_end]

                    s_unroped = torch.zeros((Lg_full, m_sub, d_st), device=dev, dtype=torch.bfloat16)
                    grid_dc = (n_sub_b, Lg_full * grp.n_kv_heads)
                    _dcache_gather_unrope_kernel[grid_dc](
                        k_ptrs_t,
                        v_ptrs_t,
                        k_sh_t,
                        k_st_t,
                        v_sh_t,
                        v_st_t,
                        loc_sub,
                        apos_sub,
                        avl_sub,
                        cos_t,
                        sin_t,
                        s_unroped,
                        n_sub_b,
                        cos_t.stride(0),
                        s_unroped.stride(0),
                        s_unroped.stride(1),
                        H_KV=grp.n_kv_heads,
                        D_H=grp.head_dim,
                        ROT_D=grp.rot_dim,
                        HALF_ROT=half_rot,
                        PASS_CHUNK=pass_chunk,
                        N_PASS_CHUNKS=n_pass_chunks,
                        ROT_MODE=grp.rot_mode_id,
                        SHARED_KV=grp.shared_kv,
                        BLOCK_SIZE=bs,
                    )
                    z_lat = torch.bmm(s_unroped, grp.L_batched)
                    torch.bmm(z_lat, grp.R_batched, out=s_unroped)
                    del z_lat
                    _dcache_epilogue_scatter_kernel[grid_dc](
                        loc_sub,
                        s_unroped,
                        grp.layer_active,
                        grp.kn_inv_weights,
                        cos_t,
                        sin_t,
                        apos_sub,
                        avl_sub,
                        k_ptrs_t,
                        v_ptrs_t,
                        k_sh_t,
                        k_st_t,
                        v_sh_t,
                        v_st_t,
                        n_sub_b,
                        s_unroped.stride(0),
                        s_unroped.stride(1),
                        grp.kn_inv_weights.stride(0),
                        cos_t.stride(0),
                        H_KV=grp.n_kv_heads,
                        D_H=grp.head_dim,
                        ROT_D=grp.rot_dim,
                        HALF_ROT=half_rot,
                        PASS_CHUNK=pass_chunk,
                        N_PASS_CHUNKS=n_pass_chunks,
                        ROT_MODE=grp.rot_mode_id,
                        SHARED_KV=grp.shared_kv,
                        BLOCK_SIZE=bs,
                        HAS_K_NORM=grp.has_k_norm,
                        HAS_V_NORM=grp.has_v_norm,
                    )
                    del s_unroped

        # 2. For DeepSeek-V4 CSA/HCA layers, patch active unshielded compressed KV entries in-place
        act_block_set = set(mask.active_block_indices)
        for op in self.plan.operators:
            if op.compress_rate <= 0 or op.L_comp is None or op.R_comp is None or op.scale == 0.0:
                continue
            lyr = out.layers[op.cache_idx]
            ckv_dict = getattr(lyr, "compressed_kv", None)
            if not isinstance(ckv_dict, dict) or ckv_dict.get("compressor") is None:
                continue
            ckv = ckv_dict["compressor"]  # [1, N_win, 512]
            N_win = int(ckv.shape[1])
            if N_win == 0:
                continue
            rc = op.compress_rate
            # Active compressed windows: window w covers `[w*rc, (w+1)*rc)`
            act_w = [
                w for w in range(N_win)
                if any((pos // bs) in act_block_set for pos in range(w * rc, min(total_seq_len, (w + 1) * rc), min(rc, bs)))
            ]
            if not act_w:
                continue
            dev = ckv.device
            w_idx = torch.tensor(act_w, device=dev, dtype=torch.long)
            pos_w = (w_idx * rc).unsqueeze(0)  # [1, N_act_w]
            cos_w, sin_w = query_frontier_rope_fp32(
                self.spec.rotary_emb,
                seq_len=int(pos_w.max().item()) + 1,
                head_dim=op.head_dim,
                device=dev,
                layer_type=op.rope_layer_type,
                rot_mode=op.rot_mode,
                position_ids_override=pos_w,
            )  # [1, 1, N_act_w, rot_dim]
            c_sel = ckv[:, w_idx, :].unsqueeze(1)  # [1, 1, N_act_w, 512]
            c_un = frontier_rope_unwrap_fp32(c_sel, cos_w, sin_w, rot_mode=op.rot_mode).float()
            flat_c = c_un.squeeze(0).squeeze(0)  # [N_act_w, 512]
            patched_c = flat_c + op.scale * ((flat_c @ op.L_comp.to(dev).float()) @ op.R_comp.to(dev).float())
            kp_c, _ = spherical_knorm_vnorm_project(
                patched_c.view(1, 1, -1, op.head_dim).to(ckv.dtype),
                patched_c.view(1, 1, -1, op.head_dim).to(ckv.dtype),
                op.comp_has_norm,
                op.comp_norm_weight.to(dev) if op.comp_norm_weight is not None else None,
                False,
                k_base=c_un,
                v_base=None,
            )
            c_rot = frontier_rope_wrap_fp32(kp_c, cos_w, sin_w, rot_mode=op.rot_mode).squeeze(1)  # [1, N_act_w, 512]
            ckv_new = ckv.clone()
            ckv_new[:, w_idx, :] = c_rot.to(ckv.dtype)
            lyr.compressed_kv["compressor"] = ckv_new

        return out


class FrontierEvoKVManager:
    """Multi-GPU, Multi-Architecture EvoKV Manager supporting Qwen3-32B, Qwen3.8-27B, Gemma-4-26B-A4B, and DeepSeek-V4."""

    def __init__(
        self,
        model: nn.Module,
        spec: FrontierBackboneSpec,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        cap_rank: int = 64,
        shield_enabled: bool = True,
        adapt_layers: Optional[Sequence[int]] = None,
        mlp_only: bool = False,
    ) -> None:
        self.model = model
        self.spec = spec
        self.embed_device = next(spec.text_model.embed_tokens.parameters()).device
        self.head_device = next(spec.lm_head.parameters()).device
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.cap_rank = cap_rank
        self.shield_enabled = shield_enabled
        self.adapt_layers = list(adapt_layers) if adapt_layers is not None else list(range(len(spec.decoder_layers)))
        self.mlp_only = mlp_only

        self.v_cores: Dict[Tuple[int, str], torch.Tensor] = {}
        self.psi_unprojected: Dict[int, torch.Tensor] = {}
        self.psi_wiener: Dict[int, torch.Tensor] = {}
        self.psi_iso: Dict[int, torch.Tensor] = {}
        self.tangent_gain: Dict[int, torch.Tensor] = {}
        self.readout_metric: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        # DeepSeek-V4 CSA/HCA compressed-stream Wiener maps
        self.comp_psi_wiener: Dict[int, torch.Tensor] = {}
        self.comp_tangent_gain: Dict[int, torch.Tensor] = {}

        self.active_anchor_snippets: List[torch.Tensor] = []
        self.val_anchor_snippets: List[torch.Tensor] = []
        self._gpu_psi_cache: Dict[Tuple[int, bool], torch.Tensor] = {}
        self._gpu_tg_cache: Dict[int, torch.Tensor] = {}
        self._gpu_knw_cache: Dict[int, Optional[torch.Tensor]] = {}
        self._gpu_cnw_cache: Dict[int, Optional[torch.Tensor]] = {}
        self.wrapped_modules: Dict[Tuple[int, str], NullspaceShieldedLinear] = {}

    def _target_linears_for_block(self, l_idx: int) -> List[Tuple[str, nn.Module, str]]:
        """Returns `(key_name, parent_module, attr_name)` for adaptable `nn.Linear` layers in block `l_idx`."""
        blk = self.spec.decoder_layers[l_idx]
        targets: List[Tuple[str, nn.Module, str]] = []
        arch = self.spec.arch_family

        if not self.mlp_only and hasattr(blk, "self_attn"):
            attn = blk.self_attn
            if arch == "deepseek_v4":
                for aname in ("q_a_proj", "kv_proj", "o_b_proj"):
                    if hasattr(attn, aname) and type(getattr(attn, aname)) is nn.Linear:
                        targets.append((f"attn.{aname}", attn, aname))
                if getattr(attn, "compressor", None) is not None and hasattr(attn.compressor, "kv_proj"):
                    targets.append(("comp.kv_proj", attn.compressor, "kv_proj"))
            else:
                for aname in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    if hasattr(attn, aname) and getattr(attn, aname) is not None and type(getattr(attn, aname)) is nn.Linear:
                        targets.append((f"attn.{aname}", attn, aname))

        if hasattr(blk, "mlp"):
            mlp = blk.mlp
            if arch == "deepseek_v4" and hasattr(mlp, "shared_experts"):
                se = mlp.shared_experts
                projs = ("down_proj",) if self.mlp_only else ("up_proj", "down_proj")
                for mname in projs:
                    if hasattr(se, mname) and type(getattr(se, mname)) is nn.Linear:
                        targets.append((f"mlp.{mname}", se, mname))
            else:
                projs = ("down_proj",) if self.mlp_only else ("up_proj", "down_proj")
                for mname in projs:
                    if hasattr(mlp, mname) and type(getattr(mlp, mname)) is nn.Linear:
                        targets.append((f"mlp.{mname}", mlp, mname))
        return targets

    @staticmethod
    def _input_group_tag(key_name: str) -> str:
        if key_name == "attn.q_a_proj":
            return "attn_q_in"
        if key_name == "attn.kv_proj":
            return "attn_kv_in"
        if key_name == "comp.kv_proj":
            return "comp_in"
        if key_name in ("attn.q_proj", "attn.k_proj", "attn.v_proj"):
            return "attn_in"
        if key_name in ("attn.o_proj", "attn.o_b_proj"):
            return "attn_out"
        if key_name == "mlp.up_proj":
            return "mlp_in"
        return "mlp_down"

    def _extract_combined_basis(self, X_ex_list: List[torch.Tensor], X_cap_list: List[torch.Tensor], dev: torch.device) -> torch.Tensor:
        if torch.get_num_threads() > 8:
            torch.set_num_threads(8)
        use_gpu_la = not _use_cpu_linalg(dev)
        X_ex_cpu = torch.nan_to_num(torch.cat(X_ex_list, dim=0).float().cpu(), nan=0.0, posinf=1e4, neginf=-1e4)
        # Unit-normalize each token row so attention-sink token 0 (~1e4 norm in SwiGLU down_proj) never masks prefix tokens 64..T_pre!
        X_ex_cpu = F.normalize(X_ex_cpu, p=2.0, dim=-1, eps=1e-8)
        d_in = X_ex_cpu.shape[1]
        max_ex_r = min(max(1280, int(0.45 * d_in)), 2400, max(16, d_in - 32))
        if X_ex_cpu.shape[0] > max_ex_r:
            q_ask_ex = min(max_ex_r + 16, min(X_ex_cpu.shape))
            X_in = X_ex_cpu.to(dev) if use_gpu_la else X_ex_cpu
            with torch.random.fork_rng(devices=[dev] if use_gpu_la else []):
                torch.manual_seed(0)
                if use_gpu_la:
                    torch.cuda.manual_seed_all(0)
                _, s_ex, V_ex = torch.svd_lowrank(X_in, q=q_ask_ex, niter=2)
            keep_ex = s_ex > (1e-5 * float(s_ex.max().item() + 1e-12))
            V_sel = V_ex[:, keep_ex][:, :max_ex_r]
            q_ex, _ = _safe_qr_reduced(V_sel)
            q_ex_cpu = q_ex.cpu().contiguous()
            del X_in, s_ex, V_ex, V_sel, q_ex
        else:
            X_qr_in = X_ex_cpu.to(dev).transpose(0, 1) if use_gpu_la else X_ex_cpu.transpose(0, 1)
            q_ex_t, r_ex = _safe_qr_reduced(X_qr_in)
            diag_ex = torch.abs(torch.diagonal(r_ex))
            valid_ex = diag_ex > (1e-6 * float(diag_ex.max().item() + 1e-12))
            q_ex_cpu = q_ex_t[:, valid_ex].cpu().contiguous()
            del X_qr_in, q_ex_t, r_ex
        max_total_r = min(max(d_in // 2, q_ex_cpu.shape[1] + 16), q_ex_cpu.shape[1] + self.cap_rank, max(16, d_in - 16))
        if q_ex_cpu.shape[1] >= max_total_r or not X_cap_list:
            return q_ex_cpu[:, :max_total_r].contiguous()

        rem_r = max_total_r - q_ex_cpu.shape[1]
        X_cap_g = torch.nan_to_num(
            torch.cat(X_cap_list, dim=0).to(dev, dtype=torch.float32), nan=0.0, posinf=1e4, neginf=-1e4
        )
        cap_scale = float(X_cap_g.norm().item())
        if cap_scale > 1e-8:
            X_cap_g = X_cap_g / cap_scale
        q_ex_g = q_ex_cpu.to(dev)
        X_cap_orth = torch.nan_to_num(
            X_cap_g - (X_cap_g @ q_ex_g) @ q_ex_g.transpose(0, 1), nan=0.0, posinf=1.0, neginf=-1.0
        )
        if not use_gpu_la:
            X_cap_orth = X_cap_orth.cpu()
        q_sub = min(rem_r, X_cap_orth.shape[0], d_in - q_ex_cpu.shape[1])
        if q_sub > 0 and float(X_cap_orth.norm().item()) > 1e-7:
            q_ask = min(q_sub + 8, min(X_cap_orth.shape))
            with torch.random.fork_rng(devices=[dev] if use_gpu_la else []):
                torch.manual_seed(0)
                if use_gpu_la:
                    torch.cuda.manual_seed_all(0)
                _, s_c, V_c = torch.svd_lowrank(X_cap_orth, q=q_ask, niter=2)
            keep_c = s_c > (1e-5 * float(s_c.max().item() + 1e-12))
            v_add = V_c[:, keep_c][:, :q_sub]
            if v_add.shape[1] > 0:
                q_ref = q_ex_g if use_gpu_la else q_ex_cpu
                v_add = v_add - q_ref @ (q_ref.transpose(0, 1) @ v_add)
                q_add_t, r_add = _safe_qr_reduced(v_add)
                diag_add = torch.abs(torch.diagonal(r_add))
                valid_add = diag_add > 1e-5
                q_add_cpu = q_add_t[:, valid_add].cpu()
                return torch.cat([q_ex_cpu, q_add_cpu], dim=1).contiguous()
        return q_ex_cpu.contiguous()

    @torch.no_grad()
    def calibrate_subspaces_and_wrap(
        self,
        exact_anchor_ids_list: Sequence[torch.Tensor],
        cap_calib_ids_list: Sequence[torch.Tensor],
        active_calib_ids_list: Sequence[torch.Tensor],
    ) -> None:
        n_cal_in = len(active_calib_ids_list)
        if n_cal_in >= 10:
            # Strictly disjoint partition: wiener_fit [0 : n-7], inter_probe [n-7 : n-3], scale_val [n-3 : n]
            wiener_cal_list = list(active_calib_ids_list[:-7])
            self.active_anchor_snippets = [t[:, :512].clone() for t in active_calib_ids_list[-7:-3]]
            self.val_anchor_snippets = [t.clone() for t in active_calib_ids_list[-3:]]
        elif n_cal_in >= 8:
            # Strictly disjoint partition: wiener_fit [0 : n-5], inter_probe [n-5 : n-3], scale_val [n-3 : n]
            wiener_cal_list = list(active_calib_ids_list[:-5])
            self.active_anchor_snippets = [t[:, :512].clone() for t in active_calib_ids_list[-5:-3]]
            self.val_anchor_snippets = [t.clone() for t in active_calib_ids_list[-3:]]
        elif n_cal_in >= 4:
            wiener_cal_list = list(active_calib_ids_list[:-2])
            self.active_anchor_snippets = [t[:, :256].clone() for t in active_calib_ids_list[:2]]
            self.val_anchor_snippets = [t.clone() for t in active_calib_ids_list[-2:]]
        else:
            wiener_cal_list = list(active_calib_ids_list)
            self.active_anchor_snippets = [t[:, :256].clone() for t in active_calib_ids_list[:2]]
            self.val_anchor_snippets = [t.clone() for t in active_calib_ids_list]

        if self.shield_enabled and exact_anchor_ids_list:
            ex_buf: Dict[Tuple[int, str], List[torch.Tensor]] = defaultdict(list)
            cp_buf: Dict[Tuple[int, str], List[torch.Tensor]] = defaultdict(list)
            phase = {"cur": "exact"}
            hooks = []

            for l_idx in self.adapt_layers:
                seen_groups = set()
                for key_name, parent, attr in self._target_linears_for_block(l_idx):
                    grp_tag = self._input_group_tag(key_name)
                    if grp_tag in seen_groups:
                        continue
                    seen_groups.add(grp_tag)
                    mod = getattr(parent, attr)

                    def _mk_hk(li: int, gt: str):
                        def _hk(_m, args):
                            t = args[0].detach().reshape(-1, args[0].shape[-1]).float()
                            if phase["cur"] == "exact" and t.shape[0] > 512:
                                t = t[::2]
                            (ex_buf if phase["cur"] == "exact" else cp_buf)[(li, gt)].append(t.cpu())
                        return _hk

                    hooks.append(mod.register_forward_pre_hook(_mk_hk(l_idx, grp_tag)))

            for ids in exact_anchor_ids_list:
                if int(ids.shape[1]) <= 2048:
                    _ = self.model(input_ids=ids.to(self.embed_device), use_cache=False)
                else:
                    kv_ex = None
                    T_ex = int(ids.shape[1])
                    for s_t in range(0, T_ex, 1024):
                        sl = ids[:, s_t : min(T_ex, s_t + 1024)].to(self.embed_device)
                        try:
                            kv_ex = self.model(input_ids=sl, past_key_values=kv_ex, use_cache=True, logits_to_keep=1).past_key_values
                        except TypeError:
                            kv_ex = self.model(input_ids=sl, past_key_values=kv_ex, use_cache=True).past_key_values
                    del kv_ex
                    torch.cuda.empty_cache()
            phase["cur"] = "cap"
            for ids in cap_calib_ids_list:
                _ = self.model(input_ids=ids.to(self.embed_device), use_cache=False)

            for h in hooks:
                h.remove()

            for (l_idx, grp_tag), ex_list in ex_buf.items():
                if ex_list:
                    ldev = next(self.spec.decoder_layers[l_idx].parameters()).device
                    self.v_cores[(l_idx, grp_tag)] = self._extract_combined_basis(ex_list, cp_buf[(l_idx, grp_tag)], ldev)
            ex_buf.clear()
            cp_buf.clear()

            # Pass 2: Precompute Manifold-Consistent Subspace Wiener Estimators per KV producer
            h_act_buf: Dict[int, List[torch.Tensor]] = defaultdict(list)
            s_act_buf: Dict[int, List[torch.Tensor]] = defaultdict(list)
            c_act_buf: Dict[int, List[torch.Tensor]] = defaultdict(list)
            hc_act_buf: Dict[int, List[torch.Tensor]] = defaultdict(list)
            hooks2 = []

            for sp_i, kvd in enumerate(self.spec.kv_specs):
                blk = self.spec.decoder_layers[kvd.decoder_idx]
                k_mod = blk.self_attn.kv_proj if self.spec.arch_family == "deepseek_v4" else blk.self_attn.k_proj

                def _mk_ha(idx_s: int, c_rate: int):
                    def _hk(_m, args):
                        x_tok = args[0].detach()[0].float().cpu()  # [T, d_model]
                        h_act_buf[idx_s].append(x_tok)
                        if c_rate > 0 and x_tok.shape[0] >= c_rate:
                            nw = x_tok.shape[0] // c_rate
                            hc_act_buf[idx_s].append(x_tok[: nw * c_rate].view(nw, c_rate, -1).mean(dim=1))
                    return _hk

                hooks2.append(k_mod.register_forward_pre_hook(_mk_ha(sp_i, kvd.compress_rate)))

            for ids in wiener_cal_list:
                Ta = int(ids.shape[1])
                if Ta < 16:
                    continue
                out_a = self.model(input_ids=ids.to(self.embed_device), use_cache=True)
                kv_a: DynamicCache = out_a.past_key_values
                for sp_i, kvd in enumerate(self.spec.kv_specs):
                    lyr = kv_a.layers[kvd.cache_idx]
                    k_t = lyr.keys  # [1, H_kv, L_k, D_h] (note L_k <= Ta on sliding window)
                    L_k = int(k_t.shape[2])
                    pos_off = max(0, Ta - L_k)
                    ldev = k_t.device
                    cos_t, sin_t = query_frontier_rope_fp32(
                        self.spec.rotary_emb,
                        Ta,
                        kvd.head_dim,
                        ldev,
                        layer_type=kvd.rope_layer_type,
                        rot_mode=kvd.rot_mode,
                        is_mrope_3d=kvd.is_mrope_3d,
                    )
                    c_slice = cos_t[:, :, pos_off:Ta, :]
                    s_slice = sin_t[:, :, pos_off:Ta, :]
                    ku = frontier_rope_unwrap_fp32(k_t, c_slice, s_slice, rot_mode=kvd.rot_mode)[0]  # [H_kv, L_k, D_h]
                    s_trim = 1 if pos_off == 0 else 0
                    ku_tok = ku[:, s_trim:, :].transpose(0, 1).reshape(L_k - s_trim, kvd.d_kv).float()
                    if kvd.shared_kv_storage:
                        s_act_buf[sp_i].append(ku_tok.cpu())
                    else:
                        vu_tok = lyr.values[0, :, s_trim:L_k, :].transpose(0, 1).reshape(L_k - s_trim, kvd.d_kv).float()
                        s_act_buf[sp_i].append(torch.cat([ku_tok, vu_tok], dim=-1).cpu())
                    # Trim matching h_act_buf entry to `[pos_off + s_trim : Ta]`
                    h_last = h_act_buf[sp_i][-1]
                    h_act_buf[sp_i][-1] = h_last[pos_off + s_trim : Ta]

                    if kvd.compress_rate > 0 and hasattr(lyr, "compressed_kv") and lyr.compressed_kv.get("compressor") is not None:
                        ckv = lyr.compressed_kv["compressor"]  # [1, nw, 512]
                        nw = int(ckv.shape[1])
                        if nw > 0 and hc_act_buf[sp_i]:
                            pos_w = (torch.arange(nw, device=ldev, dtype=torch.long) * kvd.compress_rate).unsqueeze(0)
                            cw, sw = query_frontier_rope_fp32(
                                self.spec.rotary_emb,
                                Ta,
                                kvd.head_dim,
                                ldev,
                                layer_type=kvd.rope_layer_type,
                                rot_mode=kvd.rot_mode,
                                position_ids_override=pos_w,
                            )
                            cu = frontier_rope_unwrap_fp32(ckv.unsqueeze(1), cw, sw, rot_mode=kvd.rot_mode)[0, 0].float()
                            nw_m = min(nw, hc_act_buf[sp_i][-1].shape[0])
                            c_act_buf[sp_i].append(cu[:nw_m].cpu())
                            hc_act_buf[sp_i][-1] = hc_act_buf[sp_i][-1][:nw_m]

            for h in hooks2:
                h.remove()

            for sp_i, kvd in enumerate(self.spec.kv_specs):
                if not s_act_buf[sp_i]:
                    continue
                li = kvd.decoder_idx
                blk = self.spec.decoder_layers[li]
                ldev = next(blk.parameters()).device
                S_mat = torch.cat(s_act_buf[sp_i], dim=0).to(ldev)
                H_mat = torch.cat(h_act_buf[sp_i], dim=0).to(ldev)
                s_act_buf[sp_i].clear()
                h_act_buf[sp_i].clear()

                attn = blk.self_attn
                WK0 = (attn.kv_proj if self.spec.arch_family == "deepseek_v4" else attn.k_proj).weight.detach().to(ldev, dtype=torch.float32)
                WV0 = WK0 if kvd.k_eq_v_proj else attn.v_proj.weight.detach().to(ldev, dtype=torch.float32)

                k_raw = (H_mat @ WK0.transpose(0, 1)).view(-1, kvd.n_kv_heads, kvd.head_dim)
                if kvd.has_k_norm:
                    rms_k = torch.sqrt(k_raw.pow(2).mean(dim=-1).mean(dim=0) + 1e-6)
                    gain_k = (1.0 / rms_k).unsqueeze(-1).expand(kvd.n_kv_heads, kvd.head_dim).reshape(-1)
                    if kvd.k_norm_weight is not None:
                        gain_k = gain_k * kvd.k_norm_weight.to(ldev).float().repeat(kvd.n_kv_heads)
                else:
                    gain_k = torch.ones(kvd.d_kv, device=ldev, dtype=torch.float32)

                if kvd.shared_kv_storage:
                    self.tangent_gain[sp_i] = gain_k.cpu()
                    W0_joint = WK0
                else:
                    if kvd.has_v_norm:
                        v_raw = (H_mat @ WV0.transpose(0, 1)).view(-1, kvd.n_kv_heads, kvd.head_dim)
                        rms_v = torch.sqrt(v_raw.pow(2).mean(dim=-1).mean(dim=0) + 1e-6)
                        gain_v = (1.0 / rms_v).unsqueeze(-1).expand(kvd.n_kv_heads, kvd.head_dim).reshape(-1)
                    else:
                        gain_v = torch.ones(kvd.d_kv, device=ldev, dtype=torch.float32)
                    self.tangent_gain[sp_i] = torch.cat([gain_k, gain_v], dim=0).cpu()
                    W0_joint = torch.cat([WK0, WV0], dim=0)

                d_st = kvd.d_state
                n_samples_s = max(1, int(S_mat.shape[0]))
                reg_frac = max(0.05, min(0.50, 0.25 * float(d_st) / float(n_samples_s)))
                gram_s = S_mat.transpose(0, 1) @ S_mat
                reg_w = reg_frac * float(torch.trace(gram_s).item() / max(d_st, 1)) + 1e-5

                kv_in_tag = "attn_kv_in" if self.spec.arch_family == "deepseek_v4" else "attn_in"
                vc_in = self.v_cores.get((li, kv_in_tag))
                q_unproj = _safe_cholesky_solve(gram_s, S_mat.transpose(0, 1) @ H_mat, reg_w)
                self.psi_unprojected[sp_i] = q_unproj.cpu().contiguous()
                if vc_in is not None:
                    vc_g = vc_in.to(ldev)
                    psi_proj = q_unproj - (q_unproj @ vc_g) @ vc_g.transpose(0, 1)
                else:
                    psi_proj = q_unproj

                self.psi_wiener[sp_i] = psi_proj.cpu().contiguous()

                gram_i = W0_joint @ W0_joint.transpose(0, 1)
                reg_i = 0.05 * float(torch.trace(gram_i).item() / max(d_st, 1)) + 1e-5
                self.psi_iso[sp_i] = _safe_cholesky_solve(gram_i, W0_joint, reg_i).cpu().contiguous()

                # Compressed-stream Wiener estimator for DeepSeek-V4 CSA/HCA
                if kvd.compress_rate > 0 and c_act_buf[sp_i]:
                    C_mat = torch.cat(c_act_buf[sp_i], dim=0).to(ldev)
                    HC_mat = torch.cat(hc_act_buf[sp_i], dim=0).to(ldev)
                    c_act_buf[sp_i].clear()
                    hc_act_buf[sp_i].clear()
                    comp_mod = attn.compressor
                    W_ckv = comp_mod.kv_proj.weight.detach().to(ldev, dtype=torch.float32)
                    # On CSA, kv_proj is `[2*head_dim, d_model]`; take average RMS across Ca/Cb
                    c_raw = (HC_mat @ W_ckv.transpose(0, 1)).view(-1, W_ckv.shape[0] // kvd.head_dim, kvd.head_dim)
                    rms_c = float(torch.sqrt(c_raw.pow(2).mean() + 1e-6).item())
                    gc = torch.full((kvd.head_dim,), 1.0 / rms_c, device=ldev, dtype=torch.float32)
                    if kvd.comp_has_norm and kvd.comp_norm_weight is not None:
                        gc = gc * kvd.comp_norm_weight.to(ldev).float()
                    self.comp_tangent_gain[sp_i] = gc.cpu()

                    gram_c = C_mat.transpose(0, 1) @ C_mat
                    reg_c = 0.08 * float(torch.trace(gram_c).item() / kvd.head_dim) + 1e-5
                    vc_comp = self.v_cores.get((li, "comp_in"), vc_in)
                    if vc_comp is not None:
                        vc_g = vc_comp.to(ldev)
                        HC_perp = HC_mat - (HC_mat @ vc_g) @ vc_g.transpose(0, 1)
                    else:
                        HC_perp = HC_mat
                    self.comp_psi_wiener[sp_i] = _safe_cholesky_solve(gram_c, C_mat.transpose(0, 1) @ HC_perp, reg_c).cpu().contiguous()

                # Consumer Readout Metric (for standard / GQA / hybrid / MoE models)
                if self.spec.arch_family != "deepseek_v4":
                    n_kv_c, hd_c = kvd.n_kv_heads, kvd.head_dim
                    gq_g = torch.zeros((n_kv_c, hd_c, hd_c), device=ldev, dtype=torch.float32)
                    go_g = torch.zeros((n_kv_c, hd_c, hd_c), device=ldev, dtype=torch.float32)
                    for c_dec in kvd.consumer_decoder_indices:
                        c_blk = self.spec.decoder_layers[c_dec]
                        if not hasattr(c_blk, "self_attn"):
                            continue
                        c_attn = c_blk.self_attn
                        WQ_c = c_attn.q_proj.weight.detach().to(ldev, dtype=torch.float32)
                        if kvd.gated_q_proj:
                            # Extract strictly the query half (`[n_q, 2, hd_c, d_model][:, 0]`)!
                            WQ_c = WQ_c.view(kvd.n_q_heads, 2, hd_c, -1)[:, 0].reshape(kvd.n_q_heads * hd_c, -1)
                        WO_c = c_attn.o_proj.weight.detach().to(ldev, dtype=torch.float32)
                        nq_c = WQ_c.shape[0] // hd_c
                        grp_c = max(1, nq_c // n_kv_c)
                        qn_m = getattr(c_attn, "q_norm", None)
                        qw_eff = _effective_rmsnorm_weight(qn_m, hd_c) if qn_m is not None else None
                        if qw_eff is not None:
                            qw_c = qw_eff.to(ldev, dtype=torch.float32)
                        else:
                            qw_c = torch.ones(hd_c, device=ldev, dtype=torch.float32)
                        WQ_grp = WQ_c.view(n_kv_c, grp_c, hd_c, -1) * qw_c.view(1, 1, hd_c, 1)
                        WO_grp = WO_c.view(-1, n_kv_c, grp_c, hd_c)
                        gq_g += torch.einsum("ngdw,ngew->nde", WQ_grp, WQ_grp)
                        go_g += torch.einsum("wngd,wnge->nde", WO_grp, WO_grp)
                    if not _use_cpu_linalg(ldev):
                        tr_q = torch.diagonal(gq_g, dim1=-2, dim2=-1).sum(dim=-1) / hd_c + 1e-8
                        gqn_b = gq_g / tr_q.view(-1, 1, 1)
                        eq_b, vq_b = torch.linalg.eigh(gqn_b)
                        eq_b = torch.clamp(eq_b, min=0.05)
                        tr_o = torch.diagonal(go_g, dim1=-2, dim2=-1).sum(dim=-1) / hd_c + 1e-8
                        gon_b = go_g / tr_o.view(-1, 1, 1)
                        eo_b, vo_b = torch.linalg.eigh(gon_b)
                        eo_b = torch.clamp(eo_b, min=0.05)
                        mk_b = [(vq_b[h_i] * eq_b[h_i].sqrt().unsqueeze(0)) @ vq_b[h_i].transpose(0, 1) for h_i in range(n_kv_c)]
                        mki_b = [(vq_b[h_i] * eq_b[h_i].rsqrt().unsqueeze(0)) @ vq_b[h_i].transpose(0, 1) for h_i in range(n_kv_c)]
                        mv_b = [(vo_b[h_i] * eo_b[h_i].sqrt().unsqueeze(0)) @ vo_b[h_i].transpose(0, 1) for h_i in range(n_kv_c)]
                        mvi_b = [(vo_b[h_i] * eo_b[h_i].rsqrt().unsqueeze(0)) @ vo_b[h_i].transpose(0, 1) for h_i in range(n_kv_c)]
                        self.readout_metric[sp_i] = (
                            torch.block_diag(*mk_b, *mv_b).cpu().contiguous(),
                            torch.block_diag(*mki_b, *mvi_b).cpu().contiguous(),
                        )
                    else:
                        gq_cpu, go_cpu = gq_g.cpu(), go_g.cpu()
                        mk_b, mki_b, mv_b, mvi_b = [], [], [], []
                        for h_i in range(n_kv_c):
                            gqn = gq_cpu[h_i] / float(torch.trace(gq_cpu[h_i]) / hd_c + 1e-8)
                            eq, vq = torch.linalg.eigh(gqn)
                            eq = torch.clamp(eq, min=0.05)
                            mk_b.append(vq @ torch.diag(eq.sqrt()) @ vq.transpose(0, 1))
                            mki_b.append(vq @ torch.diag(eq.rsqrt()) @ vq.transpose(0, 1))
                            gon = go_cpu[h_i] / float(torch.trace(go_cpu[h_i]) / hd_c + 1e-8)
                            eo, vo = torch.linalg.eigh(gon)
                            eo = torch.clamp(eo, min=0.05)
                            mv_b.append(vo @ torch.diag(eo.sqrt()) @ vo.transpose(0, 1))
                            mvi_b.append(vo @ torch.diag(eo.rsqrt()) @ vo.transpose(0, 1))
                        self.readout_metric[sp_i] = (
                            torch.block_diag(*mk_b, *mv_b).contiguous(),
                            torch.block_diag(*mki_b, *mvi_b).contiguous(),
                        )

            torch.cuda.empty_cache()

        self._gpu_psi_cache.clear()
        self._gpu_tg_cache.clear()
        self._gpu_knw_cache.clear()
        self._gpu_cnw_cache.clear()
        self._wrap_target_modules()

    def _wrap_target_modules(self) -> None:
        for l_idx in self.adapt_layers:
            for key_name, parent, attr in self._target_linears_for_block(l_idx):
                orig = getattr(parent, attr)
                if isinstance(orig, NullspaceShieldedLinear):
                    continue
                grp_tag = self._input_group_tag(key_name)
                vc = self.v_cores.get((l_idx, grp_tag))
                wrapped = NullspaceShieldedLinear(
                    orig,
                    vc,
                    rank=self.lora_rank,
                    alpha=self.lora_alpha,
                    shield_enabled=self.shield_enabled,
                )
                setattr(parent, attr, wrapped)
                self.wrapped_modules[(l_idx, key_name)] = wrapped

    def unwrap(self) -> None:
        for l_idx in self.adapt_layers:
            for key_name, parent, attr in self._target_linears_for_block(l_idx):
                pass
        # Restore exact base_linear on all wrapped modules
        for (l_idx, key_name), wmod in list(self.wrapped_modules.items()):
            blk = self.spec.decoder_layers[l_idx]
            arch = self.spec.arch_family
            if key_name.startswith("attn."):
                setattr(blk.self_attn, key_name.split(".", 1)[1], wmod.base_linear)
            elif key_name == "comp.kv_proj":
                setattr(blk.self_attn.compressor, "kv_proj", wmod.base_linear)
            elif key_name.startswith("mlp."):
                m_attr = key_name.split(".", 1)[1]
                target_parent = blk.mlp.shared_experts if (arch == "deepseek_v4" and hasattr(blk.mlp, "shared_experts")) else blk.mlp
                setattr(target_parent, m_attr, wmod.base_linear)
        self._gpu_psi_cache.clear()
        self._gpu_tg_cache.clear()
        self._gpu_knw_cache.clear()
        self._gpu_cnw_cache.clear()
        self.wrapped_modules.clear()

    def export_calibrated_state(self) -> Dict[str, Any]:
        return {
            "v_cores": dict(self.v_cores),
            "psi_wiener": dict(self.psi_wiener),
            "psi_iso": dict(self.psi_iso),
            "tangent_gain": dict(self.tangent_gain),
            "readout_metric": dict(self.readout_metric),
            "comp_psi_wiener": dict(self.comp_psi_wiener),
            "comp_tangent_gain": dict(self.comp_tangent_gain),
            "active_anchor_snippets": list(self.active_anchor_snippets),
            "val_anchor_snippets": list(self.val_anchor_snippets),
        }

    def load_calibrated_state_and_wrap(self, state: Dict[str, Any]) -> None:
        self.v_cores = dict(state["v_cores"])
        self.psi_wiener = dict(state["psi_wiener"])
        self.psi_iso = dict(state["psi_iso"])
        self.tangent_gain = dict(state["tangent_gain"])
        self.readout_metric = dict(state["readout_metric"])
        self.comp_psi_wiener = dict(state.get("comp_psi_wiener", {}))
        self.comp_tangent_gain = dict(state.get("comp_tangent_gain", {}))
        self.active_anchor_snippets = list(state["active_anchor_snippets"])
        self.val_anchor_snippets = list(state.get("val_anchor_snippets", self.active_anchor_snippets))
        self._gpu_psi_cache.clear()
        self._gpu_tg_cache.clear()
        self._gpu_knw_cache.clear()
        self._gpu_cnw_cache.clear()
        self._wrap_target_modules()

    @torch.no_grad()
    def profile_session_page_activity(
        self,
        session_ids: torch.Tensor,
        block_size: int = 16,
        rel_tol: float = 0.06,
    ) -> Tuple[BlockActivityMask, List[float]]:
        T = int(session_ids.shape[1])
        n_blocks = (T + block_size - 1) // block_size
        if not self.shield_enabled or not self.v_cores:
            return BlockActivityMask(block_size, list(range(n_blocks)), n_blocks), [1.0] * n_blocks

        in_tag = "attn_kv_in" if self.spec.arch_family == "deepseek_v4" else "attn_in"
        cand_layers = [d.decoder_idx for d in self.spec.kv_specs if (d.decoder_idx, in_tag) in self.v_cores]
        if len(cand_layers) > 6:
            step = max(1, len(cand_layers) // 6)
            cand_layers = cand_layers[::step][:6]

        block_max_ratios = [0.0 for _ in range(n_blocks)]
        chunk_off = {"val": 0}
        hooks = []
        for l_idx in cand_layers:
            blk = self.spec.decoder_layers[l_idx]
            ldev = next(blk.parameters()).device
            vc = self.v_cores[(l_idx, in_tag)].to(device=ldev, dtype=torch.float32)

            def _make_probe(vc_ref: torch.Tensor):
                def _hk(_mod, args):
                    c_len = int(args[0].shape[1])
                    xf = args[0].detach().reshape(c_len, -1).float()
                    orth = xf - (xf @ vc_ref) @ vc_ref.transpose(0, 1)
                    b_base = chunk_off["val"] // block_size
                    n_cb = (c_len + block_size - 1) // block_size
                    for lb in range(n_cb):
                        s, e = lb * block_size, min(c_len, (lb + 1) * block_size)
                        r = float(orth[s:e].norm().item() / (xf[s:e].norm().item() + 1e-8))
                        gb = b_base + lb
                        if gb < n_blocks and r > block_max_ratios[gb]:
                            block_max_ratios[gb] = r
                return _hk

            probe_mod = blk.self_attn.kv_proj if self.spec.arch_family == "deepseek_v4" else blk.self_attn.q_proj
            if isinstance(probe_mod, NullspaceShieldedLinear):
                hooks.append(probe_mod.base_linear.register_forward_pre_hook(_make_probe(vc)))
            else:
                hooks.append(probe_mod.register_forward_pre_hook(_make_probe(vc)))

        try:
            c_step = 128 if self.spec.arch_family == "deepseek_v4" else 1024
            if T <= c_step:
                chunk_off["val"] = 0
                try:
                    _ = self.model(input_ids=session_ids.to(self.embed_device), use_cache=False, logits_to_keep=1)
                except TypeError:
                    _ = self.model(input_ids=session_ids.to(self.embed_device), use_cache=False)
            else:
                kv_prof = None
                for s_tok in range(0, T, c_step):
                    chunk_off["val"] = s_tok
                    sl = session_ids[:, s_tok : min(T, s_tok + c_step)].to(self.embed_device)
                    try:
                        kv_prof = self.model(input_ids=sl, past_key_values=kv_prof, use_cache=True, logits_to_keep=1).past_key_values
                    except TypeError:
                        kv_prof = self.model(input_ids=sl, past_key_values=kv_prof, use_cache=True).past_key_values
                del kv_prof
        finally:
            for h in hooks:
                h.remove()

        active_idx = [b for b, r in enumerate(block_max_ratios) if r > rel_tol]
        return BlockActivityMask(block_size=block_size, active_block_indices=active_idx, total_blocks=n_blocks), block_max_ratios

    def run_online_lora_ttt_and_build_patch(
        self,
        slot_name: str,
        ttt_input_ids: torch.Tensor,
        ttt_loss_mask: Optional[torch.Tensor] = None,
        steps: int = 6,
        lr: float = 2.0e-3,
        use_wiener_cov: bool = True,
        use_interlayer_coupling: bool = True,
        inter_rank: int = 8,
        seed: int = 42,
    ) -> FrontierPatchPlan:
        ids = ttt_input_ids.to(self.embed_device)
        if len(self.active_anchor_snippets) >= 2:
            probe_seqs = [s.to(self.embed_device) for s in self.active_anchor_snippets[:4]]
        else:
            probe_seqs = [ids] + [s.to(self.embed_device) for s in self.active_anchor_snippets[:2]]

        kvs_pre: List[DynamicCache] = []
        with torch.no_grad():
            for w in self.wrapped_modules.values():
                w.ttt_active = False
            if use_interlayer_coupling and self.spec.kv_specs and not self.mlp_only:
                for p_ids in probe_seqs:
                    kvs_pre.append(self.model(input_ids=p_ids, use_cache=True).past_key_values)

        # Group AdamW param groups per device so multi-GPU execution never mixes device tensors
        dev_params: Dict[torch.device, List[nn.Parameter]] = defaultdict(list)
        all_params: List[nn.Parameter] = []
        for idx, (_, w) in enumerate(self.wrapped_modules.items()):
            w.reset_ttt_slot(seed=seed + idx)
            w.ttt_A.requires_grad_(True)
            w.ttt_B.requires_grad_(True)
            dev_params[w.ttt_A.device].extend([w.ttt_A, w.ttt_B])
            all_params.extend([w.ttt_A, w.ttt_B])

        use_gc = hasattr(self.model, "gradient_checkpointing_enable") and self.spec.arch_family in ("qwen3_5", "gemma4", "deepseek_v4")
        was_train = self.model.training
        if use_gc:
            self.model.train()
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        try:
            optimizers = [torch.optim.AdamW(ps, lr=lr, weight_decay=0.0, foreach=False) for ps in dev_params.values()]
            for _ in range(steps):
                for opt in optimizers:
                    opt.zero_grad(set_to_none=True)
                out = self.model(input_ids=ids, use_cache=False)
                logits = out.logits[:, :-1, :].float()
                targets = ids[:, 1:].to(logits.device)
                if ttt_loss_mask is not None:
                    m = ttt_loss_mask.to(logits.device)[:, 1:].float()
                    per_tok = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none").view_as(targets)
                    loss = (per_tok * m).sum() / (m.sum() + 1e-6)
                else:
                    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
                loss.backward()
                tot_sq = 0.0
                for ps in dev_params.values():
                    grads = [p.grad.detach() for p in ps if p.grad is not None]
                    if grads:
                        g_norms = torch.stack([torch.linalg.vector_norm(g.float()) for g in grads])
                        tot_sq += float(torch.linalg.vector_norm(g_norms).pow(2).item())
                clip_coef = 1.0 / (math.sqrt(tot_sq) + 1e-6)
                if clip_coef < 1.0:
                    for ps in dev_params.values():
                        for p in ps:
                            if p.grad is not None:
                                p.grad.detach().mul_(clip_coef)
                for opt in optimizers:
                    opt.step()
        finally:
            if use_gc:
                if hasattr(self.model, "gradient_checkpointing_disable"):
                    self.model.gradient_checkpointing_disable()
                self.model.train(was_train)

        step_deltas: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
        for key, w in self.wrapped_modules.items():
            step_deltas[key] = w.commit_ttt_slot(slot_name)
            w.ttt_A.requires_grad_(False)
            w.ttt_B.requires_grad_(False)

        if self.mlp_only or not self.spec.kv_specs:
            return FrontierPatchPlan(slot_name=slot_name, operators=[])

        kvs_post: List[DynamicCache] = []
        with torch.no_grad():
            if use_interlayer_coupling:
                for p_ids in probe_seqs:
                    kvs_post.append(self.model(input_ids=p_ids, use_cache=True).past_key_values)

        plan = self._synthesize_patch_plan(
            slot_name=slot_name,
            step_deltas=step_deltas,
            kvs_pre=kvs_pre if use_interlayer_coupling else None,
            kvs_post=kvs_post if use_interlayer_coupling else None,
            probe_seqs=probe_seqs if use_interlayer_coupling else None,
            use_wiener_cov=use_wiener_cov,
            use_interlayer_coupling=use_interlayer_coupling,
            inter_rank=inter_rank,
        )
        del kvs_pre, kvs_post
        torch.cuda.empty_cache()

        if use_wiener_cov:
            val_s = [
                (s.to(self.embed_device) if isinstance(s, torch.Tensor) else s)
                for s in self.val_anchor_snippets[:4]
            ]
            if val_s:
                self._calibrate_nonexpansive_scale(plan, val_s)

        return plan

    @torch.no_grad()
    def _synthesize_patch_plan(
        self,
        slot_name: str,
        step_deltas: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
        kvs_pre: Optional[List[DynamicCache]],
        kvs_post: Optional[List[DynamicCache]],
        probe_seqs: Optional[List[torch.Tensor]],
        use_wiener_cov: bool,
        use_interlayer_coupling: bool,
        inter_rank: int,
    ) -> FrontierPatchPlan:
        ops: List[FrontierLayerPatchOp] = []
        arch = self.spec.arch_family

        for sp_i, kvd in enumerate(self.spec.kv_specs):
            li = kvd.decoder_idx
            ci = kvd.cache_idx
            d_kv = kvd.d_kv
            d_st = kvd.d_state
            ldev = next(self.spec.decoder_layers[li].parameters()).device

            k_key = (li, "attn.kv_proj" if arch == "deepseek_v4" else "attn.k_proj")
            v_key = k_key if kvd.k_eq_v_proj else (li, "attn.v_proj")

            L_parts: List[torch.Tensor] = []
            R_parts: List[torch.Tensor] = []

            r_loc_cur = 0
            if k_key in step_deltas and v_key in step_deltas and (sp_i in self.psi_wiener or sp_i in self.psi_iso):
                Bk, Ak = step_deltas[k_key]
                Bv, Av = step_deltas[v_key]
                tg = self._gpu_tg_cache.get(sp_i)
                if tg is None or tg.device != ldev:
                    tg = self.tangent_gain.get(sp_i, torch.ones(d_st)).to(device=ldev, dtype=torch.float32)
                    self._gpu_tg_cache[sp_i] = tg

                use_w_flag = bool(use_wiener_cov and sp_i in self.psi_wiener)
                pkey = (sp_i, use_w_flag)
                Psi = self._gpu_psi_cache.get(pkey)
                if Psi is None or Psi.device != ldev:
                    if use_w_flag:
                        Psi = self.psi_wiener[sp_i].to(device=ldev, dtype=torch.float32)
                    else:
                        Psi_i = self.psi_iso[sp_i].to(device=ldev, dtype=torch.float32)
                        Psi = Psi_i * (1.0 / torch.clamp(tg.abs(), min=1e-4)).unsqueeze(1)
                    self._gpu_psi_cache[pkey] = Psi

                if kvd.shared_kv_storage:
                    L_intra = Psi @ Ak.float().transpose(0, 1)
                    R_intra = (Bk.float() * tg.unsqueeze(1)).transpose(0, 1)
                elif kvd.k_eq_v_proj:
                    gk, gv = tg[:d_kv].unsqueeze(1), tg[d_kv:].unsqueeze(1)
                    L_intra = Psi @ Ak.float().transpose(0, 1)
                    R_intra = torch.cat([Bk.float() * gk, Bk.float() * gv], dim=0).transpose(0, 1)
                else:
                    gk, gv = tg[:d_kv].unsqueeze(1), tg[d_kv:].unsqueeze(1)
                    Lk = Psi @ Ak.float().transpose(0, 1)
                    Lv = Psi @ Av.float().transpose(0, 1)
                    L_intra = torch.cat([Lk, Lv], dim=1)
                    z_pad = torch.zeros((d_kv, Bk.shape[1]), device=ldev, dtype=torch.float32)
                    R_intra = torch.cat(
                        [torch.cat([Bk.float() * gk, z_pad], dim=0), torch.cat([z_pad, Bv.float() * gv], dim=0)],
                        dim=1,
                    ).transpose(0, 1)

                r_loc_cur = int(L_intra.shape[1])
                L_parts.append(L_intra)
                R_parts.append(R_intra)
            else:
                L_intra = torch.zeros((d_st, 0), device=ldev, dtype=torch.float32)
                R_intra = torch.zeros((0, d_st), device=ldev, dtype=torch.float32)

            if (
                use_interlayer_coupling
                and kvs_pre is not None
                and kvs_post is not None
                and probe_seqs is not None
                and li > 0
                and inter_rank > 0
            ):
                s0_chunks, s1_chunks = [], []
                for p_ids, kv0, kv1 in zip(probe_seqs, kvs_pre, kvs_post):
                    Tp = int(p_ids.shape[1])
                    k0_t = kv0.layers[ci].keys
                    k1_t = kv1.layers[ci].keys
                    L_k = min(int(k0_t.shape[2]), int(k1_t.shape[2]))
                    if L_k <= 2:
                        continue
                    pos_off = max(0, Tp - L_k)
                    cos_t, sin_t = query_frontier_rope_fp32(
                        self.spec.rotary_emb,
                        Tp,
                        kvd.head_dim,
                        ldev,
                        layer_type=kvd.rope_layer_type,
                        rot_mode=kvd.rot_mode,
                        is_mrope_3d=kvd.is_mrope_3d,
                    )
                    c_sl, s_sl = cos_t[:, :, pos_off:Tp, :], sin_t[:, :, pos_off:Tp, :]
                    k0 = frontier_rope_unwrap_fp32(k0_t[:, :, :L_k, :], c_sl, s_sl, rot_mode=kvd.rot_mode)
                    k1 = frontier_rope_unwrap_fp32(k1_t[:, :, :L_k, :], c_sl, s_sl, rot_mode=kvd.rot_mode)
                    st_i = 1 if pos_off == 0 else 0
                    n_tok = L_k - st_i
                    if kvd.shared_kv_storage:
                        s0_chunks.append(k0[0, :, st_i:L_k, :].transpose(0, 1).reshape(n_tok, d_kv).float())
                        s1_chunks.append(k1[0, :, st_i:L_k, :].transpose(0, 1).reshape(n_tok, d_kv).float())
                    else:
                        v0 = kv0.layers[ci].values[:, :, st_i:L_k, :].float()
                        v1 = kv1.layers[ci].values[:, :, st_i:L_k, :].float()
                        s0_chunks.append(
                            torch.cat([k0[0, :, st_i:L_k, :].transpose(0, 1).reshape(n_tok, d_kv).float(), v0[0].transpose(0, 1).reshape(n_tok, d_kv)], dim=-1)
                        )
                        s1_chunks.append(
                            torch.cat([k1[0, :, st_i:L_k, :].transpose(0, 1).reshape(n_tok, d_kv).float(), v1[0].transpose(0, 1).reshape(n_tok, d_kv)], dim=-1)
                        )

                if s0_chunks:
                    S0_g = torch.cat(s0_chunks, dim=0)
                    S1_g = torch.cat(s1_chunks, dim=0)
                    pred_g = (S0_g @ L_intra) @ R_intra if L_intra.shape[1] > 0 else torch.zeros_like(S0_g)
                    E_res_g = (S1_g - S0_g) - pred_g
                    K_gram = S0_g @ S0_g.transpose(0, 1)
                    M_p = K_gram.shape[0]
                    damp = 0.35 * float(torch.trace(K_gram).item() / max(M_p, 1)) + 1e-5
                    alpha_dual = _safe_cholesky_solve(K_gram, E_res_g, damp)
                    q_s, r_s = _safe_qr_reduced(S0_g.transpose(0, 1))
                    core_gpu = r_s @ alpha_dual

                    if sp_i in self.readout_metric:
                        M_read, M_inv = self.readout_metric[sp_i]
                        cm_gpu = core_gpu @ M_read.to(ldev)
                        u_c, s_c, vh_c = _safe_fast_svd(cm_gpu)
                        rk = min(inter_rank, int((s_c > 1e-6).sum().item()))
                        if rk > 0:
                            L_parts.append((q_s @ (u_c[:, :rk].to(ldev) * s_c[:rk].to(ldev).unsqueeze(0))) * 0.85)
                            R_parts.append((vh_c[:rk, :] @ M_inv).to(ldev))
                    else:
                        u_c, s_c, vh_c = _safe_fast_svd(core_gpu)
                        rk = min(inter_rank, int((s_c > 1e-6).sum().item()))
                        if rk > 0:
                            L_parts.append((q_s @ (u_c[:, :rk].to(ldev) * s_c[:rk].to(ldev).unsqueeze(0))) * 0.85)
                            R_parts.append(vh_c[:rk, :].to(ldev))

            if L_parts:
                L_cat = torch.cat([p.to(device=ldev, dtype=torch.bfloat16) for p in L_parts], dim=1).contiguous()
                R_cat = torch.cat([p.to(device=ldev, dtype=torch.bfloat16) for p in R_parts], dim=0).contiguous()
            else:
                L_cat = torch.zeros((d_st, 1), device=ldev, dtype=torch.bfloat16)
                R_cat = torch.zeros((1, d_st), device=ldev, dtype=torch.bfloat16)

            # DeepSeek-V4 CSA/HCA compressed-KV operator synthesis
            L_comp_t: Optional[torch.Tensor] = None
            R_comp_t: Optional[torch.Tensor] = None
            if kvd.compress_rate > 0 and kvs_pre is not None and kvs_post is not None and probe_seqs is not None:
                c0_list, c1_list = [], []
                for p_ids, kv0, kv1 in zip(probe_seqs, kvs_pre, kvs_post):
                    ck0 = getattr(kv0.layers[ci], "compressed_kv", {}).get("compressor")
                    ck1 = getattr(kv1.layers[ci], "compressed_kv", {}).get("compressor")
                    if ck0 is None or ck1 is None or ck0.shape[1] == 0:
                        continue
                    nw = min(int(ck0.shape[1]), int(ck1.shape[1]))
                    pos_w = (torch.arange(nw, device=ldev, dtype=torch.long) * kvd.compress_rate).unsqueeze(0)
                    cw, sw = query_frontier_rope_fp32(
                        self.spec.rotary_emb,
                        int(p_ids.shape[1]),
                        kvd.head_dim,
                        ldev,
                        layer_type=kvd.rope_layer_type,
                        rot_mode=kvd.rot_mode,
                        position_ids_override=pos_w,
                    )
                    cu0 = frontier_rope_unwrap_fp32(ck0[:, :nw].unsqueeze(1), cw, sw, rot_mode=kvd.rot_mode)[0, 0].float()
                    cu1 = frontier_rope_unwrap_fp32(ck1[:, :nw].unsqueeze(1), cw, sw, rot_mode=kvd.rot_mode)[0, 0].float()
                    c0_list.append(cu0)
                    c1_list.append(cu1)

                lc_parts, rc_parts = [], []
                comp_key = (li, "comp.kv_proj")
                if comp_key in step_deltas and sp_i in self.comp_psi_wiener:
                    Bc, Ac = step_deltas[comp_key]
                    Psi_c = self.comp_psi_wiener[sp_i].to(ldev)
                    gc = self.comp_tangent_gain.get(sp_i, torch.ones(kvd.head_dim)).to(ldev)
                    # On CSA `Bc` has `2*head_dim` rows (`[Ca | Cb]`); average Ca/Cb tangent impulse
                    if Bc.shape[0] == 2 * kvd.head_dim:
                        Bc_eff = 0.5 * (Bc[: kvd.head_dim] + Bc[kvd.head_dim :])
                    else:
                        Bc_eff = Bc
                    lc_parts.append((Psi_c @ Ac.transpose(0, 1)).cpu())
                    rc_parts.append((Bc_eff * gc.unsqueeze(1)).transpose(0, 1).cpu())

                if c0_list:
                    C0_g = torch.cat(c0_list, dim=0)
                    C1_g = torch.cat(c1_list, dim=0)
                    pred_c = (C0_g @ lc_parts[0].to(ldev)) @ rc_parts[0].to(ldev) if lc_parts else torch.zeros_like(C0_g)
                    Ec = (C1_g - C0_g) - pred_c
                    Kc = C0_g @ C0_g.transpose(0, 1)
                    Mc = Kc.shape[0]
                    damp_c = 0.40 * float(torch.trace(Kc).item() / max(Mc, 1)) + 1e-5
                    alp_c = _safe_cholesky_solve(Kc, Ec, damp_c)
                    qc, rc_m = _safe_qr_reduced(C0_g.transpose(0, 1))
                    u_c, s_c, vh_c = _safe_fast_svd(rc_m @ alp_c)
                    rk_c = min(inter_rank, int((s_c > 1e-6).sum().item()))
                    if rk_c > 0:
                        lc_parts.append((qc.cpu() @ (u_c[:, :rk_c] * s_c[:rk_c].unsqueeze(0))) * 0.80)
                        rc_parts.append(vh_c[:rk_c, :])

                if lc_parts:
                    L_comp_t = torch.cat(lc_parts, dim=1).to(device=ldev, dtype=torch.bfloat16).contiguous()
                    R_comp_t = torch.cat(rc_parts, dim=0).to(device=ldev, dtype=torch.bfloat16).contiguous()

            if sp_i not in self._gpu_knw_cache:
                self._gpu_knw_cache[sp_i] = kvd.k_norm_weight.to(ldev) if kvd.k_norm_weight is not None else None
            if sp_i not in self._gpu_cnw_cache:
                self._gpu_cnw_cache[sp_i] = kvd.comp_norm_weight.to(ldev) if kvd.comp_norm_weight is not None else None

            ops.append(
                FrontierLayerPatchOp(
                    spec_idx=sp_i,
                    cache_idx=ci,
                    device=ldev,
                    n_kv_heads=kvd.n_kv_heads,
                    head_dim=kvd.head_dim,
                    rot_dim=kvd.rot_dim,
                    rot_mode=kvd.rot_mode,
                    rope_layer_type=kvd.rope_layer_type,
                    is_mrope_3d=kvd.is_mrope_3d,
                    has_k_norm=kvd.has_k_norm,
                    k_norm_weight=self._gpu_knw_cache[sp_i],
                    has_v_norm=kvd.has_v_norm,
                    shared_kv_storage=kvd.shared_kv_storage,
                    L_patch=L_cat,
                    R_patch=R_cat,
                    local_rank=r_loc_cur,
                    compress_rate=kvd.compress_rate,
                    comp_has_norm=kvd.comp_has_norm,
                    comp_norm_weight=self._gpu_cnw_cache[sp_i],
                    L_comp=L_comp_t,
                    R_comp=R_comp_t,
                )
            )

        return FrontierPatchPlan(slot_name=slot_name, operators=ops)

    @torch.no_grad()
    def _calibrate_decoupled_scales(self, plan: FrontierPatchPlan, val_seqs: Sequence[Any]) -> None:
        """Principled decoupled shrinkage calibration for local (`alpha_z`) and inter-layer (`beta_z`)
        low-rank KV patches on strictly held-out validation sequences (no hardcoded layer-count cap):
            S'_{l,b} = S_{l,b} + alpha_{z(l)} * Delta S^{local}_{l,b} + beta_{z(l)} * Delta S^{inter}_{l,b}
        Each item in `val_seqs` may be either a `torch.Tensor` (`[1, T]`) or a 3-tuple `(pref_ids, cont_ids, target_start_idx)`.
        """
        n_ops = len(plan.operators)
        if n_ops == 0 or not val_seqs:
            return
        third = max(1, n_ops // 3)
        max_vlen = max(
            (int(s.shape[1]) if isinstance(s, torch.Tensor) else int(s[0].shape[1]) + int(s[1].shape[1]))
            for s in val_seqs
        ) + 64
        eng = FrontierFusedSparsePagedEngine(self.spec, plan, max_rope_len=max_vlen)

        saved_cur_slot = {
            k: w.committed_slots.get(plan.slot_name, None)
            for k, w in self.wrapped_modules.items()
        }
        prepared = []
        for item in val_seqs:
            if isinstance(item, tuple) and len(item) == 3:
                pref, cont, t_start = item
                sp = int(pref.shape[1])
                L_c = int(cont.shape[1])
                s_idx = max(0, int(t_start) - 1)
                e_idx = max(s_idx + 1, L_c - 1)
                rel_t = 0.06
            else:
                seq = item
                T_tot = int(seq.shape[1])
                if T_tot < 48:
                    continue
                cont_len = min(128, max(32, T_tot // 8))
                sp = ((T_tot - cont_len) // 16) * 16
                if sp < 32:
                    continue
                pref = seq[:, :sp]
                cont = seq[:, sp:]
                s_idx = 0
                e_idx = int(cont.shape[1])
                rel_t = 0.06

            for k_w, w in self.wrapped_modules.items():
                w.committed_slots.pop(plan.slot_name, None)
            vmask, _ = self.profile_session_page_activity(pref, block_size=16, rel_tol=rel_t)
            nb = (sp + 15) // 16
            if not vmask.active_block_indices:
                vmask = BlockActivityMask(16, list(range(nb)), nb)
            kv_base = self.model(input_ids=pref.to(self.embed_device), use_cache=True).past_key_values

            for k_w, w in self.wrapped_modules.items():
                if saved_cur_slot[k_w] is not None:
                    w.committed_slots[plan.slot_name] = saved_cur_slot[k_w]
            kv_ora = self.model(input_ids=pref.to(self.embed_device), use_cache=True).past_key_values
            lg_ora = self.model(input_ids=cont.to(self.embed_device), past_key_values=kv_ora, use_cache=False).logits[0][s_idx:e_idx].float()
            lp_ora = F.log_softmax(lg_ora, dim=-1)
            p_ora = lp_ora.exp()
            del kv_ora
            prepared.append((kv_base, sp, cont.to(self.embed_device), s_idx, e_idx, p_ora, lp_ora, vmask))

        for k_w, w in self.wrapped_modules.items():
            if saved_cur_slot[k_w] is not None:
                w.committed_slots[plan.slot_name] = saved_cur_slot[k_w]
        if not prepared:
            return

        has_inter = any(op.L_patch.shape[1] > op.local_rank for op in plan.operators)

        def _set_ab(az: Sequence[float], bz: Sequence[float]) -> None:
            for idx_op, op in enumerate(plan.operators):
                z = 0 if idx_op < third else (1 if idx_op < 2 * third else 2)
                op.scale = float(az[z])
                op.beta_scale = float(bz[z]) if has_inter else 0.0
            eng.update_plan(plan)

        def _eval_ab(az: Sequence[float], bz: Sequence[float]) -> float:
            is_zero = all(abs(x) < 1e-8 for x in az) and (not has_inter or all(abs(x) < 1e-8 for x in bz))
            if not is_zero:
                _set_ab(az, bz)
            tot_kl = 0.0
            for kv_b, sp_l, cont_g, s_i, e_i, p_ora, lp_ora, fmask in prepared:
                kv_c = clone_hybrid_cache(kv_b) if is_zero else eng.apply_to_hybrid_cache(kv_b, fmask, sp_l, in_place=False)
                lg_c = self.model(input_ids=cont_g, past_key_values=kv_c, use_cache=False).logits[0][s_i:e_i].float()
                lp_c = F.log_softmax(lg_c, dim=-1)
                tot_kl += float((p_ora * (lp_ora - lp_c)).sum(dim=-1).mean().item())
                del kv_c
            return tot_kl / len(prepared)

        kl_zero = _eval_ab([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])

        # Stage 1: Pure local shrinkage search (beta = 0)
        best_loc_a = [0.0, 0.0, 0.0]
        kl_best_loc = kl_zero
        for a_u in (0.06, 0.14, 0.25, 0.40, 0.60, 0.80, 1.0):
            kl = _eval_ab([a_u, a_u, a_u], [0.0, 0.0, 0.0])
            if kl < kl_best_loc:
                kl_best_loc = kl
                best_loc_a = [a_u, a_u, a_u]

        # Stage 2: Joint 2D search over uniform (alpha, beta)
        best_a = list(best_loc_a)
        best_b = [0.0, 0.0, 0.0]
        best_kl = kl_best_loc
        if has_inter:
            joint_cands = (
                (0.08, 0.06), (0.15, 0.10), (0.25, 0.15), (0.25, 0.30),
                (0.40, 0.20), (0.40, 0.40), (0.60, 0.25), (0.60, 0.50),
                (0.75, 0.35), (0.75, 0.65), (0.90, 0.50), (0.90, 0.85),
            )
            for a_u, b_u in joint_cands:
                kl = _eval_ab([a_u, a_u, a_u], [b_u, b_u, b_u])
                if kl < best_kl:
                    best_kl = kl
                    best_a = [a_u, a_u, a_u]
                    best_b = [b_u, b_u, b_u]

        # Stage 3: Per-zone (early / mid / late) coordinate refinement
        for zi in range(3):
            cur_a = best_a[zi]
            step_a = max(0.08, round(0.35 * max(cur_a, 0.25), 2))
            for cand_a in (0.0, max(0.0, round(cur_a - step_a, 3)), min(1.0, round(cur_a + step_a, 3))):
                if abs(cand_a - cur_a) < 1e-6:
                    continue
                tr_a = list(best_a)
                tr_a[zi] = cand_a
                kl = _eval_ab(tr_a, best_b)
                if kl < best_kl:
                    best_kl = kl
                    best_a = tr_a

        if has_inter:
            kl_with_loc_zones = _eval_ab(best_a, [0.0, 0.0, 0.0])
            if kl_with_loc_zones < kl_best_loc:
                kl_best_loc = kl_with_loc_zones
                best_loc_a = list(best_a)
            for zi in range(3):
                cur_b = best_b[zi]
                step_b = max(0.08, round(0.35 * max(cur_b, 0.25), 2))
                for cand_b in (0.0, max(0.0, round(cur_b - step_b, 3)), min(1.0, round(cur_b + step_b, 3))):
                    if abs(cand_b - cur_b) < 1e-6:
                        continue
                    tr_b = list(best_b)
                    tr_b[zi] = cand_b
                    kl = _eval_ab(best_a, tr_b)
                    if kl < best_kl:
                        best_kl = kl
                        best_b = tr_b

            # Variance-shrinkage gate: only keep inter-layer residual if it improves over best local-only by >= 0.5%
            if best_kl >= kl_best_loc * 0.995:
                best_a = list(best_loc_a)
                best_b = [0.0, 0.0, 0.0]
                best_kl = kl_best_loc

        # Non-degradation shrinkage gate: fall back to exact zero update if gain over Projected-Stale < 0.5%
        if best_kl >= kl_zero * 0.995:
            best_a = [0.0, 0.0, 0.0]
            best_b = [0.0, 0.0, 0.0]
            best_kl = kl_zero

        _set_ab(best_a, best_b)
        if self.spec.arch_family == "deepseek_v4":
            saved_lc = [(op.L_comp, op.R_comp) for op in plan.operators]
            for op in plan.operators:
                op.L_comp = None
                op.R_comp = None
            kl_nocomp = _eval_ab(best_a, best_b)
            if kl_nocomp > best_kl:
                for op, (lc, rc) in zip(plan.operators, saved_lc):
                    op.L_comp = lc
                    op.R_comp = rc

    @torch.no_grad()
    def _calibrate_nonexpansive_scale(self, plan: FrontierPatchPlan, val_seqs: List[torch.Tensor]) -> None:
        self._calibrate_decoupled_scales(plan, val_seqs)


# ===========================================================================
# 6. Multi-Architecture LRAgent Baseline (`FrontierLRAgentRunner`)
# ===========================================================================


class FrontierLRAgentRunner:
    """Multi-GPU, Multi-Architecture implementation of LRAgent (Jeon et al., ICML 2026):
    Shared-A frozen down-projections + intra-layer low-rank KV cache reconstruction (`delta_h = 0`).
    """

    def __init__(self, model: nn.Module, spec: FrontierBackboneSpec, lora_rank: int = 8, lora_alpha: float = 16.0, seed: int = 606) -> None:
        self.model = model
        self.spec = spec
        self.mgr = FrontierEvoKVManager(model, spec, lora_rank=lora_rank, lora_alpha=lora_alpha, shield_enabled=False)
        self.mgr._wrap_target_modules()
        self.pre_k_gain: Dict[int, torch.Tensor] = {}
        self.pre_v_gain: Dict[int, torch.Tensor] = {}

        for idx, (_, w) in enumerate(self.mgr.wrapped_modules.items()):
            w.reset_ttt_slot(seed=seed + idx)
            w.ttt_A.requires_grad_(False)
            w.ttt_active = False

    @torch.no_grad()
    def capture_shared_a_cache(self, prefix_ids: torch.Tensor) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        saved_slots = {k: dict(w.committed_slots) for k, w in self.mgr.wrapped_modules.items()}
        for w in self.mgr.wrapped_modules.values():
            w.committed_slots.clear()
            w.ttt_active = False

        zk: Dict[int, torch.Tensor] = {}
        zv: Dict[int, torch.Tensor] = {}
        hooks = []
        arch = self.spec.arch_family

        for sp_i, kvd in enumerate(self.spec.kv_specs):
            li = kvd.decoder_idx
            k_key = (li, "attn.kv_proj" if arch == "deepseek_v4" else "attn.k_proj")
            v_key = k_key if kvd.k_eq_v_proj else (li, "attn.v_proj")
            wk_m = self.mgr.wrapped_modules.get(k_key)
            wv_m = self.mgr.wrapped_modules.get(v_key)
            if wk_m is None or wv_m is None:
                continue

            def _mk_cap(idx_s: int, kv_d: FrontierKVProducerSpec, wkm: NullspaceShieldedLinear, wvm: NullspaceShieldedLinear):
                def _hk(_mod, args):
                    x0 = args[0].detach().float()
                    ldev = x0.device
                    zk[idx_s] = (x0 @ wkm.ttt_A.detach().float().transpose(0, 1)).to(torch.bfloat16).cpu()
                    zv[idx_s] = zk[idx_s] if kv_d.k_eq_v_proj else (x0 @ wvm.ttt_A.detach().float().transpose(0, 1)).to(torch.bfloat16).cpu()
                    if idx_s not in self.pre_k_gain:
                        if kv_d.has_k_norm:
                            k_raw = (x0[0, 1:] @ wkm.base_linear.weight.detach().float().transpose(0, 1)).view(-1, kv_d.n_kv_heads, kv_d.head_dim)
                            rms_k = torch.sqrt(k_raw.pow(2).mean(dim=-1).mean(dim=0) + 1e-6)
                            gk = (1.0 / rms_k).unsqueeze(-1).expand(kv_d.n_kv_heads, kv_d.head_dim).reshape(-1)
                            if kv_d.k_norm_weight is not None:
                                gk = gk * kv_d.k_norm_weight.to(ldev).float().repeat(kv_d.n_kv_heads)
                            self.pre_k_gain[idx_s] = gk.cpu()
                        else:
                            self.pre_k_gain[idx_s] = torch.ones(kv_d.d_kv, dtype=torch.float32)
                        if kv_d.has_v_norm:
                            v_raw = (x0[0, 1:] @ wvm.base_linear.weight.detach().float().transpose(0, 1)).view(-1, kv_d.n_kv_heads, kv_d.head_dim)
                            rms_v = torch.sqrt(v_raw.pow(2).mean(dim=-1).mean(dim=0) + 1e-6)
                            self.pre_v_gain[idx_s] = (1.0 / rms_v).unsqueeze(-1).expand(kv_d.n_kv_heads, kv_d.head_dim).reshape(-1).cpu()
                        else:
                            self.pre_v_gain[idx_s] = torch.ones(kv_d.d_kv, dtype=torch.float32)
                return _hk

            hooks.append(wk_m.base_linear.register_forward_pre_hook(_mk_cap(sp_i, kvd, wk_m, wv_m)))

        _ = self.model(input_ids=prefix_ids.to(self.mgr.embed_device), use_cache=False)
        for h in hooks:
            h.remove()
        for k, w in self.mgr.wrapped_modules.items():
            w.committed_slots.update(saved_slots[k])
        return zk, zv

    def train_shared_a_ttt(
        self,
        slot_name: str,
        ttt_ids: torch.Tensor,
        steps: int = 6,
        lr: float = 2.5e-3,
        loss_mask: Optional[torch.Tensor] = None,
    ) -> None:
        ids = ttt_ids.to(self.mgr.embed_device)
        dev_b: Dict[torch.device, List[nn.Parameter]] = defaultdict(list)
        for w in self.mgr.wrapped_modules.values():
            with torch.no_grad():
                w.ttt_B.zero_()
            w.ttt_A.requires_grad_(False)
            w.ttt_B.requires_grad_(True)
            w.ttt_active = True
            dev_b[w.ttt_B.device].append(w.ttt_B)

        use_gc = hasattr(self.model, "gradient_checkpointing_enable") and self.spec.arch_family in ("qwen3_5", "gemma4", "deepseek_v4")
        was_train = self.model.training
        if use_gc:
            self.model.train()
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        try:
            opts = [torch.optim.AdamW(ps, lr=lr, weight_decay=0.0, foreach=False) for ps in dev_b.values()]
            for _ in range(steps):
                for opt in opts:
                    opt.zero_grad(set_to_none=True)
                out = self.model(input_ids=ids, use_cache=False)
                logits = out.logits[:, :-1, :].float()
                targets = ids[:, 1:].to(logits.device)
                if loss_mask is not None:
                    m = loss_mask.to(logits.device)[:, 1:].float()
                    per_tok = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none").view_as(targets)
                    loss = (per_tok * m).sum() / (m.sum() + 1e-6)
                else:
                    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
                loss.backward()
                for ps in dev_b.values():
                    torch.nn.utils.clip_grad_norm_(ps, 1.0)
                for opt in opts:
                    opt.step()
        finally:
            if use_gc:
                if hasattr(self.model, "gradient_checkpointing_disable"):
                    self.model.gradient_checkpointing_disable()
                self.model.train(was_train)

        for w in self.mgr.wrapped_modules.values():
            w.commit_ttt_slot(slot_name)

    @torch.no_grad()
    def reconstruct_kv_cache(
        self,
        base_kv: DynamicCache,
        shared_cache: Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]],
        slot_name: str,
        total_seq_len: int,
    ) -> DynamicCache:
        out = clone_hybrid_cache(base_kv)
        zk_d, zv_d = shared_cache
        arch = self.spec.arch_family

        for sp_i, kvd in enumerate(self.spec.kv_specs):
            ci = kvd.cache_idx
            li = kvd.decoder_idx
            k_key = (li, "attn.kv_proj" if arch == "deepseek_v4" else "attn.k_proj")
            v_key = k_key if kvd.k_eq_v_proj else (li, "attn.v_proj")
            wk_m = self.mgr.wrapped_modules.get(k_key)
            wv_m = self.mgr.wrapped_modules.get(v_key)
            if wk_m is None or wv_m is None or slot_name not in wk_m.committed_slots or sp_i not in zk_d:
                continue

            lyr = out.layers[ci]
            k_src = lyr.keys
            ldev = k_src.device
            L_k = int(k_src.shape[2])
            pos_off = max(0, total_seq_len - L_k)
            st_i = 1 if pos_off == 0 else 0
            if L_k <= st_i:
                continue

            Bk, _ = wk_m.committed_slots[slot_name]
            Bv, _ = wv_m.committed_slots[slot_name]
            zk = zk_d[sp_i][:, pos_off + st_i : total_seq_len, :].to(ldev).float()
            zv = zv_d[sp_i][:, pos_off + st_i : total_seq_len, :].to(ldev).float()

            cos_t, sin_t = query_frontier_rope_fp32(
                self.spec.rotary_emb,
                total_seq_len,
                kvd.head_dim,
                ldev,
                layer_type=kvd.rope_layer_type,
                rot_mode=kvd.rot_mode,
                is_mrope_3d=kvd.is_mrope_3d,
            )
            c_sl = cos_t[:, :, pos_off + st_i : total_seq_len, :]
            s_sl = sin_t[:, :, pos_off + st_i : total_seq_len, :]
            k_un = frontier_rope_unwrap_fp32(k_src[:, :, st_i:L_k, :], c_sl, s_sl, rot_mode=kvd.rot_mode).float()

            gk = self.pre_k_gain[sp_i].to(ldev)
            dk = ((zk @ Bk.transpose(0, 1)) * gk.view(1, 1, -1)).view(1, L_k - st_i, kvd.n_kv_heads, kvd.head_dim).transpose(1, 2)

            if kvd.shared_kv_storage:
                kp = (k_un + dk).to(k_src.dtype)
                kp, _ = spherical_knorm_vnorm_project(
                    kp, kp, kvd.has_k_norm, kvd.k_norm_weight.to(ldev) if kvd.k_norm_weight is not None else None, False, k_base=k_un
                )
                k_new = k_src.clone()
                k_new[:, :, st_i:L_k, :] = frontier_rope_wrap_fp32(kp, c_sl, s_sl, rot_mode=kvd.rot_mode)
                lyr.keys = k_new
                lyr.values = k_new
            else:
                v_src = lyr.values
                v_un = v_src[:, :, st_i:L_k, :].float()
                gv = self.pre_v_gain[sp_i].to(ldev)
                dv = ((zv @ Bv.transpose(0, 1)) * gv.view(1, 1, -1)).view(1, L_k - st_i, kvd.n_kv_heads, kvd.head_dim).transpose(1, 2)
                kp = (k_un + dk).to(k_src.dtype)
                vp = (v_un + dv).to(v_src.dtype)
                kp, vp = spherical_knorm_vnorm_project(
                    kp,
                    vp,
                    kvd.has_k_norm,
                    kvd.k_norm_weight.to(ldev) if kvd.k_norm_weight is not None else None,
                    kvd.has_v_norm,
                    k_base=k_un,
                    v_base=v_un,
                )
                k_new = k_src.clone()
                v_new = v_src.clone()
                k_new[:, :, st_i:L_k, :] = frontier_rope_wrap_fp32(kp, c_sl, s_sl, rot_mode=kvd.rot_mode)
                v_new[:, :, st_i:L_k, :] = vp
                lyr.keys = k_new
                lyr.values = v_new
        return out

    def unwrap(self) -> None:
        self.mgr.unwrap()
