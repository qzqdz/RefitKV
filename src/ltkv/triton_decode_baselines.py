"""Apples-to-Apples Fused Split-K Triton FlashDecoding Baselines for EvoKV vs. ForkKV & LRAgent.

Provides three matched Split-K Triton FlashDecoding kernels operating on identical GPU layouts,
grid configurations, online FP32 softmax accumulators, and zero intermediate `[H_q, T]` HBM writes:
  1. `evokv_single_pool_decode_triton`: Standard single-pool FlashDecoding (0% extra KV reads).
  2. `forkkv_fused_dual_pool_decode_triton`: True fused dual-pool FlashDecoding reading
     `(K_base, K_res, V_base, V_res)` directly into SRAM registers (zero `K_base + K_res` HBM writes).
  3. `lragent_fused_flash_lora_decode_triton`: True fused Flash-LoRA-Attention (LRAgent, ICML 2026)
     pre-projecting `Q @ B_K` once, reading `(K_base, V_base, Z_K, Z_V)` in SRAM tiles, accumulating
     `P V_base` and `P Z_V` in FP32 registers, and applying `(P Z_V) B_V^T` at the epilogue.

Supports arbitrary power-of-two `D_h in {128, 256, 512}` (including DeepSeek-V4 Shared-KV MQA 512-dim)
and GQA head grouping (`H_q >= H_kv`).
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _decode_splitk_stage1_kernel(
    q_ptr,
    qb_ptr,
    kb_ptr,
    vb_ptr,
    kr_ptr,
    vr_ptr,
    zk_ptr,
    zv_ptr,
    m_part_ptr,
    l_part_ptr,
    o_part_ptr,
    z_part_ptr,
    T,
    sm_scale,
    stride_q_h,
    stride_qb_h,
    stride_k_h,
    stride_k_t,
    stride_z_t,
    stride_mp_h,
    stride_op_h,
    stride_op_s,
    stride_zp_h,
    stride_zp_s,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    D_H: tl.constexpr,
    R_LR: tl.constexpr,
    N_SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MODE: tl.constexpr,       # 0 = EvoKV single-pool, 1 = ForkKV fused dual-pool, 2 = LRAgent fused Flash-LoRA
    SHARED_KV: tl.constexpr,  # True when K === V (DeepSeek-V4 MQA: single tensor read per split!)
):
    pid_h = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1).to(tl.int64)
    if pid_h >= H_Q:
        return

    grp = H_Q // H_KV
    kv_h = pid_h // grp

    split_len = (T + N_SPLITS - 1) // N_SPLITS
    t_start = pid_s * split_len
    t_end = tl.minimum(T, t_start + split_len)

    d_offs = tl.arange(0, D_H).to(tl.int64)
    q = tl.load(q_ptr + pid_h * stride_q_h + d_offs).to(tl.float32)

    if MODE == 2:
        r_offs = tl.arange(0, R_LR).to(tl.int64)
        qb = tl.load(qb_ptr + pid_h * stride_qb_h + r_offs).to(tl.float32)

    m_i = tl.full((), -1.0e9, dtype=tl.float32)
    l_i = tl.zeros((), dtype=tl.float32)
    acc_o = tl.zeros((D_H,), dtype=tl.float32)
    if MODE == 2:
        acc_z = tl.zeros((R_LR,), dtype=tl.float32)

    n_offs = tl.arange(0, BLOCK_N).to(tl.int64)
    k_h_off = kv_h * stride_k_h

    for t0 in range(t_start, t_end, BLOCK_N):
        t_idx = t0 + n_offs
        valid = t_idx < t_end
        kv_tile_off = k_h_off + t_idx[:, None] * stride_k_t + d_offs[None, :]

        kb = tl.load(kb_ptr + kv_tile_off, mask=valid[:, None], other=0.0).to(tl.float32)
        if MODE == 1:
            kr = tl.load(kr_ptr + kv_tile_off, mask=valid[:, None], other=0.0).to(tl.float32)
            k_eff = kb + kr
        else:
            k_eff = kb

        qk = tl.sum(k_eff * q[None, :], axis=1)
        if MODE == 2:
            z_off = t_idx[:, None] * stride_z_t + r_offs[None, :]
            zk = tl.load(zk_ptr + z_off, mask=valid[:, None], other=0.0).to(tl.float32)
            qk = qk + tl.sum(zk * qb[None, :], axis=1)

        qk = tl.where(valid, qk * sm_scale, -1.0e9)
        m_ij = tl.max(qk, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(valid, tl.exp(qk - m_new), 0.0)
        l_new = l_i * alpha + tl.sum(p, axis=0)

        if SHARED_KV:
            v_eff = k_eff
        else:
            vb = tl.load(vb_ptr + kv_tile_off, mask=valid[:, None], other=0.0).to(tl.float32)
            if MODE == 1:
                vr = tl.load(vr_ptr + kv_tile_off, mask=valid[:, None], other=0.0).to(tl.float32)
                v_eff = vb + vr
            else:
                v_eff = vb

        acc_o = acc_o * alpha + tl.sum(p[:, None] * v_eff, axis=0)
        if MODE == 2:
            zv = tl.load(zv_ptr + t_idx[:, None] * stride_z_t + r_offs[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
            acc_z = acc_z * alpha + tl.sum(p[:, None] * zv, axis=0)

        m_i = m_new
        l_i = l_new

    tl.store(m_part_ptr + pid_h * stride_mp_h + pid_s, m_i)
    tl.store(l_part_ptr + pid_h * stride_mp_h + pid_s, l_i)
    tl.store(o_part_ptr + pid_h * stride_op_h + pid_s * stride_op_s + d_offs, acc_o)
    if MODE == 2:
        tl.store(z_part_ptr + pid_h * stride_zp_h + pid_s * stride_zp_s + r_offs, acc_z)


@triton.jit
def _decode_splitk_reduce_kernel(
    m_part_ptr,
    l_part_ptr,
    o_part_ptr,
    z_part_ptr,
    o_out_ptr,
    z_out_ptr,
    stride_mp_h,
    stride_op_h,
    stride_op_s,
    stride_zp_h,
    stride_zp_s,
    stride_out_h,
    stride_zout_h,
    H_Q: tl.constexpr,
    D_H: tl.constexpr,
    R_LR: tl.constexpr,
    N_SPLITS: tl.constexpr,
    HAS_Z: tl.constexpr,
):
    pid_h = tl.program_id(0).to(tl.int64)
    if pid_h >= H_Q:
        return

    s_offs = tl.arange(0, N_SPLITS).to(tl.int64)
    ms = tl.load(m_part_ptr + pid_h * stride_mp_h + s_offs)
    ls = tl.load(l_part_ptr + pid_h * stride_mp_h + s_offs)
    m_max = tl.max(ms, axis=0)
    w = tl.exp(ms - m_max)
    l_tot = tl.maximum(tl.sum(ls * w, axis=0), 1e-12)
    inv_l = w / l_tot

    d_offs = tl.arange(0, D_H).to(tl.int64)
    o_tiles = tl.load(o_part_ptr + pid_h * stride_op_h + s_offs[:, None] * stride_op_s + d_offs[None, :])
    o_final = tl.sum(o_tiles * inv_l[:, None], axis=0).to(tl.bfloat16)
    tl.store(o_out_ptr + pid_h * stride_out_h + d_offs, o_final)

    if HAS_Z:
        r_offs = tl.arange(0, R_LR).to(tl.int64)
        z_tiles = tl.load(z_part_ptr + pid_h * stride_zp_h + s_offs[:, None] * stride_zp_s + r_offs[None, :])
        z_final = tl.sum(z_tiles * inv_l[:, None], axis=0).to(tl.bfloat16)
        tl.store(z_out_ptr + pid_h * stride_zout_h + r_offs, z_final)


class FusedTritonDecodeBenchmark:
    """Preallocates split-K workspaces once and executes matched Triton FlashDecoding for
    EvoKV (single-pool), ForkKV (fused dual-pool), and LRAgent (fused Flash-LoRA-Attention).
    """

    def __init__(
        self,
        n_q_heads: int,
        n_kv_heads: int,
        head_dim: int,
        rank: int = 16,
        shared_kv: bool = False,
        n_splits: int = 32,
        block_n: int = 64,
        device: torch.device = torch.device("cuda"),
    ) -> None:
        self.n_q = n_q_heads
        self.n_kv = n_kv_heads
        self.d_h = head_dim
        self.rank = rank
        self.shared_kv = shared_kv
        self.n_splits = n_splits
        self.block_n = block_n
        self.sm_scale = 1.0 / math.sqrt(float(head_dim))

        self.m_part = torch.empty((n_q_heads, n_splits), device=device, dtype=torch.float32)
        self.l_part = torch.empty((n_q_heads, n_splits), device=device, dtype=torch.float32)
        self.o_part = torch.empty((n_q_heads, n_splits, head_dim), device=device, dtype=torch.float32)
        self.z_part = torch.empty((n_q_heads, n_splits, rank), device=device, dtype=torch.float32)
        self.o_out = torch.empty((1, n_q_heads, 1, head_dim), device=device, dtype=torch.bfloat16)
        self.z_out = torch.empty((n_q_heads, rank), device=device, dtype=torch.bfloat16)
        self._dummy = torch.empty((1,), device=device, dtype=torch.bfloat16)

    def run_evokv_single_pool(self, q: torch.Tensor, k_base: torch.Tensor, v_base: torch.Tensor) -> torch.Tensor:
        T = int(k_base.shape[2])
        q2 = q.view(self.n_q, self.d_h)
        kb3 = k_base[0]
        vb3 = v_base[0]
        _decode_splitk_stage1_kernel[(self.n_q, self.n_splits)](
            q2, self._dummy, kb3, vb3, self._dummy, self._dummy, self._dummy, self._dummy,
            self.m_part, self.l_part, self.o_part, self.z_part,
            T, self.sm_scale,
            q2.stride(0), 1, kb3.stride(0), kb3.stride(1), 1,
            self.m_part.stride(0), self.o_part.stride(0), self.o_part.stride(1),
            self.z_part.stride(0), self.z_part.stride(1),
            H_Q=self.n_q, H_KV=self.n_kv, D_H=self.d_h, R_LR=self.rank,
            N_SPLITS=self.n_splits, BLOCK_N=self.block_n, MODE=0, SHARED_KV=self.shared_kv,
        )
        o2 = self.o_out.view(self.n_q, self.d_h)
        _decode_splitk_reduce_kernel[(self.n_q,)](
            self.m_part, self.l_part, self.o_part, self.z_part, o2, self.z_out,
            self.m_part.stride(0), self.o_part.stride(0), self.o_part.stride(1),
            self.z_part.stride(0), self.z_part.stride(1), o2.stride(0), self.z_out.stride(0),
            H_Q=self.n_q, D_H=self.d_h, R_LR=self.rank, N_SPLITS=self.n_splits, HAS_Z=False,
        )
        return self.o_out

    def run_forkkv_fused_dual_pool(
        self,
        q: torch.Tensor,
        k_base: torch.Tensor,
        v_base: torch.Tensor,
        k_res: torch.Tensor,
        v_res: torch.Tensor,
    ) -> torch.Tensor:
        T = int(k_base.shape[2])
        q2 = q.view(self.n_q, self.d_h)
        kb3, vb3 = k_base[0], v_base[0]
        kr3, vr3 = k_res[0], v_res[0]
        _decode_splitk_stage1_kernel[(self.n_q, self.n_splits)](
            q2, self._dummy, kb3, vb3, kr3, vr3, self._dummy, self._dummy,
            self.m_part, self.l_part, self.o_part, self.z_part,
            T, self.sm_scale,
            q2.stride(0), 1, kb3.stride(0), kb3.stride(1), 1,
            self.m_part.stride(0), self.o_part.stride(0), self.o_part.stride(1),
            self.z_part.stride(0), self.z_part.stride(1),
            H_Q=self.n_q, H_KV=self.n_kv, D_H=self.d_h, R_LR=self.rank,
            N_SPLITS=self.n_splits, BLOCK_N=self.block_n, MODE=1, SHARED_KV=self.shared_kv,
        )
        o2 = self.o_out.view(self.n_q, self.d_h)
        _decode_splitk_reduce_kernel[(self.n_q,)](
            self.m_part, self.l_part, self.o_part, self.z_part, o2, self.z_out,
            self.m_part.stride(0), self.o_part.stride(0), self.o_part.stride(1),
            self.z_part.stride(0), self.z_part.stride(1), o2.stride(0), self.z_out.stride(0),
            H_Q=self.n_q, D_H=self.d_h, R_LR=self.rank, N_SPLITS=self.n_splits, HAS_Z=False,
        )
        return self.o_out

    def run_lragent_fused_flash_lora(
        self,
        q: torch.Tensor,
        k_base: torch.Tensor,
        v_base: torch.Tensor,
        z_k: torch.Tensor,
        z_v: torch.Tensor,
        b_k: torch.Tensor,
        b_v: torch.Tensor,
    ) -> torch.Tensor:
        T = int(k_base.shape[2])
        grp = self.n_q // self.n_kv
        q2 = q.view(self.n_q, self.d_h)
        # Pre-project query into rank-r space: [H_kv, grp, d_h] @ [H_kv, d_h, r] -> [H_q, r]
        q_bk = torch.bmm(q.view(self.n_kv, grp, self.d_h), b_k).view(self.n_q, self.rank).contiguous()
        kb3, vb3 = k_base[0], v_base[0]
        zk2, zv2 = z_k[0], z_v[0]
        _decode_splitk_stage1_kernel[(self.n_q, self.n_splits)](
            q2, q_bk, kb3, vb3, self._dummy, self._dummy, zk2, zv2,
            self.m_part, self.l_part, self.o_part, self.z_part,
            T, self.sm_scale,
            q2.stride(0), q_bk.stride(0), kb3.stride(0), kb3.stride(1), zk2.stride(0),
            self.m_part.stride(0), self.o_part.stride(0), self.o_part.stride(1),
            self.z_part.stride(0), self.z_part.stride(1),
            H_Q=self.n_q, H_KV=self.n_kv, D_H=self.d_h, R_LR=self.rank,
            N_SPLITS=self.n_splits, BLOCK_N=self.block_n, MODE=2, SHARED_KV=self.shared_kv,
        )
        o2 = self.o_out.view(self.n_q, self.d_h)
        _decode_splitk_reduce_kernel[(self.n_q,)](
            self.m_part, self.l_part, self.o_part, self.z_part, o2, self.z_out,
            self.m_part.stride(0), self.o_part.stride(0), self.o_part.stride(1),
            self.z_part.stride(0), self.z_part.stride(1), o2.stride(0), self.z_out.stride(0),
            H_Q=self.n_q, D_H=self.d_h, R_LR=self.rank, N_SPLITS=self.n_splits, HAS_Z=True,
        )
        # Epilogue low-rank V projection: [H_kv, grp, r] @ [H_kv, r, d_h] -> [1, H_q, 1, d_h]
        o_lr = torch.bmm(self.z_out.view(self.n_kv, grp, self.rank), b_v.transpose(1, 2)).view(1, self.n_q, 1, self.d_h)
        return self.o_out + o_lr
