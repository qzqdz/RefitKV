"""Core primitives for Nullspace-Shielded KV Invariance & Incremental Rank-R KV Patching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def rope_wrap_fp32(k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    kf = k.float()
    return ((kf * cos.float()) + (_rotate_half(kf) * sin.float())).to(k.dtype)


def rope_unwrap_fp32(k_rot: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    kf = k_rot.float()
    return ((kf * cos.float()) - (_rotate_half(kf) * sin.float())).to(k_rot.dtype)


def qknorm_spherical_project(
    k_pre_rope: torch.Tensor,
    k_norm_weight: Optional[torch.Tensor],
    eps: float = 1e-6,
) -> torch.Tensor:
    """Projects per-head pre-RoPE keys [B, H_kv, T, D_h] onto the RMSNorm sphere if k_norm_weight is present."""
    if k_norm_weight is None:
        return k_pre_rope
    orig_dtype = k_pre_rope.dtype
    w = k_norm_weight.float().view(1, 1, 1, -1)
    u = k_pre_rope.float() / (w.sign() * torch.clamp(w.abs(), min=1e-5))
    rms = torch.rsqrt(u.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (u * rms * w).to(orig_dtype)


@dataclass
class BlockActivityMask:
    """Identifies which PagedAttention KV blocks require incremental patching upon an online LoRA update."""

    block_size: int
    active_block_indices: List[int]
    total_blocks: int

    @property
    def skip_ratio(self) -> float:
        if self.total_blocks == 0:
            return 1.0
        return 1.0 - (len(self.active_block_indices) / float(self.total_blocks))


class NullspaceKVInvarianceGuard:
    """Determines Paged KV block invariance using orthogonal complement energy ||(I - V_core V_core^T) X||_F."""

    def __init__(self, v_core: torch.Tensor, block_size: int = 16, rel_tol: float = 1e-3) -> None:
        # v_core: [d_in, r_core] with orthonormal columns
        q, _ = torch.linalg.qr(v_core.float().cpu(), mode="reduced")
        self.v_core = q
        self.block_size = block_size
        self.rel_tol = rel_tol

    @torch.no_grad()
    def classify_blocks(self, hidden_states: torch.Tensor) -> BlockActivityMask:
        """hidden_states: [T, d_in]. Returns blocks whose non-core residual exceeds rel_tol."""
        T, d = hidden_states.shape
        vc = self.v_core.to(device=hidden_states.device, dtype=torch.float32)
        xf = hidden_states.float()
        proj = (xf @ vc) @ vc.transpose(0, 1)
        orth = xf - proj

        n_blocks = (T + self.block_size - 1) // self.block_size
        active: List[int] = []
        for b in range(n_blocks):
            s, e = b * self.block_size, min(T, (b + 1) * self.block_size)
            ratio = float(orth[s:e].norm().item() / (xf[s:e].norm().item() + 1e-8))
            if ratio > self.rel_tol:
                active.append(b)
        return BlockActivityMask(block_size=self.block_size, active_block_indices=active, total_blocks=n_blocks)


class IncrementalRankRKVPatcher(nn.Module):
    """Applies O(T_active * R * d_kv) incremental KV patches when adapter weights step by delta_W = B_d @ A_d."""

    def __init__(self, n_kv_heads: int, head_dim: int, damping: float = 1e-2) -> None:
        super().__init__()
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.d_kv = n_kv_heads * head_dim
        self.damping = damping

    @torch.no_grad()
    def factorize_kv_step(
        self,
        W_K_prev: torch.Tensor,
        W_V_prev: torch.Tensor,
        delta_W_K: torch.Tensor,
        delta_W_V: torch.Tensor,
        max_rank: int = 16,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Builds compact rank-R transition factors (L_patch [2*d_kv, R], R_patch [R, 2*d_kv]) on CPU (SM120-safe).
        Maps joint [k_unroped, v] -> delta_[k_unroped, v] = s_prev @ L_patch @ R_patch.
        """
        W_prev = torch.cat([W_K_prev.float().cpu(), W_V_prev.float().cpu()], dim=0)  # [2*d_kv, d_model]
        dW = torch.cat([delta_W_K.float().cpu(), delta_W_V.float().cpu()], dim=0)    # [2*d_kv, d_model]

        # Low-rank SVD of dW = U_d @ S_d @ Vh_d (rank <= 2 * r_step)
        u_d, s_d, vh_d = torch.linalg.svd(dW, full_matrices=False)
        keep = min(max_rank, int((s_d > 1e-7).sum().item()))
        if keep == 0:
            z = torch.zeros((2 * self.d_kv, 0), dtype=torch.float32)
            return z, z.transpose(0, 1)

        u_k = u_d[:, :keep] * s_d[:keep].unsqueeze(0)  # [2*d_kv, R]
        vh_k = vh_d[:keep, :]                          # [R, d_model]

        # Minimum-norm recovery of (h @ vh_k^T) from s_prev = h @ W_prev^T:
        # L_patch = (W_prev W_prev^T + reg I)^{-1} (W_prev vh_k^T) in R^{2*d_kv x R}
        gram = W_prev @ W_prev.transpose(0, 1)
        reg = self.damping * float(torch.trace(gram) / gram.shape[0])
        L_patch = torch.linalg.solve(gram + reg * torch.eye(gram.shape[0]), W_prev @ vh_k.transpose(0, 1))
        R_patch = u_k.transpose(0, 1)  # [R, 2*d_kv]
        return L_patch, R_patch

    @torch.no_grad()
    def patch_active_blocks(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        L_patch: torch.Tensor,
        R_patch: torch.Tensor,
        mask: BlockActivityMask,
        k_norm_weight: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Patches only active KV blocks in-place on a cloned pair (keys, values) of shape [1, H_kv, T, D_h]."""
        if L_patch.shape[1] == 0 or len(mask.active_block_indices) == 0:
            return keys.clone(), values.clone()

        k_out = keys.clone()
        v_out = values.clone()
        T = keys.shape[2]
        dev, dt = keys.device, keys.dtype
        Lp = L_patch.to(device=dev, dtype=dt)
        Rp = R_patch.to(device=dev, dtype=dt)

        for b_idx in mask.active_block_indices:
            s, e = b_idx * mask.block_size, min(T, (b_idx + 1) * mask.block_size)
            n = e - s
            k_blk = rope_unwrap_fp32(k_out[:, :, s:e, :], cos[:, :, s:e, :], sin[:, :, s:e, :])
            v_blk = v_out[:, :, s:e, :]

            joint = torch.cat(
                [k_blk.transpose(1, 2).reshape(n, self.d_kv), v_blk.transpose(1, 2).reshape(n, self.d_kv)],
                dim=-1,
            )
            patched = joint + (joint @ Lp) @ Rp
            k_pre = patched[:, : self.d_kv].view(1, n, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v_new = patched[:, self.d_kv :].view(1, n, self.n_kv_heads, self.head_dim).transpose(1, 2)

            k_pre = qknorm_spherical_project(k_pre, k_norm_weight)
            k_out[:, :, s:e, :] = rope_wrap_fp32(k_pre, cos[:, :, s:e, :], sin[:, :, s:e, :])
            v_out[:, :, s:e, :] = v_new
        return k_out, v_out
