import torch
from ltkv import (
    IncrementalRankRKVPatcher,
    NullspaceKVInvarianceGuard,
    qknorm_spherical_project,
    rope_unwrap_fp32,
    rope_wrap_fp32,
)


def test_rope_invertibility_and_qknorm():
    torch.manual_seed(0)
    k = torch.randn(1, 4, 32, 64)
    half_theta = torch.randn(1, 1, 32, 32)
    theta = torch.cat([half_theta, half_theta], dim=-1)
    cos, sin = theta.cos(), theta.sin()
    k_rec = rope_unwrap_fp32(rope_wrap_fp32(k, cos, sin), cos, sin)
    assert torch.max(torch.abs(k_rec - k)).item() < 1e-5

    w = torch.ones(64) * 1.5
    kp = qknorm_spherical_project(k, w)
    rms = (kp / 1.5).pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-4)


def test_nullspace_block_skip_and_rank_r_patch():
    torch.manual_seed(42)
    d_model, n_kv, h_dim = 128, 4, 16
    d_kv = n_kv * h_dim  # 64
    v_core, _ = torch.linalg.qr(torch.randn(d_model, 32), mode="reduced")
    guard = NullspaceKVInvarianceGuard(v_core, block_size=16, rel_tol=1e-3)

    # First 32 tokens strictly inside span(v_core); last 16 tokens contain active residual signal
    h_prefix = torch.randn(32, 32) @ v_core.T
    h_active = torch.randn(16, d_model)
    h_all = torch.cat([h_prefix, h_active], dim=0)

    mask = guard.classify_blocks(h_all)
    assert mask.active_block_indices == [2]
    assert abs(mask.skip_ratio - (2.0 / 3.0)) < 1e-6

    # Verify rank-R incremental KV patch reduces error against exact updated projection when d_model == 2*d_kv
    WK = torch.randn(d_kv, d_model) * 0.1
    WV = torch.randn(d_kv, d_model) * 0.1
    # Nullspace-orthogonal rank-4 online step
    A_raw = torch.randn(4, d_model) * 0.05
    A_clean = A_raw - (A_raw @ v_core) @ v_core.T
    dWK = torch.randn(d_kv, 4) * 0.05 @ A_clean
    dWV = torch.randn(d_kv, 4) * 0.05 @ A_clean

    half_ang = torch.randn(1, 1, 48, h_dim // 2)
    ang = torch.cat([half_ang, half_ang], dim=-1)
    cos, sin = ang.cos(), ang.sin()

    k_old_pre = (h_all @ WK.T).view(1, 48, n_kv, h_dim).transpose(1, 2)
    v_old = (h_all @ WV.T).view(1, 48, n_kv, h_dim).transpose(1, 2)
    k_old = rope_wrap_fp32(k_old_pre, cos, sin)

    k_true_pre = (h_all @ (WK + dWK).T).view(1, 48, n_kv, h_dim).transpose(1, 2)
    v_true = (h_all @ (WV + dWV).T).view(1, 48, n_kv, h_dim).transpose(1, 2)
    k_true = rope_wrap_fp32(k_true_pre, cos, sin)

    # Prefix blocks 0..1 are strictly invariant!
    assert torch.max(torch.abs(k_old[:, :, :32, :] - k_true[:, :, :32, :])).item() < 1e-5

    patcher = IncrementalRankRKVPatcher(n_kv_heads=n_kv, head_dim=h_dim, damping=1e-5)
    Lp, Rp = patcher.factorize_kv_step(WK, WV, dWK, dWV, max_rank=8)
    k_patched, v_patched = patcher.patch_active_blocks(k_old, v_old, cos, sin, Lp, Rp, mask)

    err_stale = (v_old - v_true).norm().item()
    err_patched = (v_patched - v_true).norm().item()
    assert err_patched < 0.05 * err_stale
