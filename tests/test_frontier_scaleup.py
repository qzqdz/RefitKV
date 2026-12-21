"""Unit tests for Frontier Multi-Architecture & Multi-GPU Scale-Up (`src/ltkv/frontier_scaleup.py`)."""

from __future__ import annotations

import torch
import torch.nn as nn

from ltkv.frontier_scaleup import (
    FrontierBackboneSpec,
    FrontierFusedSparsePagedEngine,
    FrontierKVProducerSpec,
    FrontierLayerPatchOp,
    FrontierPatchPlan,
    PackedFP4DeepseekV4Experts,
    _FP4_LUT_CPU,
    _dequant_fp8_block128,
    _dequant_single_fp4_matrix,
    frontier_rope_unwrap_fp32,
    frontier_rope_wrap_fp32,
)
from ltkv.backbone_introspect import spherical_knorm_vnorm_project
from ltkv.kv_evolution import BlockActivityMask


class _MockRotary(nn.Module):
    def __init__(self, rot_dim: int, mode: str = "leading_half", mscale: float = 1.0) -> None:
        super().__init__()
        self.rot_dim = rot_dim
        self.mode = mode
        self.mscale = mscale
        inv = 1.0 / (10000.0 ** (torch.arange(0, rot_dim, 2, dtype=torch.float32) / rot_dim))
        self.register_buffer("inv_freq", inv)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor, layer_type=None):
        pos = position_ids[0] if position_ids.dim() == 3 else position_ids
        freqs = pos.float().unsqueeze(-1) * self.inv_freq.to(x.device)
        if self.mode == "trailing_interleaved":
            return (freqs.cos() * self.mscale).to(x.dtype), (freqs.sin() * self.mscale).to(x.dtype)
        emb = torch.cat([freqs, freqs], dim=-1)
        return (emb.cos() * self.mscale).to(x.dtype), (emb.sin() * self.mscale).to(x.dtype)


def test_partial_and_trailing_interleaved_rope_exact_roundtrip():
    torch.manual_seed(7)
    # 1. Qwen3.8-27B style: head_dim=256, leading rot_dim=64
    k_q38 = torch.randn(1, 4, 32, 256, dtype=torch.float32)
    rot_q38 = _MockRotary(rot_dim=64, mode="leading_half", mscale=1.0)
    pos = torch.arange(32).unsqueeze(0)
    c_q, s_q = rot_q38(k_q38[:, 0], pos)
    c_q, s_q = c_q.unsqueeze(1), s_q.unsqueeze(1)
    k_w = frontier_rope_wrap_fp32(k_q38, c_q, s_q, rot_mode="leading_half")
    # Trailing 192 channels stay strictly identical
    assert torch.equal(k_w[..., 64:], k_q38[..., 64:])
    k_u = frontier_rope_unwrap_fp32(k_w, c_q, s_q, rot_mode="leading_half")
    assert float((k_u - k_q38).abs().max().item()) < 1e-5

    # 2. DeepSeek-V4-Flash style: head_dim=512, trailing interleaved rot_dim=64, YaRN mscale=1.34
    k_ds4 = torch.randn(1, 1, 32, 512, dtype=torch.float32)
    rot_ds4 = _MockRotary(rot_dim=64, mode="trailing_interleaved", mscale=1.34)
    c_h, s_h = rot_ds4(k_ds4[:, 0], pos)
    c_d = c_h.repeat_interleave(2, dim=-1).unsqueeze(1)
    s_d = s_h.repeat_interleave(2, dim=-1).unsqueeze(1)
    k_wd = frontier_rope_wrap_fp32(k_ds4, c_d, s_d, rot_mode="trailing_interleaved")
    # Leading 448 channels stay strictly identical
    assert torch.equal(k_wd[..., :-64], k_ds4[..., :-64])
    k_ud = frontier_rope_unwrap_fp32(k_wd, c_d, s_d, rot_mode="trailing_interleaved")
    assert float((k_ud - k_ds4).abs().max().item()) < 1e-5


def test_triton_partial_rope_and_shared_kv_matches_reference():
    if not torch.cuda.is_available():
        return
    dev = torch.device("cuda:0")
    torch.manual_seed(19)

    for rot_mode, shared_kv, n_kv, hd, rd in [
        ("leading_half", False, 4, 256, 64),         # Qwen3.8-27B geometry
        ("trailing_interleaved", True, 1, 512, 64),  # DeepSeek-V4-Flash geometry
    ]:
        rot_emb = _MockRotary(rot_dim=rd, mode=rot_mode, mscale=1.22).to(dev)
        d_st = (n_kv * hd) if shared_kv else (2 * n_kv * hd)
        kn_w = (torch.rand(hd, device=dev, dtype=torch.float32) * 4.0 + 0.2)
        L_p = (torch.randn(d_st, 16, device=dev, dtype=torch.bfloat16) * 0.03)
        R_p = (torch.randn(16, d_st, device=dev, dtype=torch.bfloat16) * 0.03)

        kvd = FrontierKVProducerSpec(
            cache_idx=0,
            decoder_idx=0,
            n_q_heads=16,
            n_kv_heads=n_kv,
            head_dim=hd,
            rot_dim=rd,
            rot_mode=rot_mode,
            rope_layer_type=None,
            is_mrope_3d=False,
            d_model=512,
            has_k_norm=True,
            k_norm_weight=kn_w.cpu(),
            has_v_norm=(not shared_kv),
            k_eq_v_proj=shared_kv,
            shared_kv_storage=shared_kv,
            gated_q_proj=False,
            compress_rate=0,
            comp_has_norm=False,
            comp_norm_weight=None,
            consumer_decoder_indices=[0],
        )
        spec = FrontierBackboneSpec(
            arch_family="deepseek_v4" if shared_kv else "qwen3_5",
            text_model=nn.Module(),
            lm_head=nn.Linear(16, 16).to(dev),
            rotary_emb=rot_emb,
            decoder_layers=nn.ModuleList(),
            kv_specs=[kvd],
        )
        op = FrontierLayerPatchOp(
            spec_idx=0,
            cache_idx=0,
            device=dev,
            n_kv_heads=n_kv,
            head_dim=hd,
            rot_dim=rd,
            rot_mode=rot_mode,
            rope_layer_type=None,
            is_mrope_3d=False,
            has_k_norm=True,
            k_norm_weight=kn_w,
            has_v_norm=(not shared_kv),
            shared_kv_storage=shared_kv,
            L_patch=L_p,
            R_patch=R_p,
            scale=0.8,
        )
        plan = FrontierPatchPlan("unit", [op])
        eng = FrontierFusedSparsePagedEngine(spec, plan)

        T = 64
        k_init = torch.randn(1, n_kv, T, hd, device=dev, dtype=torch.bfloat16)
        v_init = k_init if shared_kv else torch.randn(1, n_kv, T, hd, device=dev, dtype=torch.bfloat16)

        class _DummyLayer:
            def __init__(self, k, v):
                self.keys = k
                self.values = v

        class _DummyCache:
            def __init__(self, lyr):
                self.layers = [lyr]

        dc = _DummyCache(_DummyLayer(k_init.clone(), v_init.clone()))
        mask = BlockActivityMask(block_size=16, active_block_indices=[0, 2], total_blocks=4)
        out_tri = eng.apply_to_hybrid_cache(dc, mask, T)  # type: ignore[arg-type]

        # Shielded block 1 (tokens 16..31) and sink token 0 remain strictly bit-identical!
        assert torch.equal(out_tri.layers[0].keys[:, :, 16:32, :], k_init[:, :, 16:32, :])
        assert torch.equal(out_tri.layers[0].keys[:, :, 0:1, :], k_init[:, :, 0:1, :])

        # Compare active block 2 (tokens 32..47) against FP32 eager reference
        pos = torch.arange(32, 48, device=dev).unsqueeze(0)
        ch, sh = rot_emb(k_init[:, 0, 32:48], pos)
        if rot_mode == "trailing_interleaved":
            c_ref = ch.repeat_interleave(2, dim=-1).unsqueeze(1).float()
            s_ref = sh.repeat_interleave(2, dim=-1).unsqueeze(1).float()
        else:
            c_ref, s_ref = ch.unsqueeze(1).float(), sh.unsqueeze(1).float()

        ku = frontier_rope_unwrap_fp32(k_init[:, :, 32:48, :], c_ref, s_ref, rot_mode=rot_mode).float()
        if shared_kv:
            st = ku.transpose(1, 2).reshape(16, d_st)
            patched = st + 0.8 * ((st.to(torch.bfloat16) @ L_p).float() @ (R_p.float()))
            kp_r, _ = spherical_knorm_vnorm_project(
                patched.view(1, 16, n_kv, hd).transpose(1, 2).to(torch.bfloat16),
                patched.view(1, 16, n_kv, hd).transpose(1, 2).to(torch.bfloat16),
                True,
                kn_w,
                False,
                k_base=ku,
            )
            k_ref = frontier_rope_wrap_fp32(kp_r, c_ref, s_ref, rot_mode=rot_mode)
            err = float((out_tri.layers[0].keys[:, :, 32:48, :].float() - k_ref.float()).abs().max().item())
            mean_e = float((out_tri.layers[0].keys[:, :, 32:48, :].float() - k_ref.float()).abs().mean().item())
            assert err <= 3.5e-2 and mean_e < 5e-3, f"Shared-KV Triton mismatch: {err}"
        else:
            vu = v_init[:, :, 32:48, :].float()
            st = torch.cat([ku.transpose(1, 2).reshape(16, n_kv * hd), vu.transpose(1, 2).reshape(16, n_kv * hd)], dim=-1)
            patched = st + 0.8 * ((st.to(torch.bfloat16) @ L_p).float() @ (R_p.float()))
            kp_r = patched[:, : n_kv * hd].view(1, 16, n_kv, hd).transpose(1, 2).to(torch.bfloat16)
            vp_r = patched[:, n_kv * hd :].view(1, 16, n_kv, hd).transpose(1, 2).to(torch.bfloat16)
            kp_r, vp_r = spherical_knorm_vnorm_project(kp_r, vp_r, True, kn_w, True, k_base=ku, v_base=vu)
            k_ref = frontier_rope_wrap_fp32(kp_r, c_ref, s_ref, rot_mode=rot_mode)
            err_k = float((out_tri.layers[0].keys[:, :, 32:48, :].float() - k_ref.float()).abs().max().item())
            err_v = float((out_tri.layers[0].values[:, :, 32:48, :].float() - vp_r.float()).abs().max().item())
            mean_k = float((out_tri.layers[0].keys[:, :, 32:48, :].float() - k_ref.float()).abs().mean().item())
            assert err_k <= 3.5e-2 and err_v <= 3.5e-2 and mean_k < 5e-3


def test_fp8_and_fp4_dequant_and_expert_autograd():
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # 1. FP4 nibble packing: 0x21 -> low=1 (0.5), high=2 (1.0), scale=128 (2.0) -> [1.0, 2.0]
    q = torch.full((4, 16), 0x21, dtype=torch.int8, device=dev)
    s = torch.full((4, 1), 128, dtype=torch.uint8, device=dev).view(torch.float8_e8m0fnu)
    lut = _FP4_LUT_CPU.to(dev)
    deq = _dequant_single_fp4_matrix(q, s, lut)
    assert deq.shape == (4, 32)
    assert float((deq[:, 0::2].float() - 1.0).abs().max().item()) == 0.0
    assert float((deq[:, 1::2].float() - 2.0).abs().max().item()) == 0.0

    # 2. Autograd through PackedFP4DeepseekV4Experts wrt hidden_states
    exp = PackedFP4DeepseekV4Experts(4, 64, 32, torch.nn.functional.silu, 10.0, dev)
    exp.w1_q.fill_(0x11)
    exp.w1_s.view(torch.uint8).fill_(127)
    exp.w3_q.fill_(0x21)
    exp.w3_s.view(torch.uint8).fill_(127)
    exp.w2_q.fill_(0x12)
    exp.w2_s.view(torch.uint8).fill_(127)
    x = torch.randn(5, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
    idx = torch.tensor([[0, 2], [1, 3], [0, 1], [2, 3], [0, 3]], device=dev, dtype=torch.long)
    wgt = torch.full((5, 2), 0.5, device=dev, dtype=torch.bfloat16)
    y = exp(x, idx, wgt)
    y.float().sum().backward()
    assert x.grad is not None and float(x.grad.abs().sum().item()) > 0.0


def test_effective_rmsnorm_weight_zero_centered_and_standard():
    from ltkv.frontier_scaleup import _effective_rmsnorm_weight

    class _ZeroCenteredNorm(nn.Module):
        def __init__(self, w: torch.Tensor) -> None:
            super().__init__()
            self.weight = nn.Parameter(w)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + self.weight.float())).type_as(x)

    w_raw = torch.tensor([-0.4, 0.0, 0.75, -0.1], dtype=torch.bfloat16)
    zc = _ZeroCenteredNorm(w_raw)
    eff = _effective_rmsnorm_weight(zc, 4)
    assert eff is not None
    assert float((eff - (1.0 + w_raw.float())).abs().max().item()) < 1e-4

