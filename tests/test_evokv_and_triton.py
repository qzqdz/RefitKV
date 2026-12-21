import torch
import torch.nn as nn
from transformers.cache_utils import DynamicCache

from ltkv import (
    BackboneKVSpec,
    BlockActivityMask,
    EvoKVPatchPlan,
    FusedSparsePagedPatchEngine,
    KVProducerSpec,
    LayerPatchOperator,
    NullspaceShieldedLinear,
    exact_rope_unwrap_fp32,
    exact_rope_wrap_fp32,
    spherical_knorm_vnorm_project,
)


class _MockRotary(nn.Module):
    def __init__(self, yarn_scale: float = 1.0):
        super().__init__()
        self.yarn_scale = yarn_scale

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor, layer_type=None):
        hd = x.shape[-1]
        base = 10000.0 if layer_type != "full_attention" else 1000000.0
        inv = 1.0 / (base ** (torch.arange(0, hd, 2, device=x.device, dtype=torch.float32) / hd))
        freqs = position_ids.float().unsqueeze(-1) * inv.unsqueeze(0)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos() * self.yarn_scale, emb.sin() * self.yarn_scale


def test_nullspace_shielded_linear_exact_invariance_and_excision():
    torch.manual_seed(7)
    base = nn.Linear(128, 96, bias=False).cuda().to(torch.bfloat16)
    v_core, _ = torch.linalg.qr(torch.randn(128, 32), mode="reduced")
    mod = NullspaceShieldedLinear(base, v_core, rank=8, alpha=16.0, shield_enabled=True)

    # Anchor input strictly in span(v_core)
    x_anc = (torch.randn(24, 32) @ v_core.T).cuda().to(torch.bfloat16)
    x_act = torch.randn(16, 128, device="cuda", dtype=torch.bfloat16)

    y_anc_0 = mod(x_anc)
    y_act_0 = mod(x_act)

    # Inject capsule
    mod.inject_capsule("cap_1", torch.randn(96, 8) * 0.2, torch.randn(8, 128) * 0.2)
    y_anc_1 = mod(x_anc)
    y_act_1 = mod(x_act)

    # Exact bit-for-bit prefix invariance on BF16 x_anc while adapting x_act!
    assert torch.equal(y_anc_1, y_anc_0)
    assert torch.norm(y_act_1.float() - y_act_0.float()).item() > 0.1

    # Surgical excision restores exact original output on x_act!
    mod.excise_capsule("cap_1")
    y_act_excised = mod(x_act)
    assert torch.equal(y_act_excised, y_act_0)


def test_triton_sparse_paged_matches_eager_and_skips_shielded_pages():
    torch.manual_seed(11)
    dev = torch.device("cuda")
    configs = [
        ("Qwen3_KNorm", [(8, 128, None, True, False)] * 4, 1.0),
        ("Ministral3_YaRN", [(8, 128, None, False, False)] * 4, 1.31),
        (
            "Gemma4_Hybrid",
            [(2, 128, "sliding_attention", True, True), (2, 256, "full_attention", True, True)] * 2,
            1.0,
        ),
    ]

    T = 85  # 6 blocks of size 16 (tail block has 5 valid tokens)
    bs = 16
    n_blk = 6
    active_logical = [0, 3, 5]  # blocks 1, 2, 4 are shielded and MUST remain 0-touch bit-identical!

    for name, lspecs, y_scale in configs:
        kv_specs = []
        ops = []
        for idx, (n_kv, hd, ltype, has_kn, has_vn) in enumerate(lspecs):
            dj = 2 * n_kv * hd
            kn_w = (torch.ones(hd, device=dev) * 1.25) if has_kn else None
            kv_specs.append(
                KVProducerSpec(
                    cache_idx=idx,
                    decoder_idx=idx,
                    n_q_heads=n_kv * 4,
                    n_kv_heads=n_kv,
                    head_dim=hd,
                    d_model=1024,
                    layer_type=ltype,
                    has_k_norm=has_kn,
                    k_norm_weight=kn_w,
                    has_v_norm=has_vn,
                    consumer_decoder_indices=[idx],
                )
            )
            ops.append(
                LayerPatchOperator(
                    cache_idx=idx,
                    n_kv_heads=n_kv,
                    head_dim=hd,
                    layer_type=ltype,
                    has_k_norm=has_kn,
                    k_norm_weight=kn_w,
                    has_v_norm=has_vn,
                    L_patch=(torch.randn(dj, 16, device=dev) * 0.04).to(torch.bfloat16),
                    R_patch=(torch.randn(16, dj, device=dev) * 0.04).to(torch.bfloat16),
                )
            )

        spec = BackboneKVSpec(
            text_model=nn.Module(),
            lm_head=nn.Module(),
            rotary_emb=_MockRotary(yarn_scale=y_scale).to(dev),
            decoder_layers=nn.ModuleList(),
            kv_Specs=kv_specs,
        )
        plan = EvoKVPatchPlan(slot_name="step_1", operators=ops)
        engine = FusedSparsePagedPatchEngine(spec, plan)

        src_cache = DynamicCache()
        for idx, (n_kv, hd, _, _, _) in enumerate(lspecs):
            src_cache.update(
                torch.randn(1, n_kv, T, hd, device=dev, dtype=torch.bfloat16),
                torch.randn(1, n_kv, T, hd, device=dev, dtype=torch.bfloat16),
                idx,
            )

        # Eager reference via temporary EvoKVManager helper logic
        mask = BlockActivityMask(block_size=bs, active_block_indices=active_logical, total_blocks=n_blk)
        from ltkv.evokv_core import EvoKVManager

        dummy_mgr = EvoKVManager.__new__(EvoKVManager)
        dummy_mgr.spec = spec
        dummy_mgr.device = dev
        dummy_mgr._rope_cache = {}
        ref_cache = dummy_mgr.apply_patch_plan_eager(src_cache, plan, mask)

        # Fragmented physical block pool
        pool = engine.allocate_pool(num_blocks=24, block_size=bs)
        perm = torch.randperm(24, device=dev, dtype=torch.int32)
        bt = perm[:n_blk].unsqueeze(0)
        engine.import_dynamic_cache(src_cache, pool, bt[0], T)

        act_phys, act_pos, act_vlen, mp = engine.build_sparse_dispatch_metadata(bt, [T], [active_logical], bs)
        engine.patch_sparse_pages(pool, act_phys, act_pos, act_vlen, mp)
        tri_cache = engine.export_dynamic_cache(pool, bt[0], T)

        for idx in range(len(lspecs)):
            rk, rv = ref_cache.layers[idx].keys, ref_cache.layers[idx].values
            tk, tv = tri_cache.layers[idx].keys, tri_cache.layers[idx].values

            # 1. Shielded blocks [1, 2, 4] + sink token 0 MUST be bit-for-bit identical to src_cache!
            assert torch.equal(tk[:, :, 0:1, :], src_cache.layers[idx].keys[:, :, 0:1, :])
            for sb in [1, 2, 4]:
                s, e = sb * bs, (sb + 1) * bs
                assert torch.equal(tk[:, :, s:e, :], src_cache.layers[idx].keys[:, :, s:e, :])
                assert torch.equal(tv[:, :, s:e, :], src_cache.layers[idx].values[:, :, s:e, :])

            # 2. Active blocks match Eager reference within bf16 rounding (< 5e-3)
            rel_k = (rk.float() - tk.float()).norm() / (rk.float().norm() + 1e-6)
            rel_v = (rv.float() - tv.float()).norm() / (rv.float().norm() + 1e-6)
            assert rel_k.item() < 5e-3, f"{name} L{idx} K rel err {rel_k.item()}"
            assert rel_v.item() < 5e-3, f"{name} L{idx} V rel err {rel_v.item()}"


def test_extreme_qwen3_knorm_zero_patch_invariance():
    """Verifies that Ratio-Stabilized Spherical Reprojection avoids bfloat16 RoPE rounding blow-up
    even when k_norm weights span [-0.016, +44.0] (3,300x dynamic range as in Qwen3-4B).
    """
    torch.manual_seed(23)
    dev = torch.device("cuda")
    hd = 128
    n_kv = 8
    T = 48
    bs = 16
    dj = 2 * n_kv * hd

    kn_w = torch.ones(hd, device=dev, dtype=torch.float32)
    kn_w[0] = -0.01635
    kn_w[64] = 44.0
    kn_w[1] = 0.01336
    kn_w[65] = 38.5

    kv_spec = KVProducerSpec(
        cache_idx=0,
        decoder_idx=0,
        n_q_heads=32,
        n_kv_heads=n_kv,
        head_dim=hd,
        d_model=2560,
        layer_type=None,
        has_k_norm=True,
        k_norm_weight=kn_w,
        has_v_norm=False,
        consumer_decoder_indices=[0],
    )
    op = LayerPatchOperator(
        cache_idx=0,
        n_kv_heads=n_kv,
        head_dim=hd,
        layer_type=None,
        has_k_norm=True,
        k_norm_weight=kn_w,
        has_v_norm=False,
        L_patch=torch.zeros(dj, 8, device=dev, dtype=torch.bfloat16),
        R_patch=torch.zeros(8, dj, device=dev, dtype=torch.bfloat16),
    )
    rot = _MockRotary(yarn_scale=1.0).to(dev)
    spec = BackboneKVSpec(nn.Module(), nn.Module(), rot, nn.ModuleList(), [kv_spec])
    engine = FusedSparsePagedPatchEngine(spec, EvoKVPatchPlan("zero_test", [op]))

    raw_k = torch.randn(1, n_kv, T, hd, device=dev, dtype=torch.float32)
    rrms = torch.rsqrt(raw_k.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    k_pre = (raw_k * rrms * kn_w.view(1, 1, 1, -1)).to(torch.bfloat16)
    cos_t = rot(torch.empty(1, 1, T, hd, device=dev), torch.arange(T, device=dev).unsqueeze(0))[0].unsqueeze(1)
    sin_t = rot(torch.empty(1, 1, T, hd, device=dev), torch.arange(T, device=dev).unsqueeze(0))[1].unsqueeze(1)
    k_rot = exact_rope_wrap_fp32(k_pre, cos_t, sin_t)
    v_orig = torch.randn(1, n_kv, T, hd, device=dev, dtype=torch.bfloat16)

    src_cache = DynamicCache()
    src_cache.update(k_rot, v_orig, 0)

    pool = engine.allocate_pool(num_blocks=6, block_size=bs)
    bt = torch.tensor([[2, 0, 4]], device=dev, dtype=torch.int32)
    engine.import_dynamic_cache(src_cache, pool, bt[0], T)
    ap, apos, avl, mp = engine.build_sparse_dispatch_metadata(bt, [T], [[0, 1, 2]], bs)
    engine.patch_sparse_pages(pool, ap, apos, avl, mp)
    out_cache = engine.export_dynamic_cache(pool, bt[0], T)

    rel_diff = (out_cache.layers[0].keys.float() - k_rot.float()).norm() / (k_rot.float().norm() + 1e-6)
    assert rel_diff.item() < 2e-3, f"Zero-patch K-Norm rel_diff too high: {rel_diff.item()}"
