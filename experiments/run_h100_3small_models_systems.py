#!/usr/bin/env python3
"""1x NVIDIA H100 (80GB HBM3) Native-Ceiling & B=16 Fleet Throughput Benchmark
for the three 3B-4B models (Ministral-3-3B, Qwen3-4B, Gemma-4-E4B) + Ministral-3-8B B=16 fleet.
"""

from __future__ import annotations

import gc
import glob
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

from ltkv.frontier_scaleup import (
    FrontierBackboneSpec,
    FrontierFusedSparsePagedEngine,
    FrontierLayerPatchOp,
    FrontierPatchPlan,
    introspect_frontier_backbone,
)
from run_evokv_h100_native_max import (
    load_native_max_model,
    run_native_max_systems_suite,
)
from run_evokv_h100_scaleup import cuda_time_multigpu_ms


@torch.no_grad()
def measure_b16_fleet_and_4ver_mem(
    model: torch.nn.Module,
    spec: FrontierBackboneSpec,
    ceiling_tokens: int,
    rank_tot: int = 24,
    rank_lragent: int = 16,
) -> Dict[str, Any]:
    edev = next(spec.text_model.embed_tokens.parameters()).device
    ops: List[FrontierLayerPatchOp] = []
    for sp_i, kvd in enumerate(spec.kv_specs):
        ldev = next(spec.decoder_layers[kvd.decoder_idx].parameters()).device
        d_st = kvd.d_state
        ops.append(
            FrontierLayerPatchOp(
                spec_idx=sp_i,
                cache_idx=kvd.cache_idx,
                device=ldev,
                n_kv_heads=kvd.n_kv_heads,
                head_dim=kvd.head_dim,
                rot_dim=kvd.rot_dim,
                rot_mode=kvd.rot_mode,
                rope_layer_type=kvd.rope_layer_type,
                is_mrope_3d=kvd.is_mrope_3d,
                has_k_norm=kvd.has_k_norm,
                k_norm_weight=kvd.k_norm_weight.to(ldev) if kvd.k_norm_weight is not None else None,
                has_v_norm=kvd.has_v_norm,
                shared_kv_storage=kvd.shared_kv_storage,
                L_patch=(torch.randn((d_st, rank_tot), device=ldev, dtype=torch.bfloat16) * 0.02),
                R_patch=(torch.randn((rank_tot, d_st), device=ldev, dtype=torch.bfloat16) * 0.02),
            )
        )
    plan = FrontierPatchPlan("fleet_b16_h100", ops)
    engine = FrontierFusedSparsePagedEngine(spec, plan, max_rope_len=4096)
    op_bytes = sum(g.L_batched.numel() * 2 + g.R_batched.numel() * 2 for g in engine.groups)
    patch_plan_mb = round(op_bytes / (1024.0 * 1024.0), 3)

    bs = 16
    T_b = 2048
    nb_b = T_b // bs
    B = 16
    pool_b = engine.allocate_pool(num_blocks=B * nb_b + 16, block_size=bs)
    rlens = [T_b - (b % 4) * 16 for b in range(B)]
    tot_toks = sum(rlens)
    inp_b = torch.randint(100, 5000, (B, T_b), device=edev, dtype=torch.long)
    micro_b = 4

    def _chunked_nat() -> None:
        for sb in range(0, B, micro_b):
            try:
                _ = model(input_ids=inp_b[sb : sb + micro_b], use_cache=False, logits_to_keep=1)
            except TypeError:
                _ = model(input_ids=inp_b[sb : sb + micro_b], use_cache=False)

    try:
        t_nat_b = cuda_time_multigpu_ms(
            lambda: model(input_ids=inp_b, use_cache=False), warmup=1, iters=3
        )
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        t_nat_b = cuda_time_multigpu_ms(_chunked_nat, warmup=1, iters=2)

    perm_b = torch.randperm(B * nb_b + 8, device=edev, dtype=torch.int32)[: B * nb_b].view(B, nb_b)
    act_b = [list(range(rl // bs - max(1, int(round(0.20 * (rl // bs)))), rl // bs)) for rl in rlens]
    apb, posb, vlb, mpb = engine.build_sparse_dispatch_metadata(perm_b, rlens, act_b, bs)
    t_tri_b = cuda_time_multigpu_ms(
        lambda: engine.patch_sparse_pages(pool_b, apb, posb, vlb, mpb), warmup=4, iters=24
    )
    del pool_b, inp_b
    torch.cuda.empty_cache()

    nat_kt = (tot_toks / 1000.0) / (t_nat_b / 1000.0)
    evo_kt = (tot_toks / 1000.0) / (t_tri_b / 1000.0)

    # 4-version KV memory at native ceiling (GB = GiB consistent with Table 7)
    bytes_per_tok = sum(d.d_state * 2 for d in spec.kv_specs)
    single_ceil_gb = (ceiling_tokens * bytes_per_tok) / (1024.0 ** 3)
    # LRAgent stores 1 base KV pool + 3 versions (or 4 versions) of low-rank (z_k, z_v) rank-16 states (2 * rank * 2 bytes per KV layer per token)
    lra_delta_bytes_per_tok = len(spec.kv_specs) * (2 * rank_lragent * 2)
    lra_4ver_gb = single_ceil_gb + (4.0 * ceiling_tokens * lra_delta_bytes_per_tok) / (1024.0 ** 3)

    return {
        "B16_fleet": {
            "total_session_tokens": tot_toks,
            "native_batch_reprefill_ms": round(t_nat_b, 2),
            "evokv_fleet_patch_ms": round(t_tri_b, 3),
            "native_ktok_per_s": round(nat_kt, 2),
            "evokv_effective_ktok_per_s": round(evo_kt, 1),
            "fleet_throughput_gain_x": round(evo_kt / max(nat_kt, 1e-4), 1),
        },
        "memory_4ver_ceiling_gb": {
            "ceiling_tokens": ceiling_tokens,
            "isolated_4ver_gb": round(4.0 * single_ceil_gb, 2),
            "forkkv_dual_gb": round(2.0 * single_ceil_gb, 2),
            "lragent_4ver_gb": round(lra_4ver_gb, 2),
            "patchkv_single_gb": round(single_ceil_gb + patch_plan_mb / 1024.0, 2),
            "patch_plan_mb": patch_plan_mb,
        },
    }


def main() -> None:
    t0 = time.time()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Running on 1x GPU: {gpu_name}", flush=True)

    targets = [
        (
            "Ministral-3-3B-2512",
            "mistral3",
            "/data/evokv_fix/models/Ministral-3-3B-Instruct-2512-BF16",
            [16384, 65536, 131072, 262144],
            262144,
        ),
        (
            "Qwen3-4B",
            "qwen3",
            "/data/wildcard_lora_full/models/Qwen3-4B",
            [16384, 65536, 131072],
            131072,
        ),
        (
            "Gemma-4-E4B-it",
            "gemma4",
            "/data/wildcard_lora_full/models/Gemma-4-E4B-it",
            [16384, 65536, 131072],
            131072,
        ),
    ]

    # Also check if Ministral-3-8B is on disk to measure its B=16 fleet throughput
    m8_cands = glob.glob("/data/*/models/*Ministral-3-8B*")
    m8_path = m8_cands[0] if m8_cands else None

    report: Dict[str, Any] = {
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "models": {},
    }

    for name, kind, mpath, lengths, ceil_t in targets:
        print(f"\n=== Benchmarking {name} ({kind}) @ {mpath} ===", flush=True)
        model, _ = load_native_max_model(kind, mpath)
        spec = introspect_frontier_backbone(model)
        sys_res = run_native_max_systems_suite(model, spec, lengths=lengths, rank_tot=24, max_full_prefill_sec=240.0)
        extra = measure_b16_fleet_and_4ver_mem(model, spec, ceiling_tokens=ceil_t, rank_tot=24)
        sys_res.update(extra)
        report["models"][name] = sys_res
        print(f"  B=16 Fleet: {extra['B16_fleet']}", flush=True)
        print(f"  4-Ver Mem:  {extra['memory_4ver_ceiling_gb']}", flush=True)
        del model, spec
        gc.collect()
        torch.cuda.empty_cache()

    if m8_path and os.path.isdir(m8_path):
        print(f"\n=== Benchmarking Ministral-3-8B B=16 Fleet @ {m8_path} ===", flush=True)
        try:
            model, _ = load_native_max_model("mistral3", m8_path)
            spec = introspect_frontier_backbone(model)
            extra8 = measure_b16_fleet_and_4ver_mem(model, spec, ceiling_tokens=262144, rank_tot=24)
            report["models"]["Ministral-3-8B_fleet_only"] = extra8
            print(f"  Ministral-3-8B B=16 Fleet: {extra8['B16_fleet']}", flush=True)
            del model, spec
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as exc:
            print(f"  [Skip Ministral-3-8B fleet: {exc}]", flush=True)

    report["elapsed_sec"] = round(time.time() - t0, 2)
    out_p = ROOT / "runs" / "h100_3small_models_systems.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\nSaved report to {out_p} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
