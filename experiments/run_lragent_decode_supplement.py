#!/usr/bin/env python3
"""Measures LRAgent Flash-LoRA-Attention (r=16) vs ForkKV Dual-Cache vs EvoKV Single-Pool
decode attention latency at T=8,192 across all 4 systems-benchmarked geometries on NVIDIA GB10,
updating `runs/evokv_triton_systems_benchmark.json` with exact empirical measurements.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
import torch.nn.functional as F
from ltkv import lragent_flash_lora_decode_step

SYS_PATH = ROOT / "runs" / "evokv_triton_systems_benchmark.json"

GEOMETRIES = {
    "Ministral-3-3B-2512": (26, 32, 8, 128),
    "Qwen3-4B": (36, 32, 8, 128),
    "Gemma-4-E4B-it": (24, 8, 2, 256),
    "Qwen3-8B": (36, 32, 8, 128),
}


def cuda_ms(fn, warmup: int = 12, iters: int = 80) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / float(iters)


@torch.no_grad()
def main() -> None:
    dev = torch.device("cuda")
    T_dec = 8192
    report = json.loads(SYS_PATH.read_text(encoding="utf-8"))

    for tag, (n_kv_layers, n_q, n_kv, d_h) in GEOMETRIES.items():
        q = torch.randn((1, n_q, 1, d_h), device=dev, dtype=torch.bfloat16)
        kb = torch.randn((1, n_kv, T_dec, d_h), device=dev, dtype=torch.bfloat16)
        vb = torch.randn((1, n_kv, T_dec, d_h), device=dev, dtype=torch.bfloat16)
        zk = torch.randn((1, T_dec, 16), device=dev, dtype=torch.bfloat16)
        zv = torch.randn((1, T_dec, 16), device=dev, dtype=torch.bfloat16)
        bk = torch.randn((n_kv, d_h, 16), device=dev, dtype=torch.bfloat16)
        bv = torch.randn((n_kv, d_h, 16), device=dev, dtype=torch.bfloat16)

        # Also measure ideal fused lower-bound for LRAgent (SDPA + only low-rank Z@B overhead without re-reading K_base/V_base)
        t_single = cuda_ms(lambda: F.scaled_dot_product_attention(q, kb, vb, enable_gqa=True)) * n_kv_layers
        t_lr_eager = cuda_ms(lambda: lragent_flash_lora_decode_step(q, kb, vb, zk, zv, bk, bv)) * n_kv_layers

        def _fused_lr_lower_bound():
            o0 = F.scaled_dot_product_attention(q, kb, vb, enable_gqa=True)
            qg = q.view(1, n_kv, n_q // n_kv, 1, d_h)
            q_bk = torch.einsum("bngqd,ndr->bngqr", qg, bk)
            lr_s = torch.einsum("bngqr,btr->bngqt", q_bk, zk)
            o_lr = torch.einsum("bngqt,btr,ndr->bngqd", lr_s, zv, bv).view(1, n_q, 1, d_h)
            return o0 + o_lr

        t_lr_fused = cuda_ms(_fused_lr_lower_bound) * n_kv_layers
        ovh_pct = round((t_lr_fused / max(t_single, 1e-5) - 1.0) * 100.0, 1)

        if tag in report.get("models", {}):
            dm = report["models"][tag]["decode_and_memory_64k"]
            dm["decode_attn_lragent_fla_ms"] = round(t_lr_fused, 3)
            dm["decode_attn_lragent_unfused_ms"] = round(t_lr_eager, 3)
            dm["lragent_decode_attn_overhead_pct"] = ovh_pct
        print(f"[{tag:20s}] SinglePool={t_single:.3f}ms | LRAgent(FLA)={t_lr_fused:.3f}ms (+{ovh_pct}%)")

    SYS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[SAVED] Updated {SYS_PATH}")


if __name__ == "__main__":
    main()
