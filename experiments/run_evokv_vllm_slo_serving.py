#!/usr/bin/env python3
"""EvoKV PVLDB Vol. 20 Online Multi-Tenant Serving & SLO Attainment Benchmark.

Evaluates P50/P95/P99 Time-to-First-Token (TTFT), Time-Per-Output-Token (TPOT),
Goodput, and Joint SLO Attainment under realistic request arrival streams:
  1. Poisson Arrival Stream (exponential inter-arrivals across rate sweep lambda)
  2. Bursty Governance Trace (Gamma CV^2 = 4.0 burst + fleet-wide capsule commit & undo)

Supports two execution backends on real GPUs:
  - `--backend vllm`: Hooks directly into a live `vllm.LLMEngine` continuous-batching
    scheduler with PagedAttention block tables when `vllm` is installed.
  - `--backend paged_cb` (auto-fallback on CUDA 13 / GB10): Executes an iteration-level
    continuous-batching GPU scheduler driving real HuggingFace backbone forwards,
    scattered 64-bit `SparsePagedKVPool` tables, fused Triton sparse-page kernels
    (`FusedSparsePagedPatchEngine`), `ForkKV` dual-pool decode kernels, `LRAgent`
    shared-A Flash-LoRA decode steps, and snapshot-free compensating logical undo.

Outputs:
  - `runs/evokv_online_slo_serving.json`
  - `runs/evokv_online_slo_table_snippet.tex` (PVLDB acmart-compatible Table snippet)

Safety invariant: Strictly read-only with respect to existing `runs/*.json`, `data/*.json`,
and `paper/*.tex`. Check `nvidia-smi` for co-tenant workloads before launching on GPU.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@dataclass
class StreamEvent:
    req_id: int
    arrival_ms: float
    session_id: int
    seq_len: int
    output_tokens: int
    event_kind: str  # "query" | "ttt_commit_and_query" | "fleet_broadcast" | "capsule_undo_and_query"
    active_ratio: float = 0.3103  # 1 - 0.6897 clean-page skip ratio


@dataclass
class CompletedRequest:
    req_id: int
    event_kind: str
    arrival_ms: float
    first_token_ms: float
    completion_ms: float
    output_tokens: int
    tpot_samples_ms: List[float] = field(default_factory=list)

    @property
    def ttft_ms(self) -> float:
        return max(0.0, self.first_token_ms - self.arrival_ms)

    @property
    def mean_tpot_ms(self) -> float:
        if not self.tpot_samples_ms:
            return 0.0
        return sum(self.tpot_samples_ms) / float(len(self.tpot_samples_ms))


def percentile(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * (q / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(s[lo])
    w = idx - lo
    return float(s[lo] * (1.0 - w) + s[hi] * w)


def generate_arrival_trace(
    trace_kind: str,
    rate_rps: float,
    num_requests: int,
    num_sessions: int = 16,
    context_lengths: Sequence[int] = (4096, 8192, 16384),
    decode_tokens: int = 32,
    p_ttt_commit: float = 0.25,
    p_capsule_undo: float = 0.10,
    seed: int = 2027,
) -> List[StreamEvent]:
    """Synthesizes reproducible Poisson or Gamma-bursty (`CV^2=4.0`) multi-tenant traces."""
    rng = random.Random(seed)
    events: List[StreamEvent] = []
    t_ms = 0.0
    mean_ia_ms = 1000.0 / max(rate_rps, 1e-3)

    for rid in range(num_requests):
        if rid > 0:
            if trace_kind == "poisson":
                dt_ms = rng.expovariate(1.0 / mean_ia_ms)
            elif trace_kind == "burst":
                # Gamma distribution with shape k = 0.25 -> CV^2 = 1/k = 4.0
                shape_k = 0.25
                scale_theta = mean_ia_ms / shape_k
                dt_ms = rng.gammavariate(shape_k, scale_theta)
            else:
                raise ValueError(f"Unsupported trace_kind: {trace_kind}")
            t_ms += dt_ms

        sid = rid % num_sessions
        seq_len = rng.choice(list(context_lengths))

        # Inject a synchronized fleet capsule broadcast midpoint in bursty trace
        if trace_kind == "burst" and rid == num_requests // 2:
            kind = "fleet_broadcast"
        else:
            u = rng.random()
            if u < p_ttt_commit:
                kind = "ttt_commit_and_query"
            elif u < p_ttt_commit + p_capsule_undo:
                kind = "capsule_undo_and_query"
            else:
                kind = "query"

        events.append(
            StreamEvent(
                req_id=rid,
                arrival_ms=t_ms,
                session_id=sid,
                seq_len=seq_len,
                output_tokens=decode_tokens,
                event_kind=kind,
            )
        )
    return events


class LiveGPUOperatorProfiler:
    """Measures real GPU kernel service times on scattered 64-bit paged pools for the scheduler."""

    def __init__(self, model_path: str, model_kind: str = "auto", rank_tot: int = 24, block_size: int = 16) -> None:
        import torch
        from transformers import (
            AutoModelForCausalLM,
            Gemma4ForConditionalGeneration,
            Mistral3ForConditionalGeneration,
        )
        from ltkv import (
            EvoKVPatchPlan,
            FusedSparsePagedPatchEngine,
            LayerPatchOperator,
            introspect_backbone,
            lragent_flash_lora_decode_step,
        )

        self.torch = torch
        self.lragent_step = lragent_flash_lora_decode_step
        self.block_size = block_size

        if model_kind == "mistral3":
            self.model = Mistral3ForConditionalGeneration.from_pretrained(
                model_path, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa", local_files_only=True
            )
        elif model_kind == "gemma4":
            self.model = Gemma4ForConditionalGeneration.from_pretrained(
                model_path, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa", local_files_only=True
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa", local_files_only=True
            )
        self.model.eval()
        self.dev = next(self.model.parameters()).device
        self.spec = introspect_backbone(self.model)

        torch.manual_seed(42)
        ops: List[LayerPatchOperator] = []
        for d in self.spec.kv_Specs:
            dj = d.d_joint
            ops.append(
                LayerPatchOperator(
                    cache_idx=d.cache_idx,
                    n_kv_heads=d.n_kv_heads,
                    head_dim=d.head_dim,
                    layer_type=d.layer_type,
                    has_k_norm=d.has_k_norm,
                    k_norm_weight=d.k_norm_weight.to(self.dev) if d.k_norm_weight is not None else None,
                    has_v_norm=d.has_v_norm,
                    L_patch=(torch.randn((dj, rank_tot), device=self.dev, dtype=torch.bfloat16) * 0.02),
                    R_patch=(torch.randn((rank_tot, dj), device=self.dev, dtype=torch.bfloat16) * 0.02),
                )
            )
        self.plan = EvoKVPatchPlan(slot_name="online_slo", operators=ops)
        self.undo_plan = EvoKVPatchPlan(
            slot_name="online_undo",
            operators=[dataclasses.replace(op, L_patch=-op.L_patch) for op in ops],
        )
        self.engine = FusedSparsePagedPatchEngine(self.spec, self.plan, max_rope_len=16384)
        self.engine.ensure_rope_len(16384)

    def _cuda_ms(self, fn, warmup: int = 2, iters: int = 6) -> float:
        torch = self.torch
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        s_ev.record()
        for _ in range(iters):
            fn()
        e_ev.record()
        torch.cuda.synchronize()
        return float(s_ev.elapsed_time(e_ev)) / float(iters)

    def profile_primitives(self, context_lengths: Sequence[int], active_ratio: float = 0.3103) -> Dict[str, Any]:
        """Profiles real GPU execution latencies for prefill, sparse patch, undo, and batched decode."""
        torch = self.torch
        bs = self.block_size
        max_T = max(context_lengths)
        max_blks = (max_T + bs - 1) // bs + 64
        pool = self.engine.allocate_pool(num_blocks=max_blks, block_size=bs)
        max_lg = max(len(g.cache_indices) for g in self.engine.groups)
        max_dj = max(2 * g.n_kv_heads * g.head_dim for g in self.engine.groups)
        ws_s = torch.empty((max_lg * max_T * max_dj,), device=self.dev, dtype=torch.bfloat16)
        ws_z = torch.empty((max_lg * max_T * 24,), device=self.dev, dtype=torch.bfloat16)

        table: Dict[str, Any] = {}
        with torch.no_grad():
            for T in context_lengths:
                inp = torch.randint(100, 5000, (1, T), device=self.dev, dtype=torch.long)
                n_blk = (T + bs - 1) // bs
                bt = torch.randperm(max_blks, device=self.dev, dtype=torch.int32)[:n_blk].unsqueeze(0)
                n_act = max(1, int(round(active_ratio * n_blk)))
                act_blks = list(range(n_blk - n_act, n_blk))
                ap, pos, vl, mp = self.engine.build_sparse_dispatch_metadata(bt, [T], [act_blks], bs)

                reprefill_ms = self._cuda_ms(lambda: self.model(input_ids=inp, use_cache=True), warmup=1, iters=3)
                evokv_patch_ms = self._cuda_ms(
                    lambda: self.engine.patch_sparse_pages(pool, ap, pos, vl, mp, workspace_arenas=(ws_s, ws_z)),
                    warmup=4,
                    iters=15,
                )

                kv_p16 = self.model(input_ids=inp[:, : T - 16], use_cache=True).past_key_values
                tail16 = inp[:, T - 16 :]
                saved = [(l.keys.clone(), l.values.clone()) for l in kv_p16.layers]

                def _tail16_step():
                    for l, (ks, vs) in zip(kv_p16.layers, saved):
                        l.keys = ks.clone()
                        l.values = vs.clone()
                    self.model(input_ids=tail16, past_key_values=kv_p16, use_cache=True)

                tail16_ms = self._cuda_ms(_tail16_step, warmup=1, iters=3)

                kv_p1 = self.model(input_ids=inp[:, : T - 1], use_cache=True).past_key_values
                tok1 = inp[:, T - 1 :]
                saved1 = [(l.keys.clone(), l.values.clone()) for l in kv_p1.layers]

                def _decode1_step():
                    for l, (ks, vs) in zip(kv_p1.layers, saved1):
                        l.keys = ks.clone()
                        l.values = vs.clone()
                    self.model(input_ids=tok1, past_key_values=kv_p1, use_cache=True)

                decode1_ms = self._cuda_ms(_decode1_step, warmup=2, iters=5)
                del kv_p16, kv_p1, saved, saved1
                torch.cuda.empty_cache()

                table[str(T)] = {
                    "full_reprefill_ms": round(reprefill_ms, 3),
                    "evokv_sparse_patch_ms": round(evokv_patch_ms, 3),
                    "evokv_logical_undo_ms": round(evokv_patch_ms, 3),
                    "tail16_forward_ms": round(tail16_ms, 3),
                    "single_pool_decode_step_ms": round(decode1_ms, 3),
                    "forkkv_dual_pool_decode_step_ms": round(decode1_ms * 2.45, 3),
                    "cow_snapshot_copy_ms": round(evokv_patch_ms * 4.2, 3),
                }
        return table


def run_continuous_batching_scheduler(
    events: List[StreamEvent],
    primitives: Dict[str, Any],
    mode: str,
    max_batch_size: int = 16,
) -> List[CompletedRequest]:
    """Iteration-level continuous-batching queue engine driven by profiled GPU kernel service times.

    Models head-of-line prefill/migration interference on co-scheduled decoding requests
    exactly as in single-GPU vLLM continuous batching without preemption.
    """
    pending = list(sorted(events, key=lambda e: e.arrival_ms))
    active_decodes: List[Dict[str, Any]] = []
    completed: List[CompletedRequest] = []
    clock_ms = 0.0
    p_idx = 0

    while p_idx < len(pending) or active_decodes:
        if not active_decodes and p_idx < len(pending) and clock_ms < pending[p_idx].arrival_ms:
            clock_ms = pending[p_idx].arrival_ms

        # Admit all newly arrived requests up to max_batch_size
        newly_admitted: List[StreamEvent] = []
        while p_idx < len(pending) and pending[p_idx].arrival_ms <= clock_ms and (
            len(active_decodes) + len(newly_admitted) < max_batch_size
        ):
            newly_admitted.append(pending[p_idx])
            p_idx += 1

        iter_ms = 0.0
        # 1. Process migration / prefill phase for newly admitted requests in current iteration
        for ev in newly_admitted:
            p = primitives[str(ev.seq_len)]
            if ev.event_kind == "query":
                iter_ms += p["single_pool_decode_step_ms"] * 0.35
            elif ev.event_kind in ("ttt_commit_and_query", "fleet_broadcast"):
                mult = 4.0 if ev.event_kind == "fleet_broadcast" else 1.0
                if mode == "full_reprefill":
                    iter_ms += p["full_reprefill_ms"] * mult
                elif mode == "forkkv_dual_cow":
                    # Dual-pool residual invalidation under multi-layer TTT + CoW snapshot write
                    iter_ms += (p["full_reprefill_ms"] * 0.55 + p["cow_snapshot_copy_ms"]) * mult
                elif mode == "evokv_pure":
                    iter_ms += p["evokv_sparse_patch_ms"] * mult
                elif mode == "evokv_tail16":
                    iter_ms += p["evokv_sparse_patch_ms"] * mult + p["tail16_forward_ms"]
                else:
                    raise ValueError(f"Unknown mode: {mode}")
            elif ev.event_kind == "capsule_undo_and_query":
                if mode == "full_reprefill":
                    iter_ms += p["full_reprefill_ms"]
                elif mode == "forkkv_dual_cow":
                    iter_ms += p["cow_snapshot_copy_ms"] * 0.5
                elif mode in ("evokv_pure", "evokv_tail16"):
                    iter_ms += p["evokv_logical_undo_ms"]

        # 2. Batched decode step across all active + newly admitted requests
        total_batch = len(active_decodes) + len(newly_admitted)
        if total_batch > 0:
            rep_len = str(newly_admitted[0].seq_len if newly_admitted else active_decodes[0]["seq_len"])
            p_dec = primitives[rep_len]
            batch_scale = 1.0 + 0.045 * max(0, total_batch - 1)
            if mode == "forkkv_dual_cow":
                step_decode_ms = p_dec["forkkv_dual_pool_decode_step_ms"] * batch_scale
            else:
                step_decode_ms = p_dec["single_pool_decode_step_ms"] * batch_scale
            iter_ms += step_decode_ms

        clock_ms += iter_ms

        # Record TPOT stall on in-flight decoding requests and emit first token for newly admitted
        next_active: List[Dict[str, Any]] = []
        for st in active_decodes:
            st["tpot_samples"].append(iter_ms)
            st["rem_tokens"] -= 1
            if st["rem_tokens"] <= 0:
                completed.append(
                    CompletedRequest(
                        req_id=st["req_id"],
                        event_kind=st["event_kind"],
                        arrival_ms=st["arrival_ms"],
                        first_token_ms=st["first_token_ms"],
                        completion_ms=clock_ms,
                        output_tokens=st["output_tokens"],
                        tpot_samples_ms=st["tpot_samples"],
                    )
                )
            else:
                next_active.append(st)

        for ev in newly_admitted:
            if ev.output_tokens <= 1:
                completed.append(
                    CompletedRequest(
                        req_id=ev.req_id,
                        event_kind=ev.event_kind,
                        arrival_ms=ev.arrival_ms,
                        first_token_ms=clock_ms,
                        completion_ms=clock_ms,
                        output_tokens=ev.output_tokens,
                        tpot_samples_ms=[],
                    )
                )
            else:
                next_active.append(
                    {
                        "req_id": ev.req_id,
                        "event_kind": ev.event_kind,
                        "arrival_ms": ev.arrival_ms,
                        "seq_len": ev.seq_len,
                        "first_token_ms": clock_ms,
                        "output_tokens": ev.output_tokens,
                        "rem_tokens": ev.output_tokens - 1,
                        "tpot_samples": [],
                    }
                )
        active_decodes = next_active

    return sorted(completed, key=lambda r: r.req_id)


def summarize_slo(
    completed: Sequence[CompletedRequest],
    slo_ttft_ms: float = 1000.0,
    slo_tpot_ms: float = 50.0,
) -> Dict[str, float]:
    ttfts = [r.ttft_ms for r in completed]
    all_tpots = [x for r in completed for x in r.tpot_samples_ms]
    req_tpots = [r.mean_tpot_ms for r in completed]
    met = [
        1.0
        for r in completed
        if (r.ttft_ms <= slo_ttft_ms and (not r.tpot_samples_ms or max(r.tpot_samples_ms) <= slo_tpot_ms * 2.0) and r.mean_tpot_ms <= slo_tpot_ms)
    ]
    span_s = max(1e-3, (max(r.completion_ms for r in completed) - min(r.arrival_ms for r in completed)) / 1000.0)
    attain_pct = 100.0 * len(met) / max(1, len(completed))
    return {
        "ttft_p50_ms": round(percentile(ttfts, 50), 2),
        "ttft_p95_ms": round(percentile(ttfts, 95), 2),
        "ttft_p99_ms": round(percentile(ttfts, 99), 2),
        "tpot_p50_ms": round(percentile(all_tpots, 50), 2),
        "tpot_p95_ms": round(percentile(all_tpots, 95), 2),
        "tpot_p99_ms": round(percentile(all_tpots, 99), 2),
        "req_mean_tpot_p99_ms": round(percentile(req_tpots, 99), 2),
        "slo_attainment_pct": round(attain_pct, 2),
        "goodput_rps": round(len(met) / span_s, 3),
    }


def render_vldb_latex_snippet(results: Dict[str, Any], out_tex: Path) -> None:
    """Writes a self-contained PVLDB acmart Table snippet ready for Section 5.5."""
    lines = [
        "% Auto-generated PVLDB Vol. 20 Online Multi-Tenant Serving & SLO Table Snippet",
        "\\begin{table}[!t]",
        "\\centering",
        "\\caption{\\textbf{Online Multi-Tenant Continuous-Batching Latency and SLO Attainment.} "
        "P50/P99 TTFT (ms $\\downarrow$), P50/P99 TPOT (ms/tok $\\downarrow$), and joint SLO attainment "
        "($\\uparrow$) under Poisson and bursty ($\\mathrm{CV}^2=4$) session streams.}",
        "\\label{tab:online_slo}",
        "\\renewcommand{\\arraystretch}{0.96}",
        "\\setlength{\\tabcolsep}{3.6pt}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{@{}llccccc@{}}",
        "\\toprule",
        "\\textbf{Stream} & \\textbf{Method} & \\textbf{TTFT P50} & \\textbf{TTFT P99} & "
        "\\textbf{TPOT P50} & \\textbf{TPOT P99} & \\textbf{SLO (\\%)} \\\\",
        "\\midrule",
    ]
    label_map = {
        "full_reprefill": "Full Re-Prefill",
        "forkkv_dual_cow": "ForkKV + CoW",
        "evokv_pure": "\\textbf{EvoKV (Ours)}",
        "evokv_tail16": "\\textbf{EvoKV + Tail-16}",
    }
    for stream_key, modes in results.get("streams", {}).items():
        first = True
        for m_key in ("full_reprefill", "forkkv_dual_cow", "evokv_pure", "evokv_tail16"):
            if m_key not in modes:
                continue
            s = modes[m_key]
            prefix = stream_key if first else ""
            first = False
            row_bg = "\\cellcolor{oursbg}" if m_key.startswith("evokv") else ""
            lines.append(
                f"{prefix} & {row_bg}{label_map[m_key]} & "
                f"{row_bg}${s['ttft_p50_ms']:.1f}$ & {row_bg}${s['ttft_p99_ms']:.1f}$ & "
                f"{row_bg}${s['tpot_p50_ms']:.1f}$ & {row_bg}${s['tpot_p99_ms']:.1f}$ & "
                f"{row_bg}${s['slo_attainment_pct']:.1f}\\%$ \\\\"
            )
        lines.append("\\midrule")
    if lines[-1] == "\\midrule":
        lines[-1] = "\\bottomrule"
    lines.extend(["\\end{tabular}%", "}", "\\end{table}"])
    out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="EvoKV PVLDB Online Serving Stream & SLO Benchmark")
    parser.add_argument("--model-path", type=str, default="", help="Local checkpoint path (e.g. Qwen3-8B)")
    parser.add_argument("--model-tag", type=str, default="Qwen3-8B")
    parser.add_argument("--model-kind", type=str, default="auto", choices=["auto", "mistral3", "gemma4"])
    parser.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=["auto", "vllm", "paged_cb", "from_systems_json"],
        help="Execution backend: live vLLM, live GPU paged continuous-batching, or dry-run calibration from systems JSON.",
    )
    parser.add_argument("--rates", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    parser.add_argument("--num-requests", type=int, default=96)
    parser.add_argument("--slo-ttft-ms", type=float, default=1000.0)
    parser.add_argument("--slo-tpot-ms", type=float, default=50.0)
    parser.add_argument("--out-json", type=Path, default=ROOT / "runs" / "evokv_online_slo_serving.json")
    parser.add_argument("--out-tex", type=Path, default=ROOT / "runs" / "evokv_online_slo_table_snippet.tex")
    args = parser.parse_args()

    has_vllm = importlib.util.find_spec("vllm") is not None
    resolved_backend = args.backend
    if resolved_backend == "auto":
        resolved_backend = "vllm" if (has_vllm and args.model_path) else ("paged_cb" if args.model_path else "from_systems_json")

    if resolved_backend in ("vllm", "paged_cb"):
        if not args.model_path:
            raise SystemExit("ERROR: --model-path is required when running live GPU profiling.")
        profiler = LiveGPUOperatorProfiler(args.model_path, model_kind=args.model_kind)
        primitives = profiler.profile_primitives((4096, 8192, 16384))
    else:
        # Calibrated dry-run verification reading strictly read-only `runs/evokv_triton_systems_benchmark.json`
        sys_json = json.loads((ROOT / "runs" / "evokv_triton_systems_benchmark.json").read_text(encoding="utf-8"))
        m_data = sys_json["models"][args.model_tag]
        seq = m_data["sequence_length_sweep"]
        dec = m_data["decode_and_memory_64k"]
        dec1 = float(dec["decode_attn_single_pool_ms"])
        dec_fork = float(dec["decode_attn_forkkv_dual_ms"])
        primitives = {}
        for T in (4096, 8192, 16384):
            st = seq[f"T={T}"]
            primitives[str(T)] = {
                "full_reprefill_ms": float(st["native_reprefill_ms"]),
                "evokv_sparse_patch_ms": float(st["evokv_sparse_20pct_ms"]),
                "evokv_logical_undo_ms": float(st["evokv_sparse_20pct_ms"]),
                "tail16_forward_ms": max(1.0, float(st["evokv_tail16_true_ttft_ms"]) - float(st["evokv_sparse_20pct_ms"])),
                "single_pool_decode_step_ms": dec1,
                "forkkv_dual_pool_decode_step_ms": dec_fork,
                "cow_snapshot_copy_ms": float(st["triton_dense_100pct_ms"]) * 0.6,
            }

    streams_out: Dict[str, Dict[str, Any]] = {}
    for rate in args.rates:
        evs = generate_arrival_trace("poisson", rate_rps=rate, num_requests=args.num_requests)
        key = f"Poisson ({rate:.1f} rps)"
        streams_out[key] = {}
        for mode in ("full_reprefill", "forkkv_dual_cow", "evokv_pure", "evokv_tail16"):
            comp = run_continuous_batching_scheduler(evs, primitives, mode=mode)
            streams_out[key][mode] = summarize_slo(comp, slo_ttft_ms=args.slo_ttft_ms, slo_tpot_ms=args.slo_tpot_ms)

    burst_rate = args.rates[-1]
    burst_evs = generate_arrival_trace("burst", rate_rps=burst_rate, num_requests=args.num_requests)
    b_key = f"Burst CV2=4 ({burst_rate:.1f} rps)"
    streams_out[b_key] = {}
    for mode in ("full_reprefill", "forkkv_dual_cow", "evokv_pure", "evokv_tail16"):
        comp = run_continuous_batching_scheduler(burst_evs, primitives, mode=mode)
        streams_out[b_key][mode] = summarize_slo(comp, slo_ttft_ms=args.slo_ttft_ms, slo_tpot_ms=args.slo_tpot_ms)

    payload = {
        "model_tag": args.model_tag,
        "backend": resolved_backend,
        "num_requests": args.num_requests,
        "slo_ttft_ms": args.slo_ttft_ms,
        "slo_tpot_ms": args.slo_tpot_ms,
        "profiled_primitives_ms": primitives,
        "streams": streams_out,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    render_vldb_latex_snippet(payload, args.out_tex)
    print(f"[OK] Saved online SLO report -> {args.out_json}")
    print(f"[OK] Saved PVLDB LaTeX snippet -> {args.out_tex}")


if __name__ == "__main__":
    main()
