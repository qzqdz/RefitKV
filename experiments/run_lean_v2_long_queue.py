#!/usr/bin/env python3
"""Lean-PatchKV v2 Tier-1 benchmark: 32K-64K multi-session live queue on one H100.

Every adapted request is scored against a measured Full Re-Prefill reference (no projection).
Modes: full_reprefill (reference + latency), cacheblend_15, forkkv_proj (stale reuse under the
projected adapter), stale_t16 (tail-16 refresh only, attribution control), lean_patchkv and
lean_patchkv_t16 (1 micro-forward of 128 tokens + batched synthesis + dirty-page CoW rollback).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ltkv.frontier_scaleup import BlockActivityMask, FrontierEvoKVManager, FrontierFusedSparsePagedEngine
from ltkv.lean_patchkv import (
    LeanBatchedPatchSynthesizer,
    compute_strict_exact_prefix_certificate,
    pin_dirty_pages_cow,
    rollback_dirty_pages_cow,
)
from run_evokv_drift_and_cacheblend_study import cacheblend_selective_recompute
from run_evokv_h100_scaleup import offload_hybrid_cache_cpu, restore_hybrid_cache_gpu
from run_evokv_multimodel_accuracy import build_benchmark_workloads
from run_h100_pvldb_expansion import cuda_median_ms, percentile
from run_h100_r6_closure import FastGroupFusedGateRunner, _core_bundle_path
from run_h100_r9_closure import _load_single_gpu_model
from run_h100_v2_sql_and_live_serving import (
    _activate_slot_weights,
    _build_page_aligned_sql_prefix,
    _calibrate_transition_decoupled_scales,
    _delta_between_slots,
    _encode_all_masked_ttt_pairs,
)

TURN_PATTERN = [
    "query", "hotswap", "query", "query", "rollback",
    "query", "ttt_commit", "query", "query", "rollback",
]
LEAN_MODES = ("lean_patchkv", "lean_patchkv_t16")
ALL_MODES = ("full_reprefill", "forkkv_proj", "stale_t16", "lean_patchkv", "lean_patchkv_t16")


def _slot_weights(mgr: FrontierEvoKVManager, name: str) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]:
    return {k: (b.clone(), a.clone()) for k, w in mgr.wrapped_modules.items() for s, (b, a) in w.committed_slots.items() if s == name}


def _kl_t1(lp_ref: torch.Tensor, lp: torch.Tensor) -> Tuple[float, float]:
    kl = float((lp_ref.exp() * (lp_ref - lp)).sum(dim=-1).mean().item())
    t1 = float((lp_ref.argmax(dim=-1) == lp.argmax(dim=-1)).float().mean().item() * 100.0)
    return kl, t1


def prefill(model, ids: torch.Tensor, chunk: int):
    """Chunked prefill (one forward when T <= chunk)."""
    T = int(ids.shape[1])
    if chunk <= 0 or T <= chunk:
        return model(input_ids=ids, use_cache=True, logits_to_keep=1).past_key_values
    kv = None
    for i in range(0, T, chunk):
        kv = model(input_ids=ids[:, i:i + chunk], past_key_values=kv, use_cache=True, logits_to_keep=1).past_key_values
    return kv


def run(args: argparse.Namespace) -> Dict[str, Any]:
    t_wall0 = time.perf_counter()
    T = int(args.seq_len)
    n_sess = int(args.num_sessions)
    print(f"=== [Lean v2 long queue] {args.model_name} | T={T} | sessions={n_sess} ===", flush=True)
    model, tok, spec = _load_single_gpu_model(args.kind, args.model_path)
    edev = next(spec.text_model.embed_tokens.parameters()).device

    wl = build_benchmark_workloads(_core_bundle_path())
    pub_bd = json.loads((ROOT / "data" / "evokv_public_benchmark_bundle.json").read_text(encoding="utf-8"))
    anc_raw = tok(wl["anchor_prefix_text"], return_tensors="pt", add_special_tokens=True).input_ids[:, :320]
    anc_ids = anc_raw[:, : max(16, (int(anc_raw.shape[1]) // 16) * 16)]
    anc_txt = tok.decode(anc_ids[0], skip_special_tokens=True)
    gsm_cal = [tok(x, return_tensors="pt", add_special_tokens=True).input_ids[:, :256] for x in pub_bd["gsm_calib"][:12]]
    tool_sessions = pub_bd["public_tool_suite"]["sessions"]
    all_sql = [t for t in pub_bd["lifelong_db_suite"]["tasks"] if t.get("is_select", True)]
    disj_cal = [tok(s["traj_text"], return_tensors="pt", add_special_tokens=True).input_ids[:, :512] for s in tool_sessions[36:60]]
    no_think = "<think>\n</think>\n" if "qwen3" in args.model_name.lower() else ""

    # ---------------- adapters: tool / sql specialists + private TTT slot ----------------
    mgr = FrontierEvoKVManager(model, spec, lora_rank=8, lora_alpha=16.0, cap_rank=64, shield_enabled=True)
    mgr.calibrate_subspaces_and_wrap([anc_ids], gsm_cal, disj_cal)
    for w in mgr.wrapped_modules.values():
        w.deadzone_tol = float(args.deadzone_tol)
    for _gm in (model, spec.text_model):
        if hasattr(_gm, "gradient_checkpointing_enable"):
            _gm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def _ckpt_hook(_m: nn.Module, _inp: Any) -> None:
        g = bool(torch.is_grad_enabled())
        model.train(g)
        spec.text_model.train(g)

    hk = model.register_forward_pre_hook(_ckpt_hook)
    t_pairs = [(s["traj_text"][-700:] + "\n" + s["query_prompt"], " " + s["target_continuation"] + "\n") for s in tool_sessions[0:12]]
    tool_ids, tool_mask, _ = _encode_all_masked_ttt_pairs(tok, "", t_pairs, max_tokens=5120, header_weight=0.0)
    mgr.run_online_lora_ttt_and_build_patch("slot_tool", tool_ids, ttt_loss_mask=tool_mask, steps=20, lr=float(args.tool_lr),
                                            use_wiener_cov=True, use_interlayer_coupling=False, inter_rank=0, seed=2027)
    w_tool = _slot_weights(mgr, "slot_tool")
    for w in mgr.wrapped_modules.values():
        w.excise_capsule("slot_tool")
    s_pairs = [
        (f"[Active SQLite Schema]\n{t['table_info']}\n[User Request] {t['instruction']}\n"
         f"Output ONLY one valid SQLite SELECT query ending with `;`.\n{no_think}SQL:", f" {t['gold_sql'].strip()}\n")
        for t in all_sql[20:36]
    ]
    sql_ids, sql_mask, _ = _encode_all_masked_ttt_pairs(tok, "", s_pairs, max_tokens=5120, header_weight=0.0)
    mgr.run_online_lora_ttt_and_build_patch("slot_sql", sql_ids, ttt_loss_mask=sql_mask, steps=10, lr=5.0e-4,
                                            use_wiener_cov=True, use_interlayer_coupling=False, inter_rank=0, seed=2047)
    w_sql = _slot_weights(mgr, "slot_sql")
    for w in mgr.wrapped_modules.values():
        w.excise_capsule("slot_sql")
    priv_pairs = [
        (f"{s['traj_text'][-600:]}\n[Live Policy Hotfix] Enforce strict JSON schema & status_code=1.\n{s['query_prompt']}",
         f" {s['target_continuation']}\n")
        for s in tool_sessions[28:36]
    ]
    priv_ids, priv_mask, _ = _encode_all_masked_ttt_pairs(tok, "", priv_pairs, max_tokens=3072, header_weight=0.0)
    mgr.run_online_lora_ttt_and_build_patch("slot_priv_ttt", priv_ids, ttt_loss_mask=priv_mask, steps=10, lr=6.0e-4,
                                            use_wiener_cov=True, use_interlayer_coupling=False, inter_rank=0, seed=303)
    w_priv = _slot_weights(mgr, "slot_priv_ttt")
    for w in mgr.wrapped_modules.values():
        w.excise_capsule("slot_priv_ttt")
        w.ttt_A.requires_grad_(False)
        w.ttt_B.requires_grad_(False)
    hk.remove()
    for _gm in (model, spec.text_model):
        if hasattr(_gm, "gradient_checkpointing_disable"):
            _gm.gradient_checkpointing_disable()
    model.eval()
    spec.text_model.eval()
    gc.collect()
    torch.cuda.empty_cache()

    fast_runner = FastGroupFusedGateRunner(mgr)
    fast_runner.install()

    def _act(slot_w) -> None:
        _activate_slot_weights(mgr, slot_w)
        fast_runner.refresh_active_slots()
        fast_runner.clear_step_ptrs()

    all_keys = list(mgr.wrapped_modules.keys())
    delta_map = {
        "Tool_to_SQL": _delta_between_slots(w_tool, w_sql, all_keys),
        "SQL_to_Tool": _delta_between_slots(w_sql, w_tool, all_keys),
        "Tool_to_PrivTTT": _delta_between_slots(w_tool, w_priv, all_keys),
        "SQL_to_PrivTTT": _delta_between_slots(w_sql, w_priv, all_keys),
    }
    probe_512 = mgr.active_anchor_snippets[0].to(edev)
    probe_128 = probe_512[:, :128].contiguous()
    lean = LeanBatchedPatchSynthesizer(mgr, fit_ids=probe_128, max_rope_len=T + 128, inter_rank=8)
    _act(w_tool)
    s0_tool = lean.cache_version_fit_states("tool")
    _act(w_sql)
    s0_sql = lean.cache_version_fit_states("sql")
    _act(w_priv)
    s1_priv = lean.cache_version_fit_states("priv")

    # ---------------- registered (offline-calibrated) specialist transitions ----------------
    tool_val_seqs = []
    for sv in tool_sessions[24:28]:
        ct = tok(f"{anc_txt}\n{sv['traj_text']}", return_tensors="pt", add_special_tokens=True).input_ids
        cl = max(64, (int(ct.shape[1]) // 16) * 16)
        qv = tok(f"\n{sv['query_prompt']}", return_tensors="pt", add_special_tokens=False).input_ids
        av = tok(f" {sv['target_continuation']}\n", return_tensors="pt", add_special_tokens=False).input_ids[:, :96]
        tool_val_seqs.append((ct[:, :cl], torch.cat([qv, av], dim=1), int(qv.shape[1])))
    sql_hist_bg = "\n".join(f"[SQL] {t['instruction']} -> {t['gold_sql']}" for t in all_sql[20:24])
    sql_val_seqs = []
    for t_sv in all_sql[16:20]:
        pv, _ = _build_page_aligned_sql_prefix(tok, anc_ids, tool_sessions[20]["traj_text"][:500] + "\n" + sql_hist_bg[:400], t_sv["table_info"])
        qv = tok(f"[User Request] {t_sv['instruction']}\nOutput ONLY one valid SQLite SELECT query ending with `;`.\n{no_think}SQL:",
                 return_tensors="pt", add_special_tokens=False).input_ids
        av = tok(f" {t_sv['gold_sql'].strip()}\n", return_tensors="pt", add_special_tokens=False).input_ids[:, :128]
        sql_val_seqs.append((pv, torch.cat([qv, av], dim=1), int(qv.shape[1])))
    registered: Dict[str, FrontierFusedSparsePagedEngine] = {}
    probe_seqs = [s.to(edev) for s in mgr.active_anchor_snippets[:2]]
    with torch.no_grad():
      if args.legacy_swap:
        for tr_k, s_w, d_w, v_sq in [("Tool_to_SQL", w_tool, w_sql, sql_val_seqs), ("SQL_to_Tool", w_sql, w_tool, tool_val_seqs)]:
            _act(s_w)
            b_p = [model(input_ids=p, use_cache=True).past_key_values for p in probe_seqs]
            _act(d_w)
            a_p = [model(input_ids=p, use_cache=True).past_key_values for p in probe_seqs]
            pl = mgr._synthesize_patch_plan(f"reg_{tr_k}", delta_map[tr_k], b_p, a_p, probe_seqs, True, True, 8)
            fast_runner.uninstall()
            _calibrate_transition_decoupled_scales(model, spec, mgr, pl, s_w, d_w, v_sq)
            fast_runner.install()
            registered[tr_k] = FrontierFusedSparsePagedEngine(spec, pl, max_rope_len=T + 128)
            del b_p, a_p
    torch.cuda.empty_cache()

    # ---------------- long sessions + strict prefix certificate ----------------
    sessions = []
    cert_reports = []
    with torch.no_grad():
        for i_s, ep_raw in enumerate(wl["long_sessions_raw"][:n_sess]):
            t_sq, t_tl, t_pr = all_sql[i_s], tool_sessions[12 + i_s], tool_sessions[20 + i_s]
            tail = tok(f"\n[Active SQLite Schema]\n{t_sq['table_info']}\n[Recent Tool Context]\n{t_tl['traj_text'][-900:]}\n{t_pr['traj_text'][-600:]}\n",
                       return_tensors="pt", add_special_tokens=False).input_ids
            h_ids = tok(ep_raw["openclaw_history"], return_tensors="pt", add_special_tokens=False).input_ids
            need_mid = max(64, T - int(anc_ids.shape[1]) - int(tail.shape[1]))
            reps = (need_mid + int(h_ids.shape[1]) - 1) // int(h_ids.shape[1])
            ctx = torch.cat([anc_ids, h_ids.repeat(1, reps)[:, :need_mid], tail], dim=1)[:, :T].to(edev)
            q_sql = tok(f"\n[User Request] {t_sq['instruction']}\nOutput ONLY one valid SQLite SELECT query ending with `;`.\n{no_think}SQL: {t_sq['gold_sql'].strip()}",
                        return_tensors="pt", add_special_tokens=False).input_ids[:, :48].to(edev)
            q_tool = tok(f"\n{t_tl['query_prompt']} {t_tl['target_continuation']}", return_tensors="pt", add_special_tokens=False).input_ids[:, :48].to(edev)
            q_ttt = tok(f"\n[Live Policy Hotfix] Enforce strict JSON schema & status_code=1.\n{t_pr['query_prompt']} {t_pr['target_continuation']}",
                        return_tensors="pt", add_special_tokens=False).input_ids[:, :48].to(edev)
            t2s = (i_s % 2 == 0)
            init_slot, swap_slot = (w_tool, w_sql) if t2s else (w_sql, w_tool)
            qry = {"init": q_tool if t2s else q_sql, "swap": q_sql if t2s else q_tool, "ttt": q_ttt}
            fast_runner.uninstall()
            _activate_slot_weights(mgr, init_slot)
            ch = int(args.prefill_chunk)
            cert_ids = ctx if (ch <= 0 or T <= ch) else ctx[:, :ch]
            _, m0, st = compute_strict_exact_prefix_certificate(mgr, cert_ids, block_size=16, bf16_gemm_gate=True)
            nb_all = (T + 15) // 16
            strict_mask = BlockActivityMask(16, list(range(st["certified_prefix_blocks"], nb_all)), nb_all)
            fast_runner.install()
            cert_reports.append(st)
            _act(init_slot)
            torch.cuda.synchronize()
            tp0 = time.perf_counter()
            kv_seed = prefill(model, ctx, int(args.prefill_chunk))
            torch.cuda.synchronize()
            prefill_ms = (time.perf_counter() - tp0) * 1000.0
            kv_cpu = offload_hybrid_cache_cpu(kv_seed)
            del kv_seed
            torch.cuda.empty_cache()
            sessions.append(dict(ctx=ctx, qry=qry, kv_cpu=kv_cpu, mask=strict_mask, init=init_slot, swap=swap_slot,
                                 swap_key="Tool_to_SQL" if t2s else "SQL_to_Tool",
                                 ttt_key="Tool_to_PrivTTT" if t2s else "SQL_to_PrivTTT",
                                 s0=s0_tool if t2s else s0_sql, s1_swap=s0_sql if t2s else s0_tool, prefill_ms=prefill_ms))
            print(f"  session {i_s}: prefill {prefill_ms:.1f} ms | certified blocks {st.get('certified_prefix_blocks')} | active {len(strict_mask.active_block_indices)}", flush=True)

    # Synthesis latency at this context length (independent of T by construction)
    def _syn_1fwd() -> None:
        _act(w_priv)
        s1 = lean.cache_version_fit_states("tmp")
        lean.synthesize_batched(delta_map["Tool_to_PrivTTT"], s0_tool, s1, alpha_zones=(0.85,) * 3, beta_zones=(0.5,) * 3, use_inter=True)

    with torch.no_grad():
        _syn_1fwd()
        syn_ms = cuda_median_ms(_syn_1fwd, warmup=2, iters=9)

    # ---------------- live queue ----------------
    n_req = int(args.num_requests)
    schedule: List[Tuple[int, str]] = []
    ctr = [0] * n_sess
    for rid in range(n_req):
        sid = rid % n_sess
        schedule.append((sid, TURN_PATTERN[ctr[sid] % len(TURN_PATTERN)]))
        ctr[sid] += 1
    modes = [m for m in args.modes.split(",") if m]
    assert modes[0] == "full_reprefill", "full_reprefill must run first (reference)"

    results: Dict[str, Any] = {}
    for rate in [float(x) for x in args.rates.split(",")]:
        for seed in [int(x) for x in args.seeds.split(",")]:
            rng = random.Random(seed)
            arr = [0.0]
            for _ in range(1, n_req):
                arr.append(arr[-1] + rng.expovariate(rate / 1000.0))
            ref: Dict[int, torch.Tensor] = {}
            combo: Dict[str, Any] = {}
            for mode in modes:
                torch.cuda.reset_peak_memory_stats()
                kvs = [restore_hybrid_cache_gpu(s["kv_cpu"]) for s in sessions]
                state = ["init"] * n_sess
                snaps: List[Optional[Any]] = [None] * n_sess
                cursor = 0.0
                recs: List[Dict[str, Any]] = []
                with torch.no_grad():
                    for rid, (sid, knd) in enumerate(schedule):
                        S = sessions[sid]
                        ctx, mask = S["ctx"], S["mask"]
                        kv = kvs[sid]
                        if knd == "hotswap":
                            state[sid] = "swap"
                        elif knd == "ttt_commit":
                            state[sid] = "ttt"
                        elif knd == "rollback":
                            state[sid] = "init"
                        cur = state[sid]
                        tgt = S["init"] if cur == "init" else (S["swap"] if cur == "swap" else w_priv)
                        start = max(arr[rid], cursor)
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        syn, pat, pin = 0.0, 0.0, 0.0
                        _act(tgt)
                        if knd in ("hotswap", "ttt_commit", "rollback"):
                            if mode == "full_reprefill":
                                kvs[sid] = None
                                del kv
                                ts = time.perf_counter()
                                kv = prefill(model, ctx, int(args.prefill_chunk))
                                torch.cuda.synchronize()
                                pat = (time.perf_counter() - ts) * 1000.0
                            elif mode == "full_reprefill_cow" and knd == "rollback":
                                ts = time.perf_counter()
                                rollback_dirty_pages_cow(kv, spec, snaps[sid])
                                snaps[sid] = None
                                torch.cuda.synchronize()
                                pat = (time.perf_counter() - ts) * 1000.0
                            elif mode == "full_reprefill_cow":
                                ts = time.perf_counter()
                                snaps[sid] = pin_dirty_pages_cow(kv, spec, mask, T, host=bool(args.host_cow))
                                torch.cuda.synchronize()
                                pin = (time.perf_counter() - ts) * 1000.0
                                kvs[sid] = None
                                del kv
                                kv = prefill(model, ctx, int(args.prefill_chunk))
                                torch.cuda.synchronize()
                                pat = (time.perf_counter() - ts) * 1000.0
                            elif mode in ("cacheblend_15_cow", "cacheblend_5pct_cow", "cacheblend_2pct_cow", "cacheblend_1pct_cow") and knd == "rollback":
                                ts = time.perf_counter()
                                rollback_dirty_pages_cow(kv, spec, snaps[sid])
                                snaps[sid] = None
                                torch.cuda.synchronize()
                                pat = (time.perf_counter() - ts) * 1000.0
                            elif mode in ("cacheblend_15", "cacheblend_15_cow", "cacheblend_5pct_cow", "cacheblend_2pct_cow", "cacheblend_1pct_cow"):
                                cb_ratio = 0.15 if "15" in mode else (0.05 if "5pct" in mode else (0.02 if "2pct" in mode else 0.01))
                                fast_runner.clear_step_ptrs()
                                ts = time.perf_counter()
                                if mode.endswith("_cow"):
                                    snaps[sid] = pin_dirty_pages_cow(kv, spec, mask, T, host=bool(args.host_cow))
                                    torch.cuda.synchronize()
                                    pin = (time.perf_counter() - ts) * 1000.0
                                if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
                                    torch.backends.cuda.enable_cudnn_sdp(True)
                                try:
                                    kv = cacheblend_selective_recompute(model, ctx, kv, recompute_ratio=cb_ratio, in_place=True)
                                finally:
                                    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
                                        torch.backends.cuda.enable_cudnn_sdp(False)
                                fast_runner.clear_step_ptrs()
                                torch.cuda.synchronize()
                                pat = (time.perf_counter() - ts) * 1000.0
                            elif mode == "stale_t16" and knd != "rollback":
                                ts = time.perf_counter()
                                kv.crop(T - 16)
                                kv = model(input_ids=ctx[:, -16:], past_key_values=kv, use_cache=True).past_key_values
                                torch.cuda.synchronize()
                                pat = (time.perf_counter() - ts) * 1000.0
                            elif mode == "stale_t16" and knd == "rollback":
                                ts = time.perf_counter()
                                kv.crop(T - 16)
                                kv = model(input_ids=ctx[:, -16:], past_key_values=kv, use_cache=True).past_key_values
                                torch.cuda.synchronize()
                                pat = (time.perf_counter() - ts) * 1000.0
                            elif mode in LEAN_MODES and knd == "rollback":
                                ts = time.perf_counter()
                                rollback_dirty_pages_cow(kv, spec, snaps[sid])
                                snaps[sid] = None
                                torch.cuda.synchronize()
                                pat = (time.perf_counter() - ts) * 1000.0
                            elif mode in LEAN_MODES:
                                if knd == "hotswap" and args.legacy_swap:
                                    eng = registered[S["swap_key"]]
                                elif knd == "hotswap":
                                    ts = time.perf_counter()
                                    eng, _ = lean.synthesize_batched(delta_map[S["swap_key"]], S["s0"], S["s1_swap"],
                                                                     alpha_zones=(0.85,) * 3, beta_zones=(0.5,) * 3, use_inter=True)
                                    torch.cuda.synchronize()
                                    syn = (time.perf_counter() - ts) * 1000.0
                                else:
                                    ts = time.perf_counter()
                                    s1 = lean.cache_version_fit_states("rt")
                                    eng, _ = lean.synthesize_batched(delta_map[S["ttt_key"]], S["s0"], s1,
                                                                     alpha_zones=(0.85,) * 3, beta_zones=(0.5,) * 3, use_inter=True)
                                    torch.cuda.synchronize()
                                    syn = (time.perf_counter() - ts) * 1000.0
                                tp = time.perf_counter()
                                snaps[sid] = pin_dirty_pages_cow(kv, spec, mask, T, host=bool(args.host_cow))
                                torch.cuda.synchronize()
                                pin = (time.perf_counter() - tp) * 1000.0
                                if mode == "lean_patchkv_t16":
                                    nb = (T - 16) // 16
                                    m16 = BlockActivityMask(16, [b for b in mask.active_block_indices if b < nb], nb)
                                    kv.crop(T - 16)
                                    eng.apply_to_hybrid_cache(kv, m16, T - 16, in_place=True)
                                    kv = model(input_ids=ctx[:, -16:], past_key_values=kv, use_cache=True).past_key_values
                                else:
                                    eng.apply_to_hybrid_cache(kv, mask, T, in_place=True)
                                torch.cuda.synchronize()
                                pat = (time.perf_counter() - tp) * 1000.0
                            # forkkv_proj: reuse stale pages under the projected adapter (no writeback)
                        fast_runner.clear_step_ptrs()
                        out = model(input_ids=S["qry"][cur], past_key_values=kv, use_cache=True)
                        lp = F.log_softmax(out.logits[0].float(), dim=-1)
                        nxt = out.logits[:, -1:].argmax(dim=-1)
                        kv_dec = out.past_key_values
                        torch.cuda.synchronize()
                        exec_ms = (time.perf_counter() - t0) * 1000.0
                        ttft = start + exec_ms - arr[rid]
                        if mode == "full_reprefill":
                            ref[rid] = lp.detach().clone()
                        kl, t1 = _kl_t1(ref[rid], lp)
                        cur_ms = start + exec_ms
                        for _ in range(int(args.decode_steps) - 1):
                            td = time.perf_counter()
                            fast_runner.clear_step_ptrs()
                            od = model(input_ids=nxt, past_key_values=kv_dec, use_cache=True)
                            nxt = od.logits[:, -1:].argmax(dim=-1)
                            kv_dec = od.past_key_values
                            torch.cuda.synchronize()
                            cur_ms += (time.perf_counter() - td) * 1000.0
                        kv_dec.crop(T)
                        kvs[sid] = kv_dec
                        cursor = cur_ms
                        out = od = kv_dec = kv = None
                        recs.append(dict(rid=rid, sid=sid, kind=knd, state=cur, ttft_ms=round(ttft, 3), exec_ms=round(exec_ms, 3),
                                         synth_ms=round(syn, 3), patch_ms=round(pat, 3), pin_ms=round(pin, 3), kl=round(kl, 6), top1=round(t1, 2)))
                peak_gb = torch.cuda.max_memory_allocated() / 2**30
                del kvs, snaps
                gc.collect()
                torch.cuda.empty_cache()
                tt = [r["ttft_ms"] for r in recs]
                adapted = [r for r in recs if r["state"] in ("swap", "ttt")]
                undo = [r for r in recs if r["kind"] == "rollback"]
                ev = [r for r in recs if r["kind"] in ("hotswap", "ttt_commit", "rollback")]

                def _joint(rs, tol):
                    return sum(1 for r in rs if r["ttft_ms"] <= args.ttft_slo_ms and r["kl"] <= tol)

                combo[mode] = dict(
                    ttft_p50_ms=round(float(percentile(tt, 50)), 2), ttft_p99_ms=round(float(percentile(tt, 99)), 2),
                    ttft_slo_count=sum(1 for x in tt if x <= args.ttft_slo_ms),
                    joint_005=_joint(recs, 0.05), joint_010=_joint(recs, 0.10), joint_020=_joint(recs, 0.20),
                    mean_kl=round(float(np.mean([r["kl"] for r in recs])), 5),
                    adapted_mean_kl=round(float(np.mean([r["kl"] for r in adapted])), 5) if adapted else 0.0,
                    adapted_median_kl=round(float(np.median([r["kl"] for r in adapted])), 5) if adapted else 0.0,
                    adapted_top1=round(float(np.mean([r["top1"] for r in adapted])), 2) if adapted else 100.0,
                    undo_mean_kl=round(float(np.mean([r["kl"] for r in undo])), 6) if undo else 0.0,
                    undo_max_kl=round(float(np.max([r["kl"] for r in undo])), 6) if undo else 0.0,
                    event_patch_mean_ms=round(float(np.mean([r["patch_ms"] + r["synth_ms"] for r in ev])), 2) if ev else 0.0,
                    ttt_synth_mean_ms=round(float(np.mean([r["synth_ms"] for r in recs if r["kind"] == "ttt_commit"])), 2) if any(r["kind"] == "ttt_commit" for r in recs) else 0.0,
                    peak_hbm_gb=round(peak_gb, 2), records=recs,
                )
                print(f"  [rate={rate} seed={seed} {mode}] P50={combo[mode]['ttft_p50_ms']} P99={combo[mode]['ttft_p99_ms']} "
                      f"SLO={combo[mode]['ttft_slo_count']}/{n_req} J05={combo[mode]['joint_005']} J10={combo[mode]['joint_010']} "
                      f"adaptKL={combo[mode]['adapted_mean_kl']} undoKL={combo[mode]['undo_mean_kl']} ev={combo[mode]['event_patch_mean_ms']}ms "
                      f"peak={combo[mode]['peak_hbm_gb']}GB", flush=True)
            # paired per-request comparison against forkkv_proj on adapted requests
            if "forkkv_proj" in combo:
                fk = combo["forkkv_proj"]["records"]
                for mode in modes:
                    mr = combo[mode]["records"]
                    w_ = sum(1 for a, b in zip(mr, fk) if a["state"] in ("swap", "ttt") and a["kl"] + 1e-6 < b["kl"])
                    l_ = sum(1 for a, b in zip(mr, fk) if a["state"] in ("swap", "ttt") and a["kl"] > b["kl"] + 1e-6)
                    combo[mode]["adapted_kl_wins_losses_vs_forkkv"] = [w_, l_]
            results[f"rate{rate}_seed{seed}"] = combo
            out_partial = dict(model=args.model_name, seq_len=T, results=results)
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json + ".partial").write_text(json.dumps(out_partial), encoding="utf-8")

    payload = dict(
        timestamp_utc=datetime.now(timezone.utc).isoformat(), gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
        transformers=__import__("transformers").__version__, model=args.model_name, seq_len=T, num_sessions=n_sess,
        num_requests=n_req, decode_steps=int(args.decode_steps), ttft_slo_ms=args.ttft_slo_ms,
        session_prefill_ms=[round(s["prefill_ms"], 2) for s in sessions],
        strict_certificate=[{k: v for k, v in st.items() if not isinstance(v, list)} for st in cert_reports],
        active_pages_per_session=[len(s["mask"].active_block_indices) for s in sessions],
        lean_1fwd128_synth_median_ms=round(syn_ms, 2), results=results,
        elapsed_sec=round(time.perf_counter() - t_wall0, 1),
    )
    Path(args.out_json).write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"=== DONE in {payload['elapsed_sec']} s -> {args.out_json} ===", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="qwen3")
    ap.add_argument("--model-name", default="Qwen3-8B")
    ap.add_argument("--model-path", default="/data/chenzhen/models/Qwen3-8B")
    ap.add_argument("--seq-len", type=int, default=32768)
    ap.add_argument("--num-sessions", type=int, default=4)
    ap.add_argument("--num-requests", type=int, default=40)
    ap.add_argument("--decode-steps", type=int, default=8)
    ap.add_argument("--rates", default="0.5")
    ap.add_argument("--seeds", default="2027,2028,2029")
    ap.add_argument("--modes", default=",".join(ALL_MODES))
    ap.add_argument("--ttft-slo-ms", type=float, default=500.0)
    ap.add_argument("--deadzone-tol", type=float, default=0.10)
    ap.add_argument("--host-cow", action="store_true")
    ap.add_argument("--tool-lr", type=float, default=2.0e-3)
    ap.add_argument("--legacy-swap", action="store_true")
    ap.add_argument("--prefill-chunk", type=int, default=0)
    ap.add_argument("--out-json", default=str(ROOT / "runs" / "lean_v2" / "queue_32k_qwen3_8b.json"))
    args = ap.parse_args()
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    run(args)


if __name__ == "__main__":
    main()
