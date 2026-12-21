#!/usr/bin/env python3
"""Round-10 Natural-History Matched Live 32K Joint Queue on Real H100 (PVLDB C001 + C002).

Directly closes BOTH remaining empirical blockers from gpt-6.3-astra:
  1. Pair-interleaved live GPU execution (`for pair in pairs: for mode in modes:`) across
     ALL 8 authentic ZERO-TILING 32K OpenClaw workspace logs (4 disjoint 2-session pairs,
     60 live requests/pair = 240 live requests/method; 144 adapted = 36 Tool->SQL,
     36 SQL->Tool, 72 PrivTTT) with ZERO sequential co-tenant load bias.
  2. Exact paired Target NLL & Base NLL alongside Output KL on the EXACT SAME 240 live
     requests (retaining SQL->Tool), reporting NLL retention stratified by KL band
     (KL <= 0.10, 0.10 < KL <= 0.20, KL > 0.20) and by update direction (C002).
  3. Transparent 20-seed natural-history Q-sweep (Q in {1, 2, 3, 8, 16}) with exact
     event order, exact pass/total numerators & denominators, and direct live-vs-sim
     validation at Q=2 matching the 240-request live queue (C001).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ltkv.frontier_scaleup import BlockActivityMask, FrontierEvoKVManager
from ltkv.lean_patchkv import (
    LeanBatchedPatchSynthesizer,
    compute_strict_exact_prefix_certificate,
    pin_dirty_pages_cow,
    rollback_dirty_pages_cow,
)
from run_evokv_drift_and_cacheblend_study import cacheblend_selective_recompute
from run_evokv_h100_scaleup import offload_hybrid_cache_cpu, restore_hybrid_cache_gpu
from run_evokv_multimodel_accuracy import build_benchmark_workloads
from run_h100_r6_closure import FastGroupFusedGateRunner, _core_bundle_path
from run_h100_v2_sql_and_live_serving import (
    _activate_slot_weights,
    _delta_between_slots,
    _encode_all_masked_ttt_pairs,
)
from run_lean_v2_accuracy import kl_t1, load_model
from run_lean_v2_r9_closure import (
    _build_natural_non_tiled_mid,
    _ckpt_off,
    _ckpt_on,
    _make_ckpt_hook,
    _percentile,
    _prefill,
    _slot_weights,
)


def _mean_sd(vals: List[float], nd: int = 2) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), nd),
        "sd": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, nd),
        "min": round(float(arr.min()), nd),
        "max": round(float(arr.max()), nd),
    }


def _target_nll_from_logp(logp: torch.Tensor, q_ids_cpu: torch.Tensor, t_start: int) -> float:
    """Computes mean target-token NLL from continuation log-probs (next-token alignment)."""
    L = int(q_ids_cpu.shape[1])
    if t_start <= 0 or t_start >= L:
        # Fallback: score second half of continuation
        t_start = max(1, L // 2)
    tgt = q_ids_cpu[0, t_start:L].long()
    pred_lp = logp[t_start - 1 : L - 1]
    return float(F.nll_loss(pred_lp, tgt).item())


def build_pair_schedule(cycles: int = 3) -> List[Tuple[int, str, str]]:
    """Interleaved 2-session schedule: 10 requests/session/cycle x 2 sessions x cycles.
    For cycles=3 => 60 live GPU requests per pair (36 adapted, 24 unadapted/rollback).
    """
    per_sess = [
        ("query", "init"),
        ("swap", "swap"),
        ("query", "swap"),
        ("query", "swap"),
        ("rollback", "init"),
        ("query", "init"),
        ("ttt", "ttt"),
        ("query", "ttt"),
        ("query", "ttt"),
        ("rollback", "init"),
    ]
    events: List[Tuple[int, str, str]] = []
    for _ in range(cycles):
        for kind_e, st_e in per_sess:
            events.append((0, kind_e, st_e))
            events.append((1, kind_e, st_e))
    return events


def _encode_prompt_target(tok, prompt_str: str, target_str: str, max_prompt: int = 40, max_target: int = 24) -> Tuple[torch.Tensor, int]:
    p_ids = tok(prompt_str, return_tensors="pt", add_special_tokens=False).input_ids[:, -max_prompt:]
    t_ids = tok(target_str, return_tensors="pt", add_special_tokens=False).input_ids[:, :max_target]
    if int(t_ids.shape[1]) < 4:
        t_ids = tok(" " + target_str.strip(), return_tensors="pt", add_special_tokens=False).input_ids[:, :max_target]
    full = torch.cat([p_ids, t_ids], dim=1)
    return full, int(p_ids.shape[1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/data/chenzhen/models/Qwen3-8B")
    ap.add_argument("--kind", default="qwen3")
    ap.add_argument("--model-name", default="Qwen3-8B")
    ap.add_argument("--tool-lr", type=float, default=2.0e-3)
    ap.add_argument("--cycles", type=int, default=3)
    ap.add_argument("--rps", type=float, default=0.5)
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--out", default=str(ROOT / "runs" / "lean_v2" / "r10_natural_live_queue_interleaved_qwen3_8b.json"))
    args = ap.parse_args()

    torch.set_grad_enabled(True)
    t_all = time.perf_counter()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"=== [R10 Pair-Interleaved Natural 32K Live Queue + Target NLL] {args.model_name} ===", flush=True)
    model, tok, spec = load_model(args.kind, args.model_path)
    for _vm in ("vision_tower", "multi_modal_projector"):
        if hasattr(model, _vm) and getattr(model, _vm) is not None:
            getattr(model, _vm).to("cpu")
    torch.cuda.empty_cache()
    edev = next(spec.text_model.embed_tokens.parameters()).device

    wl = build_benchmark_workloads(_core_bundle_path())
    pub = json.loads((ROOT / "data" / "evokv_public_benchmark_bundle.json").read_text(encoding="utf-8"))
    nat = json.loads((ROOT / "data" / "openclaw_natural_32k.json").read_text(encoding="utf-8"))
    nat_sessions = nat["sessions"]
    nat_spillover = nat.get("spillover", [])
    tool_sessions = pub["public_tool_suite"]["sessions"]
    sql_tasks = pub["lifelong_db_suite"]["tasks"]

    anc = tok(wl["anchor_prefix_text"], return_tensors="pt", add_special_tokens=True).input_ids[:, :320]
    anc = anc[:, : (int(anc.shape[1]) // 16) * 16]
    gsm_cal = [tok(x, return_tensors="pt", add_special_tokens=True).input_ids[:, :256] for x in pub["gsm_calib"][:12]]
    disj_cal = [tok(s["traj_text"], return_tensors="pt", add_special_tokens=True).input_ids[:, :512] for s in tool_sessions[36:60]]

    no_think = "/no_think\n" if args.kind == "qwen3" else ""
    t_pairs = [(s["traj_text"][-700:] + "\n" + s["query_prompt"], " " + s["target_continuation"] + "\n") for s in tool_sessions[0:12]]
    tool_ids, tool_mask, _ = _encode_all_masked_ttt_pairs(tok, "", t_pairs, max_tokens=5120, header_weight=0.0)
    s_pairs = [
        (
            f"[Active SQLite Schema]\n{t['table_info']}\n[User Request] {t['instruction']}\n"
            f"Output ONLY one valid SQLite SELECT query ending with `;`.\n{no_think}SQL:",
            f" {t['gold_sql'].strip()}\n",
        )
        for t in sql_tasks[20:36]
    ]
    sql_ids, sql_mask, _ = _encode_all_masked_ttt_pairs(tok, "", s_pairs, max_tokens=5120, header_weight=0.0)
    priv_pairs = [
        (
            f"{s['traj_text'][-600:]}\n[Live Policy Hotfix] Enforce strict JSON schema & status_code=1.\n{s['query_prompt']}",
            f" {s['target_continuation']}\n",
        )
        for s in tool_sessions[28:36]
    ]
    priv_ids, priv_mask, _ = _encode_all_masked_ttt_pairs(tok, "", priv_pairs, max_tokens=3072, header_weight=0.0)

    mgr = FrontierEvoKVManager(model, spec, lora_rank=8, lora_alpha=16.0, cap_rank=64, shield_enabled=True)
    mgr.calibrate_subspaces_and_wrap([anc], gsm_cal, disj_cal)
    for w in mgr.wrapped_modules.values():
        w.deadzone_tol = 0.15

    _ckpt_on(model, spec)
    hk = model.register_forward_pre_hook(_make_ckpt_hook(model, spec))
    mgr.run_online_lora_ttt_and_build_patch(
        "slot_tool", tool_ids, ttt_loss_mask=tool_mask, steps=20, lr=args.tool_lr,
        use_wiener_cov=True, use_interlayer_coupling=False, inter_rank=0, seed=2027,
    )
    w_tool = _slot_weights(mgr, "slot_tool")
    for w in mgr.wrapped_modules.values():
        w.excise_capsule("slot_tool")

    mgr.run_online_lora_ttt_and_build_patch(
        "slot_sql", sql_ids, ttt_loss_mask=sql_mask, steps=10, lr=5.0e-4,
        use_wiener_cov=True, use_interlayer_coupling=False, inter_rank=0, seed=2047,
    )
    w_sql = _slot_weights(mgr, "slot_sql")
    for w in mgr.wrapped_modules.values():
        w.excise_capsule("slot_sql")

    mgr.run_online_lora_ttt_and_build_patch(
        "slot_priv_ttt", priv_ids, ttt_loss_mask=priv_mask, steps=10, lr=6.0e-4,
        use_wiener_cov=True, use_interlayer_coupling=False, inter_rank=0, seed=303,
    )
    w_priv = _slot_weights(mgr, "slot_priv_ttt")
    for w in mgr.wrapped_modules.values():
        w.excise_capsule("slot_priv_ttt")
        w.ttt_A.requires_grad_(False)
        w.ttt_B.requires_grad_(False)
    hk.remove()
    _ckpt_off(model, spec)
    torch.set_grad_enabled(False)
    gc.collect()
    torch.cuda.empty_cache()

    fr = FastGroupFusedGateRunner(mgr)
    fr.install()

    def _act(sw):
        _activate_slot_weights(mgr, sw)
        fr.refresh_active_slots()
        fr.clear_step_ptrs()

    T_long = 32768
    probe128 = mgr.active_anchor_snippets[0][:, :128].contiguous().to(edev)
    lean = LeanBatchedPatchSynthesizer(mgr, fit_ids=probe128, max_rope_len=T_long + 512, inter_rank=8)
    for _attr in ("psi_unprojected", "psi_wiener", "m_read_mats", "m_read"):
        _d = getattr(mgr, _attr, None)
        if isinstance(_d, dict):
            _d.clear()
    gc.collect()
    torch.cuda.empty_cache()

    _act(w_tool); s_tool = lean.cache_version_fit_states("tool")
    _act(w_sql); s_sql = lean.cache_version_fit_states("sql")
    _act(w_priv); s_priv = lean.cache_version_fit_states("priv")

    all_keys = list(mgr.wrapped_modules.keys())
    delta_map = {
        "Tool_to_SQL": _delta_between_slots(w_tool, w_sql, all_keys),
        "SQL_to_Tool": _delta_between_slots(w_sql, w_tool, all_keys),
        "Tool_to_PrivTTT": _delta_between_slots(w_tool, w_priv, all_keys),
        "SQL_to_PrivTTT": _delta_between_slots(w_sql, w_priv, all_keys),
    }

    sessions: List[Dict[str, Any]] = []
    print("\n--- Preparing 8 zero-tiling 32K OpenClaw natural sessions + base & projected references ---", flush=True)
    for i_s in range(8):
        t_sq = sql_tasks[i_s]
        t_tl = tool_sessions[12 + i_s]
        t_pr = tool_sessions[20 + i_s]
        t2s = (i_s % 2 == 0)
        init_w, swap_w = (w_tool, w_sql) if t2s else (w_sql, w_tool)
        s_i0, s_sw0 = (s_tool, s_sql) if t2s else (s_sql, s_tool)
        sw_k = "Tool_to_SQL" if t2s else "SQL_to_Tool"
        ttt_k = "Tool_to_PrivTTT" if t2s else "SQL_to_PrivTTT"

        tail_all = tok(
            f"\n[Active SQLite Schema]\n{t_sq['table_info']}\n[Recent Tool Context]\n{t_tl['traj_text'][-900:]}\n{t_pr['traj_text'][-600:]}\n",
            return_tensors="pt", add_special_tokens=False,
        ).input_ids
        need_mid = max(64, T_long - int(anc.shape[1]) - int(tail_all.shape[1]))
        mid_ids, prov_rec = _build_natural_non_tiled_mid(tok, nat_sessions, nat_spillover, i_s, need_mid)
        ctx_q = torch.cat([anc, mid_ids, tail_all], dim=1)[:, :T_long].to(edev)

        q_sql_cpu, ts_sql = _encode_prompt_target(
            tok,
            f"\n[User Request] {t_sq['instruction']}\nOutput ONLY one valid SQLite SELECT query ending with `;`.\n{no_think}SQL:",
            f" {t_sq['gold_sql'].strip()}",
            max_prompt=36, max_target=24,
        )
        q_tool_cpu, ts_tool = _encode_prompt_target(tok, f"\n{t_tl['query_prompt']}", f" {t_tl['target_continuation']}", max_prompt=36, max_target=24)
        q_ttt_cpu, ts_ttt = _encode_prompt_target(
            tok,
            f"\n[Live Policy Hotfix] Enforce strict JSON schema & status_code=1.\n{t_pr['query_prompt']}",
            f" {t_pr['target_continuation']}",
            max_prompt=36, max_target=24,
        )
        qry_cpu = {"init": q_tool_cpu if t2s else q_sql_cpu, "swap": q_sql_cpu if t2s else q_tool_cpu, "ttt": q_ttt_cpu}
        qry_gpu = {k: v.to(edev) for k, v in qry_cpu.items()}
        tstarts = {"init": ts_tool if t2s else ts_sql, "swap": ts_sql if t2s else ts_tool, "ttt": ts_ttt}

        fr.uninstall()
        _activate_slot_weights(mgr, init_w)
        _, _, st_q = compute_strict_exact_prefix_certificate(mgr, ctx_q[:, : args.chunk], block_size=16, bf16_gemm_gate=True)
        nb_q = (T_long + 15) // 16
        mask_q = BlockActivityMask(16, list(range(st_q["certified_prefix_blocks"], nb_q)), nb_q)
        fr.install()

        # Base NLL under Theta_0 (for NLL-gain-retained attribution in C002!)
        _act(None)
        kv_base = _prefill(model, ctx_q, args.chunk)
        base_nlls: Dict[str, float] = {}
        for st_name in ("swap", "ttt"):
            fr.clear_step_ptrs()
            out_b = model(input_ids=qry_gpu[st_name], past_key_values=kv_base, use_cache=False)
            lp_b = F.log_softmax(out_b.logits[0].float(), dim=-1).cpu()
            base_nlls[st_name] = _target_nll_from_logp(lp_b, qry_cpu[st_name], tstarts[st_name])
            del out_b
        del kv_base
        torch.cuda.empty_cache()

        ref_lps: Dict[str, torch.Tensor] = {}
        ref_nlls: Dict[str, float] = {}
        kv0_cpu = None
        for st_name, sw_use in [("init", init_w), ("swap", swap_w), ("ttt", w_priv)]:
            _act(sw_use)
            kv_r = _prefill(model, ctx_q, args.chunk)
            if st_name == "init":
                kv0_cpu = offload_hybrid_cache_cpu(kv_r)
            fr.clear_step_ptrs()
            out_r = model(input_ids=qry_gpu[st_name], past_key_values=kv_r, use_cache=False)
            lp_r = F.log_softmax(out_r.logits[0].float(), dim=-1).cpu()
            ref_lps[st_name] = lp_r
            ref_nlls[st_name] = _target_nll_from_logp(lp_r, qry_cpu[st_name], tstarts[st_name])
            del kv_r, out_r
            torch.cuda.empty_cache()

        sessions.append(dict(
            sid=i_s,
            session_id=prov_rec["session_id"],
            zero_repetition=prov_rec["zero_repetition"],
            cert_blocks=st_q["certified_prefix_blocks"],
            ctx=ctx_q,
            mask=mask_q,
            kv0_cpu=kv0_cpu,
            init_w=init_w,
            swap_w=swap_w,
            ttt_w=w_priv,
            s0=s_i0,
            s_swap=s_sw0,
            sw_k=sw_k,
            ttt_k=ttt_k,
            qry=qry_gpu,
            qry_cpu=qry_cpu,
            tstarts=tstarts,
            ref_lps=ref_lps,
            ref_nlls=ref_nlls,
            base_nlls=base_nlls,
        ))
        print(
            f"  Prepared s{i_s} ({prov_rec['session_id'][:8]}, {sw_k:11s}) | "
            f"Base->Ref NLL: swap={base_nlls['swap']:.3f}->{ref_nlls['swap']:.3f}, ttt={base_nlls['ttt']:.3f}->{ref_nlls['ttt']:.3f}",
            flush=True,
        )

    pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]
    pair_seeds = [101, 202, 303, 404]
    schedule = build_pair_schedule(cycles=args.cycles)
    n_per_pair = len(schedule)

    modes = [
        "full_reprefill_cow",
        "stale_reuse",
        "cb2_t16_cow",
        "cb5_t16_cow",
        "cb15_cow",
        "patchkv",
        "patchkv_t16",
    ]

    all_reqs_by_mode: Dict[str, List[Dict[str, Any]]] = {m: [] for m in modes}
    pair_summaries_by_mode: Dict[str, List[Dict[str, Any]]] = {m: [] for m in modes}
    natural_primitives: Dict[str, Dict[int, Dict[str, Any]]] = {m: {} for m in modes}

    print(f"\n--- Running PAIR-INTERLEAVED LIVE 32K queues ({len(pairs)} pairs x {n_per_pair} reqs = {len(pairs)*n_per_pair} reqs/method) ---", flush=True)
    for p_idx, (s_a, s_b) in enumerate(pairs):
        pair_sess = [sessions[s_a], sessions[s_b]]
        seed_p = pair_seeds[p_idx]
        rng = np.random.default_rng(seed_p)
        iat_ms = rng.exponential(1000.0 / args.rps, size=n_per_pair)
        arr_ms = np.cumsum(iat_ms)

        # Rotate mode execution order across pairs to eliminate any residual drift bias!
        rot_modes = modes[p_idx % len(modes) :] + modes[: p_idx % len(modes)]
        print(f"\n[Pair {p_idx} (s{s_a}, s{s_b}), seed={seed_p}, order={[m[:6] for m in rot_modes]}]", flush=True)
        for md in rot_modes:
            kv_live = [restore_hybrid_cache_gpu(pair_sess[0]["kv0_cpu"]), restore_hybrid_cache_gpu(pair_sess[1]["kv0_cpu"])]
            snaps: List[Optional[Any]] = [None, None]
            cur_state = ["init", "init"]

            # Short warmup per mode-pair
            _act(pair_sess[0]["init_w"])
            fr.clear_step_ptrs()
            _ = model(input_ids=pair_sess[0]["qry"]["init"][:, :4], past_key_values=kv_live[0], use_cache=False)
            torch.cuda.synchronize()

            torch.cuda.reset_peak_memory_stats()
            cursor_ms = 0.0
            pair_reqs: List[Dict[str, Any]] = []

            for r_i, (loc_idx, kind_e, target_st) in enumerate(schedule):
                S = pair_sess[loc_idx]
                sid = S["sid"]
                ctx_q, mask_q = S["ctx"], S["mask"]
                arr_t = float(arr_ms[r_i])
                start_t = max(arr_t, cursor_ms)
                qwait_ms = start_t - arr_t

                maint_ms = 0.0
                if kind_e in ("swap", "ttt"):
                    dst_w = S["swap_w"] if kind_e == "swap" else S["ttt_w"]
                    tr_k = S["sw_k"] if kind_e == "swap" else S["ttt_k"]
                    _act(dst_w)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    if md == "stale_reuse":
                        pass
                    elif md == "full_reprefill_cow":
                        snaps[loc_idx] = pin_dirty_pages_cow(kv_live[loc_idx], spec, mask_q, T_long, host=False)
                        kv_live[loc_idx] = None
                        torch.cuda.empty_cache()
                        kv_live[loc_idx] = _prefill(model, ctx_q, args.chunk)
                    elif md in ("cb2_t16_cow", "cb5_t16_cow", "cb15_cow"):
                        r_u = 0.02 if md == "cb2_t16_cow" else (0.05 if md == "cb5_t16_cow" else 0.15)
                        t_res = 16 if md in ("cb2_t16_cow", "cb5_t16_cow") else 0
                        snaps[loc_idx] = pin_dirty_pages_cow(kv_live[loc_idx], spec, mask_q, T_long, host=False)
                        prev_c = torch.backends.cuda.cudnn_sdp_enabled()
                        torch.backends.cuda.enable_cudnn_sdp(True)
                        try:
                            kv_live[loc_idx] = cacheblend_selective_recompute(
                                model, ctx_q, kv_live[loc_idx], recompute_ratio=r_u, in_place=True, tail_reserve=t_res
                            )
                        finally:
                            torch.backends.cuda.enable_cudnn_sdp(prev_c)
                    elif md in ("patchkv", "patchkv_t16"):
                        if kind_e == "ttt":
                            fr.clear_step_ptrs()
                            s_dst_l = lean.cache_version_fit_states("rt_r10")
                        else:
                            s_dst_l = S["s_swap"]
                        eng_d, _ = lean.synthesize_batched(delta_map[tr_k], S["s0"], s_dst_l, use_inter=True)
                        snaps[loc_idx] = pin_dirty_pages_cow(kv_live[loc_idx], spec, mask_q, T_long, host=False)
                        if md == "patchkv_t16":
                            kv_live[loc_idx].crop(T_long - 16)
                            nb_c = (T_long - 16) // 16
                            eng_d.apply_to_hybrid_cache(
                                kv_live[loc_idx],
                                BlockActivityMask(16, [b for b in mask_q.active_block_indices if b < nb_c], nb_c),
                                T_long - 16,
                                in_place=True,
                            )
                            fr.clear_step_ptrs()
                            kv_live[loc_idx] = model(
                                input_ids=ctx_q[:, T_long - 16 :],
                                past_key_values=kv_live[loc_idx],
                                use_cache=True,
                                logits_to_keep=1,
                            ).past_key_values
                        else:
                            eng_d.apply_to_hybrid_cache(kv_live[loc_idx], mask_q, T_long, in_place=True)
                    torch.cuda.synchronize()
                    maint_ms = (time.perf_counter() - t0) * 1000.0
                    cur_state[loc_idx] = target_st
                elif kind_e == "rollback":
                    _act(S["init_w"])
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    if snaps[loc_idx] is not None:
                        rollback_dirty_pages_cow(kv_live[loc_idx], spec, snaps[loc_idx])
                        snaps[loc_idx] = None
                    torch.cuda.synchronize()
                    maint_ms = (time.perf_counter() - t0) * 1000.0
                    cur_state[loc_idx] = "init"
                else:
                    st_w = S["init_w"] if cur_state[loc_idx] == "init" else (S["swap_w"] if cur_state[loc_idx] == "swap" else S["ttt_w"])
                    _act(st_w)

                st_now = cur_state[loc_idx]
                q_ids = S["qry"][st_now]
                fr.clear_step_ptrs()
                torch.cuda.synchronize()
                t_q0 = time.perf_counter()
                out_q = model(input_ids=q_ids, past_key_values=kv_live[loc_idx], use_cache=True)
                lp_q = F.log_softmax(out_q.logits[0].float(), dim=-1).cpu()
                nxt = out_q.logits[:, -1:].argmax(dim=-1)
                kv_live[loc_idx] = out_q.past_key_values
                torch.cuda.synchronize()
                q48_ms = (time.perf_counter() - t_q0) * 1000.0
                del out_q

                t_d0 = time.perf_counter()
                for _ in range(7):
                    fr.clear_step_ptrs()
                    od = model(input_ids=nxt, past_key_values=kv_live[loc_idx], use_cache=True)
                    nxt = od.logits[:, -1:].argmax(dim=-1)
                    kv_live[loc_idx] = od.past_key_values
                    del od
                torch.cuda.synchronize()
                dec7_ms = (time.perf_counter() - t_d0) * 1000.0
                kv_live[loc_idx].crop(T_long)

                kl_val, top1_val = kl_t1(S["ref_lps"][st_now], lp_q)
                tgt_nll = _target_nll_from_logp(lp_q, S["qry_cpu"][st_now], S["tstarts"][st_now])
                ref_nll = S["ref_nlls"][st_now]
                base_nll = S["base_nlls"][st_now] if st_now in ("swap", "ttt") else ref_nll
                ttft_ms = qwait_ms + maint_ms + q48_ms
                cursor_ms = start_t + maint_ms + q48_ms + dec7_ms

                direction = "init" if st_now == "init" else (S["sw_k"] if st_now == "swap" else "PrivTTT")
                rec = dict(
                    pair=p_idx,
                    seed=seed_p,
                    req_idx=r_i,
                    sid=sid,
                    kind=kind_e,
                    state=st_now,
                    direction=direction,
                    adapted=(st_now != "init"),
                    qwait_ms=round(qwait_ms, 2),
                    maint_ms=round(maint_ms, 2),
                    q48_ms=round(q48_ms, 2),
                    dec7_ms=round(dec7_ms, 2),
                    ttft_ms=round(ttft_ms, 2),
                    kl=round(float(kl_val), 5),
                    top1=round(float(top1_val), 2),
                    target_nll=round(float(tgt_nll), 4),
                    ref_nll=round(float(ref_nll), 4),
                    base_nll=round(float(base_nll), 4),
                )
                pair_reqs.append(rec)
                all_reqs_by_mode[md].append(rec)

            peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
            del kv_live, snaps
            gc.collect()
            torch.cuda.empty_cache()

            p_ttfts = [r["ttft_ms"] for r in pair_reqs]
            p_ad = [r for r in pair_reqs if r["adapted"]]
            pair_summaries_by_mode[md].append(dict(
                pair=p_idx,
                sids=[s_a, s_b],
                seed=seed_p,
                n_reqs=len(pair_reqs),
                n_adapted=len(p_ad),
                q48_mean_ms=round(float(np.mean([r["q48_ms"] for r in pair_reqs])), 1),
                p50_ms=round(_percentile(p_ttfts, 50), 1),
                p95_ms=round(_percentile(p_ttfts, 95), 1),
                p99_ms=round(_percentile(p_ttfts, 99), 1),
                lt500_all=sum(1 for r in pair_reqs if r["ttft_ms"] <= 500.0),
                j10_all=sum(1 for r in pair_reqs if r["ttft_ms"] <= 500.0 and r["kl"] <= 0.10),
                j20_all=sum(1 for r in pair_reqs if r["ttft_ms"] <= 500.0 and r["kl"] <= 0.20),
                j10_ad=sum(1 for r in p_ad if r["ttft_ms"] <= 500.0 and r["kl"] <= 0.10),
                j20_ad=sum(1 for r in p_ad if r["ttft_ms"] <= 500.0 and r["kl"] <= 0.20),
                peak_gib=round(peak_gib, 2),
            ))

            for s_cur in (s_a, s_b):
                sr = [r for r in pair_reqs if r["sid"] == s_cur]
                sw_c = [r["maint_ms"] for r in sr if r["kind"] == "swap"]
                tt_c = [r["maint_ms"] for r in sr if r["kind"] == "ttt"]
                un_c = [r["maint_ms"] for r in sr if r["kind"] == "rollback"]
                q4_c = [r["q48_ms"] for r in sr]
                d7_c = [r["dec7_ms"] for r in sr]
                sw_kls = [r["kl"] for r in sr if r["state"] == "swap"]
                tt_kls = [r["kl"] for r in sr if r["state"] == "ttt"]
                natural_primitives[md][s_cur] = dict(
                    swap_commit_ms=float(np.mean(sw_c)),
                    ttt_commit_ms=float(np.mean(tt_c)),
                    undo_ms=float(np.mean(un_c)),
                    q48_ms=float(np.mean(q4_c)),
                    dec7_ms=float(np.mean(d7_c)),
                    swap_kl=float(np.mean(sw_kls)),
                    ttt_kl=float(np.mean(tt_kls)),
                )
            ps_l = pair_summaries_by_mode[md][-1]
            print(
                f"  Pair {p_idx} {md:18s}: Q48={ps_l['q48_mean_ms']:5.1f} P50={ps_l['p50_ms']:6.1f} P99={ps_l['p99_ms']:7.1f} | "
                f"J10={ps_l['j10_all']}/60(ad {ps_l['j10_ad']}/36) J20={ps_l['j20_all']}/60(ad {ps_l['j20_ad']}/36)",
                flush=True,
            )

    all_mode_results: Dict[str, Any] = {}
    print("\n=== POOLED 240-REQUEST LIVE NATURAL QUEUE SUMMARY (ZERO SEQUENTIAL CONTENTION BIAS) ===", flush=True)
    for md in modes:
        all_reqs = all_reqs_by_mode[md]
        pair_summaries = pair_summaries_by_mode[md]
        ttfts = [r["ttft_ms"] for r in all_reqs]
        commits = [r for r in all_reqs if r["kind"] in ("swap", "ttt")]
        undos = [r for r in all_reqs if r["kind"] == "rollback"]
        adapted = [r for r in all_reqs if r["adapted"]]

        def _nll_ret_stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
            if not rows:
                return {"n": 0}
            b_m = float(np.mean([r["base_nll"] for r in rows]))
            r_m = float(np.mean([r["ref_nll"] for r in rows]))
            m_m = float(np.mean([r["target_nll"] for r in rows]))
            gain_ref = b_m - r_m
            ret_pct = ((b_m - m_m) / gain_ref * 100.0) if gain_ref > 1e-6 else None
            return dict(
                n=len(rows),
                kl_mean=round(float(np.mean([r["kl"] for r in rows])), 4),
                base_nll=round(b_m, 3),
                ref_nll=round(r_m, 3),
                method_nll=round(m_m, 3),
                nll_delta_vs_ref=round(m_m - r_m, 4),
                nll_gain_retained_pct=round(ret_pct, 1) if ret_pct is not None else None,
            )

        by_dir: Dict[str, Any] = {}
        for d_name in ("Tool_to_SQL", "SQL_to_Tool", "PrivTTT"):
            dr = [r for r in adapted if r["direction"] == d_name]
            d_com = [r for r in commits if r["direction"] == d_name]
            by_dir[d_name] = dict(
                **_nll_ret_stats(dr),
                n_commits=len(d_com),
                kl_median=round(float(np.median([r["kl"] for r in dr])), 4),
                commit_ms=round(float(np.mean([r["maint_ms"] for r in d_com])), 1),
                p50_ms=round(_percentile([r["ttft_ms"] for r in dr], 50), 1),
                p95_ms=round(_percentile([r["ttft_ms"] for r in dr], 95), 1),
                j10=sum(1 for r in dr if r["ttft_ms"] <= 500.0 and r["kl"] <= 0.10),
                j20=sum(1 for r in dr if r["ttft_ms"] <= 500.0 and r["kl"] <= 0.20),
                j25=sum(1 for r in dr if r["ttft_ms"] <= 500.0 and r["kl"] <= 0.25),
            )

        kl_bands = dict(
            le_010=_nll_ret_stats([r for r in adapted if r["ttft_ms"] <= 500.0 and r["kl"] <= 0.10]),
            bt_010_020=_nll_ret_stats([r for r in adapted if r["ttft_ms"] <= 500.0 and 0.10 < r["kl"] <= 0.20]),
            le_020=_nll_ret_stats([r for r in adapted if r["ttft_ms"] <= 500.0 and r["kl"] <= 0.20]),
            gt_020=_nll_ret_stats([r for r in adapted if r["kl"] > 0.20]),
        )

        agg = dict(
            n_total=len(all_reqs),
            n_adapted=len(adapted),
            n_commits=len(commits),
            n_rollbacks=len(undos),
            q48_mean_ms=round(float(np.mean([r["q48_ms"] for r in all_reqs])), 1),
            pooled_p50_ms=round(_percentile(ttfts, 50), 1),
            pooled_p95_ms=round(_percentile(ttfts, 95), 1),
            pooled_p99_ms=round(_percentile(ttfts, 99), 1),
            commit_ms_mean=round(float(np.mean([r["maint_ms"] for r in commits])), 1),
            commit_p50_ms=round(_percentile([r["ttft_ms"] for r in commits], 50), 1),
            undo_ms_mean=round(float(np.mean([r["maint_ms"] for r in undos])), 1),
            undo_kl_max=round(max(r["kl"] for r in undos), 5),
            adapted_summary=_nll_ret_stats(adapted),
            adapted_kl_median=round(float(np.median([r["kl"] for r in adapted])), 4),
            lt500_all=sum(1 for r in all_reqs if r["ttft_ms"] <= 500.0),
            j10_all=sum(1 for r in all_reqs if r["ttft_ms"] <= 500.0 and r["kl"] <= 0.10),
            j20_all=sum(1 for r in all_reqs if r["ttft_ms"] <= 500.0 and r["kl"] <= 0.20),
            j25_all=sum(1 for r in all_reqs if r["ttft_ms"] <= 500.0 and r["kl"] <= 0.25),
            j10_adapted=sum(1 for r in adapted if r["ttft_ms"] <= 500.0 and r["kl"] <= 0.10),
            j20_adapted=sum(1 for r in adapted if r["ttft_ms"] <= 500.0 and r["kl"] <= 0.20),
            j25_adapted=sum(1 for r in adapted if r["ttft_ms"] <= 500.0 and r["kl"] <= 0.25),
            j10_commits=sum(1 for r in commits if r["ttft_ms"] <= 500.0 and r["kl"] <= 0.10),
            j20_commits=sum(1 for r in commits if r["ttft_ms"] <= 500.0 and r["kl"] <= 0.20),
            pair_p50_stats=_mean_sd([p["p50_ms"] for p in pair_summaries], 1),
            pair_p95_stats=_mean_sd([p["p95_ms"] for p in pair_summaries], 1),
            pair_p99_stats=_mean_sd([p["p99_ms"] for p in pair_summaries], 1),
            pair_j10_all_stats=_mean_sd([p["j10_all"] for p in pair_summaries], 2),
            pair_j20_all_stats=_mean_sd([p["j20_all"] for p in pair_summaries], 2),
            peak_gib_max=round(max(p["peak_gib"] for p in pair_summaries), 2),
            by_direction=by_dir,
            kl_band_nll=kl_bands,
            pair_summaries=pair_summaries,
        )
        all_mode_results[md] = agg
        asum = agg["adapted_summary"]
        print(
            f"  {md:18s} | Q48={agg['q48_mean_ms']:5.1f} P50={agg['pooled_p50_ms']:6.1f} P95={agg['pooled_p95_ms']:7.1f} P99={agg['pooled_p99_ms']:7.1f} | "
            f"Com={agg['commit_ms_mean']:6.1f} | KL={asum['kl_mean']:.4f} NLL={asum['method_nll']:.3f}({asum['nll_gain_retained_pct']}% kept) | "
            f"J10={agg['j10_all']}/240(ad {agg['j10_adapted']}/144) J20={agg['j20_all']}/240(ad {agg['j20_adapted']}/144)",
            flush=True,
        )

    # Direct live-vs-sim validation on the EXACT 4 pair seeds (Q=2, cycles=3 => 240 events)
    sim_val_live: Dict[str, Any] = {}
    print("\n--- Direct Live-vs-Sim Calibration Validation on EXACT 240 Live Events (Q=2) ---", flush=True)
    for md in modes:
        sim_ttfts: List[float] = []
        s_j10 = s_j20 = s_j10_ad = s_j20_ad = 0
        for p_idx, (s_a, s_b) in enumerate(pairs):
            sids_p = (s_a, s_b)
            rng = np.random.default_rng(pair_seeds[p_idx])
            arr = np.cumsum(rng.exponential(1000.0 / args.rps, size=n_per_pair))
            cursor = 0.0
            for r_i, (loc_i, k_e, st_e) in enumerate(schedule):
                pr = natural_primitives[md][sids_p[loc_i]]
                start = max(float(arr[r_i]), cursor)
                maint = pr["swap_commit_ms"] if k_e == "swap" else (pr["ttt_commit_ms"] if k_e == "ttt" else (pr["undo_ms"] if k_e == "rollback" else 0.0))
                tt = (start - float(arr[r_i])) + maint + pr["q48_ms"]
                cursor = start + maint + pr["q48_ms"] + pr["dec7_ms"]
                kl_v = 0.0 if st_e == "init" else (pr["swap_kl"] if st_e == "swap" else pr["ttt_kl"])
                sim_ttfts.append(tt)
                if tt <= 500.0 and kl_v <= 0.10:
                    s_j10 += 1
                    if st_e != "init":
                        s_j10_ad += 1
                if tt <= 500.0 and kl_v <= 0.20:
                    s_j20 += 1
                    if st_e != "init":
                        s_j20_ad += 1
        lv = all_mode_results[md]
        sim_val_live[md] = dict(
            live_p50=lv["pooled_p50_ms"], sim_p50=round(_percentile(sim_ttfts, 50), 1),
            live_p99=lv["pooled_p99_ms"], sim_p99=round(_percentile(sim_ttfts, 99), 1),
            live_j10=lv["j10_all"], sim_j10=s_j10,
            live_j20=lv["j20_all"], sim_j20=s_j20,
            live_j10_ad=lv["j10_adapted"], sim_j10_ad=s_j10_ad,
            live_j20_ad=lv["j20_adapted"], sim_j20_ad=s_j20_ad,
        )
        sv = sim_val_live[md]
        print(
            f"  [Val {md:18s}] P50 {sv['live_p50']} vs {sv['sim_p50']} | P99 {sv['live_p99']} vs {sv['sim_p99']} | "
            f"J10 {sv['live_j10']} vs {sv['sim_j10']} | J20 {sv['live_j20']} vs {sv['sim_j20']}",
            flush=True,
        )

    # Transparent 20-seed natural-history Q-sweep (Q in {1, 2, 3, 8, 16})
    q_sweep: Dict[str, Any] = {}
    print("\n--- Natural-History 20-Seed Q-Sweep (exact numerators/denominators across all 8 natural logs) ---", flush=True)
    for q_val in (1, 2, 3, 8, 16):
        per_sess_cyc = (
            [("swap", "swap")] + [("query", "swap")] * q_val + [("rollback", "init")]
            + [("ttt", "ttt")] + [("query", "ttt")] * q_val + [("rollback", "init")]
        )
        pair_ev_template: List[Tuple[int, str, str]] = []
        for _ in range(2):
            for k_e, st_e in per_sess_cyc:
                pair_ev_template.append((0, k_e, st_e))
                pair_ev_template.append((1, k_e, st_e))
        n_ev_pair = len(pair_ev_template)
        n_ad_pair = sum(1 for _, _, st_e in pair_ev_template if st_e != "init")
        n_seeds = 20
        total_events_all = n_seeds * len(pairs) * n_ev_pair
        total_adapted_all = n_seeds * len(pairs) * n_ad_pair

        q_modes: Dict[str, Any] = {}
        for md in modes:
            p50s, p99s = [], []
            ok10_tot = ok20_tot = ok10_ad = ok20_ad = 0
            for seed_i in range(n_seeds):
                for p_idx, (s_a, s_b) in enumerate(pairs):
                    sids_p = (s_a, s_b)
                    rng = np.random.default_rng(5000 + 101 * seed_i + 17 * p_idx + q_val)
                    arr = np.cumsum(rng.exponential(1000.0 / args.rps, size=n_ev_pair))
                    cursor = 0.0
                    tt_list = []
                    for idx_e, (loc_i, k_e, st_e) in enumerate(pair_ev_template):
                        pr = natural_primitives[md][sids_p[loc_i]]
                        start = max(float(arr[idx_e]), cursor)
                        maint = pr["swap_commit_ms"] if k_e == "swap" else (pr["ttt_commit_ms"] if k_e == "ttt" else (pr["undo_ms"] if k_e == "rollback" else 0.0))
                        tt = (start - float(arr[idx_e])) + maint + pr["q48_ms"]
                        cursor = start + maint + pr["q48_ms"] + pr["dec7_ms"]
                        kl_v = 0.0 if st_e == "init" else (pr["swap_kl"] if st_e == "swap" else pr["ttt_kl"])
                        tt_list.append(tt)
                        if tt <= 500.0 and kl_v <= 0.10:
                            ok10_tot += 1
                            if st_e != "init":
                                ok10_ad += 1
                        if tt <= 500.0 and kl_v <= 0.20:
                            ok20_tot += 1
                            if st_e != "init":
                                ok20_ad += 1
                    p50s.append(_percentile(tt_list, 50))
                    p99s.append(_percentile(tt_list, 99))
            q_modes[md] = dict(
                p50_ms=round(float(np.mean(p50s)), 1),
                p99_ms=round(float(np.mean(p99s)), 1),
                p99_sd_ms=round(float(np.std(p99s, ddof=1)), 1),
                j10_all=f"{ok10_tot}/{total_events_all}",
                j10_all_pct=round(100.0 * ok10_tot / total_events_all, 1),
                j20_all=f"{ok20_tot}/{total_events_all}",
                j20_all_pct=round(100.0 * ok20_tot / total_events_all, 1),
                j10_ad=f"{ok10_ad}/{total_adapted_all}",
                j10_ad_pct=round(100.0 * ok10_ad / total_adapted_all, 1),
                j20_ad=f"{ok20_ad}/{total_adapted_all}",
                j20_ad_pct=round(100.0 * ok20_ad / total_adapted_all, 1),
            )
        q_sweep[f"Q={q_val}"] = dict(
            q_per_commit=q_val,
            n_seeds=n_seeds,
            n_pairs=len(pairs),
            events_per_pair=n_ev_pair,
            adapted_per_pair=n_ad_pair,
            total_events=total_events_all,
            total_adapted=total_adapted_all,
            modes=q_modes,
        )
        print(
            f"  [Nat Q={q_val:2d} tot={total_events_all:5d} ad={total_adapted_all:5d}] "
            f"J10(ad): PK={q_modes['patchkv']['j10_ad_pct']:4.1f}% T16={q_modes['patchkv_t16']['j10_ad_pct']:4.1f}% "
            f"CB2T={q_modes['cb2_t16_cow']['j10_ad_pct']:4.1f}% CB5T={q_modes['cb5_t16_cow']['j10_ad_pct']:4.1f}% "
            f"CB15={q_modes['cb15_cow']['j10_ad_pct']:4.1f}% RePre={q_modes['full_reprefill_cow']['j10_ad_pct']:4.1f}% | "
            f"J20(ad): PK={q_modes['patchkv']['j20_ad_pct']:4.1f}% T16={q_modes['patchkv_t16']['j20_ad_pct']:4.1f}% "
            f"CB2T={q_modes['cb2_t16_cow']['j20_ad_pct']:4.1f}% CB5T={q_modes['cb5_t16_cow']['j20_ad_pct']:4.1f}% "
            f"RePre={q_modes['full_reprefill_cow']['j20_ad_pct']:4.1f}% | "
            f"P99: PK={q_modes['patchkv']['p99_ms']} T16={q_modes['patchkv_t16']['p99_ms']} RePre={q_modes['full_reprefill_cow']['p99_ms']}",
            flush=True,
        )

    payload = dict(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        torch=torch.__version__,
        model=args.model_name,
        protocol=dict(
            zero_tiling=True,
            pair_interleaved_rotated=True,
            n_natural_sessions=8,
            pairs=pairs,
            pair_seeds=pair_seeds,
            cycles_per_session=args.cycles,
            requests_per_pair=n_per_pair,
            total_live_requests_per_method=len(pairs) * n_per_pair,
            rps=args.rps,
            chunk_size=args.chunk,
            session_uuids=[s["session_id"] for s in sessions],
        ),
        live_queue=all_mode_results,
        live_vs_sim_validation_q2=sim_val_live,
        natural_primitives={m: {str(k): {kk: round(vv, 5) for kk, vv in d.items()} for k, d in v.items()} for m, v in natural_primitives.items()},
        natural_q_sweep=q_sweep,
        total_elapsed_sec=round(time.perf_counter() - t_all, 1),
    )
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== R10 PAIR-INTERLEAVED NATURAL 32K QUEUE COMPLETE in {payload['total_elapsed_sec']:.1f}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
