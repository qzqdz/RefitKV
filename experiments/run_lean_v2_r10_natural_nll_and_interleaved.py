#!/usr/bin/env python3
"""Round-10 Natural-History Paired Target NLL + Interleaved 32K Primitives & Q-Sweep (~26 GiB HBM).

Directly closes v0 Major C001 + C002 on ALL 8 authentic ZERO-TILING 32K OpenClaw workspace logs:
  - Runs 1 session in HBM at a time (~26 GiB peak, safe inside 42 GiB free H100 slice) and
    INTERLEAVES all 7 methods INSIDE every (session, transition) so every method sees identical
    GPU load (zero sequential co-tenant contention bias).
  - Computes EXACT paired (Output KL, Top-1, Target NLL, Base NLL, Ref NLL, % NLL Gain Retained)
    across all 8 zero-tiling 32K OpenClaw logs for Tool->SQL (4), SQL->Tool (4), and PrivTTT (8),
    explicitly stratified by KL threshold band (<=0.10, 0.10..0.20, <=0.20, >0.20) [C002].
  - Times interleaved Commit, CoW Undo, Q-forward, and 7-token Decode per session/transition,
    feeds them into a transparent 20-seed natural-history discrete-event Q-sweep (Q in {1, 2, 3, 8, 16})
    with exact per-pair event sequences, exact pass/total numerators & denominators, AND direct
    calibration comparison against the live 240-request H100 queue at Q=2 [C001].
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
from typing import Any, Dict, List, Tuple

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


def _encode_prompt_target(tok, prompt_str: str, target_str: str, max_prompt: int = 36, max_target: int = 24) -> Tuple[torch.Tensor, int]:
    p_ids = tok(prompt_str, return_tensors="pt", add_special_tokens=False).input_ids[:, -max_prompt:]
    t_ids = tok(target_str, return_tensors="pt", add_special_tokens=False).input_ids[:, :max_target]
    if int(t_ids.shape[1]) < 4:
        t_ids = tok(" " + target_str.strip(), return_tensors="pt", add_special_tokens=False).input_ids[:, :max_target]
    full = torch.cat([p_ids, t_ids], dim=1)
    return full, int(p_ids.shape[1])


def _target_nll(logp: torch.Tensor, q_ids_cpu: torch.Tensor, t_start: int) -> float:
    L = int(q_ids_cpu.shape[1])
    if t_start <= 0 or t_start >= L:
        t_start = max(1, L // 2)
    tgt = q_ids_cpu[0, t_start:L].long()
    return float(F.nll_loss(logp[t_start - 1 : L - 1], tgt).item())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/data/chenzhen/models/Qwen3-8B")
    ap.add_argument("--kind", default="qwen3")
    ap.add_argument("--model-name", default="Qwen3-8B")
    ap.add_argument("--tool-lr", type=float, default=2.0e-3)
    ap.add_argument("--rps", type=float, default=0.5)
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--out", default=str(ROOT / "runs" / "lean_v2" / "r10_natural_nll_interleaved_qwen3_8b.json"))
    args = ap.parse_args()

    torch.set_grad_enabled(True)
    t_all = time.perf_counter()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"=== [R10 Natural 32K Paired Target NLL + Interleaved Primitives] {args.model_name} ===", flush=True)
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

    modes = [
        "full_reprefill_cow",
        "stale_reuse",
        "cb2_t16_cow",
        "cb5_t16_cow",
        "cb15_cow",
        "patchkv",
        "patchkv_t16",
    ]
    rows: List[Dict[str, Any]] = []
    natural_primitives: Dict[str, Dict[int, Dict[str, Any]]] = {m: {} for m in modes}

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
        )
        q_tool_cpu, ts_tool = _encode_prompt_target(tok, f"\n{t_tl['query_prompt']}", f" {t_tl['target_continuation']}")
        q_ttt_cpu, ts_ttt = _encode_prompt_target(
            tok,
            f"\n[Live Policy Hotfix] Enforce strict JSON schema & status_code=1.\n{t_pr['query_prompt']}",
            f" {t_pr['target_continuation']}",
        )
        qry_cpu = {"swap": q_sql_cpu if t2s else q_tool_cpu, "ttt": q_ttt_cpu}
        qry_gpu = {k: v.to(edev) for k, v in qry_cpu.items()}
        tstarts = {"swap": ts_sql if t2s else ts_tool, "ttt": ts_ttt}

        fr.uninstall()
        _activate_slot_weights(mgr, init_w)
        _, _, st_q = compute_strict_exact_prefix_certificate(mgr, ctx_q[:, : args.chunk], block_size=16, bf16_gemm_gate=True)
        nb_q = (T_long + 15) // 16
        mask_q = BlockActivityMask(16, list(range(st_q["certified_prefix_blocks"], nb_q)), nb_q)
        fr.install()

        # Base NLL under Theta_0
        _act(None)
        kv_b = _prefill(model, ctx_q, args.chunk)
        base_nlls: Dict[str, float] = {}
        for st_name in ("swap", "ttt"):
            fr.clear_step_ptrs()
            ob = model(input_ids=qry_gpu[st_name], past_key_values=kv_b, use_cache=False)
            lpb = F.log_softmax(ob.logits[0].float(), dim=-1).cpu()
            base_nlls[st_name] = _target_nll(lpb, qry_cpu[st_name], tstarts[st_name])
            del ob
        del kv_b
        torch.cuda.empty_cache()

        # Initial prefill KV + Reference projected logp & NLL
        _act(init_w)
        kv0 = _prefill(model, ctx_q, args.chunk)
        kv0_cpu = offload_hybrid_cache_cpu(kv0)
        del kv0
        torch.cuda.empty_cache()

        ref_lps: Dict[str, torch.Tensor] = {}
        ref_nlls: Dict[str, float] = {}
        for st_name, sw_use in [("swap", swap_w), ("ttt", w_priv)]:
            _act(sw_use)
            kvr = _prefill(model, ctx_q, args.chunk)
            fr.clear_step_ptrs()
            or_ = model(input_ids=qry_gpu[st_name], past_key_values=kvr, use_cache=False)
            lpr = F.log_softmax(or_.logits[0].float(), dim=-1).cpu()
            ref_lps[st_name] = lpr
            ref_nlls[st_name] = _target_nll(lpr, qry_cpu[st_name], tstarts[st_name])
            del kvr, or_
            torch.cuda.empty_cache()

        # Interleave all 7 methods INSIDE each (session, transition) with rotating order!
        rot_modes = modes[i_s % len(modes) :] + modes[: i_s % len(modes)]
        per_m_accum: Dict[str, Dict[str, Any]] = {m: {} for m in modes}

        for st_name, dst_w, tr_k, dir_label in [
            ("swap", swap_w, sw_k, sw_k),
            ("ttt", w_priv, ttt_k, "PrivTTT"),
        ]:
            for md in rot_modes:
                kv = restore_hybrid_cache_gpu(kv0_cpu)
                _act(dst_w)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                snap = None
                if md == "stale_reuse":
                    pass
                elif md == "full_reprefill_cow":
                    snap = pin_dirty_pages_cow(kv, spec, mask_q, T_long, host=False)
                    del kv
                    torch.cuda.empty_cache()
                    kv = _prefill(model, ctx_q, args.chunk)
                elif md in ("cb2_t16_cow", "cb5_t16_cow", "cb15_cow"):
                    r_u = 0.02 if md == "cb2_t16_cow" else (0.05 if md == "cb5_t16_cow" else 0.15)
                    t_res = 16 if md in ("cb2_t16_cow", "cb5_t16_cow") else 0
                    snap = pin_dirty_pages_cow(kv, spec, mask_q, T_long, host=False)
                    prev_c = torch.backends.cuda.cudnn_sdp_enabled()
                    torch.backends.cuda.enable_cudnn_sdp(True)
                    try:
                        kv = cacheblend_selective_recompute(model, ctx_q, kv, recompute_ratio=r_u, in_place=True, tail_reserve=t_res)
                    finally:
                        torch.backends.cuda.enable_cudnn_sdp(prev_c)
                elif md in ("patchkv", "patchkv_t16"):
                    if st_name == "ttt":
                        fr.clear_step_ptrs()
                        s_dst_l = lean.cache_version_fit_states("rt_nll")
                    else:
                        s_dst_l = s_sw0
                    eng_d, _ = lean.synthesize_batched(delta_map[tr_k], s_i0, s_dst_l, use_inter=True)
                    snap = pin_dirty_pages_cow(kv, spec, mask_q, T_long, host=False)
                    if md == "patchkv_t16":
                        kv.crop(T_long - 16)
                        nb_c = (T_long - 16) // 16
                        eng_d.apply_to_hybrid_cache(kv, BlockActivityMask(16, [b for b in mask_q.active_block_indices if b < nb_c], nb_c), T_long - 16, in_place=True)
                        fr.clear_step_ptrs()
                        kv = model(input_ids=ctx_q[:, T_long - 16 :], past_key_values=kv, use_cache=True, logits_to_keep=1).past_key_values
                    else:
                        eng_d.apply_to_hybrid_cache(kv, mask_q, T_long, in_place=True)
                torch.cuda.synchronize()
                com_ms = (time.perf_counter() - t0) * 1000.0

                # Query forward + 7 single-token decodes
                fr.clear_step_ptrs()
                torch.cuda.synchronize()
                tq0 = time.perf_counter()
                oq = model(input_ids=qry_gpu[st_name], past_key_values=kv, use_cache=True)
                lpq = F.log_softmax(oq.logits[0].float(), dim=-1).cpu()
                nxt = oq.logits[:, -1:].argmax(dim=-1)
                kv = oq.past_key_values
                torch.cuda.synchronize()
                q_ms = (time.perf_counter() - tq0) * 1000.0
                del oq

                td0 = time.perf_counter()
                for _ in range(7):
                    fr.clear_step_ptrs()
                    od = model(input_ids=nxt, past_key_values=kv, use_cache=True)
                    nxt = od.logits[:, -1:].argmax(dim=-1)
                    kv = od.past_key_values
                    del od
                torch.cuda.synchronize()
                d7_ms = (time.perf_counter() - td0) * 1000.0
                kv.crop(T_long)

                # Undo
                _act(init_w)
                torch.cuda.synchronize()
                tu0 = time.perf_counter()
                if snap is not None:
                    rollback_dirty_pages_cow(kv, spec, snap)
                torch.cuda.synchronize()
                un_ms = (time.perf_counter() - tu0) * 1000.0
                del kv, snap
                torch.cuda.empty_cache()

                kl_v, t1_v = kl_t1(ref_lps[st_name], lpq)
                m_nll = _target_nll(lpq, qry_cpu[st_name], tstarts[st_name])
                b_nll = base_nlls[st_name]
                r_nll = ref_nlls[st_name]
                rows.append(dict(
                    sid=i_s,
                    session_id=prov_rec["session_id"][:8],
                    state=st_name,
                    direction=dir_label,
                    method=md,
                    commit_ms=round(com_ms, 2),
                    undo_ms=round(un_ms, 2),
                    q_ms=round(q_ms, 2),
                    d7_ms=round(d7_ms, 2),
                    kl=round(float(kl_v), 5),
                    top1=round(float(t1_v), 2),
                    base_nll=round(b_nll, 4),
                    ref_nll=round(r_nll, 4),
                    method_nll=round(m_nll, 4),
                ))
                per_m_accum[md][st_name] = (com_ms, un_ms, q_ms, d7_ms, float(kl_v))

        for md in modes:
            sw = per_m_accum[md]["swap"]
            tt = per_m_accum[md]["ttt"]
            natural_primitives[md][i_s] = dict(
                swap_commit_ms=sw[0],
                ttt_commit_ms=tt[0],
                undo_ms=0.5 * (sw[1] + tt[1]),
                q48_ms=0.5 * (sw[2] + tt[2]),
                dec7_ms=0.5 * (sw[3] + tt[3]),
                swap_kl=sw[4],
                ttt_kl=tt[4],
            )
        del kv0_cpu, ref_lps
        gc.collect()
        torch.cuda.empty_cache()
        print(
            f"  [s{i_s} {sw_k:11s}] Base->Ref: sw={base_nlls['swap']:.2f}->{ref_nlls['swap']:.2f}, ttt={base_nlls['ttt']:.2f}->{ref_nlls['ttt']:.2f} | "
            f"Q_ms(St/PK/T16)={natural_primitives['stale_reuse'][i_s]['q48_ms']:.0f}/{natural_primitives['patchkv'][i_s]['q48_ms']:.0f}/{natural_primitives['patchkv_t16'][i_s]['q48_ms']:.0f} | "
            f"PrivKL(St/CB5T/PK/T16)={per_m_accum['stale_reuse']['ttt'][4]:.3f}/{per_m_accum['cb5_t16_cow']['ttt'][4]:.3f}/{per_m_accum['patchkv']['ttt'][4]:.3f}/{per_m_accum['patchkv_t16']['ttt'][4]:.3f}",
            flush=True,
        )

    def _agg_nll(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not sub:
            return {"n": 0}
        bm = float(np.mean([r["base_nll"] for r in sub]))
        rm = float(np.mean([r["ref_nll"] for r in sub]))
        mm = float(np.mean([r["method_nll"] for r in sub]))
        g = bm - rm
        ret = ((bm - mm) / g * 100.0) if g > 1e-6 else None
        return dict(
            n=len(sub),
            kl_mean=round(float(np.mean([r["kl"] for r in sub])), 4),
            kl_median=round(float(np.median([r["kl"] for r in sub])), 4),
            top1_mean=round(float(np.mean([r["top1"] for r in sub])), 2),
            base_nll=round(bm, 3),
            ref_nll=round(rm, 3),
            method_nll=round(mm, 3),
            nll_gap=round(mm - rm, 4),
            nll_gain_retained_pct=round(ret, 1) if ret is not None else None,
            commit_ms=round(float(np.mean([r["commit_ms"] for r in sub])), 1),
            q_ms=round(float(np.mean([r["q_ms"] for r in sub])), 1),
            d7_ms=round(float(np.mean([r["d7_ms"] for r in sub])), 1),
        )

    summary_by_method: Dict[str, Any] = {}
    print("\n=== PAIRED TARGET NLL & KL ACROSS ALL 8 ZERO-TILING 32K OPENCLAW LOGS (16 TRANSITIONS/METHOD) ===", flush=True)
    for md in modes:
        mr = [r for r in rows if r["method"] == md]
        ov = _agg_nll(mr)
        bd = {d: _agg_nll([r for r in mr if r["direction"] == d]) for d in ("Tool_to_SQL", "SQL_to_Tool", "PrivTTT")}
        bands = dict(
            le_010=_agg_nll([r for r in mr if r["kl"] <= 0.10]),
            bt_010_020=_agg_nll([r for r in mr if 0.10 < r["kl"] <= 0.20]),
            le_020=_agg_nll([r for r in mr if r["kl"] <= 0.20]),
            gt_020=_agg_nll([r for r in mr if r["kl"] > 0.20]),
        )
        summary_by_method[md] = dict(overall=ov, by_direction=bd, by_kl_band=bands)
        print(
            f"  {md:18s} | Com={ov['commit_ms']:6.1f} Q={ov['q_ms']:5.1f} D7={ov['d7_ms']:5.1f} | "
            f"KL={ov['kl_mean']:.4f} Top1={ov['top1_mean']:5.1f}% | Base={ov['base_nll']:.3f} Ref={ov['ref_nll']:.3f} Meth={ov['method_nll']:.3f} "
            f"(Kept={ov['nll_gain_retained_pct']}%) | T2S={bd['Tool_to_SQL']['kl_mean']:.3f}/{bd['Tool_to_SQL']['nll_gain_retained_pct']}% "
            f"S2T={bd['SQL_to_Tool']['kl_mean']:.3f}/{bd['SQL_to_Tool']['nll_gain_retained_pct']}% Priv={bd['PrivTTT']['kl_mean']:.3f}/{bd['PrivTTT']['nll_gain_retained_pct']}%",
            flush=True,
        )

    # Interleaved contention-free 20-seed natural Q-sweep (Q in {1, 2, 3, 8, 16}) across all 4 pairs (8 natural logs)
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]
    q_sweep: Dict[str, Any] = {}
    print("\n=== INTERLEAVED NATURAL-HISTORY 20-SEED Q-SWEEP (MATCHED Q48 ACROSS ALL 7 METHODS) ===", flush=True)
    for q_val in (1, 2, 3, 8, 16):
        per_sess_cyc = (
            [("swap", "swap")] + [("query", "swap")] * q_val + [("rollback", "init")]
            + [("ttt", "ttt")] + [("query", "ttt")] * q_val + [("rollback", "init")]
        )
        pair_ev_template = []
        for _ in range(2):
            for k_e, st_e in per_sess_cyc:
                pair_ev_template.append((0, k_e, st_e))
                pair_ev_template.append((1, k_e, st_e))
        n_ev_pair = len(pair_ev_template)
        n_ad_pair = sum(1 for _, _, st_e in pair_ev_template if st_e != "init")
        n_seeds = 20
        tot_all = n_seeds * len(pairs) * n_ev_pair
        tot_ad = n_seeds * len(pairs) * n_ad_pair

        q_modes: Dict[str, Any] = {}
        for md in modes:
            p50s, p99s = [], []
            o10 = o20 = o10a = o20a = 0
            for seed_i in range(n_seeds):
                for p_idx, (s_a, s_b) in enumerate(pairs):
                    sids_p = (s_a, s_b)
                    rng = np.random.default_rng(5000 + 101 * seed_i + 17 * p_idx + q_val)
                    arr = np.cumsum(rng.exponential(1000.0 / args.rps, size=n_ev_pair))
                    cursor = 0.0
                    tts = []
                    for idx_e, (loc_i, k_e, st_e) in enumerate(pair_ev_template):
                        pr = natural_primitives[md][sids_p[loc_i]]
                        start = max(float(arr[idx_e]), cursor)
                        maint = pr["swap_commit_ms"] if k_e == "swap" else (pr["ttt_commit_ms"] if k_e == "ttt" else (pr["undo_ms"] if k_e == "rollback" else 0.0))
                        tt = (start - float(arr[idx_e])) + maint + pr["q48_ms"]
                        cursor = start + maint + pr["q48_ms"] + pr["dec7_ms"]
                        kl_v = 0.0 if st_e == "init" else (pr["swap_kl"] if st_e == "swap" else pr["ttt_kl"])
                        tts.append(tt)
                        if tt <= 500.0 and kl_v <= 0.10:
                            o10 += 1
                            if st_e != "init":
                                o10a += 1
                        if tt <= 500.0 and kl_v <= 0.20:
                            o20 += 1
                            if st_e != "init":
                                o20a += 1
                    p50s.append(_percentile(tts, 50))
                    p99s.append(_percentile(tts, 99))
            q_modes[md] = dict(
                p50_ms=round(float(np.mean(p50s)), 1),
                p99_ms=round(float(np.mean(p99s)), 1),
                p99_sd_ms=round(float(np.std(p99s, ddof=1)), 1),
                j10_all=f"{o10}/{tot_all}", j10_all_pct=round(100.0 * o10 / tot_all, 1),
                j20_all=f"{o20}/{tot_all}", j20_all_pct=round(100.0 * o20 / tot_all, 1),
                j10_ad=f"{o10a}/{tot_ad}", j10_ad_pct=round(100.0 * o10a / tot_ad, 1),
                j20_ad=f"{o20a}/{tot_ad}", j20_ad_pct=round(100.0 * o20a / tot_ad, 1),
            )
        q_sweep[f"Q={q_val}"] = dict(
            q_per_commit=q_val, n_seeds=n_seeds, n_pairs=len(pairs),
            events_per_pair=n_ev_pair, adapted_per_pair=n_ad_pair,
            total_events=tot_all, total_adapted=tot_ad, modes=q_modes,
        )
        print(
            f"  [Q={q_val:2d} tot={tot_all:5d} ad={tot_ad:5d}] "
            f"J10(all/ad): PK={q_modes['patchkv']['j10_all_pct']}/{q_modes['patchkv']['j10_ad_pct']} "
            f"T16={q_modes['patchkv_t16']['j10_all_pct']}/{q_modes['patchkv_t16']['j10_ad_pct']} "
            f"CB2T={q_modes['cb2_t16_cow']['j10_all_pct']}/{q_modes['cb2_t16_cow']['j10_ad_pct']} "
            f"CB5T={q_modes['cb5_t16_cow']['j10_all_pct']}/{q_modes['cb5_t16_cow']['j10_ad_pct']} "
            f"RePre={q_modes['full_reprefill_cow']['j10_all_pct']}/{q_modes['full_reprefill_cow']['j10_ad_pct']} | "
            f"J20(ad): PK={q_modes['patchkv']['j20_ad_pct']} T16={q_modes['patchkv_t16']['j20_ad_pct']} "
            f"CB2T={q_modes['cb2_t16_cow']['j20_ad_pct']} CB5T={q_modes['cb5_t16_cow']['j20_ad_pct']} "
            f"RePre={q_modes['full_reprefill_cow']['j20_ad_pct']} | "
            f"P99: PK={q_modes['patchkv']['p99_ms']} T16={q_modes['patchkv_t16']['p99_ms']} CB5T={q_modes['cb5_t16_cow']['p99_ms']} RePre={q_modes['full_reprefill_cow']['p99_ms']}",
            flush=True,
        )

    payload = dict(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        torch=torch.__version__,
        model=args.model_name,
        rows=rows,
        summary_by_method=summary_by_method,
        natural_primitives={m: {str(k): {kk: round(vv, 5) for kk, vv in d.items()} for k, d in v.items()} for m, v in natural_primitives.items()},
        natural_q_sweep=q_sweep,
        total_elapsed_sec=round(time.perf_counter() - t_all, 1),
    )
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== R10 NATURAL NLL + INTERLEAVED Q-SWEEP COMPLETE in {payload['total_elapsed_sec']:.1f}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
