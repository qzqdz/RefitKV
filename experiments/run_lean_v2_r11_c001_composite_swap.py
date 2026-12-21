#!/usr/bin/env python3
"""Round-11 Verification for v1 C001 (Confirmed TTT -> Specialist Swap Composite Witness)
and C009 (Per-Group Basis Rank Fraction & Active-Gate Saturation) on Qwen3-8B.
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
    _merge_slots,
    _prefill,
    _slot_weights,
)
from run_lean_v2_r10_natural_nll_and_interleaved import _encode_prompt_target, _target_nll


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/data/chenzhen/models/Qwen3-8B")
    ap.add_argument("--kind", default="qwen3")
    ap.add_argument("--model-name", default="Qwen3-8B")
    ap.add_argument("--tool-lr", type=float, default=2.0e-3)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--seq-len", type=int, default=16384)
    ap.add_argument("--n-sessions", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "runs" / "lean_v2" / "r11_c001_composite_swap_qwen3_8b.json"))
    args = ap.parse_args()

    torch.set_grad_enabled(True)
    t_all = time.perf_counter()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"=== [R11 C001 Composite TTT->Swap + C009 Basis Ranks] {args.model_name} ===", flush=True)
    model, tok, spec = load_model(args.kind, args.model_path)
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
    tool_ids, tool_mask, _ = _encode_all_masked_ttt_pairs(tok, "", t_pairs, max_tokens=1024, header_weight=0.0)
    s_pairs = [
        (
            f"[Active SQLite Schema]\n{t['table_info']}\n[User Request] {t['instruction']}\n"
            f"Output ONLY one valid SQLite SELECT query ending with `;`.\n{no_think}SQL:",
            f" {t['gold_sql'].strip()}\n",
        )
        for t in sql_tasks[20:36]
    ]
    sql_ids, sql_mask, _ = _encode_all_masked_ttt_pairs(tok, "", s_pairs, max_tokens=1024, header_weight=0.0)
    priv_pairs = [
        (
            f"{s['traj_text'][-600:]}\n[Live Policy Hotfix] Enforce strict JSON schema & status_code=1.\n{s['query_prompt']}",
            f" {s['target_continuation']}\n",
        )
        for s in tool_sessions[28:36]
    ]
    priv_ids, priv_mask, _ = _encode_all_masked_ttt_pairs(tok, "", priv_pairs, max_tokens=1024, header_weight=0.0)

    mgr = FrontierEvoKVManager(model, spec, lora_rank=8, lora_alpha=16.0, cap_rank=64, shield_enabled=True)
    mgr.calibrate_subspaces_and_wrap([anc], gsm_cal, disj_cal)
    for w in mgr.wrapped_modules.values():
        w.deadzone_tol = 0.15

    # --- C009: Measure exact per-group basis rank V_{l,p} vs d_in ---
    group_stats: Dict[str, Dict[str, List[float]]] = {}
    for (li, grp_tag), vc in mgr.v_cores.items():
        if vc is None:
            continue
        d_in, v_rank = int(vc.shape[0]), int(vc.shape[1])
        rec = group_stats.setdefault(str(grp_tag), {"ranks": [], "d_in": [], "frac": []})
        rec["ranks"].append(v_rank)
        rec["d_in"].append(d_in)
        rec["frac"].append(v_rank / max(1, d_in))
    basis_rank_summary = {}
    for g, rec in group_stats.items():
        basis_rank_summary[g] = dict(
            d_in=int(rec["d_in"][0]),
            rank_min=int(min(rec["ranks"])),
            rank_mean=round(float(np.mean(rec["ranks"])), 1),
            rank_max=int(max(rec["ranks"])),
            frac_mean_pct=round(float(np.mean(rec["frac"])) * 100.0, 2),
            frac_max_pct=round(float(np.max(rec["frac"])) * 100.0, 2),
        )
    print("C009 basis_rank_summary:", json.dumps(basis_rank_summary), flush=True)

    _ckpt_on(model, spec)
    hk = model.register_forward_pre_hook(_make_ckpt_hook(model, spec))
    mgr.run_online_lora_ttt_and_build_patch(
        "slot_tool", tool_ids, ttt_loss_mask=tool_mask, steps=20, lr=args.tool_lr,
        use_wiener_cov=True, use_interlayer_coupling=False, inter_rank=0, seed=2027,
    )
    w_tool = _slot_weights(mgr, "slot_tool")
    for w in mgr.wrapped_modules.values():
        w.excise_capsule("slot_tool")
    gc.collect(); torch.cuda.empty_cache()

    mgr.run_online_lora_ttt_and_build_patch(
        "slot_sql", sql_ids, ttt_loss_mask=sql_mask, steps=10, lr=5.0e-4,
        use_wiener_cov=True, use_interlayer_coupling=False, inter_rank=0, seed=2047,
    )
    w_sql = _slot_weights(mgr, "slot_sql")
    for w in mgr.wrapped_modules.values():
        w.excise_capsule("slot_sql")
    gc.collect(); torch.cuda.empty_cache()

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

    # Exact composite states: U+D (Tool+PrivTTT) and V+D (SQL+PrivTTT)
    w_tool_d = _merge_slots([w_tool, w_priv])
    w_sql_d = _merge_slots([w_sql, w_priv])
    all_keys = sorted(w_tool.keys())
    delta_t2s = _delta_between_slots(w_tool, w_sql, all_keys)  # V - U (D cancels identically!)
    delta_s2t = _delta_between_slots(w_sql, w_tool, all_keys)  # U - V (D cancels identically!)

    # Verify algebraically that (w_sql_d - w_tool_d) == (w_sql - w_tool)
    # Note: _slot_weights / _delta_between_slots return (B, A) with shapes ([d_out, r], [r, d_in])
    max_delta_cancel_err = 0.0
    for k in all_keys:
        b1, a1 = w_tool_d[k]
        b2, a2 = w_sql_d[k]
        dw_comp = b2.float() @ a2.float() - b1.float() @ a1.float()
        db, da = delta_t2s[k]
        dw_swap = db.float() @ da.float()
        err = float((dw_comp - dw_swap).abs().max().item())
        if err > max_delta_cancel_err:
            max_delta_cancel_err = err
    print(f"C001 exact delta cancellation max_err: {max_delta_cancel_err:.2e}", flush=True)

    fr = FastGroupFusedGateRunner(mgr)
    fr.install()

    def _act(sw):
        _activate_slot_weights(mgr, sw)
        fr.refresh_active_slots()
        fr.clear_step_ptrs()

    T_long = int(args.seq_len)
    probe_ids = mgr.active_anchor_snippets[0][:, :128].contiguous().to(edev)
    lean = LeanBatchedPatchSynthesizer(mgr, fit_ids=probe_ids, max_rope_len=T_long + 512, inter_rank=8)
    for _attr in ("psi_unprojected", "psi_wiener", "m_read_mats", "m_read"):
        _d = getattr(mgr, _attr, None)
        if isinstance(_d, dict):
            _d.clear()
    gc.collect()
    torch.cuda.empty_cache()

    # Pre-cache load-time standalone specialist witness states S_fit(Theta_0 + V)
    _act(w_tool)
    fr.clear_step_ptrs()
    s_standalone_tool = lean.cache_version_fit_states("standalone_tool")
    _act(w_sql)
    fr.clear_step_ptrs()
    s_standalone_sql = lean.cache_version_fit_states("standalone_sql")

    # Compute source composite witness states S_fit(Theta_0 + U + D)
    _act(w_tool_d)
    fr.clear_step_ptrs()
    s_comp_tool_d = lean.cache_version_fit_states("comp_tool_d")
    _act(w_sql_d)
    fr.clear_step_ptrs()
    s_comp_sql_d = lean.cache_version_fit_states("comp_sql_d")

    # Measure exact witness discrepancy between standalone S_fit(Theta_0 + V) vs true composite S_fit(Theta_0 + D + V)
    def _iter_t(x):
        if isinstance(x, torch.Tensor):
            return [x]
        if isinstance(x, dict):
            return [x[k] for k in sorted(x.keys())]
        return list(x)

    def _rel_frob(sa, sb):
        pairs_t = list(zip(_iter_t(sa), _iter_t(sb)))
        num = sum(float((a.float() - b.float()).pow(2).sum().item()) for a, b in pairs_t)
        den = sum(float(b.float().pow(2).sum().item()) for _, b in pairs_t)
        return float((num ** 0.5) / max(1e-12, den ** 0.5))

    def _max_abs(sa, sb):
        return max(float((a.float() - b.float()).abs().max().item()) for a, b in zip(_iter_t(sa), _iter_t(sb)))

    # Run a fresh direct forward under Theta_0 + D + V to verify 0.0000 witness consistency
    _act(w_sql_d)
    fr.clear_step_ptrs()
    torch.cuda.synchronize()
    tw0 = time.perf_counter()
    s_comp_sql_d_miss = lean.cache_version_fit_states("comp_sql_d_miss")
    torch.cuda.synchronize()
    miss_fwd_sql_ms = (time.perf_counter() - tw0) * 1000.0

    _act(w_tool_d)
    fr.clear_step_ptrs()
    torch.cuda.synchronize()
    tw1 = time.perf_counter()
    s_comp_tool_d_miss = lean.cache_version_fit_states("comp_tool_d_miss")
    torch.cuda.synchronize()
    miss_fwd_tool_ms = (time.perf_counter() - tw1) * 1000.0

    witness_diag = dict(
        max_delta_cancel_err=max_delta_cancel_err,
        standalone_vs_composite_rel_frob_sql=round(_rel_frob(s_standalone_sql, s_comp_sql_d), 5),
        standalone_vs_composite_rel_frob_tool=round(_rel_frob(s_standalone_tool, s_comp_tool_d), 5),
        miss_path_vs_direct_max_diff_sql=_max_abs(s_comp_sql_d_miss, s_comp_sql_d),
        miss_path_vs_direct_max_diff_tool=_max_abs(s_comp_tool_d_miss, s_comp_tool_d),
        miss_witness_fwd_ms_mean=round(0.5 * (miss_fwd_sql_ms + miss_fwd_tool_ms), 2),
    )
    print("C001 witness_diag:", json.dumps(witness_diag), flush=True)

    del s_comp_sql_d_miss, s_comp_tool_d_miss, w_tool, w_sql, w_priv, tool_ids, tool_mask, sql_ids, sql_mask, priv_ids, priv_mask
    mgr.active_anchor_snippets.clear()
    gc.collect()
    torch.cuda.empty_cache()

    # Evaluate on first N authentic zero-tiling OpenClaw logs:
    # Start in Theta_0 + U + D -> swap U->V while retaining D -> Theta_0 + D + V
    rows: List[Dict[str, Any]] = []
    for i_s in range(args.n_sessions):
        t2s = (i_s % 2 == 0)
        dir_name = "Tool+D->SQL+D" if t2s else "SQL+D->Tool+D"
        t_sq = sql_tasks[i_s]
        t_tl = tool_sessions[12 + i_s]

        if t2s:
            src_w, dst_w, d_map = w_tool_d, w_sql_d, delta_t2s
            s_src, s_dst_true, s_dst_bug = s_comp_tool_d, s_comp_sql_d, s_standalone_sql
            tail_txt = f"\n[Active SQLite Schema]\n{t_sq['table_info']}\n"
            q_cpu, t_start = _encode_prompt_target(
                tok, f"\n[User Request] {t_sq['instruction']}\nOutput ONLY one valid SQLite SELECT query ending with `;`.\n{no_think}SQL:",
                f" {t_sq['gold_sql'].strip()}",
            )
        else:
            src_w, dst_w, d_map = w_sql_d, w_tool_d, delta_s2t
            s_src, s_dst_true, s_dst_bug = s_comp_sql_d, s_comp_tool_d, s_standalone_tool
            tail_txt = f"\n{t_tl['traj_text'][-700:]}\n"
            q_cpu, t_start = _encode_prompt_target(tok, f"\n{t_tl['query_prompt']}", f" {t_tl['target_continuation']}")

        tail_ids = tok(tail_txt, return_tensors="pt", add_special_tokens=False).input_ids[:, :512]
        mid_len = T_long - int(anc.shape[1]) - int(tail_ids.shape[1])
        mid_ids, _ = _build_natural_non_tiled_mid(tok, nat_sessions, nat_spillover, i_s, mid_len)
        ctx_q = torch.cat([anc, mid_ids, tail_ids], dim=1)[:, :T_long].to(edev)
        q_gpu = q_cpu.to(edev)

        # Prefix certificate on ctx_q
        fr.uninstall()
        _activate_slot_weights(mgr, src_w)
        _, _, st_q = compute_strict_exact_prefix_certificate(mgr, ctx_q[:, : args.chunk], block_size=16, bf16_gemm_gate=True)
        n_b = (T_long + 15) // 16
        mask_q = BlockActivityMask(16, list(range(st_q["certified_prefix_blocks"], n_b)), n_b)
        fr.install()

        # Prefill source state Theta_0 + U + D
        _act(src_w)
        fr.clear_step_ptrs()
        with torch.no_grad():
            kv_src = _prefill(model, ctx_q, args.chunk)
        kv_src_cpu = offload_hybrid_cache_cpu(kv_src)
        del kv_src
        torch.cuda.empty_cache()

        # Reference full re-prefill under target composite weights Theta_0 + D + V
        _act(dst_w)
        fr.clear_step_ptrs()
        with torch.no_grad():
            kv_ref = _prefill(model, ctx_q, args.chunk)
            o_ref = model(input_ids=q_gpu, past_key_values=kv_ref, use_cache=False)
        lp_ref = F.log_softmax(o_ref.logits[0].float(), dim=-1).cpu()
        ref_nll = _target_nll(lp_ref, q_cpu, t_start)
        del o_ref, kv_ref
        torch.cuda.empty_cache()

        for variant in ("stale_reuse", "naive_standalone_witness", "composite_miss_patchkv", "composite_hit_patchkv", "composite_miss_patchkv_t16"):
            kv = restore_hybrid_cache_gpu(kv_src_cpu)
            _act(dst_w)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            snap = None
            if variant == "stale_reuse":
                pass
            elif variant == "naive_standalone_witness":
                eng_b, _ = lean.synthesize_batched(d_map, s_src, s_dst_bug, use_inter=True)
                snap = pin_dirty_pages_cow(kv, spec, mask_q, T_long, host=False)
                eng_b.apply_to_hybrid_cache(kv, mask_q, T_long, in_place=True)
            elif variant == "composite_miss_patchkv":
                fr.clear_step_ptrs()
                s_dst_live = lean.cache_version_fit_states(f"miss_{i_s}")
                eng_c, _ = lean.synthesize_batched(d_map, s_src, s_dst_live, use_inter=True)
                snap = pin_dirty_pages_cow(kv, spec, mask_q, T_long, host=False)
                eng_c.apply_to_hybrid_cache(kv, mask_q, T_long, in_place=True)
            elif variant == "composite_hit_patchkv":
                eng_h, _ = lean.synthesize_batched(d_map, s_src, s_dst_true, use_inter=True)
                snap = pin_dirty_pages_cow(kv, spec, mask_q, T_long, host=False)
                eng_h.apply_to_hybrid_cache(kv, mask_q, T_long, in_place=True)
            elif variant == "composite_miss_patchkv_t16":
                fr.clear_step_ptrs()
                s_dst_live = lean.cache_version_fit_states(f"miss_t16_{i_s}")
                eng_t, _ = lean.synthesize_batched(d_map, s_src, s_dst_live, use_inter=True)
                snap = pin_dirty_pages_cow(kv, spec, mask_q, T_long, host=False)
                kv.crop(T_long - 16)
                nb_c = (T_long - 16) // 16
                eng_t.apply_to_hybrid_cache(kv, BlockActivityMask(16, [b for b in mask_q.active_block_indices if b < nb_c], nb_c), T_long - 16, in_place=True)
                fr.clear_step_ptrs()
                kv = model(input_ids=ctx_q[:, T_long - 16 :], past_key_values=kv, use_cache=True, logits_to_keep=1).past_key_values
            torch.cuda.synchronize()
            com_ms = (time.perf_counter() - t0) * 1000.0

            fr.clear_step_ptrs()
            oq = model(input_ids=q_gpu, past_key_values=kv, use_cache=True)
            lpq = F.log_softmax(oq.logits[0].float(), dim=-1).cpu()
            del oq
            kl_v, t1_v = kl_t1(lp_ref, lpq)
            m_nll = _target_nll(lpq, q_cpu, t_start)
            del kv, snap
            torch.cuda.empty_cache()

            rows.append(dict(
                sid=i_s, direction=dir_name, variant=variant,
                commit_ms=round(com_ms, 2), kl=round(float(kl_v), 5),
                top1=round(float(t1_v), 2), ref_nll=round(ref_nll, 4), method_nll=round(m_nll, 4),
            ))
        del kv_src_cpu
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  [s{i_s} {dir_name}] done", flush=True)

    summary = {}
    for v in ("stale_reuse", "naive_standalone_witness", "composite_miss_patchkv", "composite_hit_patchkv", "composite_miss_patchkv_t16"):
        vr = [r for r in rows if r["variant"] == v]
        summary[v] = dict(
            n=len(vr),
            commit_ms_mean=round(float(np.mean([r["commit_ms"] for r in vr])), 2),
            kl_mean=round(float(np.mean([r["kl"] for r in vr])), 5),
            top1_mean=round(float(np.mean([r["top1"] for r in vr])), 2),
            method_nll_mean=round(float(np.mean([r["method_nll"] for r in vr])), 4),
            ref_nll_mean=round(float(np.mean([r["ref_nll"] for r in vr])), 4),
        )
    print("\n=== C001 COMPOSITE SWAP SUMMARY ===", flush=True)
    for k, v in summary.items():
        print(f"  {k:28s}: {json.dumps(v)}", flush=True)

    payload = dict(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        model=args.model_name,
        gpu=torch.cuda.get_device_name(0),
        c009_basis_rank_summary=basis_rank_summary,
        c001_witness_diag=witness_diag,
        c001_summary=summary,
        rows=rows,
        elapsed_sec=round(time.perf_counter() - t_all, 1),
    )
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_path} in {payload['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
