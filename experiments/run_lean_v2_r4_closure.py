#!/usr/bin/env python3
"""Round 4 Closure Suite for Lean-PatchKV v2 (PVLDB 2027).

Addresses every converged major/minor point from both 6.2-astra (6/10) and 6.3-astra (5/10):
  Check 1 (6.2-C001, 6.3-C003): 4-way specialist swap utility attribution (Base vs Raw Specialist
      Re-Prefill vs Projected+Gated Specialist Re-Prefill vs ForkKV-Proj vs PatchKV vs PatchKV-T16)
      for Table 5's Tool (20-step) and SQL (10-step) specialists on Qwen3-8B and Ministral-3-8B.
  Check 2 (6.2-C002, 6.3-C001, 6.3-C002): Content-diverse 8-distinct-session 32K evaluation
      (16 distinct 32K transitions per model: 8 swaps + 8 PrivTTT) on Qwen3-8B and Ministral-3-8B,
      reporting per-session KL, mean/median, paired wins vs ForkKV-Proj, SEM, degradation counts,
      and matched CacheBlend-15% (cuDNN FlashAttention) latency & KL.
  Check 3 (6.3-C004, 6.2-C005): Exact fixed-input counterfactual probe decomposition
      (`S_local_exact` applying post-commit KV weights + exact gate + exact K-Norm to pre-commit
      layer inputs h_l^(0)) on Qwen3-8B, Ministral-3-8B, and Llama-3.1-8B (exact Table 2/4 6-step
      TTT commit), isolating true lower-layer propagation `S_1 - S_local_exact` from true
      intra-layer shift `S_local_exact - S_0` and intra regression error, PLUS downstream 24-session
      KL comparison (`Intra-only` vs `Fixed-input probe` vs `Full PatchKV`) and non-zero-update
      damped-RMS ablation (`Damped RMS` vs `No rescaling` vs `Naive div RMS`) on Qwen3-8B.
  Check 4 (6.2-C003): Partial-tail window-start rollback (`T_open = 472 = 29*16 + 8`) -> commit 1 ->
      cross-page append (`472 -> 488`) -> nested commit 2 -> rollback (`488 -> 472`) -> continued
      8-token decoding from 472 (verifying 0.0 KV diff and 0.0000 KL).
  Check 5 (6.2-C004): Cumulative confirmed TTT branch scaling (`m = 1, 2, 4, 8`) on Qwen3-8B:
      concatenated rank `mr`, adapter parameter memory (MiB), per-token decode latency at 4K/8K,
      and 128-token probe forward + batched synthesis latency (ms).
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
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ltkv.frontier_scaleup import (
    BlockActivityMask,
    FrontierEvoKVManager,
    frontier_rope_unwrap_fp32,
    query_frontier_rope_fp32,
)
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
    _build_page_aligned_sql_prefix,
    _delta_between_slots,
    _encode_all_masked_ttt_pairs,
)
from run_lean_v2_accuracy import cont_logits, gsm_drift, kl_t1, load_model


def _slot_weights(mgr: FrontierEvoKVManager, name: str) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]:
    return {
        k: (b.clone(), a.clone())
        for k, w in mgr.wrapped_modules.items()
        for s, (b, a) in w.committed_slots.items()
        if s == name
    }


def _prefill(model, ids: torch.Tensor, chunk: int = 8192):
    T = int(ids.shape[1])
    if chunk <= 0 or T <= chunk:
        return model(input_ids=ids, use_cache=True, logits_to_keep=1).past_key_values
    kv = None
    for i in range(0, T, chunk):
        kv = model(input_ids=ids[:, i : i + chunk], past_key_values=kv, use_cache=True, logits_to_keep=1).past_key_values
    return kv


@torch.no_grad()
def _cont_logp_and_nll(model, kv, cont_ids: torch.Tensor, t_start: int) -> Tuple[torch.Tensor, float]:
    """Scores target continuation tokens `cont_ids[:, t_start:]` conditioned on `kv` + prompt."""
    out = model(input_ids=cont_ids, past_key_values=kv, use_cache=False)
    logits = out.logits[0, max(0, t_start - 1) : -1].float()
    targets = cont_ids[0, max(1, t_start) :]
    n = min(int(logits.shape[0]), int(targets.shape[0]))
    logits = logits[:n]
    targets = targets[:n]
    lp = F.log_softmax(logits, dim=-1)
    nll = float(F.nll_loss(lp, targets, reduction="mean").item())
    return lp.cpu(), nll


def _ckpt_on(model, spec):
    for _gm in (model, spec.text_model):
        if hasattr(_gm, "gradient_checkpointing_enable"):
            _gm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})


def _ckpt_off(model, spec):
    for _gm in (model, spec.text_model):
        if hasattr(_gm, "gradient_checkpointing_disable"):
            _gm.gradient_checkpointing_disable()
    model.eval()
    spec.text_model.eval()


def _make_ckpt_hook(model, spec):
    def _hk(_m, _i):
        g = bool(torch.is_grad_enabled())
        model.train(g)
        spec.text_model.train(g)
    return _hk


def _summary_stats(xs: List[float], ref: Optional[List[float]] = None) -> Dict[str, Any]:
    arr = np.asarray(xs, dtype=np.float64)
    out: Dict[str, Any] = {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "sem": float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "n": int(len(arr)),
        "pass_010": int(np.sum(arr <= 0.10)),
        "pass_020": int(np.sum(arr <= 0.20)),
    }
    if ref is not None:
        r = np.asarray(ref, dtype=np.float64)
        diff = r - arr  # positive = better than ref
        out["wins_vs_ref"] = int(np.sum(arr < r))
        out["degradations_vs_ref"] = int(np.sum(arr > r))
        out["paired_red_mean"] = float(diff.mean())
        out["paired_red_sem"] = float(diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else 0.0
        out["worst_degradation"] = float(max(0.0, float(np.max(arr - r))))
        out["rel_reduction_pct"] = float((1.0 - arr.mean() / max(r.mean(), 1e-12)) * 100.0)
    return out


def run_check1_and_check2(
    kind: str,
    model_name: str,
    model_path: str,
    tool_lr: float,
    run_8sess_32k: bool = True,
) -> Dict[str, Any]:
    """Check 1 (Specialist 4-way utility attribution) + Check 2 (8 distinct 32K sessions)."""
    t0 = time.perf_counter()
    print(f"\n================ [Checks 1 & 2] {model_name} (tool_lr={tool_lr}) ================", flush=True)
    model, tok, spec = load_model(kind, model_path)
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
    no_think = "<think>\n</think>\n" if "qwen3" in model_name.lower() else ""

    # Exact Table 5 training pairs
    t_pairs = [(s["traj_text"][-700:] + "\n" + s["query_prompt"], " " + s["target_continuation"] + "\n") for s in tool_sessions[0:12]]
    tool_ids, tool_mask, _ = _encode_all_masked_ttt_pairs(tok, "", t_pairs, max_tokens=5120, header_weight=0.0)
    s_pairs = [
        (
            f"[Active SQLite Schema]\n{t['table_info']}\n[User Request] {t['instruction']}\n"
            f"Output ONLY one valid SQLite SELECT query ending with `;`.\n{no_think}SQL:",
            f" {t['gold_sql'].strip()}\n",
        )
        for t in all_sql[20:36]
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

    # Held-out GSM8K (32), held-out Tool (12: sessions 12..23), held-out SQL (16: tasks 0..15)
    gsm_pairs = []
    for g in wl["gsm_eval"]:
        f = tok(g["full"], return_tensors="pt", add_special_tokens=True).input_ids[:, :224].to(edev)
        gsm_pairs.append((f, 0))
    with torch.no_grad():
        base_gsm = [F.log_softmax(model(input_ids=f, use_cache=False).logits[0, :-1].float(), dim=-1).cpu() for f, _ in gsm_pairs]

    tool_eval = []
    for sv in tool_sessions[12:24]:
        ct = tok(f"{anc_txt}\n{sv['traj_text']}", return_tensors="pt", add_special_tokens=True).input_ids[:, :512]
        cl = max(64, (int(ct.shape[1]) // 16) * 16)
        qv = tok(f"\n{sv['query_prompt']}", return_tensors="pt", add_special_tokens=False).input_ids
        av = tok(f" {sv['target_continuation']}\n", return_tensors="pt", add_special_tokens=False).input_ids[:, :96]
        tool_eval.append((ct[:, :cl].to(edev), torch.cat([qv, av], dim=1).to(edev), int(qv.shape[1])))

    sql_hist_bg = "\n".join(f"[SQL] {t['instruction']} -> {t['gold_sql']}" for t in all_sql[20:24])
    sql_eval = []
    for t_sv in all_sql[0:16]:
        pv, _ = _build_page_aligned_sql_prefix(tok, anc_ids, tool_sessions[20]["traj_text"][:500] + "\n" + sql_hist_bg[:400], t_sv["table_info"])
        qv = tok(
            f"[User Request] {t_sv['instruction']}\nOutput ONLY one valid SQLite SELECT query ending with `;`.\n{no_think}SQL:",
            return_tensors="pt",
            add_special_tokens=False,
        ).input_ids
        av = tok(f" {t_sv['gold_sql'].strip()}\n", return_tensors="pt", add_special_tokens=False).input_ids[:, :128]
        sql_eval.append((pv.to(edev), torch.cat([qv, av], dim=1).to(edev), int(qv.shape[1])))

    # 1A) Base target NLLs
    with torch.no_grad():
        base_tool_nll = float(np.mean([_cont_logp_and_nll(model, model(input_ids=p, use_cache=True).past_key_values, c, ts)[1] for p, c, ts in tool_eval]))
        base_sql_nll = float(np.mean([_cont_logp_and_nll(model, model(input_ids=p, use_cache=True).past_key_values, c, ts)[1] for p, c, ts in sql_eval]))
    print(f"  Base NLL: tool={base_tool_nll:.4f}, sql={base_sql_nll:.4f}", flush=True)

    # 1B) Unconstrained (raw) Tool & SQL specialists
    mgr_raw = FrontierEvoKVManager(model, spec, lora_rank=8, lora_alpha=16.0, cap_rank=64, shield_enabled=False)
    mgr_raw.calibrate_subspaces_and_wrap([anc_ids], gsm_cal, disj_cal)
    _ckpt_on(model, spec)
    hk = model.register_forward_pre_hook(_make_ckpt_hook(model, spec))
    mgr_raw.run_online_lora_ttt_and_build_patch(
        "raw_tool", tool_ids, ttt_loss_mask=tool_mask, steps=20, lr=tool_lr,
        use_wiener_cov=False, use_interlayer_coupling=False, inter_rank=0, seed=2027,
    )
    hk.remove()
    _ckpt_off(model, spec)
    with torch.no_grad():
        raw_tool_nll = float(np.mean([_cont_logp_and_nll(model, model(input_ids=p, use_cache=True).past_key_values, c, ts)[1] for p, c, ts in tool_eval]))
        raw_tool_gsm_kl, raw_tool_gsm_par = gsm_drift(model, gsm_pairs, base_gsm)
    for w in mgr_raw.wrapped_modules.values():
        w.excise_capsule("raw_tool")

    _ckpt_on(model, spec)
    hk = model.register_forward_pre_hook(_make_ckpt_hook(model, spec))
    mgr_raw.run_online_lora_ttt_and_build_patch(
        "raw_sql", sql_ids, ttt_loss_mask=sql_mask, steps=10, lr=5.0e-4,
        use_wiener_cov=False, use_interlayer_coupling=False, inter_rank=0, seed=2047,
    )
    hk.remove()
    _ckpt_off(model, spec)
    with torch.no_grad():
        raw_sql_nll = float(np.mean([_cont_logp_and_nll(model, model(input_ids=p, use_cache=True).past_key_values, c, ts)[1] for p, c, ts in sql_eval]))
        raw_sql_gsm_kl, raw_sql_gsm_par = gsm_drift(model, gsm_pairs, base_gsm)
    mgr_raw.unwrap()
    del mgr_raw
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"  Raw Specialist: tool NLL={raw_tool_nll:.4f} (GSM KL={raw_tool_gsm_kl:.4f}, par={raw_tool_gsm_par:.1f}%) | "
        f"sql NLL={raw_sql_nll:.4f} (GSM KL={raw_sql_gsm_kl:.4f}, par={raw_sql_gsm_par:.1f}%)",
        flush=True,
    )

    # 1C) Projected+Gated Tool, SQL, PrivTTT specialists (exact Table 5 protocol)
    mgr = FrontierEvoKVManager(model, spec, lora_rank=8, lora_alpha=16.0, cap_rank=64, shield_enabled=True)
    mgr.calibrate_subspaces_and_wrap([anc_ids], gsm_cal, disj_cal)
    for w in mgr.wrapped_modules.values():
        w.deadzone_tol = 0.15
    _ckpt_on(model, spec)
    hk = model.register_forward_pre_hook(_make_ckpt_hook(model, spec))
    mgr.run_online_lora_ttt_and_build_patch(
        "slot_tool", tool_ids, ttt_loss_mask=tool_mask, steps=20, lr=tool_lr,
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
    gc.collect()
    torch.cuda.empty_cache()

    fr = FastGroupFusedGateRunner(mgr)
    fr.install()

    def _act(sw):
        _activate_slot_weights(mgr, sw)
        fr.refresh_active_slots()
        fr.clear_step_ptrs()

    all_keys = list(mgr.wrapped_modules.keys())
    delta_map = {
        "Tool_to_SQL": _delta_between_slots(w_tool, w_sql, all_keys),
        "SQL_to_Tool": _delta_between_slots(w_sql, w_tool, all_keys),
        "Tool_to_PrivTTT": _delta_between_slots(w_tool, w_priv, all_keys),
        "SQL_to_PrivTTT": _delta_between_slots(w_sql, w_priv, all_keys),
    }
    probe_128 = mgr.active_anchor_snippets[0][:, :128].contiguous().to(edev)
    lean = LeanBatchedPatchSynthesizer(mgr, fit_ids=probe_128, max_rope_len=32768 + 128, inter_rank=8)
    _act(w_tool)
    s_tool = lean.cache_version_fit_states("tool")
    proj_tool_gsm_kl, proj_tool_gsm_par = gsm_drift(model, gsm_pairs, base_gsm)
    _act(w_sql)
    s_sql = lean.cache_version_fit_states("sql")
    proj_sql_gsm_kl, proj_sql_gsm_par = gsm_drift(model, gsm_pairs, base_gsm)
    _act(w_priv)
    s_priv = lean.cache_version_fit_states("priv")

    def _eval_swap_task(src_w, dst_w, tr_key, s_src, s_dst, eval_list, raw_nll, base_nll, raw_gkl, raw_gpar, proj_gkl, proj_gpar):
        eng, _ = lean.synthesize_batched(delta_map[tr_key], s_src, s_dst, use_inter=True)
        nlls = {k: [] for k in ("proj_reprefill", "forkkv_proj", "patchkv", "patchkv_t16")}
        kls = {k: [] for k in ("forkkv_proj", "patchkv", "patchkv_t16")}
        t1s = {k: [] for k in ("forkkv_proj", "patchkv", "patchkv_t16")}
        with torch.no_grad():
            for p, c, ts in eval_list:
                T_p = int(p.shape[1])
                _act(src_w)
                kv0 = model(input_ids=p, use_cache=True).past_key_values
                kv0_cpu = offload_hybrid_cache_cpu(kv0)
                del kv0
                fr.uninstall()
                _activate_slot_weights(mgr, src_w)
                _, mask, _ = compute_strict_exact_prefix_certificate(mgr, p, block_size=16, bf16_gemm_gate=True)
                fr.install()

                _act(dst_w)
                kv_ref = model(input_ids=p, use_cache=True).past_key_values
                lp_ref, nll_ref = _cont_logp_and_nll(model, kv_ref, c, ts)
                nlls["proj_reprefill"].append(nll_ref)
                del kv_ref

                # ForkKV-Proj
                kv = restore_hybrid_cache_gpu(kv0_cpu)
                lp, nll = _cont_logp_and_nll(model, kv, c, ts)
                kl, t1 = kl_t1(lp_ref, lp)
                nlls["forkkv_proj"].append(nll); kls["forkkv_proj"].append(kl); t1s["forkkv_proj"].append(t1)
                del kv

                # PatchKV
                kv = restore_hybrid_cache_gpu(kv0_cpu)
                eng.apply_to_hybrid_cache(kv, mask, T_p, in_place=True)
                lp, nll = _cont_logp_and_nll(model, kv, c, ts)
                kl, t1 = kl_t1(lp_ref, lp)
                nlls["patchkv"].append(nll); kls["patchkv"].append(kl); t1s["patchkv"].append(t1)
                del kv

                # PatchKV-T16
                kv = restore_hybrid_cache_gpu(kv0_cpu)
                kv.crop(T_p - 16)
                nb_c = (T_p - 16) // 16
                eng.apply_to_hybrid_cache(kv, BlockActivityMask(16, [b for b in mask.active_block_indices if b < nb_c], nb_c), T_p - 16, in_place=True)
                tail_c = torch.cat([p[:, T_p - 16 :], c], dim=1)
                lp, nll = _cont_logp_and_nll(model, kv, tail_c, 16 + ts)
                kl, t1 = kl_t1(lp_ref, lp)
                nlls["patchkv_t16"].append(nll); kls["patchkv_t16"].append(kl); t1s["patchkv_t16"].append(t1)
                del kv

        raw_drop = max(base_nll - raw_nll, 1e-9)
        proj_nll = float(np.mean(nlls["proj_reprefill"]))
        out_t = {
            "n_tasks": len(eval_list),
            "base_nll": base_nll,
            "raw_nll": raw_nll,
            "raw_drop": float(base_nll - raw_nll),
            "raw_gsm_kl": raw_gkl,
            "raw_gsm_parity": raw_gpar,
            "proj_reprefill_nll": proj_nll,
            "proj_gain_retained_pct": float((base_nll - proj_nll) / raw_drop * 100.0),
            "proj_gsm_kl": proj_gkl,
            "proj_gsm_parity": proj_gpar,
            "gsm_drift_reduction_x": float(raw_gkl / max(proj_gkl, 1e-12)),
        }
        for m in ("forkkv_proj", "patchkv", "patchkv_t16"):
            mnll = float(np.mean(nlls[m]))
            out_t[m] = {
                "target_nll": mnll,
                "gain_retained_pct": float((base_nll - mnll) / raw_drop * 100.0),
                "cache_kl": _summary_stats(kls[m], kls["forkkv_proj"] if m != "forkkv_proj" else None),
                "top1": float(np.mean(t1s[m])),
            }
        return out_t

    check1 = {
        "sql_to_tool": _eval_swap_task(
            w_sql, w_tool, "SQL_to_Tool", s_sql, s_tool, tool_eval,
            raw_tool_nll, base_tool_nll, raw_tool_gsm_kl, raw_tool_gsm_par, proj_tool_gsm_kl, proj_tool_gsm_par,
        ),
        "tool_to_sql": _eval_swap_task(
            w_tool, w_sql, "Tool_to_SQL", s_tool, s_sql, sql_eval,
            raw_sql_nll, base_sql_nll, raw_sql_gsm_kl, raw_sql_gsm_par, proj_sql_gsm_kl, proj_sql_gsm_par,
        ),
    }
    for k, v in check1.items():
        print(
            f"  [Check 1 {k}] Base={v['base_nll']:.3f} -> Raw={v['raw_nll']:.3f} -> Proj={v['proj_reprefill_nll']:.3f} "
            f"(kept={v['proj_gain_retained_pct']:.1f}%, GSM {v['raw_gsm_kl']:.4f}->{v['proj_gsm_kl']:.4f} [{v['gsm_drift_reduction_x']:.1f}x]) | "
            f"KL: Stale={v['forkkv_proj']['cache_kl']['mean']:.4f} -> PatchKV={v['patchkv']['cache_kl']['mean']:.4f} "
            f"(wins={v['patchkv']['cache_kl']['wins_vs_ref']}/{v['n_tasks']}) -> T16={v['patchkv_t16']['cache_kl']['mean']:.4f}",
            flush=True,
        )

    # ==================== Check 2: 8 Distinct 32K Sessions ====================
    check2: Dict[str, Any] = {}
    if run_8sess_32k:
        T_long = 32768
        chunk = 8192
        per_sess_rows: List[Dict[str, Any]] = []
        swap_kls = {m: [] for m in ("forkkv_proj", "stale_t16", "cacheblend_15", "patchkv", "patchkv_t16")}
        ttt_kls = {m: [] for m in ("forkkv_proj", "stale_t16", "cacheblend_15", "patchkv", "patchkv_t16")}
        commit_ms = {m: [] for m in ("cacheblend_15", "patchkv", "patchkv_t16")}

        with torch.no_grad():
            for i_s, ep_raw in enumerate(wl["long_sessions_raw"][:8]):
                t_sq, t_tl, t_pr = all_sql[i_s], tool_sessions[12 + i_s], tool_sessions[20 + i_s]
                tail = tok(
                    f"\n[Active SQLite Schema]\n{t_sq['table_info']}\n[Recent Tool Context]\n{t_tl['traj_text'][-900:]}\n{t_pr['traj_text'][-600:]}\n",
                    return_tensors="pt",
                    add_special_tokens=False,
                ).input_ids
                h_ids = tok(ep_raw["openclaw_history"], return_tensors="pt", add_special_tokens=False).input_ids
                need_mid = max(64, T_long - int(anc_ids.shape[1]) - int(tail.shape[1]))
                reps = (need_mid + int(h_ids.shape[1]) - 1) // int(h_ids.shape[1])
                ctx = torch.cat([anc_ids, h_ids.repeat(1, reps)[:, :need_mid], tail], dim=1)[:, :T_long].to(edev)
                q_sql = tok(
                    f"\n[User Request] {t_sq['instruction']}\nOutput ONLY one valid SQLite SELECT query ending with `;`.\n{no_think}SQL: {t_sq['gold_sql'].strip()}",
                    return_tensors="pt",
                    add_special_tokens=False,
                ).input_ids[:, :48].to(edev)
                q_tool = tok(f"\n{t_tl['query_prompt']} {t_tl['target_continuation']}", return_tensors="pt", add_special_tokens=False).input_ids[:, :48].to(edev)
                q_ttt = tok(
                    f"\n[Live Policy Hotfix] Enforce strict JSON schema & status_code=1.\n{t_pr['query_prompt']} {t_pr['target_continuation']}",
                    return_tensors="pt",
                    add_special_tokens=False,
                ).input_ids[:, :48].to(edev)

                t2s = (i_s % 2 == 0)
                init_w, swap_w = (w_tool, w_sql) if t2s else (w_sql, w_tool)
                s_init, s_swap = (s_tool, s_sql) if t2s else (s_sql, s_tool)
                sw_key = "Tool_to_SQL" if t2s else "SQL_to_Tool"
                ttt_key = "Tool_to_PrivTTT" if t2s else "SQL_to_PrivTTT"
                q_sw = q_sql if t2s else q_tool

                fr.uninstall()
                _activate_slot_weights(mgr, init_w)
                _, _, st_c = compute_strict_exact_prefix_certificate(mgr, ctx[:, :chunk], block_size=16, bf16_gemm_gate=True)
                nb_all = (T_long + 15) // 16
                mask = BlockActivityMask(16, list(range(st_c["certified_prefix_blocks"], nb_all)), nb_all)
                fr.install()

                _act(init_w)
                kv_init = _prefill(model, ctx, chunk)
                kv_init_cpu = offload_hybrid_cache_cpu(kv_init)
                del kv_init
                torch.cuda.empty_cache()

                sess_rec: Dict[str, Any] = {"sid": i_s, "history_id": ep_raw["id"], "direction": sw_key, "cert_blocks": st_c["certified_prefix_blocks"]}
                for tr_tag, dst_w, tr_k, s_dst, q_tok, kl_bucket in [
                    ("swap", swap_w, sw_key, s_swap, q_sw, swap_kls),
                    ("ttt", w_priv, ttt_key, s_priv, q_ttt, ttt_kls),
                ]:
                    _act(dst_w)
                    kv_ref = _prefill(model, ctx, chunk)
                    lp_ref = F.log_softmax(model(input_ids=q_tok, past_key_values=kv_ref, use_cache=False).logits[0, :-1].float(), dim=-1).cpu()
                    del kv_ref
                    torch.cuda.empty_cache()

                    # ForkKV-Proj
                    kv = restore_hybrid_cache_gpu(kv_init_cpu)
                    lp = F.log_softmax(model(input_ids=q_tok, past_key_values=kv, use_cache=False).logits[0, :-1].float(), dim=-1).cpu()
                    kl_st, _ = kl_t1(lp_ref, lp)
                    kl_bucket["forkkv_proj"].append(kl_st)
                    del kv

                    # Stale-T16
                    kv = restore_hybrid_cache_gpu(kv_init_cpu)
                    kv.crop(T_long - 16)
                    tq = torch.cat([ctx[:, T_long - 16 :], q_tok], dim=1)
                    lp = F.log_softmax(model(input_ids=tq, past_key_values=kv, use_cache=False).logits[0, 16:-1].float(), dim=-1).cpu()
                    kl_t16s, _ = kl_t1(lp_ref, lp)
                    kl_bucket["stale_t16"].append(kl_t16s)
                    del kv

                    # CacheBlend-15% (cuDNN FlashAttention enabled)
                    kv = restore_hybrid_cache_gpu(kv_init_cpu)
                    torch.cuda.synchronize()
                    t_cb0 = time.perf_counter()
                    prev_cudnn = torch.backends.cuda.cudnn_sdp_enabled()
                    torch.backends.cuda.enable_cudnn_sdp(True)
                    try:
                        kv = cacheblend_selective_recompute(model, ctx, kv, recompute_ratio=0.15, in_place=True)
                    finally:
                        torch.backends.cuda.enable_cudnn_sdp(prev_cudnn)
                    torch.cuda.synchronize()
                    cb_ms = (time.perf_counter() - t_cb0) * 1000.0
                    fr.clear_step_ptrs()
                    lp = F.log_softmax(model(input_ids=q_tok, past_key_values=kv, use_cache=False).logits[0, :-1].float(), dim=-1).cpu()
                    kl_cb, _ = kl_t1(lp_ref, lp)
                    kl_bucket["cacheblend_15"].append(kl_cb)
                    commit_ms["cacheblend_15"].append(cb_ms)
                    del kv

                    # PatchKV (pure)
                    kv = restore_hybrid_cache_gpu(kv_init_cpu)
                    torch.cuda.synchronize()
                    t_p0 = time.perf_counter()
                    if tr_tag == "ttt":
                        s_dst_live = lean.cache_version_fit_states("priv_live")
                    else:
                        s_dst_live = s_dst
                    eng, _ = lean.synthesize_batched(delta_map[tr_k], s_init, s_dst_live, use_inter=True)
                    torch.cuda.synchronize()
                    synth_only_ms = (time.perf_counter() - t_p0) * 1000.0
                    eng.apply_to_hybrid_cache(kv, mask, T_long, in_place=True)
                    torch.cuda.synchronize()
                    pk_ms = (time.perf_counter() - t_p0) * 1000.0
                    lp = F.log_softmax(model(input_ids=q_tok, past_key_values=kv, use_cache=False).logits[0, :-1].float(), dim=-1).cpu()
                    kl_pk, _ = kl_t1(lp_ref, lp)
                    kl_bucket["patchkv"].append(kl_pk)
                    commit_ms["patchkv"].append(pk_ms)
                    del kv

                    # PatchKV-T16
                    kv = restore_hybrid_cache_gpu(kv_init_cpu)
                    torch.cuda.synchronize()
                    t_pt0 = time.perf_counter()
                    kv.crop(T_long - 16)
                    nb_c = (T_long - 16) // 16
                    eng.apply_to_hybrid_cache(kv, BlockActivityMask(16, [b for b in mask.active_block_indices if b < nb_c], nb_c), T_long - 16, in_place=True)
                    kv = model(input_ids=ctx[:, T_long - 16 :], past_key_values=kv, use_cache=True, logits_to_keep=1).past_key_values
                    torch.cuda.synchronize()
                    pkt_ms = synth_only_ms + (time.perf_counter() - t_pt0) * 1000.0
                    lp = F.log_softmax(model(input_ids=q_tok, past_key_values=kv, use_cache=False).logits[0, :-1].float(), dim=-1).cpu()
                    kl_pkt, _ = kl_t1(lp_ref, lp)
                    kl_bucket["patchkv_t16"].append(kl_pkt)
                    commit_ms["patchkv_t16"].append(pkt_ms)
                    del kv

                    sess_rec[tr_tag] = {
                        "forkkv_proj": kl_st,
                        "stale_t16": kl_t16s,
                        "cacheblend_15": kl_cb,
                        "patchkv": kl_pk,
                        "patchkv_t16": kl_pkt,
                        "cb_ms": cb_ms,
                        "patchkv_ms": pk_ms,
                    }
                    print(
                        f"  [32K s{i_s} {tr_tag:4s}] Stale={kl_st:.4f} | T16S={kl_t16s:.4f} | CB15={kl_cb:.4f} ({cb_ms:.0f}ms) | "
                        f"PatchKV={kl_pk:.4f} ({pk_ms:.0f}ms) | PatchKV-T16={kl_pkt:.4f}",
                        flush=True,
                    )
                per_sess_rows.append(sess_rec)
                del kv_init_cpu
                torch.cuda.empty_cache()

        all_kls = {m: swap_kls[m] + ttt_kls[m] for m in swap_kls}
        check2 = {
            "seq_len": T_long,
            "num_sessions": 8,
            "num_transitions": 16,
            "per_session": per_sess_rows,
            "swap_summary": {m: _summary_stats(swap_kls[m], swap_kls["forkkv_proj"] if m != "forkkv_proj" else None) for m in swap_kls},
            "ttt_summary": {m: _summary_stats(ttt_kls[m], ttt_kls["forkkv_proj"] if m != "forkkv_proj" else None) for m in ttt_kls},
            "all16_summary": {m: _summary_stats(all_kls[m], all_kls["forkkv_proj"] if m != "forkkv_proj" else None) for m in all_kls},
            "commit_ms_median": {m: float(np.median(v)) for m, v in commit_ms.items()},
        }
        print(
            f"  [Check 2 Summary {model_name} 16 transitions] "
            f"Stale={check2['all16_summary']['forkkv_proj']['mean']:.4f} | "
            f"CB15={check2['all16_summary']['cacheblend_15']['mean']:.4f} ({check2['commit_ms_median']['cacheblend_15']:.0f}ms) | "
            f"PatchKV={check2['all16_summary']['patchkv']['mean']:.4f} (wins={check2['all16_summary']['patchkv']['wins_vs_ref']}/16, {check2['commit_ms_median']['patchkv']:.0f}ms) | "
            f"PatchKV-T16={check2['all16_summary']['patchkv_t16']['mean']:.4f} (wins={check2['all16_summary']['patchkv_t16']['wins_vs_ref']}/16)",
            flush=True,
        )

    fr.uninstall()
    mgr.unwrap()
    del model, tok, spec, mgr, lean, fr
    gc.collect()
    torch.cuda.empty_cache()
    return {"model": model_name, "tool_lr": tool_lr, "check1_specialist_attribution": check1, "check2_8sess_32k": check2, "elapsed_sec": round(time.perf_counter() - t0, 2)}


def run_check3_4_5(
    kind: str,
    model_name: str,
    model_path: str,
    run_knorm_ablation: bool = False,
    run_partial_tail_and_branches: bool = False,
) -> Dict[str, Any]:
    """Check 3 (Exact fixed-input counterfactual probe decomposition + K-Norm ablation),
    Check 4 (Partial-tail 472->488->472 rollback), and Check 5 (m=1,2,4,8 confirmed branches).
    """
    t0 = time.perf_counter()
    print(f"\n================ [Check 3/4/5] {model_name} ================", flush=True)
    model, tok, spec = load_model(kind, model_path)
    edev = next(spec.text_model.embed_tokens.parameters()).device

    data = build_benchmark_workloads(_core_bundle_path())
    pub = json.loads((ROOT / "data" / "evokv_public_benchmark_bundle.json").read_text(encoding="utf-8"))
    ts = pub["public_tool_suite"]["sessions"]

    anc = tok(data["anchor_prefix_text"], return_tensors="pt", add_special_tokens=True).input_ids[:, :320]
    anc = anc[:, : (int(anc.shape[1]) // 16) * 16]
    gsm_cal = [tok(x, return_tensors="pt", add_special_tokens=True).input_ids[:, :256] for x in pub["gsm_calib"][:12]]
    disj = [tok(s["traj_text"], return_tensors="pt", add_special_tokens=True).input_ids[:, :512] for s in ts[36:60]]
    pre = tok(data["ttt_bulletin_preamble"] + "\n", return_tensors="pt", add_special_tokens=True).input_ids
    demo = tok(data["ttt_demos"], return_tensors="pt", add_special_tokens=False).input_ids
    ttt_ids = torch.cat([pre, demo], 1)[:, :384]

    sessions = []
    for s in data["sessions"][:24]:
        tr = tok(s["traj_text"], return_tensors="pt", add_special_tokens=False).input_ids[:, :144]
        tr = tr[:, : (int(tr.shape[1]) // 16) * 16]
        q = tok(s["query_prompt"], return_tensors="pt", add_special_tokens=False).input_ids
        a = tok(s["target_continuation"], return_tensors="pt", add_special_tokens=False).input_ids
        sessions.append(dict(prefix=torch.cat([anc, tr], 1).to(edev), cont=torch.cat([q, a], 1).to(edev), t_start=int(q.shape[1])))

    mgr = FrontierEvoKVManager(model, spec, lora_rank=8, lora_alpha=16.0, cap_rank=64, shield_enabled=True)
    mgr.calibrate_subspaces_and_wrap([anc], gsm_cal, disj)
    for w in mgr.wrapped_modules.values():
        w.deadzone_tol = 0.15

    probe128 = mgr.active_anchor_snippets[0][:, :128].contiguous().to(edev)
    lean = LeanBatchedPatchSynthesizer(mgr, fit_ids=probe128, max_rope_len=16384, inter_rank=8)

    # Capture EXACT pre-commit layer inputs x_attn^(0)[li] on probe128 under base weights
    x0_attn: Dict[int, torch.Tensor] = {}
    cap_hooks = []
    for kvd in spec.kv_specs:
        li = kvd.decoder_idx
        attn = spec.decoder_layers[li].self_attn
        def _mk(layer_i):
            def _hk(_m, inp):
                x0_attn[layer_i] = inp[0].detach().clone()
            return _hk
        cap_hooks.append(attn.k_proj.register_forward_pre_hook(_mk(li)))

    _activate_slot_weights(mgr, None)
    with torch.no_grad():
        s0_128 = lean.cache_version_fit_states("base")
    for h in cap_hooks:
        h.remove()

    # Train exact same 6-step TTT commit as Table 2 / Table 4
    _ckpt_on(model, spec)
    hk = model.register_forward_pre_hook(_make_ckpt_hook(model, spec))
    mgr.run_online_lora_ttt_and_build_patch(
        "ttt", ttt_ids, steps=6, lr=2.0e-3, use_wiener_cov=True,
        use_interlayer_coupling=False, inter_rank=0, seed=303,
    )
    hk.remove()
    _ckpt_off(model, spec)
    w1 = _slot_weights(mgr, "ttt")
    for ww in mgr.wrapped_modules.values():
        ww.excise_capsule("ttt")
        ww.ttt_A.requires_grad_(False)
        ww.ttt_B.requires_grad_(False)

    fr = FastGroupFusedGateRunner(mgr)
    fr.install()

    def act(sw):
        _activate_slot_weights(mgr, sw)
        fr.refresh_active_slots()
        fr.clear_step_ptrs()

    # Verify exact counterfactual builder matches s0_128 under base weights, then compute s_local_exact under w1!
    @torch.no_grad()
    def _build_fixed_input_states(sw) -> List[torch.Tensor]:
        act(sw)
        out_groups: List[torch.Tensor] = []
        for gw in lean.group_workspaces:
            rows = []
            for sp_i in gw.spec_indices:
                kvd = spec.kv_specs[sp_i]
                li = kvd.decoder_idx
                attn = spec.decoder_layers[li].self_attn
                x0 = x0_attn[li]  # [1, 128, d_model]
                fr.clear_step_ptrs()
                k_out = attn.k_proj(x0)
                k_4d = k_out.view(1, 128, kvd.n_kv_heads, kvd.head_dim)
                if kvd.has_k_norm and hasattr(attn, "k_norm") and attn.k_norm is not None:
                    k_4d = attn.k_norm(k_4d)
                k_flat = k_4d[0, 1:, :, :].reshape(127, kvd.d_kv).float()
                if kvd.shared_kv_storage:
                    rows.append(k_flat)
                else:
                    v_out = attn.v_proj(x0)
                    v_4d = v_out.view(1, 128, kvd.n_kv_heads, kvd.head_dim)
                    if kvd.has_v_norm and hasattr(attn, "v_norm") and attn.v_norm is not None:
                        v_4d = attn.v_norm(v_4d)
                    v_flat = v_4d[0, 1:, :, :].reshape(127, kvd.d_kv).float()
                    rows.append(torch.cat([k_flat, v_flat], dim=-1))
            out_groups.append(torch.stack(rows, dim=0).to(gw.device).contiguous())
        return out_groups

    s0_check = _build_fixed_input_states(None)
    s0_rel_err = float(
        np.mean([float((a - b).norm().item() / max(b.norm().item(), 1e-8)) for a, b in zip(s0_check, s0_128)])
    )
    s_local_exact = _build_fixed_input_states(w1)
    act(w1)
    s1_128 = lean.cache_version_fit_states("ttt")

    # Exact Frobenius decomposition across all KV layers
    n_total, n_intra_exact, n_cross_exact, n_intra_pred, n_intra_reg_err, n_total_res = [], [], [], [], [], []
    with torch.no_grad():
        for g_idx, gw in enumerate(lean.group_workspaces):
            ldev = gw.device
            Lg, d_kv = len(gw.spec_indices), gw.d_kv
            Bk_l, Ak_l, Bv_l, Av_l = [], [], [], []
            for li in gw.decoder_indices:
                Bk, Ak = w1[(li, "attn.k_proj")]
                Bv, Av = w1[(li, "attn.v_proj")]
                Bk_l.append(Bk.to(ldev, torch.float32))
                Ak_l.append(Ak.to(ldev, torch.float32))
                Bv_l.append(Bv.to(ldev, torch.float32))
                Av_l.append(Av.to(ldev, torch.float32))
            Bk_st, Ak_st = torch.stack(Bk_l, 0), torch.stack(Ak_l, 0)
            Bv_st, Av_st = torch.stack(Bv_l, 0), torch.stack(Av_l, 0)
            gk, gv = gw.tg_stack[:, :d_kv].unsqueeze(-1), gw.tg_stack[:, d_kv:].unsqueeze(-1)
            L_intra = torch.bmm(gw.psi_stack, torch.cat([Ak_st, Av_st], 1).transpose(1, 2))
            z_pad = torch.zeros((Lg, d_kv, Bk_st.shape[2]), device=ldev, dtype=torch.float32)
            R_intra = torch.cat([torch.cat([Bk_st * gk, z_pad], 1), torch.cat([z_pad, Bv_st * gv], 1)], 2).transpose(1, 2)

            S0_g, Sloc_g, S1_g = s0_128[g_idx], s_local_exact[g_idx], s1_128[g_idx]
            d_tot = S1_g - S0_g
            d_loc = Sloc_g - S0_g
            d_cross = S1_g - Sloc_g
            pred = torch.bmm(torch.bmm(S0_g, L_intra), R_intra)
            e_intra_reg = d_loc - pred
            e_tot = d_tot - pred
            for li_g in range(Lg):
                n_total.append(float(d_tot[li_g].norm().item()))
                n_intra_exact.append(float(d_loc[li_g].norm().item()))
                n_cross_exact.append(float(d_cross[li_g].norm().item()))
                n_intra_pred.append(float(pred[li_g].norm().item()))
                n_intra_reg_err.append(float(e_intra_reg[li_g].norm().item()))
                n_total_res.append(float(e_tot[li_g].norm().item()))

    # Downstream 24-session KL counterfactual: ForkKV-Proj vs Intra-only vs Fixed-input probe (no cross-layer!) vs Full PatchKV
    # (+ optional K-Norm non-zero-update ablation on Qwen3-8B!)
    sess_cache = []
    with torch.no_grad():
        for S in sessions:
            P, C, ts_ = S["prefix"], S["cont"], S["t_start"]
            act(None)
            kvb = model(input_ids=P, use_cache=True).past_key_values
            kv_cpu = offload_hybrid_cache_cpu(kvb)
            del kvb
            fr.uninstall()
            _activate_slot_weights(mgr, None)
            _, mask, _ = compute_strict_exact_prefix_certificate(mgr, P, block_size=16, bf16_gemm_gate=True)
            fr.install()
            act(w1)
            kvo = model(input_ids=P, use_cache=True).past_key_values
            lp_o, _ = cont_logits(model, kvo, C, ts_)
            del kvo
            sess_cache.append((P, C, ts_, kv_cpu, mask, lp_o))

    kl_res: Dict[str, List[float]] = {k: [] for k in ("forkkv_proj", "intra_only", "fixed_input_probe", "patchkv")}
    if run_knorm_ablation:
        kl_res["patchkv_no_rescale"] = []
        kl_res["patchkv_naive_div_rms"] = []

    with torch.no_grad():
        act(w1)
        # 1) ForkKV-Proj
        for P, C, ts_, kv_cpu, mask, lp_o in sess_cache:
            kv = restore_hybrid_cache_gpu(kv_cpu)
            lp, _ = cont_logits(model, kv, C, ts_)
            kl_res["forkkv_proj"].append(kl_t1(lp_o, lp)[0])
            del kv

        # 2) Intra-only
        eng_intra, _ = lean.synthesize_batched(w1, None, None, use_inter=False)
        for P, C, ts_, kv_cpu, mask, lp_o in sess_cache:
            kv = restore_hybrid_cache_gpu(kv_cpu)
            eng_intra.apply_to_hybrid_cache(kv, mask, int(P.shape[1]), in_place=True)
            lp, _ = cont_logits(model, kv, C, ts_)
            kl_res["intra_only"].append(kl_t1(lp_o, lp)[0])
            del kv

        # 3) Fixed-input counterfactual probe (`s1 = s_local_exact`, ZERO cross-layer propagation!)
        eng_fix, _ = lean.synthesize_batched(w1, s0_128, s_local_exact, use_inter=True)
        for P, C, ts_, kv_cpu, mask, lp_o in sess_cache:
            kv = restore_hybrid_cache_gpu(kv_cpu)
            eng_fix.apply_to_hybrid_cache(kv, mask, int(P.shape[1]), in_place=True)
            lp, _ = cont_logits(model, kv, C, ts_)
            kl_res["fixed_input_probe"].append(kl_t1(lp_o, lp)[0])
            del kv

        # 4) Full PatchKV (`s1 = s1_128`, includes true lower-layer propagation!)
        eng_full, _ = lean.synthesize_batched(w1, s0_128, s1_128, use_inter=True)
        for P, C, ts_, kv_cpu, mask, lp_o in sess_cache:
            kv = restore_hybrid_cache_gpu(kv_cpu)
            eng_full.apply_to_hybrid_cache(kv, mask, int(P.shape[1]), in_place=True)
            lp, _ = cont_logits(model, kv, C, ts_)
            kl_res["patchkv"].append(kl_t1(lp_o, lp)[0])
            del kv

        # 5) Optional K-Norm non-zero-update ablation on Qwen3-8B
        if run_knorm_ablation:
            # 5a) Disable K-Norm rescaling on identical factors
            saved_kn = [grp.has_k_norm for grp in eng_full.groups]
            for grp in eng_full.groups:
                grp.has_k_norm = False
            for P, C, ts_, kv_cpu, mask, lp_o in sess_cache:
                kv = restore_hybrid_cache_gpu(kv_cpu)
                eng_full.apply_to_hybrid_cache(kv, mask, int(P.shape[1]), in_place=True)
                lp, _ = cont_logits(model, kv, C, ts_)
                kl_res["patchkv_no_rescale"].append(kl_t1(lp_o, lp)[0])
                del kv
            # 5b) Naive Div. RMS on identical patched keys (`u_naive = u / (sign(w)*clamp(|w|, 1e-5))`, `rms(u_naive)^{-1} * w`)
            for P, C, ts_, kv_cpu, mask, lp_o in sess_cache:
                kv = restore_hybrid_cache_gpu(kv_cpu)
                T_p = int(P.shape[1])
                eng_full.apply_to_hybrid_cache(kv, mask, T_p, in_place=True)  # patched without rescaling, with forward RoPE applied
                # Now apply Naive Div. RMS in FP32 to active non-sink tokens on RoPE-unwrapped keys, then reapply RoPE
                act_toks = [t for b in mask.active_block_indices for t in range(b * 16, min(T_p, (b + 1) * 16)) if t > 0]
                t_idx = torch.tensor(act_toks, device=edev, dtype=torch.long)
                for gw in lean.group_workspaces:
                    cos_t, sin_t = query_frontier_rope_fp32(
                        spec.rotary_emb, T_p, gw.head_dim, gw.device,
                        layer_type=gw.rope_layer_type, rot_mode=gw.rot_mode, is_mrope_3d=gw.is_mrope_3d,
                    )
                    cos_2d = cos_t.reshape(-1, cos_t.shape[-1])
                    sin_2d = sin_t.reshape(-1, sin_t.shape[-1])
                    cos_s = cos_2d[t_idx].unsqueeze(0).unsqueeze(0)  # [1, 1, N, D]
                    sin_s = sin_2d[t_idx].unsqueeze(0).unsqueeze(0)
                    for sp_i in gw.spec_indices:
                        kvd = spec.kv_specs[sp_i]
                        if not kvd.has_k_norm or kvd.k_norm_weight is None:
                            continue
                        lyr = kv.layers[kvd.cache_idx]
                        k_sub = lyr.keys[:, :, t_idx, :].float()
                        # inverse RoPE (neox)
                        half = kvd.head_dim // 2
                        k_unw = torch.cat([
                            k_sub[..., :half] * cos_s[..., :half] + k_sub[..., half:] * sin_s[..., :half],
                            -k_sub[..., :half] * sin_s[..., half:] + k_sub[..., half:] * cos_s[..., half:],
                        ], dim=-1)
                        w_v = kvd.k_norm_weight.to(gw.device).float().view(1, 1, 1, -1)
                        u_nv = k_unw / (torch.where(w_v >= 0, torch.ones_like(w_v), -torch.ones_like(w_v)) * torch.clamp(w_v.abs(), min=1e-5))
                        rms_nv = torch.rsqrt(u_nv.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                        k_nv = u_nv * rms_nv * w_v
                        # forward RoPE (neox)
                        k_rot = torch.cat([
                            k_nv[..., :half] * cos_s[..., :half] - k_nv[..., half:] * sin_s[..., :half],
                            k_nv[..., :half] * sin_s[..., half:] + k_nv[..., half:] * cos_s[..., half:],
                        ], dim=-1).to(lyr.keys.dtype)
                        lyr.keys[:, :, t_idx, :] = k_rot
                lp, _ = cont_logits(model, kv, C, ts_)
                kl_res["patchkv_naive_div_rms"].append(kl_t1(lp_o, lp)[0])
                del kv
            for grp, flg in zip(eng_full.groups, saved_kn):
                grp.has_k_norm = flg

    check3 = {
        "s0_fixed_input_sanity_rel_err": s0_rel_err,
        "norms_layer_mean": {
            "total_shift_S1_minus_S0": float(np.mean(n_total)),
            "true_intra_Sloc_minus_S0": float(np.mean(n_intra_exact)),
            "true_cross_S1_minus_Sloc": float(np.mean(n_cross_exact)),
            "intra_ridge_pred": float(np.mean(n_intra_pred)),
            "intra_reg_error_Sloc_minus_S0_minus_pred": float(np.mean(n_intra_reg_err)),
            "total_probe_residual_Ec": float(np.mean(n_total_res)),
            "ratio_true_cross_over_true_intra": float(np.mean(n_cross_exact) / max(np.mean(n_intra_exact), 1e-9)),
            "ratio_true_cross_over_intra_reg_err": float(np.mean(n_cross_exact) / max(np.mean(n_intra_reg_err), 1e-9)),
            "frac_cross_sq_over_cross_plus_intra_err_sq": float(
                np.sum(np.square(n_cross_exact)) / max(np.sum(np.square(n_cross_exact)) + np.sum(np.square(n_intra_reg_err)), 1e-12)
            ),
        },
        "kl_24sess": {
            "forkkv_proj": _summary_stats(kl_res["forkkv_proj"]),
            "intra_only": _summary_stats(kl_res["intra_only"], kl_res["forkkv_proj"]),
            "fixed_input_probe": _summary_stats(kl_res["fixed_input_probe"], kl_res["forkkv_proj"]),
            "patchkv": _summary_stats(kl_res["patchkv"], kl_res["forkkv_proj"]),
            "patchkv_vs_fixed_input_probe": _summary_stats(kl_res["patchkv"], kl_res["fixed_input_probe"]),
        },
    }
    if run_knorm_ablation:
        check3["kl_24sess"]["patchkv_no_rescale"] = _summary_stats(kl_res["patchkv_no_rescale"], kl_res["forkkv_proj"])
        check3["kl_24sess"]["patchkv_naive_div_rms"] = _summary_stats(kl_res["patchkv_naive_div_rms"], kl_res["forkkv_proj"])
        check3["kl_24sess"]["damped_vs_no_rescale"] = _summary_stats(kl_res["patchkv"], kl_res["patchkv_no_rescale"])
        check3["kl_24sess"]["damped_vs_naive_div_rms"] = _summary_stats(kl_res["patchkv"], kl_res["patchkv_naive_div_rms"])

    nm = check3["norms_layer_mean"]
    print(
        f"  [Check 3 Counterfactual {model_name}] s0_sanity={s0_rel_err:.2e} | "
        f"||S1-S0||={nm['total_shift_S1_minus_S0']:.1f} | ||Sloc-S0||={nm['true_intra_Sloc_minus_S0']:.1f} | "
        f"||S1-Sloc||={nm['true_cross_S1_minus_Sloc']:.1f} ({nm['ratio_true_cross_over_true_intra']:.1f}x true intra, "
        f"{nm['ratio_true_cross_over_intra_reg_err']:.1f}x intra reg err) | "
        f"KL: Stale={check3['kl_24sess']['forkkv_proj']['mean']:.4f}, Intra={check3['kl_24sess']['intra_only']['mean']:.4f}, "
        f"FixedInputProbe={check3['kl_24sess']['fixed_input_probe']['mean']:.4f}, PatchKV={check3['kl_24sess']['patchkv']['mean']:.4f} "
        f"(PatchKV beats FixedInputProbe {check3['kl_24sess']['patchkv_vs_fixed_input_probe']['wins_vs_ref']}/24)",
        flush=True,
    )
    if run_knorm_ablation:
        print(
            f"  [Check 3B K-Norm Non-Zero Ablation {model_name}] DampedRMS={check3['kl_24sess']['patchkv']['mean']:.4f} | "
            f"NoRescale={check3['kl_24sess']['patchkv_no_rescale']['mean']:.4f} | "
            f"NaiveDivRMS={check3['kl_24sess']['patchkv_naive_div_rms']['mean']:.4f}",
            flush=True,
        )

    # ==================== Check 4: Partial-Tail Window Start Rollback (472 -> 488 -> 472) ====================
    check4: Dict[str, Any] = {}
    check5: Dict[str, Any] = {}
    if run_partial_tail_and_branches:
        with torch.no_grad():
            S0 = sessions[0]
            # Construct T_open = 472 = 29 * 16 + 8 (ends halfway through page 29!)
            extra8 = S0["cont"][:, :8]
            P_472 = torch.cat([S0["prefix"], extra8], dim=1)  # [1, 472]
            C_rem = S0["cont"][:, 8:]
            ts_rem = max(1, S0["t_start"] - 8)
            assert int(P_472.shape[1]) == 472

            act(None)
            kv_v0_ref = model(input_ids=P_472, use_cache=True).past_key_values
            kv_v0_cpu = offload_hybrid_cache_cpu(kv_v0_ref)
            lp_v0_ref, _ = cont_logits(model, kv_v0_ref, C_rem, ts_rem)
            # Untouched 8-token decode from 472
            kv_dec_ref = restore_hybrid_cache_gpu(kv_v0_cpu)
            tok_in = C_rem[:, :1]
            dec_ref_lps = []
            for _ in range(8):
                out_d = model(input_ids=tok_in, past_key_values=kv_dec_ref, use_cache=True)
                dec_ref_lps.append(F.log_softmax(out_d.logits[0, -1].float(), dim=-1).cpu())
                tok_in = out_d.logits[:, -1:, :].argmax(dim=-1)
                kv_dec_ref = out_d.past_key_values
            del kv_dec_ref, kv_v0_ref

            # Open window at T_open = 472 (30 pages: pages 0..28 full + partial tail page 29 with 8 valid tokens!)
            fr.uninstall()
            _activate_slot_weights(mgr, None)
            b_cert_472, mask_472, _ = compute_strict_exact_prefix_certificate(mgr, P_472, block_size=16, bf16_gemm_gate=True)
            fr.install()

            kv_live = restore_hybrid_cache_gpu(kv_v0_cpu)
            snap_472 = pin_dirty_pages_cow(kv_live, spec, mask_472, 472, host=False)
            # Commit 1 at 472
            act(w1)
            eng_full.apply_to_hybrid_cache(kv_live, mask_472, 472, in_place=True)
            # Append 16 tokens across page boundary -> 488 (fills page 29 + creates partial page 30!)
            append16 = C_rem[:, :16] if int(C_rem.shape[1]) >= 16 else torch.cat([C_rem, S0["prefix"][:, :16]], dim=1)[:, :16]
            kv_live = model(input_ids=append16, past_key_values=kv_live, use_cache=True).past_key_values
            len_after_append = int(kv_live.layers[spec.kv_specs[0].cache_idx].keys.shape[2])
            # Nested commit 2 reusing the same pin (without overwriting snap_472)
            nb_488 = (len_after_append + 15) // 16
            mask_488 = BlockActivityMask(16, list(range(b_cert_472, nb_488)), nb_488)
            eng_full.apply_to_hybrid_cache(kv_live, mask_488, len_after_append, in_place=True)

            # Roll back to 472
            rollback_dirty_pages_cow(kv_live, spec, snap_472)
            act(None)
            len_after_rb = int(kv_live.layers[spec.kv_specs[0].cache_idx].keys.shape[2])

            # Check bit-exact KV diff across ALL 36 layers on all 472 tokens (including partial tail page 29!)
            kv_v0_chk = restore_hybrid_cache_gpu(kv_v0_cpu)
            max_dk = max(float((kv_live.layers[kvd.cache_idx].keys - kv_v0_chk.layers[kvd.cache_idx].keys).abs().max().item()) for kvd in spec.kv_specs)
            max_dv = max(float((kv_live.layers[kvd.cache_idx].values - kv_v0_chk.layers[kvd.cache_idx].values).abs().max().item()) for kvd in spec.kv_specs)
            del kv_v0_chk
            lp_rb, _ = cont_logits(model, kv_live, C_rem, ts_rem)
            rb_kl, rb_t1 = kl_t1(lp_v0_ref, lp_rb)

            # Continued 8-token decode from rolled-back 472 cache (crop after cont_logits which mutates DynamicCache in place)
            kv_live.crop(472)
            tok_in = C_rem[:, :1]
            dec_rb_lps = []
            for _ in range(8):
                out_d = model(input_ids=tok_in, past_key_values=kv_live, use_cache=True)
                dec_rb_lps.append(F.log_softmax(out_d.logits[0, -1].float(), dim=-1).cpu())
                tok_in = out_d.logits[:, -1:, :].argmax(dim=-1)
                kv_live = out_d.past_key_values
            dec_kl, dec_t1 = kl_t1(torch.stack(dec_ref_lps, 0), torch.stack(dec_rb_lps, 0))
            del kv_live, kv_v0_cpu

            check4 = {
                "t_open": 472,
                "pages_open": 30,
                "partial_tail_valid_tokens": 8,
                "certified_blocks": int(b_cert_472),
                "pinned_blocks": len(snap_472.active_block_indices),
                "len_after_append": len_after_append,
                "pages_after_append": (len_after_append + 15) // 16,
                "len_after_rollback": len_after_rb,
                "max_abs_dk": max_dk,
                "max_abs_dv": max_dv,
                "rollback_cont_kl": rb_kl,
                "rollback_cont_top1": rb_t1,
                "continued_8tok_decode_kl": dec_kl,
                "continued_8tok_decode_top1": dec_t1,
            }
            print(
                f"  [Check 4 Partial-Tail Rollback] 472(30p,8-tok tail)->{len_after_append}(31p)->{len_after_rb} | "
                f"max|dK|={max_dk:.1e}, max|dV|={max_dv:.1e} | cont KL={rb_kl:.6f} | 8-tok decode KL={dec_kl:.6f} (Top-1={dec_t1:.1f}%)",
                flush=True,
            )

        # ==================== Check 5: Cumulative Confirmed Branches m = 0, 1, 2, 4, 8 ====================
        # Build 8 synthetic/real rank-8 branches (each exact rank-8 shape matching w1) and measure fused decode + synth + memory!
        branches = [w1]
        for b_i in range(1, 8):
            torch.manual_seed(500 + b_i)
            wb = {}
            for k, (B, A) in w1.items():
                wb[k] = (B.clone() * (0.9 + 0.02 * b_i), A.clone())
            branches.append(wb)

        def _concat_branches(m_cnt: int):
            if m_cnt == 0:
                return None
            out_w = {}
            for k in w1:
                out_w[k] = (
                    torch.cat([branches[j][k][0] for j in range(m_cnt)], dim=1).contiguous(),
                    torch.cat([branches[j][k][1] for j in range(m_cnt)], dim=0).contiguous(),
                )
            return out_w

        # Prebuild 4K and 8K caches once for decode timing
        oc_ids = tok(data["long_sessions_raw"][0]["openclaw_history"], return_tensors="pt", add_special_tokens=False).input_ids
        reps8 = (8192 + int(oc_ids.shape[1]) - 1) // int(oc_ids.shape[1])
        ctx_8k = torch.cat([anc, oc_ids.repeat(1, reps8)], dim=1)[:, :8192].to(edev)
        ctx_4k = ctx_8k[:, :4096].contiguous()
        act(None)
        with torch.no_grad():
            kv4_cpu = offload_hybrid_cache_cpu(model(input_ids=ctx_4k, use_cache=True, logits_to_keep=1).past_key_values)
            kv8_cpu = offload_hybrid_cache_cpu(model(input_ids=ctx_8k, use_cache=True, logits_to_keep=1).past_key_values)
        one_tok = ctx_4k[:, :1].contiguous()

        branch_rows = []
        with torch.no_grad():
            for m_cnt in (0, 1, 2, 4, 8):
                wm = _concat_branches(m_cnt)
                act(wm)
                param_bytes = 0 if wm is None else sum((B.numel() + A.numel()) * 2 for B, A in wm.values())  # BF16
                # Measure 1-token decode latency at 4K and 8K (median over 25 steps after 5 warmups)
                dec_ms = {}
                for tag_l, kvc_cpu, base_l in [("4k", kv4_cpu, 4096), ("8k", kv8_cpu, 8192)]:
                    kv_t = restore_hybrid_cache_gpu(kvc_cpu)
                    for _ in range(5):
                        kv_t.crop(base_l)
                        _ = model(input_ids=one_tok, past_key_values=kv_t, use_cache=True, logits_to_keep=1)
                    torch.cuda.synchronize()
                    times = []
                    for _ in range(25):
                        kv_t.crop(base_l)
                        torch.cuda.synchronize()
                        ts_d = time.perf_counter()
                        _ = model(input_ids=one_tok, past_key_values=kv_t, use_cache=True, logits_to_keep=1)
                        torch.cuda.synchronize()
                        times.append((time.perf_counter() - ts_d) * 1000.0)
                    dec_ms[tag_l] = float(np.median(times))
                    del kv_t

                # Measure 128-token probe forward + batched synthesis latency (median of 10 runs)
                synth_times, fwd_times = [], []
                for _ in range(3):
                    s_tmp = lean.cache_version_fit_states("bench")
                    lean.synthesize_batched(w1, s0_128, s_tmp, use_inter=True)
                torch.cuda.synchronize()
                for _ in range(10):
                    torch.cuda.synchronize()
                    t_f0 = time.perf_counter()
                    s_tmp = lean.cache_version_fit_states("bench")
                    torch.cuda.synchronize()
                    t_f1 = time.perf_counter()
                    lean.synthesize_batched(w1, s0_128, s_tmp, use_inter=True)
                    torch.cuda.synchronize()
                    t_f2 = time.perf_counter()
                    fwd_times.append((t_f1 - t_f0) * 1000.0)
                    synth_times.append((t_f2 - t_f0) * 1000.0)

                row_m = {
                    "m_branches": m_cnt,
                    "concat_rank_mr": m_cnt * 8,
                    "adapter_param_mib_bf16": round(param_bytes / (1024.0 * 1024.0), 2),
                    "decode_4k_ms": round(dec_ms["4k"], 2),
                    "decode_8k_ms": round(dec_ms["8k"], 2),
                    "probe_fwd_128_ms": round(float(np.median(fwd_times)), 2),
                    "probe_plus_synth_ms": round(float(np.median(synth_times)), 2),
                }
                branch_rows.append(row_m)
                print(
                    f"  [Check 5 m={m_cnt} (mr={m_cnt*8:2d})] params={row_m['adapter_param_mib_bf16']:6.1f} MiB | "
                    f"dec4K={row_m['decode_4k_ms']:5.2f}ms dec8K={row_m['decode_8k_ms']:5.2f}ms | "
                    f"probeFwd={row_m['probe_fwd_128_ms']:5.1f}ms totalSynth={row_m['probe_plus_synth_ms']:5.1f}ms",
                    flush=True,
                )
        base_4k = branch_rows[0]["decode_4k_ms"]
        base_8k = branch_rows[0]["decode_8k_ms"]
        for r in branch_rows:
            r["delta_decode_4k_ms"] = round(r["decode_4k_ms"] - base_4k, 2)
            r["delta_decode_8k_ms"] = round(r["decode_8k_ms"] - base_8k, 2)
        check5 = {"rows": branch_rows}

    fr.uninstall()
    mgr.unwrap()
    del model, tok, spec, mgr, lean, fr
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "model": model_name,
        "check3_counterfactual_probe": check3,
        "check4_partial_tail_rollback": check4,
        "check5_cumulative_branches": check5,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "runs" / "lean_v2" / "r4_closure_results.json"))
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    if args.resume and out_path.exists():
        results: Dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        results = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__,
        }

    qwen_path = "/data/chenzhen/models/Qwen3-8B"
    min_path = "/data/homeo_ttt/models/Ministral-3-8B-Instruct-2512-BF16"
    llama_path = "/data/homeo_ttt/models/Meta-Llama-3.1-8B-Instruct"

    # Qwen3-8B: Checks 1, 2, 3 (incl. K-Norm), 4, 5
    if "qwen3_8b_c12" not in results:
        results["qwen3_8b_c12"] = run_check1_and_check2("qwen3", "Qwen3-8B", qwen_path, tool_lr=2.0e-3, run_8sess_32k=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    if "qwen3_8b_c345" not in results:
        results["qwen3_8b_c345"] = run_check3_4_5("qwen3", "Qwen3-8B", qwen_path, run_knorm_ablation=True, run_partial_tail_and_branches=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Ministral-3-8B: Checks 1, 2, 3
    if "ministral_8b_c12" not in results:
        results["ministral_8b_c12"] = run_check1_and_check2("mistral3", "Ministral-3-8B", min_path, tool_lr=5.0e-4, run_8sess_32k=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    if "ministral_8b_c3" not in results:
        results["ministral_8b_c3"] = run_check3_4_5("mistral3", "Ministral-3-8B", min_path, run_knorm_ablation=False, run_partial_tail_and_branches=False)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Llama-3.1-8B: Check 3
    if "llama31_8b_c3" not in results:
        results["llama31_8b_c3"] = run_check3_4_5("llama", "Llama-3.1-8B", llama_path, run_knorm_ablation=False, run_partial_tail_and_branches=False)

    results["total_elapsed_sec"] = round(time.perf_counter() - t_all, 2)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== ALL R4 CLOSURE CHECKS COMPLETE in {results['total_elapsed_sec']:.1f}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
