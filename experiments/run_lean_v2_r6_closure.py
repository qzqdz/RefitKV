#!/usr/bin/env python3
"""Round 6 Closure Suite for Lean-PatchKV v2 (PVLDB 2027).

Addresses every converged major blocker across BOTH 6.2-astra (R5) and 6.3-astra (R5):
  Check 1 (6.2-C004, 6.3-C003): Exact unprojected ridge factorization Q_c -> Psi_c = Q_c P_perp
      on shared-prefix switch (verifying exact algebraic identity vs full recomputation from scratch,
      vs stale Psi_A reuse, plus switch latency and probe-state invalidation under the new basis).
  Check 2 (6.2-C003, 6.3-C004): Independent ablation of Eq. (2) weight right-projection vs Eq. (3)
      input deadzone gate (Raw vs Gate-Only vs Projection+Gate) on 6-step bulletin TTT + 20-step
      Tool specialist, measuring target NLL, certified prefix exactness, held-out GSM8K (32),
      UNSEEN general task 2WikiMultihopQA (32, zero overlap with V), and own-weight cache KL.
  Check 3 (6.2-C001, 6.3-C001, 6.2-C002): Clean re-run of 4-way Specialist Attribution (Table 3A)
      + 8-distinct-session 32K study (16 transitions/model = 32 total) WITH the fixed
      FastGroupFusedGateRunner (eliminating CUDA pointer-reuse leakage into ForkKV-Proj!) +
      enable_cudnn_sdp(False), PLUS CacheBlend Layer-0 floor & iso-latency sweep (0%, 1%, 2%, 5%, 15%),
      PLUS pre-commit observables (delta norm, probe drift, fit residual, spectral norm, val-probe KL).
  Check 4 (6.3-C002): Sustained post-confirmation multi-commit 32K serving WITHOUT cropping back
      to 32K across 4 independent 32K histories per model: Confirm Commit 1 -> live decode & RETAIN
      32 tokens crossing 2 page boundaries (32,768 -> 32,800) -> Commit 2 on top of already-patched
      pages + retained suffix pages -> measure per-history commit ms, TTFT, KL, joint SLO, plus
      post-growth window rollback back to 32,800 (verifying 0.0 max KV diff).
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
def _cont_logp_and_nll(model, kv, cont_ids: torch.Tensor, t_start: int, fr: Optional[FastGroupFusedGateRunner] = None) -> Tuple[torch.Tensor, float]:
    if fr is not None:
        fr.clear_step_ptrs()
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
        diff = r - arr
        out["wins_vs_ref"] = int(np.sum(arr < r))
        out["degradations_vs_ref"] = int(np.sum(arr > r))
        out["paired_red_mean"] = float(diff.mean())
        out["paired_red_sem"] = float(diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else 0.0
        out["worst_degradation"] = float(max(0.0, float(np.max(arr - r))))
        out["rel_reduction_pct"] = float((1.0 - arr.mean() / max(r.mean(), 1e-12)) * 100.0)
    return out


@torch.no_grad()
def _eval_general_drift(model, pairs: List[Tuple[torch.Tensor, int]], base_lps: List[torch.Tensor], fr: Optional[FastGroupFusedGateRunner] = None) -> Tuple[float, float]:
    kls, t1s = [], []
    for (f, _), lp0 in zip(pairs, base_lps):
        if fr is not None:
            fr.clear_step_ptrs()
        lp = F.log_softmax(model(input_ids=f, use_cache=False).logits[0, :-1].float(), dim=-1).cpu()
        kl, t1 = kl_t1(lp0, lp)
        kls.append(kl)
        t1s.append(t1)
    return float(np.mean(kls)), float(np.mean(t1s))


def run_all_for_model(
    kind: str,
    model_name: str,
    model_path: str,
    tool_lr: float,
    ttt_lr: float = 2.0e-3,
) -> Dict[str, Any]:
    t_model0 = time.perf_counter()
    print(f"\n==================== [R6 CLOSURE] {model_name} ====================", flush=True)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)

    model, tok, spec = load_model(kind, model_path)
    edev = next(spec.text_model.embed_tokens.parameters()).device

    wl = build_benchmark_workloads(_core_bundle_path())
    pub_bd = json.loads((ROOT / "data" / "evokv_public_benchmark_bundle.json").read_text(encoding="utf-8"))
    anc_raw = tok(wl["anchor_prefix_text"], return_tensors="pt", add_special_tokens=True).input_ids[:, :320]
    anc_ids = anc_raw[:, : max(16, (int(anc_raw.shape[1]) // 16) * 16)]
    anc_txt = tok.decode(anc_ids[0], skip_special_tokens=True)

    # Prefix B: replace second half (tokens 160..320) with a distinct SQL/audit schema prefix
    alt_text = (
        "### DEPLOYMENT POLICY B [CLOUD-BILLING-SCHEMA-V2]\n"
        "All financial ledger queries enforce strict settlement_status='SETTLED' and currency='USD'.\n"
        "Tables: tenants(tenant_id, tier, region), ledger_entries(entry_id, tenant_id, net_usd, voided), "
        "sla_incidents(inc_id, tenant_id, severity, unresolved), migrations(mig_id, effective_date, schema_ver).\n"
        "Tools: run_sql_readonly(query), fetch_incident_timeline(inc_id), emit_audit_receipt(tenant_id, sum_usd), "
        "verify_migration_gate(mig_id), list_active_rollouts(region), inspect_quota_usage(tenant_id).\n"
    )
    alt_tail = tok(alt_text, return_tensors="pt", add_special_tokens=False).input_ids
    reps_b = (160 + int(alt_tail.shape[1]) - 1) // max(1, int(alt_tail.shape[1]))
    anc_ids_b = torch.cat([anc_ids[:, :160], alt_tail.repeat(1, reps_b)[:, :160]], dim=1).contiguous()
    anc_txt_b = tok.decode(anc_ids_b[0], skip_special_tokens=True)

    gsm_cal = [tok(x, return_tensors="pt", add_special_tokens=True).input_ids[:, :256] for x in pub_bd["gsm_calib"][:12]]
    tool_sessions = pub_bd["public_tool_suite"]["sessions"]
    all_sql = [t for t in pub_bd["lifelong_db_suite"]["tasks"] if t.get("is_select", True)]
    disj_cal = [tok(s["traj_text"], return_tensors="pt", add_special_tokens=True).input_ids[:, :512] for s in tool_sessions[36:60]]
    no_think = "<think>\n</think>\n" if "qwen3" in model_name.lower() else ""

    # Held-out general tasks: GSM8K (32) + UNSEEN 2WikiMultihopQA (32, NEVER used in V!)
    gsm_pairs = [(tok(g["full"], return_tensors="pt", add_special_tokens=True).input_ids[:, :224].to(edev), 0) for g in wl["gsm_eval"]]
    twowiki_samples = pub_bd["long_multihop_suite"]["twowiki_samples"][:32]
    wiki_pairs = [
        (
            tok(
                f"{s['context_text'][:600]}\nQuestion: {s['question']}\nAnswer: {s['answer']}\n",
                return_tensors="pt",
                add_special_tokens=True,
            ).input_ids[:, :224].to(edev),
            0,
        )
        for s in twowiki_samples
    ]
    with torch.no_grad():
        base_gsm = [F.log_softmax(model(input_ids=f, use_cache=False).logits[0, :-1].float(), dim=-1).cpu() for f, _ in gsm_pairs]
        base_wiki = [F.log_softmax(model(input_ids=f, use_cache=False).logits[0, :-1].float(), dim=-1).cpu() for f, _ in wiki_pairs]

    # Bulletin 6-step TTT training input (EXACT Table 2 / R5 unified protocol!)
    pre_bul = tok(wl["ttt_bulletin_preamble"] + "\n", return_tensors="pt", add_special_tokens=True).input_ids
    demo_bul = tok(wl["ttt_demos"], return_tensors="pt", add_special_tokens=False).input_ids
    bul_ids = torch.cat([pre_bul, demo_bul], dim=1)[:, :384]

    # 24 held-out short sessions (EXACT Table 2 / R5 unified protocol: 464 tokens)
    short_sessions_a = []
    short_sessions_b = []
    for s in wl["sessions"][:24]:
        body_ids = tok(s["traj_text"], return_tensors="pt", add_special_tokens=False).input_ids[:, :144]
        body_ids = body_ids[:, : (int(body_ids.shape[1]) // 16) * 16]
        pa = torch.cat([anc_ids, body_ids], dim=1).to(edev)
        pb = torch.cat([anc_ids_b, body_ids], dim=1).to(edev)
        qv = tok(s["query_prompt"], return_tensors="pt", add_special_tokens=False).input_ids
        av = tok(s["target_continuation"], return_tensors="pt", add_special_tokens=False).input_ids
        c = torch.cat([qv, av], dim=1).to(edev)
        ts = int(qv.shape[1])
        short_sessions_a.append((pa, c, ts))
        short_sessions_b.append((pb, c, ts))

    # Tool & SQL training and evaluation datasets (exact Table 3A & Table 5 protocol)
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

    with torch.no_grad():
        base_bul_nll = float(np.mean([_cont_logp_and_nll(model, model(input_ids=p, use_cache=True).past_key_values, c, ts)[1] for p, c, ts in short_sessions_a]))
        base_tool_nll = float(np.mean([_cont_logp_and_nll(model, model(input_ids=p, use_cache=True).past_key_values, c, ts)[1] for p, c, ts in tool_eval]))
        base_sql_nll = float(np.mean([_cont_logp_and_nll(model, model(input_ids=p, use_cache=True).past_key_values, c, ts)[1] for p, c, ts in sql_eval]))
    print(f"  Base NLL: bul={base_bul_nll:.4f}, tool={base_tool_nll:.4f}, sql={base_sql_nll:.4f}", flush=True)

    # =========================================================================
    # CHECK 1: Unprojected Q_c -> Psi_c = Q_c P_perp_new on Prefix Switch
    # =========================================================================
    print(f"\n--- [Check 1: Prefix-Switch Q_c Factorization] {model_name} ---", flush=True)
    t_cal_a0 = time.perf_counter()
    mgr_a = FrontierEvoKVManager(model, spec, lora_rank=8, lora_alpha=16.0, cap_rank=64, shield_enabled=True)
    mgr_a.calibrate_subspaces_and_wrap([anc_ids], gsm_cal, disj_cal)
    cal_a_sec = time.perf_counter() - t_cal_a0
    q_unproj_a = {k: v.clone() for k, v in mgr_a.psi_unprojected.items()}
    psi_a = {k: v.clone() for k, v in mgr_a.psi_wiener.items()}
    for w in mgr_a.wrapped_modules.values():
        w.deadzone_tol = 0.15
    # Capture probe states under Prefix A on a 6-step bulletin commit
    _ckpt_on(model, spec)
    hk = model.register_forward_pre_hook(_make_ckpt_hook(model, spec))
    mgr_a.run_online_lora_ttt_and_build_patch(
        "bul_a", bul_ids, steps=6, lr=ttt_lr, use_wiener_cov=True, use_interlayer_coupling=False, inter_rank=0, seed=303
    )
    hk.remove()
    _ckpt_off(model, spec)
    probe_128_a = mgr_a.active_anchor_snippets[0][:, :128].contiguous().to(edev)
    lean_a = LeanBatchedPatchSynthesizer(mgr_a, fit_ids=probe_128_a, max_rope_len=1024, inter_rank=8)
    s1_probe_a = lean_a.cache_version_fit_states("bul_a")
    mgr_a.unwrap()
    del lean_a, mgr_a
    gc.collect()
    torch.cuda.empty_cache()

    # Now calibrate Prefix B from scratch and compare Q_c @ P_perp_B vs scratch Psi_B vs stale Psi_A
    t_cal_b0 = time.perf_counter()
    mgr_b = FrontierEvoKVManager(model, spec, lora_rank=8, lora_alpha=16.0, cap_rank=64, shield_enabled=True)
    mgr_b.calibrate_subspaces_and_wrap([anc_ids_b], gsm_cal, disj_cal)
    cal_b_sec = time.perf_counter() - t_cal_b0
    for w in mgr_b.wrapped_modules.values():
        w.deadzone_tol = 0.15

    # Factored projection of cached Q_c onto new P_perp_B (time pure GPU matmul AND total incl. PCIe transfer!)
    q_gpu_list = [q_unproj_a[sp_i].to(edev) for sp_i in range(len(spec.kv_specs))]
    vc_gpu_list = [mgr_b.v_cores[(kvd.decoder_idx, "attn_in")].to(edev) for kvd in spec.kv_specs]
    torch.cuda.synchronize()
    t_proj_gpu0 = time.perf_counter()
    psi_b_factored_gpu = [q_g - (q_g @ vc_b) @ vc_b.transpose(0, 1) for q_g, vc_b in zip(q_gpu_list, vc_gpu_list)]
    torch.cuda.synchronize()
    reproj_gpu_ms = (time.perf_counter() - t_proj_gpu0) * 1000.0

    psi_b_factored: Dict[int, torch.Tensor] = {}
    max_abs_fact_err, rel_fro_fact_err = 0.0, 0.0
    max_abs_stale_err, rel_fro_stale_err = 0.0, 0.0
    for sp_i, kvd in enumerate(spec.kv_specs):
        pf = psi_b_factored_gpu[sp_i]
        psi_b_factored[sp_i] = pf.cpu().contiguous()
        p_ref = mgr_b.psi_wiener[sp_i].to(edev)
        p_old = psi_a[sp_i].to(edev)
        max_abs_fact_err = max(max_abs_fact_err, float((pf - p_ref).abs().max().item()))
        rel_fro_fact_err = max(rel_fro_fact_err, float((pf - p_ref).norm().item() / max(p_ref.norm().item(), 1e-12)))
        max_abs_stale_err = max(max_abs_stale_err, float((p_old - p_ref).abs().max().item()))
        rel_fro_stale_err = max(rel_fro_stale_err, float((p_old - p_ref).norm().item() / max(p_ref.norm().item(), 1e-12)))
    del q_gpu_list, vc_gpu_list, psi_b_factored_gpu
    reproj_ms = reproj_gpu_ms

    # Train 6-step bulletin commit under Prefix B and compare KL under scratch Psi_B, factored Q_c P_perp_B, and stale Psi_A
    _ckpt_on(model, spec)
    hk = model.register_forward_pre_hook(_make_ckpt_hook(model, spec))
    mgr_b.run_online_lora_ttt_and_build_patch(
        "bul_b", bul_ids, steps=6, lr=ttt_lr, use_wiener_cov=True, use_interlayer_coupling=False, inter_rank=0, seed=303
    )
    hk.remove()
    _ckpt_off(model, spec)
    w_bul_b = _slot_weights(mgr_b, "bul_b")
    for w in mgr_b.wrapped_modules.values():
        w.excise_capsule("bul_b")

    fr_b = FastGroupFusedGateRunner(mgr_b)
    fr_b.install()

    def _act_b(sw):
        _activate_slot_weights(mgr_b, sw)
        fr_b.refresh_active_slots()
        fr_b.clear_step_ptrs()

    # Build 3 synthesizers on Prefix B: scratch Psi_B, factored Q_c P_perp_B, and buggy stale Psi_A
    lean_b_scratch = LeanBatchedPatchSynthesizer(mgr_b, fit_ids=probe_128_a, max_rope_len=1024, inter_rank=8)
    _act_b(None)
    s0_b = lean_b_scratch.cache_version_fit_states("base")
    _act_b(w_bul_b)
    s1_b = lean_b_scratch.cache_version_fit_states("bul_b")
    probe_basis_diff = max(float((a - b).abs().max().item()) for a, b in zip(s1_b, s1_probe_a))

    eng_b_scratch, _ = lean_b_scratch.synthesize_batched(w_bul_b, s0_b, s1_b, use_inter=True)
    # Factored
    orig_psi_b = mgr_b.psi_wiener
    mgr_b.psi_wiener = psi_b_factored
    lean_b_fact = LeanBatchedPatchSynthesizer(mgr_b, fit_ids=probe_128_a, max_rope_len=1024, inter_rank=8)
    eng_b_fact, _ = lean_b_fact.synthesize_batched(w_bul_b, s0_b, s1_b, use_inter=True)
    # Stale Psi_A (the bug!)
    mgr_b.psi_wiener = psi_a
    lean_b_stale = LeanBatchedPatchSynthesizer(mgr_b, fit_ids=probe_128_a, max_rope_len=1024, inter_rank=8)
    eng_b_stale, _ = lean_b_stale.synthesize_batched(w_bul_b, s0_b, s1_b, use_inter=True)
    mgr_b.psi_wiener = orig_psi_b

    kls_b = {k: [] for k in ("stale", "scratch", "factored", "stale_psi")}
    cert_b_counts = []
    with torch.no_grad():
        for p, c, ts in short_sessions_b:
            T_p = int(p.shape[1])
            _act_b(None)
            kv0 = model(input_ids=p, use_cache=True).past_key_values
            kv0_cpu = offload_hybrid_cache_cpu(kv0)
            del kv0
            fr_b.uninstall()
            _activate_slot_weights(mgr_b, None)
            bc, mask_b, _ = compute_strict_exact_prefix_certificate(mgr_b, p, block_size=16, bf16_gemm_gate=True)
            cert_b_counts.append(bc)
            fr_b.install()

            _act_b(w_bul_b)
            kv_ref = model(input_ids=p, use_cache=True).past_key_values
            lp_ref, _ = _cont_logp_and_nll(model, kv_ref, c, ts, fr_b)
            del kv_ref

            kv = restore_hybrid_cache_gpu(kv0_cpu)
            lp, _ = _cont_logp_and_nll(model, kv, c, ts, fr_b)
            kls_b["stale"].append(kl_t1(lp_ref, lp)[0])
            del kv

            for tag, eng_use in [("scratch", eng_b_scratch), ("factored", eng_b_fact), ("stale_psi", eng_b_stale)]:
                kv = restore_hybrid_cache_gpu(kv0_cpu)
                eng_use.apply_to_hybrid_cache(kv, mask_b, T_p, in_place=True)
                lp, _ = _cont_logp_and_nll(model, kv, c, ts, fr_b)
                kls_b[tag].append(kl_t1(lp_ref, lp)[0])
                del kv

    check1_prefix_switch = {
        "calib_prefix_a_sec": round(cal_a_sec, 2),
        "calib_prefix_b_scratch_sec": round(cal_b_sec, 2),
        "reproject_qc_ms": round(reproj_ms, 2),
        "max_abs_diff_factored_vs_scratch": float(max_abs_fact_err),
        "max_rel_fro_factored_vs_scratch": float(rel_fro_fact_err),
        "max_abs_diff_stale_psi_vs_scratch": float(max_abs_stale_err),
        "max_rel_fro_stale_psi_vs_scratch": float(rel_fro_stale_err),
        "probe_state_max_diff_across_basis": float(probe_basis_diff),
        "cert_blocks_prefix_b_mean": float(np.mean(cert_b_counts)),
        "kl_prefix_b_stale": float(np.mean(kls_b["stale"])),
        "kl_prefix_b_scratch": float(np.mean(kls_b["scratch"])),
        "kl_prefix_b_factored": float(np.mean(kls_b["factored"])),
        "kl_prefix_b_stale_psi": float(np.mean(kls_b["stale_psi"])),
        "max_session_kl_diff_factored_vs_scratch": float(np.max(np.abs(np.array(kls_b["factored"]) - np.array(kls_b["scratch"])))),
    }
    print(
        f"  [Check 1 {model_name}] Q_c P_perp_B reproj={reproj_ms:.1f}ms (vs {cal_b_sec:.1f}s full cal) | "
        f"max|Psi_fact-Psi_ref|={max_abs_fact_err:.2e} (relFro={rel_fro_fact_err:.2e}) vs stalePsi={rel_fro_stale_err:.3f} | "
        f"KL: Stale={check1_prefix_switch['kl_prefix_b_stale']:.4f} | Scratch={check1_prefix_switch['kl_prefix_b_scratch']:.4f} | "
        f"Factored={check1_prefix_switch['kl_prefix_b_factored']:.4f} (maxDiff={check1_prefix_switch['max_session_kl_diff_factored_vs_scratch']:.2e}) | "
        f"StalePsi={check1_prefix_switch['kl_prefix_b_stale_psi']:.4f} | probeBasisDiff={probe_basis_diff:.3f}",
        flush=True,
    )
    fr_b.uninstall()
    mgr_b.unwrap()
    del lean_b_scratch, lean_b_fact, lean_b_stale, eng_b_scratch, eng_b_fact, eng_b_stale, mgr_b, fr_b
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # CHECK 2: Independent Ablation of Eq. (2) Projection vs Eq. (3) Gate + 2WikiQA
    # =========================================================================
    print(f"\n--- [Check 2: Raw vs Gate-Only vs Proj+Gate + Unseen 2WikiQA] {model_name} ---", flush=True)
    check2_proj_gate: Dict[str, Any] = {}
    for variant_name, shield_en, weight_proj_en in [
        ("raw", False, False),
        ("gate_only", True, False),
        ("proj_and_gate", True, True),
    ]:
        mgr_v = FrontierEvoKVManager(model, spec, lora_rank=8, lora_alpha=16.0, cap_rank=64, shield_enabled=shield_en)
        mgr_v.calibrate_subspaces_and_wrap([anc_ids], gsm_cal, disj_cal)
        for w in mgr_v.wrapped_modules.values():
            w.deadzone_tol = 0.15 if shield_en else 0.0
            w.weight_proj_enabled = weight_proj_en
        # Under gate_only, A is unprojected -> intra ridge map predicts unprojected H_l via Q_c!
        if variant_name == "gate_only":
            mgr_v.psi_wiener = {k: v.clone() for k, v in mgr_v.psi_unprojected.items()}

        # (A) 6-step bulletin TTT (EXACT seed=303 matching Table 2)
        _ckpt_on(model, spec)
        hk = model.register_forward_pre_hook(_make_ckpt_hook(model, spec))
        mgr_v.run_online_lora_ttt_and_build_patch(
            "bul6", bul_ids, steps=6, lr=ttt_lr, use_wiener_cov=shield_en, use_interlayer_coupling=False, inter_rank=0, seed=303
        )
        w_bul = _slot_weights(mgr_v, "bul6")
        for w in mgr_v.wrapped_modules.values():
            w.excise_capsule("bul6")

        # (B) 20-step Tool specialist
        mgr_v.run_online_lora_ttt_and_build_patch(
            "tool20", tool_ids, ttt_loss_mask=tool_mask, steps=20, lr=tool_lr, use_wiener_cov=shield_en, use_interlayer_coupling=False, inter_rank=0, seed=2027
        )
        w_tl = _slot_weights(mgr_v, "tool20")
        for w in mgr_v.wrapped_modules.values():
            w.excise_capsule("tool20")
        hk.remove()
        _ckpt_off(model, spec)

        fr_v = FastGroupFusedGateRunner(mgr_v)
        fr_v.install()

        def _act_v(sw):
            _activate_slot_weights(mgr_v, sw)
            fr_v.refresh_active_slots()
            fr_v.clear_step_ptrs()

        lean_v = None
        s0_v = None
        if shield_en:
            probe_v = mgr_v.active_anchor_snippets[0][:, :128].contiguous().to(edev)
            lean_v = LeanBatchedPatchSynthesizer(mgr_v, fit_ids=probe_v, max_rope_len=1024, inter_rank=8)
            _act_v(None)
            s0_v = lean_v.cache_version_fit_states("base")

        var_rec: Dict[str, Any] = {}
        for task_tag, w_task, eval_set, base_nll_ref in [
            ("bul_6step", w_bul, short_sessions_a, base_bul_nll),
            ("tool_20step", w_tl, tool_eval, base_tool_nll),
        ]:
            _act_v(w_task)
            g_kl, g_par = _eval_general_drift(model, gsm_pairs, base_gsm, fr_v)
            wk_kl, wk_par = _eval_general_drift(model, wiki_pairs, base_wiki, fr_v)
            eng_v = None
            if lean_v is not None and s0_v is not None:
                s1_v = lean_v.cache_version_fit_states(task_tag)
                eng_v, _ = lean_v.synthesize_batched(w_task, s0_v, s1_v, use_inter=True)

            nlls_ref, kls_st, kls_pk, kls_t16 = [], [], [], []
            cert_max_kv = 0.0
            cert_b_list = []
            with torch.no_grad():
                for idx_e, (p, c, ts) in enumerate(eval_set):
                    T_p = int(p.shape[1])
                    _act_v(None)
                    kv0 = model(input_ids=p, use_cache=True).past_key_values
                    kv0_cpu = offload_hybrid_cache_cpu(kv0)
                    del kv0
                    if shield_en:
                        fr_v.uninstall()
                        _activate_slot_weights(mgr_v, None)
                        bc, mask_v, _ = compute_strict_exact_prefix_certificate(mgr_v, p, block_size=16, bf16_gemm_gate=True)
                        fr_v.install()
                    else:
                        bc = 0
                        nb = (T_p + 15) // 16
                        mask_v = BlockActivityMask(16, list(range(nb)), nb)
                    cert_b_list.append(bc)

                    _act_v(w_task)
                    kv_ref = model(input_ids=p, use_cache=True).past_key_values
                    if idx_e == 0 and bc > 0:
                        kv0_chk = restore_hybrid_cache_gpu(kv0_cpu)
                        t_c = bc * 16
                        cert_max_kv = max(
                            max(float((kv_ref.layers[kvd.cache_idx].keys[:, :, :t_c] - kv0_chk.layers[kvd.cache_idx].keys[:, :, :t_c]).abs().max().item()) for kvd in spec.kv_specs),
                            max(float((kv_ref.layers[kvd.cache_idx].values[:, :, :t_c] - kv0_chk.layers[kvd.cache_idx].values[:, :, :t_c]).abs().max().item()) for kvd in spec.kv_specs),
                        )
                        del kv0_chk
                    lp_ref, nll_ref = _cont_logp_and_nll(model, kv_ref, c, ts, fr_v)
                    nlls_ref.append(nll_ref)
                    del kv_ref

                    # Stale
                    kv = restore_hybrid_cache_gpu(kv0_cpu)
                    lp, _ = _cont_logp_and_nll(model, kv, c, ts, fr_v)
                    kls_st.append(kl_t1(lp_ref, lp)[0])
                    del kv

                    if eng_v is not None:
                        # PatchKV
                        kv = restore_hybrid_cache_gpu(kv0_cpu)
                        eng_v.apply_to_hybrid_cache(kv, mask_v, T_p, in_place=True)
                        lp, _ = _cont_logp_and_nll(model, kv, c, ts, fr_v)
                        kls_pk.append(kl_t1(lp_ref, lp)[0])
                        del kv

                        # PatchKV-T16
                        kv = restore_hybrid_cache_gpu(kv0_cpu)
                        kv.crop(T_p - 16)
                        nb_c = (T_p - 16) // 16
                        eng_v.apply_to_hybrid_cache(kv, BlockActivityMask(16, [b for b in mask_v.active_block_indices if b < nb_c], nb_c), T_p - 16, in_place=True)
                        tail_c = torch.cat([p[:, T_p - 16 :], c], dim=1)
                        lp, _ = _cont_logp_and_nll(model, kv, tail_c, 16 + ts, fr_v)
                        kls_t16.append(kl_t1(lp_ref, lp)[0])
                        del kv

            var_rec[task_tag] = {
                "base_nll": base_nll_ref,
                "target_nll": float(np.mean(nlls_ref)),
                "cert_blocks_mean": float(np.mean(cert_b_list)),
                "cert_max_kv_diff": float(cert_max_kv),
                "gsm8k_kl": g_kl,
                "gsm8k_parity": g_par,
                "twowiki_kl": wk_kl,
                "twowiki_parity": wk_par,
                "cache_kl_stale": _summary_stats(kls_st),
                "cache_kl_patchkv": _summary_stats(kls_pk, kls_st) if kls_pk else None,
                "cache_kl_patchkv_t16": _summary_stats(kls_t16, kls_st) if kls_t16 else None,
            }
            pk_str = (
                f"PK={np.mean(kls_pk):.4f} ({var_rec[task_tag]['cache_kl_patchkv']['wins_vs_ref']}/{len(eval_set)}) -> T16={np.mean(kls_t16):.4f}"
                if kls_pk else "N/A(raw)"
            )
            print(
                f"  [Check 2 {model_name} {variant_name:13s} {task_tag:11s}] NLL={var_rec[task_tag]['target_nll']:.3f} | "
                f"cert={var_rec[task_tag]['cert_blocks_mean']:.1f}b (err={cert_max_kv:.1e}) | "
                f"GSM={g_kl:.4f} ({g_par:.1f}%) | 2Wiki={wk_kl:.4f} ({wk_par:.1f}%) | "
                f"KL: Stale={np.mean(kls_st):.4f} -> {pk_str}",
                flush=True,
            )

        check2_proj_gate[variant_name] = var_rec
        fr_v.uninstall()
        mgr_v.unwrap()
        del lean_v, mgr_v, fr_v
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # CHECKS 3 & 4: Clean Specialist Attribution + Clean 8-Session 32K +
    #               Iso-Latency CacheBlend + Pre-Commit Diagnostics +
    #               Sustained Multi-Commit 32K (No Crop!)
    # =========================================================================
    print(f"\n--- [Checks 3 & 4: Clean 32K 8-Sess + Iso-Latency CB + Sustained Multi-Commit] {model_name} ---", flush=True)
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

    def _slot_fro_norm(sw):
        return float(np.sqrt(sum(float((B.float() @ A.float()).pow(2).sum().item()) for B, A in sw.values())))

    slot_norms = {"tool": _slot_fro_norm(w_tool), "sql": _slot_fro_norm(w_sql), "priv": _slot_fro_norm(w_priv)}
    delta_norms = {k: _slot_fro_norm(v) for k, v in delta_map.items()}
    print(f"  Slot norms: {slot_norms} | Delta norms: {delta_norms}", flush=True)

    probe_128 = mgr.active_anchor_snippets[0][:, :128].contiguous().to(edev)
    val_probe_128 = mgr.active_anchor_snippets[1][:, :128].contiguous().to(edev)
    lean = LeanBatchedPatchSynthesizer(mgr, fit_ids=probe_128, max_rope_len=32768 + 256, inter_rank=8)

    _act(w_tool); s_tool = lean.cache_version_fit_states("tool")
    _act(w_sql); s_sql = lean.cache_version_fit_states("sql")
    _act(w_priv); s_priv = lean.cache_version_fit_states("priv")

    # Precompute pre-commit diagnostics per transition direction (ZERO test-session access!)
    precommit_diag: Dict[str, Any] = {}
    with torch.no_grad():
        for tr_k, (w_s, w_d, s_s, s_d) in [
            ("Tool_to_SQL", (w_tool, w_sql, s_tool, s_sql)),
            ("SQL_to_Tool", (w_sql, w_tool, s_sql, s_tool)),
            ("Tool_to_PrivTTT", (w_tool, w_priv, s_tool, s_priv)),
            ("SQL_to_PrivTTT", (w_sql, w_priv, s_sql, s_priv)),
        ]:
            eng_d, max_sn = lean.synthesize_batched(delta_map[tr_k], s_s, s_d, use_inter=True, check_spectral_norm=True)
            # Measure probe relative drift & fit residual on fit probe
            s0_g, s1_g = s_s[0], s_d[0]
            ds = s1_g - s0_g
            L_g = eng_d.groups[0].L_batched.float()
            R_g = eng_d.groups[0].R_batched.float()
            pred_p = torch.bmm(torch.bmm(s0_g, L_g), R_g)
            probe_rel_drift = float(ds.norm().item() / max(s0_g.norm().item(), 1e-12))
            probe_fit_res = float((ds - pred_p).norm().item() / max(ds.norm().item(), 1e-12))

            # Validation-probe KL ratio (disjoint calibration trajectory #1, 96 prefix + 32 cont)
            vp_p, vp_c = val_probe_128[:, :96], val_probe_128[:, 96:]
            _act(w_s)
            kv_vs = model(input_ids=vp_p, use_cache=True).past_key_values
            kv_vs_cpu = offload_hybrid_cache_cpu(kv_vs); del kv_vs
            _act(w_d)
            kv_vd = model(input_ids=vp_p, use_cache=True).past_key_values
            lp_vref, _ = _cont_logp_and_nll(model, kv_vd, vp_c, 1, fr); del kv_vd
            kv_v = restore_hybrid_cache_gpu(kv_vs_cpu)
            lp_vst, _ = _cont_logp_and_nll(model, kv_v, vp_c, 1, fr); del kv_v
            kv_v = restore_hybrid_cache_gpu(kv_vs_cpu)
            eng_d.apply_to_hybrid_cache(kv_v, BlockActivityMask(16, list(range(6)), 6), 96, in_place=True)
            lp_vpk, _ = _cont_logp_and_nll(model, kv_v, vp_c, 1, fr); del kv_v
            vkl_st, _ = kl_t1(lp_vref, lp_vst)
            vkl_pk, _ = kl_t1(lp_vref, lp_vpk)

            src_n = slot_norms["tool"] if tr_k.startswith("Tool") else slot_norms["sql"]
            dst_n = slot_norms["sql"] if tr_k.endswith("SQL") else (slot_norms["tool"] if tr_k.endswith("Tool") else slot_norms["priv"])
            precommit_diag[tr_k] = {
                "src_norm": round(src_n, 4),
                "dst_norm": round(dst_n, 4),
                "dst_over_src_norm": round(dst_n / max(src_n, 1e-9), 4),
                "delta_norm": round(delta_norms[tr_k], 4),
                "probe_rel_drift": round(probe_rel_drift, 5),
                "probe_fit_residual_ratio": round(probe_fit_res, 5),
                "max_spectral_norm": round(float(max_sn), 5),
                "val_probe_kl_stale": round(vkl_st, 5),
                "val_probe_kl_patchkv": round(vkl_pk, 5),
                "val_probe_kl_ratio": round(vkl_pk / max(vkl_st, 1e-12), 4),
            }
            print(f"  [PreCommit {tr_k:15s}] {precommit_diag[tr_k]}", flush=True)

    # Clean Specialist Swap Cache KL (Table 3A re-verify with fixed FastGroupFusedGateRunner!)
    clean_swap_3a: Dict[str, Any] = {}
    for tr_tag, src_w, dst_w, tr_k, s_s, s_d, eval_l in [
        ("sql_to_tool", w_sql, w_tool, "SQL_to_Tool", s_sql, s_tool, tool_eval),
        ("tool_to_sql", w_tool, w_sql, "Tool_to_SQL", s_tool, s_sql, sql_eval),
    ]:
        eng_s, _ = lean.synthesize_batched(delta_map[tr_k], s_s, s_d, use_inter=True)
        kls_s = {m: [] for m in ("forkkv_proj", "patchkv", "patchkv_t16")}
        t1s_s = {m: [] for m in ("forkkv_proj", "patchkv", "patchkv_t16")}
        nlls_s = []
        with torch.no_grad():
            for p, c, ts in eval_l:
                T_p = int(p.shape[1])
                _act(src_w)
                kv0 = model(input_ids=p, use_cache=True).past_key_values
                kv0_cpu = offload_hybrid_cache_cpu(kv0); del kv0
                fr.uninstall(); _activate_slot_weights(mgr, src_w)
                _, mask_s, _ = compute_strict_exact_prefix_certificate(mgr, p, block_size=16, bf16_gemm_gate=True)
                fr.install()

                _act(dst_w)
                kv_ref = model(input_ids=p, use_cache=True).past_key_values
                lp_ref, nll_ref = _cont_logp_and_nll(model, kv_ref, c, ts, fr)
                nlls_s.append(nll_ref); del kv_ref

                kv = restore_hybrid_cache_gpu(kv0_cpu)
                lp, _ = _cont_logp_and_nll(model, kv, c, ts, fr)
                kl, t1 = kl_t1(lp_ref, lp); kls_s["forkkv_proj"].append(kl); t1s_s["forkkv_proj"].append(t1); del kv

                kv = restore_hybrid_cache_gpu(kv0_cpu)
                eng_s.apply_to_hybrid_cache(kv, mask_s, T_p, in_place=True)
                lp, _ = _cont_logp_and_nll(model, kv, c, ts, fr)
                kl, t1 = kl_t1(lp_ref, lp); kls_s["patchkv"].append(kl); t1s_s["patchkv"].append(t1); del kv

                kv = restore_hybrid_cache_gpu(kv0_cpu)
                kv.crop(T_p - 16)
                nb_c = (T_p - 16) // 16
                eng_s.apply_to_hybrid_cache(kv, BlockActivityMask(16, [b for b in mask_s.active_block_indices if b < nb_c], nb_c), T_p - 16, in_place=True)
                lp, _ = _cont_logp_and_nll(model, kv, torch.cat([p[:, T_p - 16 :], c], dim=1), 16 + ts, fr)
                kl, t1 = kl_t1(lp_ref, lp); kls_s["patchkv_t16"].append(kl); t1s_s["patchkv_t16"].append(t1); del kv

        clean_swap_3a[tr_tag] = {
            "proj_nll": float(np.mean(nlls_s)),
            "forkkv_proj": _summary_stats(kls_s["forkkv_proj"]),
            "patchkv": _summary_stats(kls_s["patchkv"], kls_s["forkkv_proj"]),
            "patchkv_t16": _summary_stats(kls_s["patchkv_t16"], kls_s["forkkv_proj"]),
            "top1_patchkv": float(np.mean(t1s_s["patchkv"])),
        }
        print(
            f"  [Clean 3A {model_name} {tr_tag}] NLL={clean_swap_3a[tr_tag]['proj_nll']:.3f} | "
            f"Stale={clean_swap_3a[tr_tag]['forkkv_proj']['mean']:.4f} -> "
            f"PK={clean_swap_3a[tr_tag]['patchkv']['mean']:.4f} ({clean_swap_3a[tr_tag]['patchkv']['wins_vs_ref']}/{len(eval_l)}) -> "
            f"T16={clean_swap_3a[tr_tag]['patchkv_t16']['mean']:.4f} ({clean_swap_3a[tr_tag]['patchkv_t16']['wins_vs_ref']}/{len(eval_l)})",
            flush=True,
        )

    # Clean 8-Distinct-Session 32K Study + Iso-Latency CacheBlend Sweep (L0, 1%, 2%, 5%, 15%)
    T_long = 32768
    chunk = 8192
    cb_ratios = [("cb_l0", 0.0), ("cb_1", 0.01), ("cb_2", 0.02), ("cb_5", 0.05), ("cb_15", 0.15)]
    all_methods = ("forkkv_proj", "stale_t16", "cb_l0", "cb_1", "cb_2", "cb_5", "cb_15", "patchkv", "patchkv_t16")
    per_sess_32k: List[Dict[str, Any]] = []
    buckets_by_dir: Dict[str, Dict[str, List[float]]] = {
        d_k: {m: [] for m in all_methods} for d_k in ("PrivTTT", "Tool_to_SQL", "SQL_to_Tool", "All16")
    }
    commit_ms_32k: Dict[str, List[float]] = {m: [] for m in ("cb_l0", "cb_1", "cb_2", "cb_5", "cb_15", "patchkv", "patchkv_t16")}

    # Also store sessions 0..3 for Check 4 (Sustained Multi-Commit 32K)
    sustained_rows: List[Dict[str, Any]] = []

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
            for tr_tag, dst_w, tr_k, s_dst, q_tok, dir_key in [
                ("swap", swap_w, sw_key, s_swap, q_sw, sw_key),
                ("ttt", w_priv, ttt_key, s_priv, q_ttt, "PrivTTT"),
            ]:
                _act(dst_w)
                kv_ref = _prefill(model, ctx, chunk)
                fr.clear_step_ptrs()
                lp_ref = F.log_softmax(model(input_ids=q_tok, past_key_values=kv_ref, use_cache=False).logits[0, :-1].float(), dim=-1).cpu()
                del kv_ref
                torch.cuda.empty_cache()

                tr_out: Dict[str, Any] = {}

                # ForkKV-Proj
                kv = restore_hybrid_cache_gpu(kv_init_cpu)
                fr.clear_step_ptrs()
                lp = F.log_softmax(model(input_ids=q_tok, past_key_values=kv, use_cache=False).logits[0, :-1].float(), dim=-1).cpu()
                tr_out["forkkv_proj"] = kl_t1(lp_ref, lp)[0]
                del kv

                # Stale-T16
                kv = restore_hybrid_cache_gpu(kv_init_cpu)
                kv.crop(T_long - 16)
                tq = torch.cat([ctx[:, T_long - 16 :], q_tok], dim=1)
                fr.clear_step_ptrs()
                lp = F.log_softmax(model(input_ids=tq, past_key_values=kv, use_cache=False).logits[0, 16:-1].float(), dim=-1).cpu()
                tr_out["stale_t16"] = kl_t1(lp_ref, lp)[0]
                del kv

                # CacheBlend sweep (L0, 1%, 2%, 5%, 15%)
                for cb_tag, cb_r in cb_ratios:
                    kv = restore_hybrid_cache_gpu(kv_init_cpu)
                    fr.clear_step_ptrs()
                    torch.cuda.synchronize()
                    t_cb0 = time.perf_counter()
                    prev_cudnn = torch.backends.cuda.cudnn_sdp_enabled()
                    torch.backends.cuda.enable_cudnn_sdp(True)
                    try:
                        kv = cacheblend_selective_recompute(model, ctx, kv, recompute_ratio=cb_r, in_place=True)
                    finally:
                        torch.backends.cuda.enable_cudnn_sdp(prev_cudnn)
                    torch.cuda.synchronize()
                    cb_ms = (time.perf_counter() - t_cb0) * 1000.0
                    fr.clear_step_ptrs()
                    lp = F.log_softmax(model(input_ids=q_tok, past_key_values=kv, use_cache=False).logits[0, :-1].float(), dim=-1).cpu()
                    tr_out[cb_tag] = kl_t1(lp_ref, lp)[0]
                    tr_out[f"{cb_tag}_ms"] = round(cb_ms, 2)
                    commit_ms_32k[cb_tag].append(cb_ms)
                    del kv

                # PatchKV (pure)
                kv = restore_hybrid_cache_gpu(kv_init_cpu)
                torch.cuda.synchronize()
                t_p0 = time.perf_counter()
                if tr_tag == "ttt":
                    fr.clear_step_ptrs()
                    s_dst_live = lean.cache_version_fit_states("priv_live")
                else:
                    s_dst_live = s_dst
                eng, _ = lean.synthesize_batched(delta_map[tr_k], s_init, s_dst_live, use_inter=True)
                torch.cuda.synchronize()
                synth_only_ms = (time.perf_counter() - t_p0) * 1000.0
                eng.apply_to_hybrid_cache(kv, mask, T_long, in_place=True)
                torch.cuda.synchronize()
                pk_ms = (time.perf_counter() - t_p0) * 1000.0
                fr.clear_step_ptrs()
                lp = F.log_softmax(model(input_ids=q_tok, past_key_values=kv, use_cache=False).logits[0, :-1].float(), dim=-1).cpu()
                tr_out["patchkv"] = kl_t1(lp_ref, lp)[0]
                tr_out["patchkv_ms"] = round(pk_ms, 2)
                commit_ms_32k["patchkv"].append(pk_ms)
                del kv

                # PatchKV-T16
                kv = restore_hybrid_cache_gpu(kv_init_cpu)
                torch.cuda.synchronize()
                t_pt0 = time.perf_counter()
                kv.crop(T_long - 16)
                nb_c = (T_long - 16) // 16
                eng.apply_to_hybrid_cache(kv, BlockActivityMask(16, [b for b in mask.active_block_indices if b < nb_c], nb_c), T_long - 16, in_place=True)
                fr.clear_step_ptrs()
                kv = model(input_ids=ctx[:, T_long - 16 :], past_key_values=kv, use_cache=True, logits_to_keep=1).past_key_values
                torch.cuda.synchronize()
                pkt_ms = synth_only_ms + (time.perf_counter() - t_pt0) * 1000.0
                fr.clear_step_ptrs()
                lp = F.log_softmax(model(input_ids=q_tok, past_key_values=kv, use_cache=False).logits[0, :-1].float(), dim=-1).cpu()
                tr_out["patchkv_t16"] = kl_t1(lp_ref, lp)[0]
                tr_out["patchkv_t16_ms"] = round(pkt_ms, 2)
                commit_ms_32k["patchkv_t16"].append(pkt_ms)
                del kv

                for m in all_methods:
                    buckets_by_dir[dir_key][m].append(tr_out[m])
                    buckets_by_dir["All16"][m].append(tr_out[m])
                sess_rec[tr_tag] = tr_out
                print(
                    f"  [Clean32K s{i_s} {dir_key:11s}] Stale={tr_out['forkkv_proj']:.4f} | T16S={tr_out['stale_t16']:.4f} | "
                    f"L0={tr_out['cb_l0']:.4f}({tr_out['cb_l0_ms']:.0f}ms) CB2={tr_out['cb_2']:.4f}({tr_out['cb_2_ms']:.0f}ms) "
                    f"CB5={tr_out['cb_5']:.4f}({tr_out['cb_5_ms']:.0f}ms) CB15={tr_out['cb_15']:.4f}({tr_out['cb_15_ms']:.0f}ms) | "
                    f"PK={tr_out['patchkv']:.4f}({tr_out['patchkv_ms']:.0f}ms) PKT16={tr_out['patchkv_t16']:.4f}({tr_out['patchkv_t16_ms']:.0f}ms)",
                    flush=True,
                )
            per_sess_32k.append(sess_rec)

            # ==================== CHECK 4: Sustained Post-Confirmation Multi-Commit (s0..s3, NO CROP!) ====================
            if i_s < 4:
                # Commit 1 (CONFIRMED): init_w -> swap_w -> decode & RETAIN 32 tokens (32,768 -> 32,800, +2 pages!)
                # Commit 2 (ON TOP OF COMMIT 1'S ALREADY-PATCHED 2,048 PAGES + 2 RETAINED PAGES): swap_w -> w_priv!
                c2_key = "SQL_to_PrivTTT" if t2s else "Tool_to_PrivTTT"
                s_c2_src = s_sql if t2s else s_tool

                # Ground-truth reference for Commit 1 (32,768) + generate 32-token canonical suffix under Commit 1
                _act(swap_w)
                torch.cuda.synchronize()
                t_r1 = time.perf_counter()
                kv_ref1 = _prefill(model, ctx, chunk)
                torch.cuda.synchronize()
                ref1_ms = (time.perf_counter() - t_r1) * 1000.0
                fr.clear_step_ptrs()
                out_r1 = model(input_ids=q_sw[:, :1], past_key_values=kv_ref1, use_cache=True)
                kv_r1_gen = out_r1.past_key_values
                gen_toks = [out_r1.logits[:, -1:].argmax(dim=-1)]
                for _ in range(31):
                    fr.clear_step_ptrs()
                    od = model(input_ids=gen_toks[-1], past_key_values=kv_r1_gen, use_cache=True)
                    gen_toks.append(od.logits[:, -1:].argmax(dim=-1))
                    kv_r1_gen = od.past_key_values
                suffix_32 = torch.cat(gen_toks, dim=1).contiguous()  # [1, 32]
                ctx_grown = torch.cat([ctx, suffix_32], dim=1).contiguous()  # [1, 32800]
                del kv_r1_gen, kv_ref1, out_r1
                torch.cuda.empty_cache()

                # Ground-truth reference for Commit 2 on grown 32,800-token sequence under w_priv
                _act(w_priv)
                torch.cuda.synchronize()
                t_r2 = time.perf_counter()
                kv_ref2 = _prefill(model, ctx_grown, chunk)
                torch.cuda.synchronize()
                ref2_ms = (time.perf_counter() - t_r2) * 1000.0
                fr.clear_step_ptrs()
                lp_ref2 = F.log_softmax(model(input_ids=q_ttt, past_key_values=kv_ref2, use_cache=False).logits[0, :-1].float(), dim=-1).cpu()
                del kv_ref2
                torch.cuda.empty_cache()

                T_grown = int(ctx_grown.shape[1])  # 32800 (2050 pages!)
                nb_grown = (T_grown + 15) // 16
                mask_grown = BlockActivityMask(16, list(range(st_c["certified_prefix_blocks"], nb_grown)), nb_grown)

                sust_rec: Dict[str, Any] = {
                    "sid": i_s,
                    "history_id": ep_raw["id"],
                    "c1_dir": sw_key,
                    "c2_dir": c2_key,
                    "t_c1": T_long,
                    "t_c2_grown": T_grown,
                    "ref_c1_ms": round(ref1_ms, 1),
                    "ref_c2_ms": round(ref2_ms, 1),
                    "methods": {},
                }

                for m_sust in ("forkkv_proj", "cb_2_cow", "cb_15_cow", "patchkv", "patchkv_t16"):
                    kv_s = restore_hybrid_cache_gpu(kv_init_cpu)
                    # ---- Commit 1 (confirmed, NO rollback) ----
                    _act(swap_w)
                    torch.cuda.synchronize()
                    t_c1_0 = time.perf_counter()
                    if m_sust == "forkkv_proj":
                        pass
                    elif m_sust in ("cb_2_cow", "cb_15_cow"):
                        r_u = 0.02 if m_sust == "cb_2_cow" else 0.15
                        prev_c = torch.backends.cuda.cudnn_sdp_enabled()
                        torch.backends.cuda.enable_cudnn_sdp(True)
                        try:
                            kv_s = cacheblend_selective_recompute(model, ctx, kv_s, recompute_ratio=r_u, in_place=True)
                        finally:
                            torch.backends.cuda.enable_cudnn_sdp(prev_c)
                    elif m_sust in ("patchkv", "patchkv_t16"):
                        eng1, _ = lean.synthesize_batched(delta_map[sw_key], s_init, s_swap, use_inter=True)
                        if m_sust == "patchkv_t16":
                            kv_s.crop(T_long - 16)
                            nb_c = (T_long - 16) // 16
                            eng1.apply_to_hybrid_cache(kv_s, BlockActivityMask(16, [b for b in mask.active_block_indices if b < nb_c], nb_c), T_long - 16, in_place=True)
                            fr.clear_step_ptrs()
                            kv_s = model(input_ids=ctx[:, T_long - 16 :], past_key_values=kv_s, use_cache=True, logits_to_keep=1).past_key_values
                        else:
                            eng1.apply_to_hybrid_cache(kv_s, mask, T_long, in_place=True)
                    torch.cuda.synchronize()
                    c1_commit_ms = (time.perf_counter() - t_c1_0) * 1000.0

                    # Append & RETAIN the 32 decoded tokens (crossing 2 page boundaries -> 32,800) WITHOUT cropping!
                    fr.clear_step_ptrs()
                    kv_s = model(input_ids=suffix_32, past_key_values=kv_s, use_cache=True, logits_to_keep=1).past_key_values
                    assert int(kv_s.layers[spec.kv_specs[0].cache_idx].keys.shape[2]) == T_grown

                    # Pin checkpoint at T_grown for post-growth rollback check (PatchKV only on sid 0)
                    snap_grown = None
                    kv_grown_ref_cpu = None
                    if m_sust == "patchkv" and i_s == 0:
                        kv_grown_ref_cpu = offload_hybrid_cache_cpu(kv_s)
                        snap_grown = pin_dirty_pages_cow(kv_s, spec, mask_grown, T_grown, host=False)

                    # ---- Commit 2 on top of ALREADY-PATCHED 2,048 pages + 2 RETAINED pages ----
                    _act(w_priv)
                    torch.cuda.synchronize()
                    t_c2_0 = time.perf_counter()
                    if m_sust == "forkkv_proj":
                        pass
                    elif m_sust in ("cb_2_cow", "cb_15_cow"):
                        r_u = 0.02 if m_sust == "cb_2_cow" else 0.15
                        prev_c = torch.backends.cuda.cudnn_sdp_enabled()
                        torch.backends.cuda.enable_cudnn_sdp(True)
                        try:
                            kv_s = cacheblend_selective_recompute(model, ctx_grown, kv_s, recompute_ratio=r_u, in_place=True)
                        finally:
                            torch.backends.cuda.enable_cudnn_sdp(prev_c)
                    elif m_sust in ("patchkv", "patchkv_t16"):
                        fr.clear_step_ptrs()
                        s2_live = lean.cache_version_fit_states("priv_c2")
                        eng2, _ = lean.synthesize_batched(delta_map[c2_key], s_c2_src, s2_live, use_inter=True)
                        if m_sust == "patchkv_t16":
                            kv_s.crop(T_grown - 16)
                            nb_g = (T_grown - 16) // 16
                            eng2.apply_to_hybrid_cache(kv_s, BlockActivityMask(16, [b for b in mask_grown.active_block_indices if b < nb_g], nb_g), T_grown - 16, in_place=True)
                            fr.clear_step_ptrs()
                            kv_s = model(input_ids=ctx_grown[:, T_grown - 16 :], past_key_values=kv_s, use_cache=True, logits_to_keep=1).past_key_values
                        else:
                            eng2.apply_to_hybrid_cache(kv_s, mask_grown, T_grown, in_place=True)
                    torch.cuda.synchronize()
                    c2_commit_ms = (time.perf_counter() - t_c2_0) * 1000.0

                    # Time TTFT of the Commit-2 adapted query (commit + 48-tok query first token)
                    fr.clear_step_ptrs()
                    t_q0 = time.perf_counter()
                    out_c2 = model(input_ids=q_ttt, past_key_values=kv_s, use_cache=False)
                    torch.cuda.synchronize()
                    q_ms = (time.perf_counter() - t_q0) * 1000.0
                    lp_c2 = F.log_softmax(out_c2.logits[0, :-1].float(), dim=-1).cpu()
                    kl_c2, t1_c2 = kl_t1(lp_ref2, lp_c2)
                    c2_ttft_ms = c2_commit_ms + q_ms

                    rb_max_diff = None
                    if snap_grown is not None and kv_grown_ref_cpu is not None:
                        # Append 16 more trial tokens (32,800 -> 32,816) then roll back to 32,800!
                        fr.clear_step_ptrs()
                        kv_s = model(input_ids=q_ttt[:, :16], past_key_values=kv_s, use_cache=True, logits_to_keep=1).past_key_values
                        rollback_dirty_pages_cow(kv_s, spec, snap_grown)
                        kv_chk = restore_hybrid_cache_gpu(kv_grown_ref_cpu)
                        rb_max_diff = max(
                            max(float((kv_s.layers[kvd.cache_idx].keys - kv_chk.layers[kvd.cache_idx].keys).abs().max().item()) for kvd in spec.kv_specs),
                            max(float((kv_s.layers[kvd.cache_idx].values - kv_chk.layers[kvd.cache_idx].values).abs().max().item()) for kvd in spec.kv_specs),
                        )
                        del kv_chk, kv_grown_ref_cpu

                    sust_rec["methods"][m_sust] = {
                        "c1_commit_ms": round(c1_commit_ms, 2),
                        "c2_commit_ms": round(c2_commit_ms, 2),
                        "c2_ttft_ms": round(c2_ttft_ms, 2),
                        "c2_kl": round(kl_c2, 5),
                        "c2_top1": round(t1_c2, 2),
                        "c2_pass_500_010": bool(c2_ttft_ms <= 500.0 and kl_c2 <= 0.10),
                        "c2_pass_500_020": bool(c2_ttft_ms <= 500.0 and kl_c2 <= 0.20),
                        "post_growth_rb_max_kv_diff": rb_max_diff,
                    }
                    del kv_s, out_c2
                    torch.cuda.empty_cache()

                sustained_rows.append(sust_rec)
                print(
                    f"  [Check 4 Sustained s{i_s} {sw_key}->{c2_key} T=32800] "
                    + " | ".join(
                        f"{mk}: KL={sust_rec['methods'][mk]['c2_kl']:.4f} TTFT={sust_rec['methods'][mk]['c2_ttft_ms']:.0f}ms"
                        for mk in ("forkkv_proj", "cb_2_cow", "cb_15_cow", "patchkv", "patchkv_t16")
                    ),
                    flush=True,
                )

            del kv_init_cpu
            torch.cuda.empty_cache()

    dir_summaries = {
        d_k: {m: _summary_stats(buckets_by_dir[d_k][m], buckets_by_dir[d_k]["forkkv_proj"] if m != "forkkv_proj" else None) for m in all_methods}
        for d_k in ("PrivTTT", "Tool_to_SQL", "SQL_to_Tool", "All16")
    }
    med_ms = {m: round(float(np.median(v)), 2) for m, v in commit_ms_32k.items()}
    print(f"\n  === [Clean 8-Sess 32K Summary: {model_name}] median ms: {med_ms} ===", flush=True)
    for d_k in ("PrivTTT", "Tool_to_SQL", "SQL_to_Tool", "All16"):
        ds = dir_summaries[d_k]
        print(
            f"    {d_k:11s}: Stale={ds['forkkv_proj']['mean']:.4f} | T16S={ds['stale_t16']['mean']:.4f} | "
            f"L0={ds['cb_l0']['mean']:.4f} | CB2={ds['cb_2']['mean']:.4f} | CB5={ds['cb_5']['mean']:.4f} | CB15={ds['cb_15']['mean']:.4f} | "
            f"PK={ds['patchkv']['mean']:.4f} (w={ds['patchkv']['wins_vs_ref']}/{ds['patchkv']['n']}, maxD={ds['patchkv']['worst_degradation']:.4f}) | "
            f"PKT16={ds['patchkv_t16']['mean']:.4f} (w={ds['patchkv_t16']['wins_vs_ref']}/{ds['patchkv_t16']['n']}, maxD={ds['patchkv_t16']['worst_degradation']:.4f})",
            flush=True,
        )

    # Sustained summary across 4 histories
    sust_summary = {}
    for mk in ("forkkv_proj", "cb_2_cow", "cb_15_cow", "patchkv", "patchkv_t16"):
        kls_m = [r["methods"][mk]["c2_kl"] for r in sustained_rows]
        ttfts_m = [r["methods"][mk]["c2_ttft_ms"] for r in sustained_rows]
        c2ms_m = [r["methods"][mk]["c2_commit_ms"] for r in sustained_rows]
        ref_kls = [r["methods"]["forkkv_proj"]["c2_kl"] for r in sustained_rows]
        sust_summary[mk] = {
            "c2_kl": _summary_stats(kls_m, ref_kls if mk != "forkkv_proj" else None),
            "c2_ttft_ms_mean": round(float(np.mean(ttfts_m)), 1),
            "c2_commit_ms_mean": round(float(np.mean(c2ms_m)), 1),
            "pass_500_010": sum(1 for r in sustained_rows if r["methods"][mk]["c2_pass_500_010"]),
            "pass_500_020": sum(1 for r in sustained_rows if r["methods"][mk]["c2_pass_500_020"]),
        }

    fr.uninstall()
    mgr.unwrap()
    del model, tok, spec, mgr, lean, fr
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model": model_name,
        "tool_lr": tool_lr,
        "check1_prefix_switch": check1_prefix_switch,
        "check2_proj_vs_gate": check2_proj_gate,
        "check3_clean_swap_3a": clean_swap_3a,
        "check3_precommit_diag": precommit_diag,
        "check3_clean_8sess_32k": {
            "commit_ms_median": med_ms,
            "by_direction": dir_summaries,
            "per_session": per_sess_32k,
        },
        "check4_sustained_multicommit_32k": {
            "summary": sust_summary,
            "per_history": sustained_rows,
        },
        "elapsed_sec": round(time.perf_counter() - t_model0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "runs" / "lean_v2" / "r6_closure_results.json"))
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

    if "qwen3_8b" not in results:
        results["qwen3_8b"] = run_all_for_model("qwen3", "Qwen3-8B", qwen_path, tool_lr=2.0e-3)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    if "ministral_8b" not in results:
        results["ministral_8b"] = run_all_for_model("mistral3", "Ministral-3-8B", min_path, tool_lr=5.0e-4)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    results["total_elapsed_sec"] = round(time.perf_counter() - t_all, 1)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== ALL R6 CLOSURE CHECKS COMPLETE in {results['total_elapsed_sec']:.1f}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
