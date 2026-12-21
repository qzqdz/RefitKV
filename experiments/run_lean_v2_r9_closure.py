#!/usr/bin/env python3
"""Round 9 Targeted Closure Suite for Lean-PatchKV v2 (PVLDB 2027).

Directly closes every converged empirical gap across BOTH 6.2-astra (R8) and 6.3-astra (R8):
  Check A (6.2-C002): Direct Probe-Only ablation (use_intra=False, zero load-time ridge map Q_c)
      at equal writeback rank R (R=24 for TTT, R=40 for specialist swaps) vs Full PatchKV on
      Qwen3-8B, Ministral-3-8B, and Llama-3.1-8B (exact Table 4 24-session setup + 32K natural).
  Check B (6.3-C001): 10-step PrivTTT same-weight four-way Task-NLL + Cache-KL attribution
      (Base / Raw / Projected-and-Gated / Stale / PatchKV / PatchKV-T16) directly tied to the
      exact PrivTTT weights used in the 32K study.
  Check C (6.2-C001, 6.3-C002, 6.3-C003):
      C1. Authentic ZERO-TILING 32K OpenClaw histories (8 natural sessions from
          openclaw_16turns_10sessions.jsonl) with controlled critical-turn placement
          (Early @ ~1K vs Late @ ~31K) under identical PrivTTT adapter & query.
      C1b. Natural 32K Tool->SQL / SQL->Tool + PrivTTT selector stress test comparing standard
          CacheBlend Layer-0 HKVD vs stronger iso-budget CB-(Tail16+L0) at 2% and 5%, plus
          exact Layer-0 deep-drift energy recall.
      C2. 4-step confirmed multi-commit chain (m=1..4, rank 8->16->24->32, NO re-prefill,
          canonical 16-token retained suffix per step) reporting absolute KL trajectory vs
          step-m full re-prefill on 4 authentic non-tiled 32K OpenClaw histories per model.
  Check D (6.2-C003): Unified same-adapter, same-CoW live 32K queue on BOTH Qwen3-8B and
      Ministral-3-8B including CB-2% CoW and CB-5% CoW, sweeping queries-per-commit
      Q_per_commit in {1, 3, 8} to locate the exact online crossover between PatchKV,
      PatchKV-T16, low-budget CacheBlend CoW, and ForkKV-Proj.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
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
    with torch.no_grad():
        T = int(ids.shape[1])
        if chunk <= 0 or T <= chunk:
            return model(input_ids=ids, use_cache=True, logits_to_keep=1).past_key_values
        kv = None
        for i in range(0, T, chunk):
            kv = model(input_ids=ids[:, i : i + chunk], past_key_values=kv, use_cache=True, logits_to_keep=1).past_key_values
        return kv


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
    }
    if ref is not None:
        r = np.asarray(ref, dtype=np.float64)
        diff = r - arr
        out["wins_vs_ref"] = int(np.sum(arr < r))
        out["degradations_vs_ref"] = int(np.sum(arr > r))
        out["paired_diff_mean"] = float(diff.mean())
        out["paired_diff_sem"] = float(diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else 0.0
        out["worst_degradation"] = float(max(0.0, float(np.max(arr - r))))
        out["rel_reduction_pct"] = float((1.0 - arr.mean() / max(r.mean(), 1e-12)) * 100.0)
    return out


@torch.no_grad()
def _cont_logp_and_nll(model, kv, cont_ids: torch.Tensor, t_start: int, fr: Optional[FastGroupFusedGateRunner] = None) -> Tuple[torch.Tensor, float]:
    if fr is not None:
        fr.clear_step_ptrs()
    out = model(input_ids=cont_ids, past_key_values=kv, use_cache=False)
    logits = out.logits[0, max(0, t_start - 1) : -1].float()
    targets = cont_ids[0, max(1, t_start) :]
    n = min(int(logits.shape[0]), int(targets.shape[0]))
    lp = F.log_softmax(logits[:n], dim=-1)
    nll = float(F.nll_loss(lp, targets[:n], reduction="mean").item())
    return lp.cpu(), nll


def _percentile(vals: List[float], q: float) -> float:
    return float(np.percentile(np.asarray(vals, dtype=np.float64), q)) if vals else 0.0


def _merge_slots(ws: List[Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]]) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]:
    out: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
    for k in ws[0]:
        out[k] = (
            torch.cat([w[k][0] for w in ws], dim=1),
            torch.cat([w[k][1] for w in ws], dim=0),
        )
    return out


def _compute_per_tok_deep_energy(kv_init_cpu_cache, kv_ref_gpu, n_kv_layers: int) -> torch.Tensor:
    """Computes per-token squared deep-layer (layers 1..L-1) KV drift energy on CPU with ZERO extra GPU memory."""
    T = int(kv_ref_gpu.layers[0].keys.shape[2])
    per_tok = torch.zeros(T, dtype=torch.float64)
    for l_idx in range(1, n_kv_layers):
        rk = kv_ref_gpu.layers[l_idx].keys[0].float().cpu()
        ik = kv_init_cpu_cache.layers[l_idx].keys[0].float()
        rv = kv_ref_gpu.layers[l_idx].values[0].float().cpu()
        iv = kv_init_cpu_cache.layers[l_idx].values[0].float()
        dk = (rk - ik).pow(2).sum(dim=(0, 2)).double()
        dv = (rv - iv).pow(2).sum(dim=(0, 2)).double()
        per_tok += dk + dv
    return per_tok


def _deep_drift_energy_recall(per_tok_deep: torch.Tensor, sel_idx_cpu: torch.Tensor) -> Dict[str, float]:
    """Fraction of deep-layer (layers 1..L-1) squared KV drift captured by selected indices."""
    T = int(per_tok_deep.numel())
    tot = float(per_tok_deep.sum().item())
    sel_e = float(per_tok_deep[sel_idx_cpu.long()].sum().item())
    k_sel = int(sel_idx_cpu.numel())
    oracle_e = float(torch.topk(per_tok_deep, k=min(k_sel, T)).values.sum().item())
    return {
        "captured_energy_frac": round(sel_e / max(tot, 1e-12), 4),
        "oracle_energy_frac": round(oracle_e / max(tot, 1e-12), 4),
        "recall_of_oracle": round(sel_e / max(oracle_e, 1e-12), 4),
    }


def _build_natural_non_tiled_mid(tok, nat_sessions: List[Dict[str, Any]], spillover: List[Dict[str, Any]], idx: int, need_mid: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Builds exact `need_mid` tokens with ZERO cyclic repetition using authentic OpenClaw logs."""
    primary_ids = tok(nat_sessions[idx]["history_text"], return_tensors="pt", add_special_tokens=False).input_ids
    n_prim = int(primary_ids.shape[1])
    if n_prim >= need_mid:
        return primary_ids[:, :need_mid], {
            "session_id": nat_sessions[idx]["session_id"],
            "primary_tokens": need_mid,
            "spillover_tokens": 0,
            "zero_repetition": True,
        }
    chunks = [primary_ids]
    rem = need_mid - n_prim
    sp_used = 0
    # Use unused spillover sessions (never repeating primary_ids!)
    for sp in spillover:
        if rem <= 0:
            break
        sp_ids = tok(sp["history_text"], return_tensors="pt", add_special_tokens=False).input_ids
        take = min(rem, int(sp_ids.shape[1]))
        chunks.append(sp_ids[:, :take])
        rem -= take
        sp_used += take
    # If still short (extremely unlikely), pull from a disjoint other main session's tail
    if rem > 0:
        other = nat_sessions[(idx + 4) % len(nat_sessions)]
        o_ids = tok(other["history_text"], return_tensors="pt", add_special_tokens=False).input_ids
        take = min(rem, int(o_ids.shape[1]))
        chunks.append(o_ids[:, -take:])
        rem -= take
        sp_used += take
    assert rem == 0, f"Could not assemble {need_mid} unique tokens without repetition"
    return torch.cat(chunks, dim=1)[:, :need_mid], {
        "session_id": nat_sessions[idx]["session_id"],
        "primary_tokens": n_prim,
        "spillover_tokens": sp_used,
        "zero_repetition": True,
    }


def run_check_a_short(kind: str, model_name: str, model_path: str) -> Dict[str, Any]:
    """Check A (short 24 sessions, exact Table 4 protocol): Direct Probe-Only vs Full PatchKV."""
    torch.set_grad_enabled(True)
    t0 = time.perf_counter()
    print(f"\n{'='*86}\n[Check A Short Table-4 Direct Probe-Only] {model_name}\n{'='*86}", flush=True)
    model, tok, spec = load_model(kind, model_path)
    # Offload unused vision modules on multimodal checkpoints (e.g., Mistral3) to save ~0.85 GiB HBM
    for _vm in ("vision_tower", "multi_modal_projector"):
        if hasattr(model, _vm) and getattr(model, _vm) is not None:
            getattr(model, _vm).to("cpu")
    torch.cuda.empty_cache()
    edev = next(spec.text_model.embed_tokens.parameters()).device

    wl = build_benchmark_workloads(_core_bundle_path())
    pub = json.loads((ROOT / "data" / "evokv_public_benchmark_bundle.json").read_text(encoding="utf-8"))
    tool_sessions = pub["public_tool_suite"]["sessions"]

    anc = tok(wl["anchor_prefix_text"], return_tensors="pt", add_special_tokens=True).input_ids[:, :320]
    anc = anc[:, : (int(anc.shape[1]) // 16) * 16]
    gsm_cal = [tok(x, return_tensors="pt", add_special_tokens=True).input_ids[:, :256] for x in pub["gsm_calib"][:12]]
    disj_cal = [tok(s["traj_text"], return_tensors="pt", add_special_tokens=True).input_ids[:, :512] for s in tool_sessions[36:60]]

    pre = tok(wl["ttt_bulletin_preamble"] + "\n", return_tensors="pt", add_special_tokens=True).input_ids
    demo = tok(wl["ttt_demos"], return_tensors="pt", add_special_tokens=False).input_ids
    bul_ids = torch.cat([pre, demo], dim=1)[:, :384]

    sessions = []
    for s in wl["sessions"][:24]:
        tr = tok(s["traj_text"], return_tensors="pt", add_special_tokens=False).input_ids[:, :144]
        tr = tr[:, : (int(tr.shape[1]) // 16) * 16]
        q = tok(s["query_prompt"], return_tensors="pt", add_special_tokens=False).input_ids
        a = tok(s["target_continuation"], return_tensors="pt", add_special_tokens=False).input_ids
        sessions.append(dict(prefix=torch.cat([anc, tr], dim=1).to(edev), cont=torch.cat([q, a], dim=1).to(edev), t_start=int(q.shape[1])))

    mgr = FrontierEvoKVManager(model, spec, lora_rank=8, lora_alpha=16.0, cap_rank=64, shield_enabled=True)
    t_cal = time.perf_counter()
    mgr.calibrate_subspaces_and_wrap([anc], gsm_cal, disj_cal)
    cal_sec = time.perf_counter() - t_cal
    for w in mgr.wrapped_modules.values():
        w.deadzone_tol = 0.15

    probe128 = mgr.active_anchor_snippets[0][:, :128].contiguous().to(edev)
    lean = LeanBatchedPatchSynthesizer(mgr, fit_ids=probe128, max_rope_len=4096, inter_rank=8)

    _activate_slot_weights(mgr, None)
    s0 = lean.cache_version_fit_states("base")

    _ckpt_on(model, spec)
    hk = model.register_forward_pre_hook(_make_ckpt_hook(model, spec))
    mgr.run_online_lora_ttt_and_build_patch(
        "bul6", bul_ids, steps=6, lr=2.0e-3, use_wiener_cov=True,
        use_interlayer_coupling=False, inter_rank=0, seed=303,
    )
    w_bul = _slot_weights(mgr, "bul6")
    for w in mgr.wrapped_modules.values():
        w.excise_capsule("bul6")
        w.ttt_A.requires_grad_(False)
        w.ttt_B.requires_grad_(False)
    hk.remove()
    _ckpt_off(model, spec)
    torch.set_grad_enabled(False)
    gc.collect()
    torch.cuda.empty_cache()

    fr = FastGroupFusedGateRunner(mgr)
    fr.install()

    _activate_slot_weights(mgr, w_bul)
    fr.refresh_active_slots()
    fr.clear_step_ptrs()
    s1 = lean.cache_version_fit_states("bul6")

    # Synthesize & time each variant (median of 5 runs)
    with torch.no_grad():
        variants = [
            ("intra_only_r16", dict(use_intra=True, use_inter=False, inter_rank_override=0, beta_zones=(0.50, 0.50, 0.50))),
            ("probe_only_r8_b050", dict(use_intra=False, use_inter=True, inter_rank_override=8, beta_zones=(0.50, 0.50, 0.50))),
            ("probe_only_r24_b050", dict(use_intra=False, use_inter=True, inter_rank_override=24, beta_zones=(0.50, 0.50, 0.50))),
            ("probe_only_r24_b085", dict(use_intra=False, use_inter=True, inter_rank_override=24, beta_zones=(0.85, 0.85, 0.85))),
            ("probe_only_r24_b100", dict(use_intra=False, use_inter=True, inter_rank_override=24, beta_zones=(1.00, 1.00, 1.00))),
            ("patchkv_full_r24", dict(use_intra=True, use_inter=True, inter_rank_override=8, beta_zones=(0.50, 0.50, 0.50))),
        ]

        synth_ms: Dict[str, float] = {}
        for vname, kw in variants:
            times = []
            for _ in range(5):
                torch.cuda.synchronize()
                ts = time.perf_counter()
                lean.synthesize_batched(w_bul, s0, s1, **kw)
                torch.cuda.synchronize()
                times.append((time.perf_counter() - ts) * 1000.0)
            synth_ms[vname] = round(float(np.median(times)), 2)

        # Evaluate across all 24 sessions
        kls: Dict[str, List[float]] = {"stale": []}
        for vname, _ in variants:
            kls[vname] = []

        for s in sessions:
            p, c, ts_i = s["prefix"], s["cont"], s["t_start"]
            Tp = int(p.shape[1])
            nb = (Tp + 15) // 16

            fr.uninstall()
            _activate_slot_weights(mgr, None)
            _, _, st = compute_strict_exact_prefix_certificate(mgr, p, block_size=16, bf16_gemm_gate=True)
            mask = BlockActivityMask(16, list(range(st["certified_prefix_blocks"], nb)), nb)
            fr.install()

            _activate_slot_weights(mgr, None)
            fr.refresh_active_slots()
            fr.clear_step_ptrs()
            kv0 = model(input_ids=p, use_cache=True, logits_to_keep=1).past_key_values
            kv0_cpu = offload_hybrid_cache_cpu(kv0)
            del kv0

            _activate_slot_weights(mgr, w_bul)
            fr.refresh_active_slots()
            fr.clear_step_ptrs()
            kv_ref = model(input_ids=p, use_cache=True, logits_to_keep=1).past_key_values
            fr.clear_step_ptrs()
            lp_ref, _ = cont_logits(model, kv_ref, c, ts_i)
            del kv_ref

            # Stale
            kv = restore_hybrid_cache_gpu(kv0_cpu)
            fr.clear_step_ptrs()
            kls["stale"].append(kl_t1(lp_ref, cont_logits(model, kv, c, ts_i)[0])[0])
            del kv

            for vname, kw in variants:
                eng, _ = lean.synthesize_batched(w_bul, s0, s1, **kw)
                kv = restore_hybrid_cache_gpu(kv0_cpu)
                eng.apply_to_hybrid_cache(kv, mask, Tp, in_place=True)
                fr.clear_step_ptrs()
                kls[vname].append(kl_t1(lp_ref, cont_logits(model, kv, c, ts_i)[0])[0])
                del kv

    summary = {"model": model_name, "cal_sec": round(cal_sec, 2), "synth_ms_median": synth_ms, "methods": {}, "full_vs": {}}
    for k_m, vals in kls.items():
        summary["methods"][k_m] = _summary_stats(vals, kls["stale"] if k_m != "stale" else None)
    for vname, _ in variants:
        if vname != "patchkv_full_r24":
            summary["full_vs"][vname] = _summary_stats(kls["patchkv_full_r24"], kls[vname])

    print(
        f"  [Check A {model_name}] Stale={summary['methods']['stale']['mean']:.4f} | "
        f"Intra={summary['methods']['intra_only_r16']['mean']:.4f} | "
        f"Probe(r8,0.5)={summary['methods']['probe_only_r8_b050']['mean']:.4f} | "
        f"Probe(r24,0.5)={summary['methods']['probe_only_r24_b050']['mean']:.4f} | "
        f"Probe(r24,0.85)={summary['methods']['probe_only_r24_b085']['mean']:.4f} | "
        f"Probe(r24,1.0)={summary['methods']['probe_only_r24_b100']['mean']:.4f} | "
        f"Full(r24)={summary['methods']['patchkv_full_r24']['mean']:.4f} "
        f"(Full vs Probe(r24,0.85): {summary['full_vs']['probe_only_r24_b085']['wins_vs_ref']}/24 wins)",
        flush=True,
    )

    fr.uninstall()
    mgr.unwrap()
    del lean, mgr, fr, model
    gc.collect()
    torch.cuda.empty_cache()
    summary["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    return summary


def run_checks_bcd_for_model(
    kind: str,
    model_name: str,
    model_path: str,
    tool_lr: float,
    chunk: int = 8192,
    run_queue: bool = True,
    only_check_b: bool = False,
) -> Dict[str, Any]:
    """Runs Checks B, C1, C1b, C2, and D on one 8B model."""
    torch.set_grad_enabled(True)
    t_m0 = time.perf_counter()
    print(f"\n{'='*86}\n[Checks B + C + D] {model_name} (tool_lr={tool_lr})\n{'='*86}", flush=True)
    model, tok, spec = load_model(kind, model_path)
    # Offload unused vision modules on multimodal checkpoints (e.g., Mistral3) to save ~0.85 GiB HBM
    for _vm in ("vision_tower", "multi_modal_projector"):
        if hasattr(model, _vm) and getattr(model, _vm) is not None:
            getattr(model, _vm).to("cpu")
    torch.cuda.empty_cache()
    edev = next(spec.text_model.embed_tokens.parameters()).device
    n_kv_layers = len(spec.kv_specs)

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

    gsm_eval_pairs = [(tok(g["full"], return_tensors="pt", add_special_tokens=True).input_ids[:, :224].to(edev), 0) for g in wl["gsm_eval"]]
    with torch.no_grad():
        base_gsm_lps = [F.log_softmax(model(input_ids=f, use_cache=False).logits[0, :-1].float(), dim=-1).cpu() for f, _ in gsm_eval_pairs]

    no_think = "/no_think\n" if kind == "qwen3" else ""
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

    # Short held-out private evaluation sessions (sessions 20..27 — exact same 8 tasks used in 32K PrivTTT!)
    priv_eval_short = []
    for s in tool_sessions[20:28]:
        tr = tok(s["traj_text"], return_tensors="pt", add_special_tokens=False).input_ids[:, :144]
        tr = tr[:, : (int(tr.shape[1]) // 16) * 16]
        q = tok(f"\n[Live Policy Hotfix] Enforce strict JSON schema & status_code=1.\n{s['query_prompt']} ", return_tensors="pt", add_special_tokens=False).input_ids
        a = tok(s["target_continuation"], return_tensors="pt", add_special_tokens=False).input_ids
        priv_eval_short.append(dict(prefix=torch.cat([anc, tr], dim=1).to(edev), cont=torch.cat([q, a], dim=1).to(edev), t_start=int(q.shape[1])))

    # =========================================================================
    # CHECK B: 10-step PrivTTT Same-Weight Attribution (Base / Raw / Proj / Stale / PatchKV / T16)
    # =========================================================================
    print(f"\n--- [Check B: 10-step PrivTTT Same-Weight Attribution] {model_name} ---", flush=True)
    with torch.no_grad():
        base_priv_nlls = []
        for s in priv_eval_short:
            kv_b = model(input_ids=s["prefix"], use_cache=True).past_key_values
            _, nll_b = _cont_logp_and_nll(model, kv_b, s["cont"], s["t_start"])
            base_priv_nlls.append(nll_b)
            del kv_b
    base_priv_nll = float(np.mean(base_priv_nlls))

    # Raw (unprojected, ungated) 10-step PrivTTT
    mgr_raw = FrontierEvoKVManager(model, spec, lora_rank=8, lora_alpha=16.0, cap_rank=64, shield_enabled=False)
    mgr_raw.calibrate_subspaces_and_wrap([anc], gsm_cal, disj_cal)
    _ckpt_on(model, spec)
    hk = model.register_forward_pre_hook(_make_ckpt_hook(model, spec))
    mgr_raw.run_online_lora_ttt_and_build_patch(
        "slot_priv_raw", priv_ids, ttt_loss_mask=priv_mask, steps=10, lr=6.0e-4,
        use_wiener_cov=False, use_interlayer_coupling=False, inter_rank=0, seed=303,
    )
    hk.remove()
    _ckpt_off(model, spec)
    raw_gsm_kl, raw_gsm_par = gsm_drift(model, gsm_eval_pairs, base_gsm_lps)
    with torch.no_grad():
        raw_priv_nlls = []
        for s in priv_eval_short:
            kv_r = model(input_ids=s["prefix"], use_cache=True).past_key_values
            _, nll_r = _cont_logp_and_nll(model, kv_r, s["cont"], s["t_start"])
            raw_priv_nlls.append(nll_r)
            del kv_r
    raw_priv_nll = float(np.mean(raw_priv_nlls))
    mgr_raw.unwrap()
    del mgr_raw
    gc.collect()
    torch.cuda.empty_cache()

    # Main Projected-and-Gated Manager (SHARED across Checks B, C, and D!)
    mgr = FrontierEvoKVManager(model, spec, lora_rank=8, lora_alpha=16.0, cap_rank=64, shield_enabled=True)
    mgr.calibrate_subspaces_and_wrap([anc], gsm_cal, disj_cal)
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

    # Also train 4 distinct sequential rank-8 TTT branches for Check C2 (m=1..4 confirmed chain!)
    chain_windows = []
    for k_c in range(4):
        sl = tool_sessions[28 + 2 * k_c : 28 + 2 * k_c + 2]
        pairs_c = [(f"[Policy Update {k_c+1}] Enforce strict audit tag v{k_c+1}.\n{s['traj_text'][-600:]}\n{s['query_prompt']}", f" {s['target_continuation']}\n") for s in sl]
        c_ids, c_mask, _ = _encode_all_masked_ttt_pairs(tok, "", pairs_c, max_tokens=1536, header_weight=0.0)
        chain_windows.append((c_ids, c_mask))

    chain_branches: List[Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]] = []
    for k_c, (c_ids, c_mask) in enumerate(chain_windows):
        # Activate prior cumulative branches while training new branch k_c
        if chain_branches:
            _activate_slot_weights(mgr, _merge_slots(chain_branches))
        else:
            _activate_slot_weights(mgr, None)
        sn = f"chain_b{k_c}"
        mgr.run_online_lora_ttt_and_build_patch(
            sn, c_ids, ttt_loss_mask=c_mask, steps=6, lr=8.0e-4,
            use_wiener_cov=True, use_interlayer_coupling=False, inter_rank=0, seed=401 + k_c,
        )
        chain_branches.append(_slot_weights(mgr, sn))
        for w in mgr.wrapped_modules.values():
            w.excise_capsule(sn)

    for w in mgr.wrapped_modules.values():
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

    probe128 = mgr.active_anchor_snippets[0][:, :128].contiguous().to(edev)
    lean = LeanBatchedPatchSynthesizer(mgr, fit_ids=probe128, max_rope_len=32768 + 512, inter_rank=8)
    # Free duplicate calibration dicts on mgr (already stacked in lean.group_workspaces) to cut ~6-8 GiB HBM!
    for _attr in ("psi_unprojected", "psi_wiener", "m_read_mats", "m_read"):
        _d = getattr(mgr, _attr, None)
        if isinstance(_d, dict):
            _d.clear()
    gc.collect()
    torch.cuda.empty_cache()

    _act(None); s_base = lean.cache_version_fit_states("base")
    _act(w_tool); s_tool = lean.cache_version_fit_states("tool")
    _act(w_sql); s_sql = lean.cache_version_fit_states("sql")
    _act(w_priv); s_priv = lean.cache_version_fit_states("priv")

    all_keys = list(mgr.wrapped_modules.keys())
    delta_map = {
        "Base_to_PrivTTT": w_priv,
        "Tool_to_SQL": _delta_between_slots(w_tool, w_sql, all_keys),
        "SQL_to_Tool": _delta_between_slots(w_sql, w_tool, all_keys),
        "Tool_to_PrivTTT": _delta_between_slots(w_tool, w_priv, all_keys),
        "SQL_to_PrivTTT": _delta_between_slots(w_sql, w_priv, all_keys),
    }

    # Finish Check B on projected w_priv (same exact weights used in Checks C & D!)
    _act(w_priv)
    proj_gsm_kl, proj_gsm_par = gsm_drift(model, gsm_eval_pairs, base_gsm_lps)
    eng_priv_short, _ = lean.synthesize_batched(w_priv, s_base, s_priv, use_inter=True)

    b_proj_nlls, b_stale_nlls, b_pure_nlls, b_t16_nlls = [], [], [], []
    b_stale_kls, b_pure_kls, b_t16_kls = [], [], []
    b_stale_t1, b_pure_t1, b_t16_t1 = [], [], []
    for s in priv_eval_short:
        p, c, ts_i = s["prefix"], s["cont"], s["t_start"]
        Tp = int(p.shape[1])
        nb = (Tp + 15) // 16
        fr.uninstall()
        _activate_slot_weights(mgr, None)
        _, _, st_c = compute_strict_exact_prefix_certificate(mgr, p, block_size=16, bf16_gemm_gate=True)
        mask_s = BlockActivityMask(16, list(range(st_c["certified_prefix_blocks"], nb)), nb)
        fr.install()

        _act(None)
        kv0 = model(input_ids=p, use_cache=True).past_key_values
        kv0_cpu = offload_hybrid_cache_cpu(kv0)
        del kv0

        _act(w_priv)
        kv_r = model(input_ids=p, use_cache=True).past_key_values
        lp_ref, nll_p = _cont_logp_and_nll(model, kv_r, c, ts_i, fr)
        b_proj_nlls.append(nll_p)
        del kv_r

        # Stale
        kv = restore_hybrid_cache_gpu(kv0_cpu)
        lp_st, nll_st = _cont_logp_and_nll(model, kv, c, ts_i, fr)
        kl_s, t1_s = kl_t1(lp_ref, lp_st)
        b_stale_nlls.append(nll_st); b_stale_kls.append(kl_s); b_stale_t1.append(t1_s)
        del kv

        # Pure PatchKV
        kv = restore_hybrid_cache_gpu(kv0_cpu)
        eng_priv_short.apply_to_hybrid_cache(kv, mask_s, Tp, in_place=True)
        lp_pk, nll_pk = _cont_logp_and_nll(model, kv, c, ts_i, fr)
        kl_p, t1_p = kl_t1(lp_ref, lp_pk)
        b_pure_nlls.append(nll_pk); b_pure_kls.append(kl_p); b_pure_t1.append(t1_p)
        del kv

        # PatchKV-T16
        kv = restore_hybrid_cache_gpu(kv0_cpu)
        kv.crop(Tp - 16)
        nb_c = (Tp - 16) // 16
        eng_priv_short.apply_to_hybrid_cache(kv, BlockActivityMask(16, [b for b in mask_s.active_block_indices if b < nb_c], nb_c), Tp - 16, in_place=True)
        tc = torch.cat([p[:, Tp - 16 :], c], dim=1)
        lp_t16, nll_t16 = _cont_logp_and_nll(model, kv, tc, 16 + ts_i, fr)
        kl_t, t1_t = kl_t1(lp_ref, lp_t16)
        b_t16_nlls.append(nll_t16); b_t16_kls.append(kl_t); b_t16_t1.append(t1_t)
        del kv

    proj_priv_nll = float(np.mean(b_proj_nlls))
    kept_pct = ((base_priv_nll - proj_priv_nll) / max(base_priv_nll - raw_priv_nll, 1e-12)) * 100.0 if base_priv_nll > raw_priv_nll else None
    check_b = {
        "n_tasks": len(priv_eval_short),
        "base_nll": round(base_priv_nll, 4),
        "raw_nll": round(raw_priv_nll, 4),
        "proj_nll": round(proj_priv_nll, 4),
        "kept_pct": round(kept_pct, 2) if kept_pct is not None else None,
        "stale_nll": round(float(np.mean(b_stale_nlls)), 4),
        "patchkv_nll": round(float(np.mean(b_pure_nlls)), 4),
        "patchkv_t16_nll": round(float(np.mean(b_t16_nlls)), 4),
        "gsm8k_raw_kl": round(raw_gsm_kl, 5),
        "gsm8k_raw_parity": round(raw_gsm_par, 2),
        "gsm8k_proj_kl": round(proj_gsm_kl, 5),
        "gsm8k_proj_parity": round(proj_gsm_par, 2),
        "gsm8k_drift_reduction_x": round(raw_gsm_kl / max(proj_gsm_kl, 1e-12), 2),
        "cache_kl_stale": _summary_stats(b_stale_kls),
        "cache_kl_patchkv": _summary_stats(b_pure_kls, b_stale_kls),
        "cache_kl_patchkv_t16": _summary_stats(b_t16_kls, b_stale_kls),
        "top1_stale": round(float(np.mean(b_stale_t1)), 2),
        "top1_patchkv": round(float(np.mean(b_pure_t1)), 2),
        "top1_patchkv_t16": round(float(np.mean(b_t16_t1)), 2),
    }
    print(
        f"  [Check B PrivTTT {model_name}] Base={base_priv_nll:.3f} Raw={raw_priv_nll:.3f} Proj={proj_priv_nll:.3f} "
        f"(Kept={check_b['kept_pct']}%) | GSM={raw_gsm_kl:.4f}->{proj_gsm_kl:.4f} ({check_b['gsm8k_drift_reduction_x']}x) | "
        f"NLL(St/PK/T16)={check_b['stale_nll']:.3f}/{check_b['patchkv_nll']:.3f}/{check_b['patchkv_t16_nll']:.3f} | "
        f"KL(St/PK/T16)={check_b['cache_kl_stale']['mean']:.4f}/{check_b['cache_kl_patchkv']['mean']:.4f}/{check_b['cache_kl_patchkv_t16']['mean']:.4f}",
        flush=True,
    )
    if only_check_b:
        fr.uninstall()
        mgr.unwrap()
        del lean, mgr, fr, model
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "model": model_name,
            "check_b_privttt_attribution": check_b,
            "elapsed_sec": round(time.perf_counter() - t_m0, 1),
        }

    # =========================================================================
    # CHECK C1 & C1b: Natural ZERO-TILING 32K Histories — Early vs Late +
    #                 Direct Probe-Only (32K) + Budgeted CB-(Tail16+L0) + Deep-Drift Recall
    # =========================================================================
    print(f"\n--- [Check C1/C1b: Natural Zero-Tiling 32K Early vs Late + Selectors + Probe-Only] {model_name} ---", flush=True)
    T_long = 32768
    c1_early_late: List[Dict[str, Any]] = []
    c1b_swap_nat: List[Dict[str, Any]] = []
    recall_rows: List[Dict[str, Any]] = []
    nat_provenance: List[Dict[str, Any]] = []

    for i_s in range(8):
        t_sq = sql_tasks[i_s]
        t_tl = tool_sessions[12 + i_s]
        t_pr = tool_sessions[20 + i_s]
        t2s = (i_s % 2 == 0)
        init_w, swap_w = (w_tool, w_sql) if t2s else (w_sql, w_tool)
        s_init, s_swap = (s_tool, s_sql) if t2s else (s_sql, s_tool)
        sw_key = "Tool_to_SQL" if t2s else "SQL_to_Tool"
        ttt_key = "Tool_to_PrivTTT" if t2s else "SQL_to_PrivTTT"

        tail_priv = tok(f"\n[Private Session Context]\n{t_pr['traj_text']}", return_tensors="pt", add_special_tokens=False).input_ids
        tail_all = tok(
            f"\n[Active SQLite Schema]\n{t_sq['table_info']}\n[Recent Tool Context]\n{t_tl['traj_text'][-900:]}\n{t_pr['traj_text'][-600:]}\n",
            return_tensors="pt", add_special_tokens=False,
        ).input_ids

        need_mid_priv = max(64, T_long - int(anc.shape[1]) - int(tail_priv.shape[1]))
        mid_priv, prov_rec = _build_natural_non_tiled_mid(tok, nat_sessions, nat_spillover, i_s, need_mid_priv)
        nat_provenance.append(prov_rec)

        ctx_late = torch.cat([anc, mid_priv, tail_priv], dim=1)[:, :T_long].to(edev)
        ctx_early = torch.cat([anc, tail_priv, mid_priv], dim=1)[:, :T_long].to(edev)

        q_ttt = tok(
            f"\n[Live Policy Hotfix] Enforce strict JSON schema & status_code=1.\n{t_pr['query_prompt']} {t_pr['target_continuation']}",
            return_tensors="pt", add_special_tokens=False,
        ).input_ids[:, :48].to(edev)
        q_sql = tok(
            f"\n[User Request] {t_sq['instruction']}\nOutput ONLY one valid SQLite SELECT query ending with `;`.\n{no_think}SQL: {t_sq['gold_sql'].strip()}",
            return_tensors="pt", add_special_tokens=False,
        ).input_ids[:, :48].to(edev)
        q_tool = tok(f"\n{t_tl['query_prompt']} {t_tl['target_continuation']}", return_tensors="pt", add_special_tokens=False).input_ids[:, :48].to(edev)
        q_sw = q_sql if t2s else q_tool

        # --- C1: Controlled Early vs Late under IDENTICAL w_priv (from init_w -> w_priv) ---
        el_rec: Dict[str, Any] = {"sid": i_s, "session_id": prov_rec["session_id"], "init_slot": "tool" if t2s else "sql"}
        for pos_tag, ctx_use in (("late", ctx_late), ("early", ctx_early)):
            fr.uninstall()
            _activate_slot_weights(mgr, init_w)
            _, _, st_c = compute_strict_exact_prefix_certificate(mgr, ctx_use[:, :chunk], block_size=16, bf16_gemm_gate=True)
            nb_all = (T_long + 15) // 16
            mask = BlockActivityMask(16, list(range(st_c["certified_prefix_blocks"], nb_all)), nb_all)
            fr.install()

            _act(init_w)
            kv_init = _prefill(model, ctx_use, chunk)
            kv_init_cpu = offload_hybrid_cache_cpu(kv_init)
            del kv_init
            torch.cuda.empty_cache()

            _act(w_priv)
            kv_ref = _prefill(model, ctx_use, chunk)
            per_tok_deep_e = None
            if pos_tag == "late" and i_s < 4:
                per_tok_deep_e = _compute_per_tok_deep_energy(kv_init_cpu[0], kv_ref, n_kv_layers)
            fr.clear_step_ptrs()
            lp_ref = F.log_softmax(model(input_ids=q_ttt, past_key_values=kv_ref, use_cache=False).logits[0, :-1].float(), dim=-1).cpu()
            del kv_ref
            torch.cuda.empty_cache()

            out_p: Dict[str, Any] = {}
            # Stale
            kv = restore_hybrid_cache_gpu(kv_init_cpu)
            fr.clear_step_ptrs()
            out_p["stale"] = kl_t1(lp_ref, F.log_softmax(model(input_ids=q_ttt, past_key_values=kv, use_cache=False).logits[0, :-1].float(), dim=-1).cpu())[0]
            del kv

            # Stale-T16
            kv = restore_hybrid_cache_gpu(kv_init_cpu)
            kv.crop(T_long - 16)
            tq = torch.cat([ctx_use[:, T_long - 16 :], q_ttt], dim=1)
            fr.clear_step_ptrs()
            out_p["stale_t16"] = kl_t1(lp_ref, F.log_softmax(model(input_ids=tq, past_key_values=kv, use_cache=False).logits[0, 16:-1].float(), dim=-1).cpu())[0]
            del kv

            # CacheBlend: 2%, 2%+Tail16, 5%, 5%+Tail16
            for cb_tag, r_cb, tres in [
                ("cb2", 0.02, 0),
                ("cb2_tail16", 0.02, 16),
                ("cb5", 0.05, 0),
                ("cb5_tail16", 0.05, 16),
            ]:
                kv = restore_hybrid_cache_gpu(kv_init_cpu)
                fr.clear_step_ptrs()
                torch.cuda.synchronize()
                t0_cb = time.perf_counter()
                prev_c = torch.backends.cuda.cudnn_sdp_enabled()
                torch.backends.cuda.enable_cudnn_sdp(True)
                try:
                    kv, cb_st = cacheblend_selective_recompute(model, ctx_use, kv, recompute_ratio=r_cb, in_place=True, tail_reserve=tres, return_stats=True)
                finally:
                    torch.backends.cuda.enable_cudnn_sdp(prev_c)
                torch.cuda.synchronize()
                cb_ms = (time.perf_counter() - t0_cb) * 1000.0
                fr.clear_step_ptrs()
                out_p[cb_tag] = kl_t1(lp_ref, F.log_softmax(model(input_ids=q_ttt, past_key_values=kv, use_cache=False).logits[0, :-1].float(), dim=-1).cpu())[0]
                out_p[f"{cb_tag}_ms"] = round(cb_ms, 2)
                if per_tok_deep_e is not None and cb_tag in ("cb2", "cb2_tail16", "cb5", "cb5_tail16"):
                    rec_e = _deep_drift_energy_recall(per_tok_deep_e, cb_st["sel_idx"])
                    recall_rows.append({"sid": i_s, "selector": cb_tag, **rec_e})
                del kv

            # Probe-Only matched rank R=24 (b=0.85) on late (natural 32K Check A!)
            if pos_tag == "late":
                eng_po, _ = lean.synthesize_batched(delta_map[ttt_key], s_init, s_priv, use_intra=False, use_inter=True, inter_rank_override=24, beta_zones=(0.85, 0.85, 0.85))
                kv = restore_hybrid_cache_gpu(kv_init_cpu)
                eng_po.apply_to_hybrid_cache(kv, mask, T_long, in_place=True)
                fr.clear_step_ptrs()
                out_p["probe_only_r24"] = kl_t1(lp_ref, F.log_softmax(model(input_ids=q_ttt, past_key_values=kv, use_cache=False).logits[0, :-1].float(), dim=-1).cpu())[0]
                del kv

                eng_in, _ = lean.synthesize_batched(delta_map[ttt_key], s_init, s_priv, use_intra=True, use_inter=False)
                kv = restore_hybrid_cache_gpu(kv_init_cpu)
                eng_in.apply_to_hybrid_cache(kv, mask, T_long, in_place=True)
                fr.clear_step_ptrs()
                out_p["intra_only"] = kl_t1(lp_ref, F.log_softmax(model(input_ids=q_ttt, past_key_values=kv, use_cache=False).logits[0, :-1].float(), dim=-1).cpu())[0]
                del kv

            # Pure PatchKV
            kv = restore_hybrid_cache_gpu(kv_init_cpu)
            torch.cuda.synchronize()
            t0_pk = time.perf_counter()
            fr.clear_step_ptrs()
            s_priv_live = lean.cache_version_fit_states("priv_c1")
            eng_pk, _ = lean.synthesize_batched(delta_map[ttt_key], s_init, s_priv_live, use_inter=True)
            torch.cuda.synchronize()
            syn_ms = (time.perf_counter() - t0_pk) * 1000.0
            eng_pk.apply_to_hybrid_cache(kv, mask, T_long, in_place=True)
            torch.cuda.synchronize()
            pk_ms = (time.perf_counter() - t0_pk) * 1000.0
            fr.clear_step_ptrs()
            out_p["patchkv"] = kl_t1(lp_ref, F.log_softmax(model(input_ids=q_ttt, past_key_values=kv, use_cache=False).logits[0, :-1].float(), dim=-1).cpu())[0]
            out_p["patchkv_ms"] = round(pk_ms, 2)
            del kv

            # PatchKV-T16
            kv = restore_hybrid_cache_gpu(kv_init_cpu)
            torch.cuda.synchronize()
            t0_t16 = time.perf_counter()
            kv.crop(T_long - 16)
            nb_c = (T_long - 16) // 16
            eng_pk.apply_to_hybrid_cache(kv, BlockActivityMask(16, [b for b in mask.active_block_indices if b < nb_c], nb_c), T_long - 16, in_place=True)
            fr.clear_step_ptrs()
            kv = model(input_ids=ctx_use[:, T_long - 16 :], past_key_values=kv, use_cache=True, logits_to_keep=1).past_key_values
            torch.cuda.synchronize()
            t16_ms = syn_ms + (time.perf_counter() - t0_t16) * 1000.0
            fr.clear_step_ptrs()
            out_p["patchkv_t16"] = kl_t1(lp_ref, F.log_softmax(model(input_ids=q_ttt, past_key_values=kv, use_cache=False).logits[0, :-1].float(), dim=-1).cpu())[0]
            out_p["patchkv_t16_ms"] = round(t16_ms, 2)
            del kv, kv_init_cpu, per_tok_deep_e
            torch.cuda.empty_cache()

            el_rec[pos_tag] = out_p
            print(
                f"  [C1 Nat32K s{i_s} {pos_tag:5s}] St={out_p['stale']:.4f} T16S={out_p['stale_t16']:.4f} | "
                f"CB2={out_p['cb2']:.4f} CB2+T={out_p['cb2_tail16']:.4f} CB5={out_p['cb5']:.4f} CB5+T={out_p['cb5_tail16']:.4f} | "
                f"PK={out_p['patchkv']:.4f}({out_p['patchkv_ms']:.0f}ms) PKT16={out_p['patchkv_t16']:.4f}({out_p['patchkv_t16_ms']:.0f}ms)",
                flush=True,
            )
        c1_early_late.append(el_rec)

        # --- C1b: Natural 32K Swap (Tool->SQL / SQL->Tool) with Probe-Only(R=40) & CB-(Tail16+L0) ---
        need_mid_sw = max(64, T_long - int(anc.shape[1]) - int(tail_all.shape[1]))
        mid_sw, _ = _build_natural_non_tiled_mid(tok, nat_sessions, nat_spillover, i_s, need_mid_sw)
        ctx_sw = torch.cat([anc, mid_sw, tail_all], dim=1)[:, :T_long].to(edev)

        fr.uninstall()
        _activate_slot_weights(mgr, init_w)
        _, _, st_sw = compute_strict_exact_prefix_certificate(mgr, ctx_sw[:, :chunk], block_size=16, bf16_gemm_gate=True)
        nb_all = (T_long + 15) // 16
        mask_sw = BlockActivityMask(16, list(range(st_sw["certified_prefix_blocks"], nb_all)), nb_all)
        fr.install()

        _act(init_w)
        kv_i = _prefill(model, ctx_sw, chunk)
        kv_i_cpu = offload_hybrid_cache_cpu(kv_i)
        del kv_i

        _act(swap_w)
        kv_r = _prefill(model, ctx_sw, chunk)
        fr.clear_step_ptrs()
        lp_r = F.log_softmax(model(input_ids=q_sw, past_key_values=kv_r, use_cache=False).logits[0, :-1].float(), dim=-1).cpu()
        del kv_r
        torch.cuda.empty_cache()

        sw_out: Dict[str, Any] = {"sid": i_s, "direction": sw_key}
        kv = restore_hybrid_cache_gpu(kv_i_cpu)
        fr.clear_step_ptrs()
        sw_out["stale"] = kl_t1(lp_r, F.log_softmax(model(input_ids=q_sw, past_key_values=kv, use_cache=False).logits[0, :-1].float(), dim=-1).cpu())[0]
        del kv

        for cb_tag, r_cb, tres in [("cb2", 0.02, 0), ("cb2_tail16", 0.02, 16), ("cb5", 0.05, 0), ("cb5_tail16", 0.05, 16)]:
            kv = restore_hybrid_cache_gpu(kv_i_cpu)
            fr.clear_step_ptrs()
            prev_c = torch.backends.cuda.cudnn_sdp_enabled()
            torch.backends.cuda.enable_cudnn_sdp(True)
            try:
                kv = cacheblend_selective_recompute(model, ctx_sw, kv, recompute_ratio=r_cb, in_place=True, tail_reserve=tres)
            finally:
                torch.backends.cuda.enable_cudnn_sdp(prev_c)
            fr.clear_step_ptrs()
            sw_out[cb_tag] = kl_t1(lp_r, F.log_softmax(model(input_ids=q_sw, past_key_values=kv, use_cache=False).logits[0, :-1].float(), dim=-1).cpu())[0]
            del kv

        # Matched rank R=40 Probe-Only (b=0.85) vs Intra-Only vs Full PatchKV vs T16
        for tag_m, kw_m in [
            ("probe_only_r40", dict(use_intra=False, use_inter=True, inter_rank_override=40, beta_zones=(0.85, 0.85, 0.85))),
            ("intra_only", dict(use_intra=True, use_inter=False)),
            ("patchkv", dict(use_intra=True, use_inter=True)),
        ]:
            eng_m, _ = lean.synthesize_batched(delta_map[sw_key], s_init, s_swap, **kw_m)
            kv = restore_hybrid_cache_gpu(kv_i_cpu)
            eng_m.apply_to_hybrid_cache(kv, mask_sw, T_long, in_place=True)
            fr.clear_step_ptrs()
            sw_out[tag_m] = kl_t1(lp_r, F.log_softmax(model(input_ids=q_sw, past_key_values=kv, use_cache=False).logits[0, :-1].float(), dim=-1).cpu())[0]
            del kv

        # PatchKV-T16
        eng_sw, _ = lean.synthesize_batched(delta_map[sw_key], s_init, s_swap, use_inter=True)
        kv = restore_hybrid_cache_gpu(kv_i_cpu)
        kv.crop(T_long - 16)
        nb_c = (T_long - 16) // 16
        eng_sw.apply_to_hybrid_cache(kv, BlockActivityMask(16, [b for b in mask_sw.active_block_indices if b < nb_c], nb_c), T_long - 16, in_place=True)
        fr.clear_step_ptrs()
        kv = model(input_ids=ctx_sw[:, T_long - 16 :], past_key_values=kv, use_cache=True, logits_to_keep=1).past_key_values
        fr.clear_step_ptrs()
        sw_out["patchkv_t16"] = kl_t1(lp_r, F.log_softmax(model(input_ids=q_sw, past_key_values=kv, use_cache=False).logits[0, :-1].float(), dim=-1).cpu())[0]
        del kv, kv_i_cpu
        torch.cuda.empty_cache()

        c1b_swap_nat.append(sw_out)
        print(
            f"  [C1b NatSwap s{i_s} {sw_key:11s}] St={sw_out['stale']:.4f} | CB2/2T={sw_out['cb2']:.4f}/{sw_out['cb2_tail16']:.4f} "
            f"CB5/5T={sw_out['cb5']:.4f}/{sw_out['cb5_tail16']:.4f} | PO40={sw_out['probe_only_r40']:.4f} PK={sw_out['patchkv']:.4f} T16={sw_out['patchkv_t16']:.4f}",
            flush=True,
        )

    # =========================================================================
    # CHECK C2: 4-Step Confirmed Multi-Commit Chain (m=1..4, NO re-prefill,
    #           Natural Zero-Tiling 32K OpenClaw Histories, Absolute KL!)
    # =========================================================================
    print(f"\n--- [Check C2: 4-Step Confirmed Chain m=1..4 on Natural 32K] {model_name} ---", flush=True)
    # Pre-cache probe states for cumulative chain weights m=0..4
    s_chain = [s_base]
    w_cum_list = [None]
    for m_i in range(1, 5):
        wc = _merge_slots(chain_branches[:m_i])
        w_cum_list.append(wc)
        _act(wc)
        s_chain.append(lean.cache_version_fit_states(f"chain_m{m_i}"))

    c2_chain_rows: List[Dict[str, Any]] = []
    for i_s in range(4):
        t_pr = tool_sessions[20 + i_s]
        tail_priv = tok(f"\n[Private Session Context]\n{t_pr['traj_text']}", return_tensors="pt", add_special_tokens=False).input_ids
        need_mid = max(64, T_long - int(anc.shape[1]) - int(tail_priv.shape[1]))
        mid_ids, _ = _build_natural_non_tiled_mid(tok, nat_sessions, nat_spillover, i_s, need_mid)
        ctx_cur = torch.cat([anc, mid_ids, tail_priv], dim=1)[:, :T_long].to(edev)
        q_eval = tok(
            f"\n[Policy Update 4] Enforce strict audit tag v4.\n{t_pr['query_prompt']} {t_pr['target_continuation']}",
            return_tensors="pt", add_special_tokens=False,
        ).input_ids[:, :48].to(edev)

        fr.uninstall()
        _activate_slot_weights(mgr, None)
        _, _, st_0 = compute_strict_exact_prefix_certificate(mgr, ctx_cur[:, :chunk], block_size=16, bf16_gemm_gate=True)
        cert_b = st_0["certified_prefix_blocks"]
        fr.install()

        # Maintain 4 running caches on CPU between steps (base_stale, stale_t16, patchkv, patchkv_t16)
        _act(None)
        kv_base0 = _prefill(model, ctx_cur, chunk)
        base0_cpu = offload_hybrid_cache_cpu(kv_base0)
        del kv_base0
        torch.cuda.empty_cache()

        run_caches = {m: base0_cpu for m in ("base_stale", "stale_t16", "patchkv", "patchkv_t16")}
        step_recs = []

        for m_i in range(1, 5):
            T_now = int(ctx_cur.shape[1])
            nb_now = (T_now + 15) // 16
            mask_now = BlockActivityMask(16, list(range(cert_b, nb_now)), nb_now)
            _act(w_cum_list[m_i])

            # Step-m ground-truth full re-prefill + canonical 16-token suffix for next step
            kv_ref = _prefill(model, ctx_cur, chunk)
            fr.clear_step_ptrs()
            lp_ref = F.log_softmax(model(input_ids=q_eval, past_key_values=kv_ref, use_cache=False).logits[0, :-1].float(), dim=-1).cpu()
            # Generate 16 canonical greedy tokens to retain across commits (if m_i < 4)
            suf16 = None
            if m_i < 4:
                fr.clear_step_ptrs()
                o1 = model(input_ids=q_eval[:, :1], past_key_values=kv_ref, use_cache=True)
                kv_g = o1.past_key_values
                gt = [o1.logits[:, -1:].argmax(dim=-1)]
                for _ in range(15):
                    fr.clear_step_ptrs()
                    od = model(input_ids=gt[-1], past_key_values=kv_g, use_cache=True)
                    gt.append(od.logits[:, -1:].argmax(dim=-1))
                    kv_g = od.past_key_values
                suf16 = torch.cat(gt, dim=1).contiguous()
                del kv_g, o1
            del kv_ref
            torch.cuda.empty_cache()

            # Synthesize step-m incremental patch from step-(m-1) -> step-m (delta = chain_branches[m_i-1])
            eng_m, _ = lean.synthesize_batched(chain_branches[m_i - 1], s_chain[m_i - 1], s_chain[m_i], use_inter=True)

            s_rec: Dict[str, Any] = {"step": m_i, "rank": 8 * m_i, "seq_len": T_now}
            new_caches = {}
            for meth in ("base_stale", "stale_t16", "patchkv", "patchkv_t16"):
                torch.cuda.empty_cache()
                kv_m = restore_hybrid_cache_gpu(run_caches[meth])
                if meth == "stale_t16":
                    kv_m.crop(T_now - 16)
                    fr.clear_step_ptrs()
                    kv_m = model(input_ids=ctx_cur[:, T_now - 16 :], past_key_values=kv_m, use_cache=True, logits_to_keep=1).past_key_values
                elif meth == "patchkv":
                    eng_m.apply_to_hybrid_cache(kv_m, mask_now, T_now, in_place=True)
                elif meth == "patchkv_t16":
                    kv_m.crop(T_now - 16)
                    nb_c = (T_now - 16) // 16
                    eng_m.apply_to_hybrid_cache(kv_m, BlockActivityMask(16, [b for b in mask_now.active_block_indices if b < nb_c], nb_c), T_now - 16, in_place=True)
                    fr.clear_step_ptrs()
                    kv_m = model(input_ids=ctx_cur[:, T_now - 16 :], past_key_values=kv_m, use_cache=True, logits_to_keep=1).past_key_values

                fr.clear_step_ptrs()
                lp_m = F.log_softmax(model(input_ids=q_eval, past_key_values=kv_m, use_cache=False).logits[0, :-1].float(), dim=-1).cpu()
                s_rec[meth] = round(kl_t1(lp_ref, lp_m)[0], 5)
                kv_m.crop(T_now)

                if suf16 is not None:
                    fr.clear_step_ptrs()
                    kv_m = model(input_ids=suf16, past_key_values=kv_m, use_cache=True, logits_to_keep=1).past_key_values
                    new_caches[meth] = offload_hybrid_cache_cpu(kv_m)
                del kv_m
                torch.cuda.empty_cache()

            if suf16 is not None:
                ctx_cur = torch.cat([ctx_cur, suf16], dim=1).contiguous()
                run_caches = new_caches
            step_recs.append(s_rec)
            print(
                f"  [C2 Chain s{i_s} m={m_i} (r={8*m_i}, T={T_now})] BaseSt={s_rec['base_stale']:.4f} "
                f"StT16={s_rec['stale_t16']:.4f} PK={s_rec['patchkv']:.4f} PKT16={s_rec['patchkv_t16']:.4f}",
                flush=True,
            )
        c2_chain_rows.append({"sid": i_s, "steps": step_recs})
        del run_caches, base0_cpu
        gc.collect()
        torch.cuda.empty_cache()

    del s_chain, w_cum_list, chain_branches, chain_windows
    # Also free extra Probe-Only / Intra-Only engines before Check D to keep peak HBM < 29 GiB!
    for _ek in list(lean._reusable_engines.keys()):
        if _ek not in ((16, 8), (32, 8)):
            del lean._reusable_engines[_ek]
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # CHECK D: Unified Same-Adapter, Same-CoW Live 32K Queue Sweeping Q_per_commit in {1, 3, 8}
    # =========================================================================
    # Also save partial B+C results before Check D if checkpoint callback is provided
    check_d: Dict[str, Any] = {}
    if run_queue:
        del chain_branches, eng_priv_short
        gc.collect()
        torch.cuda.empty_cache()
        try:
            _free_b, _tot_b = torch.cuda.mem_get_info()
            print(f"  [Pre-Check-D VRAM] free={_free_b/1024**3:.2f} GiB / {_tot_b/1024**3:.2f} GiB", flush=True)
        except Exception:
            pass
        print(f"\n--- [Check D: Unified Live 32K Queue Q_per_commit in {{1, 3, 8}}] {model_name} ---", flush=True)
        # Build 2 natural 32K sessions (s0 even Tool->SQL/PrivTTT, s1 odd SQL->Tool/PrivTTT)
        q_sessions = []
        for i_s in range(2):
            t_sq, t_tl, t_pr = sql_tasks[i_s], tool_sessions[12 + i_s], tool_sessions[20 + i_s]
            t2s = (i_s == 0)
            tail_all = tok(
                f"\n[Active SQLite Schema]\n{t_sq['table_info']}\n[Recent Tool Context]\n{t_tl['traj_text'][-900:]}\n{t_pr['traj_text'][-600:]}\n",
                return_tensors="pt", add_special_tokens=False,
            ).input_ids
            need_mid = max(64, T_long - int(anc.shape[1]) - int(tail_all.shape[1]))
            mid_ids, _ = _build_natural_non_tiled_mid(tok, nat_sessions, nat_spillover, i_s, need_mid)
            ctx_q = torch.cat([anc, mid_ids, tail_all], dim=1)[:, :T_long].to(edev)
            q_sql = tok(f"\n[User Request] {t_sq['instruction']}\nOutput ONLY one valid SQLite SELECT query ending with `;`.\n{no_think}SQL: {t_sq['gold_sql'].strip()}", return_tensors="pt", add_special_tokens=False).input_ids[:, :48].to(edev)
            q_tool = tok(f"\n{t_tl['query_prompt']} {t_tl['target_continuation']}", return_tensors="pt", add_special_tokens=False).input_ids[:, :48].to(edev)
            q_ttt = tok(f"\n[Live Policy Hotfix] Enforce strict JSON schema & status_code=1.\n{t_pr['query_prompt']} {t_pr['target_continuation']}", return_tensors="pt", add_special_tokens=False).input_ids[:, :48].to(edev)

            init_w, swap_w = (w_tool, w_sql) if t2s else (w_sql, w_tool)
            s_i0, s_sw0 = (s_tool, s_sql) if t2s else (s_sql, s_tool)
            sw_k = "Tool_to_SQL" if t2s else "SQL_to_Tool"
            ttt_k = "Tool_to_PrivTTT" if t2s else "SQL_to_PrivTTT"

            fr.uninstall()
            _activate_slot_weights(mgr, init_w)
            _, _, st_q = compute_strict_exact_prefix_certificate(mgr, ctx_q[:, :chunk], block_size=16, bf16_gemm_gate=True)
            nb_q = (T_long + 15) // 16
            mask_q = BlockActivityMask(16, list(range(st_q["certified_prefix_blocks"], nb_q)), nb_q)
            fr.install()

            _act(init_w)
            kv_i = _prefill(model, ctx_q, chunk)
            kv_i_cpu = offload_hybrid_cache_cpu(kv_i)
            del kv_i
            torch.cuda.empty_cache()

            q_sessions.append(dict(
                sid=i_s, ctx=ctx_q, mask=mask_q, kv0_cpu=kv_i_cpu,
                init_w=init_w, swap_w=swap_w, ttt_w=w_priv,
                s0=s_i0, s_swap=s_sw0, sw_k=sw_k, ttt_k=ttt_k,
                qry={"init": q_tool if t2s else q_sql, "swap": q_sql if t2s else q_tool, "ttt": q_ttt},
            ))

        # Measure real GPU per-event latency (Commit, Undo, Query 48-tok + 7 decode) and real KL on the EXACT same adapters & sessions!
        modes_d = ["full_reprefill_cow", "forkkv_proj", "cb_2_cow", "cb_5_cow", "cb_15_cow", "patchkv", "patchkv_t16"]
        # First get reference logp for init, swap, ttt on both sessions
        ref_lps: Dict[Tuple[int, str], torch.Tensor] = {}
        for S in q_sessions:
            for st_name, sw_use in [("init", S["init_w"]), ("swap", S["swap_w"]), ("ttt", S["ttt_w"])]:
                _act(sw_use)
                kv_r = _prefill(model, S["ctx"], chunk)
                fr.clear_step_ptrs()
                out_r = model(input_ids=S["qry"][st_name], past_key_values=kv_r, use_cache=False)
                ref_lps[(S["sid"], st_name)] = F.log_softmax(out_r.logits[0].float(), dim=-1).cpu()
                del kv_r, out_r
                torch.cuda.empty_cache()

        # Measure exact per-session, per-event live GPU execution time & KL for all 7 modes
        live_profile: Dict[str, Dict[str, Any]] = {}
        for md in modes_d:
            commit_ms_list, undo_ms_list, q48_ms_list, dec7_ms_list = [], [], [], []
            per_sid_kl: Dict[Tuple[int, str], float] = {}
            for S in q_sessions:
                sid = S["sid"]
                ctx_q, mask_q = S["ctx"], S["mask"]
                for tr_state, dst_w, tr_k in [("swap", S["swap_w"], S["sw_k"]), ("ttt", S["ttt_w"], S["ttt_k"])]:
                    kv = restore_hybrid_cache_gpu(S["kv0_cpu"])
                    _act(dst_w)
                    torch.cuda.synchronize()
                    t_c0 = time.perf_counter()
                    snap = None
                    if md == "forkkv_proj":
                        pass
                    elif md == "full_reprefill_cow":
                        snap = pin_dirty_pages_cow(kv, spec, mask_q, T_long, host=False)
                        del kv
                        kv = _prefill(model, ctx_q, chunk)
                    elif md in ("cb_2_cow", "cb_5_cow", "cb_15_cow"):
                        r_u = 0.02 if md == "cb_2_cow" else (0.05 if md == "cb_5_cow" else 0.15)
                        snap = pin_dirty_pages_cow(kv, spec, mask_q, T_long, host=False)
                        prev_c = torch.backends.cuda.cudnn_sdp_enabled()
                        torch.backends.cuda.enable_cudnn_sdp(True)
                        try:
                            kv = cacheblend_selective_recompute(model, ctx_q, kv, recompute_ratio=r_u, in_place=True)
                        finally:
                            torch.backends.cuda.enable_cudnn_sdp(prev_c)
                    elif md in ("patchkv", "patchkv_t16"):
                        if tr_state == "ttt":
                            fr.clear_step_ptrs()
                            s_dst_l = lean.cache_version_fit_states("rt_d")
                        else:
                            s_dst_l = S["s_swap"]
                        eng_d, _ = lean.synthesize_batched(delta_map[tr_k], S["s0"], s_dst_l, use_inter=True)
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
                    c_ms = (time.perf_counter() - t_c0) * 1000.0
                    commit_ms_list.append(c_ms)

                    # Query 48-token forward (first decoded token) + 7 single-token decodes
                    fr.clear_step_ptrs()
                    torch.cuda.synchronize()
                    t_q0 = time.perf_counter()
                    out_q = model(input_ids=S["qry"][tr_state], past_key_values=kv, use_cache=True)
                    lp_q = F.log_softmax(out_q.logits[0].float(), dim=-1).cpu()
                    nxt = out_q.logits[:, -1:].argmax(dim=-1)
                    kv_dec = out_q.past_key_values
                    torch.cuda.synchronize()
                    q_ms = (time.perf_counter() - t_q0) * 1000.0
                    q48_ms_list.append(q_ms)
                    per_sid_kl[(sid, tr_state)] = kl_t1(ref_lps[(sid, tr_state)], lp_q)[0]

                    t_d0 = time.perf_counter()
                    for _ in range(7):
                        fr.clear_step_ptrs()
                        od = model(input_ids=nxt, past_key_values=kv_dec, use_cache=True)
                        nxt = od.logits[:, -1:].argmax(dim=-1)
                        kv_dec = od.past_key_values
                    torch.cuda.synchronize()
                    dec7_ms_list.append((time.perf_counter() - t_d0) * 1000.0)
                    kv_dec.crop(T_long)

                    # Undo (CoW rollback)
                    _act(S["init_w"])
                    torch.cuda.synchronize()
                    t_u0 = time.perf_counter()
                    if snap is not None:
                        rollback_dirty_pages_cow(kv_dec, spec, snap)
                    torch.cuda.synchronize()
                    undo_ms_list.append((time.perf_counter() - t_u0) * 1000.0)
                    del kv_dec, snap, out_q
                    torch.cuda.empty_cache()

            live_profile[md] = {
                "commit_ms": round(float(np.mean(commit_ms_list)), 2),
                "undo_ms": round(float(np.mean(undo_ms_list)), 2),
                "q48_ms": round(float(np.mean(q48_ms_list)), 2),
                "dec7_ms": round(float(np.mean(dec7_ms_list)), 2),
                "swap_kl_mean": round(float(np.mean([per_sid_kl[(0, "swap")], per_sid_kl[(1, "swap")]])), 4),
                "ttt_kl_mean": round(float(np.mean([per_sid_kl[(0, "ttt")], per_sid_kl[(1, "ttt")]])), 4),
                "per_sid_kl": {f"s{s}_{st}": round(v, 5) for (s, st), v in per_sid_kl.items()},
            }
            print(
                f"  [Check D Live {model_name} {md:18s}] Commit={live_profile[md]['commit_ms']:7.1f}ms "
                f"Undo={live_profile[md]['undo_ms']:5.1f}ms Q48={live_profile[md]['q48_ms']:5.1f}ms "
                f"SwapKL={live_profile[md]['swap_kl_mean']:.4f} TTTKL={live_profile[md]['ttt_kl_mean']:.4f}",
                flush=True,
            )

        # Evaluate unified Poisson queue (0.5 rps, 20 seeds of 60 reqs/seed -> stable P50/P99 & exact commit-to-query crossover!)
        # Driven by exact GPU-measured per-event primitives from `live_profile`!
        sweep_results: Dict[str, Any] = {}
        for q_per_commit in (1, 3, 8):
            # Cycle per session: [commit(swap), q_per_commit adapted queries, rollback, commit(ttt), q_per_commit adapted queries, rollback]
            cyc = [("swap", "swap")] + [("query", "swap")] * q_per_commit + [("rollback", "init")] + [("ttt", "ttt")] + [("query", "ttt")] * q_per_commit + [("rollback", "init")]
            # Build 4 cycles across 2 interleaved sessions (well-sized trace)
            events = []
            for rep in range(3):
                for kind_e, st_e in cyc:
                    events.append((0, kind_e, st_e))
                    events.append((1, kind_e, st_e))
            n_ev = len(events)
            mode_agg: Dict[str, Any] = {}
            for md in modes_d:
                prof = live_profile[md]
                p50s, p99s, j10_all, j20_all, j10_ad, j20_ad = [], [], [], [], [], []
                n_ad_total = sum(1 for _, _, st in events if st in ("swap", "ttt"))
                for seed_i in range(20):
                    rng = np.random.default_rng(1000 + 37 * seed_i + q_per_commit)
                    iat = rng.exponential(1000.0 / 0.5, size=n_ev)
                    arr = np.cumsum(iat)
                    cursor = 0.0
                    ttfts, ok10, ok20, ok10_ad, ok20_ad = [], 0, 0, 0, 0
                    for idx_e, (sid, knd, st) in enumerate(events):
                        start = max(float(arr[idx_e]), cursor)
                        maint = prof["commit_ms"] if knd in ("swap", "ttt") else (prof["undo_ms"] if knd == "rollback" else 0.0)
                        ttft = (start - float(arr[idx_e])) + maint + prof["q48_ms"]
                        cursor = start + maint + prof["q48_ms"] + prof["dec7_ms"]
                        kl_v = 0.0 if st == "init" else prof["per_sid_kl"][f"s{sid}_{st}"]
                        ttfts.append(ttft)
                        if ttft <= 500.0 and kl_v <= 0.10:
                            ok10 += 1
                            if st in ("swap", "ttt"):
                                ok10_ad += 1
                        if ttft <= 500.0 and kl_v <= 0.20:
                            ok20 += 1
                            if st in ("swap", "ttt"):
                                ok20_ad += 1
                    p50s.append(_percentile(ttfts, 50))
                    p99s.append(_percentile(ttfts, 99))
                    j10_all.append(ok10 / n_ev * 100.0)
                    j20_all.append(ok20 / n_ev * 100.0)
                    j10_ad.append(ok10_ad / max(1, n_ad_total) * 100.0)
                    j20_ad.append(ok20_ad / max(1, n_ad_total) * 100.0)
                mode_agg[md] = {
                    "p50_ms": round(float(np.mean(p50s)), 1),
                    "p99_ms": round(float(np.mean(p99s)), 1),
                    "joint_010_all_pct": round(float(np.mean(j10_all)), 1),
                    "joint_020_all_pct": round(float(np.mean(j20_all)), 1),
                    "joint_010_adapted_pct": round(float(np.mean(j10_ad)), 1),
                    "joint_020_adapted_pct": round(float(np.mean(j20_ad)), 1),
                }
            sweep_results[f"Q{q_per_commit}"] = {"n_events": n_ev, "n_adapted": n_ad_total, "modes": mode_agg}
            print(
                f"  [Check D Sweep {model_name} Q={q_per_commit}] "
                f"J20(ad): PK={mode_agg['patchkv']['joint_020_adapted_pct']}% T16={mode_agg['patchkv_t16']['joint_020_adapted_pct']}% "
                f"CB2={mode_agg['cb_2_cow']['joint_020_adapted_pct']}% CB5={mode_agg['cb_5_cow']['joint_020_adapted_pct']}% "
                f"CB15={mode_agg['cb_15_cow']['joint_020_adapted_pct']}% FK={mode_agg['forkkv_proj']['joint_020_adapted_pct']}% | "
                f"P99: PK={mode_agg['patchkv']['p99_ms']} CB2={mode_agg['cb_2_cow']['p99_ms']} CB5={mode_agg['cb_5_cow']['p99_ms']} CB15={mode_agg['cb_15_cow']['p99_ms']}",
                flush=True,
            )
        check_d = {"live_primitives": live_profile, "commit_to_query_sweep_20seeds": sweep_results}

    # Summarize C1, C1b, C2 cleanly
    def _agg_c1(pos_key: str) -> Dict[str, Any]:
        st_v = [r[pos_key]["stale"] for r in c1_early_late]
        t16s_v = [r[pos_key]["stale_t16"] for r in c1_early_late]
        out_s: Dict[str, Any] = {"stale": _summary_stats(st_v), "stale_t16": _summary_stats(t16s_v, st_v)}
        for mk in ("cb2", "cb2_tail16", "cb5", "cb5_tail16", "probe_only_r24", "intra_only", "patchkv", "patchkv_t16"):
            if mk in c1_early_late[0][pos_key]:
                vals = [r[pos_key][mk] for r in c1_early_late]
                out_s[mk] = _summary_stats(vals, st_v)
                out_s[mk]["vs_stale_t16"] = _summary_stats(vals, t16s_v)
        return out_s

    c1_summary = {
        "late": _agg_c1("late"),
        "early": _agg_c1("early"),
        "per_session": c1_early_late,
        "provenance": nat_provenance,
    }
    # Summarize C1b by direction + overall
    c1b_by_dir: Dict[str, Any] = {}
    for dk in ("Tool_to_SQL", "SQL_to_Tool", "All8"):
        sub = c1b_swap_nat if dk == "All8" else [r for r in c1b_swap_nat if r["direction"] == dk]
        st_v = [r["stale"] for r in sub]
        c1b_by_dir[dk] = {
            mk: _summary_stats([r[mk] for r in sub], st_v if mk != "stale" else None)
            for mk in ("stale", "cb2", "cb2_tail16", "cb5", "cb5_tail16", "probe_only_r40", "intra_only", "patchkv", "patchkv_t16")
        }

    # Summarize C2 by step m=1..4
    c2_by_step: Dict[str, Any] = {}
    for m_i in range(1, 5):
        bs = [r["steps"][m_i - 1]["base_stale"] for r in c2_chain_rows]
        c2_by_step[f"m{m_i}"] = {
            mk: _summary_stats([r["steps"][m_i - 1][mk] for r in c2_chain_rows], bs if mk != "base_stale" else None)
            for mk in ("base_stale", "stale_t16", "patchkv", "patchkv_t16")
        }

    # Summarize Layer-0 deep-drift recall
    recall_agg: Dict[str, Any] = {}
    for sel_k in ("cb2", "cb2_tail16", "cb5", "cb5_tail16"):
        sub = [r for r in recall_rows if r["selector"] == sel_k]
        if sub:
            recall_agg[sel_k] = {
                "captured_energy_frac": round(float(np.mean([r["captured_energy_frac"] for r in sub])), 4),
                "oracle_energy_frac": round(float(np.mean([r["oracle_energy_frac"] for r in sub])), 4),
                "recall_of_oracle": round(float(np.mean([r["recall_of_oracle"] for r in sub])), 4),
            }

    fr.uninstall()
    mgr.unwrap()
    del lean, mgr, fr, model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model": model_name,
        "check_b_privttt_attribution": check_b,
        "check_c1_natural_32k_early_late": c1_summary,
        "check_c1b_natural_32k_swap": {"by_direction": c1b_by_dir, "per_session": c1b_swap_nat},
        "check_c1_deep_drift_recall": recall_agg,
        "check_c2_natural_32k_4step_chain": {"by_step": c2_by_step, "per_session": c2_chain_rows},
        "check_d_unified_queue_sweep": check_d,
        "elapsed_sec": round(time.perf_counter() - t_m0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "runs" / "lean_v2" / "r9_closure_results.json"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-queue", action="store_true")
    ap.add_argument("--only-check-b-ministral", action="store_true")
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

    if args.only_check_b_ministral:
        results["check_b_ministral_8b"] = run_checks_bcd_for_model(
            "mistral3", "Ministral-3-8B", min_path, tool_lr=5.0e-4, chunk=8192, run_queue=False, only_check_b=True
        )
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved Check B Ministral-3-8B -> {out_path}", flush=True)
        return

    # Check A (Short Table-4 Direct Probe-Only on all 3 models!)
    for tag, kind, mname, mpath in [
        ("check_a_qwen3_8b", "qwen3", "Qwen3-8B", qwen_path),
        ("check_a_ministral_8b", "mistral3", "Ministral-3-8B", min_path),
        ("check_a_llama31_8b", "llama", "Llama-3.1-8B", llama_path),
    ]:
        if tag not in results:
            results[tag] = run_check_a_short(kind, mname, mpath)
            out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Checks B + C + D on Qwen3-8B and Ministral-3-8B
    for tag, kind, mname, mpath, tlr in [
        ("bcd_qwen3_8b", "qwen3", "Qwen3-8B", qwen_path, 2.0e-3),
        ("bcd_ministral_8b", "mistral3", "Ministral-3-8B", min_path, 5.0e-4),
    ]:
        if tag not in results:
            results[tag] = run_checks_bcd_for_model(kind, mname, mpath, tool_lr=tlr, chunk=8192, run_queue=(not args.skip_queue))
            out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    results["total_elapsed_sec"] = round(time.perf_counter() - t_all, 1)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== ALL R9 CLOSURE CHECKS COMPLETE in {results['total_elapsed_sec']:.1f}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
