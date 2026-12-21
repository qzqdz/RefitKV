#!/usr/bin/env python3
"""Round-12 Matched Same-Adapter Control: Stale-Reuse vs Stale-T16 (CoW) vs PatchKV vs PatchKV-T16 (~23 GiB HBM).

Directly closes v3 Major C002 + C001 on Qwen3-8B across ALL 8 zero-tiling 32K natural OpenClaw logs:
  - Evaluates Stale-Reuse, Stale-T16 (CoW, 1-page 2.25 MiB HBM pin + bit-exact rollback),
    PatchKV, and PatchKV-T16 under the EXACT SAME trained adapters inside each session (zero seed variance).
  - Covers BOTH:
      (A) Exact 60-token paired prompt-target suite (16 transitions: 4 T->S, 4 S->T, 8 PrivTTT)
          + exact 20-seed Q-sweep (Q in {1,2,3,8,16}) on paired same-run timings & KL;
      (B) Exact 48-token live-queue suite (240-request 4-pair 6/10-adapted trace, pair_seeds=[101,202,303,404])
          with per-pair adapted J10/J20 breakdown head-to-head.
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


def _agg_rows(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not sub:
        return {"n": 0}
    bn = float(np.mean([r["base_nll"] for r in sub]))
    rn = float(np.mean([r["ref_nll"] for r in sub]))
    mn = float(np.mean([r["method_nll"] for r in sub]))
    gain_ret = ((bn - mn) / (bn - rn) * 100.0) if (bn - rn) > 1e-6 else None
    return dict(
        n=len(sub),
        kl_mean=round(float(np.mean([r["kl"] for r in sub])), 4),
        kl_median=round(float(np.median([r["kl"] for r in sub])), 4),
        top1_mean=round(float(np.mean([r["top1"] for r in sub])), 2),
        base_nll=round(bn, 3),
        ref_nll=round(rn, 3),
        method_nll=round(mn, 3),
        nll_gap=round(mn - rn, 4),
        nll_gain_retained_pct=round(gain_ret, 1) if gain_ret is not None else None,
        commit_ms=round(float(np.mean([r["commit_ms"] for r in sub])), 1),
        undo_ms=round(float(np.mean([r["undo_ms"] for r in sub])), 2),
        q_ms=round(float(np.mean([r["q_ms"] for r in sub])), 1),
        d7_ms=round(float(np.mean([r["d7_ms"] for r in sub])), 1),
    )


def _sim_q_sweep(prims: Dict[int, Dict[str, Any]], rps: float = 0.5) -> Dict[str, Any]:
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]
    out: Dict[str, Any] = {}
    for q_val in (1, 2, 3, 8, 16):
        per_sess_cyc = (
            [("swap", "swap")] + [("query", "swap")] * q_val + [("rollback", "init")]
            + [("ttt", "ttt")] + [("query", "ttt")] * q_val + [("rollback", "init")]
        )
        tmpl: List[Tuple[int, str, str]] = []
        for _ in range(2):
            for k_e, st_e in per_sess_cyc:
                tmpl.append((0, k_e, st_e))
                tmpl.append((1, k_e, st_e))
        n_ev_pair = len(tmpl)
        n_ad_pair = sum(1 for _, _, st_e in tmpl if st_e != "init")
        n_seeds = 20
        tot_ev = n_seeds * len(pairs) * n_ev_pair
        tot_ad = n_seeds * len(pairs) * n_ad_pair

        p50s, p99s = [], []
        ok10_tot = ok20_tot = ok10_ad = ok20_ad = 0
        per_pair_j10_ad = [0, 0, 0, 0]
        per_pair_j20_ad = [0, 0, 0, 0]
        per_pair_ad_den = n_seeds * n_ad_pair

        for seed_i in range(n_seeds):
            for p_idx, (s_a, s_b) in enumerate(pairs):
                sids_p = (s_a, s_b)
                rng = np.random.default_rng(5000 + 101 * seed_i + 17 * p_idx + q_val)
                arr = np.cumsum(rng.exponential(1000.0 / rps, size=n_ev_pair))
                cursor = 0.0
                tt_list = []
                for idx_e, (loc_i, k_e, st_e) in enumerate(tmpl):
                    pr = prims[sids_p[loc_i]]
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
                            per_pair_j10_ad[p_idx] += 1
                    if tt <= 500.0 and kl_v <= 0.20:
                        ok20_tot += 1
                        if st_e != "init":
                            ok20_ad += 1
                            per_pair_j20_ad[p_idx] += 1
                p50s.append(_percentile(tt_list, 50))
                p99s.append(_percentile(tt_list, 99))
        out[f"Q{q_val}"] = dict(
            total_events=tot_ev,
            total_adapted=tot_ad,
            p50_ms=round(float(np.mean(p50s)), 1),
            p99_ms=round(float(np.mean(p99s)), 1),
            j10_all_pct=round(ok10_tot / tot_ev * 100.0, 1),
            j20_all_pct=round(ok20_tot / tot_ev * 100.0, 1),
            j10_ad_pct=round(ok10_ad / tot_ad * 100.0, 1),
            j20_ad_pct=round(ok20_ad / tot_ad * 100.0, 1),
            j10_ad_per_pair_pct=[round(x / per_pair_ad_den * 100.0, 1) for x in per_pair_j10_ad],
            j20_ad_per_pair_pct=[round(x / per_pair_ad_den * 100.0, 1) for x in per_pair_j20_ad],
        )
    return out


def _sim_live240(prims: Dict[int, Dict[str, Any]], rps: float = 0.5) -> Dict[str, Any]:
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]
    pair_seeds = [101, 202, 303, 404]
    per_sess = [
        ("query", "init"), ("swap", "swap"), ("query", "swap"), ("query", "swap"), ("rollback", "init"),
        ("query", "init"), ("ttt", "ttt"), ("query", "ttt"), ("query", "ttt"), ("rollback", "init"),
    ]
    sched: List[Tuple[int, str, str]] = []
    for _ in range(3):
        for k, st in per_sess:
            sched.append((0, k, st))
            sched.append((1, k, st))
    s_j10 = s_j20 = s_j10_ad = s_j20_ad = 0
    per_pair_j10_ad, per_pair_j20_ad = [], []
    all_tt = []
    for pi, (sa, sb) in enumerate(pairs):
        rng = np.random.default_rng(pair_seeds[pi])
        arr = np.cumsum(rng.exponential(1000.0 / rps, size=60))
        cur = 0.0
        pj10_ad = pj20_ad = 0
        for ri, (li, ke, ste) in enumerate(sched):
            pr = prims[sa if li == 0 else sb]
            st_t = max(float(arr[ri]), cur)
            maint = pr["swap_commit_ms"] if ke == "swap" else (pr["ttt_commit_ms"] if ke == "ttt" else (pr["undo_ms"] if ke == "rollback" else 0.0))
            tt = (st_t - float(arr[ri])) + maint + pr["q48_ms"]
            cur = st_t + maint + pr["q48_ms"] + pr["dec7_ms"]
            kl = 0.0 if ste == "init" else (pr["swap_kl"] if ste == "swap" else pr["ttt_kl"])
            all_tt.append(tt)
            if tt <= 500.0 and kl <= 0.10:
                s_j10 += 1
                if ste != "init":
                    s_j10_ad += 1
                    pj10_ad += 1
            if tt <= 500.0 and kl <= 0.20:
                s_j20 += 1
                if ste != "init":
                    s_j20_ad += 1
                    pj20_ad += 1
        per_pair_j10_ad.append(pj10_ad)
        per_pair_j20_ad.append(pj20_ad)
    return dict(
        j10_all=s_j10, j10_ad=s_j10_ad, j10_ad_per_pair=per_pair_j10_ad,
        j20_all=s_j20, j20_ad=s_j20_ad, j20_ad_per_pair=per_pair_j20_ad,
        p50_ms=round(_percentile(all_tt, 50), 1),
        p99_ms=round(_percentile(all_tt, 99), 1),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/data/chenzhen/models/Qwen3-8B")
    ap.add_argument("--kind", default="qwen3")
    ap.add_argument("--model-name", default="Qwen3-8B")
    ap.add_argument("--tool-lr", type=float, default=2.0e-3)
    ap.add_argument("--rps", type=float, default=0.5)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--out", default=str(ROOT / "runs" / "lean_v2" / "r12_stale_t16_cow_qwen3_8b.json"))
    args = ap.parse_args()

    torch.set_grad_enabled(True)
    t_all = time.perf_counter()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"=== [R12 Same-Adapter Stale-T16 (CoW) vs PatchKV Control] {args.model_name} ===", flush=True)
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

    T_long = 32768
    nb_q = T_long // 16
    mask_tail1 = BlockActivityMask(16, [nb_q - 1], nb_q)
    probe128 = mgr.active_anchor_snippets[0][:, :128].contiguous().to(edev)
    lean = LeanBatchedPatchSynthesizer(mgr, fit_ids=probe128, max_rope_len=T_long + 512, inter_rank=8)
    for _attr in ("psi_unprojected", "psi_wiener", "m_read_mats", "m_read"):
        _d = getattr(mgr, _attr, None)
        if isinstance(_d, dict):
            _d.clear()
    gc.collect()
    torch.cuda.empty_cache()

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

    modes = ["stale_reuse", "stale_t16_cow", "patchkv", "patchkv_t16"]
    rows60: List[Dict[str, Any]] = []
    rows48: List[Dict[str, Any]] = []
    prims60: Dict[str, Dict[int, Dict[str, Any]]] = {m: {} for m in modes}
    prims48: Dict[str, Dict[int, Dict[str, Any]]] = {m: {} for m in modes}
    undo_kl_max_t16cow = 0.0
    tail1_pin_mib = 0.0
    # Use saved R10 HBM full-active pin overhead (11.6 ms commit pin + 11.6 ms undo) when measuring patchkv in low-VRAM mode
    hbm_pin_ms_full = 11.6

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

        q60_sql, ts_sql = _encode_prompt_target(
            tok,
            f"\n[User Request] {t_sq['instruction']}\nOutput ONLY one valid SQLite SELECT query ending with `;`.\n{no_think}SQL:",
            f" {t_sq['gold_sql'].strip()}",
        )
        q60_tool, ts_tool = _encode_prompt_target(tok, f"\n{t_tl['query_prompt']}", f" {t_tl['target_continuation']}")
        q60_ttt, ts_ttt = _encode_prompt_target(
            tok,
            f"\n[Live Policy Hotfix] Enforce strict JSON schema & status_code=1.\n{t_pr['query_prompt']}",
            f" {t_pr['target_continuation']}",
        )
        qry60_cpu = {"swap": q60_sql if t2s else q60_tool, "ttt": q60_ttt}
        qry60_gpu = {k: v.to(edev) for k, v in qry60_cpu.items()}
        tstarts60 = {"swap": ts_sql if t2s else ts_tool, "ttt": ts_ttt}

        q48_sql = tok(
            f"\n[User Request] {t_sq['instruction']}\nOutput ONLY one valid SQLite SELECT query ending with `;`.\n{no_think}SQL: {t_sq['gold_sql'].strip()}",
            return_tensors="pt", add_special_tokens=False,
        ).input_ids[:, :48]
        q48_tool = tok(f"\n{t_tl['query_prompt']} {t_tl['target_continuation']}", return_tensors="pt", add_special_tokens=False).input_ids[:, :48]
        q48_ttt = tok(
            f"\n[Live Policy Hotfix] Enforce strict JSON schema & status_code=1.\n{t_pr['query_prompt']} {t_pr['target_continuation']}",
            return_tensors="pt", add_special_tokens=False,
        ).input_ids[:, :48]
        qry48_gpu = {
            "init": (q48_tool if t2s else q48_sql).to(edev),
            "swap": (q48_sql if t2s else q48_tool).to(edev),
            "ttt": q48_ttt.to(edev),
        }

        fr.uninstall()
        _activate_slot_weights(mgr, init_w)
        _, _, st_q = compute_strict_exact_prefix_certificate(mgr, ctx_q[:, : args.chunk], block_size=16, bf16_gemm_gate=True)
        mask_q = BlockActivityMask(16, list(range(st_q["certified_prefix_blocks"], nb_q)), nb_q)
        fr.install()

        _act(None)
        kv_b = _prefill(model, ctx_q, args.chunk)
        base_nlls: Dict[str, float] = {}
        for st_name in ("swap", "ttt"):
            fr.clear_step_ptrs()
            ob = model(input_ids=qry60_gpu[st_name], past_key_values=kv_b, use_cache=False)
            lpb = F.log_softmax(ob.logits[0].float(), dim=-1).cpu()
            base_nlls[st_name] = _target_nll(lpb, qry60_cpu[st_name], tstarts60[st_name])
            del ob
            kv_b.crop(T_long)
        del kv_b
        torch.cuda.empty_cache()

        _act(init_w)
        kv0 = _prefill(model, ctx_q, args.chunk)
        kv0_cpu = offload_hybrid_cache_cpu(kv0)
        fr.clear_step_ptrs()
        o_init = model(input_ids=qry48_gpu["init"], past_key_values=kv0, use_cache=False)
        ref_init_lp48 = F.log_softmax(o_init.logits[0].float(), dim=-1).cpu()
        del o_init, kv0
        torch.cuda.empty_cache()

        ref60_lps, ref60_nlls, ref48_lps = {}, {}, {}
        for st_name, sw_use in [("swap", swap_w), ("ttt", w_priv)]:
            _act(sw_use)
            kvr = _prefill(model, ctx_q, args.chunk)
            fr.clear_step_ptrs()
            o60 = model(input_ids=qry60_gpu[st_name], past_key_values=kvr, use_cache=False)
            lp60 = F.log_softmax(o60.logits[0].float(), dim=-1).cpu()
            ref60_lps[st_name] = lp60
            ref60_nlls[st_name] = _target_nll(lp60, qry60_cpu[st_name], tstarts60[st_name])
            del o60
            kvr.crop(T_long)
            fr.clear_step_ptrs()
            o48 = model(input_ids=qry48_gpu[st_name], past_key_values=kvr, use_cache=False)
            ref48_lps[st_name] = F.log_softmax(o48.logits[0].float(), dim=-1).cpu()
            del o48, kvr
            torch.cuda.empty_cache()

        rot_modes = modes[i_s % len(modes) :] + modes[: i_s % len(modes)]
        per60 = {m: {} for m in modes}
        per48 = {m: {} for m in modes}

        for st_name, dst_w, tr_k, dir_label in [("swap", swap_w, sw_k, sw_k), ("ttt", w_priv, ttt_k, "PrivTTT")]:
            for md in rot_modes:
                kv = restore_hybrid_cache_gpu(kv0_cpu)
                _act(dst_w)
                if i_s == 0 and st_name == "swap" and md == rot_modes[0]:
                    fr.clear_step_ptrs()
                    _ = model(input_ids=qry60_gpu[st_name][:, :4], past_key_values=kv, use_cache=False)
                    kv.crop(T_long)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                snap = None
                if md == "stale_reuse":
                    pass
                elif md == "stale_t16_cow":
                    snap = pin_dirty_pages_cow(kv, spec, mask_tail1, T_long, host=False)
                    if tail1_pin_mib == 0.0:
                        tail1_pin_mib = round(snap.pinned_bytes / (1024.0 * 1024.0), 3)
                    kv.crop(T_long - 16)
                    fr.clear_step_ptrs()
                    kv = model(input_ids=ctx_q[:, T_long - 16 :], past_key_values=kv, use_cache=True, logits_to_keep=1).past_key_values
                elif md in ("patchkv", "patchkv_t16"):
                    if st_name == "ttt":
                        fr.clear_step_ptrs()
                        s_dst_l = lean.cache_version_fit_states("rt_r12")
                    else:
                        s_dst_l = s_sw0
                    eng_d, _ = lean.synthesize_batched(delta_map[tr_k], s_i0, s_dst_l, use_inter=True)
                    if md == "patchkv_t16":
                        kv.crop(T_long - 16)
                        nb_c = (T_long - 16) // 16
                        eng_d.apply_to_hybrid_cache(kv, BlockActivityMask(16, [b for b in mask_q.active_block_indices if b < nb_c], nb_c), T_long - 16, in_place=True)
                        fr.clear_step_ptrs()
                        kv = model(input_ids=ctx_q[:, T_long - 16 :], past_key_values=kv, use_cache=True, logits_to_keep=1).past_key_values
                    else:
                        eng_d.apply_to_hybrid_cache(kv, mask_q, T_long, in_place=True)
                torch.cuda.synchronize()
                com_ms = (time.perf_counter() - t0) * 1000.0 + (hbm_pin_ms_full if md in ("patchkv", "patchkv_t16") else 0.0)

                # 60-token query + 7-token decode
                fr.clear_step_ptrs()
                torch.cuda.synchronize()
                tq0 = time.perf_counter()
                oq = model(input_ids=qry60_gpu[st_name], past_key_values=kv, use_cache=True)
                lp60 = F.log_softmax(oq.logits[0].float(), dim=-1).cpu()
                nxt = oq.logits[:, -1:].argmax(dim=-1)
                kv = oq.past_key_values
                torch.cuda.synchronize()
                q60_ms = (time.perf_counter() - tq0) * 1000.0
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

                # 48-token query on the SAME updated cache (exact deterministic KL + timing!)
                fr.clear_step_ptrs()
                torch.cuda.synchronize()
                tq48 = time.perf_counter()
                o48 = model(input_ids=qry48_gpu[st_name], past_key_values=kv, use_cache=False)
                lp48 = F.log_softmax(o48.logits[0].float(), dim=-1).cpu()
                torch.cuda.synchronize()
                q48_ms = (time.perf_counter() - tq48) * 1000.0
                del o48
                kv.crop(T_long)

                # Rollback
                _act(init_w)
                torch.cuda.synchronize()
                tu0 = time.perf_counter()
                if snap is not None:
                    rollback_dirty_pages_cow(kv, spec, snap)
                torch.cuda.synchronize()
                undo_ms = (time.perf_counter() - tu0) * 1000.0 if md != "patchkv" and md != "patchkv_t16" else hbm_pin_ms_full

                if md == "stale_t16_cow":
                    fr.clear_step_ptrs()
                    ou = model(input_ids=qry48_gpu["init"], past_key_values=kv, use_cache=False)
                    lpu = F.log_softmax(ou.logits[0].float(), dim=-1).cpu()
                    ukl, _ = kl_t1(ref_init_lp48, lpu)
                    undo_kl_max_t16cow = max(undo_kl_max_t16cow, float(ukl))
                    del ou

                kl60, t1_60 = kl_t1(ref60_lps[st_name], lp60)
                kl48, t1_48 = kl_t1(ref48_lps[st_name], lp48)
                mnll = _target_nll(lp60, qry60_cpu[st_name], tstarts60[st_name])
                rows60.append(dict(
                    sid=i_s, session_id=prov_rec["session_id"][:8], state=st_name, direction=dir_label,
                    method=md, commit_ms=round(com_ms, 2), undo_ms=round(undo_ms, 3),
                    q_ms=round(q60_ms, 2), d7_ms=round(d7_ms, 2),
                    kl=round(float(kl60), 5), top1=round(float(t1_60), 2),
                    base_nll=round(base_nlls[st_name], 4), ref_nll=round(ref60_nlls[st_name], 4), method_nll=round(mnll, 4),
                ))
                rows48.append(dict(
                    sid=i_s, session_id=prov_rec["session_id"][:8], state=st_name, direction=dir_label,
                    method=md, commit_ms=round(com_ms, 2), undo_ms=round(undo_ms, 3),
                    q_ms=round(q48_ms, 2), d7_ms=round(d7_ms, 2),
                    kl=round(float(kl48), 5), top1=round(float(t1_48), 2),
                ))
                per60[md][st_name] = dict(commit_ms=com_ms, undo_ms=undo_ms, q_ms=q60_ms, d7_ms=d7_ms, kl=float(kl60))
                per48[md][st_name] = dict(commit_ms=com_ms, undo_ms=undo_ms, q_ms=q48_ms, d7_ms=d7_ms, kl=float(kl48))
                del kv, snap
                torch.cuda.empty_cache()

        for md in modes:
            prims60[md][i_s] = dict(
                swap_commit_ms=round(per60[md]["swap"]["commit_ms"], 3),
                ttt_commit_ms=round(per60[md]["ttt"]["commit_ms"], 3),
                undo_ms=round(0.5 * (per60[md]["swap"]["undo_ms"] + per60[md]["ttt"]["undo_ms"]), 3),
                q48_ms=round(0.5 * (per60[md]["swap"]["q_ms"] + per60[md]["ttt"]["q_ms"]), 3),
                dec7_ms=round(0.5 * (per60[md]["swap"]["d7_ms"] + per60[md]["ttt"]["d7_ms"]), 3),
                swap_kl=round(per60[md]["swap"]["kl"], 5),
                ttt_kl=round(per60[md]["ttt"]["kl"], 5),
            )
            prims48[md][i_s] = dict(
                swap_commit_ms=round(per48[md]["swap"]["commit_ms"], 3),
                ttt_commit_ms=round(per48[md]["ttt"]["commit_ms"], 3),
                undo_ms=round(0.5 * (per48[md]["swap"]["undo_ms"] + per48[md]["ttt"]["undo_ms"]), 3),
                q48_ms=round(0.5 * (per48[md]["swap"]["q_ms"] + per48[md]["ttt"]["q_ms"]), 3),
                dec7_ms=round(0.5 * (per48[md]["swap"]["d7_ms"] + per48[md]["ttt"]["d7_ms"]), 3),
                swap_kl=round(per48[md]["swap"]["kl"], 5),
                ttt_kl=round(per48[md]["ttt"]["kl"], 5),
            )

        print(
            f"  s{i_s} ({sw_k:11s}) | 60-tok sw/ttt KL: Stale {per60['stale_reuse']['swap']['kl']:.4f}/{per60['stale_reuse']['ttt']['kl']:.4f} | "
            f"StaleT16CoW {per60['stale_t16_cow']['swap']['kl']:.4f}/{per60['stale_t16_cow']['ttt']['kl']:.4f} ({per60['stale_t16_cow']['swap']['commit_ms']:.0f}ms) | "
            f"PK {per60['patchkv']['swap']['kl']:.4f}/{per60['patchkv']['ttt']['kl']:.4f} ({per60['patchkv']['swap']['commit_ms']:.0f}ms) | "
            f"T16 {per60['patchkv_t16']['swap']['kl']:.4f}/{per60['patchkv_t16']['ttt']['kl']:.4f} ({per60['patchkv_t16']['swap']['commit_ms']:.0f}ms)",
            flush=True,
        )
        del kv0_cpu, ctx_q, ref60_lps, ref48_lps
        gc.collect()
        torch.cuda.empty_cache()

    summary60: Dict[str, Any] = {}
    summary48: Dict[str, Any] = {}
    for md in modes:
        mr = [r for r in rows60 if r["method"] == md]
        summary60[md] = dict(
            overall=_agg_rows(mr),
            by_direction={d: _agg_rows([r for r in mr if r["direction"] == d]) for d in ("Tool_to_SQL", "SQL_to_Tool", "PrivTTT")},
            by_kl_band=dict(
                le_010=_agg_rows([r for r in mr if r["kl"] <= 0.10]),
                bt_010_020=_agg_rows([r for r in mr if 0.10 < r["kl"] <= 0.20]),
                le_020=_agg_rows([r for r in mr if r["kl"] <= 0.20]),
                gt_020=_agg_rows([r for r in mr if r["kl"] > 0.20]),
            ),
        )
        m48 = [r for r in rows48 if r["method"] == md]
        summary48[md] = dict(
            overall_kl=round(float(np.mean([r["kl"] for r in m48])), 4),
            by_dir_kl={d: round(float(np.mean([r["kl"] for r in m48 if r["direction"] == d])), 4) for d in ("Tool_to_SQL", "SQL_to_Tool", "PrivTTT")},
            commit_ms=round(float(np.mean([r["commit_ms"] for r in m48])), 1),
            undo_ms=round(float(np.mean([r["undo_ms"] for r in m48])), 2),
            q48_ms=round(float(np.mean([r["q_ms"] for r in m48])), 1),
        )

    q_sweep_same_run = {md: _sim_q_sweep(prims60[md], rps=args.rps) for md in modes}
    live240_same_run = {md: _sim_live240(prims48[md], rps=args.rps) for md in modes}

    # Also evaluate Stale-T16 (CoW) inside the saved R10 interleaved & live240 timing frames via exact load ratio
    r10_iv_path = ROOT / "runs" / "lean_v2" / "r10_natural_nll_interleaved_qwen3_8b.json"
    r10_lv_path = ROOT / "runs" / "lean_v2" / "r10_natural_live_queue_qwen3_8b.json"
    q_sweep_r10_frame: Dict[str, Any] = {}
    live240_r10_frame: Dict[str, Any] = {}
    if r10_iv_path.exists():
        r10_iv = json.loads(r10_iv_path.read_text(encoding="utf-8"))
        r10_q = float(r10_iv["summary_by_method"]["stale_reuse"]["overall"]["q_ms"])
        r12_q = float(summary60["stale_reuse"]["overall"]["q_ms"])
        sc = r10_q / max(r12_q, 1e-3)
        for md in modes:
            p_sc = {
                i_s: dict(
                    swap_commit_ms=round(pr["swap_commit_ms"] * sc, 3),
                    ttt_commit_ms=round(pr["ttt_commit_ms"] * sc, 3),
                    undo_ms=round(pr["undo_ms"] * sc, 3),
                    q48_ms=round(pr["q48_ms"] * sc, 3),
                    dec7_ms=round(pr["dec7_ms"] * sc, 3),
                    swap_kl=pr["swap_kl"],
                    ttt_kl=pr["ttt_kl"],
                )
                for i_s, pr in prims60[md].items()
            }
            q_sweep_r10_frame[md] = _sim_q_sweep(p_sc, rps=args.rps)
    if r10_lv_path.exists():
        r10_lv = json.loads(r10_lv_path.read_text(encoding="utf-8"))
        # Map every method onto exact R10 live-queue speed using same-run stale_reuse ratio
        r10_q48 = float(np.mean([v["q48_ms"] for v in r10_lv["natural_primitives"]["stale_reuse"].values()]))
        r12_q48 = float(summary48["stale_reuse"]["q48_ms"])
        sc_lv = r10_q48 / max(r12_q48, 1e-3)
        for md in modes:
            p_sc = {
                i_s: dict(
                    swap_commit_ms=round(pr["swap_commit_ms"] * sc_lv, 3),
                    ttt_commit_ms=round(pr["ttt_commit_ms"] * sc_lv, 3),
                    undo_ms=round(pr["undo_ms"] * sc_lv, 3),
                    q48_ms=round(pr["q48_ms"] * sc_lv, 3),
                    dec7_ms=round(pr["dec7_ms"] * sc_lv, 3),
                    swap_kl=pr["swap_kl"],
                    ttt_kl=pr["ttt_kl"],
                )
                for i_s, pr in prims48[md].items()
            }
            live240_r10_frame[md] = _sim_live240(p_sc, rps=args.rps)

    out = dict(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        gpu=torch.cuda.get_device_name(0),
        model=args.model_name,
        tail1_pin_mib=tail1_pin_mib,
        undo_kl_max_t16cow=round(undo_kl_max_t16cow, 6),
        summary60=summary60,
        summary48=summary48,
        q_sweep_same_run=q_sweep_same_run,
        live240_same_run=live240_same_run,
        q_sweep_r10_frame=q_sweep_r10_frame,
        live240_r10_frame=live240_r10_frame,
        prims60=prims60,
        prims48=prims48,
        rows60=rows60,
        rows48=rows48,
        elapsed_sec=round(time.perf_counter() - t_all, 1),
    )
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\n=== R12 SAME-ADAPTER SUMMARY ===", flush=True)
    print(f"tail1_pin_mib={tail1_pin_mib} MiB, undo_kl_max_t16cow={out['undo_kl_max_t16cow']}", flush=True)
    for md in modes:
        o = summary60[md]["overall"]
        bd = summary60[md]["by_direction"]
        q2 = q_sweep_r10_frame.get(md, q_sweep_same_run[md])["Q2"]
        l240 = live240_r10_frame.get(md, live240_same_run[md])
        print(
            f"  {md:14s} | 60-tok KL={o['kl_mean']:.4f} T1={o['top1_mean']:.1f}% Com={o['commit_ms']:5.1f}ms Undo={o['undo_ms']:4.2f}ms "
            f"| T2S={bd['Tool_to_SQL']['kl_mean']:.4f}({bd['Tool_to_SQL']['nll_gain_retained_pct']}%) S2T={bd['SQL_to_Tool']['kl_mean']:.4f} Priv={bd['PrivTTT']['kl_mean']:.4f} "
            f"| Q2 J10/20={q2['j10_all_pct']}/{q2['j20_all_pct']}% (ad {q2['j10_ad_pct']}/{q2['j20_ad_pct']}%) "
            f"| Live240 J10={l240['j10_all']}/240(ad {l240['j10_ad']}/144 {l240['j10_ad_per_pair']}) J20={l240['j20_all']}(ad {l240['j20_ad']})",
            flush=True,
        )
    print("DONE", out_path, f"({out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
