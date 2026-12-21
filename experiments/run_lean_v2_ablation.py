#!/usr/bin/env python3
"""Lean-PatchKV v2 ablations on one model: commit strength, synthesis variants, sequential commits,
and context length. All references are measured projected full re-prefills."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ltkv.frontier_scaleup import BlockActivityMask, FrontierEvoKVManager
from ltkv.lean_patchkv import LeanBatchedPatchSynthesizer, compute_strict_exact_prefix_certificate
from run_evokv_drift_and_cacheblend_study import cacheblend_selective_recompute
from run_evokv_h100_scaleup import offload_hybrid_cache_cpu, restore_hybrid_cache_gpu
from run_evokv_multimodel_accuracy import build_benchmark_workloads
from run_h100_r6_closure import FastGroupFusedGateRunner, _core_bundle_path
from run_h100_v2_sql_and_live_serving import _activate_slot_weights
from run_lean_v2_accuracy import cont_logits, kl_t1, load_model


def run(args) -> Dict[str, Any]:
    t0 = time.perf_counter()
    model, tok, spec = load_model(args.kind, args.model_path)
    edev = next(spec.text_model.embed_tokens.parameters()).device
    data = build_benchmark_workloads(_core_bundle_path())
    pub = json.loads((ROOT / "data" / "evokv_public_benchmark_bundle.json").read_text(encoding="utf-8"))
    tool_sessions = pub["public_tool_suite"]["sessions"]
    anc = tok(data["anchor_prefix_text"], return_tensors="pt", add_special_tokens=True).input_ids[:, :320]
    anc = anc[:, : (int(anc.shape[1]) // 16) * 16]
    gsm_cal = [tok(x, return_tensors="pt", add_special_tokens=True).input_ids[:, :256] for x in pub["gsm_calib"][:12]]
    disj_cal = [tok(s["traj_text"], return_tensors="pt", add_special_tokens=True).input_ids[:, :512] for s in tool_sessions[36:60]]
    pre = tok(data["ttt_bulletin_preamble"] + "\n", return_tensors="pt", add_special_tokens=True).input_ids
    demo = tok(data["ttt_demos"], return_tensors="pt", add_special_tokens=False).input_ids
    ttt_ids = torch.cat([pre, demo], dim=1)[:, :384]
    cont_windows = []
    for b in data["continual_bulletins"][: args.num_commits]:
        txt = b if isinstance(b, str) else (b.get("text") or b.get("bulletin") or json.dumps(b))
        cont_windows.append(tok(txt, return_tensors="pt", add_special_tokens=True).input_ids[:, :384])
    while len(cont_windows) < args.num_commits:
        cont_windows.append(ttt_ids)

    short = []
    for s in data["sessions"][: args.num_sessions]:
        tr = tok(s["traj_text"], return_tensors="pt", add_special_tokens=False).input_ids[:, :144]
        tr = tr[:, : (int(tr.shape[1]) // 16) * 16]
        q = tok(s["query_prompt"], return_tensors="pt", add_special_tokens=False).input_ids
        a = tok(s["target_continuation"], return_tensors="pt", add_special_tokens=False).input_ids
        short.append(dict(prefix=torch.cat([anc, tr], 1).to(edev), cont=torch.cat([q, a], 1).to(edev), t_start=int(q.shape[1])))

    def long_sessions(L: int, n: int):
        out = []
        for ls in data["long_sessions_raw"][:n]:
            crit = tok(ls["critical_turn"], return_tensors="pt", add_special_tokens=False).input_ids
            oc = tok(ls["openclaw_history"], return_tensors="pt", add_special_tokens=False).input_ids
            need = max(64, L - int(anc.shape[1]) - int(crit.shape[1]))
            reps = (need + int(oc.shape[1]) - 1) // int(oc.shape[1])
            P = torch.cat([anc, crit, oc.repeat(1, reps)[:, :need]], 1)
            P = P[:, : (int(P.shape[1]) // 16) * 16]
            q = tok(ls["query_prompt"], return_tensors="pt", add_special_tokens=False).input_ids
            a = tok(ls["target_continuation"], return_tensors="pt", add_special_tokens=False).input_ids
            out.append(dict(prefix=P.to(edev), cont=torch.cat([q, a], 1).to(edev), t_start=int(q.shape[1])))
        return out

    mgr = FrontierEvoKVManager(model, spec, lora_rank=8, lora_alpha=16.0, cap_rank=args.cap_rank, shield_enabled=True)
    mgr.calibrate_subspaces_and_wrap([anc], gsm_cal, disj_cal)
    for w in mgr.wrapped_modules.values():
        w.deadzone_tol = float(args.deadzone_tol)
    probe = mgr.active_anchor_snippets[0].to(edev)
    lean128 = LeanBatchedPatchSynthesizer(mgr, fit_ids=probe[:, :128].contiguous(), max_rope_len=args.max_len + 256, inter_rank=8)
    lean256 = LeanBatchedPatchSynthesizer(mgr, fit_ids=probe[:, :256].contiguous(), max_rope_len=args.max_len + 256, inter_rank=8)
    _activate_slot_weights(mgr, None)
    s0_128 = lean128.cache_version_fit_states("base")
    s0_256 = lean256.cache_version_fit_states("base")

    FR: Dict[str, Any] = {}

    def _train(slot: str, ids: torch.Tensor, steps: int, seed: int):
        if FR:
            FR["fr"].uninstall()
        for _gm in (model, spec.text_model):
            if hasattr(_gm, "gradient_checkpointing_enable"):
                _gm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        def _hook(_m, _i):
            g = bool(torch.is_grad_enabled())
            model.train(g)
            spec.text_model.train(g)

        hk = model.register_forward_pre_hook(_hook)
        mgr.run_online_lora_ttt_and_build_patch(slot, ids, steps=steps, lr=args.lr, use_wiener_cov=True,
                                                use_interlayer_coupling=False, inter_rank=0, seed=seed)
        hk.remove()
        for _gm in (model, spec.text_model):
            if hasattr(_gm, "gradient_checkpointing_disable"):
                _gm.gradient_checkpointing_disable()
        model.eval()
        spec.text_model.eval()
        w = {k: (b.clone(), a.clone()) for k, ww in mgr.wrapped_modules.items() for s, (b, a) in ww.committed_slots.items() if s == slot}
        for ww in mgr.wrapped_modules.values():
            ww.excise_capsule(slot)
            ww.ttt_A.requires_grad_(False)
            ww.ttt_B.requires_grad_(False)
        gc.collect()
        torch.cuda.empty_cache()
        if FR:
            FR["fr"].install()
        return w

    def _merge(ws: List[Dict]) -> Dict:
        out = {}
        for k in ws[0]:
            out[k] = (torch.cat([w[k][0] for w in ws], 1), torch.cat([w[k][1] for w in ws], 0))
        return out

    fr = FastGroupFusedGateRunner(mgr)
    fr.install()
    FR["fr"] = fr

    def act(sw):
        _activate_slot_weights(mgr, sw)
        fr.refresh_active_slots()
        fr.clear_step_ptrs()

    def cert(P):
        fr.uninstall()
        _activate_slot_weights(mgr, None)
        b, m, _ = compute_strict_exact_prefix_certificate(mgr, P, block_size=16, bf16_gemm_gate=True)
        fr.install()
        return b, m

    @torch.no_grad()
    def eval_sessions(sessions, w_new, engines: Dict[str, Any], w_old=None, base_cpu=None, masks=None):
        """engines: name -> (engine or None, tail16 flag). None engine means stale reuse."""
        res = {k: [] for k in engines}
        for i, S in enumerate(sessions):
            P, Cc, ts_ = S["prefix"], S["cont"], S["t_start"]
            T = int(P.shape[1])
            if base_cpu is None:
                act(w_old)
                kv0 = model(input_ids=P, use_cache=True, logits_to_keep=1).past_key_values
                kv_cpu = offload_hybrid_cache_cpu(kv0)
                del kv0
                _, mask = cert(P)
            else:
                kv_cpu, mask = base_cpu[i], masks[i]
            act(w_new)
            kv_or = model(input_ids=P, use_cache=True, logits_to_keep=1).past_key_values
            lp_o, _ = cont_logits(model, kv_or, Cc, ts_)
            del kv_or
            tail_cont = torch.cat([P[:, T - 16:], Cc], 1)
            for name, (eng, t16) in engines.items():
                kv = restore_hybrid_cache_gpu(kv_cpu)
                if eng == "cacheblend":
                    kv = cacheblend_selective_recompute(model, P, kv, recompute_ratio=0.15, in_place=True)
                    fr.clear_step_ptrs()
                    lp, _ = cont_logits(model, kv, Cc, ts_)
                    res[name].append(kl_t1(lp_o, lp)[0])
                    del kv
                    continue
                if t16:
                    kv.crop(T - 16)
                    if eng is not None:
                        nb = (T - 16) // 16
                        eng.apply_to_hybrid_cache(kv, BlockActivityMask(16, [b for b in mask.active_block_indices if b < nb], nb), T - 16, in_place=True)
                    fr.clear_step_ptrs()
                    lp, _ = cont_logits(model, kv, tail_cont, ts_ + 16)
                else:
                    if eng is not None:
                        eng.apply_to_hybrid_cache(kv, mask, T, in_place=True)
                    fr.clear_step_ptrs()
                    lp, _ = cont_logits(model, kv, Cc, ts_)
                res[name].append(kl_t1(lp_o, lp)[0])
                del kv
            torch.cuda.empty_cache()
        return {k: round(float(np.mean(v)), 5) for k, v in res.items()}, {k: [round(x, 6) for x in v] for k, v in res.items()}

    out: Dict[str, Any] = dict(model=args.model_name, deadzone_tol=args.deadzone_tol, lr=args.lr)

    # ---------- base caches for short sessions (shared by step sweep and variants) ----------
    with torch.no_grad():
        base_cpu, masks = [], []
        for S in short:
            act(None)
            kv0 = model(input_ids=S["prefix"], use_cache=True).past_key_values
            base_cpu.append(offload_hybrid_cache_cpu(kv0))
            del kv0
            masks.append(cert(S["prefix"])[1])

    # ---------- (1) commit strength sweep + (2) synthesis variants at 6 steps ----------
    sweep = {}
    for steps in [int(x) for x in args.steps_list.split(",")]:
        w = _train(f"ttt{steps}", ttt_ids, steps, seed=303)
        act(w)
        s1_128 = lean128.cache_version_fit_states(f"s{steps}")
        e_full, _ = lean128.synthesize_batched(w, s0_128, s1_128, alpha_zones=(0.85,) * 3, beta_zones=(0.5,) * 3, use_inter=True)
        engines = {"forkkv_proj": (None, False), "stale_t16": (None, True), "patchkv": (e_full, False), "patchkv_t16": (e_full, True)}
        means, per = eval_sessions(short, w, engines, base_cpu=base_cpu, masks=masks)
        entry = dict(mean_kl=means)
        if steps == args.variant_steps:
            var = {}
            e_intra, _ = lean128.synthesize_batched(w, None, None, alpha_zones=(0.85,) * 3, beta_zones=(0.0,) * 3, use_inter=False)
            var["intra_only"] = eval_sessions(short, w, {"v": (e_intra, False)}, base_cpu=base_cpu, masks=masks)[0]["v"]
            saved = [gw.m_read_stack.clone() for gw in lean128.group_workspaces]
            for gw in lean128.group_workspaces:
                eye = torch.eye(gw.m_read_stack.shape[-1], device=gw.m_read_stack.device, dtype=gw.m_read_stack.dtype)
                gw.m_read_stack.copy_(eye.unsqueeze(0).expand_as(gw.m_read_stack))
            e_nr, _ = lean128.synthesize_batched(w, s0_128, s1_128, alpha_zones=(0.85,) * 3, beta_zones=(0.5,) * 3, use_inter=True)
            var["no_readout_weight"] = eval_sessions(short, w, {"v": (e_nr, False)}, base_cpu=base_cpu, masks=masks)[0]["v"]
            for gw, sv in zip(lean128.group_workspaces, saved):
                gw.m_read_stack.copy_(sv)
            act(w)
            s1_256 = lean256.cache_version_fit_states("s256")
            e_256, _ = lean256.synthesize_batched(w, s0_256, s1_256, alpha_zones=(0.85,) * 3, beta_zones=(0.5,) * 3, use_inter=True)
            var["probe_256"] = eval_sessions(short, w, {"v": (e_256, False)}, base_cpu=base_cpu, masks=masks)[0]["v"]
            var["full_probe_128"] = means["patchkv"]
            act(w)
            var["cacheblend_15"] = eval_sessions(short, w, {"v": ("cacheblend", False)}, base_cpu=base_cpu, masks=masks)[0]["v"]
            entry["variants"] = var
            # context length sweep with this commit
            ctx = {}
            for L in [int(x) for x in args.ctx_list.split(",")]:
                sess_L = long_sessions(L, args.ctx_sessions)
                e_full, _ = lean128.synthesize_batched(w, s0_128, s1_128, alpha_zones=(0.85,) * 3, beta_zones=(0.5,) * 3, use_inter=True)
                ctx[str(L)] = eval_sessions(sess_L, w, {"forkkv_proj": (None, False), "stale_t16": (None, True),
                                                        "patchkv": (e_full, False), "patchkv_t16": (e_full, True)})[0]
                print(f"  ctx {L}: {ctx[str(L)]}", flush=True)
            entry["context_sweep"] = ctx
        sweep[str(steps)] = entry
        print(f"[steps={steps}] {json.dumps(entry)}", flush=True)
    out["step_sweep"] = sweep

    # ---------- (3) sequential commits without refresh ----------
    seq = []
    ws: List[Dict] = []
    with torch.no_grad():
        pk_caches = [restore_hybrid_cache_gpu(c) for c in base_cpu[: args.seq_sessions]]
        pk_cpu = [offload_hybrid_cache_cpu(c) for c in pk_caches]
        del pk_caches
    s_prev = s0_128
    for k in range(args.num_commits):
        act(_merge(ws) if ws else None)
        wk = _train(f"seq{k}", cont_windows[k], args.variant_steps, seed=401 + k)
        ws.append(wk)
        w_cum = _merge(ws)
        act(w_cum)
        s_now = lean128.cache_version_fit_states(f"seq{k}")
        eng, _ = lean128.synthesize_batched(wk, s_prev, s_now, alpha_zones=(0.85,) * 3, beta_zones=(0.5,) * 3, use_inter=True)
        s_prev = s_now
        kl_st, kl_pk = [], []
        with torch.no_grad():
            new_cpu = []
            for i, S in enumerate(short[: args.seq_sessions]):
                P, Cc, ts_ = S["prefix"], S["cont"], S["t_start"]
                T = int(P.shape[1])
                act(w_cum)
                kv_or = model(input_ids=P, use_cache=True).past_key_values
                lp_o, _ = cont_logits(model, kv_or, Cc, ts_)
                del kv_or
                kv = restore_hybrid_cache_gpu(base_cpu[i]); fr.clear_step_ptrs()
                kl_st.append(kl_t1(lp_o, cont_logits(model, kv, Cc, ts_)[0])[0])
                kvp = restore_hybrid_cache_gpu(pk_cpu[i])
                eng.apply_to_hybrid_cache(kvp, masks[i], T, in_place=True)
                new_cpu.append(offload_hybrid_cache_cpu(kvp))
                fr.clear_step_ptrs()
                kl_pk.append(kl_t1(lp_o, cont_logits(model, kvp, Cc, ts_)[0])[0])
                del kv, kvp
            pk_cpu = new_cpu
        seq.append(dict(commit=k + 1, stale_kl=round(float(np.mean(kl_st)), 5), patchkv_kl=round(float(np.mean(kl_pk)), 5)))
        print(f"[seq {k + 1}] {seq[-1]}", flush=True)
    out["sequential_commits"] = seq
    out["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    out["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    Path(args.out_json).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("DONE", args.out_json, flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="qwen3")
    ap.add_argument("--model-name", default="Qwen3-8B")
    ap.add_argument("--model-path", default="/data/chenzhen/models/Qwen3-8B")
    ap.add_argument("--num-sessions", type=int, default=12)
    ap.add_argument("--steps-list", default="2,6,16,32")
    ap.add_argument("--variant-steps", type=int, default=6)
    ap.add_argument("--ctx-list", default="2048,8192,32768")
    ap.add_argument("--ctx-sessions", type=int, default=3)
    ap.add_argument("--max-len", type=int, default=32768)
    ap.add_argument("--num-commits", type=int, default=4)
    ap.add_argument("--seq-sessions", type=int, default=12)
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--cap-rank", type=int, default=64)
    ap.add_argument("--deadzone-tol", type=float, default=0.15)
    ap.add_argument("--out-json", default=str(ROOT / "runs" / "lean_v2" / "abl_qwen3_8b.json"))
    args = ap.parse_args()
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    run(args)


if __name__ == "__main__":
    main()
