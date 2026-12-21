#!/usr/bin/env python3
"""Lean-PatchKV v2 multi-model accuracy (24 short sessions per model, one fixed configuration).

Per model: gate floor tau_q (default 0.15) fixed before any run, rank-8 projected LoRA-TTT on the
shared TTT window, then for each session compare against the measured projected Full Re-Prefill:
ForkKV-Proj (stale reuse), Stale-T16 (tail refresh only), PatchKV and PatchKV-T16 (strict prefix
certificate + 1 micro-forward batched synthesis). Also reports unconstrained-vs-projected GSM8K
drift, certified-prefix exactness (max |dK|,|dV|) and dirty-page CoW rollback exactness.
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
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from ltkv.frontier_scaleup import BlockActivityMask, FrontierEvoKVManager, introspect_frontier_backbone
from ltkv.lean_patchkv import (
    LeanBatchedPatchSynthesizer,
    compute_strict_exact_prefix_certificate,
    pin_dirty_pages_cow,
    rollback_dirty_pages_cow,
)
from run_evokv_h100_scaleup import offload_hybrid_cache_cpu, restore_hybrid_cache_gpu
from run_evokv_multimodel_accuracy import build_benchmark_workloads
from run_h100_r6_closure import FastGroupFusedGateRunner, _core_bundle_path
from run_h100_v2_sql_and_live_serving import _activate_slot_weights


def load_model(kind: str, path: str):
    if kind == "mistral3":
        from transformers import Mistral3ForConditionalGeneration as Cls
    elif kind == "gemma4":
        from transformers import Gemma4ForConditionalGeneration as Cls
    else:
        Cls = AutoModelForCausalLM
    tk = dict(fix_mistral_regex=True) if kind == "mistral3" else {}
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=True, **tk)
    cfg = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=True)
    cfg._attn_implementation = "sdpa"
    if getattr(cfg, "text_config", None) is not None:
        cfg.text_config._attn_implementation = "sdpa"
    model = Cls.from_pretrained(path, config=cfg, dtype=torch.bfloat16, attn_implementation="sdpa",
                                local_files_only=True, trust_remote_code=True).to("cuda:0")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok, introspect_frontier_backbone(model)


@torch.no_grad()
def cont_logits(model, kv, cont_ids: torch.Tensor, t_start: int) -> Tuple[torch.Tensor, float]:
    lg = model(input_ids=cont_ids, past_key_values=kv, use_cache=True).logits[0].float()
    s = max(0, t_start - 1)
    pred = lg[s: cont_ids.shape[1] - 1]
    gold = cont_ids[0, s + 1:]
    return F.log_softmax(pred, dim=-1), float(F.cross_entropy(pred, gold).item())


def kl_t1(lp_ref: torch.Tensor, lp: torch.Tensor) -> Tuple[float, float]:
    return (float((lp_ref.exp() * (lp_ref - lp)).sum(-1).mean().item()),
            float((lp_ref.argmax(-1) == lp.argmax(-1)).float().mean().item() * 100.0))


@torch.no_grad()
def gsm_drift(model, gsm_pairs, base_lps) -> Tuple[float, float]:
    kls, t1s = [], []
    for (f_ids, _), lp0 in zip(gsm_pairs, base_lps):
        lp = F.log_softmax(model(input_ids=f_ids, use_cache=False).logits[0, :-1].float(), dim=-1)
        k, t = kl_t1(lp0.to(lp.device), lp)
        kls.append(k)
        t1s.append(t)
    return float(np.mean(kls)), float(np.mean(t1s))


def run(args) -> Dict[str, Any]:
    t0 = time.perf_counter()
    model, tok, spec = load_model(args.kind, args.model_path)
    edev = next(spec.text_model.embed_tokens.parameters()).device
    data = build_benchmark_workloads(_core_bundle_path())
    pub = json.loads((ROOT / "data" / "evokv_public_benchmark_bundle.json").read_text(encoding="utf-8"))
    tool_sessions = pub["public_tool_suite"]["sessions"]

    anc = tok(data["anchor_prefix_text"], return_tensors="pt", add_special_tokens=True).input_ids[:, :320]
    T_anc = (int(anc.shape[1]) // 16) * 16
    anc = anc[:, :T_anc]
    gsm_cal = [tok(x, return_tensors="pt", add_special_tokens=True).input_ids[:, :256] for x in pub["gsm_calib"][:12]]
    disj_cal = [tok(s["traj_text"], return_tensors="pt", add_special_tokens=True).input_ids[:, :512] for s in tool_sessions[36:60]]
    pre = tok(data["ttt_bulletin_preamble"] + "\n", return_tensors="pt", add_special_tokens=True).input_ids
    demo = tok(data["ttt_demos"], return_tensors="pt", add_special_tokens=False).input_ids
    ttt_ids = torch.cat([pre, demo], dim=1)[:, :384]

    sessions = []
    for s in data["sessions"][: args.num_sessions]:
        tr = tok(s["traj_text"], return_tensors="pt", add_special_tokens=False).input_ids[:, :144]
        tr = tr[:, : (int(tr.shape[1]) // 16) * 16]
        q = tok(s["query_prompt"], return_tensors="pt", add_special_tokens=False).input_ids
        a = tok(s["target_continuation"], return_tensors="pt", add_special_tokens=False).input_ids
        sessions.append(dict(prefix=torch.cat([anc, tr], 1).to(edev), cont=torch.cat([q, a], 1).to(edev), t_start=int(q.shape[1])))
    gsm_pairs = []
    for g in data["gsm_eval"]:
        f = tok(g["full"], return_tensors="pt", add_special_tokens=True).input_ids[:, :224].to(edev)
        gsm_pairs.append((f, 0))
    with torch.no_grad():
        base_gsm = [F.log_softmax(model(input_ids=f, use_cache=False).logits[0, :-1].float(), dim=-1).cpu() for f, _ in gsm_pairs]

    def _ckpt_on():
        for _gm in (model, spec.text_model):
            if hasattr(_gm, "gradient_checkpointing_enable"):
                _gm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def _ckpt_off():
        for _gm in (model, spec.text_model):
            if hasattr(_gm, "gradient_checkpointing_disable"):
                _gm.gradient_checkpointing_disable()
        model.eval()
        spec.text_model.eval()

    def _hook(_m, _i):
        g = bool(torch.is_grad_enabled())
        model.train(g)
        spec.text_model.train(g)

    # ---- unconstrained TTT (same steps / lr / seed) for GSM8K drift reference ----
    uncon = {}
    if not args.skip_uncon:
        mu = FrontierEvoKVManager(model, spec, lora_rank=8, lora_alpha=16.0, cap_rank=args.cap_rank, shield_enabled=False)
        mu.calibrate_subspaces_and_wrap([anc], gsm_cal, disj_cal)
        _ckpt_on()
        hk = model.register_forward_pre_hook(_hook)
        mu.run_online_lora_ttt_and_build_patch("u", ttt_ids, steps=args.steps, lr=args.lr, use_wiener_cov=False,
                                               use_interlayer_coupling=False, inter_rank=0, seed=303)
        hk.remove()
        _ckpt_off()
        k, t = gsm_drift(model, gsm_pairs, base_gsm)
        uncon = dict(gsm_kl=round(k, 5), gsm_parity=round(t, 2))
        mu.unwrap()
        del mu
        gc.collect()
        torch.cuda.empty_cache()

    # ---- projected manager ----
    mgr = FrontierEvoKVManager(model, spec, lora_rank=8, lora_alpha=16.0, cap_rank=args.cap_rank, shield_enabled=True)
    mgr.calibrate_subspaces_and_wrap([anc], gsm_cal, disj_cal)
    for w in mgr.wrapped_modules.values():
        w.deadzone_tol = float(args.deadzone_tol)
    probe128 = mgr.active_anchor_snippets[0].to(edev)[:, :128].contiguous()
    lean = LeanBatchedPatchSynthesizer(mgr, fit_ids=probe128, max_rope_len=4096, inter_rank=8)
    _activate_slot_weights(mgr, None)
    s0 = lean.cache_version_fit_states("base")
    _ckpt_on()
    hk = model.register_forward_pre_hook(_hook)
    mgr.run_online_lora_ttt_and_build_patch("ttt", ttt_ids, steps=args.steps, lr=args.lr, use_wiener_cov=True,
                                            use_interlayer_coupling=False, inter_rank=0, seed=303)
    hk.remove()
    _ckpt_off()
    w_ttt = {k: (b.clone(), a.clone()) for k, w in mgr.wrapped_modules.items() for s, (b, a) in w.committed_slots.items() if s == "ttt"}
    for w in mgr.wrapped_modules.values():
        w.excise_capsule("ttt")
        w.ttt_A.requires_grad_(False)
        w.ttt_B.requires_grad_(False)
    gc.collect()
    torch.cuda.empty_cache()

    use_fast = not args.no_fast_runner
    fr = None
    if use_fast:
        fr = FastGroupFusedGateRunner(mgr)
        fr.install()

    def act(sw):
        _activate_slot_weights(mgr, sw)
        if fr is not None:
            fr.refresh_active_slots()
            fr.clear_step_ptrs()

    act(w_ttt)
    pk, pt = gsm_drift(model, gsm_pairs, base_gsm)
    s1 = lean.cache_version_fit_states("ttt")
    t_s = time.perf_counter()
    eng, _ = lean.synthesize_batched(w_ttt, s0, s1, alpha_zones=(0.85,) * 3, beta_zones=(0.5,) * 3, use_inter=True)
    torch.cuda.synchronize()
    synth_ms = (time.perf_counter() - t_s) * 1000.0

    M = {m: dict(kl=[], t1=[], nll=[]) for m in ("oracle", "base", "forkkv_proj", "stale_t16", "patchkv", "patchkv_t16")}
    skips, cert_kdiff, cow_diff, rhos = [], 0.0, 0.0, []
    with torch.no_grad():
        for i, S in enumerate(sessions):
            P, C, ts_ = S["prefix"], S["cont"], S["t_start"]
            T = int(P.shape[1])
            act(None)
            kv_base = model(input_ids=P, use_cache=True).past_key_values
            kv_cpu = offload_hybrid_cache_cpu(kv_base)
            if fr is not None:
                fr.uninstall()
            _activate_slot_weights(mgr, None)
            b_cert, mask, st = compute_strict_exact_prefix_certificate(mgr, P, block_size=16, bf16_gemm_gate=use_fast)
            if fr is not None:
                fr.install()
            skips.append(100.0 * b_cert / mask.total_blocks)
            rhos.append((st["max_certified_rho"], st["first_dirty_rho"]))
            lp_b, nll_b = cont_logits(model, restore_hybrid_cache_gpu(kv_cpu), C, ts_)  # base weights, base cache
            act(w_ttt)
            kv_or = model(input_ids=P, use_cache=True).past_key_values
            if b_cert > 0:
                for kvd in spec.kv_specs:
                    ci = kvd.cache_idx
                    ct = b_cert * 16
                    cert_kdiff = max(cert_kdiff,
                                     float((kv_or.layers[ci].keys[:, :, :ct].float() - kv_base.layers[ci].keys[:, :, :ct].float()).abs().max()),
                                     float((kv_or.layers[ci].values[:, :, :ct].float() - kv_base.layers[ci].values[:, :, :ct].float()).abs().max()))
            del kv_base
            lp_o, nll_o = cont_logits(model, kv_or, C, ts_)
            del kv_or
            M["oracle"]["nll"].append(nll_o)
            k, t = kl_t1(lp_o, lp_b)
            M["base"]["kl"].append(k); M["base"]["t1"].append(t); M["base"]["nll"].append(nll_b)

            def _rec(name, kv, cont=C, tstart=ts_):
                lp, nll = cont_logits(model, kv, cont, tstart)
                k_, t_ = kl_t1(lp_o, lp)
                M[name]["kl"].append(k_); M[name]["t1"].append(t_); M[name]["nll"].append(nll)

            act(w_ttt)
            _rec("forkkv_proj", restore_hybrid_cache_gpu(kv_cpu))
            # tail-16 variants: crop, (patch), recompute last 16 prefix tokens under committed weights
            tail_cont = torch.cat([P[:, T - 16:], C], 1)
            kv = restore_hybrid_cache_gpu(kv_cpu); kv.crop(T - 16)
            if fr is not None:
                fr.clear_step_ptrs()
            _rec("stale_t16", kv, tail_cont, ts_ + 16)
            kv = restore_hybrid_cache_gpu(kv_cpu)
            if i < 4:
                snap = pin_dirty_pages_cow(kv, spec, mask, T)
            eng.apply_to_hybrid_cache(kv, mask, T, in_place=True)
            if i < 4:
                rollback_dirty_pages_cow(kv, spec, snap)
                ref = restore_hybrid_cache_gpu(kv_cpu)
                for kvd in spec.kv_specs:
                    ci = kvd.cache_idx
                    cow_diff = max(cow_diff, float((kv.layers[ci].keys.float() - ref.layers[ci].keys.float()).abs().max()),
                                   float((kv.layers[ci].values.float() - ref.layers[ci].values.float()).abs().max()))
                del ref
                eng.apply_to_hybrid_cache(kv, mask, T, in_place=True)
            if fr is not None:
                fr.clear_step_ptrs()
            _rec("patchkv", kv)
            nb = (T - 16) // 16
            m16 = BlockActivityMask(16, [b for b in mask.active_block_indices if b < nb], nb)
            kv = restore_hybrid_cache_gpu(kv_cpu); kv.crop(T - 16)
            eng.apply_to_hybrid_cache(kv, m16, T - 16, in_place=True)
            if fr is not None:
                fr.clear_step_ptrs()
            _rec("patchkv_t16", kv, tail_cont, ts_ + 16)
            torch.cuda.empty_cache()

    summ = {}
    for m, v in M.items():
        if v["kl"]:
            summ[m] = dict(mean_kl=round(float(np.mean(v["kl"])), 5), median_kl=round(float(np.median(v["kl"])), 5),
                           top1=round(float(np.mean(v["t1"])), 2), nll=round(float(np.mean(v["nll"])), 4), per_session_kl=[round(x, 6) for x in v["kl"]])
        else:
            summ[m] = dict(nll=round(float(np.mean(v["nll"])), 4))
    pk_ = summ["patchkv"]["per_session_kl"]
    fk_ = summ["forkkv_proj"]["per_session_kl"]
    t16_ = summ["patchkv_t16"]["per_session_kl"]
    st16_ = summ["stale_t16"]["per_session_kl"]
    out = dict(
        timestamp_utc=datetime.now(timezone.utc).isoformat(), gpu=torch.cuda.get_device_name(0), model=args.model_name,
        kind=args.kind, layers=len(spec.kv_specs), deadzone_tol=args.deadzone_tol, steps=args.steps, lr=args.lr,
        num_sessions=len(sessions), mean_prefix_tokens=round(float(np.mean([int(s["prefix"].shape[1]) for s in sessions])), 1),
        certified_skip_pct_mean=round(float(np.mean(skips)), 2), certified_skip_pct_min=round(float(np.min(skips)), 2),
        certified_rho_max=round(float(max(r[0] for r in rhos)), 4), first_dirty_rho_min=round(float(min(r[1] for r in rhos)), 4),
        certified_prefix_max_abs_kv_diff=cert_kdiff, cow_rollback_max_abs_kv_diff=cow_diff,
        synth_ms=round(synth_ms, 2), gsm_unconstrained=uncon, gsm_projected=dict(gsm_kl=round(pk, 5), gsm_parity=round(pt, 2)),
        wins_patchkv_vs_forkkv=sum(1 for a, b in zip(pk_, fk_) if a < b), wins_t16_vs_forkkv=sum(1 for a, b in zip(t16_, fk_) if a < b),
        wins_t16_vs_stale_t16=sum(1 for a, b in zip(t16_, st16_) if a < b),
        methods=summ, elapsed_sec=round(time.perf_counter() - t0, 1),
    )
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "methods"}), flush=True)
    for m, v in summ.items():
        print(m, {k: x for k, x in v.items() if k != "per_session_kl"}, flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="qwen3")
    ap.add_argument("--model-name", default="Qwen3-8B")
    ap.add_argument("--model-path", default="/data/chenzhen/models/Qwen3-8B")
    ap.add_argument("--num-sessions", type=int, default=24)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--cap-rank", type=int, default=64)
    ap.add_argument("--deadzone-tol", type=float, default=0.15)
    ap.add_argument("--skip-uncon", action="store_true")
    ap.add_argument("--no-fast-runner", action="store_true")
    ap.add_argument("--out-json", default=str(ROOT / "runs" / "lean_v2" / "acc_qwen3_8b.json"))
    args = ap.parse_args()
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    run(args)


if __name__ == "__main__":
    main()
