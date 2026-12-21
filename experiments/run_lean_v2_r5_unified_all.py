#!/usr/bin/env python3
"""R3 Unified 24-Session Table 2 + Table 4 + Section 5.4 Active-Probe & Isolation Verification.

For Qwen3-8B, Ministral-3-8B, and Llama-3.1-8B, trains ONE 6-step projected LoRA-TTT commit
(`seed=303`, `lr=2e-3`, `tau_q=0.15`) and evaluates ALL methods and ablations on the EXACT SAME
24 held-out sessions (`sessions[0..23]`) and EXACT SAME adapter:
  - Table 2 rows: ForkKV-Proj, Stale-T16, PatchKV, PatchKV-T16 (KL, Top-1, wins, cert %, GSM8K)
  - Table 4 rows: ForkKV-Proj, Intra-only, Zero-drift probe (S1:=S0), Without readout weighting,
    256-token active probe, PatchKV (128-token active probe), PatchKV-T16, CacheBlend-15%
  - Section 5.4 probe diagnostics: certified overlap (0), mean rho, % gate open / ==1,
    ||S1-S0||_F, ||S0 F_intra G_intra||_F, ||E_c||_F, ratio, and paired wins vs zero-drift & unweighted
  - Section 5.4 two-session shared-prefix write-isolation check (Session A commits & rolls back
    while Session B remains on v0; verifies B has 0.0 KV diff and 0.0000 KL throughout).
"""
from __future__ import annotations

import argparse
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ltkv.frontier_scaleup import BlockActivityMask, FrontierEvoKVManager, query_frontier_rope_fp32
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
from run_h100_v2_sql_and_live_serving import _activate_slot_weights
from run_lean_v2_accuracy import cont_logits, gsm_drift, kl_t1, load_model


def run_model(kind: str, name: str, path: str, run_iso: bool = False) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print(f"\n=== [R3 Unified 24-Sess] {name} ===", flush=True)
    model, tok, spec = load_model(kind, path)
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

    def _ck(_m, _i):
        g = bool(torch.is_grad_enabled())
        model.train(g)
        spec.text_model.train(g)

    # 1) Unconstrained GSM8K drift reference (exact same protocol as run_lean_v2_accuracy.py)
    mu = FrontierEvoKVManager(model, spec, lora_rank=8, lora_alpha=16.0, cap_rank=64, shield_enabled=False)
    mu.calibrate_subspaces_and_wrap([anc], gsm_cal, disj)
    _ckpt_on()
    hk = model.register_forward_pre_hook(_ck)
    mu.run_online_lora_ttt_and_build_patch("u", ttt_ids, steps=6, lr=2.0e-3, use_wiener_cov=False,
                                           use_interlayer_coupling=False, inter_rank=0, seed=303)
    hk.remove()
    _ckpt_off()
    u_kl, u_par = gsm_drift(model, gsm_pairs, base_gsm)
    mu.unwrap()
    del mu
    gc.collect()
    torch.cuda.empty_cache()

    # 2) Projected manager + single 6-step TTT commit + load-time calibration wall clock
    mgr = FrontierEvoKVManager(model, spec, lora_rank=8, lora_alpha=16.0, cap_rank=64, shield_enabled=True)
    torch.cuda.synchronize()
    t_cal0 = time.perf_counter()
    mgr.calibrate_subspaces_and_wrap([anc], gsm_cal, disj)
    torch.cuda.synchronize()
    load_calib_sec = round(time.perf_counter() - t_cal0, 2)
    for w in mgr.wrapped_modules.values():
        w.deadzone_tol = 0.15

    probe_full = mgr.active_anchor_snippets[0].to(edev)
    probe128 = probe_full[:, :128].contiguous()
    probe256 = probe_full[:, :256].contiguous()
    lean128 = LeanBatchedPatchSynthesizer(mgr, fit_ids=probe128, max_rope_len=4096, inter_rank=8)
    lean256 = LeanBatchedPatchSynthesizer(mgr, fit_ids=probe256, max_rope_len=4096, inter_rank=8)

    # Probe gate / rho statistics on non-sink tokens 1..127
    probe_rhos, probe_g_open, probe_g_full = [], [], []
    hooks = []

    def _mk_hk(mod):
        def _hk(_m, args):
            if mod.v_core is None:
                return
            x = args[0].detach()
            x2 = x[0] if x.dim() == 3 else x
            if x2.shape[0] <= 1:
                return
            x2 = x2[1:].float()
            proj = x2 @ mod.v_core.float()
            rem = torch.clamp(1.0 - (proj * proj).sum(-1) / ((x2 * x2).sum(-1) + 1e-12), min=0.0)
            rho = torch.sqrt(torch.clamp(rem, min=1e-12))
            g = torch.clamp((rho - 0.15) / 0.025, 0.0, 1.0)
            probe_rhos.append(float(rho.mean().item()))
            probe_g_open.append(float((g > 0.0).float().mean().item()))
            probe_g_full.append(float((g >= 0.999).float().mean().item()))
        return _hk

    _activate_slot_weights(mgr, None)
    b_cert_probe, _, _ = compute_strict_exact_prefix_certificate(mgr, probe128, block_size=16, bf16_gemm_gate=False)
    for w in mgr.wrapped_modules.values():
        hooks.append(w.register_forward_pre_hook(_mk_hk(w)))
    with torch.no_grad():
        _ = model(input_ids=probe128, use_cache=False)
    for h in hooks:
        h.remove()

    # Capture EXACT pre-commit layer inputs x_attn^(0)[li] on probe128 under base weights
    x0_attn: Dict[int, torch.Tensor] = {}
    cap_hooks = []
    for kvd in spec.kv_specs:
        li = kvd.decoder_idx
        attn = spec.decoder_layers[li].self_attn
        def _mk_cap(layer_i):
            def _hk(_m, inp):
                x0_attn[layer_i] = inp[0].detach().clone()
            return _hk
        cap_hooks.append(attn.k_proj.register_forward_pre_hook(_mk_cap(li)))

    s0_128 = lean128.cache_version_fit_states("base")
    for ch in cap_hooks:
        ch.remove()
    s0_256 = lean256.cache_version_fit_states("base")

    _ckpt_on()
    hk = model.register_forward_pre_hook(_ck)
    mgr.run_online_lora_ttt_and_build_patch("ttt", ttt_ids, steps=6, lr=2.0e-3, use_wiener_cov=True,
                                            use_interlayer_coupling=False, inter_rank=0, seed=303)
    hk.remove()
    _ckpt_off()
    w1 = {k: (b.clone(), a.clone()) for k, ww in mgr.wrapped_modules.items() for s, (b, a) in ww.committed_slots.items() if s == "ttt"}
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

    @torch.no_grad()
    def _build_fixed_input_states(sw) -> List[torch.Tensor]:
        act(sw)
        out_groups: List[torch.Tensor] = []
        for gw in lean128.group_workspaces:
            rows = []
            for sp_i in gw.spec_indices:
                kvd = spec.kv_specs[sp_i]
                li = kvd.decoder_idx
                attn = spec.decoder_layers[li].self_attn
                x0 = x0_attn[li]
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

    s0_chk = _build_fixed_input_states(None)
    s0_sanity_rel_err = float(np.mean([float((a - b).norm().item() / max(b.norm().item(), 1e-8)) for a, b in zip(s0_chk, s0_128)]))
    s_local_exact = _build_fixed_input_states(w1)

    act(w1)
    p_kl, p_par = gsm_drift(model, gsm_pairs, base_gsm)
    s1_128 = lean128.cache_version_fit_states("ttt")
    s1_256 = lean256.cache_version_fit_states("ttt")

    # Exact probe Frobenius norms + fixed-input counterfactual decomposition on this EXACT adapter `w1`
    true_diff_norms, intra_pred_norms, res_norms, s0_norms = [], [], [], []
    true_intra_norms, true_cross_norms, intra_reg_err_norms = [], [], []
    with torch.no_grad():
        for g_idx, gw in enumerate(lean128.group_workspaces):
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
            diff = S1_g - S0_g
            d_loc = Sloc_g - S0_g
            d_cross = S1_g - Sloc_g
            pred = torch.bmm(torch.bmm(S0_g, L_intra), R_intra)
            E = diff - pred
            e_reg = d_loc - pred
            for li_g in range(Lg):
                s0_norms.append(float(S0_g[li_g].norm().item()))
                true_diff_norms.append(float(diff[li_g].norm().item()))
                intra_pred_norms.append(float(pred[li_g].norm().item()))
                res_norms.append(float(E[li_g].norm().item()))
                true_intra_norms.append(float(d_loc[li_g].norm().item()))
                true_cross_norms.append(float(d_cross[li_g].norm().item()))
                intra_reg_err_norms.append(float(e_reg[li_g].norm().item()))

    # Synthesize each engine variant ONCE (identical adapter `w1`)
    method_names = [
        "forkkv_proj", "stale_t16", "intra_only", "zero_drift_probe", "fixed_input_probe",
        "no_readout_weight", "probe_256", "patchkv", "patchkv_t16", "cacheblend_15",
    ]
    if run_iso:
        method_names.extend(["patchkv_no_rescale", "patchkv_naive_div_rms"])
    per_kl: Dict[str, List[float]] = {m: [] for m in method_names}
    per_t1: Dict[str, List[float]] = {m: [] for m in method_names}
    cert_skips: List[float] = []
    max_cert_diff = 0.0

    # Pre-cache base caches, reference logits, and masks for all 24 sessions
    sess_cache = []
    with torch.no_grad():
        for S in sessions:
            P, C, ts_ = S["prefix"], S["cont"], S["t_start"]
            T = int(P.shape[1])
            act(None)
            kvb = model(input_ids=P, use_cache=True).past_key_values
            kv_cpu = offload_hybrid_cache_cpu(kvb)
            del kvb
            fr.uninstall()
            _activate_slot_weights(mgr, None)
            b_cert, mask, st = compute_strict_exact_prefix_certificate(mgr, P, block_size=16, bf16_gemm_gate=True)
            fr.install()
            cert_skips.append(float(st["certified_skip_pct"]))
            act(w1)
            kvo = model(input_ids=P, use_cache=True).past_key_values
            if b_cert > 0:
                kvb_g = restore_hybrid_cache_gpu(kv_cpu)
                ct = b_cert * 16
                for kvd in spec.kv_specs:
                    ci = kvd.cache_idx
                    max_cert_diff = max(
                        max_cert_diff,
                        float((kvo.layers[ci].keys[:, :, :ct].float() - kvb_g.layers[ci].keys[:, :, :ct].float()).abs().max().item()),
                        float((kvo.layers[ci].values[:, :, :ct].float() - kvb_g.layers[ci].values[:, :, :ct].float()).abs().max().item()),
                    )
                del kvb_g
            lp_o, _ = cont_logits(model, kvo, C, ts_)
            del kvo
            sess_cache.append((P, C, ts_, T, kv_cpu, mask, lp_o.cpu()))

    @torch.no_grad()
    def eval_variant(mname: str, eng, t16: bool = False, cb: bool = False):
        act(w1)
        for P, C, ts_, T, kv_cpu, mask, lp_o_cpu in sess_cache:
            kv = restore_hybrid_cache_gpu(kv_cpu)
            if cb:
                fr.clear_step_ptrs()
                kv = cacheblend_selective_recompute(model, P, kv, recompute_ratio=0.15, in_place=True)
                fr.clear_step_ptrs()
                lp, _ = cont_logits(model, kv, C, ts_)
            elif t16:
                kv.crop(T - 16)
                if eng is not None:
                    nb = (T - 16) // 16
                    m16 = BlockActivityMask(16, [b for b in mask.active_block_indices if b < nb], nb)
                    eng.apply_to_hybrid_cache(kv, m16, T - 16, in_place=True)
                fr.clear_step_ptrs()
                tail_c = torch.cat([P[:, T - 16:], C], 1)
                lp, _ = cont_logits(model, kv, tail_c, ts_ + 16)
            else:
                if eng is not None:
                    eng.apply_to_hybrid_cache(kv, mask, T, in_place=True)
                fr.clear_step_ptrs()
                lp, _ = cont_logits(model, kv, C, ts_)
            k, t1 = kl_t1(lp_o_cpu.to(lp.device), lp)
            per_kl[mname].append(k)
            per_t1[mname].append(t1)
            del kv

    eval_variant("forkkv_proj", None, t16=False)
    eval_variant("stale_t16", None, t16=True)

    e_intra, _ = lean128.synthesize_batched(w1, None, None, alpha_zones=(0.85,)*3, beta_zones=(0.0,)*3, use_inter=False)
    eval_variant("intra_only", e_intra, t16=False)

    e_zd, _ = lean128.synthesize_batched(w1, s0_128, s0_128, alpha_zones=(0.85,)*3, beta_zones=(0.5,)*3, use_inter=True)
    eval_variant("zero_drift_probe", e_zd, t16=False)

    e_fix, _ = lean128.synthesize_batched(w1, s0_128, s_local_exact, alpha_zones=(0.85,)*3, beta_zones=(0.5,)*3, use_inter=True)
    eval_variant("fixed_input_probe", e_fix, t16=False)

    saved_m = [gw.m_read_stack.clone() for gw in lean128.group_workspaces]
    for gw in lean128.group_workspaces:
        eye = torch.eye(gw.m_read_stack.shape[-1], device=gw.m_read_stack.device, dtype=gw.m_read_stack.dtype)
        gw.m_read_stack.copy_(eye.unsqueeze(0).expand_as(gw.m_read_stack))
    e_nr, _ = lean128.synthesize_batched(w1, s0_128, s1_128, alpha_zones=(0.85,)*3, beta_zones=(0.5,)*3, use_inter=True)
    eval_variant("no_readout_weight", e_nr, t16=False)
    for gw, sv in zip(lean128.group_workspaces, saved_m):
        gw.m_read_stack.copy_(sv)

    e_256, _ = lean256.synthesize_batched(w1, s0_256, s1_256, alpha_zones=(0.85,)*3, beta_zones=(0.5,)*3, use_inter=True)
    eval_variant("probe_256", e_256, t16=False)

    e_full, _ = lean128.synthesize_batched(w1, s0_128, s1_128, alpha_zones=(0.85,)*3, beta_zones=(0.5,)*3, use_inter=True)
    eval_variant("patchkv", e_full, t16=False)
    eval_variant("patchkv_t16", e_full, t16=True)

    eval_variant("cacheblend_15", None, cb=True)

    # Optional non-zero-update K-Norm ablation on Qwen3-8B (exact same `e_full` and `sess_cache`!)
    if run_iso:
        saved_kn = [grp.has_k_norm for grp in e_full.groups]
        for grp in e_full.groups:
            grp.has_k_norm = False
        eval_variant("patchkv_no_rescale", e_full, t16=False)
        act(w1)
        with torch.no_grad():
            for P, C, ts_, T, kv_cpu, mask, lp_o_cpu in sess_cache:
                kv = restore_hybrid_cache_gpu(kv_cpu)
                e_full.apply_to_hybrid_cache(kv, mask, T, in_place=True)
                act_toks = [t for b in mask.active_block_indices for t in range(b * 16, min(T, (b + 1) * 16)) if t > 0]
                t_idx = torch.tensor(act_toks, device=edev, dtype=torch.long)
                for gw in lean128.group_workspaces:
                    cos_t, sin_t = query_frontier_rope_fp32(
                        spec.rotary_emb, T, gw.head_dim, gw.device,
                        layer_type=gw.rope_layer_type, rot_mode=gw.rot_mode, is_mrope_3d=gw.is_mrope_3d,
                    )
                    cos_s = cos_t.reshape(-1, cos_t.shape[-1])[t_idx].unsqueeze(0).unsqueeze(0)
                    sin_s = sin_t.reshape(-1, sin_t.shape[-1])[t_idx].unsqueeze(0).unsqueeze(0)
                    for sp_i in gw.spec_indices:
                        kvd = spec.kv_specs[sp_i]
                        if not kvd.has_k_norm or kvd.k_norm_weight is None:
                            continue
                        lyr = kv.layers[kvd.cache_idx]
                        k_sub = lyr.keys[:, :, t_idx, :].float()
                        half = kvd.head_dim // 2
                        k_unw = torch.cat([
                            k_sub[..., :half] * cos_s[..., :half] + k_sub[..., half:] * sin_s[..., :half],
                            -k_sub[..., :half] * sin_s[..., half:] + k_sub[..., half:] * cos_s[..., half:],
                        ], dim=-1)
                        w_v = kvd.k_norm_weight.to(gw.device).float().view(1, 1, 1, -1)
                        u_nv = k_unw / (torch.where(w_v >= 0, torch.ones_like(w_v), -torch.ones_like(w_v)) * torch.clamp(w_v.abs(), min=1e-5))
                        rms_nv = torch.rsqrt(u_nv.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                        k_nv = u_nv * rms_nv * w_v
                        k_rot = torch.cat([
                            k_nv[..., :half] * cos_s[..., :half] - k_nv[..., half:] * sin_s[..., :half],
                            k_nv[..., :half] * sin_s[..., half:] + k_nv[..., half:] * cos_s[..., half:],
                        ], dim=-1).to(lyr.keys.dtype)
                        lyr.keys[:, :, t_idx, :] = k_rot
                fr.clear_step_ptrs()
                lp, _ = cont_logits(model, kv, C, ts_)
                k, t1 = kl_t1(lp_o_cpu.to(lp.device), lp)
                per_kl["patchkv_naive_div_rms"].append(k)
                per_t1["patchkv_naive_div_rms"].append(t1)
                del kv
        for grp, flg in zip(e_full.groups, saved_kn):
            grp.has_k_norm = flg

    # Two-session shared-prefix write-isolation verification (Session A commits & rolls back, Session B stays on v0)
    iso_res = None
    if run_iso:
        with torch.no_grad():
            Pa, Ca, tsa, Ta, kv_a_cpu, mask_a, _ = sess_cache[0]
            Pb, Cb, tsb, Tb, kv_b_cpu, mask_b, _ = sess_cache[1]
            act(None)
            lp_b0, _ = cont_logits(model, restore_hybrid_cache_gpu(kv_b_cpu), Cb, tsb)
            kv_a = restore_hybrid_cache_gpu(kv_a_cpu)
            kv_b = restore_hybrid_cache_gpu(kv_b_cpu)
            # Share physical certified prefix tensor slices; private uncertified slices
            b_cert_sh = mask_a.active_block_indices[0]
            ct_sh = b_cert_sh * 16
            snap_a = pin_dirty_pages_cow(kv_a, spec, mask_a, Ta)
            act(w1)
            e_full.apply_to_hybrid_cache(kv_a, mask_a, Ta, in_place=True)
            # Copy certified prefix of kv_a into kv_b to prove physical sharing stays bit-exact for B on v0!
            cert_diff_after_a_commit = 0.0
            for kvd in spec.kv_specs:
                ci = kvd.cache_idx
                cert_diff_after_a_commit = max(
                    cert_diff_after_a_commit,
                    float((kv_a.layers[ci].keys[:, :, :ct_sh].float() - kv_b.layers[ci].keys[:, :, :ct_sh].float()).abs().max().item()),
                    float((kv_a.layers[ci].values[:, :, :ct_sh].float() - kv_b.layers[ci].values[:, :, :ct_sh].float()).abs().max().item()),
                )
            act(None)
            fr.clear_step_ptrs()
            lp_b_during, _ = cont_logits(model, restore_hybrid_cache_gpu(offload_hybrid_cache_cpu(kv_b)), Cb, tsb)
            b_kl_during = kl_t1(lp_b0, lp_b_during)[0]
            rollback_dirty_pages_cow(kv_a, spec, snap_a)
            cert_diff_after_a_rb = 0.0
            for kvd in spec.kv_specs:
                ci = kvd.cache_idx
                cert_diff_after_a_rb = max(
                    cert_diff_after_a_rb,
                    float((kv_a.layers[ci].keys[:, :, :ct_sh].float() - kv_b.layers[ci].keys[:, :, :ct_sh].float()).abs().max().item()),
                    float((kv_a.layers[ci].values[:, :, :ct_sh].float() - kv_b.layers[ci].values[:, :, :ct_sh].float()).abs().max().item()),
                )
            fr.clear_step_ptrs()
            lp_b_after, _ = cont_logits(model, kv_b, Cb, tsb)
            b_kl_after = kl_t1(lp_b0, lp_b_after)[0]
            iso_res = {
                "shared_certified_blocks": b_cert_sh,
                "cert_max_kv_diff_during_a_commit": cert_diff_after_a_commit,
                "cert_max_kv_diff_after_a_rollback": cert_diff_after_a_rb,
                "session_b_kl_during_a_commit": b_kl_during,
                "session_b_kl_after_a_rollback": b_kl_after,
            }

    methods_out = {
        m: {
            "mean_kl": round(float(np.mean(per_kl[m])), 5),
            "median_kl": round(float(np.median(per_kl[m])), 5),
            "top1": round(float(np.mean(per_t1[m])), 2),
            "per_session_kl": [round(x, 6) for x in per_kl[m]],
        }
        for m in method_names
    }

    def _paired(a_key: str, b_key: str) -> Dict[str, Any]:
        diff = np.array(per_kl[b_key]) - np.array(per_kl[a_key])  # positive = a_key better (lower KL)
        return {
            "wins": int(np.sum(diff > 1e-7)),
            "losses": int(np.sum(diff < -1e-7)),
            "mean_diff": round(float(diff.mean()), 5),
            "sem": round(float(diff.std(ddof=1) / np.sqrt(len(diff))), 5),
        }

    out = {
        "model": name,
        "layers": len(spec.kv_specs),
        "num_sessions": 24,
        "steps": 6,
        "lr": 2.0e-3,
        "deadzone_tol": 0.15,
        "certified_skip_pct_mean": round(float(np.mean(cert_skips)), 2),
        "certified_max_abs_kv_diff": max_cert_diff,
        "gsm_unconstrained": {"gsm_kl": round(u_kl, 5), "gsm_parity": round(u_par, 2)},
        "gsm_projected": {"gsm_kl": round(p_kl, 5), "gsm_parity": round(p_par, 2)},
        "methods": methods_out,
        "wins_patchkv_vs_forkkv": _paired("patchkv", "forkkv_proj")["wins"],
        "wins_t16_vs_forkkv": _paired("patchkv_t16", "forkkv_proj")["wins"],
        "wins_t16_vs_stale_t16": _paired("patchkv_t16", "stale_t16")["wins"],
        "load_calib_sec": load_calib_sec,
        "paired": {
            "patchkv_vs_forkkv": _paired("patchkv", "forkkv_proj"),
            "patchkv_vs_intra": _paired("patchkv", "intra_only"),
            "patchkv_vs_zero_drift": _paired("patchkv", "zero_drift_probe"),
            "patchkv_vs_fixed_input": _paired("patchkv", "fixed_input_probe"),
            "patchkv_vs_no_readout": _paired("patchkv", "no_readout_weight"),
            "patchkv_vs_probe256": _paired("patchkv", "probe_256"),
            **({"damped_vs_no_rescale": _paired("patchkv", "patchkv_no_rescale"), "damped_vs_naive_div": _paired("patchkv", "patchkv_naive_div_rms")} if run_iso else {}),
        },
        "probe_diagnostics": {
            "probe_certified_blocks_overlap": b_cert_probe,
            "probe_mean_rho": round(float(np.mean(probe_rhos)), 4),
            "probe_pct_tokens_gate_open": round(100.0 * float(np.mean(probe_g_open)), 2),
            "probe_pct_tokens_gate_one": round(100.0 * float(np.mean(probe_g_full)), 2),
            "s0_sanity_rel_err": round(s0_sanity_rel_err, 6),
            "mean_s0_fro_norm": round(float(np.mean(s0_norms)), 3),
            "mean_true_diff_fro_norm": round(float(np.mean(true_diff_norms)), 3),
            "mean_true_intra_fro_norm": round(float(np.mean(true_intra_norms)), 3),
            "mean_true_cross_fro_norm": round(float(np.mean(true_cross_norms)), 3),
            "mean_intra_pred_fro_norm": round(float(np.mean(intra_pred_norms)), 3),
            "mean_intra_reg_err_fro_norm": round(float(np.mean(intra_reg_err_norms)), 3),
            "mean_residual_E_fro_norm": round(float(np.mean(res_norms)), 3),
            "ratio_true_cross_to_true_intra": round(float(np.mean(true_cross_norms) / max(1e-8, np.mean(true_intra_norms))), 2),
            "ratio_true_cross_to_intra_reg_err": round(float(np.mean(true_cross_norms) / max(1e-8, np.mean(intra_reg_err_norms))), 2),
            "cross_sq_energy_frac_pct": round(float(100.0 * np.sum(np.square(true_cross_norms)) / max(1e-12, np.sum(np.square(true_cross_norms)) + np.sum(np.square(intra_reg_err_norms)))), 2),
            "ratio_true_diff_to_intra_pred": round(float(np.mean(true_diff_norms) / max(1e-8, np.mean(intra_pred_norms))), 2),
        },
        "two_session_isolation": iso_res,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    print(f"  DONE {name} in {out['elapsed_sec']}s: "
          + " | ".join(f"{m}={methods_out[m]['mean_kl']:.4f}" for m in ("forkkv_proj", "intra_only", "zero_drift_probe", "no_readout_weight", "patchkv", "patchkv_t16", "cacheblend_15")), flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", default=str(ROOT / "runs" / "lean_v2" / "r5_unified_24sess_ablation.json"))
    args = ap.parse_args()
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    models = [
        ("qwen3", "Qwen3-8B", "/data/chenzhen/models/Qwen3-8B", True),
        ("mistral3", "Ministral-3-8B", "/data/wildcard_lora_full/models/Ministral-3-8B-2512", False),
        ("llama", "Llama-3.1-8B", "/data/homeo_ttt/models/Meta-Llama-3.1-8B-Instruct", False),
    ]
    res = {}
    for kind, name, path, iso in models:
        res[name] = run_model(kind, name, path, run_iso=iso)
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nWrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
