#!/usr/bin/env python3
"""R5 Exact Table-4-Aligned Counterfactual Probe Decomposition & Load-Time Calibration Audit.

Extends `run_lean_v2_r3_unified_ablation.py` verbatim on the EXACT SAME 6-step projected commit,
EXACT SAME 24 held-out sessions, EXACT SAME `enable_cudnn_sdp(False)` + `fr.clear_step_ptrs()`
scoring path, and EXACT SAME model paths so every single number across Table 2, Table 4, and
Section 5.4 (including `Fixed-input probe (no cross-layer)` and Qwen3-8B K-Norm non-zero ablation)
matches to the 4th decimal place.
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
from ltkv.lean_patchkv import LeanBatchedPatchSynthesizer, compute_strict_exact_prefix_certificate
from run_evokv_h100_scaleup import offload_hybrid_cache_cpu, restore_hybrid_cache_gpu
from run_evokv_multimodel_accuracy import build_benchmark_workloads
from run_h100_r6_closure import FastGroupFusedGateRunner, _core_bundle_path
from run_h100_v2_sql_and_live_serving import _activate_slot_weights
from run_lean_v2_accuracy import cont_logits, kl_t1, load_model


def run_model(kind: str, name: str, path: str, run_knorm: bool = False) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print(f"\n=== [R5 Exact Table-4 Counterfactual] {name} ===", flush=True)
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

    # Exact projected manager + load-time calibration wall clock
    mgr = FrontierEvoKVManager(model, spec, lora_rank=8, lora_alpha=16.0, cap_rank=64, shield_enabled=True)
    torch.cuda.synchronize()
    t_cal0 = time.perf_counter()
    mgr.calibrate_subspaces_and_wrap([anc], gsm_cal, disj)
    torch.cuda.synchronize()
    calib_sec = time.perf_counter() - t_cal0
    for w in mgr.wrapped_modules.values():
        w.deadzone_tol = 0.15

    probe128 = mgr.active_anchor_snippets[0][:, :128].contiguous().to(edev)
    lean128 = LeanBatchedPatchSynthesizer(mgr, fit_ids=probe128, max_rope_len=4096, inter_rank=8)

    # Capture EXACT pre-commit layer inputs x_attn^(0)[li] on probe128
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
        s0_128 = lean128.cache_version_fit_states("base")
    for h in cap_hooks:
        h.remove()

    # Exact same 6-step projected TTT commit (seed=303, lr=2e-3)
    _ckpt_on()
    hk = model.register_forward_pre_hook(_ck)
    mgr.run_online_lora_ttt_and_build_patch(
        "ttt", ttt_ids, steps=6, lr=2.0e-3, use_wiener_cov=True,
        use_interlayer_coupling=False, inter_rank=0, seed=303,
    )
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
    s0_rel_err = float(np.mean([float((a - b).norm().item() / max(b.norm().item(), 1e-8)) for a, b in zip(s0_chk, s0_128)]))
    s_local_exact = _build_fixed_input_states(w1)
    act(w1)
    s1_128 = lean128.cache_version_fit_states("ttt")

    # Exact Frobenius decomposition
    n_tot, n_loc, n_cross, n_pred, n_reg = [], [], [], [], []
    with torch.no_grad():
        for g_idx, gw in enumerate(lean128.group_workspaces):
            ldev = gw.device
            Lg, d_kv = len(gw.spec_indices), gw.d_kv
            Bk_l, Ak_l, Bv_l, Av_l = [], [], [], []
            for li in gw.decoder_indices:
                Bk, Ak = w1[(li, "attn.k_proj")]
                Bv, Av = w1[(li, "attn.v_proj")]
                Bk_l.append(Bk.to(ldev, torch.float32)); Ak_l.append(Ak.to(ldev, torch.float32))
                Bv_l.append(Bv.to(ldev, torch.float32)); Av_l.append(Av.to(ldev, torch.float32))
            Bk_st, Ak_st = torch.stack(Bk_l, 0), torch.stack(Ak_l, 0)
            Bv_st, Av_st = torch.stack(Bv_l, 0), torch.stack(Av_l, 0)
            gk, gv = gw.tg_stack[:, :d_kv].unsqueeze(-1), gw.tg_stack[:, d_kv:].unsqueeze(-1)
            L_intra = torch.bmm(gw.psi_stack, torch.cat([Ak_st, Av_st], 1).transpose(1, 2))
            z_pad = torch.zeros((Lg, d_kv, Bk_st.shape[2]), device=ldev, dtype=torch.float32)
            R_intra = torch.cat([torch.cat([Bk_st * gk, z_pad], 1), torch.cat([z_pad, Bv_st * gv], 1)], 2).transpose(1, 2)
            S0_g, Sloc_g, S1_g = s0_128[g_idx], s_local_exact[g_idx], s1_128[g_idx]
            pred = torch.bmm(torch.bmm(S0_g, L_intra), R_intra)
            for li_g in range(Lg):
                n_tot.append(float((S1_g[li_g] - S0_g[li_g]).norm().item()))
                n_loc.append(float((Sloc_g[li_g] - S0_g[li_g]).norm().item()))
                n_cross.append(float((S1_g[li_g] - Sloc_g[li_g]).norm().item()))
                n_pred.append(float(pred[li_g].norm().item()))
                n_reg.append(float(((Sloc_g[li_g] - S0_g[li_g]) - pred[li_g]).norm().item()))

    # Exact same 24-session evaluation with `fr.clear_step_ptrs()` before every `cont_logits`!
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
            _, mask, _ = compute_strict_exact_prefix_certificate(mgr, P, block_size=16, bf16_gemm_gate=True)
            fr.install()
            act(w1)
            kvo = model(input_ids=P, use_cache=True).past_key_values
            fr.clear_step_ptrs()
            lp_o, _ = cont_logits(model, kvo, C, ts_)
            del kvo
            sess_cache.append((P, C, ts_, T, kv_cpu, mask, lp_o.cpu()))

    per_kl: Dict[str, List[float]] = {}

    @torch.no_grad()
    def eval_v(mname: str, eng):
        act(w1)
        vals = []
        for P, C, ts_, T, kv_cpu, mask, lp_o_cpu in sess_cache:
            kv = restore_hybrid_cache_gpu(kv_cpu)
            if eng is not None:
                eng.apply_to_hybrid_cache(kv, mask, T, in_place=True)
            fr.clear_step_ptrs()
            lp, _ = cont_logits(model, kv, C, ts_)
            vals.append(kl_t1(lp_o_cpu.to(lp.device), lp)[0])
            del kv
        per_kl[mname] = vals

    eval_v("forkkv_proj", None)
    e_intra, _ = lean128.synthesize_batched(w1, None, None, alpha_zones=(0.85,)*3, beta_zones=(0.0,)*3, use_inter=False)
    eval_v("intra_only", e_intra)
    e_fix, _ = lean128.synthesize_batched(w1, s0_128, s_local_exact, alpha_zones=(0.85,)*3, beta_zones=(0.5,)*3, use_inter=True)
    eval_v("fixed_input_probe", e_fix)
    e_full, _ = lean128.synthesize_batched(w1, s0_128, s1_128, alpha_zones=(0.85,)*3, beta_zones=(0.5,)*3, use_inter=True)
    eval_v("patchkv", e_full)

    if run_knorm:
        saved_kn = [grp.has_k_norm for grp in e_full.groups]
        for grp in e_full.groups:
            grp.has_k_norm = False
        eval_v("patchkv_no_rescale", e_full)
        # Naive Div. RMS
        act(w1)
        nv_vals = []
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
                nv_vals.append(kl_t1(lp_o_cpu.to(lp.device), lp)[0])
                del kv
        per_kl["patchkv_naive_div_rms"] = nv_vals
        for grp, flg in zip(e_full.groups, saved_kn):
            grp.has_k_norm = flg

    def _pair(a_k, b_k):
        a, b = np.asarray(per_kl[a_k]), np.asarray(per_kl[b_k])
        diff = b - a
        return {
            "wins": int(np.sum(a < b)),
            "losses": int(np.sum(a > b)),
            "ties": int(np.sum(a == b)),
            "mean_red": float(diff.mean()),
            "sem": float(diff.std(ddof=1) / np.sqrt(len(diff))),
        }

    out = {
        "model": name,
        "load_calib_sec": round(calib_sec, 2),
        "s0_sanity_rel_err": s0_rel_err,
        "norms": {
            "total_S1_minus_S0": float(np.mean(n_tot)),
            "true_intra_Sloc_minus_S0": float(np.mean(n_loc)),
            "true_cross_S1_minus_Sloc": float(np.mean(n_cross)),
            "intra_ridge_pred": float(np.mean(n_pred)),
            "intra_reg_err": float(np.mean(n_reg)),
            "cross_over_intra": float(np.mean(n_cross) / max(np.mean(n_loc), 1e-9)),
            "cross_over_reg_err": float(np.mean(n_cross) / max(np.mean(n_reg), 1e-9)),
            "cross_sq_frac_pct": float(100.0 * np.sum(np.square(n_cross)) / max(np.sum(np.square(n_cross)) + np.sum(np.square(n_reg)), 1e-12)),
        },
        "mean_kl": {k: float(np.mean(v)) for k, v in per_kl.items()},
        "paired": {
            "patchkv_vs_fixed_input": _pair("patchkv", "fixed_input_probe"),
            "patchkv_vs_intra": _pair("patchkv", "intra_only"),
            "fixed_input_vs_intra": _pair("fixed_input_probe", "intra_only"),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    if run_knorm:
        out["paired"]["damped_vs_no_rescale"] = _pair("patchkv", "patchkv_no_rescale")
        out["paired"]["damped_vs_naive_div"] = _pair("patchkv", "patchkv_naive_div_rms")

    print(
        f"  DONE {name} ({out['elapsed_sec']}s, calib={out['load_calib_sec']}s) | "
        f"Stale={out['mean_kl']['forkkv_proj']:.4f} Intra={out['mean_kl']['intra_only']:.4f} "
        f"FixIn={out['mean_kl']['fixed_input_probe']:.4f} PatchKV={out['mean_kl']['patchkv']:.4f} "
        f"(PatchKV vs FixIn: {out['paired']['patchkv_vs_fixed_input']['wins']}/24) | "
        f"Norms: cross={out['norms']['true_cross_S1_minus_Sloc']:.1f}, intra={out['norms']['true_intra_Sloc_minus_S0']:.1f} "
        f"({out['norms']['cross_over_intra']:.1f}x), reg={out['norms']['intra_reg_err']:.1f} ({out['norms']['cross_over_reg_err']:.1f}x), "
        f"sq={out['norms']['cross_sq_frac_pct']:.1f}%",
        flush=True,
    )
    if run_knorm:
        print(
            f"  K-Norm {name}: Damped={out['mean_kl']['patchkv']:.4f} NoRescale={out['mean_kl']['patchkv_no_rescale']:.4f} "
            f"({out['paired']['damped_vs_no_rescale']['wins']}/24) NaiveDiv={out['mean_kl']['patchkv_naive_div_rms']:.4f} "
            f"({out['paired']['damped_vs_naive_div']['wins']}/24)",
            flush=True,
        )
    fr.uninstall()
    mgr.unwrap()
    del model, tok, spec, mgr, lean128, fr
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "runs" / "lean_v2" / "r5_counterfactual_aligned.json"))
    args = ap.parse_args()
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    models = [
        ("qwen3", "Qwen3-8B", "/data/chenzhen/models/Qwen3-8B", True),
        ("mistral3", "Ministral-3-8B", "/data/wildcard_lora_full/models/Ministral-3-8B-2512", False),
        ("llama", "Llama-3.1-8B", "/data/homeo_ttt/models/Meta-Llama-3.1-8B-Instruct", False),
    ]
    res = {}
    for kind, name, path, kn in models:
        res[name] = run_model(kind, name, path, run_knorm=kn)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
