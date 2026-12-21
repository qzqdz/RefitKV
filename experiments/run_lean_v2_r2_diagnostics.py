#!/usr/bin/env python3
"""Fast R2 reviewer diagnostics on H100:
  Check A (C001): Active 128-token probe signal norms (`||S1 - S0||_F`, `||S0 F_intra G_intra||_F`,
                  `||E_c||_F`, token gate activation `g>0` / `g==1`, overlap with certified prefix = 0)
                  and controlled zero-drift probe ablation (`S1 := S0`) on 24 sessions.
  Check B (C003/C005): Live cross-page append (+24 toks across page boundary) -> nested commit
                  inside open window -> truncate-to-window-start rollback -> subsequent fresh commit
                  bit-exactness verification (`max |dK|, |dV| = 0.0`, `KL = 0.000000`).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch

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
from run_h100_v2_sql_and_live_serving import _activate_slot_weights
from run_lean_v2_accuracy import cont_logits, kl_t1, load_model


def run_model(kind: str, name: str, path: str, run_trace: bool) -> dict:
    t0 = time.perf_counter()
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

    mgr = FrontierEvoKVManager(model, spec, lora_rank=8, lora_alpha=16.0, cap_rank=64, shield_enabled=True)
    mgr.calibrate_subspaces_and_wrap([anc], gsm_cal, disj)
    for w in mgr.wrapped_modules.values():
        w.deadzone_tol = 0.15

    probe128 = mgr.active_anchor_snippets[0].to(edev)[:, :128].contiguous()
    lean = LeanBatchedPatchSynthesizer(mgr, fit_ids=probe128, max_rope_len=4096, inter_rank=8)

    # Probe gate / rho statistics across all layers & 4 linear groups on non-sink tokens 1..127
    probe_rhos = []
    probe_g_open = []
    probe_g_full = []
    hooks = []

    def _mk_hk(mod):
        def _hk(_m, args):
            if mod.v_core is None:
                return
            x = args[0].detach()
            x2 = x[0] if x.dim() == 3 else x
            if x2.shape[0] <= 1:
                return
            x2 = x2[1:].float()  # non-sink tokens 1..127
            proj = x2 @ mod.v_core.float()
            rem = torch.clamp(1.0 - (proj * proj).sum(-1) / ((x2 * x2).sum(-1) + 1e-12), min=0.0)
            rho = torch.sqrt(torch.clamp(rem, min=1e-12))
            g = torch.clamp((rho - 0.15) / 0.025, 0.0, 1.0)
            probe_rhos.append(float(rho.mean().item()))
            probe_g_open.append(float((g > 0.0).float().mean().item()))
            probe_g_full.append(float((g >= 0.999).float().mean().item()))
        return _hk

    _activate_slot_weights(mgr, None)
    b_cert_probe, _, st_probe = compute_strict_exact_prefix_certificate(mgr, probe128, block_size=16, bf16_gemm_gate=False)
    for w in mgr.wrapped_modules.values():
        hooks.append(w.register_forward_pre_hook(_mk_hk(w)))
    with torch.no_grad():
        _ = model(input_ids=probe128, use_cache=False)
    for h in hooks:
        h.remove()

    s0 = lean.cache_version_fit_states("base")

    # Train 6-step TTT slot `w1` (identical to acc_*.json!)
    def _train(slot_name: str, ids: torch.Tensor, seed: int):
        for _gm in (model, spec.text_model):
            if hasattr(_gm, "gradient_checkpointing_enable"):
                _gm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        def _ck(_m, _i):
            g = bool(torch.is_grad_enabled())
            model.train(g)
            spec.text_model.train(g)

        hk = model.register_forward_pre_hook(_ck)
        mgr.run_online_lora_ttt_and_build_patch(
            slot_name, ids, steps=6, lr=2.0e-3, use_wiener_cov=True, use_interlayer_coupling=False, inter_rank=0, seed=seed
        )
        hk.remove()
        for _gm in (model, spec.text_model):
            if hasattr(_gm, "gradient_checkpointing_disable"):
                _gm.gradient_checkpointing_disable()
        model.eval()
        spec.text_model.eval()
        w_out = {k: (b.clone(), a.clone()) for k, ww in mgr.wrapped_modules.items() for s, (b, a) in ww.committed_slots.items() if s == slot_name}
        for ww in mgr.wrapped_modules.values():
            ww.excise_capsule(slot_name)
        return w_out

    w1 = _train("ttt1", ttt_ids, seed=303)

    fr = FastGroupFusedGateRunner(mgr)
    fr.install()

    def act(sw):
        _activate_slot_weights(mgr, sw)
        fr.refresh_active_slots()
        fr.clear_step_ptrs()

    act(w1)
    s1 = lean.cache_version_fit_states("ttt1")

    # Measure exact Frobenius norms of `S1 - S0`, `S0 F_intra G_intra`, and `E_c` on probe
    true_diff_norms, intra_pred_norms, res_norms, s0_norms = [], [], [], []
    with torch.no_grad():
        for g_idx, gw in enumerate(lean.group_workspaces):
            ldev = gw.device
            Lg = len(gw.spec_indices)
            d_kv = gw.d_kv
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
            S0_g, S1_g = s0[g_idx], s1[g_idx]
            diff = S1_g - S0_g
            pred = torch.bmm(torch.bmm(S0_g, L_intra), R_intra)
            E = diff - pred
            for li_g in range(Lg):
                s0_norms.append(float(S0_g[li_g].norm().item()))
                true_diff_norms.append(float(diff[li_g].norm().item()))
                intra_pred_norms.append(float(pred[li_g].norm().item()))
                res_norms.append(float(E[li_g].norm().item()))

    # Controlled zero-drift probe ablation (`S1 := S0`) vs real active probe (`S1 = s1`) on all 24 sessions!
    sessions = []
    for s in data["sessions"][:24]:
        tr = tok(s["traj_text"], return_tensors="pt", add_special_tokens=False).input_ids[:, :144]
        tr = tr[:, : (int(tr.shape[1]) // 16) * 16]
        q = tok(s["query_prompt"], return_tensors="pt", add_special_tokens=False).input_ids
        a = tok(s["target_continuation"], return_tensors="pt", add_special_tokens=False).input_ids
        sessions.append(dict(prefix=torch.cat([anc, tr], 1).to(edev), cont=torch.cat([q, a], 1).to(edev), t_start=int(q.shape[1])))

    kls = {m: [] for m in ("forkkv_proj", "intra_only", "zero_drift_probe", "real_active_probe")}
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
            lp_o, _ = cont_logits(model, kvo, C, ts_)
            del kvo

            # 1) ForkKV-Proj
            kv = restore_hybrid_cache_gpu(kv_cpu); fr.clear_step_ptrs()
            kls["forkkv_proj"].append(kl_t1(lp_o, cont_logits(model, kv, C, ts_)[0])[0]); del kv

            # 2) Intra-only
            e_in, _ = lean.synthesize_batched(w1, None, None, alpha_zones=(0.85,)*3, beta_zones=(0.0,)*3, use_inter=False)
            kv = restore_hybrid_cache_gpu(kv_cpu)
            e_in.apply_to_hybrid_cache(kv, mask, T, in_place=True); fr.clear_step_ptrs()
            kls["intra_only"].append(kl_t1(lp_o, cont_logits(model, kv, C, ts_)[0])[0]); del kv

            # 3) Zero-drift probe (`S1 := S0`, pure intra-bias cancellation!)
            e_zd, _ = lean.synthesize_batched(w1, s0, s0, alpha_zones=(0.85,)*3, beta_zones=(0.5,)*3, use_inter=True)
            kv = restore_hybrid_cache_gpu(kv_cpu)
            e_zd.apply_to_hybrid_cache(kv, mask, T, in_place=True); fr.clear_step_ptrs()
            kls["zero_drift_probe"].append(kl_t1(lp_o, cont_logits(model, kv, C, ts_)[0])[0]); del kv

            # 4) Real active probe (`S1 = s1`)
            e_rl, _ = lean.synthesize_batched(w1, s0, s1, alpha_zones=(0.85,)*3, beta_zones=(0.5,)*3, use_inter=True)
            kv = restore_hybrid_cache_gpu(kv_cpu)
            e_rl.apply_to_hybrid_cache(kv, mask, T, in_place=True); fr.clear_step_ptrs()
            kls["real_active_probe"].append(kl_t1(lp_o, cont_logits(model, kv, C, ts_)[0])[0]); del kv

    # Check B: Concrete Cross-Page Append -> Nested Commit -> Truncate Rollback -> Fresh Commit trace
    trace_res = None
    if run_trace:
        fr.uninstall()
        b2_txt = data["continual_bulletins"][0] if isinstance(data["continual_bulletins"][0], str) else str(data["continual_bulletins"][0])
        b3_txt = data["continual_bulletins"][1] if isinstance(data["continual_bulletins"][1], str) else str(data["continual_bulletins"][1])
        w2 = _train("ttt2", tok(b2_txt, return_tensors="pt", add_special_tokens=True).input_ids[:, :384], seed=401)
        w3 = _train("ttt3", tok(b3_txt, return_tensors="pt", add_special_tokens=True).input_ids[:, :384], seed=402)
        fr.install()

        S0_tr = sessions[0]
        P0, C0, ts0 = S0_tr["prefix"], S0_tr["cont"], S0_tr["t_start"]
        T_open = int(P0.shape[1])  # 464 (29 pages)
        with torch.no_grad():
            act(None)
            kv_init = model(input_ids=P0, use_cache=True).past_key_values
            kv_init_cpu = offload_hybrid_cache_cpu(kv_init)
            lp_init, _ = cont_logits(model, restore_hybrid_cache_gpu(kv_init_cpu), C0, ts0)

            fr.uninstall(); _activate_slot_weights(mgr, None)
            b_cert0, mask0, _ = compute_strict_exact_prefix_certificate(mgr, P0, block_size=16, bf16_gemm_gate=True)
            fr.install()

            # Open window at v0 (`T_open=464`, 29 pages, pin dirty pages `b_cert0..28`)
            kv_live = restore_hybrid_cache_gpu(kv_init_cpu)
            snap = pin_dirty_pages_cow(kv_live, spec, mask0, T_open)
            s_fit_open = s0

            # Commit 1: v0 -> v1
            act(w1)
            e1, _ = lean.synthesize_batched(w1, s_fit_open, s1, alpha_zones=(0.85,)*3, beta_zones=(0.5,)*3, use_inter=True)
            e1.apply_to_hybrid_cache(kv_live, mask0, T_open, in_place=True)

            # Decode & append 24 trial tokens crossing page boundary (464 -> 488 = 31 pages, partial tail 8 toks!)
            trial_toks = C0[:, :24]
            fr.clear_step_ptrs()
            kv_live = model(input_ids=trial_toks, past_key_values=kv_live, use_cache=True).past_key_values
            T_after_append = int(kv_live.layers[0].keys.shape[2])  # 488

            # Nested Commit 2 inside open window (`w1 + w2`), reusing original `snap`!
            w12 = {k: (torch.cat([w1[k][0], w2[k][0]], 1), torch.cat([w1[k][1], w2[k][1]], 0)) for k in w1}
            act(w12)
            s12 = lean.cache_version_fit_states("ttt12")
            nb_app = (T_after_append + 15) // 16
            mask_app = BlockActivityMask(16, list(range(b_cert0, nb_app)), nb_app)
            e2, _ = lean.synthesize_batched(w2, s1, s12, alpha_zones=(0.85,)*3, beta_zones=(0.5,)*3, use_inter=True)
            e2.apply_to_hybrid_cache(kv_live, mask_app, T_after_append, in_place=True)

            # Truncate-to-window-start rollback: truncates 488 -> 464, copies back `snap`, restores `v0` & `s_fit_open`!
            rollback_dirty_pages_cow(kv_live, spec, snap)
            T_after_rb = int(kv_live.layers[0].keys.shape[2])
            act(None)
            max_kv_diff = 0.0
            ref_init = restore_hybrid_cache_gpu(kv_init_cpu)
            for kvd in spec.kv_specs:
                ci = kvd.cache_idx
                max_kv_diff = max(
                    max_kv_diff,
                    float((kv_live.layers[ci].keys.float() - ref_init.layers[ci].keys.float()).abs().max().item()),
                    float((kv_live.layers[ci].values.float() - ref_init.layers[ci].values.float()).abs().max().item()),
                )
            fr.clear_step_ptrs()
            lp_rb, _ = cont_logits(model, restore_hybrid_cache_gpu(offload_hybrid_cache_cpu(kv_live)), C0, ts0)
            rb_kl = kl_t1(lp_init, lp_rb)[0]

            # Fresh subsequent commit `v0 -> v3` after rollback vs clean fresh session `v0 -> v3`
            act(w3)
            s3 = lean.cache_version_fit_states("ttt3")
            e3, _ = lean.synthesize_batched(w3, s_fit_open, s3, alpha_zones=(0.85,)*3, beta_zones=(0.5,)*3, use_inter=True)
            e3.apply_to_hybrid_cache(kv_live, mask0, T_open, in_place=True)
            e3.apply_to_hybrid_cache(ref_init, mask0, T_open, in_place=True)
            fr.clear_step_ptrs()
            lp_post_rb, _ = cont_logits(model, kv_live, C0, ts0)
            fr.clear_step_ptrs()
            lp_fresh, _ = cont_logits(model, ref_init, C0, ts0)
            recommit_kl = kl_t1(lp_fresh, lp_post_rb)[0]

        trace_res = {
            "T_open": T_open,
            "pages_open": T_open // 16,
            "certified_blocks": b_cert0,
            "pinned_blocks": len(snap.active_block_indices),
            "appended_tokens": 24,
            "T_after_append": T_after_append,
            "pages_after_append": nb_app,
            "T_after_rollback": T_after_rb,
            "pages_after_rollback": T_after_rb // 16,
            "rollback_max_abs_kv_diff": max_kv_diff,
            "rollback_kl_vs_v0": rb_kl,
            "subsequent_v3_recommit_kl_vs_fresh": recommit_kl,
        }

    out = {
        "model": name,
        "probe_certified_blocks_overlap": b_cert_probe,
        "probe_mean_rho": round(float(np.mean(probe_rhos)), 4),
        "probe_pct_tokens_gate_open": round(100.0 * float(np.mean(probe_g_open)), 2),
        "probe_pct_tokens_gate_one": round(100.0 * float(np.mean(probe_g_full)), 2),
        "mean_s0_fro_norm": round(float(np.mean(s0_norms)), 3),
        "mean_true_diff_fro_norm": round(float(np.mean(true_diff_norms)), 3),
        "mean_intra_pred_fro_norm": round(float(np.mean(intra_pred_norms)), 3),
        "mean_residual_E_fro_norm": round(float(np.mean(res_norms)), 3),
        "ratio_true_diff_to_intra_pred": round(float(np.mean(true_diff_norms) / max(1e-8, np.mean(intra_pred_norms))), 2),
        "ablation_24sess_mean_kl": {k: round(float(np.mean(v)), 5) for k, v in kls.items()},
        "wins_real_probe_vs_zero_drift_probe": sum(1 for a, b in zip(kls["real_active_probe"], kls["zero_drift_probe"]) if a < b),
        "cross_page_rollback_trace": trace_res,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", default=str(ROOT / "runs" / "lean_v2" / "r2_probe_and_rollback_diag.json"))
    args = ap.parse_args()
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    res = {}
    res["Qwen3-8B"] = run_model("qwen3", "Qwen3-8B", "/data/chenzhen/models/Qwen3-8B", run_trace=True)
    res["Ministral-3-8B"] = run_model("mistral3", "Ministral-3-8B", "/data/wildcard_lora_full/models/Ministral-3-8B-2512", run_trace=False)
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
