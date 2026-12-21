#!/usr/bin/env python3
"""Per-layer KV error of stale reuse vs PatchKV variants on active pages (fraction of stale drift left)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ltkv.frontier_scaleup import FrontierEvoKVManager
from ltkv.lean_patchkv import LeanBatchedPatchSynthesizer, compute_strict_exact_prefix_certificate
from run_evokv_h100_scaleup import offload_hybrid_cache_cpu, restore_hybrid_cache_gpu
from run_evokv_multimodel_accuracy import build_benchmark_workloads
from run_h100_r6_closure import FastGroupFusedGateRunner, _core_bundle_path
from run_h100_v2_sql_and_live_serving import _activate_slot_weights
from run_lean_v2_accuracy import load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="qwen3")
    ap.add_argument("--model-name", default="Qwen3-8B")
    ap.add_argument("--model-path", default="/data/chenzhen/models/Qwen3-8B")
    ap.add_argument("--num-sessions", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()
    torch.backends.cuda.enable_cudnn_sdp(False)
    model, tok, spec = load_model(args.kind, args.model_path)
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
    lean = LeanBatchedPatchSynthesizer(mgr, fit_ids=mgr.active_anchor_snippets[0].to(edev)[:, :128].contiguous(), max_rope_len=4096, inter_rank=8)
    _activate_slot_weights(mgr, None)
    s0 = lean.cache_version_fit_states("base")
    for _gm in (model, spec.text_model):
        if hasattr(_gm, "gradient_checkpointing_enable"):
            _gm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def _hook(_m, _i):
        g = bool(torch.is_grad_enabled())
        model.train(g)
        spec.text_model.train(g)

    hk = model.register_forward_pre_hook(_hook)
    mgr.run_online_lora_ttt_and_build_patch("ttt", ttt_ids, steps=6, lr=args.lr, use_wiener_cov=True, use_interlayer_coupling=False, inter_rank=0, seed=303)
    hk.remove()
    for _gm in (model, spec.text_model):
        if hasattr(_gm, "gradient_checkpointing_disable"):
            _gm.gradient_checkpointing_disable()
    model.eval()
    w = {k: (b.clone(), a.clone()) for k, ww in mgr.wrapped_modules.items() for s, (b, a) in ww.committed_slots.items() if s == "ttt"}
    for ww in mgr.wrapped_modules.values():
        ww.excise_capsule("ttt")
    fr = FastGroupFusedGateRunner(mgr)
    fr.install()

    def act(sw):
        _activate_slot_weights(mgr, sw)
        fr.refresh_active_slots()
        fr.clear_step_ptrs()

    act(w)
    s1 = lean.cache_version_fit_states("ttt")
    nkv = len(spec.kv_specs)
    acc = {m: np.zeros((2, nkv)) for m in ("patchkv", "intra_only")}
    n = 0
    with torch.no_grad():
        for s in data["sessions"][: args.num_sessions]:
            tr = tok(s["traj_text"], return_tensors="pt", add_special_tokens=False).input_ids[:, :144]
            tr = tr[:, : (int(tr.shape[1]) // 16) * 16]
            P = torch.cat([anc, tr], 1).to(edev)
            T = int(P.shape[1])
            act(None)
            kvb = model(input_ids=P, use_cache=True).past_key_values
            kcpu = offload_hybrid_cache_cpu(kvb)
            fr.uninstall(); _activate_slot_weights(mgr, None)
            b_cert, mask, _ = compute_strict_exact_prefix_certificate(mgr, P, block_size=16, bf16_gemm_gate=True)
            fr.install()
            act(w)
            kvo = model(input_ids=P, use_cache=True).past_key_values
            t0 = b_cert * 16
            for name, use_inter in (("patchkv", True), ("intra_only", False)):
                if use_inter:
                    eng, _ = lean.synthesize_batched(w, s0, s1, alpha_zones=(0.85,) * 3, beta_zones=(0.5,) * 3, use_inter=True)
                else:
                    eng, _ = lean.synthesize_batched(w, None, None, alpha_zones=(0.85,) * 3, beta_zones=(0.0,) * 3, use_inter=False)
                kvp = restore_hybrid_cache_gpu(kcpu)
                eng.apply_to_hybrid_cache(kvp, mask, T, in_place=True)
                for j, kvd in enumerate(spec.kv_specs):
                    ci = kvd.cache_idx
                    for t_i, attr in enumerate(("keys", "values")):
                        o = getattr(kvo.layers[ci], attr)[:, :, t0:T].float()
                        b = getattr(kvb.layers[ci], attr)[:, :, t0:T].float()
                        p = getattr(kvp.layers[ci], attr)[:, :, t0:T].float()
                        acc[name][t_i, j] += float((p - o).norm() / ((b - o).norm() + 1e-6))
                del kvp
            n += 1
            del kvb, kvo
            torch.cuda.empty_cache()
    out = {m: dict(keys=(v[0] / n).round(4).tolist(), values=(v[1] / n).round(4).tolist()) for m, v in acc.items()}
    out["model"] = args.model_name
    Path(args.out_json).write_text(json.dumps(out, indent=1))
    print(json.dumps({m: (float(np.mean(v["keys"])), float(np.mean(v["values"]))) for m, v in out.items() if m != "model"}))


if __name__ == "__main__":
    main()
