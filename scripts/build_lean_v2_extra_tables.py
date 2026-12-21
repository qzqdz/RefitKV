#!/usr/bin/env python3
"""Generates Table (4-way attribution + 80-request Legacy-vs-Lean queue A/B) from runs/lean_v2/mvp_qwen3_8b_v2.json."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "lean_v2" / "mvp_qwen3_8b_v2.json"
OUT = ROOT / "paper" / "sections" / "tab_attribution.tex"


def main() -> None:
    d = json.loads(RUN.read_text(encoding="utf-8"))
    c3 = d["check3_four_way_attribution"]
    c4 = d["check4_live_80req_h100_queue"]
    m4 = c4["modes"]
    p4 = c4["paired_vs_forkkv_proj"]

    b = c3["base_unadapted"]
    u = c3["unconstrained_lora_reprefill_16step"]
    pr = c3["projected_lora_reprefill_16step"]
    fk = c3["forkkv_proj_zero_writeback"]
    ln = c3["lean_patchkv_strict_cert"]
    t16 = c3["lean_patchkv_t16_strict_cert"]

    g_uncon = b["adapted_task_nll"] - u["adapted_task_nll"]
    def _kept(nll: float) -> str:
        return f"{100.0 * (b['adapted_task_nll'] - nll) / g_uncon:.1f}"

    part_a = "\n".join([
        f"Base (unadapted) & {b['adapted_task_nll']:.3f} & 0.0 & {b['gsm8k_kl_drift']:.4f} & {b['gsm8k_token_parity_pct']:.1f} & -- & -- \\\\",
        f"Unconstrained LoRA (Re-Prefill) & \\textbf{{{u['adapted_task_nll']:.3f}}} & 100.0 & {u['gsm8k_kl_drift']:.4f} & {u['gsm8k_token_parity_pct']:.1f} & -- & -- \\\\",
        f"Projected LoRA (Re-Prefill) & {pr['adapted_task_nll']:.3f} & {_kept(pr['adapted_task_nll'])} & \\textbf{{{pr['gsm8k_kl_drift']:.4f}}} & \\textbf{{{pr['gsm8k_token_parity_pct']:.1f}}} & 0.0000 & 100.0 \\\\",
        f"ForkKV-Proj (stale cache) & {fk['adapted_task_nll']:.3f} & {_kept(fk['adapted_task_nll'])} & {pr['gsm8k_kl_drift']:.4f} & {pr['gsm8k_token_parity_pct']:.1f} & {fk['kl_vs_projected_reprefill']:.4f} & {fk['top1_vs_projected_reprefill_pct']:.1f} \\\\",
        f"\\textbf{{PatchKV}} & {ln['adapted_task_nll']:.3f} & {_kept(ln['adapted_task_nll'])} & {pr['gsm8k_kl_drift']:.4f} & {pr['gsm8k_token_parity_pct']:.1f} & {ln['kl_vs_projected_reprefill']:.4f} & {ln['top1_vs_projected_reprefill_pct']:.1f} \\\\",
        f"\\textbf{{PatchKV-T16}} & {t16['adapted_task_nll']:.3f} & {_kept(t16['adapted_task_nll'])} & {pr['gsm8k_kl_drift']:.4f} & {pr['gsm8k_token_parity_pct']:.1f} & \\textbf{{{t16['kl_vs_projected_reprefill']:.4f}}} & \\textbf{{{t16['top1_vs_projected_reprefill_pct']:.1f}}} \\\\",
    ])

    q_rows_spec = [
        ("full_reprefill", "Full Re-Prefill", False),
        ("forkkv_proj", "ForkKV-Proj", False),
        ("legacy_window_patchkv", "Unbatched 512-SVD, approx.\\ undo", False),
        ("lean_patchkv_1fwd128_cow", "PatchKV (128-tok probe, CoW)", True),
        ("lean_patchkv_t16_1fwd128_cow", "PatchKV-T16 (128-tok probe, CoW)", True),
        ("lean_patchkv_0fwd_cow", "PatchKV (0-forward probe, CoW)", True),
    ]
    part_b_lines = []
    for key, label, bold in q_rows_spec:
        r = m4[key]
        wtl10 = p4[key]["joint_010_wtl"]
        wtl20 = p4[key]["joint_020_wtl"]
        lab = f"\\textbf{{{label}}}" if bold else label
        syn_str = f"{r['ttt_commit_mean_synth_ms']:.1f}" if r["ttt_commit_mean_synth_ms"] > 0 else "0.0"
        wtl_str = f"{wtl10[0]}/{wtl10[2]} , {wtl20[0]}/{wtl20[2]}" if key != "forkkv_proj" else "--"
        undo_str = f"{r['undo_mean_kl_nats']:.4f}" if r["undo_mean_kl_nats"] > 0 else "0.0000"
        part_b_lines.append(
            f"{lab} & {syn_str} & {r['ttft_p50_ms']:.1f} / {r['ttft_p99_ms']:,.1f} & {r['ttft_500_count']}/80 & "
            f"{r['joint_500_010_count']} / {r['joint_500_020_count']} & {undo_str} & {wtl_str} \\\\"
        )
    part_b = "\n".join(part_b_lines)

    tex = (
        "\\begin{table*}[t]\n"
        "\\centering\n"
        "\\caption{Attribution of projection and synthesis design on Qwen3-8B (H100). "
        "Part A separates projection cost from cache error across a 16-step TTT commit on held-out tool hotfix and GSM8K prompts. "
        "Part B compares unbatched 512-token SVD synthesis and approximate undo against batched 128-token synthesis and dirty-page CoW rollback in an 80-request 8K live queue (4 sessions, 0.8 requests per second). W/L lists paired wins and losses against ForkKV-Proj at 500\\,ms under 0.10 and 0.20\\,nats (remaining requests of 80 tie).}\n"
        "\\label{tab:attribution}\n"
        "\\footnotesize\n"
        "\\renewcommand{\\arraystretch}{0.94}\n"
        "\\setlength{\\tabcolsep}{2.8pt}\n"
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lcccccc@{}}\n"
        "\\toprule\n"
        "\\multicolumn{7}{@{}l}{\\textit{Part A. Four-way attribution of projection and cache maintenance (16-step TTT, Qwen3-8B)}} \\\\\n"
        "\\textbf{Configuration} & \\textbf{Target NLL} & \\textbf{Gain Kept (\\%)} & \\textbf{GSM8K KL} & \\textbf{GSM8K Parity (\\%)} & \\textbf{Cache KL} & \\textbf{Top-1 (\\%)} \\\\\n"
        "\\midrule\n"
        + part_a
        + "\n\\midrule\n"
        "\\multicolumn{7}{@{}l}{\\textit{Part B. Synthesis and rollback ablation in an 80-request 8K live queue (Qwen3-8B, 0.8 requests per second)}} \\\\\n"
        "\\textbf{Method} & \\textbf{TTT Synth (ms)} & \\textbf{P50 / P99 TTFT (ms)} & \\textbf{Within 500\\,ms} & \\textbf{Joint 0.10 / 0.20} & \\textbf{Undo KL} & \\textbf{W/L (0.10 , 0.20)} \\\\\n"
        "\\midrule\n"
        + part_b
        + "\n\\bottomrule\n"
        "\\end{tabular*}\n"
        "\\end{table*}\n"
    )
    OUT.write_text(tex, encoding="utf-8")
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
