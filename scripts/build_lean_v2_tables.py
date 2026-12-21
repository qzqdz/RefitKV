#!/usr/bin/env python3
"""Builds Lean-PatchKV v2 evaluation tables (LaTeX) from runs/lean_v2/*.json."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "lean_v2"
OUT = ROOT / "paper" / "sections"

ACC_ORDER = [
    ("qwen3_1p7b", "Qwen3-1.7B"), ("qwen3_4b", "Qwen3-4B"), ("qwen3_8b", "Qwen3-8B"),
    ("ministral_3b", "Ministral-3-3B"), ("ministral_8b", "Ministral-3-8B"),
    ("gemma4_e4b", "Gemma-4-E4B"), ("llama31_8b", "Llama-3.1-8B"),
]


def f3(x: float) -> str:
    return f"{x:.3f}" if x >= 0.0995 else f"{x:.4f}"


def build_accuracy() -> None:
    u_path = RUNS / "r3_unified_24sess_ablation.json"
    unified = json.loads(u_path.read_text()) if u_path.exists() else {}
    rows = []
    for tag, name in ACC_ORDER:
        if name in unified:
            d = unified[name]
        else:
            p = RUNS / f"acc_{tag}.json"
            if not p.exists():
                continue
            d = json.loads(p.read_text())
        m = d["methods"]
        fk, st, pk, t16 = (m[k]["mean_kl"] for k in ("forkkv_proj", "stale_t16", "patchkv", "patchkv_t16"))
        best = min(fk, st, pk, t16)
        cells = []
        for v in (fk, st, pk, t16):
            s = f3(v)
            cells.append(f"\\textbf{{{s}}}" if v == best else s)
        gu, gp = d["gsm_unconstrained"]["gsm_kl"], d["gsm_projected"]["gsm_kl"]
        red_pk = 100.0 * (fk - pk) / fk
        red_t16 = 100.0 * (fk - t16) / fk
        rows.append(
            f"{name} & {d['layers']} & {d['certified_skip_pct_mean']:.1f} & {f3(gu)} / {f3(gp)} & "
            + " & ".join(cells)
            + f" & {red_pk:.1f} / {red_t16:.1f} & {d['wins_patchkv_vs_forkkv']} / {d['wins_t16_vs_forkkv']} & {m['forkkv_proj']['top1']:.1f} / {m['patchkv_t16']['top1']:.1f} \\\\"
        )
    tex = r"""\begin{table*}[t]
\centering
\caption{Output fidelity across 24 sessions per model after a 6-step projected LoRA-TTT commit. KL (nats) is measured against projected full re-prefill. Cert.\ is the share of pages certified exact. GSM8K columns give drift from the base model without and with projection. Red.\ (\%) and Wins (of 24) list pure PatchKV / PatchKV-T16 against ForkKV-Proj, and Top-1 (\%) lists ForkKV-Proj / PatchKV-T16.}
\label{tab:main_accuracy}
\footnotesize
\renewcommand{\arraystretch}{0.95}
\setlength{\tabcolsep}{2.8pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccccccc@{}}
\toprule
& & & \multicolumn{1}{c}{\textbf{GSM8K KL}} & \multicolumn{4}{c}{\textbf{Output KL Against Re-Prefill}} & & & \\
\cmidrule(lr){4-4}\cmidrule(lr){5-8}
\textbf{Model} & \textbf{KV} & \textbf{Cert.\ (\%)} & \textbf{Unproj.\ / Proj.} & \textbf{ForkKV-Proj} & \textbf{Stale-T16} & \textbf{PatchKV} & \textbf{PatchKV-T16} & \textbf{Red.\ (\%)} & \textbf{Wins} & \textbf{Top-1 (\%)} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular*}
\end{table*}
"""
    tex = tex.replace("vs.\\ Re-Prefill", "Against Re-Prefill")
    (OUT / "tab_accuracy.tex").write_text(tex)
    print("wrote tab_accuracy.tex with", len(rows), "rows")


MODE_NAMES = [
    ("full_reprefill", "Full Re-Prefill"), ("full_reprefill_cow", "Full Re-Prefill (CoW)"),
    ("forkkv_proj", "ForkKV-Proj"), ("stale_t16", "Stale-T16"),
    ("cacheblend_15", "CacheBlend-15\\%"), ("cacheblend_15_cow", "CacheBlend-15\\% (CoW)"),
    ("lean_patchkv", "PatchKV"), ("lean_patchkv_t16", "PatchKV-T16"),
]


def queue_stats(path: Path):
    d = json.loads(path.read_text())
    out = {}
    for mode, _ in MODE_NAMES:
        recs_all, p50, p99, slo, j10, j20 = [], [], [], [], [], []
        for combo in d["results"].values():
            if mode not in combo:
                continue
            c = combo[mode]
            p50.append(c["ttft_p50_ms"]); p99.append(c["ttft_p99_ms"]); slo.append(c["ttft_slo_count"])
            rs = c["records"]
            recs_all.extend(rs)
            j10.append(sum(1 for r in rs if r["ttft_ms"] <= 500.0 and r["kl"] <= 0.10))
            j20.append(sum(1 for r in rs if r["ttft_ms"] <= 500.0 and r["kl"] <= 0.20))
        if not recs_all:
            continue
        evs = [r for r in recs_all if r["kind"] in ("hotswap", "ttt_commit")]
        rbs = [r for r in recs_all if r["kind"] == "rollback"]
        out[mode] = dict(
            p50=float(np.mean(p50)), p99=float(np.mean(p99)), slo=float(np.mean(slo)),
            j10=float(np.mean(j10)), j20=float(np.mean(j20)),
            n=len(d["results"][next(iter(d["results"]))][mode]["records"]),
            commit_ms=float(np.mean([r["patch_ms"] + r["synth_ms"] for r in evs])) if evs else 0.0,
            rollback_ms=float(np.mean([r["patch_ms"] for r in rbs])) if rbs else 0.0,
            commit_kl=float(np.mean([r["kl"] for r in evs])) if evs else 0.0,
            swap_kl=float(np.mean([r["kl"] for r in evs if r["kind"] == "hotswap"])) if evs else 0.0,
            ttt_kl=float(np.mean([r["kl"] for r in evs if r["kind"] == "ttt_commit"])) if evs else 0.0,
            undo_kl=float(np.max([r["kl"] for r in rbs])) if rbs else 0.0,
            peak=float(np.max([combo[mode]["peak_hbm_gb"] for combo in d["results"].values() if mode in combo])),
        )
    return d, out


def build_queue() -> None:
    files = [("queue_32k_r3_qwen3_8b.json", "Qwen3-8B"), ("queue_32k_r3_ministral_8b.json", "Ministral-3-8B")]
    body = []
    for fn, name in files:
        p = RUNS / fn
        if not p.exists():
            continue
        d, st = queue_stats(p)
        body.append(f"\\multicolumn{{11}}{{@{{}}l}}{{\\textit{{{name}, 32K tokens, prefill {np.mean(d['session_prefill_ms'])/1000:.2f}\\,s per session}}}} \\\\")
        for mode, label in MODE_NAMES:
            if mode not in st:
                continue
            s = st[mode]
            lab = f"\\textbf{{{label}}}" if mode.startswith("lean") else label
            rb = "--" if mode in ("forkkv_proj",) else f"{s['rollback_ms']:,.1f}"
            body.append(
                f"{lab} & {s['p50']:,.0f} & {s['p99']:,.0f} & {s['slo']:.1f}/{s['n']} & {s['j10']:.1f} / {s['j20']:.1f} & {s['commit_ms']:,.1f} & {rb} & "
                f"{f3(s['swap_kl'])} & {f3(s['ttt_kl'])} & {s['undo_kl']:.4f} & {s['peak']:.1f} \\\\"
            )
        body.append("\\midrule")
    if body and body[-1] == "\\midrule":
        body.pop()
    tex = r"""\begin{table*}[t]
\centering
\caption{Live 32K multi-session queue on one H100 (mean over three Poisson seeds at 0.5 requests per second, two sessions per model). All eight methods share identical projected adapters and arrival traces. Rows marked (CoW) give replay baselines the same dirty-page rollback as PatchKV. TTFT includes queueing. Joint lists requests of 20 meeting both 500\,ms TTFT and KL at most 0.10 / 0.20\,nats. P50, P99, Commit (mean of swap and TTT), and Undo are in ms, Swap/TTT KL is measured on the first request after each event, and Peak is peak GPU HBM in GiB.}
\label{tab:online_slo}
\footnotesize
\renewcommand{\arraystretch}{0.94}
\setlength{\tabcolsep}{2.2pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccccccc@{}}
\toprule
\textbf{Method} & \textbf{P50} & \textbf{P99} & \textbf{$<$500} & \textbf{Joint 0.10 / 0.20} & \textbf{Commit} & \textbf{Undo} & \textbf{Swap KL} & \textbf{TTT KL} & \textbf{Undo KL} & \textbf{Peak} \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular*}
\end{table*}
"""
    (OUT / "tab_queue.tex").write_text(tex)
    print("wrote tab_queue.tex")


if __name__ == "__main__":
    build_accuracy()
    build_queue()
