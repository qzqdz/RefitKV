#!/usr/bin/env python3
"""Ablation table for Lean-RefitKV v2."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "lean_v2"
OUT = ROOT / "paper" / "sections"


def f3(x):
    return f"{x:.3f}" if x >= 0.0995 else f"{x:.4f}"


u = json.loads((RUNS / "r3_unified_24sess_ablation.json").read_text())
models = ["Qwen3-8B", "Ministral-3-8B", "Llama-3.1-8B"]
rows = [
    ("ForkKV-Proj (stale reuse)", "forkkv_proj"),
    ("Intra-layer factors only", "intra_only"),
    ("Zero-drift probe (null shift)", "zero_drift_probe"),
    ("Fixed-input probe (no cross-layer)", "fixed_input_probe"),
    ("Without readout weighting", "no_readout_weight"),
    ("256-token active probe", "probe_256"),
    ("\\textbf{RefitKV} (128-token probe)", "patchkv"),
    ("\\textbf{RefitKV-T16}", "patchkv_t16"),
    ("CacheBlend-15\\% (token replay)", "cacheblend_15"),
]
body = []
for lab, key in rows:
    body.append(lab + " & " + " & ".join(f3(u[m]["methods"][key]["mean_kl"]) for m in models) + " \\\\")
    if key == "patchkv_t16":
        body.append("\\midrule")
tex = r"""\begin{table}[t]
\centering
\caption{Synthesis ablations on the exact same 24 sessions and 6-step projected commit as \Cref{tab:main_accuracy} (mean KL in nats against projected re-prefill).}
\label{tab:ablation}
\footnotesize
\renewcommand{\arraystretch}{0.95}
\setlength{\tabcolsep}{3.0pt}
\begin{tabular}{@{}lccc@{}}
\toprule
\textbf{Variant} & \textbf{Qwen3-8B} & \textbf{Min-3-8B} & \textbf{Llama-3.1-8B} \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
(OUT / "tab_ablation.tex").write_text(tex)
print("\n".join(body))
