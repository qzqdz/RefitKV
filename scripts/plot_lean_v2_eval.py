#!/usr/bin/env python3
"""Lean-PatchKV v2 evaluation figure: (a) per-model KL, (b) 32K queue TTFT, (c) writeback scaling."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "lean_v2"
FIG = ROOT / "paper" / "figures"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8.6,
    "axes.labelsize": 8.6, "xtick.labelsize": 8.0, "ytick.labelsize": 8.0, "legend.fontsize": 7.8,
    "axes.linewidth": 0.7, "pdf.fonttype": 42, "ps.fonttype": 42,
})
C = {"fk": "#9CA3AF", "st": "#F59E0B", "cb": "#7C3AED", "pk": "#60A5FA", "t16": "#1D4ED8", "rp": "#DC2626"}

ACC = [("qwen3_1p7b", "Q3-1.7B"), ("qwen3_4b", "Q3-4B"), ("qwen3_8b", "Q3-8B"), ("ministral_3b", "Min-3B"),
       ("ministral_8b", "Min-8B"), ("gemma4_e4b", "Gem-E4B"), ("llama31_8b", "Llama-8B")]


def _load_acc(tag: str):
    u_path = RUNS / "r3_unified_24sess_ablation.json"
    u_map = {"qwen3_8b": "Qwen3-8B", "ministral_8b": "Ministral-3-8B", "llama31_8b": "Llama-3.1-8B"}
    if u_path.exists() and tag in u_map:
        return json.loads(u_path.read_text())[u_map[tag]]
    p = RUNS / f"acc_{tag}.json"
    return json.loads(p.read_text()) if p.exists() else None


def panel_accuracy(ax):
    names, vals = [], []
    for tag, nm in ACC:
        d = _load_acc(tag)
        if d is None:
            continue
        m = d["methods"]
        fk = m["forkkv_proj"]["mean_kl"]
        names.append(nm)
        vals.append([m[k]["mean_kl"] / fk for k in ("forkkv_proj", "stale_t16", "patchkv", "patchkv_t16")])
    v = np.array(vals)
    x = np.arange(len(names))
    w = 0.2
    labels = ["Stale-Reuse", "Stale-T16", "PatchKV", "PatchKV-T16"]
    cols = [C["fk"], C["st"], C["pk"], C["t16"]]
    for j in range(4):
        ax.bar(x + (j - 1.5) * w, v[:, j], w, color=cols[j], label=labels[j], edgecolor="white", linewidth=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylim(0.6, 1.05)
    ax.set_ylabel("KL / Stale-Reuse KL")
    ax.grid(axis="y", lw=0.4, alpha=0.5)
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, columnspacing=0.8, handlelength=1.2)
    ax.set_title("(a) Output KL across models", y=-0.62, fontsize=8.8)


def panel_queue(ax):
    files = [("queue_32k_r6_qwen3_8b.json", "Qwen3-8B"), ("queue_32k_r3_ministral_8b.json", "Ministral-3-8B")]
    modes = [("full_reprefill_cow", "RePref(CoW)", C["rp"]), ("cacheblend_15_cow", "CB15(CoW)", C["cb"]),
             ("forkkv_proj", "Stale-Reuse", C["fk"]), ("lean_patchkv", "PatchKV", C["pk"]), ("lean_patchkv_t16", "Patch-T16", C["t16"])]
    have = [(f, n) for f, n in files if (RUNS / f).exists()]
    w = 0.155
    for i, (fn, nm) in enumerate(have):
        d = json.loads((RUNS / fn).read_text())
        for j, (mode, lab, col) in enumerate(modes):
            p50 = np.mean([c[mode]["ttft_p50_ms"] for c in d["results"].values() if mode in c])
            p99 = np.mean([c[mode]["ttft_p99_ms"] for c in d["results"].values() if mode in c])
            xx = i + (j - 2.0) * w
            ax.bar(xx, p99, w, color=col, alpha=0.35, edgecolor=col, linewidth=0.5)
            ax.bar(xx, p50, w, color=col, label=lab if i == 0 else None, edgecolor="white", linewidth=0.3)
    ax.axhline(500, color="black", lw=0.7, ls="--")
    if have:
        ax.text(0.5, 570, "500 ms", ha="center", va="bottom", fontsize=7.5,
                bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=0.5))
    ax.set_yscale("log")
    ax.set_xticks(range(len(have)))
    ax.set_xticklabels([n for _, n in have])
    ax.set_ylabel("TTFT (ms)")
    ax.grid(axis="y", lw=0.4, alpha=0.5, which="major")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.43, 1.0), frameon=False, columnspacing=0.35, handlelength=0.85, handletextpad=0.25, fontsize=7.2)
    ax.set_title("(b) 32K queue TTFT (P50, P99)", y=-0.62, fontsize=8.8)


# Measured 20%-active writeback latency (ms) of the fused Triton kernels on H100 (Section 5.5).
SCALING = {
    "Q3-8B": ([16, 64, 128], [1.36, 6.31, 15.2]),
    "Min-8B": ([16, 64, 128, 256], [1.28, 5.77, 11.9, 24.7]),
    "Gem-26B": ([16, 64, 128, 256], [2.40, 12.0, 23.8, 47.1]),
    "DSV4-Flash": ([16, 64, 128, 1024], [0.53, 0.85, 1.54, 10.34]),
}


def panel_scaling(ax):
    marks = ["o", "s", "^", "D"]
    cols = ["#1D4ED8", "#059669", "#7C3AED", "#B45309"]
    for (nm, (xs, ys)), mk, col in zip(SCALING.items(), marks, cols):
        ax.plot(xs, ys, marker=mk, ms=3.5, lw=1.2, color=col, label=nm)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([16, 64, 256, 1024])
    ax.set_xticklabels(["16K", "64K", "256K", "1M"])
    ax.set_xlabel("Context length (tokens)")
    ax.set_ylabel("Writeback (ms)")
    ax.grid(lw=0.4, alpha=0.5, which="major")
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, columnspacing=0.8, handlelength=1.4)
    ax.set_title("(c) Writeback (20% active)", y=-0.62, fontsize=8.8)


def main():
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.28), gridspec_kw=dict(width_ratios=[1.32, 1.08, 0.98]))
    panel_accuracy(axes[0])
    panel_queue(axes[1])
    panel_scaling(axes[2])
    fig.subplots_adjust(left=0.07, right=0.985, top=0.80, bottom=0.33, wspace=0.40)
    fig.savefig(FIG / "fig4_lean_eval.pdf")
    fig.savefig(FIG / "fig4_lean_eval.png", dpi=250)
    print("saved fig4_lean_eval")


if __name__ == "__main__":
    main()


ABL = [("qwen3_8b", "Qwen3-8B", "#1D4ED8", "o"), ("ministral_8b", "Ministral-3-8B", "#059669", "s"),
       ("llama31_8b", "Llama-3.1-8B", "#B45309", "^")]


def fig_ablation():
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.12))
    for tag, nm, col, mk in ABL:
        p = RUNS / f"abl_{tag}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        st = sorted(d["step_sweep"].items(), key=lambda kv: int(kv[0]))
        xs = [int(k) for k, _ in st]
        axes[0].plot(xs, [v["mean_kl"]["patchkv_t16"] / v["mean_kl"]["forkkv_proj"] for _, v in st], marker=mk, ms=3.5, lw=1.2, color=col, label=nm)
        cs = sorted(d["step_sweep"]["6"]["context_sweep"].items(), key=lambda kv: int(kv[0]))
        axes[1].plot([int(k) // 1024 for k, _ in cs], [v["patchkv"] / v["forkkv_proj"] for _, v in cs], marker=mk, ms=3.5, lw=1.2, color=col, label=nm)
        sq = d["sequential_commits"]
        axes[2].plot([r["commit"] for r in sq], [r["patchkv_kl"] / r["stale_kl"] for r in sq], marker=mk, ms=3.5, lw=1.2, color=col, label=nm)
    for ax in axes:
        ax.axhline(1.0, color="black", lw=0.7, ls="--")
        ax.grid(lw=0.4, alpha=0.5)
    axes[0].set_xscale("log", base=2); axes[0].set_xticks([2, 6, 16, 32]); axes[0].set_xticklabels(["2", "6", "16", "32"])
    axes[0].set_xlabel("TTT steps per commit"); axes[0].set_ylabel("KL / Stale-Reuse KL")
    axes[1].set_xscale("log", base=2); axes[1].set_xticks([2, 8, 32]); axes[1].set_xticklabels(["2K", "8K", "32K"])
    axes[1].set_xlabel("Context length (tokens)")
    axes[2].set_xticks([1, 2, 3, 4]); axes[2].set_xlabel("Sequential commit")
    for ax in axes:
        ax.set_ylim(0.2, 1.2)
    axes[0].set_title("(a) PatchKV-T16 by commit size", y=-0.56, fontsize=8.8)
    axes[1].set_title("(b) PatchKV by context length", y=-0.56, fontsize=8.8)
    axes[2].set_title("(c) PatchKV over four commits", y=-0.56, fontsize=8.8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.86, bottom=0.33, wspace=0.28)
    fig.savefig(FIG / "fig5_lean_ablation.pdf")
    fig.savefig(FIG / "fig5_lean_ablation.png", dpi=250)
    print("saved fig5_lean_ablation")


fig_ablation()


def fig_scatter():
    fig, ax = plt.subplots(figsize=(3.3, 1.98))
    cols = ["#1D4ED8", "#60A5FA", "#0F172A", "#059669", "#34D399", "#7C3AED", "#B45309"]
    mks = ["o", "o", "o", "s", "s", "D", "^"]
    lo, hi = 1.0, 0.0
    for (tag, nm), c, mk in zip(ACC, cols, mks):
        d = _load_acc(tag)
        if d is None:
            continue
        m = d["methods"]
        x = np.array(m["forkkv_proj"]["per_session_kl"])
        y = np.array(m["patchkv_t16"]["per_session_kl"])
        lo, hi = min(lo, x.min(), y.min()), max(hi, x.max(), y.max())
        ax.scatter(x, y, s=11, marker=mk, color=c, alpha=0.8, linewidths=0, label=nm)
    ax.plot([lo * 0.8, hi * 1.2], [lo * 0.8, hi * 1.2], color="black", lw=0.7, ls="--")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lo * 0.8, hi * 1.2); ax.set_ylim(lo * 0.8, hi * 1.2)
    ax.set_xlabel("Stale-Reuse KL (nats)")
    ax.set_ylabel("PatchKV-T16 KL (nats)")
    ax.grid(lw=0.4, alpha=0.5)
    ax.legend(ncol=2, fontsize=7.6, loc="upper left", frameon=False, handletextpad=0.2, columnspacing=0.6, markerscale=1.4)
    fig.subplots_adjust(left=0.20, right=0.98, top=0.98, bottom=0.20)
    fig.savefig(FIG / "fig6_session_scatter.pdf")
    fig.savefig(FIG / "fig6_session_scatter.png", dpi=250)
    print("saved fig6_session_scatter")


fig_scatter()


def fig_load():
    pairs = [("qwen3_8b", "Qwen3-8B"), ("ministral_8b", "Ministral-3-8B")]
    modes = [("full_reprefill", "Re-Prefill", C["rp"], "o"), ("forkkv_proj", "Stale-Reuse", C["fk"], "s"),
             ("lean_patchkv", "PatchKV", C["pk"], "^"), ("lean_patchkv_t16", "PatchKV-T16", C["t16"], "D")]
    have = [(t, n) for t, n in pairs if (RUNS / f"queue_32k_load_{t}.json").exists()]
    if not have:
        return
    fig, axes = plt.subplots(1, len(have), figsize=(3.4, 1.88), squeeze=False, sharey=True)
    for ax, (t, nm) in zip(axes[0], have):
        by = {}
        for fn in (f"queue_32k_load_{t}.json", f"queue_32k_{t}.json"):
            d = json.loads((RUNS / fn).read_text())
            for key, combo in d["results"].items():
                rate = float(key.split("_")[0].replace("rate", ""))
                for mode, *_ in modes:
                    if mode in combo:
                        by.setdefault(mode, {}).setdefault(rate, []).append(combo[mode]["ttft_p50_ms"])
        for mode, lab, col, mk in modes:
            rs = sorted(by.get(mode, {}))
            ax.plot(rs, [np.mean(by[mode][r]) for r in rs], marker=mk, ms=3.5, lw=1.2, color=col, label=lab)
        ax.axhline(500, color="black", lw=0.7, ls="--")
        if nm == "Ministral-3-8B":
            ax.text(0.25, 550, "500 ms", ha="left", va="bottom", fontsize=7.6)
        ax.set_yscale("log")
        ax.set_xlabel("Requests per second")
        ax.set_title(nm, fontsize=8.6)
        ax.grid(lw=0.4, alpha=0.5)
    axes[0][0].set_ylabel("P50 TTFT (ms)")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, ncol=2, loc="upper center", bbox_to_anchor=(0.55, 1.02), frameon=False, columnspacing=0.8, handletextpad=0.35, fontsize=7.6)
    fig.subplots_adjust(left=0.18, right=0.955, top=0.66, bottom=0.24, wspace=0.16)
    fig.savefig(FIG / "fig7_load.pdf")
    fig.savefig(FIG / "fig7_load.png", dpi=250)
    print("saved fig7_load")


fig_load()
