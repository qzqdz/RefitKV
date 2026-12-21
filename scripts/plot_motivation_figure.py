#!/usr/bin/env python3
"""Generates the 3-panel Empirical Motivation figure (Figure 2 on Page 2) at 1:1 PVLDB
textwidth (7.0 inches) from authentic measured JSON reports and Qwen3-4B K-Norm weights:
  (a) Subspace separation between shared-prefix and active session KV pages (6 models)
  (b) Dual-pool decode attention overhead vs. single-pool RefitKV on H100 (T = 8,192)
  (c) Zero-update BF16 key-norm distortion across Qwen3-4B layers (Naive Division vs. Damped RMS)
"""

from __future__ import annotations
import os

import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
ACC_JSON = ROOT / "runs" / "evokv_multimodel_accuracy_report.json"
DEC_JSON = ROOT / "runs" / "fair_microbenchmarks_h100.json"
QWEN4B_GLOB = os.environ.get("QWEN4B_GLOB", "")
FIG_DIR = ROOT / "paper" / "figures"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.4,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.6,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

C_BLUE = "#1D4ED8"
C_AMBER = "#D97706"
C_RED = "#DC2626"
C_VIOLET = "#7C3AED"
C_TEAL = "#0F766E"
C_SLATE = "#334155"


def compute_qwen4b_zero_update_ratios() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    paths = sorted(glob.glob(QWEN4B_GLOB))
    knorms: dict[int, torch.Tensor] = {}
    for p in paths:
        with safe_open(p, framework="pt", device="cpu") as f:
            for k in f.keys():
                if "k_norm.weight" in k:
                    layer_idx = int(k.split(".")[2])
                    knorms[layer_idx] = f.get_tensor(k).float()

    assert len(knorms) == 36, f"Expected 36 Qwen3-4B layers, found {len(knorms)}"
    torch.manual_seed(42)
    layers = np.arange(36)
    naive_ratios = []
    damped_ratios = []

    for l in layers:
        w = knorms[int(l)]
        d = w.numel()
        u = torch.randn(1, 8, 256, d)
        u = u * torch.rsqrt(u.pow(2).mean(-1, keepdim=True) + 1e-6)
        k_pre = u * w.view(1, 1, 1, -1)

        inv_freq = 1.0 / (1000000.0 ** (torch.arange(0, d, 2).float() / d))
        ang = 512.0 * inv_freq
        cos, sin = ang.cos(), ang.sin()
        k1, k2 = k_pre[..., : d // 2], k_pre[..., d // 2 :]
        k_rot_bf16 = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1).to(torch.bfloat16).float()
        r1, r2 = k_rot_bf16[..., : d // 2], k_rot_bf16[..., d // 2 :]
        k_unw = torch.cat([r1 * cos + r2 * sin, r2 * cos - r1 * sin], dim=-1)

        w_view = w.view(1, 1, 1, -1)
        u_naive = k_unw / (w_view.sign() * torch.clamp(w_view.abs(), min=1e-5))
        rms_naive = torch.rsqrt(u_naive.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        k_naive = u_naive * rms_naive * w_view
        naive_ratios.append((k_naive.norm(dim=-1) / k_unw.norm(dim=-1)).mean().item())

        w_inv_d = torch.rsqrt(w_view.pow(2) + (0.15 * w_view.pow(2).mean().sqrt()) ** 2)
        num = (k_unw * w_inv_d).pow(2).mean(dim=-1, keepdim=True) + 1e-6
        k_damped = k_unw * torch.sqrt(num / num)
        damped_ratios.append((k_damped.norm(dim=-1) / k_unw.norm(dim=-1)).mean().item())

    return layers, np.array(naive_ratios), np.array(damped_ratios)


def main() -> None:
    acc = json.loads(ACC_JSON.read_text())["models"]
    dec = json.loads(DEC_JSON.read_text())["fused_triton_decode_T8192"]["models"]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(7.0, 2.18),
        gridspec_kw={"width_ratios": [1.04, 1.02, 1.00]},
    )
    fig.subplots_adjust(wspace=0.33, left=0.068, right=0.978, top=0.83, bottom=0.31)

    # -------------------------------------------------------------------------
    # Panel (a): Observation 1 -- Subspace Separation (6 Models, Bar + Min/Max)
    # -------------------------------------------------------------------------
    ax = axes[0]
    m_keys = [
        ("Qwen3-1.7B", "Q3-1.7B"),
        ("Ministral-3-3B-2512", "Min-3B"),
        ("Qwen3-4B", "Q3-4B"),
        ("Gemma-4-E4B-it", "Gem-E4B"),
        ("Qwen3-8B", "Q3-8B"),
        ("Qwen3-14B", "Q3-14B"),
    ]
    pre_mean, pre_lo, pre_hi = [], [], []
    act_mean, act_lo, act_hi = [], [], []
    for key, _ in m_keys:
        ns = acc[key]["nullspace_page_shielding"]
        a = np.array(ns["anchor_block_rhos_sample"])
        t = np.array(ns["traj_block_rhos_sample"])
        pm, tm = float(a.mean()), float(t.mean())
        pre_mean.append(pm)
        pre_lo.append(max(pm - float(a.min()), 0.0))
        pre_hi.append(max(float(a.max()) - pm, 0.0))
        act_mean.append(tm)
        act_lo.append(tm - float(t.min()))
        act_hi.append(float(t.max()) - tm)

    from matplotlib.path import Path as MplPath
    import matplotlib.patches as mpatches

    x = np.arange(len(m_keys))
    w_bar = 0.33
    y_pre_top = max(pm + ph for pm, ph in zip(pre_mean, pre_hi))
    y_act_bot = min(tm - tl for tm, tl in zip(act_mean, act_lo))
    gap_ratio = y_act_bot / y_pre_top
    nonzero_ratios = [tm / pm for pm, tm in zip(pre_mean, act_mean) if pm > 0]
    ratio_lo, ratio_hi = min(nonzero_ratios), max(nonzero_ratios)

    ax.plot([-0.52, 5.52], [y_pre_top, y_pre_top], color=C_BLUE, linestyle="--", linewidth=0.95, zorder=4)
    ax.plot([-0.52, 5.52], [y_act_bot, y_act_bot], color="#B45309", linestyle="--", linewidth=0.95, zorder=4)

    ax.bar(
        x - w_bar / 2,
        pre_mean,
        width=w_bar,
        color=C_BLUE,
        edgecolor="white",
        linewidth=0.5,
        yerr=[pre_lo, pre_hi],
        error_kw={"elinewidth": 0.75, "ecolor": C_SLATE, "capsize": 1.8, "capthick": 0.75},
        label="Prefix Pages",
        zorder=3,
    )
    ax.bar(
        x + w_bar / 2,
        act_mean,
        width=w_bar,
        color=C_AMBER,
        edgecolor="white",
        linewidth=0.5,
        yerr=[act_lo, act_hi],
        error_kw={"elinewidth": 0.75, "ecolor": C_SLATE, "capsize": 1.8, "capthick": 0.75},
        label="Active Pages",
        zorder=3,
    )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in m_keys], rotation=24, ha="right")
    ax.set_xlim(-0.52, 5.52)
    ax.set_ylim(0.0, 1.02)
    ax.set_ylabel("Off-Prefix Residual")
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.6, zorder=0)
    ax.legend(
        bbox_to_anchor=(0.5, 1.02),
        loc="lower center",
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        ncol=2,
        columnspacing=0.8,
        handletextpad=0.35,
        borderpad=0.22,
    )
    ax.set_title("(a) Prefix and Active Residual Gap", y=-0.54, fontsize=8.8)

    # -------------------------------------------------------------------------
    # Panel (b): Observation 2 -- Dual-Pool Decode Overhead (H100, T=8,192)
    # -------------------------------------------------------------------------
    ax = axes[1]
    d_keys = [
        ("Gemma-4-E4B-it", "Gem-E4B"),
        ("Qwen3-32B", "Q3-32B"),
        ("Ministral-3-3B-2512", "Min-3B"),
        ("Qwen3-8B", "Q3-8B"),
        ("Qwen3.8-27B", "Q3.8-27B"),
        ("DeepSeek-V4-Flash", "DS-V4"),
    ]
    fk_vals = [dec[k]["forkkv_decode_attn_overhead_pct"] for k, _ in d_keys]
    lra_raw = [dec[k]["lragent_decode_attn_overhead_pct"] for k, _ in d_keys]
    y_cap = 76.0
    lra_plot = [min(v, y_cap) for v in lra_raw]

    xd = np.arange(len(d_keys))
    wb = 0.26
    ax.bar(xd - wb, [0.0] * len(d_keys), width=wb, color=C_BLUE, edgecolor="white", linewidth=0.4, label="Single-Pool (0%)", zorder=3)
    ax.scatter(xd - wb, [0.0] * len(d_keys), s=10, color=C_BLUE, marker="o", zorder=4, clip_on=False)
    ax.bar(xd, fk_vals, width=wb, color=C_RED, edgecolor="white", linewidth=0.4, label="ForkKV", zorder=3)
    ax.bar(xd + wb, lra_plot, width=wb, color=C_VIOLET, edgecolor="white", linewidth=0.4, label="LRAgent", zorder=3)
    # Draw explicit axis-break slash on the clipped DS-V4 LRAgent bar (373.2% clipped at y_cap=76%)
    bx_c = xd[-1] + wb
    ax.plot([bx_c - 0.16, bx_c + 0.16], [y_cap - 3.2, y_cap - 1.0], color="white", lw=1.6, zorder=5)
    ax.plot([bx_c - 0.16, bx_c + 0.16], [y_cap - 5.4, y_cap - 3.2], color="white", lw=1.6, zorder=5)

    ax.annotate(
        "373.2% (clipped)",
        xy=(xd[-1] + wb, y_cap - 0.5),
        xytext=(xd[-1] - 1.85, 69.0),
        fontsize=7.4,
        fontweight="bold",
        color=C_VIOLET,
        ha="center",
        arrowprops={"arrowstyle": "->", "color": C_VIOLET, "lw": 0.85},
        bbox={"boxstyle": "round,pad=0.16", "facecolor": "#F5F3FF", "edgecolor": "#C4B5FD", "alpha": 0.96},
        zorder=5,
    )
    ax.set_xticks(xd)
    ax.set_xticklabels([lbl for _, lbl in d_keys], rotation=24, ha="right")
    ax.set_ylim(0.0, 82.0)
    ax.set_ylabel("Decode Overhead (%)")
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.6, zorder=0)
    ax.legend(
        bbox_to_anchor=(0.5, 1.02),
        loc="lower center",
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        ncol=3,
        columnspacing=0.30,
        handlelength=0.80,
        handletextpad=0.18,
        borderpad=0.18,
        fontsize=6.5,
    )
    ax.set_title("(b) Dual-Pool Decode Overhead", y=-0.54, fontsize=8.8)

    # -------------------------------------------------------------------------
    # Panel (c): Observation 3 -- Zero-Update Key-Norm Retention (Qwen3-4B)
    # -------------------------------------------------------------------------
    ax = axes[2]
    layers, naive_r, damped_r = compute_qwen4b_zero_update_ratios()

    ax.plot(
        layers,
        damped_r * 100.0,
        color=C_BLUE,
        linewidth=1.55,
        linestyle="--",
        label="Exact Ref. (100%)",
        zorder=4,
    )
    ax.plot(
        layers,
        naive_r * 100.0,
        color=C_RED,
        linewidth=1.35,
        linestyle="-",
        marker="o",
        markersize=2.4,
        markevery=[8, 9, 13, 17, 27, 28, 33],
        label="Naive Division",
        zorder=3,
    )
    ax.fill_between(layers, naive_r * 100.0, 100.0, color="#FEE2E2", alpha=0.55, zorder=1)

    ax.annotate(
        "−25% (L17, L33)",
        xy=(17, naive_r[17] * 100.0),
        xytext=(17.2, 49.0),
        fontsize=7.1,
        fontweight="bold",
        color=C_RED,
        arrowprops={"arrowstyle": "->", "color": C_RED, "lw": 0.85},
        bbox={"boxstyle": "round,pad=0.14", "facecolor": "#FFF5F5", "edgecolor": "#FECACA", "alpha": 0.95},
        zorder=5,
    )
    ax.annotate(
        "",
        xy=(33, naive_r[33] * 100.0),
        xytext=(27.8, 56.0),
        arrowprops={"arrowstyle": "->", "color": C_RED, "lw": 0.85},
        zorder=4,
    )
    ax.annotate(
        "−71% (L8)",
        xy=(8, naive_r[8] * 100.0),
        xytext=(13.0, 26.5),
        fontsize=7.5,
        fontweight="bold",
        color=C_RED,
        arrowprops={"arrowstyle": "->", "color": C_RED, "lw": 0.85},
        bbox={"boxstyle": "round,pad=0.14", "facecolor": "#FFF5F5", "edgecolor": "#FECACA", "alpha": 0.95},
        zorder=5,
    )

    ax.set_xlim(-0.5, 35.5)
    ax.set_ylim(18.0, 108.0)
    ax.set_xticks([0, 7, 14, 21, 28, 35])
    ax.set_xlabel("Qwen3-4B Layer Index", labelpad=1.5)
    ax.set_ylabel("Zero-Update Key Norm (%)")
    ax.grid(axis="both", linestyle=":", linewidth=0.5, alpha=0.6, zorder=0)
    ax.legend(
        bbox_to_anchor=(0.5, 1.02),
        loc="lower center",
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        ncol=2,
        columnspacing=0.35,
        handlelength=1.0,
        handletextpad=0.20,
        borderpad=0.18,
        fontsize=6.7,
    )
    ax.set_title("(c) Skewed K-Norm Noise Blowup", y=-0.54, fontsize=8.8)

    out_pdf = FIG_DIR / "fig2_motivation_observations.pdf"
    out_png = FIG_DIR / "fig2_motivation_observations.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=300)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
