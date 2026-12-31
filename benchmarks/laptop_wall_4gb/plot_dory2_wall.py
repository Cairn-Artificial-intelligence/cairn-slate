#!/usr/bin/env python3
"""Generate 2-panel publication chart for Dory2.0-4B K=1..4 on RTX 3050m 4 GB."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path(r"c:\WorkSpace\LLM\cairn-org\cairn-slate\benchmarks\laptop_wall_4gb\results\dory2_4b")
HW_PATH = RESULTS_DIR / "hardware_matrix.json"
RUST_K1_PATH = RESULTS_DIR / "rust51_k1.json"
RUST_K4_PATH = RESULTS_DIR / "rust51_k4.json"

OUT_PATHS = [
    Path(r"c:\WorkSpace\LLM\cairn-org\cairn-slate\assets\dory2_loop_wall.png"),
    Path(r"c:\WorkSpace\LLM\cairn-org\cairn-slate\paper\figures\dory2_loop_wall.png"),
]

BG = "#FAF9F6"
GRID = "#E2E0D8"
INK = "#1B2430"
BLUE = "#2B5B84"
TEAL = "#1F8A70"
AMBER = "#D9822B"
RED = "#C0392B"
GRAY = "#7D8590"


def main() -> int:
    hw = json.loads(HW_PATH.read_text(encoding="utf-8"))
    k1 = json.loads(RUST_K1_PATH.read_text(encoding="utf-8"))
    k4 = json.loads(RUST_K4_PATH.read_text(encoding="utf-8"))

    order = [
        ("k1_last_loop_8k_q8", "K=1\n(last)"),
        ("k2_last_loop_8k_q8", "K=2\n(last)"),
        ("k3_last_loop_8k_q8", "K=3\n(last)"),
        ("k4_last_loop_8k_q8", "K=4\n(last)"),
        ("k4_per_loop_8k_q8", "K=4\n(per-loop)"),
    ]
    by_id = {r["profile_id"]: r for r in hw}
    rows = [by_id[pid] for pid, _ in order]
    labels = [lbl for _, lbl in order]

    prefill = np.array([float(r["prompt_tps"]) for r in rows])
    decode = np.array([float(r["decode_tps"]) for r in rows])
    shared_delta = np.array([float(r["shared_delta_mib"]) for r in rows])

    k4_last = by_id["k4_last_loop_8k_q8"]
    k4_per = by_id["k4_per_loop_8k_q8"]
    prefill_drop = float(k4_last["prompt_tps"]) / float(k4_per["prompt_tps"])
    decode_drop = float(k4_last["decode_tps"]) / float(k4_per["decode_tps"])

    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#CFCBC0",
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "font.family": "DejaVu Sans",
            "font.size": 8.6,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=220)
    fig.suptitle(
        "NVIDIA Dory2.0-4B Q4_K_M (2.573 GiB) — Looped Recurrence on RTX 3050m 4 GB (llama.cpp PR #32766, 8K Q8_0 KV)",
        fontsize=11.6,
        fontweight="bold",
        y=0.975,
    )

    # ── Panel A: Last-Loop KV vs Per-Loop KV Under the 4 GB Wall ──
    ax = axes[0]
    x = np.arange(len(labels))
    w = 0.34
    bars_p = ax.bar(x - w / 2, prefill, width=w, color=BLUE, edgecolor="#FFFFFF", linewidth=0.5, label="Prefill (tok/s)", zorder=3)
    bars_d = ax.bar(x + w / 2, decode, width=w, color=TEAL, edgecolor="#FFFFFF", linewidth=0.5, label="Decode (tok/s)", zorder=3)

    ax.set_ylim(0, 475)
    ax.set_xlim(-0.55, len(labels) - 0.38)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Throughput (tok/s)")
    ax.set_title("A. Last-Loop KV vs. Per-Loop KV Under the 4 GB Wall", fontweight="bold", pad=10)
    ax.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)

    # Value labels above bars (skip cluttering right-axis line region)
    for i, b in enumerate(bars_p):
        v = b.get_height()
        offset_y = 6 if i < 4 else 6
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + offset_y,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=6.9,
            color=BLUE,
            fontweight="bold",
            zorder=5,
        )
    for i, b in enumerate(bars_d):
        v = b.get_height()
        offset_y = 6 if i < 4 else 6
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + offset_y,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=6.9,
            color=TEAL,
            fontweight="bold",
            zorder=5,
        )

    ax2 = ax.twinx()
    ax2.set_ylim(0, 248)
    ax2.set_ylabel("dGPU Shared Δ (MiB)", color=AMBER)
    ax2.tick_params(axis="y", labelcolor=AMBER)
    ax2.spines["right"].set_color(AMBER)
    ax2.spines["top"].set_visible(False)
    ax.spines["top"].set_visible(False)

    ax2.axhline(128.0, color=AMBER, linestyle=":", linewidth=1.35, zorder=2, label="128 MiB Spill Threshold")
    ax2.plot(x[:4], shared_delta[:4], color=AMBER, linewidth=2.0, marker="o", markersize=6.2,
             markerfacecolor=AMBER, markeredgecolor="#FFFFFF", markeredgewidth=0.8, zorder=4, label="Shared Δ (Full GPU)")
    ax2.plot(x[3:], shared_delta[3:], color=RED, linewidth=2.0, linestyle="--", zorder=4)
    ax2.scatter([x[4]], [shared_delta[4]], color=RED, s=72, edgecolor="#FFFFFF", linewidth=0.9, zorder=5, label="Shared Δ (WDDM Spill)")

    # Annotate Shared Δ points cleanly away from bar labels
    shr_offsets = [(14, 10), (22, -13), (16, 10), (22, -13), (0, 9)]
    for i, val in enumerate(shared_delta):
        ox, oy = shr_offsets[i]
        va = "top" if oy < 0 else "bottom"
        col = RED if i == 4 else "#9A5B13"
        ax2.annotate(
            f"{val:.1f}",
            (x[i], val),
            xytext=(ox, oy),
            textcoords="offset points",
            ha="center",
            va=va,
            fontsize=6.8,
            fontweight="bold",
            color=col,
            bbox=dict(boxstyle="round,pad=0.16", fc="#FFFFFF", ec="none", alpha=0.88),
            zorder=6,
        )

    # Callout for K=4 per-loop cliff (clear of dashed line and bar label 26.6)
    ax.annotate(
        f"WDDM spill\n−{prefill_drop:.2f}× prefill\n−{decode_drop:.2f}× decode",
        xy=(x[4] - 0.14, 56),
        xytext=(3.02, 325),
        ha="center",
        va="center",
        fontsize=7.1,
        fontweight="bold",
        color=RED,
        bbox=dict(boxstyle="round,pad=0.32", fc="#FDF2F2", ec=RED, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.0, connectionstyle="arc3,rad=-0.12"),
        zorder=7,
    )

    # Combined legend inside upper-center open space
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(
        h1 + h2,
        l1 + l2,
        loc="upper right",
        bbox_to_anchor=(0.64, 0.99),
        fontsize=6.7,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#DCD8CE",
        ncol=1,
    )

    # ── Panel B: Blind 51-Task Rust Scaling at Constant VRAM ──
    ax = axes[1]
    me1 = k1["suites"]["multiple_e_humaneval_rs"]
    me4 = k4["suites"]["multiple_e_humaneval_rs"]
    sy1 = k1["suites"]["cairn_systems"]
    sy4 = k4["suites"]["cairn_systems"]

    metrics = [
        ("MultiPL-E\nPass@1", me1["pass_at_1_pct"], me4["pass_at_1_pct"], True),
        ("MultiPL-E\nCompile@1", me1["compile_at_1_pct"], me4["compile_at_1_pct"], True),
        ("Systems (21)\nPass@1", sy1["pass_at_1_pct"], sy4["pass_at_1_pct"], True),
        ("ME Type/Trait\nErr ↓", me1["type_trait_err_pct"], me4["type_trait_err_pct"], False),
    ]
    xb = np.arange(len(metrics))
    wb = 0.34
    v1 = np.array([m[1] for m in metrics])
    v4 = np.array([m[2] for m in metrics])

    b1 = ax.bar(xb - wb / 2, v1, width=wb, color=BLUE, edgecolor="#FFFFFF", linewidth=0.5, label="K=1 (last_loop)", zorder=3)
    b4 = ax.bar(xb + wb / 2, v4, width=wb, color=TEAL, edgecolor="#FFFFFF", linewidth=0.5, label="K=4 (last_loop)", zorder=3)

    ax.set_ylim(0, 86)
    ax.set_xticks(xb)
    ax.set_xticklabels([m[0] for m in metrics])
    ax.set_ylabel("Share of Blind Tasks (%)")
    ax.set_title("B. Blind 51-Task Rust Scaling at Constant VRAM (Q4_K_M, last_loop)", fontweight="bold", pad=10)
    ax.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for i, (name, a, b, higher_good) in enumerate(metrics):
        ax.text(b1[i].get_x() + b1[i].get_width() / 2, a + 1.2, f"{a:.1f}%", ha="center", va="bottom", fontsize=7.0, color=BLUE, fontweight="bold")
        ax.text(b4[i].get_x() + b4[i].get_width() / 2, b + 1.2, f"{b:.1f}%", ha="center", va="bottom", fontsize=7.0, color=TEAL, fontweight="bold")
        delta = b - a
        sign = "+" if delta > 0 else "−"
        top_y = max(a, b) + 6.8
        good = (delta > 0 and higher_good) or (delta < 0 and not higher_good)
        dcol = TEAL if good else RED
        dfill = "#ECF7F4" if good else "#FDF2F2"
        ax.text(
            xb[i],
            top_y,
            f"{sign}{abs(delta):.1f} pp",
            ha="center",
            va="bottom",
            fontsize=7.1,
            fontweight="bold",
            color=dcol,
            bbox=dict(boxstyle="round,pad=0.2", fc=dfill, ec=dcol, lw=0.7),
            zorder=5,
        )

    tok_drop_pct = (1.0 - float(me4["mean_tokens"]) / float(me1["mean_tokens"])) * 100.0
    shr1 = float(k1["memory"]["shared_delta_mib"])
    shr4 = float(k4["memory"]["shared_delta_mib"])
    callout = (
        f"MultiPL-E Avg Tokens: {me1['mean_tokens']:.1f} → {me4['mean_tokens']:.1f} (−{tok_drop_pct:.1f}%)\n"
        f"dGPU Shared Δ: {shr1:.1f} → {shr4:.1f} MiB (+{shr4 - shr1:.1f} MiB, Full GPU)"
    )
    ax.text(
        0.50,
        0.955,
        callout,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=7.4,
        fontweight="bold",
        color=INK,
        bbox=dict(boxstyle="round,pad=0.35", fc="#FAF9F6", ec="#CFCBC0", lw=0.9),
        zorder=6,
    )
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.80), fontsize=7.2, frameon=True, facecolor="#FFFFFF", edgecolor="#DCD8CE")

    fig.tight_layout(rect=[0, 0, 1, 0.925], w_pad=2.4)
    for out_path in OUT_PATHS:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=220, facecolor=BG)
        print(f"Saved: {out_path} ({out_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
