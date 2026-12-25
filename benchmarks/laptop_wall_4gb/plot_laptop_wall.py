#!/usr/bin/env python3
"""Generate 4-panel publication chart for CAIRN-TR-2026-07: The 4 GB Laptop Wall."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_PATH = Path(r"c:\WorkSpace\LLM\cairn-org\cairn-slate\benchmarks\laptop_wall_4gb\results\laptop_wall_summary.json")
OUT_PATH = Path(r"c:\WorkSpace\LLM\cairn-org\cairn-slate\assets\laptop_wall_4gb.png")

BG = "#FAF9F6"
GRID = "#E2E0D8"
INK = "#1B2430"
BLUE = "#2B5B84"
TEAL = "#1F8A70"
AMBER = "#D9822B"
RED = "#C0392B"
GRAY = "#7D8590"


def main() -> int:
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    hw = [r for r in data["hardware_matrix"] if r.get("status") == "ok"]
    qr = [r for r in data["qr_eval"] if r.get("status") in {"ok", "ok_precomputed"}]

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
            "font.size": 9,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=220)
    fig.suptitle(
        "The 4 GB Laptop Wall — RTX 3050 Laptop GPU (4096 MiB, Windows 10, llama.cpp b13559)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: GGUF Size vs Peak Dedicated VRAM & WDDM Shared Spillover (8k_q8, -ngl 99 -fit off)
    ax = axes[0, 0]
    p8 = sorted([r for r in hw if r["profile_id"] == "8k_q8"], key=lambda r: r["gguf_gib"])
    if p8:
        xs = np.array([r["gguf_gib"] for r in p8])
        ded = np.array([r["peak_dedicated_mib"] for r in p8])
        shr = np.array([max(0.0, r["shared_delta_mib"]) for r in p8])
        colors = [TEAL if r["no_wddm_spill"] else RED for r in p8]
        ax.scatter(xs, ded, c=colors, s=75, zorder=4, edgecolor="#111111", linewidth=0.6, label="Peak Dedicated VRAM")
        ax.axhline(4096, color=RED, linestyle="--", linewidth=1.3, label="Physical 4096 MiB Cap")
        ax2 = ax.twinx()
        ax2.bar(xs, shr, width=0.08, alpha=0.35, color=AMBER, label="WDDM dGPU Shared Δ (MiB)")
        ax2.axhline(128, color=AMBER, linestyle=":", linewidth=1.2, label="128 MiB Spill Threshold")
        ax2.set_ylabel("dGPU Shared Δ (MiB)", color=AMBER)
        ax2.tick_params(axis="y", labelcolor=AMBER)
        ax2.set_ylim(0, max(300.0, float(shr.max()) * 1.35))

        offsets_a = {
            "qwen35_2b_q4_k_m": (-4, -18),
            "minicpm5_2b_q4_k_m": (0, -24),
            "qwen35_2b_q6_k": (2, 11),
            "motif_rust_3b_q4_k_m": (6, 10),
            "motif_rust_3b_q6_k": (-28, 12),
            "minicpm5_2b_q8_0": (0, -16),
            "qwen35_4b_q4_k_m": (20, 12),
            "gemma4_e2b_it_q4_k_m": (-12, -16),
            "qwen35_4b_q6_k": (-26, 11),
        }
        for i, r in enumerate(p8):
            short = r["label"].replace("Motif-Rust-3B v1", "Motif-3B").replace("Gemma-4-E2B-it", "Gemma4-E2B")
            ox, oy = offsets_a.get(r["slug"], (0, 10))
            ax.annotate(
                short,
                (xs[i], ded[i]),
                xytext=(ox, oy),
                textcoords="offset points",
                fontsize=6.2,
                ha="center",
                arrowprops=dict(arrowstyle="-", color="#999999", lw=0.5) if abs(oy) > 13 or abs(ox) > 18 else None,
            )
    ax.set_title("A. Physical VRAM & Silent WDDM Spillover (8K Q8_0 KV, -ngl 99)", fontweight="bold")
    ax.set_xlabel("GGUF File Size (GiB)")
    ax.set_ylabel("Peak Dedicated VRAM (MiB)")
    ax.set_ylim(1400, 4450)
    ax.grid(True, color=GRID, linewidth=0.7)
    ax.legend(loc="lower right", fontsize=7)

    # Panel B: Context Scaling & WDDM Throughput Cliff (tok/s)
    ax = axes[0, 1]
    slug_order = []
    seen = set()
    for r in sorted(hw, key=lambda x: x["gguf_gib"]):
        if r["slug"] not in seen:
            seen.add(r["slug"])
            slug_order.append(r["slug"])
    by_sp = {(r["slug"], r["profile_id"]): r for r in hw}
    profs = [("4k_f16", "4K FP16 KV", BLUE), ("4k_q8", "4K Q8_0 KV", TEAL), ("8k_q8", "8K Q8_0 KV", AMBER), ("16k_q8", "16K Q8_0 KV", RED)]
    x = np.arange(len(slug_order))
    w = 0.19
    for idx, (pid, plab, col) in enumerate(profs):
        vals = [float(by_sp[(s, pid)]["decode_tps"]) if (s, pid) in by_sp else 0.0 for s in slug_order]
        ax.bar(x + (idx - 1.5) * w, vals, width=w, color=col, label=plab, edgecolor="#FFFFFF", linewidth=0.4)
    # Mark autofit speeds with star markers where available
    fit_x, fit_y = [], []
    for i, s in enumerate(slug_order):
        if (s, "8k_q8_autofit") in by_sp:
            fit_x.append(i + 0.5 * w)
            fit_y.append(float(by_sp[(s, "8k_q8_autofit")]["decode_tps"]))
    if fit_x:
        ax.scatter(fit_x, fit_y, marker="*", s=110, color="#111111", zorder=5, label="8K Q8_0 (-fit on)")
    short_labels = []
    for s in slug_order:
        rec = next(r for r in hw if r["slug"] == s)
        lbl = rec["label"].replace("Motif-Rust-3B v1", "Motif-3B").replace("Gemma-4-E2B-it", "Gemma4-E2B").replace(" (", "\n(")
        short_labels.append(lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=6.5, rotation=22, ha="right")
    ax.set_title("B. Decode Throughput Across Context & KV Type (-ngl 99)", fontweight="bold")
    ax.set_ylabel("Decode Speed (tok/s)")
    ax.grid(True, axis="y", color=GRID, linewidth=0.7)
    ax.legend(loc="upper right", fontsize=7, ncol=2)

    # Panel C: Quantization Retention (MultiPL-E Pass@1 & Systems Compile@1)
    ax = axes[1, 0]
    qr_labels, me_vals, sys_vals, sys_has = [], [], [], []
    for r in sorted(qr, key=lambda x: x["gguf_gib"]):
        lbl = r["label"].replace("Motif-Rust-3B v1", "Motif-3B").replace("Gemma-4-E2B-it", "Gemma4-E2B").replace(" (", "\n(")
        qr_labels.append(lbl)
        me_vals.append(float(r["suites"].get("multiple_e_humaneval_rs", {}).get("pass_at_1_pct", 0.0)))
        sy = r["suites"].get("cairn_systems")
        sys_has.append(sy is not None and sy.get("compile_at_1_pct") is not None)
        sys_vals.append(float(sy["compile_at_1_pct"]) if (sy and sy.get("compile_at_1_pct") is not None) else 0.0)
    x2 = np.arange(len(qr_labels))
    ax.bar(x2 - 0.19, me_vals, width=0.38, color=BLUE, label="Blind MultiPL-E [0..29] Pass@1 %")
    ax.bar(x2 + 0.19, sys_vals, width=0.38, color=TEAL, label="Blind Cairn Systems (21) Compile@1 %")
    for i, (m, s, hs) in enumerate(zip(me_vals, sys_vals, sys_has)):
        ax.text(i - 0.19, m + 1.5, f"{m:.0f}", ha="center", fontsize=6.5)
        ax.text(i + 0.19, (s + 1.5) if hs else 2.0, f"{s:.0f}" if hs else "N/A", ha="center", fontsize=6.0 if not hs else 6.5, color=INK if hs else GRAY)
    ax.set_xticks(x2)
    ax.set_xticklabels(qr_labels, fontsize=6.7, rotation=18, ha="right")
    ax.set_ylim(0, 108)
    ax.set_title("C. Compiler-Verified Rust Accuracy on RTX 3050m 4 GB", fontweight="bold")
    ax.set_ylabel("Percentage (%)")
    ax.grid(True, axis="y", color=GRID, linewidth=0.7)
    ax.legend(loc="upper right", fontsize=7.5)

    # Panel D: Consumer 4 GB Pareto Frontier (Decode tok/s vs Blind MultiPL-E Pass@1)
    ax = axes[1, 1]
    offsets_d = {
        "qwen35_4b_q6_k": (6, 8),
        "qwen35_4b_q4_k_m": (-12, -16),
        "minicpm5_2b_q8_0": (8, -10),
        "motif_rust_3b_q6_k": (8, 5),
        "motif_rust_3b_q4_k_m": (-22, -17),
        "gemma4_e2b_it_q4_k_m": (7, 7),
        "qwen35_2b_q6_k": (-24, 9),
        "minicpm5_2b_q4_k_m": (-32, -16),
        "qwen35_2b_q4_k_m": (-48, -15),
    }
    for r in qr:
        me = r["suites"].get("multiple_e_humaneval_rs", {})
        if not me:
            continue
        spd = float(me.get("mean_decode_tps") or 0.0)
        acc = float(me.get("pass_at_1_pct") or 0.0)
        shr_d = float((r.get("memory") or {}).get("shared_delta_mib") or 0.0)
        ok_gpu = (shr_d < 128.0) and (not r.get("autofit", False))
        col = TEAL if ok_gpu else RED
        sz = 40 + 42 * float(r["gguf_gib"])
        ax.scatter(spd, acc, s=sz, c=col, edgecolor="#111111", linewidth=0.7, alpha=0.9, zorder=4)
        short = r["label"].replace("Motif-Rust-3B v1", "Motif-3B").replace("Gemma-4-E2B-it", "Gemma4-E2B")
        ox, oy = offsets_d.get(r["slug"], (6, 4))
        ax.annotate(short, (spd, acc), xytext=(ox, oy), textcoords="offset points", fontsize=6.4)
    # Legend proxies
    ax.scatter([], [], c=TEAL, s=80, edgecolor="#111111", label="True Full-GPU (Shared Δ < 128 MiB)")
    ax.scatter([], [], c=RED, s=80, edgecolor="#111111", label="WDDM Spill or CPU Offload (-fit on)")
    ax.set_title("D. 4 GB Laptop Pareto Frontier (Size ∝ GGUF GiB)", fontweight="bold")
    ax.set_xlabel("Mean Decode Speed on MultiPL-E (tok/s)")
    ax.set_ylabel("Blind MultiPL-E [0..29] Pass@1 (%)")
    ax.set_ylim(0, 105)
    ax.grid(True, color=GRID, linewidth=0.7)
    ax.legend(loc="lower right", fontsize=7.5)

    plt.tight_layout(rect=[0, 0.01, 1, 0.945])
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=220, facecolor=BG)
    plt.close(fig)
    print(f"Saved 4-panel chart -> {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
