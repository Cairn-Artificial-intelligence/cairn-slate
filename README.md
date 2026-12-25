# Cairn Slate (`cairn-slate`)

A thin, single-binary, pure Rust 2021 local AI workbench engineered for **consumer 4 GB VRAM GPUs** (reference target: NVIDIA RTX 3050 Laptop GPU 4 GB) and **`CairnLab/motif-rust-3b`**.

Cairn Slate embeds a zero-dependency HTML workbench directly into the native Rust binary, manages a local `llama-server` CUDA sidecar with verified 4 GB VRAM flags, computes exact per-token Shannon entropy to surface high-entropy reasoning forks, tracks **Windows Shared GPU Memory spillover**, runs `clippy-driver` / `rustc` compiler-in-the-loop verification with 1-click Auto-Repair, and logs unified **`cairn.trace.v1`** JSONL telemetry.

## Features

- **Single-Binary Local Workbench**: `tiny_http` + embedded HTML/CSS/JS (`include_str!`) — zero Node runtime, zero external frontend bundler, zero heavy async runtimes.
- **Exact Token Shannon Entropy (`src/entropy.rs`)**: Computes $H_t = -\sum_i p_i \ln p_i$ (nats) with lumped residual tail mass bound from OpenAI-compatible `llama-server` `logprobs` (`top_logprobs: 20`), flagging top-20% / $H_t \ge 0.35$ high-entropy reasoning forks inline and in an SVG sparkline.
- **Dedicated + Windows Shared VRAM Telemetry (`src/gpu.rs`)**: Queries `nvidia-smi` for Dedicated VRAM and Windows `\GPU Adapter Memory(*)\Shared Usage` (isolated to the discrete adapter via `\Dedicated Usage`) to verify true full-GPU residency (`shared_delta_mib < 128 MiB => true_full_gpu = true`).
- **Compiler-in-the-Loop Rust Verifier (`src/rust_verifier.rs`)**: Invokes `clippy-driver` (falling back to `rustc`) with `--edition=2021 --emit=metadata --error-format=json`, detects forbidden `unsafe` blocks/functions/impls while ignoring comments/strings, classifies borrow-checker (`E0382`, `E0502`, `E0597`, `E0499`, `E0106`, `E0621`, `E0716`, …) and type/trait (`E0277`, `E0308`, `E0599`, `E0425`, …) codes, and formats concise compiler feedback for 1-turn **Auto-Repair**.
- **Managed `llama-server` Sidecar (`src/llama.rs`)**: Auto-discovers `llama-server`, spawns with Cairn's verified 4 GB VRAM flags (`-ngl 99 -c 8192 -np 1 -b 128 -ub 64 -fa on -ctk q8_0 -ctv q8_0 --jinja --spec-type ngram-simple --spec-ngram-simple-size-n 4 --spec-ngram-simple-size-m 16`), and guarantees child cleanup on `Drop` / `Ctrl+C`.
- **Unified `cairn.trace.v1` JSONL Logger (`src/trace.rs`)**: Appends schema-compliant experiment telemetry inspectable live in the built-in Trace Inspector modal.

## Technical Report: `CAIRN-TR-2026-07` (*The 4 GB Laptop Wall*)

This repository also hosts the reproducible benchmark harness, raw 38-probe hardware matrix, `cairn.trace.v1` traces, 4-panel chart, and compiled LaTeX preprint for **`CAIRN-TR-2026-07`**:
- Report: [`REPORT_4GB_WALL.md`](REPORT_4GB_WALL.md)
- Machine-readable summary: [`report_4gb_wall.json`](report_4gb_wall.json)
- Compiled PDF: [`paper/cairn_tr_2026_07_4gb_laptop_wall.pdf`](paper/cairn_tr_2026_07_4gb_laptop_wall.pdf)
- Harness: [`benchmarks/laptop_wall_4gb/run_laptop_wall.py`](benchmarks/laptop_wall_4gb/run_laptop_wall.py)

## Quick Start

### Build

```powershell
cargo build --release
```

### Inspect Local Hardware & Toolchain

```powershell
.\target\release\cairn-slate.exe doctor
```

### Launch the Local Workbench UI

```powershell
.\target\release\cairn-slate.exe serve --model path\to\motif-rust-3b-Q6_K.gguf --port 7860
```

Open `http://127.0.0.1:7860` in your browser.

### Headless CLI Chat + Rust Verification + Auto-Repair

```powershell
.\target\release\cairn-slate.exe chat `
  --model path\to\motif-rust-3b-Q6_K.gguf `
  --prompt "Write a safe Rust 2021 function to merge two sorted slices." `
  --verify-rust `
  --auto-repair `
  --trace-out traces.jsonl
```

### Standalone Rust File Verification

```powershell
.\target\release\cairn-slate.exe verify snippet.rs
```

## HTTP API (`cairn-slate serve`)

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/` | Embedded Cairn Slate Workbench UI |
| `GET` | `/api/health` | Liveness probe |
| `GET` | `/api/status` | Active model, live Dedicated + Windows Shared VRAM, toolchain versions |
| `POST` | `/api/chat` | Proxy to `llama-server` with `logprobs`, exact Shannon entropy, optional auto-verify, and `cairn.trace.v1` logging |
| `POST` | `/api/verify` | Run `clippy-driver` / `rustc` + `unsafe` check on Rust source or fenced markdown |
| `POST` | `/api/repair` | 1-turn compiler-guided self-repair + automatic re-verification + `cairn.trace.v1` logging |
| `GET` | `/api/traces?limit=50` | Recent `cairn.trace.v1` JSONL records |

## License

Apache-2.0 — Copyright 2026 Cairn Artificial Intelligence.
