# CAIRN-TR-2026-07 — The 4 GB Laptop Wall

**Title:** *The 4 GB Laptop Wall: Silent WDDM Spillover, Multi-Architecture Quantization Cliffs, and Real Consumer Usability of $\le$4B Models*  
**Status:** `Verified & Published` (December 31, 2026 — updated with `Dory2.0-4B Q4_K_M K=1..4`) · [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25836791.svg)](https://doi.org/10.5281/zenodo.25836791)  
**Lab:** [Cairn Artificial Intelligence](https://cairnlab.cv) · **Hub:** [huggingface.co/CairnLab](https://huggingface.co/CairnLab)  
**Hardware:** Windows 10, `NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB)`, `llama.cpp b13559` (`CUDA 13.5`, commit `6a72ead81`), `rustc 1.98.0` / `clippy 0.1.98`  
**Raw Data & Scripts:** [`benchmarks/laptop_wall_4gb/`](benchmarks/laptop_wall_4gb/) · [`report_4gb_wall.json`](report_4gb_wall.json) · PDF [`paper/cairn_tr_2026_07_4gb_laptop_wall.pdf`](paper/cairn_tr_2026_07_4gb_laptop_wall.pdf)

![The 4 GB Laptop Wall — 4-Panel Summary](assets/laptop_wall_4gb.png)

---

## 1. Why We Ran This Study

Most "local LLM" leaderboards benchmark compact models on server GPUs (`H200`, `RTX PRO 6000`). On a real Windows laptop with a `4096 MiB` discrete GPU (`RTX 3050m`), two hidden effects distort both speed and quality:

1. **Silent WDDM Shared GPU Spillover:** Windows does not crash with an OOM when VRAM runs out — the driver silently pages tensors into system RAM across PCIe while `nvidia-smi` reports a flat `3833–3898 MiB`.
2. **Small-Model 4-Bit Quantization Cliffs:** Shipping `Q4_K_M` as the universal default quietly strips double-digit accuracy from `2B–3B` code models even when `Q6_K` or `Q8_0` fits completely inside `4 GB VRAM`.

We tested **9 GGUF operating points (`1.193 → 3.284 GiB`) across 4 architectures** (`Qwen3.5-2B`, `MiniCPM5-2B`, `Motif-Rust-3B v1`, `Qwen3.5-4B`, and `Gemma-4-E2B-it`) using dGPU-LUID-isolated Windows WDDM counters (`luid_0x00000000_0x00012719_phys_0`, separating the discrete GPU from the iGPU's `~528 MiB` shared allocation), **38 hardware matrix probes**, and the **51-task blind compiler-verified Rust suite** (`nuprl/MultiPL-E humaneval-rs [0..29]` + `Cairn Rust Systems (21)`).

---

## 2. Verified Hardware Matrix (Selected `8K Q8_0 KV` + Wall-Crossing Probes)

| Model (`GGUF Size`) | Profile | Context / KV | Peak Ded. MiB (+Δ) | dGPU Shared Δ | Decode tok/s | Prompt tok/s | True Full-GPU |
|---|---|---|---:|---:|---:|---:|---|
| `Qwen3.5-2B` (`Q4_K_M`, `1.193 GiB`) | `8k_q8` | 8K `Q8_0` | `2306` (`+1386`) | `87.2 MiB` | `96.68` | `836.8` | ✅ |
| `MiniCPM5-2B` (`Q4_K_M`, `1.454 GiB`) | `8k_q8` | 8K `Q8_0` | `2508` (`+1632`) | `83.5 MiB` | `86.63` | `1293.2` | ✅ |
| `Qwen3.5-2B` (`Q6_K`, `1.467 GiB`) | `8k_q8` | 8K `Q8_0` | `2542` (`+1667`) | `84.1 MiB` | `82.18` | `413.0` | ✅ |
| `Motif-Rust-3B v1` (`Q4_K_M`, `1.797 GiB`) | `8k_q8` | 8K `Q8_0` | `2765` (`+2103`) | `82.3 MiB` | `72.86` | `1110.1` | ✅ |
| `Motif-Rust-3B v1` (`Q6_K`, `2.364 GiB`) | `8k_q8` | 8K `Q8_0` | `3581` (`+2677`) | `83.4 MiB` | `53.23` | `811.8` | ✅ |
| `MiniCPM5-2B` (`Q8_0`, `2.496 GiB`) | `8k_q8` | 8K `Q8_0` | `3481` (`+2575`) | `84.0 MiB` | `60.85` | `1082.0` | ✅ |
| `Qwen3.5-4B` (`Q4_K_M`, `2.553 GiB`) | `8k_q8` | 8K `Q8_0` | `3648` (`+2919`) | `86.3 MiB` | `48.72` | `228.7` | ✅ |
| **`Gemma-4-E2B-it` (`Q4_K_M`, `2.893 GiB`)** | `8k_q8` | 8K `Q8_0` | **`2232` (`+1564`)** | `86.0 MiB` | **`83.96`** | `501.7` | ✅ (PLE) |
| `Qwen3.5-4B` (`Q6_K`, `3.284 GiB`) | `4k_f16` (`-ngl 99`) | 4K `FP16` | `3898` (`+3239`) | **`172.6 MiB`** | `14.51` | `177.9` | ❌ WDDM spill |
| `Qwen3.5-4B` (`Q6_K`, `3.284 GiB`) | `4k_q8` (`-ngl 99`) | 4K `Q8_0` | `3833` (`+3468`) | **`198.2 MiB`** | `13.36` | `72.4` | ❌ WDDM spill |
| `Qwen3.5-4B` (`Q6_K`, `3.284 GiB`) | `8k_q8` (`-ngl 99`) | 8K `Q8_0` | `3867` (`+3473`) | **`283.6 MiB`** | `12.82` | `79.4` | ❌ WDDM spill |
| `Qwen3.5-4B` (`Q6_K`, `3.284 GiB`) | `16k_q8` (`-ngl 99`) | 16K `Q8_0` | `3854` (`+3460`) | **`433.6 MiB`** | `12.39` | `75.6` | ❌ WDDM spill |
| **`Qwen3.5-4B` (`Q6_K`, `3.284 GiB`)** | `8k_q8_autofit` (`-fit on`) | 8K `Q8_0` | **`2817` (`+2452`)** | `95.3 MiB` | **`14.97`** | `60.6` | CPU offload |

---

## 3. Compiler-Verified Rust Quantization Retention (`QR_q`, `N = 51` Blind)

All evaluations ran deterministically (`temp=0.0`, `--reasoning off`, `max_tokens=1024`, local `rustc 1.98.0` + `clippy 0.1.98`). `QR_q = Pass@1_q / Pass@1_ref` compares against T4 `FP16` non-thinking references from `CAIRN-TR-2026-03`, except **`Gemma-4-E2B-it`**, which uses an unquantized **`torch.bfloat16`** Colab Tesla T4 reference (`9.549 GiB` peak VRAM, `988/988` BF16 tensors, `5.10B` total params, `0` leaked think tags) because Gemma 4 overflows raw `FP16` on Turing `sm_75`.

| Model (`Quant`, `GGUF GiB`) | Profile | `ME [0..29]` Pass@1 | `ME` Comp@1 | `QR_q` (`Δ pp`) | `Systems (21)` Pass@1 | `Systems` Comp@1 | `Systems` Clippy | Mean `tok/s` (`ME`) | Peak Ded. MiB | Shared Δ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-2B` (`Q4_K_M`, `1.19`) | `8k_q8` | `33.3%` | `70.0%` | **`71.4%` (`−13.3`)** | `9.5%` | `23.8%` | `9.5%` | `104.0` | `2038` | `94.8` |
| `Qwen3.5-2B` (`Q6_K`, `1.47`) | `8k_q8` | **`50.0%`** | `76.7%` | `107.1%` (`+3.3`) | `9.5%` | `28.6%` | `14.3%` | `91.5` | `2332` | `97.1` |
| `MiniCPM5-2B` (`Q4_K_M`, `1.45`) | `8k_q8` | `40.0%` | `53.3%` | **`63.2%` (`−23.3`)** | `4.8%` | `9.5%` | `4.8%` | `91.9` | `2292` | `90.5` |
| `MiniCPM5-2B` (`Q8_0`, `2.50`) | `8k_q8` | **`60.0%`** | `63.3%` | `94.7%` (`−3.3`) | `4.8%` | **`19.1%`** | `4.8%` | `61.4` | `3241` | `120.4` |
| `Motif-Rust-3B v1` (`Q4_K_M`, `1.80`) | `8k_q8` | `83.3%` | `96.7%` | `96.2%` (`−3.3`) | `4.8%` | `42.9%` | `28.6%` | `75.1` | `2897` | `0.0` |
| **`Motif-Rust-3B v1` (`Q6_K`, `2.36`)** | `8k_q8` | **`90.0%`** | **`100.0%`** | `103.8%` (`+3.3`) | `14.3%` | **`66.7%`** | **`38.1%`** | `60.7` | `3477` | `0.0` |
| `Qwen3.5-4B` (`Q4_K_M`, `2.55`) | `8k_q8` | `60.0%` | `73.3%` | `94.7%` (`−3.3`) | `19.1%` | `33.3%` | `14.3%` | `46.1` | `3623` | `105.4` |
| **`Gemma-4-E2B-it` (`Q4_K_M`, `2.89`)** | `8k_q8` | **`86.7%`** | `93.3%` | **`100.0%` (`0.0`)**† | **`52.4%` (`11/21`)** | `61.9%` | **`38.1%`** | **`80.0`** | **`2174`** | `127.1` |
| `Qwen3.5-4B` (`Q6_K`, `3.28`) | `8k_q8_autofit` | `70.0%` | `86.7%` | `110.5%` (`+6.7`) | *(skipped)* | *(skipped)* | *(skipped)* | `13.8` | `2970` | `88.0` |

*(† `Gemma-4-E2B-it` unquantized `BF16` Colab T4 reference: `MultiPL-E [0..29]` `86.67%` (`26/30`) Pass@1 / `93.33%` Comp@1 → **`QR_q = 100.0%` (`0.0 pp`)**; `Cairn Systems (21)` `52.38%` (`11/21`) Pass@1 / `66.67%` (`14/21`) Comp@1 / `33.33%` Clippy → Pass@1 **`QR_q = 100.0%` (`0.0 pp`)**, Compile@1 `QR_q = 92.85%` (`−4.77 pp`). Full 38-probe matrix, BF16 reference traces, and per-task `cairn.trace.v1` JSONL files live in `benchmarks/laptop_wall_4gb/results/`.)*

---

## 4. Key Takeaways & Excluded Ecosystem Models

1. **The `2B–3B` 4-Bit Quantization Trap is real across 3 independent architectures:** `Q4_K_M` cost **`−13.3 pp`** on `Qwen3.5-2B`, **`−23.3 pp`** on `MiniCPM5-2B` (and halved Systems Compile@1), and **`−23.8 pp` Systems Compile@1** on `Motif-Rust-3B v1`. Upgrading to `Q6_K`/`Q8_0` stays 100% inside `4 GB VRAM` at `60–92 tok/s`.
2. **Off-VRAM embedding tables (`PLE` / `Engram`) deliver zero-loss 4-bit retention and reshape the `4 GB` frontier:** `Gemma-4-E2B-it` (`5.10B` total params, `2.893 GiB` file) uses **1,300 MiB less dGPU VRAM** than `Motif-Rust-3B Q6_K` while running at **`80 tok/s`** (`0` thinking tokens), holding exact **`QR_q = 100.0%` (`0.0 pp`)** against unquantized `BF16` on **both** blind `MultiPL-E` (`26/30 = 86.7%`) and blind `Cairn Systems` (`11/21 = 52.4%`, **`3.67×`** `Motif-Rust-3B Q6_K` and `2.75×` `Qwen3.5-4B Q4_K_M`). Conversely, on **`SYSUSELab/RustEvo2` (`N=50`)**, our compact specialist `Motif-Rust-3B v1 Q6_K` still leads by **`+12.0 pp`** Raw Pass@1 (`66.0%` vs `54.0%`, `+R1` `74.0%` vs `60.0%`) in `5.7×` fewer tokens (`46.4` vs `266.5`). This empirically validates Cairn's architectural focus on host-RAM conditional memory (`Engram`) for `Cadenza` alongside domain-verified RLVR.
3. **Never rely on silent WDDM spillover (and watch concurrent browser/desktop VRAM):** When `Qwen3.5-4B Q6_K` (`3.284 GiB`) crossed the wall under `-ngl 99 -fit off`, decode collapsed **`3.8×`** while `Shared Δ` scaled up to `433.6 MiB`. Explicit **`-fit on`** cut Dedicated VRAM by **`−1,050 MiB`** and beat silent spillover by **`+16.8%`**. Likewise, in the concurrent headless Chrome `cairn-motif-ui` suite (`12` tasks, `4,096`-token cap), `Gemma-4-E2B-it Q4_K_M (non-thinking)` hit `0.4583` raw Mean Reward (`2.04×` `Qwen3.5-4B`'s `0.2250`, `64.65` vs `29.16 tok/s`; `+R1` `0.5042` vs `0.5625`), while bounded `think@1024` clipped `6/12` apps and dropped raw reward to `0.2458` (`+R1` `0.4875`). With live desktop apps (`1.29–1.51 GiB` baseline) + Chrome 145 running alongside `llama-server`, dGPU `Shared Δ` reached `172.7–200.4 MiB` (similar to `Qwen3.5-4B`'s `205.2 MiB` standalone+Chrome).
4. **Verified ecosystem exclusions on `4 GB` laptops:**
   - `google/gemma-4-E4B-it (Q4_K_M)` = **`4.635 GiB`** (exceeds physical `4.00 GiB` VRAM before KV cache or Windows DWM).
   - `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B` = official HF repo ships **BF16-only (`7.677 GiB`)** and requires unmerged `llama.cpp PR #32766` (`dory` architecture absent from stock `llama.cpp b13559`).

*(Note on `baseline_shared_mib` during multi-hour runs: Windows CUDA driver staging uses `~80–127 MiB` dGPU Shared baseline; `Gemma-4-E2B-it` hit `127.1 MiB` during its 51-task run right at the `128 MiB` threshold while keeping `2174 MiB` Dedicated and `80.0 tok/s` — zero PCIe thrashing. Also note `+3.3` to `+6.7 pp` `QR_q > 100%` on `N=30` reflects greedy tie-breaking variance across `CUDA sm_86` vs `PyTorch T4 FP16` kernels.)*

---

## 5. Addendum (December 30, 2026) — NVIDIA `Dory2.0-4B` Looped `Q4_K_M` (`K=1..4`, PR `#32766`)

![Dory2.0-4B Looped Recurrence on 4 GB VRAM](assets/dory2_loop_wall.png)

We built `shan18/llama.cpp@nemotron-academia` (`PR #32766`, CUDA `sm_86`, `381/381`) inside WSL2 Ubuntu 26.04 and benchmarked community quant **`maternion/Nemotron-Labs-Dory2.0-4B-GGUF` `Q4_K_M` (`2.573 GiB`)** on the exact same **`RTX 3050m 4 GB`** (`8K Q8_0 KV`, `--no-context-shift --flash-attn on`) with dGPU-LUID-isolated Windows WDDM Shared GPU Memory polling. Script & raw traces: [`benchmarks/laptop_wall_4gb/bench_dory2_4gb.py`](benchmarks/laptop_wall_4gb/bench_dory2_4gb.py), [`results/dory2_4b/`](benchmarks/laptop_wall_4gb/results/dory2_4b/).

### 5.1 `Last-Loop KV` vs `Per-Loop KV` Hardware Matrix (`8K Q8_0 KV`)

| Profile | Loops `K` | KV Mode | Peak Ded. MiB (+Δ) | dGPU Shared Δ | Prefill `tok/s` | Decode `tok/s` | True Full-GPU |
|---|---:|---|---:|---:|---:|---:|---|
| `k1_last_loop_8k_q8` | 1 | `last_loop` | `3706` (`+1237`)* | **`75.5 MiB`** | `326.74` | **`51.00`** | ✅ |
| `k2_last_loop_8k_q8` | 2 | `last_loop` | `3523` (`+2736`) | **`76.1 MiB`** | `147.30` | `29.65` | ✅ |
| `k3_last_loop_8k_q8` | 3 | `last_loop` | `3451` (`+2675`) | **`76.3 MiB`** | `92.32` | `20.91` | ✅ |
| **`k4_last_loop_8k_q8`** | **4** | **`last_loop`** | **`3548` (`+2762`)** | **`90.0 MiB`** | **`131.54`** | **`19.08`** | ✅ |
| `k4_per_loop_8k_q8` | 4 | `per_loop` | `3905` (`+3143`) | **`229.0 MiB`** | `26.55` (`−4.95×`) | `12.07` (`−1.58×`) | ❌ WDDM spill |

*(\*Transient desktop baseline was `2,469 MiB` during `K=1` only; `K=2..4` started from `762–787 MiB`.)*

### 5.2 Blind 51-Task Rust Loop Scaling (`--reasoning off`, `max_tokens=1024`, `rustc 1.98`)

| Config | `ME [0..29]` Pass@1 | `ME` Comp@1 | `ME` TT Err | `ME` Avg Tok | `Systems (21)` Pass@1 | `Systems` Comp@1 | `Systems` Clippy | Decode `tok/s` | Peak Ded. MiB | Shared Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Dory2.0-4B Q4_K_M` (`K=1`) | `40.0%` | `50.0%` | `46.7%` | `185.8` | `14.3%` | `14.3%` | `9.5%` | `50.7 / 49.4` | `3185` | `86.4 MiB` |
| **`Dory2.0-4B Q4_K_M` (`K=4`)** | **`53.3%` (`+13.3`)** | **`63.3%` (`+13.3`)** | **`26.7%`** | **`119.1` (`−35.9%`)** | **`19.1%` (`+4.8`)** | **`19.1%`** | `9.5%` | `21.4 / 21.2` | `3284` | **`86.9 MiB` (`+0.5`)** |

**Key finding:** `Q4_K_M` **does NOT break `Dory2.0-4B`'s latent recurrence** on a `4 GB` laptop — going `K=1 → K=4` adds only **`+0.5 MiB`** dGPU Shared Δ while lifting blind `MultiPL-E` Pass@1 and Compile@1 by **`+13.3 pp`** and cutting output tokens by **`−35.9%`**. Still, in non-thinking Rust it trails `Gemma-4-E2B-it Q4_K_M` (`86.7% / 52.4%`) and `Motif-Rust-3B v1 Q6_K` (`90.0% / 14.3%`, Systems Comp `66.7%`).

### 5.3 `cairn-motif-ui` (`12` Chrome Playwright Tasks, `K=2`, `non_thinking`) & Live Russian Audit

- **`cairn-motif-ui` (`K=2`, `last_loop`, `4096` tok, Peak `3152 MiB`, Shared Δ `86.0 MiB`, `true_full_gpu=True`, `35.34 tok/s`, `2196.8` avg tok):**
  - **Raw (v0):** `Pass@1 = 0.0%`, `TSC/Build/Runtime/Resp/WCAG/Anti-Slop = 25.0%`, `A11y = 8.3%`, `Behavior = 0.0%`, **`Mean Reward = 0.1958`**.
  - **After `+R1` Compiler + Playwright Feedback:** **`Pass+R1 = 8.3%` (`1/12` — first model in Cairn's history to pass all 8 checks incl. Playwright on `inference_pricing_calculator`!)**, `TSC/Build/Runtime/Resp/WCAG/Anti-Slop = 58.3%`, `A11y = 41.7%`, `Behavior = 8.3%`, **`Mean Reward = 0.4917`**.
- **6-Prompt Live Russian Audit (`K=2` & `K=4`, `--reasoning-budget 1024`, `max_tokens=1536`, [`dory2_ru_audit.md`](benchmarks/laptop_wall_4gb/results/dory2_4b/dory2_ru_audit.md)):**
  - **Strong underlying reasoning & code:** Both `K=2` and `K=4` solved `group_anagrams` correctly (`sorted(word.casefold())`/`lower()`, outperforming both Base `Qwen3.5-4B` and `Motif-4B v2`), nailed both bugs in `03_bug_fix`, gave the sharpest PCIe + RAM-offload explanation in `06_ru_explanation`, and refused fake `stdsql.async_migrate` (`K=4` clean; `K=2` invented `flysql`).
  - **Untrained Russian flaws:** noticeable grammar/gender errors (*«последнюю возможную окно»*, *«в первом комнатах»*), occasional CJK leak (`累积` at `K=2`), English drift (`<html lang="en">` at `K=4`), and truncated Pomodoro HTMLs because `--reasoning-budget 1024` consumed most of `max_tokens=1536`. This confirms `Dory2.0-4B` has strong latent capacity for Russian once post-trained on clean RU+EN `Sampled OPD` + `RLVR` on grant GPUs (`L40S/A100/H100`).
