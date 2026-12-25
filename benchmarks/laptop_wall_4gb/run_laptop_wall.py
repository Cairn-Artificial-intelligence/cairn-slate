#!/usr/bin/env python3
"""The 4 GB Laptop Wall (`CAIRN-TR-2026-07`) — Reproducible Consumer GPU Benchmark.

Measures real local GGUF behavior on Windows 10 `NVIDIA GeForce RTX 3050 Laptop GPU (4 GB)`
using headless `llama.cpp b13559` (`CUDA 13.5`) with:
  1. dGPU-LUID-isolated Windows WDDM Shared GPU Memory Δ (so iGPU RAM never pollutes dGPU spill)
     + `nvidia-smi` Dedicated VRAM continuous 0.5s background polling.
  2. Phase A — 9-point VRAM & WDDM spillover matrix (`1.19 GiB` -> `3.28 GiB`) across:
     `4k_f16`, `4k_q8`, `8k_q8`, `16k_q8` (`-ngl 99 -fit off`), plus `8k_q8_autofit` (`-fit on`)
     for wall-crossing models (`>= 2.8 GiB`) comparing silent WDDM spillover vs explicit CPU offload.
  3. Phase B — Compiler-verified Quantization Retention (`QR_q`) on the blind 51-task Rust suite
     (`nuprl/MultiPL-E humaneval-rs [0..29]` + `Cairn Rust Systems (21)`) compiled via local
     `rustc` + `clippy-driver`, emitting unified `cairn.trace.v1` JSONL traces.

Results are checkpointed after every model so the runner is fully resume-safe.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

RUST_SRC = Path(r"c:\WorkSpace\LLM\cairn-org\cairn-motif-rust\src")
if str(RUST_SRC) not in sys.path:
    sys.path.insert(0, str(RUST_SRC))

LLAMA_SERVER_DEFAULT = Path(r"c:\WorkSpace\LLM\tools\llama-cpp-b13559\llama-server.exe")
MODEL_DIR_DL = Path(r"c:\WorkSpace\LLM\models\laptop_wall_4gb")
MODEL_QWEN35_4B_Q4 = Path(r"c:\WorkSpace\LLM\models\qwen35-4b\Qwen3.5-4B-Q4_K_M.gguf")
MODEL_MOTIF_Q4 = Path(
    r"c:\WorkSpace\LLM\cairn-org\cairn-motif-rust\artifacts\cairn-motif-rust-3b-release\out\gguf\motif-rust-3b-Q4_K_M.gguf"
)
MODEL_MOTIF_Q6 = Path(
    r"c:\WorkSpace\LLM\cairn-org\cairn-motif-rust\artifacts\cairn-motif-rust-3b-release\out\gguf\motif-rust-3b-Q6_K.gguf"
)
MOTIF_LOCAL_DIR = Path(r"c:\WorkSpace\LLM\cairn-org\cairn-motif-rust\runs\local_rtx3050m")

SYSTEM_PROMPT = (
    "You are a Rust systems programmer. Write clean, idiomatic, safe Rust 2021 code using only "
    "the standard library (no `unsafe`, no `fn main()`). Output your final code inside a single "
    "```rust code block."
)

HARDWARE_PROMPT = (
    "Implement a safe generic `RingBuffer<T>` in Rust 2021 using `Vec<Option<T>>` with "
    "`new(capacity: usize)`, `push(&mut self, value: T) -> Result<(), T>`, "
    "`pop(&mut self) -> Option<T>`, `len(&self) -> usize`, and `is_empty(&self) -> bool`."
)

# Verified FP16 non-thinking reference baselines from CAIRN-TR-2026-03 (Kaggle T4 FP16).
# Gemma 4 E2B-it has no prior Rust FP16 baseline (fresh local measurement only).
COHORT: list[dict[str, Any]] = [
    {
        "slug": "qwen35_2b_q4_k_m",
        "label": "Qwen3.5-2B (Q4_K_M)",
        "family": "Qwen3.5-2B",
        "arch": "Hybrid DeltaNet+GQA",
        "quant": "Q4_K_M",
        "path": MODEL_DIR_DL / "Qwen3.5-2B-Q4_K_M.gguf",
        "run_autofit": False,
        "run_qr_eval": True,
        "fp16_ref": {"me_pass_pct": 46.67, "me_comp_pct": 70.0, "sys_pass_pct": 9.52, "sys_comp_pct": 19.05},
    },
    {
        "slug": "minicpm5_2b_q4_k_m",
        "label": "MiniCPM5-2B (Q4_K_M)",
        "family": "MiniCPM5-2B",
        "arch": "Dense GQA (2 KV)",
        "quant": "Q4_K_M",
        "path": MODEL_DIR_DL / "MiniCPM5-2B-Q4_K_M.gguf",
        "run_autofit": False,
        "run_qr_eval": True,
        "fp16_ref": {"me_pass_pct": 63.33, "me_comp_pct": 66.67, "sys_pass_pct": 9.52, "sys_comp_pct": 19.05},
    },
    {
        "slug": "qwen35_2b_q6_k",
        "label": "Qwen3.5-2B (Q6_K)",
        "family": "Qwen3.5-2B",
        "arch": "Hybrid DeltaNet+GQA",
        "quant": "Q6_K",
        "path": MODEL_DIR_DL / "Qwen3.5-2B-Q6_K.gguf",
        "run_autofit": False,
        "run_qr_eval": True,
        "fp16_ref": {"me_pass_pct": 46.67, "me_comp_pct": 70.0, "sys_pass_pct": 9.52, "sys_comp_pct": 19.05},
    },
    {
        "slug": "motif_rust_3b_q4_k_m",
        "label": "Motif-Rust-3B v1 (Q4_K_M)",
        "family": "Motif-Rust-3B v1",
        "arch": "Dense GQA (2 KV)",
        "quant": "Q4_K_M",
        "path": MODEL_MOTIF_Q4,
        "run_autofit": False,
        "run_qr_eval": False,  # reuse verified cairn-motif-rust/runs/local_rtx3050m/qr_eval_q4_k_m.json
        "precomputed_qr": MOTIF_LOCAL_DIR / "qr_eval_q4_k_m.json",
        "fp16_ref": {"me_pass_pct": 86.67, "me_comp_pct": 100.0, "sys_pass_pct": 9.52, "sys_comp_pct": 57.14},
    },
    {
        "slug": "motif_rust_3b_q6_k",
        "label": "Motif-Rust-3B v1 (Q6_K)",
        "family": "Motif-Rust-3B v1",
        "arch": "Dense GQA (2 KV)",
        "quant": "Q6_K",
        "path": MODEL_MOTIF_Q6,
        "run_autofit": False,
        "run_qr_eval": False,  # reuse verified cairn-motif-rust/runs/local_rtx3050m/qr_eval_q6_k.json
        "precomputed_qr": MOTIF_LOCAL_DIR / "qr_eval_q6_k.json",
        "fp16_ref": {"me_pass_pct": 86.67, "me_comp_pct": 100.0, "sys_pass_pct": 9.52, "sys_comp_pct": 57.14},
    },
    {
        "slug": "minicpm5_2b_q8_0",
        "label": "MiniCPM5-2B (Q8_0)",
        "family": "MiniCPM5-2B",
        "arch": "Dense GQA (2 KV)",
        "quant": "Q8_0",
        "path": MODEL_DIR_DL / "MiniCPM5-2B-Q8_0.gguf",
        "run_autofit": False,
        "run_qr_eval": True,
        "fp16_ref": {"me_pass_pct": 63.33, "me_comp_pct": 66.67, "sys_pass_pct": 9.52, "sys_comp_pct": 19.05},
    },
    {
        "slug": "qwen35_4b_q4_k_m",
        "label": "Qwen3.5-4B (Q4_K_M)",
        "family": "Qwen3.5-4B",
        "arch": "Hybrid DeltaNet+GQA",
        "quant": "Q4_K_M",
        "path": MODEL_QWEN35_4B_Q4,
        "run_autofit": False,
        "run_qr_eval": True,
        "fp16_ref": {"me_pass_pct": 63.33, "me_comp_pct": 83.33, "sys_pass_pct": 14.29, "sys_comp_pct": 23.81},
    },
    {
        "slug": "gemma4_e2b_it_q4_k_m",
        "label": "Gemma-4-E2B-it (Q4_K_M)",
        "family": "Gemma-4-E2B-it",
        "arch": "Multimodal PLE Edge",
        "quant": "Q4_K_M",
        "path": MODEL_DIR_DL / "gemma-4-E2B-it-Q4_K_M.gguf",
        "run_autofit": True,
        "run_qr_eval": True,
        "fp16_ref": None,
    },
    {
        "slug": "qwen35_4b_q6_k",
        "label": "Qwen3.5-4B (Q6_K)",
        "family": "Qwen3.5-4B",
        "arch": "Hybrid DeltaNet+GQA",
        "quant": "Q6_K",
        "path": MODEL_DIR_DL / "Qwen3.5-4B-Q6_K.gguf",
        "run_autofit": True,
        "run_qr_eval": "conditional",  # only MultiPL-E [0..29] if decode_tps >= 12.0
        "fp16_ref": {"me_pass_pct": 63.33, "me_comp_pct": 83.33, "sys_pass_pct": 14.29, "sys_comp_pct": 23.81},
    },
]

# Detect dGPU LUID once at startup using Windows performance counters so every poll is fast & clean.
_DGPU_INSTANCE: str | None = None


def _detect_dgpu_instance() -> str | None:
    if os.name != "nt":
        return None
    ps_cmd = (
        "$ded = (Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples | "
        "Sort-Object CookedValue -Descending | Select-Object -First 1; "
        "if ($ded) { $ded.InstanceName }"
    )
    try:
        proc = subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], capture_output=True, text=True, timeout=8)
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return None


def query_dgpu_memory_mib() -> dict[str, float]:
    """Query Dedicated VRAM (nvidia-smi) and dGPU-LUID-isolated Windows WDDM Shared GPU Memory."""
    global _DGPU_INSTANCE
    dedicated = 0.0
    shared = 0.0
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            dedicated = float(proc.stdout.strip().splitlines()[0].strip())
    except Exception:
        pass

    if os.name == "nt":
        if _DGPU_INSTANCE is None:
            _DGPU_INSTANCE = _detect_dgpu_instance()
        if _DGPU_INSTANCE:
            ps_cmd = (
                f"$s = (Get-Counter \"\\GPU Adapter Memory({_DGPU_INSTANCE})\\Shared Usage\" "
                "-ErrorAction SilentlyContinue).CounterSamples | Select-Object -First 1 -ExpandProperty CookedValue; "
                "if ($null -ne $s) { [math]::Round($s / 1MB, 1) } else { 0 }"
            )
            try:
                proc = subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], capture_output=True, text=True, timeout=6)
                if proc.returncode == 0 and proc.stdout.strip():
                    shared = float(proc.stdout.strip().replace(",", "."))
            except Exception:
                pass
    return {"dedicated_mib": round(dedicated, 1), "shared_mib": round(shared, 1)}


class PeakGpuMemoryMonitor:
    def __init__(self, interval_sec: float = 0.5) -> None:
        self._interval = interval_sec
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.baseline = {"dedicated_mib": 0.0, "shared_mib": 0.0}
        self.peak_dedicated_mib = 0.0
        self.peak_shared_mib = 0.0
        self.samples = 0

    def start(self) -> None:
        self.baseline = query_dgpu_memory_mib()
        if os.name == "nt":
            for _ in range(3):
                if self.baseline["shared_mib"] > 0.0:
                    break
                time.sleep(0.5)
                self.baseline = query_dgpu_memory_mib()
        self.peak_dedicated_mib = self.baseline["dedicated_mib"]
        self.peak_shared_mib = self.baseline["shared_mib"]
        self.samples = 1
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            snap = query_dgpu_memory_mib()
            self.peak_dedicated_mib = max(self.peak_dedicated_mib, snap["dedicated_mib"])
            self.peak_shared_mib = max(self.peak_shared_mib, snap["shared_mib"])
            self.samples += 1
            self._stop.wait(self._interval)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        snap = query_dgpu_memory_mib()
        self.peak_dedicated_mib = max(self.peak_dedicated_mib, snap["dedicated_mib"])
        self.peak_shared_mib = max(self.peak_shared_mib, snap["shared_mib"])
        ded_delta = round(self.peak_dedicated_mib - self.baseline["dedicated_mib"], 1)
        shr_delta = round(self.peak_shared_mib - self.baseline["shared_mib"], 1)
        return {
            "baseline_dedicated_mib": self.baseline["dedicated_mib"],
            "peak_dedicated_mib": round(self.peak_dedicated_mib, 1),
            "dedicated_delta_mib": ded_delta,
            "baseline_shared_mib": self.baseline["shared_mib"],
            "peak_shared_mib": round(self.peak_shared_mib, 1),
            "shared_delta_mib": shr_delta,
            "true_full_gpu": shr_delta < 128.0,
            "samples": self.samples,
        }


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_server_ready(port: int, proc: subprocess.Popen[str], timeout_sec: float = 120.0) -> bool:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.perf_counter() + timeout_sec
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=2.5) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("status") == "ok":
                        return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def build_server_cmd(
    llama_server: Path,
    gguf_path: Path,
    *,
    port: int,
    context: int,
    kv_type: str,
    autofit: bool,
) -> list[str]:
    cmd = [
        str(llama_server),
        "-m",
        str(gguf_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        str(context),
        "-np",
        "1",
        "-fa",
        "on",
        "-b",
        "128",
        "-ub",
        "64",
        "--jinja",
        "--reasoning",
        "off",
    ]
    if autofit:
        cmd.extend(["-fit", "on"])
    else:
        cmd.extend(["-ngl", "99", "-fit", "off"])
    if kv_type != "f16":
        cmd.extend(["-ctk", kv_type, "-ctv", kv_type])
    return cmd


def chat_completion(
    port: int,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    temperature: float = 0.0,
    seed: int = 2027,
    timeout_sec: float = 240.0,
) -> dict[str, Any]:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": "local-gguf",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1.0,
        "seed": seed,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0
    choice = (body.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = str(msg.get("content") or "")
    reasoning_content = str(msg.get("reasoning_content") or "")
    timings = body.get("timings") or {}
    usage = body.get("usage") or {}
    pred_n = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
    prompt_n = int(timings.get("prompt_n") or usage.get("prompt_tokens") or 0)
    pred_tps = timings.get("predicted_per_second")
    prompt_tps = timings.get("prompt_per_second")
    if pred_tps is None and pred_n > 0 and elapsed > 0:
        pred_tps = pred_n / elapsed
    return {
        "content": content,
        "reasoning_chars": len(reasoning_content),
        "prompt_tokens": prompt_n,
        "generated_tokens": pred_n,
        "prompt_tps": round(float(prompt_tps), 2) if prompt_tps is not None else 0.0,
        "decode_tps": round(float(pred_tps), 2) if pred_tps is not None else 0.0,
        "elapsed_sec": round(elapsed, 2),
    }


def stop_server(proc: subprocess.Popen[str]) -> str:
    stderr_tail = ""
    try:
        proc.terminate()
        _, err = proc.communicate(timeout=10)
        stderr_tail = (err or "")[-800:]
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            _, err = proc.communicate(timeout=5)
            stderr_tail = (err or "")[-800:]
        except Exception:
            pass
    except Exception:
        pass
    time.sleep(2.5)
    return stderr_tail


def run_hw_probe(llama_server: Path, spec: dict[str, Any], profile: dict[str, Any], n_predict: int) -> dict[str, Any]:
    gguf_path: Path = spec["path"]
    port = find_free_port()
    cmd = build_server_cmd(
        llama_server,
        gguf_path,
        port=port,
        context=profile["context"],
        kv_type=profile["kv_type"],
        autofit=profile["autofit"],
    )
    mon = PeakGpuMemoryMonitor(interval_sec=0.5)
    mon.start()
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    rec: dict[str, Any] = {
        "slug": spec["slug"],
        "label": spec["label"],
        "family": spec["family"],
        "arch": spec["arch"],
        "quant": spec["quant"],
        "gguf_file": gguf_path.name,
        "gguf_gib": round(gguf_path.stat().st_size / (1024**3), 3),
        "gguf_mib": round(gguf_path.stat().st_size / (1024**2), 1),
        "profile_id": profile["id"],
        "context": profile["context"],
        "kv_type": profile["kv_type"],
        "autofit": profile["autofit"],
        "status": "unknown",
    }
    stderr_tail = ""
    try:
        if not wait_server_ready(port, proc, timeout_sec=120.0):
            rec["status"] = "server_failed_to_start"
            rec["returncode"] = proc.poll()
        else:
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": HARDWARE_PROMPT},
            ]
            out = chat_completion(port, msgs, max_tokens=n_predict, temperature=0.0, seed=2027, timeout_sec=240.0)
            rec.update(
                {
                    "status": "ok",
                    "prompt_tokens": out["prompt_tokens"],
                    "generated_tokens": out["generated_tokens"],
                    "prompt_tps": out["prompt_tps"],
                    "decode_tps": out["decode_tps"],
                    "elapsed_sec": out["elapsed_sec"],
                    "content_chars": len(out["content"]),
                    "reasoning_chars": out["reasoning_chars"],
                    "sample_head": out["content"][:160].replace("\n", "\\n"),
                }
            )
    except Exception as exc:
        rec["status"] = f"error:{type(exc).__name__}:{exc}"
    finally:
        stderr_tail = stop_server(proc)
        mem = mon.stop()
        rec.update(mem)
        rec["true_full_gpu"] = bool(mem["true_full_gpu"] and rec["status"] == "ok" and not profile["autofit"])
        rec["no_wddm_spill"] = bool(mem["shared_delta_mib"] < 128.0 and rec["status"] == "ok")
        if rec["status"] != "ok" and stderr_tail:
            rec["stderr_tail"] = stderr_tail
    return rec


def compute_qr(pass_q_pct: float, pass_fp16_pct: float | None) -> dict[str, float] | None:
    if pass_fp16_pct is None or pass_fp16_pct <= 0.0:
        return None
    return {
        "pass_fp16_pct": round(pass_fp16_pct, 2),
        "pass_quant_pct": round(pass_q_pct, 2),
        "qr_pct": round(100.0 * pass_q_pct / pass_fp16_pct, 2),
        "delta_pp": round(pass_q_pct - pass_fp16_pct, 2),
    }


def run_qr_eval(
    llama_server: Path,
    spec: dict[str, Any],
    *,
    profile: dict[str, Any],
    include_systems: bool,
    me_limit: int,
    max_tokens: int,
    out_dir: Path,
) -> dict[str, Any]:
    from motif_rust.datasets import MultiPLERustTask, load_multiple_e_humaneval_rs
    from motif_rust.tasks import select_systems_tasks
    from motif_rust.verifier import stitch_multiple_e_rust, stitch_standalone_rust, verify_rust_source

    tasks: list[tuple[str, Any]] = []
    for t in load_multiple_e_humaneval_rs(limit=me_limit):
        tasks.append(("multiple_e_humaneval_rs", t))
    if include_systems:
        for t in select_systems_tasks(limit=None):
            tasks.append(("cairn_systems", t))

    gguf_path: Path = spec["path"]
    port = find_free_port()
    cmd = build_server_cmd(
        llama_server,
        gguf_path,
        port=port,
        context=profile["context"],
        kv_type=profile["kv_type"],
        autofit=profile["autofit"],
    )
    mon = PeakGpuMemoryMonitor(interval_sec=0.75)
    mon.start()
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)

    trace_path = out_dir / f"trace_{spec['slug']}.jsonl"
    traces: list[dict[str, Any]] = []
    t_eval = time.perf_counter()
    try:
        if not wait_server_ready(port, proc, timeout_sec=120.0):
            raise RuntimeError(f"llama-server failed to start for {spec['slug']}")
        for idx, (sname, task) in enumerate(tasks, 1):
            user_msg = (
                task.format_instruct_prompt() if isinstance(task, MultiPLERustTask) else task.format_user_prompt()
            )
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ]
            out = chat_completion(port, msgs, max_tokens=max_tokens, temperature=0.0, seed=2027, timeout_sec=240.0)
            raw = out["content"]
            if isinstance(task, MultiPLERustTask):
                full_src, ext = stitch_multiple_e_rust(task.prompt, raw, task.tests)
            else:
                full_src, ext = stitch_standalone_rust(raw, task.test_harness)
            ver = verify_rust_source(
                task_id=task.task_id,
                full_source=full_src,
                extracted_code=ext,
                use_clippy=not isinstance(task, MultiPLERustTask),
                total_tokens=out["generated_tokens"],
            )
            snap = query_dgpu_memory_mib()
            traces.append(
                {
                    "schema": "cairn.trace.v1",
                    "experiment_id": f"laptop-wall-4gb-{spec['slug']}",
                    "model": spec["family"],
                    "quantization": spec["quant"],
                    "profile_id": profile["id"],
                    "backend": "llama.cpp-server-b13559",
                    "device": "NVIDIA GeForce RTX 3050 Laptop GPU (4 GB, Windows 10)",
                    "seed": 2027,
                    "task_id": f"{sname}/{task.task_id}",
                    "metrics": {
                        "compiled": ver.compiled,
                        "passed": ver.passed_tests,
                        "clippy_clean": ver.clippy_clean,
                        "failure_mode": ver.failure_mode,
                        "generated_tokens": out["generated_tokens"],
                        "decode_tps": out["decode_tps"],
                        "reasoning_chars": out["reasoning_chars"],
                        "dedicated_vram_mib": snap["dedicated_mib"],
                        "shared_gpu_mib": snap["shared_mib"],
                    },
                }
            )
            if idx == 1 or idx % 10 == 0 or idx == len(tasks):
                print(
                    f"  [{spec['slug']} {idx:02d}/{len(tasks):02d}] {task.task_id:26s} | {ver.failure_mode:16s} "
                    f"| tok={out['generated_tokens']:4d} | {out['decode_tps']:5.1f}/s | VRAM={snap['dedicated_mib']:.0f}",
                    flush=True,
                )
    finally:
        stop_server(proc)
        mem = mon.stop()

    with trace_path.open("w", encoding="utf-8") as fh:
        for r in traces:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    suites: dict[str, Any] = {}
    fp16 = spec.get("fp16_ref") or {}
    for sname in sorted({r["task_id"].split("/", 1)[0] for r in traces}):
        sub = [r for r in traces if r["task_id"].startswith(f"{sname}/")]
        n = max(len(sub), 1)
        comp_pct = round(100.0 * sum(bool(r["metrics"]["compiled"]) for r in sub) / n, 2)
        pass_pct = round(100.0 * sum(bool(r["metrics"]["passed"]) for r in sub) / n, 2)
        clip_pct = round(100.0 * sum(bool(r["metrics"]["clippy_clean"]) for r in sub) / n, 2)
        mean_toks = round(sum(int(r["metrics"]["generated_tokens"]) for r in sub) / n, 1)
        mean_tps = round(sum(float(r["metrics"]["decode_tps"]) for r in sub) / n, 2)
        srec: dict[str, Any] = {
            "n": len(sub),
            "compile_at_1_pct": comp_pct,
            "pass_at_1_pct": pass_pct,
            "clippy_clean_pct": clip_pct,
            "mean_tokens": mean_toks,
            "mean_decode_tps": mean_tps,
        }
        if sname == "multiple_e_humaneval_rs" and fp16:
            srec["quantization_retention"] = compute_qr(pass_pct, fp16.get("me_pass_pct"))
        elif sname == "cairn_systems" and fp16:
            srec["compile_retention"] = compute_qr(comp_pct, fp16.get("sys_comp_pct"))
        suites[sname] = srec

    res = {
        "slug": spec["slug"],
        "label": spec["label"],
        "family": spec["family"],
        "arch": spec["arch"],
        "quant": spec["quant"],
        "gguf_file": gguf_path.name,
        "gguf_gib": round(gguf_path.stat().st_size / (1024**3), 3),
        "profile_id": profile["id"],
        "context": profile["context"],
        "kv_type": profile["kv_type"],
        "autofit": profile["autofit"],
        "elapsed_sec": round(time.perf_counter() - t_eval, 1),
        "memory": mem,
        "fp16_ref": spec.get("fp16_ref"),
        "suites": suites,
        "trace_file": str(trace_path),
        "status": "ok",
    }
    (out_dir / f"qr_eval_{spec['slug']}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> int:
    global _DGPU_INSTANCE
    p = argparse.ArgumentParser()
    p.add_argument("--llama-server", default=str(LLAMA_SERVER_DEFAULT))
    p.add_argument("--out-dir", default=r"c:\WorkSpace\LLM\cairn-org\cairn-slate\benchmarks\laptop_wall_4gb\results")
    p.add_argument("--phase", choices=["all", "matrix", "qr"], default="all")
    p.add_argument("--n-predict", type=int, default=192)
    p.add_argument("--me-limit", type=int, default=30)
    p.add_argument("--eval-max-tokens", type=int, default=1024)
    p.add_argument("--only-slugs", nargs="*", default=None)
    args = p.parse_args()

    llama_server = Path(args.llama_server)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _DGPU_INSTANCE = _detect_dgpu_instance()
    print(f"[init] dGPU WDDM instance: {_DGPU_INSTANCE} | baseline={query_dgpu_memory_mib()}", flush=True)

    selected = [s for s in COHORT if not args.only_slugs or s["slug"] in args.only_slugs]
    for s in selected:
        if not s["path"].exists():
            raise FileNotFoundError(f"Missing GGUF for {s['slug']}: {s['path']}")

    hw_path = out_dir / "hardware_matrix.json"
    hw_rows: list[dict[str, Any]] = json.loads(hw_path.read_text(encoding="utf-8")) if hw_path.exists() else []
    done_hw = {(r["slug"], r["profile_id"]): r for r in hw_rows if r.get("status") == "ok"}

    base_profiles = [
        {"id": "4k_f16", "context": 4096, "kv_type": "f16", "autofit": False},
        {"id": "4k_q8", "context": 4096, "kv_type": "q8_0", "autofit": False},
        {"id": "8k_q8", "context": 8192, "kv_type": "q8_0", "autofit": False},
        {"id": "16k_q8", "context": 16384, "kv_type": "q8_0", "autofit": False},
    ]
    autofit_profile = {"id": "8k_q8_autofit", "context": 8192, "kv_type": "q8_0", "autofit": True}

    if args.phase in {"all", "matrix"}:
        print("=== PHASE A: 9-Point 4 GB VRAM & WDDM Spillover Matrix ===", flush=True)
        for spec in selected:
            profiles = list(base_profiles)
            if spec["run_autofit"]:
                profiles.append(autofit_profile)
            for prof in profiles:
                key = (spec["slug"], prof["id"])
                if key in done_hw:
                    print(f"[skip hw] {spec['slug']} / {prof['id']}", flush=True)
                    continue
                print(f"[hw] {spec['label']} | {prof['id']} ({spec['path'].stat().st_size/(1024**3):.3f} GiB)...", flush=True)
                rec = run_hw_probe(llama_server, spec, prof, n_predict=args.n_predict)
                hw_rows = [r for r in hw_rows if (r["slug"], r["profile_id"]) != key]
                hw_rows.append(rec)
                done_hw[key] = rec
                hw_path.write_text(json.dumps(hw_rows, indent=2), encoding="utf-8")
                print(
                    f"  -> {rec['status']} | dec={rec.get('decode_tps')} tok/s | pp={rec.get('prompt_tps')} "
                    f"| peakDed={rec['peak_dedicated_mib']} (+{rec['dedicated_delta_mib']}) "
                    f"| shrD={rec['shared_delta_mib']} MiB | fullGPU={rec['true_full_gpu']} "
                    f"| chars={rec.get('content_chars')} rchars={rec.get('reasoning_chars')}",
                    flush=True,
                )

    qr_results: list[dict[str, Any]] = []
    if args.phase in {"all", "qr"}:
        print("=== PHASE B: Compiler-Verified Quantization Retention (QR_q) ===", flush=True)
        for spec in COHORT:
            if args.only_slugs and spec["slug"] not in args.only_slugs:
                continue
            qr_file = out_dir / f"qr_eval_{spec['slug']}.json"
            if spec.get("precomputed_qr") and Path(spec["precomputed_qr"]).exists():
                pre = json.loads(Path(spec["precomputed_qr"]).read_text(encoding="utf-8"))
                rec = {
                    "slug": spec["slug"],
                    "label": spec["label"],
                    "family": spec["family"],
                    "arch": spec["arch"],
                    "quant": spec["quant"],
                    "gguf_file": pre["gguf_file"],
                    "gguf_gib": round(pre["gguf_size_mib"] / 1024.0, 3),
                    "profile_id": "8k_q8",
                    "context": pre["context"],
                    "kv_type": pre["kv_type"],
                    "autofit": False,
                    "memory": pre["memory"],
                    "fp16_ref": spec.get("fp16_ref"),
                    "suites": pre["suites"],
                    "source": str(spec["precomputed_qr"]),
                    "status": "ok_precomputed",
                }
                qr_file.write_text(json.dumps(rec, indent=2), encoding="utf-8")
                qr_results.append(rec)
                print(f"[reuse] {spec['label']} -> loaded from {spec['precomputed_qr']}", flush=True)
                continue

            if qr_file.exists():
                existing = json.loads(qr_file.read_text(encoding="utf-8"))
                if existing.get("status") in {"ok", "ok_precomputed", "skipped_over_4gb_wall"}:
                    qr_results.append(existing)
                    print(f"[skip qr] {spec['label']} ({existing['status']})", flush=True)
                    continue

            if not spec["run_qr_eval"]:
                continue

            # Pick best runtime profile for wall-crossing models based on Phase A measurements.
            chosen_prof = {"id": "8k_q8", "context": 8192, "kv_type": "q8_0", "autofit": False}
            include_systems = True
            hw_8k = done_hw.get((spec["slug"], "8k_q8"))
            hw_4k = done_hw.get((spec["slug"], "4k_q8"))
            hw_fit = done_hw.get((spec["slug"], "8k_q8_autofit"))

            if spec["run_qr_eval"] == "conditional":
                include_systems = False
                cands = [r for r in (hw_fit, hw_4k, hw_8k) if r and r.get("status") == "ok"]
                best = max(cands, key=lambda r: float(r.get("decode_tps") or 0.0), default=None)
                if best is None or float(best.get("decode_tps") or 0.0) < 12.0:
                    skip_rec = {
                        "slug": spec["slug"],
                        "label": spec["label"],
                        "family": spec["family"],
                        "arch": spec["arch"],
                        "quant": spec["quant"],
                        "gguf_gib": round(spec["path"].stat().st_size / (1024**3), 3),
                        "status": "skipped_over_4gb_wall",
                        "reason": f"Best measured decode < 12 tok/s (best={best.get('profile_id') if best else 'none'}: {best.get('decode_tps') if best else 0} tok/s)",
                    }
                    qr_file.write_text(json.dumps(skip_rec, indent=2), encoding="utf-8")
                    qr_results.append(skip_rec)
                    print(f"[skip wall] {spec['label']}: {skip_rec['reason']}", flush=True)
                    continue
                chosen_prof = {
                    "id": best["profile_id"],
                    "context": best["context"],
                    "kv_type": best["kv_type"],
                    "autofit": best["autofit"],
                }
            elif spec["run_autofit"]:
                # If 8k_q8 -ngl 99 spills and crawls below 10 tok/s, select fastest viable profile honestly.
                if hw_8k and (not hw_8k.get("no_wddm_spill") or float(hw_8k.get("decode_tps") or 0.0) < 10.0):
                    cands = [r for r in (hw_fit, hw_4k, hw_8k) if r and r.get("status") == "ok"]
                    best = max(cands, key=lambda r: float(r.get("decode_tps") or 0.0), default=hw_8k)
                    if best:
                        chosen_prof = {
                            "id": best["profile_id"],
                            "context": best["context"],
                            "kv_type": best["kv_type"],
                            "autofit": best["autofit"],
                        }

            print(
                f"[qr] {spec['label']} | profile={chosen_prof['id']} | systems={include_systems}...",
                flush=True,
            )
            res = run_qr_eval(
                llama_server,
                spec,
                profile=chosen_prof,
                include_systems=include_systems,
                me_limit=args.me_limit,
                max_tokens=args.eval_max_tokens,
                out_dir=out_dir,
            )
            qr_results.append(res)
            me = res["suites"].get("multiple_e_humaneval_rs", {})
            sy = res["suites"].get("cairn_systems", {})
            print(
                f"  -> ME Pass@1={me.get('pass_at_1_pct')}% (Comp {me.get('compile_at_1_pct')}%) "
                f"| Sys Pass@1={sy.get('pass_at_1_pct')}% (Comp {sy.get('compile_at_1_pct')}%) "
                f"| SharedΔ={res['memory']['shared_delta_mib']} MiB | {res['elapsed_sec']}s",
                flush=True,
            )

    summary = {
        "experiment": "CAIRN-TR-2026-07 The 4 GB Laptop Wall",
        "device": "NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB, Windows 10, CUDA 13.5)",
        "runtime": "llama.cpp b13559 (commit 6a72ead81)",
        "dgpu_wddm_instance": _DGPU_INSTANCE,
        "ecosystem_excluded": [
            {
                "model": "google/gemma-4-E4B-it (Q4_K_M)",
                "gguf_gib": 4.635,
                "reason": "File size alone exceeds physical 4.00 GiB VRAM before KV cache or Windows DWM overhead.",
            },
            {
                "model": "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B",
                "gguf_gib": 7.677,
                "reason": "Official HF repo ships BF16-only (7.677 GiB) and requires unmerged llama.cpp PR #32766 (dory arch absent in b13559).",
            },
        ],
        "hardware_matrix": hw_rows,
        "qr_eval": qr_results,
    }
    (out_dir / "laptop_wall_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[done] Saved summary -> {out_dir / 'laptop_wall_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
