#!/usr/bin/env python3
"""NVIDIA-Nemotron-Labs-Dory2.0-4B GGUF (Q4_K_M) benchmark on RTX 3050m 4 GB.

Launches the WSL2 CUDA `sm_86` build of `shan18/llama.cpp@nemotron-academia`
(PR #32766) with `--override-kv "dory2.num_loops=...,dory2.recurrent_kv_cache_mode=..."`
while polling Windows Dedicated VRAM (`nvidia-smi`) + dGPU-LUID-isolated WDDM Shared
GPU Memory via the exact same `PeakGpuMemoryMonitor` used in `CAIRN-TR-2026-07`.

Phases (run sequentially on GPU, strictly 1 llama-server at a time):
  - hardware : K=1..4 `last_loop` + K=4 `per_loop` VRAM / WDDM spillover / speed matrix
  - ru_audit : 6-prompt side-by-side live Russian quality audit at K=2 and K=4
  - rust51   : 51-task blind Rust (MultiPL-E [0..29] + Cairn Systems 21) at K=1 and K=4
  - ui12     : 12-task `cairn-motif-ui` Chrome Playwright eval at K=2 (Raw + +R1)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

RUST_SRC = Path(r"c:\WorkSpace\LLM\cairn-org\cairn-motif-rust\src")
if str(RUST_SRC) not in sys.path:
    sys.path.insert(0, str(RUST_SRC))

MOTIF4B_RUNS = Path(r"c:\WorkSpace\LLM\cairn-org\cairn-motif-4b\runs")
if str(MOTIF4B_RUNS) not in sys.path:
    sys.path.insert(0, str(MOTIF4B_RUNS))

from run_laptop_wall import (  # noqa: E402
    HARDWARE_PROMPT,
    SYSTEM_PROMPT as RUST_SYSTEM_PROMPT,
    PeakGpuMemoryMonitor,
    find_free_port,
    query_dgpu_memory_mib,
)
from ru_live_audit import RU_PROMPTS  # noqa: E402

GGUF_WIN = Path(r"C:\WorkSpace\LLM\models\dory2-4b\NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf")
GGUF_WSL = "/mnt/c/WorkSpace/LLM/models/dory2-4b/NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf"
OUT_ROOT = HERE / "results" / "dory2_4b"
EVAL_UI_PY = Path(r"c:\WorkSpace\LLM\cairn-org\cairn-motif-ui\scripts\eval_ui.py")
PYTHON_EXE = Path(r"C:\WorkSpace\LLM\track_b_posttrain\.venv\Scripts\python.exe")


def kill_wsl_servers() -> None:
    subprocess.run(
        ["wsl", "-d", "Ubuntu", "-u", "root", "--", "bash", "-lc", "pkill -9 -f '/llama-server' || true"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    time.sleep(2.5)


def get_wsl_ip() -> str:
    proc = subprocess.run(
        ["wsl", "-d", "Ubuntu", "-u", "root", "--", "hostname", "-I"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    for tok in (proc.stdout or "").split():
        if tok.count(".") == 3:
            return tok
    return "127.0.0.1"


def start_wsl_dory_server(
    *,
    port: int,
    num_loops: int,
    kv_mode: str,
    reasoning: str,
    context: int = 8192,
    kv_type: str = "q8_0",
    reasoning_budget: int | None = None,
    extra_args: list[str] | None = None,
    log_path: Path | None = None,
) -> tuple[subprocess.Popen[str], str, list[str]]:
    kill_wsl_servers()
    override = f"dory2.num_loops=int:{num_loops},dory2.recurrent_kv_cache_mode=str:{kv_mode}"
    inner_args = [
        "/root/llama.cpp-dory/build-cuda/bin/llama-server",
        "-m",
        GGUF_WSL,
        "--alias",
        f"dory2-k{num_loops}-{kv_mode}",
        "--host",
        "0.0.0.0",
        "--port",
        str(port),
        "-ngl",
        "999",
        "-fit",
        "off",
        "-c",
        str(context),
        "-np",
        "1",
        "-b",
        "128",
        "-ub",
        "64",
        "-fa",
        "on",
        "-ctk",
        kv_type,
        "-ctv",
        kv_type,
        "--no-context-shift",
        "--jinja",
        "--reasoning",
        reasoning,
        "--override-kv",
        override,
    ]
    if reasoning_budget is not None:
        inner_args.extend(["--reasoning-budget", str(reasoning_budget)])
    if extra_args:
        inner_args.extend(extra_args)

    shell_cmd = "export LD_LIBRARY_PATH=/root/llama.cpp-dory/build-cuda/bin; exec " + " ".join(
        f"'{a}'" if any(ch in a for ch in " ,=:") else a for a in inner_args
    )
    log_file = open(log_path, "w", encoding="utf-8") if log_path else subprocess.DEVNULL
    proc = subprocess.Popen(
        ["wsl", "-d", "Ubuntu", "-u", "root", "--", "bash", "-lc", shell_cmd],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL if log_path is None else log_file,
        stderr=subprocess.STDOUT if log_path is not None else subprocess.PIPE,
        text=True,
        close_fds=True,
    )
    deadline = time.perf_counter() + 180.0
    candidates = [f"http://127.0.0.1:{port}"]
    wsl_ip = get_wsl_ip()
    if wsl_ip != "127.0.0.1":
        candidates.append(f"http://{wsl_ip}:{port}")

    chosen_base = ""
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            break
        for base in candidates:
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=2.0) as resp:
                    if resp.status == 200 and json.loads(resp.read().decode("utf-8")).get("status") == "ok":
                        chosen_base = base
                        break
            except Exception:
                pass
        if chosen_base:
            break
        time.sleep(0.5)

    if not chosen_base:
        rc = proc.poll()
        kill_wsl_servers()
        if log_path and hasattr(log_file, "close"):
            log_file.close()
        tail = ""
        if log_path and log_path.exists():
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
        raise RuntimeError(f"Dory2 llama-server failed to start (rc={rc}): {tail}")
    return proc, chosen_base, inner_args


def stop_wsl_server(proc: subprocess.Popen[str]) -> None:
    try:
        proc.terminate()
        proc.communicate(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    kill_wsl_servers()


def chat_call(
    base_url: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int = 2027,
    enable_thinking: bool = True,
    timeout_sec: float = 300.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": "dory",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local-no-key"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0
    msg = ((body.get("choices") or [{}])[0]).get("message") or {}
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or "")
    timings = body.get("timings") or {}
    usage = body.get("usage") or {}
    pred_n = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
    prompt_n = int(timings.get("prompt_n") or usage.get("prompt_tokens") or 0)
    pred_tps = float(timings.get("predicted_per_second") or (pred_n / elapsed if elapsed > 0 else 0.0))
    prompt_tps = float(timings.get("prompt_per_second") or 0.0)
    return {
        "content": content,
        "reasoning": reasoning,
        "reasoning_chars": len(reasoning),
        "content_chars": len(content),
        "prompt_tokens": prompt_n,
        "generated_tokens": pred_n,
        "prompt_tps": round(prompt_tps, 2),
        "decode_tps": round(pred_tps, 2),
        "elapsed_sec": round(elapsed, 2),
    }


def phase_hardware(out_dir: Path) -> None:
    profiles = [
        {"id": "k1_last_loop_8k_q8", "k": 1, "kv_mode": "last_loop"},
        {"id": "k2_last_loop_8k_q8", "k": 2, "kv_mode": "last_loop"},
        {"id": "k3_last_loop_8k_q8", "k": 3, "kv_mode": "last_loop"},
        {"id": "k4_last_loop_8k_q8", "k": 4, "kv_mode": "last_loop"},
        {"id": "k4_per_loop_8k_q8", "k": 4, "kv_mode": "per_loop"},
    ]
    rows: list[dict[str, Any]] = []
    gguf_gib = round(GGUF_WIN.stat().st_size / (1024**3), 3)
    for prof in profiles:
        port = find_free_port()
        log_path = out_dir / f"srv_{prof['id']}.log"
        mon = PeakGpuMemoryMonitor(interval_sec=0.5)
        mon.start()
        proc = None
        rec: dict[str, Any] = {
            "profile_id": prof["id"],
            "num_loops": prof["k"],
            "kv_mode": prof["kv_mode"],
            "context": 8192,
            "kv_type": "q8_0",
            "gguf_gib": gguf_gib,
            "status": "unknown",
        }
        try:
            proc, base_url, _ = start_wsl_dory_server(
                port=port,
                num_loops=prof["k"],
                kv_mode=prof["kv_mode"],
                reasoning="off",
                context=8192,
                kv_type="q8_0",
                log_path=log_path,
            )
            msgs = [
                {"role": "system", "content": RUST_SYSTEM_PROMPT},
                {"role": "user", "content": HARDWARE_PROMPT},
            ]
            out = chat_call(base_url, msgs, max_tokens=512, temperature=0.0, enable_thinking=False, timeout_sec=240.0)
            rec.update(
                {
                    "status": "ok",
                    "prompt_tokens": out["prompt_tokens"],
                    "generated_tokens": out["generated_tokens"],
                    "prompt_tps": out["prompt_tps"],
                    "decode_tps": out["decode_tps"],
                    "elapsed_sec": out["elapsed_sec"],
                    "content_chars": out["content_chars"],
                    "reasoning_chars": out["reasoning_chars"],
                    "sample_head": out["content"][:140].replace("\n", "\\n"),
                }
            )
        except Exception as exc:
            rec["status"] = f"error:{type(exc).__name__}:{exc}"
        finally:
            if proc is not None:
                stop_wsl_server(proc)
            else:
                kill_wsl_servers()
            mem = mon.stop()
            rec.update(mem)
            rec["true_full_gpu"] = bool(mem["shared_delta_mib"] < 150.0 and rec["status"] == "ok")
            rows.append(rec)
            print(
                f"[hw] {prof['id']:20s} | {rec['status']:8s} | "
                f"ded={rec['peak_dedicated_mib']:6.1f} (+{rec['dedicated_delta_mib']:6.1f}) | "
                f"shr_d={rec['shared_delta_mib']:5.1f} | full_gpu={rec['true_full_gpu']} | "
                f"prefill={rec.get('prompt_tps',0):6.1f} decode={rec.get('decode_tps',0):5.1f} tok/s",
                flush=True,
            )
    (out_dir / "hardware_matrix.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"[saved] {out_dir / 'hardware_matrix.json'}", flush=True)


def run_ru_audit_for_k(out_dir: Path, num_loops: int) -> tuple[list[dict[str, Any]], str]:
    port = find_free_port()
    log_path = out_dir / f"srv_ru_k{num_loops}.log"
    used_budget = 1024
    proc = None
    try:
        try:
            proc, base_url, inner_args = start_wsl_dory_server(
                port=port,
                num_loops=num_loops,
                kv_mode="last_loop",
                reasoning="on",
                context=8192,
                kv_type="q8_0",
                reasoning_budget=used_budget,
                log_path=log_path,
            )
            flags_note = "--reasoning on --reasoning-budget 1024"
        except RuntimeError:
            used_budget = None
            proc, base_url, inner_args = start_wsl_dory_server(
                port=port,
                num_loops=num_loops,
                kv_mode="last_loop",
                reasoning="on",
                context=8192,
                kv_type="q8_0",
                reasoning_budget=None,
                log_path=log_path,
            )
            flags_note = "--reasoning on (no --reasoning-budget flag)"
        print(f"[ru] Dory2 K={num_loops} started ({flags_note}) at {base_url}", flush=True)
        results: list[dict[str, Any]] = []
        for item in RU_PROMPTS:
            msgs: list[dict[str, str]] = []
            last_content = ""
            last_reasoning = ""
            tot_toks = 0
            tps_list: list[float] = []
            for turn in item["turns"]:
                msgs.append({"role": "user", "content": turn})
                out = chat_call(
                    base_url,
                    msgs,
                    max_tokens=1536,
                    temperature=0.2,
                    top_p=0.95,
                    seed=2027,
                    enable_thinking=True,
                    timeout_sec=360.0,
                )
                last_content = out["content"]
                last_reasoning = out["reasoning"]
                tot_toks += out["generated_tokens"]
                if out["decode_tps"] > 0:
                    tps_list.append(out["decode_tps"])
                msgs.append({"role": "assistant", "content": last_content})
            res = {
                "id": item["id"],
                "title": item["title"],
                "tokens": tot_toks,
                "tps": round(sum(tps_list) / len(tps_list), 1) if tps_list else 0.0,
                "reasoning_chars": len(last_reasoning),
                "content": last_content,
            }
            print(
                f"  [K={num_loops} {item['id']:18s}] toks={res['tokens']:4d} {res['tps']:5.1f} tok/s "
                f"think={res['reasoning_chars']}c content={len(last_content)}c",
                flush=True,
            )
            results.append(res)
        return results, flags_note
    finally:
        if proc is not None:
            stop_wsl_server(proc)
        else:
            kill_wsl_servers()


def phase_ru_audit(out_dir: Path) -> None:
    k2_res, k2_flags = run_ru_audit_for_k(out_dir, 2)
    k4_res, k4_flags = run_ru_audit_for_k(out_dir, 4)
    lines = [
        "# Side-by-Side Live Russian Quality Audit — `Dory2.0-4B Q4_K_M` (`RTX 3050m 4 GB`, WSL2 CUDA)",
        "",
        f"- `K=2` (`last_loop`, `8K Q8_0 KV`): `{k2_flags}`, `max_tokens=1536`, `temperature=0.2`",
        f"- `K=4` (`last_loop`, `8K Q8_0 KV`): `{k4_flags}`, `max_tokens=1536`, `temperature=0.2`",
        "",
    ]
    for prompt, r2, r4 in zip(RU_PROMPTS, k2_res, k4_res):
        lines.extend(
            [
                f"## {prompt['title']} (`{prompt['id']}`)",
                "",
                f"**Prompt:** {prompt['turns'][-1]}",
                "",
                f"### `Dory2.0-4B K=2` (`{r2['tokens']} tok`, `{r2['tps']} tok/s`, think `{r2['reasoning_chars']}c`)",
                "",
                r2["content"].strip() or "*(empty content — exhausted token budget inside thinking)*",
                "",
                f"### `Dory2.0-4B K=4` (`{r4['tokens']} tok`, `{r4['tps']} tok/s`, think `{r4['reasoning_chars']}c`)",
                "",
                r4["content"].strip() or "*(empty content — exhausted token budget inside thinking)*",
                "",
                "---",
                "",
            ]
        )
    md_path = out_dir / "dory2_ru_audit.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "dory2_ru_audit.json").write_text(
        json.dumps({"k2_flags": k2_flags, "k4_flags": k4_flags, "k2": k2_res, "k4": k4_res}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[saved] {md_path}", flush=True)


def run_rust51_for_k(out_dir: Path, num_loops: int, me_limit: int = 30, max_tokens: int = 1024) -> dict[str, Any]:
    from motif_rust.datasets import MultiPLERustTask, load_multiple_e_humaneval_rs
    from motif_rust.tasks import select_systems_tasks
    from motif_rust.verifier import stitch_multiple_e_rust, stitch_standalone_rust, verify_rust_source

    tasks: list[tuple[str, Any]] = [("multiple_e_humaneval_rs", t) for t in load_multiple_e_humaneval_rs(limit=me_limit)]
    tasks.extend(("cairn_systems", t) for t in select_systems_tasks(limit=None))

    port = find_free_port()
    log_path = out_dir / f"srv_rust51_k{num_loops}.log"
    mon = PeakGpuMemoryMonitor(interval_sec=0.75)
    mon.start()
    proc = None
    trace_path = out_dir / f"rust51_k{num_loops}_traces.jsonl"
    stats: dict[str, dict[str, Any]] = {
        "multiple_e_humaneval_rs": {"n": 0, "comp": 0, "pass": 0, "clippy": 0, "bc": 0, "tt": 0, "toks": [], "tps": []},
        "cairn_systems": {"n": 0, "comp": 0, "pass": 0, "clippy": 0, "bc": 0, "tt": 0, "toks": [], "tps": []},
    }
    try:
        proc, base_url, _ = start_wsl_dory_server(
            port=port,
            num_loops=num_loops,
            kv_mode="last_loop",
            reasoning="off",
            context=8192,
            kv_type="q8_0",
            log_path=log_path,
        )
        print(f"[rust51] Dory2 K={num_loops} started at {base_url} (tasks={len(tasks)})", flush=True)
        with open(trace_path, "w", encoding="utf-8") as tf:
            for idx, (suite, task) in enumerate(tasks, start=1):
                if isinstance(task, MultiPLERustTask):
                    user_prompt = task.format_instruct_prompt()
                else:
                    user_prompt = task.format_user_prompt()
                msgs = [
                    {"role": "system", "content": RUST_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ]
                out = chat_call(
                    base_url,
                    msgs,
                    max_tokens=max_tokens,
                    temperature=0.0,
                    seed=2027,
                    enable_thinking=False,
                    timeout_sec=300.0,
                )
                if isinstance(task, MultiPLERustTask):
                    full_src, ext = stitch_multiple_e_rust(task.prompt, out["content"], task.tests)
                else:
                    full_src, ext = stitch_standalone_rust(out["content"], task.test_harness)
                ver = verify_rust_source(
                    task_id=task.task_id,
                    full_source=full_src,
                    extracted_code=ext,
                    use_clippy=not isinstance(task, MultiPLERustTask),
                    total_tokens=out["generated_tokens"],
                )
                s = stats[suite]
                s["n"] += 1
                s["comp"] += int(ver.compiled)
                s["pass"] += int(ver.passed_tests)
                s["clippy"] += int(ver.clippy_clean)
                s["bc"] += int(ver.failure_mode == "borrow_checker_error")
                s["tt"] += int(ver.failure_mode == "type_trait_error")
                s["toks"].append(out["generated_tokens"])
                if out["decode_tps"] > 0:
                    s["tps"].append(out["decode_tps"])
                tf.write(
                    json.dumps(
                        {
                            "schema": "cairn.trace.v1",
                            "experiment_id": f"dory2_4b_q4_k_m_k{num_loops}_rust51",
                            "model": f"Dory2.0-4B-Q4_K_M-K{num_loops}",
                            "quantization": "Q4_K_M",
                            "backend": "llama.cpp-wsl2-pr32766",
                            "device": "NVIDIA GeForce RTX 3050 Laptop GPU (4 GB)",
                            "task_id": f"{suite}/{task.task_id}",
                            "metrics": {
                                "compiled": ver.compiled,
                                "passed": ver.passed_tests,
                                "clippy_clean": ver.clippy_clean,
                                "failure_mode": ver.failure_mode,
                                "generated_tokens": out["generated_tokens"],
                                "reasoning_chars": out["reasoning_chars"],
                                "decode_tps": out["decode_tps"],
                            },
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                tf.flush()
                print(
                    f"  [K={num_loops} {idx:02d}/{len(tasks)}] {task.task_id:32s} | {ver.failure_mode:20s} | "
                    f"toks={out['generated_tokens']:4d} rch={out['reasoning_chars']} {out['decode_tps']:5.1f} tok/s",
                    flush=True,
                )
    finally:
        if proc is not None:
            stop_wsl_server(proc)
        else:
            kill_wsl_servers()
        mem = mon.stop()

    suites_out: dict[str, Any] = {}
    for k, s in stats.items():
        n = max(s["n"], 1)
        suites_out[k] = {
            "n": s["n"],
            "compile_at_1_pct": round(100.0 * s["comp"] / n, 2),
            "pass_at_1_pct": round(100.0 * s["pass"] / n, 2),
            "clippy_clean_pct": round(100.0 * s["clippy"] / n, 2),
            "bc_err_pct": round(100.0 * s["bc"] / n, 2),
            "type_trait_err_pct": round(100.0 * s["tt"] / n, 2),
            "mean_tokens": round(sum(s["toks"]) / n, 1),
            "mean_decode_tps": round(sum(s["tps"]) / max(len(s["tps"]), 1), 2),
        }
    summary = {
        "model": f"Dory2.0-4B-Q4_K_M-K{num_loops}",
        "num_loops": num_loops,
        "kv_mode": "last_loop",
        "quantization": "Q4_K_M",
        "gguf_file": GGUF_WIN.name,
        "gguf_gib": round(GGUF_WIN.stat().st_size / (1024**3), 3),
        "memory": mem,
        "suites": suites_out,
    }
    out_path = out_dir / f"rust51_k{num_loops}.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[saved] {out_path}", flush=True)
    return summary


def phase_rust51(out_dir: Path) -> None:
    run_rust51_for_k(out_dir, 1)
    run_rust51_for_k(out_dir, 4)


def phase_ui12(out_dir: Path, num_loops: int = 2) -> None:
    ui_scripts = str(EVAL_UI_PY.parent)
    ui_src = str(EVAL_UI_PY.parent.parent / "src")
    for p in (ui_scripts, ui_src):
        if p not in sys.path:
            sys.path.insert(0, p)
    import eval_ui  # noqa: E402

    _orig_verify = eval_ui.verify_ui_candidate
    base_mem = query_dgpu_memory_mib()
    mem_state = {
        "peak_ded": float(base_mem["dedicated_mib"]),
        "peak_shr": float(base_mem["shared_mib"]),
        "samples": 1,
    }

    def sample_mem() -> None:
        snap = query_dgpu_memory_mib()
        mem_state["peak_ded"] = max(mem_state["peak_ded"], float(snap["dedicated_mib"]))
        mem_state["peak_shr"] = max(mem_state["peak_shr"], float(snap["shared_mib"]))
        mem_state["samples"] += 1

    def _safe_verify_ui_candidate(**kwargs: Any) -> Any:
        sample_mem()
        try:
            kwargs["timeout_ms"] = max(int(kwargs.get("timeout_ms") or 0), 30000)
            res = _orig_verify(**kwargs)
            sample_mem()
            return res
        except (subprocess.TimeoutExpired, RuntimeError) as exc:
            sample_mem()
            print(f"    [warn] verify fallback for {kwargs.get('task_id')}: {type(exc).__name__}: {exc}", flush=True)
            return eval_ui.UiVerificationResult(
                task_id=str(kwargs.get("task_id", "unknown")),
                typecheck_ok=False,
                build_ok=False,
                runtime_clean=False,
                responsive_clean=False,
                wcag_contrast_clean=False,
                a11y_clean=False,
                anti_slop_clean=False,
                behavior_passed=False,
                shaped_reward=0.0,
                failure_mode="verify_timeout",
                runtime_errors=[str(exc)[:400]],
            )

    eval_ui.verify_ui_candidate = _safe_verify_ui_candidate

    port = find_free_port()
    ui_out = out_dir / f"motif_ui_k{num_loops}"
    ui_out.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"srv_ui_k{num_loops}.log"
    proc = None
    rc = 0
    rows: list[dict[str, Any]] = []
    try:
        proc, base_url, _ = start_wsl_dory_server(
            port=port,
            num_loops=num_loops,
            kv_mode="last_loop",
            reasoning="off",
            context=8192,
            kv_type="q8_0",
            log_path=log_path,
        )
        sample_mem()
        tasks = eval_ui.select_ui_tasks()
        run_id = f"motif-ui-dory2-k{num_loops}"
        alias = f"Dory2.0-4B-Q4_K_M-K{num_loops}"
        print(f"[ui12] Dory2 K={num_loops} started at {base_url}; running {len(tasks)} tasks in-process...", flush=True)
        summary, rows = eval_ui.evaluate_tasks_for_model(
            model_id=alias,
            model_alias=alias,
            backend="openai",
            tasks=tasks,
            run_id=run_id,
            openai_base_url=f"{base_url}/v1",
            api_key="local-no-key",
            adapter_path=None,
            load_in_4bit=False,
            mode="non_thinking",
            max_new_tokens=4096,
            temperature=0.0,
            top_p=1.0,
            repair_turns=1,
            chrome_path=None,
            timeout_ms=30000,
        )
        sample_mem()
        traces_file = ui_out / "traces.jsonl"
        with traces_file.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary_md = eval_ui._render_summary_markdown([summary], run_id)
        (ui_out / "summary.md").write_text(summary_md, encoding="utf-8")
        (ui_out / "summary.json").write_text(
            json.dumps({"run_id": run_id, "backend": "openai", "summaries": [summary]}, indent=2),
            encoding="utf-8",
        )
        print("\n" + summary_md, flush=True)
    except Exception as exc:
        rc = 1
        print(f"[ui12] ERROR: {type(exc).__name__}: {exc}", flush=True)
        raise
    finally:
        sample_mem()
        if proc is not None:
            stop_wsl_server(proc)
        else:
            kill_wsl_servers()
        ded_delta = round(mem_state["peak_ded"] - float(base_mem["dedicated_mib"]), 1)
        shr_delta = round(mem_state["peak_shr"] - float(base_mem["shared_mib"]), 1)
        mem = {
            "baseline_dedicated_mib": float(base_mem["dedicated_mib"]),
            "peak_dedicated_mib": round(mem_state["peak_ded"], 1),
            "dedicated_delta_mib": ded_delta,
            "baseline_shared_mib": float(base_mem["shared_mib"]),
            "peak_shared_mib": round(mem_state["peak_shr"], 1),
            "shared_delta_mib": shr_delta,
            "true_full_gpu": shr_delta < 150.0,
            "samples": mem_state["samples"],
        }

    raw_vs_r1: dict[str, Any] = {"exit_code": rc, "memory": mem}
    if rows:
        n = max(len(rows), 1)
        keys = [
            "typecheck_ok",
            "build_ok",
            "runtime_clean",
            "responsive_clean",
            "wcag_contrast_clean",
            "a11y_clean",
            "anti_slop_clean",
            "behavior_passed",
            "passed_all",
        ]
        for label, getter in [
            ("raw", lambda r: r.get("verification") or {}),
            ("plus_r1", lambda r: r.get("repair_verification") or (r.get("verification") or {})),
        ]:
            vs = [getter(r) for r in rows]
            raw_vs_r1[label] = {
                "n": len(rows),
                "mean_reward": round(sum(float(v.get("shaped_reward") or 0.0) for v in vs) / n, 4),
                **{k: round(100.0 * sum(bool(v.get(k)) for v in vs) / n, 2) for k in keys},
            }
        raw_vs_r1["mean_tokens"] = round(sum(float(r.get("tokens") or 0) for r in rows) / n, 1)
        raw_vs_r1["mean_tok_per_s"] = round(sum(float(r.get("tok_per_s") or 0) for r in rows) / n, 2)
        raw_vs_r1["mean_reasoning_chars"] = round(sum(float(r.get("reasoning_chars") or 0) for r in rows) / n, 1)

    (ui_out / "raw_vs_r1_with_vram.json").write_text(json.dumps(raw_vs_r1, indent=2), encoding="utf-8")
    print(f"[ui12] done rc={rc} | summary={json.dumps(raw_vs_r1)}", flush=True)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["hardware", "ru_audit", "rust51", "ui12", "all"], required=True)
    p.add_argument("--out-dir", type=Path, default=OUT_ROOT)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    assert GGUF_WIN.exists(), f"Missing GGUF: {GGUF_WIN}"
    if args.phase in ("hardware", "all"):
        phase_hardware(args.out_dir)
    if args.phase in ("ru_audit", "all"):
        phase_ru_audit(args.out_dir)
    if args.phase in ("rust51", "all"):
        phase_rust51(args.out_dir)
    if args.phase in ("ui12", "all"):
        phase_ui12(args.out_dir, num_loops=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
