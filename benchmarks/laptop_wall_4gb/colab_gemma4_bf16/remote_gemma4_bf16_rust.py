#!/usr/bin/env python3
"""Unquantized BF16 Reference Baseline for google/gemma-4-E2B-it on Google Colab T4.

Evaluates the exact 51-task blind Rust suite used in CAIRN-TR-2026-07:
  - nuprl/MultiPL-E humaneval-rs [0..29] (N=30, use_clippy=False)
  - Cairn Rust Systems (N=21, use_clippy=True)

Strictly enforces unquantized `torch.bfloat16` (`load_in_4bit=False`, no float16 fallback)
with a mandatory 1-task BF16 smoke gate verifying finite logits, valid Rust text without
leaked thinking tags, and decode throughput >= 1.2 tok/s before launching all 51 tasks.
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any

os.environ["USE_HUB_KERNELS"] = "NO"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["RUSTUP_HOME"] = "/tmp/rustup"
os.environ["CARGO_HOME"] = "/tmp/cargo"
os.environ["PATH"] = f"/tmp/cargo/bin:{os.environ.get('PATH', '')}"

MODEL_ID = "google/gemma-4-E2B-it"
OUT_DIR = Path("/content/cairn_gemma4_bf16")
OUT_DIR.mkdir(parents=True, exist_ok=True)
STATUS_FILE = OUT_DIR / "job_status.json"
TRACES_FILE = OUT_DIR / "traces.jsonl"
SUMMARY_FILE = OUT_DIR / "summary.json"
WORK_REPO = Path("/tmp/cairn-motif-rust")

SYSTEM_PROMPT = (
    "You are a Rust systems programmer. Write clean, idiomatic, safe Rust 2021 code using only "
    "the standard library (no `unsafe`, no `fn main()`). Output your final code inside a single "
    "```rust code block."
)

THINK_MARKERS = ("<|thought|", "<thought>", "</thought>", "<|channel>thought", "<channel|>")
TURN_END_MARKERS = ("<turn|>", "<end_of_turn>")


def write_status(payload: dict[str, Any]) -> None:
    STATUS_FILE.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def run_cmd(cmd: list[str], cwd: str | None = None) -> None:
    print("[cmd]", " ".join(cmd), flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=dict(os.environ),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


def ensure_rust() -> None:
    if shutil.which("rustc") and shutil.which("clippy-driver"):
        print("[rust] Toolchain already present.", flush=True)
    else:
        print("[rust] Installing minimal rustc + clippy via rustup...", flush=True)
        run_cmd(
            [
                "bash",
                "-lc",
                "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | "
                "sh -s -- -y --profile minimal --component clippy --no-modify-path",
            ]
        )
    run_cmd(["rustc", "--version"])
    run_cmd(["clippy-driver", "--version"])


def ensure_python_deps() -> None:
    need_upgrade_tf = False
    try:
        from transformers import Gemma4Config  # noqa: F401
        print("[pip] Gemma4Config already available.", flush=True)
    except Exception:
        need_upgrade_tf = True

    pkgs: list[str] = []
    if need_upgrade_tf:
        pkgs.append("transformers>=5.0.0")
    for mod, pkg in (
        ("accelerate", "accelerate"),
        ("datasets", "datasets"),
        ("huggingface_hub", "huggingface_hub"),
        ("sentencepiece", "sentencepiece"),
        ("google.protobuf", "protobuf"),
        ("safetensors", "safetensors"),
    ):
        try:
            __import__(mod)
        except Exception:
            pkgs.append(pkg)

    if pkgs:
        print(f"[pip] Installing/upgrading: {pkgs}", flush=True)
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs])

    # Re-check Gemma4Config; fall back to git main if PyPI version still lacks it.
    try:
        from transformers import Gemma4Config  # noqa: F401
    except Exception:
        print("[pip] Gemma4Config missing after PyPI install; installing transformers from git main...", flush=True)
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "-U", "git+https://github.com/huggingface/transformers.git"])


def ensure_repo() -> None:
    if WORK_REPO.exists():
        shutil.rmtree(WORK_REPO)
    run_cmd(["git", "clone", "--depth", "1", "https://github.com/Cairn-Artificial-intelligence/cairn-motif-rust.git", str(WORK_REPO)])
    src_dir = str(WORK_REPO / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)


def load_tokenizer() -> Any:
    from transformers import AutoProcessor, AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(MODEL_ID)
    except Exception as exc:
        print(f"[tok] AutoTokenizer failed ({exc}); falling back to AutoProcessor.tokenizer", flush=True)
        proc = AutoProcessor.from_pretrained(MODEL_ID)
        tok = getattr(proc, "tokenizer", proc)
    if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token_id", None) is not None:
        tok.pad_token_id = tok.eos_token_id
    return tok


def load_gemma4_bf16(attn_impl: str) -> tuple[Any, str]:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    candidates: list[tuple[str, Any]] = [("AutoModelForCausalLM", AutoModelForCausalLM)]
    for name in ("AutoModelForMultimodalLM", "AutoModelForImageTextToText"):
        cls = getattr(transformers, name, None)
        if cls is not None:
            candidates.append((name, cls))

    last_err: Exception | None = None
    for cls_name, cls in candidates:
        base_kwargs: dict[str, Any] = {
            "device_map": {"": 0},
            "low_cpu_mem_usage": True,
            "attn_implementation": attn_impl,
        }
        for dtype_key in ("dtype", "torch_dtype"):
            kw = dict(base_kwargs)
            kw[dtype_key] = torch.bfloat16
            try:
                print(f"[load] Trying {cls_name} ({dtype_key}=bfloat16, attn={attn_impl})...", flush=True)
                model = cls.from_pretrained(MODEL_ID, **kw)
                if getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False):
                    raise RuntimeError("Model unexpectedly loaded quantized!")
                model.eval()
                return model, cls_name
            except TypeError as exc:
                last_err = exc
                if dtype_key == "dtype":
                    continue
                print(f"[load] {cls_name} TypeError: {exc}", flush=True)
            except Exception as exc:
                last_err = exc
                print(f"[load] {cls_name} failed: {type(exc).__name__}: {exc}", flush=True)
                gc.collect()
                torch.cuda.empty_cache()
                break
    raise RuntimeError(f"Failed to load {MODEL_ID} in unquantized bfloat16 (attn={attn_impl}): {last_err}")


def render_prompt(tok: Any, messages: list[dict[str, str]]) -> tuple[str, bool]:
    try:
        rendered = str(
            tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
    except TypeError:
        rendered = str(
            tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    bos = getattr(tok, "bos_token", None) or ""
    add_special = not (bos and rendered.startswith(bos))
    return rendered, add_special


def collect_eos_ids(model: Any, tok: Any) -> set[int]:
    eos_ids: set[int] = set()
    for cand in (
        getattr(tok, "eos_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
        getattr(getattr(model, "config", None), "eos_token_id", None),
    ):
        if isinstance(cand, int):
            eos_ids.add(cand)
        elif isinstance(cand, (list, tuple, set)):
            eos_ids.update(int(x) for x in cand if x is not None)
    for marker in TURN_END_MARKERS:
        try:
            tid = tok.convert_tokens_to_ids(marker)
            unk = getattr(tok, "unk_token_id", None)
            if isinstance(tid, int) and tid >= 0 and tid != unk:
                eos_ids.add(tid)
        except Exception:
            pass
    return eos_ids


def log_model_stats(model: Any, cls_name: str, attn_impl: str) -> dict[str, Any]:
    import torch

    dtypes = Counter(str(p.dtype) for p in model.parameters())
    total_params = sum(p.numel() for p in model.parameters())
    alloc_gib = torch.cuda.memory_allocated() / (1024**3)
    res_gib = torch.cuda.memory_reserved() / (1024**3)
    info = {
        "model_class": cls_name,
        "attn_implementation": attn_impl,
        "total_params": total_params,
        "param_dtypes": dict(dtypes),
        "cuda_allocated_gib": round(alloc_gib, 3),
        "cuda_reserved_gib": round(res_gib, 3),
    }
    print("[model]", json.dumps(info), flush=True)
    return info


def generate_one(
    model: Any,
    tok: Any,
    messages: list[dict[str, str]],
    *,
    eos_ids: set[int],
    max_new_tokens: int,
    check_finite_scores: bool = False,
) -> dict[str, Any]:
    import torch

    prompt_str, add_special = render_prompt(tok, messages)
    enc = tok(prompt_str, return_tensors="pt", add_special_tokens=add_special)
    dev = next(model.parameters()).device
    input_ids = enc["input_ids"].to(dev)
    attn_mask = enc.get("attention_mask")
    if attn_mask is not None:
        attn_mask = attn_mask.to(dev)

    gen_kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "pad_token_id": tok.pad_token_id,
        "use_cache": True,
        "return_dict_in_generate": True,
    }
    if attn_mask is not None:
        gen_kwargs["attention_mask"] = attn_mask
    if eos_ids:
        gen_kwargs["eos_token_id"] = sorted(eos_ids)
    if check_finite_scores:
        gen_kwargs["output_scores"] = True

    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(**gen_kwargs)
    torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - t0, 1e-6)

    finite_ok = True
    nonfinite_steps = 0
    if check_finite_scores and getattr(out, "scores", None):
        for sc in out.scores:
            if not torch.isfinite(sc).all().item():
                finite_ok = False
                nonfinite_steps += 1

    gen_ids = out.sequences[0, input_ids.shape[1] :].detach().cpu().tolist()
    for i, tid in enumerate(gen_ids):
        if tid in eos_ids:
            gen_ids = gen_ids[:i]
            break
    n_toks = len(gen_ids)
    text = tok.decode(gen_ids, skip_special_tokens=True)
    for m in TURN_END_MARKERS:
        if m in text:
            text = text.split(m, 1)[0]

    del out
    return {
        "prompt_str": prompt_str,
        "add_special": add_special,
        "prompt_tokens": int(input_ids.shape[1]),
        "generated_tokens": n_toks,
        "decode_tps": round(n_toks / elapsed, 2),
        "elapsed_sec": round(elapsed, 2),
        "text": text,
        "finite_ok": finite_ok,
        "nonfinite_steps": nonfinite_steps,
    }


def smoke_check_output(res: dict[str, Any]) -> tuple[bool, str]:
    if not res["finite_ok"]:
        return False, f"non-finite logits in {res['nonfinite_steps']} steps"
    text = res["text"].strip()
    if not text:
        return False, "empty decoded output"
    if "\ufffd" in text and text.count("\ufffd") > 3:
        return False, f"corrupted replacement chars ({text.count(chr(0xFFFD))})"
    leaked = [m for m in THINK_MARKERS if m in text]
    if leaked:
        return False, f"leaked thinking markers: {leaked}"
    if res["generated_tokens"] < 5:
        return False, f"too few tokens generated: {res['generated_tokens']}"
    if res["decode_tps"] < 1.2:
        return False, f"decode speed below gate: {res['decode_tps']} tok/s < 1.2 tok/s"
    lower = text.lower()
    if not any(kw in lower for kw in ("fn ", "pub fn", "```rust", "let ", "return", "->")):
        return False, f"output does not resemble Rust code: {text[:180]!r}"
    return True, "ok"


def main() -> int:
    t_start = time.time()
    write_status({"state": "starting", "started_at": t_start, "model_id": MODEL_ID, "dtype": "bfloat16"})
    try:
        import torch
        import transformers

        print("=== GPU & Runtime ===", flush=True)
        run_cmd(["nvidia-smi", "--query-gpu=name,compute_cap,memory.total,memory.free", "--format=csv,noheader"])
        print(f"torch={torch.__version__} transformers={transformers.__version__} cuda={torch.version.cuda}", flush=True)

        ensure_rust()
        ensure_python_deps()
        ensure_repo()

        from motif_rust.datasets import MultiPLERustTask, load_multiple_e_humaneval_rs
        from motif_rust.tasks import select_systems_tasks
        from motif_rust.verifier import stitch_multiple_e_rust, stitch_standalone_rust, verify_rust_source

        me_tasks = load_multiple_e_humaneval_rs(limit=30)
        sys_tasks = select_systems_tasks(limit=None)
        all_tasks: list[tuple[str, Any]] = [("multiple_e_humaneval_rs", t) for t in me_tasks] + [
            ("cairn_systems", t) for t in sys_tasks
        ]
        print(f"[tasks] Loaded {len(me_tasks)} MultiPL-E + {len(sys_tasks)} Cairn Systems = {len(all_tasks)}", flush=True)

        tok = load_tokenizer()
        print(f"[tok] eos={tok.eos_token_id!r} bos={tok.bos_token!r} pad={tok.pad_token_id!r}", flush=True)

        # Try sdpa first; fall back to eager ONLY if sdpa hits a T4 bf16 runtime/load error.
        model = None
        cls_name = ""
        attn_impl = "sdpa"
        smoke_res: dict[str, Any] | None = None
        smoke_messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": me_tasks[0].format_instruct_prompt()},
        ]

        for attempt_attn in ("sdpa", "eager"):
            try:
                model, cls_name = load_gemma4_bf16(attempt_attn)
                attn_impl = attempt_attn
                model_info = log_model_stats(model, cls_name, attn_impl)
                eos_ids = collect_eos_ids(model, tok)
                print(f"[eos] Using EOS IDs: {sorted(eos_ids)}", flush=True)

                print(f"[smoke] Running 1-task BF16 smoke gate (attn={attn_impl})...", flush=True)
                smoke_res = generate_one(
                    model,
                    tok,
                    smoke_messages,
                    eos_ids=eos_ids,
                    max_new_tokens=128,
                    check_finite_scores=True,
                )
                print(f"[smoke] prompt_head={smoke_res['prompt_str'][:200]!r} add_special={smoke_res['add_special']}", flush=True)
                print(
                    f"[smoke] tok={smoke_res['generated_tokens']} tps={smoke_res['decode_tps']} "
                    f"finite={smoke_res['finite_ok']} elapsed={smoke_res['elapsed_sec']}s",
                    flush=True,
                )
                print(f"[smoke] output_head={smoke_res['text'][:240]!r}", flush=True)
                ok, reason = smoke_check_output(smoke_res)
                if not ok:
                    if attempt_attn == "sdpa" and not smoke_res["finite_ok"]:
                        print(f"[smoke] sdpa produced non-finite logits ({reason}); retrying with eager...", flush=True)
                        del model
                        gc.collect()
                        torch.cuda.empty_cache()
                        model = None
                        continue
                    write_status({"state": "failed_bf16_t4_gate", "attn_implementation": attn_impl, "reason": reason, "model_info": model_info})
                    return 2
                break
            except Exception as exc:
                print(f"[smoke] attn={attempt_attn} raised {type(exc).__name__}: {exc}", flush=True)
                traceback.print_exc()
                if model is not None:
                    del model
                    model = None
                gc.collect()
                torch.cuda.empty_cache()
                if attempt_attn == "eager":
                    write_status({"state": "failed_bf16_t4_gate", "attn_implementation": attempt_attn, "reason": f"{type(exc).__name__}: {exc}"})
                    return 2

        assert model is not None
        eos_ids = collect_eos_ids(model, tok)
        torch.cuda.reset_peak_memory_stats()

        # Clear any old traces before fresh 51-task run.
        if TRACES_FILE.exists():
            TRACES_FILE.unlink()

        rows: list[dict[str, Any]] = []
        t_eval = time.perf_counter()
        print(f"=== Starting 51-task Unquantized BF16 Eval ({cls_name}, attn={attn_impl}) ===", flush=True)

        for idx, (sname, task) in enumerate(all_tasks, 1):
            user_msg = task.format_instruct_prompt() if isinstance(task, MultiPLERustTask) else task.format_user_prompt()
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ]
            out = generate_one(model, tok, messages, eos_ids=eos_ids, max_new_tokens=1024, check_finite_scores=False)
            raw = out["text"]
            if isinstance(task, MultiPLERustTask):
                full_src, ext = stitch_multiple_e_rust(task.prompt, raw, task.tests)
                ver = verify_rust_source(
                    task_id=task.task_id,
                    full_source=full_src,
                    extracted_code=ext,
                    use_clippy=False,
                    total_tokens=out["generated_tokens"],
                )
            else:
                full_src, ext = stitch_standalone_rust(raw, task.test_harness)
                ver = verify_rust_source(
                    task_id=task.task_id,
                    full_source=full_src,
                    extracted_code=ext,
                    use_clippy=True,
                    total_tokens=out["generated_tokens"],
                )

            leaked_think = any(m in raw for m in THINK_MARKERS)
            row = {
                "schema": "cairn.trace.v1",
                "model_id": MODEL_ID,
                "dtype": "bfloat16",
                "quantization": "none_bf16",
                "suite": sname,
                "task_id": task.task_id,
                "compiled": bool(ver.compiled),
                "passed": bool(ver.passed_tests),
                "clippy_clean": bool(ver.clippy_clean),
                "borrow_checker_error": bool(ver.borrow_checker_error),
                "type_trait_error": bool(ver.type_trait_error),
                "error_codes": list(ver.error_codes),
                "failure_mode": ver.failure_mode,
                "prompt_tokens": out["prompt_tokens"],
                "generated_tokens": out["generated_tokens"],
                "decode_tps": out["decode_tps"],
                "elapsed_sec": out["elapsed_sec"],
                "leaked_think_marker": leaked_think,
                "compile_ms": ver.compile_ms,
                "raw_head": raw[:200],
            }
            rows.append(row)
            with TRACES_FILE.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

            write_status(
                {
                    "state": "running",
                    "done": idx,
                    "total": len(all_tasks),
                    "last_task": f"{sname}/{task.task_id}",
                    "last_mode": ver.failure_mode,
                    "last_toks": out["generated_tokens"],
                    "last_tps": out["decode_tps"],
                    "elapsed_sec": round(time.time() - t_start, 1),
                    "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
                }
            )
            print(
                f"  [{idx:02d}/{len(all_tasks):02d}] {sname}/{task.task_id:28s} | {ver.failure_mode:16s} "
                f"| tok={out['generated_tokens']:4d} | {out['decode_tps']:5.2f} tok/s | think_leak={int(leaked_think)}",
                flush=True,
            )

        elapsed_eval = round(time.perf_counter() - t_eval, 2)
        peak_vram_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 3)

        by_suite: dict[str, dict[str, Any]] = {}
        for sname in ("multiple_e_humaneval_rs", "cairn_systems"):
            sub = [r for r in rows if r["suite"] == sname]
            n = max(len(sub), 1)
            by_suite[sname] = {
                "n": len(sub),
                "compile_at_1_pct": round(100.0 * sum(r["compiled"] for r in sub) / n, 2),
                "pass_at_1_pct": round(100.0 * sum(r["passed"] for r in sub) / n, 2),
                "clippy_clean_pct": round(100.0 * sum(r["clippy_clean"] for r in sub) / n, 2),
                "borrow_checker_err_pct": round(100.0 * sum(r["borrow_checker_error"] for r in sub) / n, 2),
                "type_trait_err_pct": round(100.0 * sum(r["type_trait_error"] for r in sub) / n, 2),
                "mean_tokens": round(sum(r["generated_tokens"] for r in sub) / n, 1),
                "mean_decode_tps": round(sum(r["decode_tps"] for r in sub) / n, 2),
                "leaked_think_count": sum(int(r["leaked_think_marker"]) for r in sub),
            }

        summary = {
            "model_id": MODEL_ID,
            "dtype": "bfloat16",
            "quantization": "none_bf16",
            "model_class": cls_name,
            "attn_implementation": attn_impl,
            "param_dtypes": model_info["param_dtypes"],
            "total_params": model_info["total_params"],
            "cuda_allocated_after_load_gib": model_info["cuda_allocated_gib"],
            "peak_vram_gib": peak_vram_gib,
            "elapsed_sec": elapsed_eval,
            "total_wall_sec": round(time.time() - t_start, 2),
            "device": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "system_prompt": SYSTEM_PROMPT,
            "enable_thinking": False,
            "temperature": 0.0,
            "max_new_tokens": 1024,
            "smoke_gate": {
                "passed": True,
                "prompt_tokens": smoke_res["prompt_tokens"] if smoke_res else None,
                "generated_tokens": smoke_res["generated_tokens"] if smoke_res else None,
                "decode_tps": smoke_res["decode_tps"] if smoke_res else None,
                "finite_ok": smoke_res["finite_ok"] if smoke_res else None,
            },
            "by_suite": by_suite,
        }
        SUMMARY_FILE.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        write_status({"state": "completed", "done": len(rows), "total": len(all_tasks), "elapsed_sec": round(time.time() - t_start, 1), "summary": by_suite})
        print("\n=== DONE ===\n" + json.dumps(summary, indent=2), flush=True)
        return 0
    except Exception as exc:
        tb = traceback.format_exc()
        print(f"[FATAL] {type(exc).__name__}: {exc}\n{tb}", flush=True)
        write_status({"state": "error", "error": f"{type(exc).__name__}: {exc}", "elapsed_sec": round(time.time() - t_start, 1)})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
