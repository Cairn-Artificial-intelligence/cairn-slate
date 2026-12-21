use cairn_slate::gpu;
use cairn_slate::llama::{
    self, ChatCompletionRequest, ChatMessage, LlamaServerConfig, LlamaServerHandle,
    DEFAULT_CTX_SIZE, DEFAULT_KV_TYPE,
};
use cairn_slate::rust_verifier;
use cairn_slate::server::{self, WorkbenchState};
use cairn_slate::trace::{TraceBuildParams, TraceLogger, TraceRecord};
use clap::{Parser, Subcommand};
use serde_json::json;
use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

#[derive(Parser, Debug)]
#[command(
    name = "cairn-slate",
    version,
    about = "Cairn Slate — Thin native Rust local AI workbench for 4 GB VRAM GPUs"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Launch the managed llama-server sidecar and local HTML+JSON workbench server.
    Serve {
        /// Path to the local GGUF model file.
        #[arg(long)]
        model: PathBuf,

        /// Local workbench HTTP host.
        #[arg(long, default_value = "127.0.0.1")]
        host: String,

        /// Local workbench HTTP port.
        #[arg(long, default_value_t = 7860)]
        port: u16,

        /// Context length passed to llama-server (`-c`).
        #[arg(long, default_value_t = DEFAULT_CTX_SIZE)]
        ctx: u32,

        /// Quantized KV cache type (`-ctk` / `-ctv`).
        #[arg(long, default_value = DEFAULT_KV_TYPE)]
        kv_type: String,

        /// Disable n-gram speculative decoding (`--spec-type ngram-simple`).
        #[arg(long, default_value_t = false)]
        no_ngram: bool,

        /// Explicit path to `llama-server` executable.
        #[arg(long)]
        llama_server: Option<PathBuf>,

        /// Output path for unified `cairn.trace.v1` JSONL logs.
        #[arg(long, default_value = "traces.jsonl")]
        trace_out: PathBuf,

        /// Experiment identifier logged into `cairn.trace.v1` records.
        #[arg(long, default_value = "cairn-slate-serve")]
        experiment_id: String,
    },

    /// Run a headless single-turn chat with exact entropy telemetry and optional Rust verification/repair.
    Chat {
        /// Path to the local GGUF model file.
        #[arg(long)]
        model: PathBuf,

        /// User prompt text.
        #[arg(long)]
        prompt: String,

        /// Optional system prompt.
        #[arg(long)]
        system: Option<String>,

        /// Verify extracted ```rust code with clippy-driver / rustc.
        #[arg(long, default_value_t = false)]
        verify_rust: bool,

        /// Automatically run 1-turn compiler-guided repair when verification fails.
        #[arg(long, default_value_t = false)]
        auto_repair: bool,

        /// Optional JSONL path for `cairn.trace.v1` logging.
        #[arg(long)]
        trace_out: Option<PathBuf>,

        /// Context length passed to llama-server (`-c`).
        #[arg(long, default_value_t = DEFAULT_CTX_SIZE)]
        ctx: u32,

        /// Quantized KV cache type (`-ctk` / `-ctv`).
        #[arg(long, default_value = DEFAULT_KV_TYPE)]
        kv_type: String,

        /// Disable n-gram speculative decoding (`--spec-type ngram-simple`).
        #[arg(long, default_value_t = false)]
        no_ngram: bool,

        /// Explicit path to `llama-server` executable.
        #[arg(long)]
        llama_server: Option<PathBuf>,

        /// Sampling temperature.
        #[arg(long, default_value_t = 0.2)]
        temperature: f64,

        /// Maximum generated tokens.
        #[arg(long, default_value_t = 1024)]
        max_tokens: u32,

        /// Sampling seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,

        /// Task identifier recorded in `cairn.trace.v1`.
        #[arg(long, default_value = "cli-chat-001")]
        task_id: String,
    },

    /// Verify a local Rust file (or markdown file with ```rust fence) via clippy-driver / rustc.
    Verify {
        /// Path to the `.rs` or `.md` file to verify.
        file: PathBuf,

        /// Emit structured JSON verification result.
        #[arg(long, default_value_t = false)]
        json: bool,
    },

    /// Inspect local GPU VRAM, Windows Shared GPU memory, llama-server, Rust toolchain, and local GGUFs.
    Doctor {
        /// Optional explicit path to `llama-server` executable.
        #[arg(long)]
        llama_server: Option<PathBuf>,

        /// Emit structured JSON report.
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = match cli.command {
        Commands::Serve {
            model,
            host,
            port,
            ctx,
            kv_type,
            no_ngram,
            llama_server,
            trace_out,
            experiment_id,
        } => cmd_serve(ServeArgs {
            model,
            host,
            port,
            ctx,
            kv_type,
            no_ngram,
            llama_server,
            trace_out,
            experiment_id,
        }),
        Commands::Chat {
            model,
            prompt,
            system,
            verify_rust,
            auto_repair,
            trace_out,
            ctx,
            kv_type,
            no_ngram,
            llama_server,
            temperature,
            max_tokens,
            seed,
            task_id,
        } => cmd_chat(ChatArgs {
            model,
            prompt,
            system,
            verify_rust: verify_rust || auto_repair,
            auto_repair,
            trace_out,
            ctx,
            kv_type,
            no_ngram,
            llama_server,
            temperature,
            max_tokens,
            seed,
            task_id,
        }),
        Commands::Verify { file, json } => cmd_verify(&file, json),
        Commands::Doctor { llama_server, json } => cmd_doctor(llama_server.as_deref(), json),
    };

    match result {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

struct ServeArgs {
    model: PathBuf,
    host: String,
    port: u16,
    ctx: u32,
    kv_type: String,
    no_ngram: bool,
    llama_server: Option<PathBuf>,
    trace_out: PathBuf,
    experiment_id: String,
}

struct ChatArgs {
    model: PathBuf,
    prompt: String,
    system: Option<String>,
    verify_rust: bool,
    auto_repair: bool,
    trace_out: Option<PathBuf>,
    ctx: u32,
    kv_type: String,
    no_ngram: bool,
    llama_server: Option<PathBuf>,
    temperature: f64,
    max_tokens: u32,
    seed: u64,
    task_id: String,
}

fn cmd_serve(args: ServeArgs) -> Result<ExitCode, String> {
    let baseline = gpu::sample_gpu(None);
    let baseline_shared_mib = baseline.shared_gpu_mib;

    let model_name = args
        .model
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.gguf")
        .to_string();
    let quantization = llama::infer_quantization(&args.model);

    let mut cfg = LlamaServerConfig::for_model(args.model.clone());
    cfg.llama_server_bin = args.llama_server;
    cfg.ctx_size = args.ctx;
    cfg.kv_type = args.kv_type.clone();
    cfg.enable_ngram = !args.no_ngram;

    println!(
        "cairn-slate v{} | launching llama-server for {} ({})...",
        env!("CARGO_PKG_VERSION"),
        model_name,
        quantization
    );
    let handle = LlamaServerHandle::spawn(cfg)?;
    let post_load_gpu = gpu::sample_gpu(Some(baseline_shared_mib));

    let state = Arc::new(WorkbenchState {
        model_name,
        model_path: args.model,
        quantization,
        ctx_size: args.ctx,
        kv_type: args.kv_type,
        ngram_enabled: !args.no_ngram,
        experiment_id: args.experiment_id,
        llama_server_path: handle.bin_path().to_path_buf(),
        toolchain: rust_verifier::detect_toolchain_versions(),
        baseline_shared_mib,
        client: handle.client(),
        trace_logger: TraceLogger::new(args.trace_out),
        task_counter: AtomicUsize::new(0),
    });

    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_clone = Arc::clone(&shutdown);
    let _ = ctrlc::set_handler(move || {
        shutdown_clone.store(true, Ordering::Relaxed);
    });

    let bind_addr = format!("{}:{}", args.host, args.port);
    println!("  llama-server : {} (ready)", handle.base_url());
    println!(
        "  GPU          : {} ({:.0}/{:.0} MiB dedicated, +{:.1} MiB shared delta -> {})",
        post_load_gpu.gpu_name,
        post_load_gpu.dedicated_vram_mib,
        post_load_gpu.total_vram_mib,
        post_load_gpu.shared_delta_mib,
        if post_load_gpu.true_full_gpu {
            "TRUE FULL-GPU"
        } else {
            "SHARED SPILLOVER / CPU"
        }
    );
    println!("  Workbench UI : http://{bind_addr}");
    println!("  Traces JSONL : {}", state.trace_logger.path().display());
    println!("Press Ctrl+C to stop.");

    let run_result = server::run_workbench_server(&bind_addr, state, shutdown);
    drop(handle);
    run_result?;
    Ok(ExitCode::SUCCESS)
}

fn cmd_chat(args: ChatArgs) -> Result<ExitCode, String> {
    let baseline = gpu::sample_gpu(None);
    let baseline_shared_mib = baseline.shared_gpu_mib;

    let model_name = args
        .model
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.gguf")
        .to_string();
    let quantization = llama::infer_quantization(&args.model);

    let mut cfg = LlamaServerConfig::for_model(args.model.clone());
    cfg.llama_server_bin = args.llama_server;
    cfg.ctx_size = args.ctx;
    cfg.kv_type = args.kv_type;
    cfg.enable_ngram = !args.no_ngram;

    let handle = LlamaServerHandle::spawn(cfg)?;
    let client = handle.client();

    let mut messages = Vec::new();
    if let Some(sys) = args.system.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        messages.push(ChatMessage {
            role: "system".to_string(),
            content: sys.to_string(),
        });
    }
    messages.push(ChatMessage {
        role: "user".to_string(),
        content: args.prompt.clone(),
    });

    let completion = client.chat_completion(&ChatCompletionRequest {
        model: model_name.clone(),
        messages,
        temperature: args.temperature,
        max_tokens: args.max_tokens,
        seed: args.seed,
        top_logprobs: 20,
    })?;

    println!("{}", completion.content);
    println!();
    println!(
        "[telemetry] tokens={} decode_tps={:.2} prompt_tps={:.2} mean_H={:.4} p80_H={:.4} max_H={:.4} forks={}",
        completion.timings.predicted_n,
        completion.timings.predicted_per_second,
        completion.timings.prompt_per_second,
        completion.entropy.mean_entropy,
        completion.entropy.p80_entropy,
        completion.entropy.max_entropy,
        completion.entropy.fork_count,
    );

    let mut final_verification = if args.verify_rust {
        let v = rust_verifier::verify_rust_input(&completion.content)?;
        print_verification_summary(&v);
        Some(v)
    } else {
        None
    };

    let mut final_completion = completion;
    let mut task_id = args.task_id;

    if args.auto_repair {
        if let Some(ref initial) = final_verification {
            if !initial.passed || !initial.clippy_clean {
                println!("\n[auto-repair] invoking 1-turn compiler-guided repair...");
                let repair_prompt = rust_verifier::format_repair_prompt(
                    Some(&args.prompt),
                    &initial.source_code,
                    &initial.repair_feedback,
                );
                let repaired = client.chat_completion(&ChatCompletionRequest {
                    model: model_name.clone(),
                    messages: vec![
                        ChatMessage {
                            role: "system".to_string(),
                            content: "You are a Rust 2021 compiler repair specialist. Fix all \
                                      diagnostics using strictly safe, clippy-clean Rust."
                                .to_string(),
                        },
                        ChatMessage {
                            role: "user".to_string(),
                            content: repair_prompt,
                        },
                    ],
                    temperature: 0.15,
                    max_tokens: args.max_tokens.max(1536),
                    seed: args.seed,
                    top_logprobs: 20,
                })?;

                println!("\n--- Repaired Output ---\n{}", repaired.content);
                let v2 = rust_verifier::verify_rust_input(&repaired.content)?;
                print_verification_summary(&v2);
                final_verification = Some(v2);
                final_completion = repaired;
                task_id = format!("{task_id}-repaired");
            }
        }
    }

    let gpu_stats = gpu::sample_gpu(Some(baseline_shared_mib));
    println!(
        "[gpu] {} | dedicated={:.0}/{:.0} MiB | shared={:.1} MiB (delta +{:.1} MiB) | true_full_gpu={}",
        gpu_stats.gpu_name,
        gpu_stats.dedicated_vram_mib,
        gpu_stats.total_vram_mib,
        gpu_stats.shared_gpu_mib,
        gpu_stats.shared_delta_mib,
        gpu_stats.true_full_gpu,
    );

    if let Some(trace_path) = args.trace_out {
        let logger = TraceLogger::new(trace_path);
        let rec = TraceRecord::build(TraceBuildParams {
            experiment_id: "cairn-slate-chat",
            model: &model_name,
            quantization: &quantization,
            backend: "llama.cpp-cuda",
            seed: args.seed,
            task_id: &task_id,
            timings: &final_completion.timings,
            entropy: &final_completion.entropy,
            gpu: &gpu_stats,
            verification: final_verification.as_ref(),
        });
        logger
            .append(&rec)
            .map_err(|e| format!("Failed to write trace record: {e}"))?;
        println!("[trace] appended cairn.trace.v1 -> {}", logger.path().display());
    }

    drop(handle);

    if let Some(v) = final_verification {
        if !v.passed {
            return Ok(ExitCode::FAILURE);
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_verify(file: &Path, as_json: bool) -> Result<ExitCode, String> {
    let raw = fs::read_to_string(file)
        .map_err(|e| format!("Failed to read `{}`: {e}", file.display()))?;
    let res = rust_verifier::verify_rust_input(&raw)?;

    if as_json {
        let pretty = serde_json::to_string_pretty(&res)
            .map_err(|e| format!("Failed to serialize result: {e}"))?;
        println!("{pretty}");
    } else {
        println!("File     : {}", file.display());
        print_verification_summary(&res);
        if !res.repair_feedback.is_empty() {
            println!("\nCompiler feedback:\n{}", res.repair_feedback);
        }
    }

    if res.passed {
        Ok(ExitCode::SUCCESS)
    } else {
        Ok(ExitCode::FAILURE)
    }
}

fn print_verification_summary(res: &rust_verifier::VerificationResult) {
    println!(
        "[verify] compiler={} compiled={} passed={} clippy_clean={} unsafe={} errors={} warnings={} elapsed={}ms",
        res.compiler_used,
        res.compiled,
        res.passed,
        res.clippy_clean,
        res.unsafe_detected,
        res.error_count,
        res.warning_count,
        res.elapsed_ms,
    );
    if !res.borrow_checker_codes.is_empty() {
        println!(
            "  borrow-checker codes : {}",
            res.borrow_checker_codes.join(", ")
        );
    }
    if !res.type_trait_codes.is_empty() {
        println!("  type/trait codes     : {}", res.type_trait_codes.join(", "));
    }
    if !res.clippy_codes.is_empty() {
        println!("  clippy lints         : {}", res.clippy_codes.join(", "));
    }
}

fn cmd_doctor(explicit_llama: Option<&Path>, as_json: bool) -> Result<ExitCode, String> {
    let gpu_stats = gpu::sample_gpu(None);
    let toolchain = rust_verifier::detect_toolchain_versions();
    let llama_bin = llama::discover_llama_server(explicit_llama);
    let llama_ver = llama_bin.as_deref().and_then(llama::llama_server_version);
    let ggufs = discover_local_ggufs();

    if as_json {
        let report = json!({
            "version": env!("CARGO_PKG_VERSION"),
            "gpu": gpu_stats,
            "toolchain": toolchain,
            "llama_server": {
                "path": llama_bin.as_ref().map(|p| p.to_string_lossy().into_owned()),
                "version": llama_ver,
            },
            "gguf_models": ggufs.iter().map(|p| p.to_string_lossy().into_owned()).collect::<Vec<_>>(),
        });
        let pretty = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("Failed to serialize doctor report: {e}"))?;
        println!("{pretty}");
        return Ok(ExitCode::SUCCESS);
    }

    println!("Cairn Slate Doctor (v{})", env!("CARGO_PKG_VERSION"));
    println!("==========================================");
    println!("GPU Telemetry");
    println!("  Device         : {}", gpu_stats.gpu_name);
    if gpu_stats.available {
        println!(
            "  Dedicated VRAM : {:.0} / {:.0} MiB",
            gpu_stats.dedicated_vram_mib, gpu_stats.total_vram_mib
        );
        println!(
            "  Windows Shared : {:.1} MiB (threshold < {:.0} MiB -> {})",
            gpu_stats.shared_gpu_mib,
            gpu::SHARED_SPILLOVER_THRESHOLD_MIB,
            if gpu_stats.true_full_gpu {
                "TRUE FULL-GPU"
            } else {
                "ELEVATED SHARED USAGE"
            }
        );
    }

    println!("\nInference Sidecar");
    match &llama_bin {
        Some(path) => {
            println!("  llama-server   : {}", path.display());
            if let Some(ver) = llama_ver {
                println!("  version        : {ver}");
            }
        }
        None => {
            println!("  llama-server   : NOT FOUND (set --llama-server or LLAMA_SERVER_BIN)");
        }
    }

    println!("\nRust Compiler-in-the-Loop");
    println!(
        "  rustc          : {}",
        toolchain.rustc.as_deref().unwrap_or("NOT FOUND")
    );
    println!(
        "  clippy-driver  : {}",
        toolchain.clippy_driver.as_deref().unwrap_or("NOT FOUND")
    );

    println!("\nDetected Local GGUF Models ({})", ggufs.len());
    if ggufs.is_empty() {
        println!("  (none detected in standard local model directories)");
    } else {
        for p in ggufs.iter().take(12) {
            let size_mib = fs::metadata(p)
                .map(|m| (m.len() as f64) / (1024.0 * 1024.0))
                .unwrap_or(0.0);
            println!(
                "  - {} ({:.0} MiB, {})",
                p.display(),
                size_mib,
                llama::infer_quantization(p)
            );
        }
    }

    if let Some(first) = ggufs.first() {
        println!(
            "\nQuick Start:\n  cairn-slate serve --model \"{}\"",
            first.display()
        );
    }

    Ok(ExitCode::SUCCESS)
}

/// Scans bounded standard local paths (depth <= 3) for `.gguf` weights.
fn discover_local_ggufs() -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(cwd) = env::current_dir() {
        roots.push(cwd.clone());
        roots.push(cwd.join("models"));
    }
    for static_root in [
        r"c:\WorkSpace\LLM",
        r"c:\WorkSpace\LLM\models",
        r"c:\WorkSpace\LLM\gguf",
        r"c:\WorkSpace\LLM\exports",
    ] {
        roots.push(PathBuf::from(static_root));
    }

    let mut found: BTreeSet<PathBuf> = BTreeSet::new();
    for root in roots {
        if root.is_dir() {
            scan_dir_for_gguf(&root, 0, 3, &mut found);
        }
    }
    found.into_iter().collect()
}

fn scan_dir_for_gguf(dir: &Path, depth: usize, max_depth: usize, out: &mut BTreeSet<PathBuf>) {
    if depth > max_depth || out.len() >= 32 {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file() {
            if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                if ext.eq_ignore_ascii_case("gguf") {
                    out.insert(path);
                }
            }
        } else if path.is_dir() && depth < max_depth {
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default();
            if matches!(
                name,
                ".git" | "target" | "node_modules" | ".venv" | "venv" | "__pycache__" | ".cache"
            ) {
                continue;
            }
            scan_dir_for_gguf(&path, depth + 1, max_depth, out);
        }
    }
}
