use crate::gpu::{self, GpuTelemetry};
use crate::llama::{ChatCompletionRequest, ChatMessage, LlamaClient};
use crate::rust_verifier::{self, ToolchainVersions};
use crate::trace::{TraceBuildParams, TraceLogger, TraceRecord};
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::Read;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

/// Embedded Cairn Slate HTML workbench UI (single-binary, zero external assets).
pub const INDEX_HTML: &str = include_str!("../assets/index.html");

const MAX_BODY_BYTES: usize = 2 * 1024 * 1024;

pub struct WorkbenchState {
    pub model_name: String,
    pub model_path: PathBuf,
    pub quantization: String,
    pub ctx_size: u32,
    pub kv_type: String,
    pub ngram_enabled: bool,
    pub experiment_id: String,
    pub llama_server_path: PathBuf,
    pub toolchain: ToolchainVersions,
    pub baseline_shared_mib: f64,
    pub client: LlamaClient,
    pub trace_logger: TraceLogger,
    pub task_counter: AtomicUsize,
}

impl WorkbenchState {
    fn next_task_id(&self, prefix: &str) -> String {
        let n = self.task_counter.fetch_add(1, Ordering::Relaxed) + 1;
        format!("{prefix}-{n:03}")
    }

    fn sample_live_gpu(&self) -> GpuTelemetry {
        gpu::sample_gpu(Some(self.baseline_shared_mib))
    }
}

#[derive(Debug, Deserialize)]
struct ChatApiRequest {
    #[serde(default)]
    messages: Vec<ChatMessage>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    system: Option<String>,
    #[serde(default = "default_temperature")]
    temperature: f64,
    #[serde(default = "default_max_tokens")]
    max_tokens: u32,
    #[serde(default = "default_seed")]
    seed: u64,
    #[serde(default)]
    task_id: Option<String>,
    #[serde(default = "default_true")]
    auto_verify: bool,
}

#[derive(Debug, Deserialize)]
struct VerifyApiRequest {
    code: String,
}

#[derive(Debug, Deserialize)]
struct RepairApiRequest {
    code: String,
    #[serde(default)]
    original_prompt: Option<String>,
    #[serde(default)]
    diagnostics: Option<String>,
    #[serde(default = "default_seed")]
    seed: u64,
    #[serde(default = "default_repair_max_tokens")]
    max_tokens: u32,
    #[serde(default)]
    task_id: Option<String>,
}

fn default_temperature() -> f64 {
    0.2
}

fn default_max_tokens() -> u32 {
    1024
}

fn default_repair_max_tokens() -> u32 {
    1536
}

fn default_seed() -> u64 {
    42
}

fn default_true() -> bool {
    true
}

/// Starts the local HTTP workbench server until `shutdown` is triggered.
pub fn run_workbench_server(
    bind_addr: &str,
    state: Arc<WorkbenchState>,
    shutdown: Arc<AtomicBool>,
) -> Result<(), String> {
    let server = Server::http(bind_addr)
        .map_err(|e| format!("Failed to bind HTTP server on `{bind_addr}`: {e}"))?;

    while !shutdown.load(Ordering::Relaxed) {
        match server.recv_timeout(Duration::from_millis(250)) {
            Ok(Some(req)) => handle_request(req, &state),
            Ok(None) => {}
            Err(e) => return Err(format!("HTTP server accept error: {e}")),
        }
    }

    Ok(())
}

fn handle_request(mut req: Request, state: &WorkbenchState) {
    let full_url = req.url().to_string();
    let (path, query) = full_url
        .split_once('?')
        .map_or((full_url.as_str(), ""), |(p, q)| (p, q));

    match (req.method(), path) {
        (&Method::Get, "/") => {
            let mut resp = Response::from_string(INDEX_HTML);
            add_header(&mut resp, "Content-Type", "text/html; charset=utf-8");
            add_header(&mut resp, "Cache-Control", "no-store");
            let _ = req.respond(resp);
        }
        (&Method::Get, "/api/health") => {
            respond_json(req, 200, &json!({ "status": "ok" }));
        }
        (&Method::Get, "/api/status") => {
            let gpu_stats = state.sample_live_gpu();
            let payload = json!({
                "version": env!("CARGO_PKG_VERSION"),
                "model": state.model_name,
                "model_path": state.model_path.to_string_lossy(),
                "quantization": state.quantization,
                "ctx_size": state.ctx_size,
                "kv_type": state.kv_type,
                "ngram_enabled": state.ngram_enabled,
                "llama_url": state.client.base_url(),
                "llama_ready": state.client.is_healthy(),
                "llama_server_path": state.llama_server_path.to_string_lossy(),
                "trace_path": state.trace_logger.path().to_string_lossy(),
                "toolchain": state.toolchain,
                "gpu": gpu_stats,
            });
            respond_json(req, 200, &payload);
        }
        (&Method::Get, "/api/traces") => {
            let limit = parse_query_usize(query, "limit").unwrap_or(50).clamp(1, 500);
            match state.trace_logger.read_recent(limit) {
                Ok(records) => {
                    let payload = json!({
                        "trace_path": state.trace_logger.path().to_string_lossy(),
                        "count": records.len(),
                        "records": records,
                    });
                    respond_json(req, 200, &payload);
                }
                Err(e) => respond_error(req, 500, &format!("Failed to read traces: {e}")),
            }
        }
        (&Method::Post, "/api/verify") => match read_json_body::<VerifyApiRequest>(&mut req) {
            Ok(body) => match rust_verifier::verify_rust_input(&body.code) {
                Ok(result) => respond_json(req, 200, &result),
                Err(e) => respond_error(req, 500, &e),
            },
            Err(e) => respond_error(req, 400, &e),
        },
        (&Method::Post, "/api/chat") => match read_json_body::<ChatApiRequest>(&mut req) {
            Ok(body) => handle_chat(req, state, body),
            Err(e) => respond_error(req, 400, &e),
        },
        (&Method::Post, "/api/repair") => match read_json_body::<RepairApiRequest>(&mut req) {
            Ok(body) => handle_repair(req, state, body),
            Err(e) => respond_error(req, 400, &e),
        },
        _ => {
            let msg = format!("Route not found: {} {path}", req.method());
            respond_error(req, 404, &msg);
        }
    }
}

fn handle_chat(req: Request, state: &WorkbenchState, body: ChatApiRequest) {
    let mut messages = body.messages;
    if let Some(sys) = body.system.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if !messages.iter().any(|m| m.role == "system") {
            messages.insert(
                0,
                ChatMessage {
                    role: "system".to_string(),
                    content: sys.to_string(),
                },
            );
        }
    }
    if messages.is_empty() {
        if let Some(prompt) = body.prompt.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            messages.push(ChatMessage {
                role: "user".to_string(),
                content: prompt.to_string(),
            });
        }
    }
    if messages.is_empty() {
        respond_error(req, 400, "Request must include `messages` or non-empty `prompt`.");
        return;
    }

    let llm_req = ChatCompletionRequest {
        model: state.model_name.clone(),
        messages,
        temperature: body.temperature.clamp(0.0, 2.0),
        max_tokens: body.max_tokens.clamp(1, 8192),
        seed: body.seed,
        top_logprobs: 20,
    };

    let completion = match state.client.chat_completion(&llm_req) {
        Ok(c) => c,
        Err(e) => {
            respond_error(req, 502, &e);
            return;
        }
    };

    let verification = if body.auto_verify {
        rust_verifier::extract_rust_code(&completion.content)
            .and_then(|code| rust_verifier::verify_rust_source(&code).ok())
    } else {
        None
    };

    let gpu_stats = state.sample_live_gpu();
    let task_id = body
        .task_id
        .unwrap_or_else(|| state.next_task_id("chat"));

    let trace = TraceRecord::build(TraceBuildParams {
        experiment_id: &state.experiment_id,
        model: &state.model_name,
        quantization: &state.quantization,
        backend: "llama.cpp-cuda",
        seed: body.seed,
        task_id: &task_id,
        timings: &completion.timings,
        entropy: &completion.entropy,
        gpu: &gpu_stats,
        verification: verification.as_ref(),
    });

    let _ = state.trace_logger.append(&trace);

    let payload = json!({
        "content": completion.content,
        "entropy": completion.entropy,
        "timings": completion.timings,
        "gpu": gpu_stats,
        "verification": verification,
        "trace": trace,
    });
    respond_json(req, 200, &payload);
}

fn handle_repair(req: Request, state: &WorkbenchState, body: RepairApiRequest) {
    let source = rust_verifier::extract_rust_code(&body.code)
        .unwrap_or_else(|| body.code.trim().to_string());
    if source.is_empty() {
        respond_error(req, 400, "Empty Rust code supplied to /api/repair.");
        return;
    }

    let initial_verification = match rust_verifier::verify_rust_source(&source) {
        Ok(v) => v,
        Err(e) => {
            respond_error(req, 500, &e);
            return;
        }
    };

    let feedback = body
        .diagnostics
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .unwrap_or_else(|| {
            if initial_verification.repair_feedback.is_empty() {
                "Code compiled, but refine for idiomatic clippy-clean Rust 2021.".to_string()
            } else {
                initial_verification.repair_feedback.clone()
            }
        });

    let repair_prompt = rust_verifier::format_repair_prompt(
        body.original_prompt.as_deref(),
        &source,
        &feedback,
    );

    let llm_req = ChatCompletionRequest {
        model: state.model_name.clone(),
        messages: vec![
            ChatMessage {
                role: "system".to_string(),
                content: "You are a Rust 2021 compiler repair specialist. Fix all borrow-checker, \
                          type, lifetime, and clippy issues using strictly safe Rust."
                    .to_string(),
            },
            ChatMessage {
                role: "user".to_string(),
                content: repair_prompt,
            },
        ],
        temperature: 0.15,
        max_tokens: body.max_tokens.clamp(64, 8192),
        seed: body.seed,
        top_logprobs: 20,
    };

    let completion = match state.client.chat_completion(&llm_req) {
        Ok(c) => c,
        Err(e) => {
            respond_error(req, 502, &e);
            return;
        }
    };

    let repaired_code = rust_verifier::extract_rust_code(&completion.content)
        .unwrap_or_else(|| completion.content.trim().to_string());

    let verification = rust_verifier::verify_rust_source(&repaired_code).ok();
    let gpu_stats = state.sample_live_gpu();
    let task_id = body
        .task_id
        .unwrap_or_else(|| state.next_task_id("repair"));

    let trace = TraceRecord::build(TraceBuildParams {
        experiment_id: &state.experiment_id,
        model: &state.model_name,
        quantization: &state.quantization,
        backend: "llama.cpp-cuda",
        seed: body.seed,
        task_id: &task_id,
        timings: &completion.timings,
        entropy: &completion.entropy,
        gpu: &gpu_stats,
        verification: verification.as_ref(),
    });

    let _ = state.trace_logger.append(&trace);

    let payload = json!({
        "content": completion.content,
        "repaired_code": repaired_code,
        "entropy": completion.entropy,
        "timings": completion.timings,
        "gpu": gpu_stats,
        "initial_verification": initial_verification,
        "verification": verification,
        "trace": trace,
    });
    respond_json(req, 200, &payload);
}

fn read_json_body<T: for<'de> Deserialize<'de>>(req: &mut Request) -> Result<T, String> {
    let mut buf = Vec::new();
    let mut limited = req.as_reader().take((MAX_BODY_BYTES + 1) as u64);
    limited
        .read_to_end(&mut buf)
        .map_err(|e| format!("Failed to read HTTP body: {e}"))?;
    if buf.len() > MAX_BODY_BYTES {
        return Err("Request payload exceeds 2 MiB limit.".to_string());
    }
    serde_json::from_slice(&buf).map_err(|e| format!("Invalid JSON payload: {e}"))
}

fn respond_json<T: serde::Serialize>(req: Request, status: u16, value: &T) {
    let body = serde_json::to_string(value)
        .unwrap_or_else(|_| r#"{"error":"serialization failed"}"#.to_string());
    let mut resp = Response::from_string(body).with_status_code(StatusCode(status));
    add_header(&mut resp, "Content-Type", "application/json; charset=utf-8");
    add_header(&mut resp, "Cache-Control", "no-store");
    let _ = req.respond(resp);
}

fn respond_error(req: Request, status: u16, msg: &str) {
    let body: Value = json!({ "error": msg });
    respond_json(req, status, &body);
}

fn add_header<R: Read>(resp: &mut Response<R>, name: &str, value: &str) {
    if let Ok(hdr) = Header::from_bytes(name.as_bytes(), value.as_bytes()) {
        resp.add_header(hdr);
    }
}

fn parse_query_usize(query: &str, key: &str) -> Option<usize> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key {
                return v.parse::<usize>().ok();
            }
        }
    }
    None
}
