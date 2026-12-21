use crate::entropy::{self, EntropySummary};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::env;
use std::io::{BufRead, BufReader};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

/// Default Cairn local `llama-server.exe` path on Windows reference hardware.
pub const DEFAULT_WINDOWS_LLAMA_SERVER: &str =
    r"c:\WorkSpace\LLM\tools\llama-cpp-b13559\llama-server.exe";

/// Default Cairn RTX 3050m 4 GB context length.
pub const DEFAULT_CTX_SIZE: u32 = 8192;

/// Default Cairn quantized KV cache type for 4 GB VRAM residency.
pub const DEFAULT_KV_TYPE: &str = "q8_0";

#[derive(Debug, Clone)]
pub struct LlamaServerConfig {
    pub model_path: PathBuf,
    pub llama_server_bin: Option<PathBuf>,
    pub host: String,
    pub port: u16,
    pub ctx_size: u32,
    pub kv_type: String,
    pub enable_ngram: bool,
    pub startup_timeout_secs: u64,
}

impl LlamaServerConfig {
    pub fn for_model(model_path: PathBuf) -> Self {
        Self {
            model_path,
            llama_server_bin: None,
            host: "127.0.0.1".to_string(),
            port: 0,
            ctx_size: DEFAULT_CTX_SIZE,
            kv_type: DEFAULT_KV_TYPE.to_string(),
            enable_ngram: true,
            startup_timeout_secs: 120,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub temperature: f64,
    pub max_tokens: u32,
    pub seed: u64,
    pub top_logprobs: u32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct InferenceTimings {
    pub predicted_n: usize,
    pub prompt_n: usize,
    pub predicted_per_second: f64,
    pub prompt_per_second: f64,
    pub predicted_ms: f64,
    pub prompt_ms: f64,
    pub wall_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionResponse {
    pub content: String,
    pub entropy: EntropySummary,
    pub timings: InferenceTimings,
}

/// Auto-discovers `llama-server` executable in priority order:
/// 1. Explicit `--llama-server` path
/// 2. `LLAMA_SERVER_BIN` environment variable
/// 3. Cairn default `c:\WorkSpace\LLM\tools\llama-cpp-b13559\llama-server.exe`
/// 4. `llama-server.exe` / `llama-server` on `PATH`
pub fn discover_llama_server(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Some(p.to_path_buf());
        }
    }

    if let Ok(env_path) = env::var("LLAMA_SERVER_BIN") {
        let p = PathBuf::from(env_path);
        if p.is_file() {
            return Some(p);
        }
    }

    let default_win = PathBuf::from(DEFAULT_WINDOWS_LLAMA_SERVER);
    if default_win.is_file() {
        return Some(default_win);
    }

    let bin_name = if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    };

    if let Ok(path_var) = env::var("PATH") {
        for dir in env::split_paths(&path_var) {
            let candidate = dir.join(bin_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    None
}

/// Queries `llama-server --version` if available.
pub fn llama_server_version(bin: &Path) -> Option<String> {
    let output = Command::new(bin).arg("--version").output().ok()?;
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    combined
        .lines()
        .map(str::trim)
        .find(|l| l.starts_with("version:") || l.contains("build"))
        .map(ToString::to_string)
        .or_else(|| {
            combined
                .lines()
                .map(str::trim)
                .find(|l| !l.is_empty())
                .map(ToString::to_string)
        })
}

/// Builds Cairn's verified RTX 3050m 4 GB VRAM argument vector for `llama-server`.
pub fn build_server_args(cfg: &LlamaServerConfig) -> Vec<String> {
    let mut args = vec![
        "-m".to_string(),
        cfg.model_path.to_string_lossy().into_owned(),
        "--host".to_string(),
        cfg.host.clone(),
        "--port".to_string(),
        cfg.port.to_string(),
        "-ngl".to_string(),
        "99".to_string(),
        "-c".to_string(),
        cfg.ctx_size.to_string(),
        "-np".to_string(),
        "1".to_string(),
        "-b".to_string(),
        "128".to_string(),
        "-ub".to_string(),
        "64".to_string(),
        "-fa".to_string(),
        "on".to_string(),
        "-ctk".to_string(),
        cfg.kv_type.clone(),
        "-ctv".to_string(),
        cfg.kv_type.clone(),
        "--jinja".to_string(),
    ];

    if cfg.enable_ngram {
        args.extend([
            "--spec-type".to_string(),
            "ngram-simple".to_string(),
            "--spec-ngram-simple-size-n".to_string(),
            "4".to_string(),
            "--spec-ngram-simple-size-m".to_string(),
            "16".to_string(),
        ]);
    }

    args
}

/// Infers quantization label (e.g. `Q6_K`, `Q4_K_M`, `Q8_0`) from a GGUF filename.
pub fn infer_quantization(model_path: &Path) -> String {
    let name = model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_ascii_uppercase();

    const KNOWN_QUANTS: &[&str] = &[
        "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q5_0", "Q4_K_M", "Q4_K_S", "Q4_0", "Q3_K_L",
        "Q3_K_M", "Q3_K_S", "Q2_K", "IQ4_XS", "IQ4_NL", "IQ3_M", "IQ3_S", "IQ3_XS", "IQ3_XXS",
        "IQ2_XXS", "BF16", "F16", "F32",
    ];

    for q in KNOWN_QUANTS {
        if name.contains(q) {
            return (*q).to_string();
        }
    }

    "UNKNOWN".to_string()
}

/// Allocates a free ephemeral TCP port on `127.0.0.1`.
pub fn allocate_ephemeral_port() -> Result<u16, String> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|e| format!("Failed to allocate local port for llama-server: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("Failed to read ephemeral port: {e}"))?
        .port();
    Ok(port)
}

/// Managed `llama-server` child process handle with automatic cleanup on `Drop`.
pub struct LlamaServerHandle {
    child: Child,
    base_url: String,
    bin_path: PathBuf,
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
}

impl LlamaServerHandle {
    /// Spawns `llama-server` and waits until `GET /health` reports ready (`200 OK`).
    pub fn spawn(mut cfg: LlamaServerConfig) -> Result<Self, String> {
        if !cfg.model_path.is_file() {
            return Err(format!(
                "GGUF model file not found: {}",
                cfg.model_path.display()
            ));
        }

        let bin_path = discover_llama_server(cfg.llama_server_bin.as_deref()).ok_or_else(|| {
            format!(
                "Could not locate `llama-server`. Pass `--llama-server <path>`, set `LLAMA_SERVER_BIN`, \
                 or place it at `{DEFAULT_WINDOWS_LLAMA_SERVER}`."
            )
        })?;

        if cfg.port == 0 {
            cfg.port = allocate_ephemeral_port()?;
        }

        let args = build_server_args(&cfg);
        let mut child = Command::new(&bin_path)
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("Failed to launch `{}`: {e}", bin_path.display()))?;

        let stderr_tail = Arc::new(Mutex::new(VecDeque::with_capacity(40)));
        if let Some(stderr) = child.stderr.take() {
            let tail_clone = Arc::clone(&stderr_tail);
            thread::spawn(move || {
                let reader = BufReader::new(stderr);
                for line in reader.lines().map_while(Result::ok) {
                    if let Ok(mut buf) = tail_clone.lock() {
                        if buf.len() >= 40 {
                            buf.pop_front();
                        }
                        buf.push_back(line);
                    }
                }
            });
        }

        let base_url = format!("http://{}:{}", cfg.host, cfg.port);
        let mut handle = Self {
            child,
            base_url,
            bin_path,
            stderr_tail,
        };

        handle.wait_until_ready(Duration::from_secs(cfg.startup_timeout_secs))?;
        Ok(handle)
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn bin_path(&self) -> &Path {
        &self.bin_path
    }

    pub fn client(&self) -> LlamaClient {
        LlamaClient::new(self.base_url.clone())
    }

    fn recent_stderr(&self) -> String {
        self.stderr_tail
            .lock()
            .map(|buf| buf.iter().cloned().collect::<Vec<_>>().join("\n"))
            .unwrap_or_default()
    }

    fn wait_until_ready(&mut self, timeout: Duration) -> Result<(), String> {
        let deadline = Instant::now() + timeout;
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(2))
            .timeout_read(Duration::from_secs(2))
            .build();
        let health_url = format!("{}/health", self.base_url);

        while Instant::now() < deadline {
            if let Ok(Some(status)) = self.child.try_wait() {
                let tail = self.recent_stderr();
                return Err(format!(
                    "llama-server exited prematurely with status {status}.\nRecent stderr:\n{tail}"
                ));
            }

            if let Ok(resp) = agent.get(&health_url).call() {
                if resp.status() == 200 {
                    return Ok(());
                }
            }

            thread::sleep(Duration::from_millis(250));
        }

        let tail = self.recent_stderr();
        Err(format!(
            "Timed out after {}s waiting for llama-server at {health_url}.\nRecent stderr:\n{tail}",
            timeout.as_secs()
        ))
    }
}

impl Drop for LlamaServerHandle {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// HTTP client for an OpenAI-compatible `llama-server` endpoint.
#[derive(Debug, Clone)]
pub struct LlamaClient {
    base_url: String,
    agent: ureq::Agent,
}

impl LlamaClient {
    pub fn new(base_url: String) -> Self {
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(10))
            .timeout_read(Duration::from_secs(300))
            .build();
        Self { base_url, agent }
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn is_healthy(&self) -> bool {
        let url = format!("{}/health", self.base_url);
        matches!(self.agent.get(&url).call(), Ok(r) if r.status() == 200)
    }

    /// Calls `/v1/chat/completions` with `logprobs: true` and `top_logprobs: 20`,
    /// parses exact Shannon entropy over token logprobs, and extracts decode/prompt timings.
    pub fn chat_completion(
        &self,
        req: &ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, String> {
        let url = format!("{}/v1/chat/completions", self.base_url);
        let payload = json!({
            "model": req.model,
            "messages": req.messages,
            "temperature": req.temperature,
            "max_tokens": req.max_tokens,
            "seed": req.seed,
            "logprobs": true,
            "top_logprobs": req.top_logprobs.max(1),
            "stream": false
        });

        let payload_str = serde_json::to_string(&payload)
            .map_err(|e| format!("Failed to serialize chat request: {e}"))?;

        let started = Instant::now();
        let resp = self
            .agent
            .post(&url)
            .set("Content-Type", "application/json")
            .send_string(&payload_str)
            .map_err(|e| format!("llama-server request failed: {e}"))?;
        let wall_ms = started.elapsed().as_millis() as u64;

        let body_text = resp
            .into_string()
            .map_err(|e| format!("Failed to read llama-server response body: {e}"))?;
        let body: Value = serde_json::from_str(&body_text)
            .map_err(|e| format!("Failed to parse llama-server JSON: {e}"))?;

        parse_chat_completion_json(&body, wall_ms)
    }
}

/// Parses a `/v1/chat/completions` JSON payload (including `logprobs` and
/// `llama.cpp` `timings`).
pub fn parse_chat_completion_json(
    body: &Value,
    wall_ms: u64,
) -> Result<ChatCompletionResponse, String> {
    let choice = body
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .ok_or_else(|| "llama-server response contained no choices".to_string())?;

    let message = choice.get("message").unwrap_or(&Value::Null);
    let content = message
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();

    let entropy = choice
        .get("logprobs")
        .map(entropy::analyze_openai_logprobs)
        .unwrap_or_else(EntropySummary::empty);

    let usage_completion = body
        .get("usage")
        .and_then(|u| u.get("completion_tokens"))
        .and_then(Value::as_u64)
        .map(|n| n as usize);
    let usage_prompt = body
        .get("usage")
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(Value::as_u64)
        .map(|n| n as usize);

    let timings_val = body.get("timings");
    let predicted_n = timings_val
        .and_then(|t| t.get("predicted_n"))
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .or(usage_completion)
        .unwrap_or(entropy.tokens.len());

    let prompt_n = timings_val
        .and_then(|t| t.get("prompt_n"))
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .or(usage_prompt)
        .unwrap_or(0);

    let predicted_ms = timings_val
        .and_then(|t| t.get("predicted_ms"))
        .and_then(Value::as_f64)
        .unwrap_or(wall_ms as f64);

    let prompt_ms = timings_val
        .and_then(|t| t.get("prompt_ms"))
        .and_then(Value::as_f64)
        .unwrap_or(0.0);

    let predicted_per_second = timings_val
        .and_then(|t| t.get("predicted_per_second"))
        .and_then(Value::as_f64)
        .unwrap_or_else(|| {
            if wall_ms > 0 && predicted_n > 0 {
                (predicted_n as f64) / ((wall_ms as f64) / 1000.0)
            } else {
                0.0
            }
        });

    let prompt_per_second = timings_val
        .and_then(|t| t.get("prompt_per_second"))
        .and_then(Value::as_f64)
        .unwrap_or(0.0);

    Ok(ChatCompletionResponse {
        content,
        entropy,
        timings: InferenceTimings {
            predicted_n,
            prompt_n,
            predicted_per_second: round2(predicted_per_second),
            prompt_per_second: round2(prompt_per_second),
            predicted_ms: round2(predicted_ms),
            prompt_ms: round2(prompt_ms),
            wall_ms,
        },
    })
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_verified_rtx3050m_args_with_ngram() {
        let mut cfg = LlamaServerConfig::for_model(PathBuf::from("motif-rust-3b-Q6_K.gguf"));
        cfg.port = 8089;
        let args = build_server_args(&cfg);

        assert_eq!(
            args,
            vec![
                "-m",
                "motif-rust-3b-Q6_K.gguf",
                "--host",
                "127.0.0.1",
                "--port",
                "8089",
                "-ngl",
                "99",
                "-c",
                "8192",
                "-np",
                "1",
                "-b",
                "128",
                "-ub",
                "64",
                "-fa",
                "on",
                "-ctk",
                "q8_0",
                "-ctv",
                "q8_0",
                "--jinja",
                "--spec-type",
                "ngram-simple",
                "--spec-ngram-simple-size-n",
                "4",
                "--spec-ngram-simple-size-m",
                "16",
            ]
        );
    }

    #[test]
    fn omits_ngram_flags_when_disabled() {
        let mut cfg = LlamaServerConfig::for_model(PathBuf::from("model.gguf"));
        cfg.port = 8090;
        cfg.ctx_size = 4096;
        cfg.kv_type = "q4_0".to_string();
        cfg.enable_ngram = false;

        let args = build_server_args(&cfg);
        assert!(!args.iter().any(|a| a == "--spec-type"));
        assert!(args.windows(2).any(|w| w == ["-c", "4096"]));
        assert!(args.windows(2).any(|w| w == ["-ctk", "q4_0"]));
        assert!(args.windows(2).any(|w| w == ["-ctv", "q4_0"]));
    }

    #[test]
    fn infers_quantization_from_gguf_filename() {
        assert_eq!(
            infer_quantization(Path::new("motif-rust-3b-Q6_K.gguf")),
            "Q6_K"
        );
        assert_eq!(
            infer_quantization(Path::new("qwen2.5-coder-3b-q4_k_m.gguf")),
            "Q4_K_M"
        );
    }

    #[test]
    fn parses_llama_server_response_with_timings_and_logprobs() {
        let neg_ln2 = -std::f64::consts::LN_2;
        let raw = json!({
            "choices": [{
                "message": { "role": "assistant", "content": "fn main() {}" },
                "logprobs": {
                    "content": [
                        {
                            "token": "fn",
                            "logprob": neg_ln2,
                            "top_logprobs": [
                                { "token": "fn", "logprob": neg_ln2 },
                                { "token": "pub", "logprob": neg_ln2 }
                            ]
                        }
                    ]
                }
            }],
            "timings": {
                "predicted_n": 42,
                "prompt_n": 18,
                "predicted_per_second": 48.25,
                "prompt_per_second": 312.5,
                "predicted_ms": 870.4,
                "prompt_ms": 57.6
            }
        });

        let parsed = parse_chat_completion_json(&raw, 930).expect("valid response");
        assert_eq!(parsed.content, "fn main() {}");
        assert_eq!(parsed.timings.predicted_n, 42);
        assert!((parsed.timings.predicted_per_second - 48.25).abs() < 1e-6);
        assert_eq!(parsed.entropy.fork_count, 1);
    }
}
