use cairn_slate::llama::{allocate_ephemeral_port, LlamaClient};
use cairn_slate::rust_verifier::detect_toolchain_versions;
use cairn_slate::server::{run_workbench_server, WorkbenchState};
use cairn_slate::trace::TraceLogger;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use tempfile::TempDir;
use tiny_http::{Header, Response, Server};

/// Spawns a lightweight mock OpenAI-compatible `llama-server` on an ephemeral
/// port returning real `logprobs`, `timings`, and a clean Rust code block.
fn spawn_mock_llama_server(
    response_content: String,
    shutdown: Arc<AtomicBool>,
) -> (u16, thread::JoinHandle<()>) {
    let port = allocate_ephemeral_port().expect("ephemeral mock port");
    let server = Server::http(format!("127.0.0.1:{port}")).expect("bind mock llama");

    let handle = thread::spawn(move || {
        while !shutdown.load(Ordering::Relaxed) {
            match server.recv_timeout(Duration::from_millis(50)) {
                Ok(Some(req)) => {
                    let url = req.url().to_string();
                    if url == "/health" {
                        let resp = Response::from_string(r#"{"status":"ok"}"#).with_header(
                            Header::from_bytes("Content-Type", "application/json").unwrap(),
                        );
                        let _ = req.respond(resp);
                    } else if url == "/v1/chat/completions" {
                        let body = json!({
                            "choices": [{
                                "message": {
                                    "role": "assistant",
                                    "content": response_content,
                                },
                                "logprobs": {
                                    "content": [
                                        {
                                            "token": "pub",
                                            "logprob": -0.02,
                                            "top_logprobs": [
                                                { "token": "pub", "logprob": -0.02 },
                                                { "token": "fn", "logprob": -3.92 }
                                            ]
                                        },
                                        {
                                            "token": " fn",
                                            "logprob": -std::f64::consts::LN_2,
                                            "top_logprobs": [
                                                { "token": " fn", "logprob": -std::f64::consts::LN_2 },
                                                { "token": " struct", "logprob": -std::f64::consts::LN_2 }
                                            ]
                                        }
                                    ]
                                }
                            }],
                            "timings": {
                                "predicted_n": 24,
                                "prompt_n": 14,
                                "predicted_per_second": 52.5,
                                "prompt_per_second": 320.0,
                                "predicted_ms": 457.1,
                                "prompt_ms": 43.7
                            }
                        });
                        let resp = Response::from_string(body.to_string()).with_header(
                            Header::from_bytes("Content-Type", "application/json").unwrap(),
                        );
                        let _ = req.respond(resp);
                    }
                }
                Ok(None) => {}
                Err(_) => break,
            }
        }
    });

    (port, handle)
}

#[test]
fn end_to_end_workbench_http_api_verify_chat_repair_and_traces() {
    let tmp = TempDir::new().expect("tempdir");
    let trace_path = tmp.path().join("traces.jsonl");

    let shutdown = Arc::new(AtomicBool::new(false));
    let fixed_rust = "```rust\npub fn square(n: i32) -> i32 {\n    n * n\n}\n```".to_string();
    let (mock_port, mock_thread) =
        spawn_mock_llama_server(fixed_rust, Arc::clone(&shutdown));

    let wb_port = allocate_ephemeral_port().expect("workbench port");
    let state = Arc::new(WorkbenchState {
        model_name: "motif-rust-3b-Q6_K.gguf".to_string(),
        model_path: PathBuf::from("motif-rust-3b-Q6_K.gguf"),
        quantization: "Q6_K".to_string(),
        ctx_size: 8192,
        kv_type: "q8_0".to_string(),
        ngram_enabled: true,
        experiment_id: "integration-test".to_string(),
        llama_server_path: PathBuf::from("mock-llama-server"),
        toolchain: detect_toolchain_versions(),
        baseline_shared_mib: 0.0,
        client: LlamaClient::new(format!("http://127.0.0.1:{mock_port}")),
        trace_logger: TraceLogger::new(trace_path),
        task_counter: AtomicUsize::new(0),
    });

    let wb_shutdown = Arc::clone(&shutdown);
    let wb_thread = thread::spawn(move || {
        let _ = run_workbench_server(&format!("127.0.0.1:{wb_port}"), state, wb_shutdown);
    });

    let base = format!("http://127.0.0.1:{wb_port}");
    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(15))
        .build();

    // Wait briefly for server socket to be ready
    for _ in 0..40 {
        if agent.get(&format!("{base}/api/health")).call().is_ok() {
            break;
        }
        thread::sleep(Duration::from_millis(25));
    }

    // 1. Embedded HTML Workbench UI
    let html = agent
        .get(&format!("{base}/"))
        .call()
        .expect("GET /")
        .into_string()
        .expect("html body");
    assert!(html.contains("Cairn Slate"));
    assert!(html.contains(r#"<meta name="color-scheme" content="light dark">"#));
    assert!(html.contains("overscroll-behavior: contain"));

    // 2. POST /api/verify on failing borrow-checker code (E0382)
    let verify_resp: Value = serde_json::from_str(
        &agent
            .post(&format!("{base}/api/verify"))
            .set("Content-Type", "application/json")
            .send_string(
                &json!({
                    "code": "pub fn broken() -> usize { let s = String::from(\"x\"); let _a = s; s.len() }"
                })
                .to_string(),
            )
            .expect("POST /api/verify")
            .into_string()
            .expect("verify text"),
    )
    .expect("verify json");
    assert_eq!(verify_resp["compiled"], Value::Bool(false));
    assert!(verify_resp["borrow_checker_codes"]
        .as_array()
        .expect("codes array")
        .iter()
        .any(|c| c == "E0382"));

    // 3. POST /api/chat -> entropy + auto-verify + cairn.trace.v1 logging
    let chat_resp: Value = serde_json::from_str(
        &agent
            .post(&format!("{base}/api/chat"))
            .set("Content-Type", "application/json")
            .send_string(
                &json!({
                    "prompt": "Write a safe Rust function square(n: i32) -> i32",
                    "auto_verify": true
                })
                .to_string(),
            )
            .expect("POST /api/chat")
            .into_string()
            .expect("chat text"),
    )
    .expect("chat json");
    assert_eq!(chat_resp["entropy"]["fork_count"], json!(1));
    assert_eq!(chat_resp["verification"]["compiled"], Value::Bool(true));
    assert_eq!(chat_resp["verification"]["clippy_clean"], Value::Bool(true));
    assert_eq!(chat_resp["trace"]["schema"], json!("cairn.trace.v1"));

    // 4. POST /api/repair -> re-verifies repaired code automatically
    let repair_resp: Value = serde_json::from_str(
        &agent
            .post(&format!("{base}/api/repair"))
            .set("Content-Type", "application/json")
            .send_string(
                &json!({
                    "code": "pub fn broken() -> usize { let s = String::from(\"x\"); let _a = s; s.len() }"
                })
                .to_string(),
            )
            .expect("POST /api/repair")
            .into_string()
            .expect("repair text"),
    )
    .expect("repair json");
    assert_eq!(
        repair_resp["initial_verification"]["compiled"],
        Value::Bool(false)
    );
    assert_eq!(repair_resp["verification"]["compiled"], Value::Bool(true));
    assert_eq!(repair_resp["verification"]["passed"], Value::Bool(true));

    // 5. GET /api/traces -> 2 recorded cairn.trace.v1 entries
    let traces_resp: Value = serde_json::from_str(
        &agent
            .get(&format!("{base}/api/traces?limit=10"))
            .call()
            .expect("GET /api/traces")
            .into_string()
            .expect("traces text"),
    )
    .expect("traces json");
    assert_eq!(traces_resp["count"], json!(2));

    shutdown.store(true, Ordering::Relaxed);
    let _ = wb_thread.join();
    let _ = mock_thread.join();
}
