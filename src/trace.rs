use crate::entropy::EntropySummary;
use crate::gpu::GpuTelemetry;
use crate::llama::InferenceTimings;
use crate::rust_verifier::VerificationResult;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

/// Unified Cairn telemetry JSONL schema identifier.
pub const TRACE_SCHEMA_V1: &str = "cairn.trace.v1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceMetrics {
    pub compiled: Option<bool>,
    pub passed: Option<bool>,
    pub generated_tokens: usize,
    pub decode_tps: f64,
    pub mean_entropy: f64,
    pub p80_entropy: f64,
    pub max_entropy: f64,
    pub fork_count: usize,
    pub dedicated_vram_mib: f64,
    pub shared_gpu_mib: f64,
    pub shared_delta_mib: f64,
    pub true_full_gpu: bool,
    pub clippy_clean: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceRecord {
    pub schema: String,
    pub timestamp: String,
    pub experiment_id: String,
    pub model: String,
    pub quantization: String,
    pub backend: String,
    pub device: String,
    pub seed: u64,
    pub task_id: String,
    pub metrics: TraceMetrics,
}

pub struct TraceBuildParams<'a> {
    pub experiment_id: &'a str,
    pub model: &'a str,
    pub quantization: &'a str,
    pub backend: &'a str,
    pub seed: u64,
    pub task_id: &'a str,
    pub timings: &'a InferenceTimings,
    pub entropy: &'a EntropySummary,
    pub gpu: &'a GpuTelemetry,
    pub verification: Option<&'a VerificationResult>,
}

impl TraceRecord {
    pub fn build(params: TraceBuildParams<'_>) -> Self {
        let (compiled, passed, clippy_clean) = match params.verification {
            Some(v) => (Some(v.compiled), Some(v.passed), Some(v.clippy_clean)),
            None => (None, None, None),
        };

        Self {
            schema: TRACE_SCHEMA_V1.to_string(),
            timestamp: Utc::now().to_rfc3339(),
            experiment_id: params.experiment_id.to_string(),
            model: params.model.to_string(),
            quantization: params.quantization.to_string(),
            backend: params.backend.to_string(),
            device: params.gpu.gpu_name.clone(),
            seed: params.seed,
            task_id: params.task_id.to_string(),
            metrics: TraceMetrics {
                compiled,
                passed,
                generated_tokens: params.timings.predicted_n,
                decode_tps: params.timings.predicted_per_second,
                mean_entropy: params.entropy.mean_entropy,
                p80_entropy: params.entropy.p80_entropy,
                max_entropy: params.entropy.max_entropy,
                fork_count: params.entropy.fork_count,
                dedicated_vram_mib: params.gpu.dedicated_vram_mib,
                shared_gpu_mib: params.gpu.shared_gpu_mib,
                shared_delta_mib: params.gpu.shared_delta_mib,
                true_full_gpu: params.gpu.true_full_gpu,
                clippy_clean,
            },
        }
    }
}

/// Append-only JSONL logger for `cairn.trace.v1` telemetry records.
#[derive(Debug, Clone)]
pub struct TraceLogger {
    path: PathBuf,
}

impl TraceLogger {
    pub fn new(path: PathBuf) -> Self {
        Self { path }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn append(&self, record: &TraceRecord) -> io::Result<()> {
        if let Some(parent) = self.path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }

        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;

        let line = serde_json::to_string(record)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        writeln!(file, "{line}")?;
        file.flush()
    }

    /// Reads up to `limit` most recent records in reverse-chronological order
    /// (newest first).
    pub fn read_recent(&self, limit: usize) -> io::Result<Vec<TraceRecord>> {
        if !self.path.is_file() {
            return Ok(Vec::new());
        }

        let file = fs::File::open(&self.path)?;
        let reader = BufReader::new(file);
        let mut records = Vec::new();

        for line in reader.lines() {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(rec) = serde_json::from_str::<TraceRecord>(trimmed) {
                records.push(rec);
            }
        }

        records.reverse();
        records.truncate(limit);
        Ok(records)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn jsonl_round_trip_preserves_cairn_trace_v1_schema() {
        let tmp = TempDir::new().expect("tempdir");
        let trace_path = tmp.path().join("traces.jsonl");
        let logger = TraceLogger::new(trace_path);

        let gpu = GpuTelemetry {
            gpu_name: "NVIDIA GeForce RTX 3050 Laptop GPU".into(),
            available: true,
            dedicated_vram_mib: 3120.5,
            total_vram_mib: 4096.0,
            shared_gpu_mib: 42.0,
            shared_delta_mib: 3.5,
            true_full_gpu: true,
        };

        let timings = InferenceTimings {
            predicted_n: 128,
            prompt_n: 36,
            predicted_per_second: 51.4,
            prompt_per_second: 410.0,
            predicted_ms: 2490.0,
            prompt_ms: 87.8,
            wall_ms: 2600,
        };

        let entropy = EntropySummary {
            tokens: Vec::new(),
            mean_entropy: 0.215,
            p80_entropy: 0.412,
            max_entropy: 1.12,
            fork_threshold: 0.412,
            fork_count: 26,
        };

        let rec = TraceRecord::build(TraceBuildParams {
            experiment_id: "cairn-test",
            model: "motif-rust-3b-Q6_K.gguf",
            quantization: "Q6_K",
            backend: "llama.cpp-cuda",
            seed: 42,
            task_id: "borrow-fix-01",
            timings: &timings,
            entropy: &entropy,
            gpu: &gpu,
            verification: None,
        });

        logger.append(&rec).expect("append trace");
        let loaded = logger.read_recent(10).expect("read traces");
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].schema, "cairn.trace.v1");
        assert_eq!(loaded[0].model, "motif-rust-3b-Q6_K.gguf");
        assert_eq!(loaded[0].quantization, "Q6_K");
        assert_eq!(loaded[0].metrics.generated_tokens, 128);
        assert!(loaded[0].metrics.true_full_gpu);
        assert!((loaded[0].metrics.mean_entropy - 0.215).abs() < 1e-6);

        // Verify all required schema keys exist in serialized JSON.
        let raw_line = fs::read_to_string(logger.path()).expect("read file");
        let val: serde_json::Value = serde_json::from_str(raw_line.trim()).expect("valid json");
        for key in [
            "schema",
            "experiment_id",
            "model",
            "quantization",
            "backend",
            "device",
            "seed",
            "task_id",
            "metrics",
        ] {
            assert!(val.get(key).is_some(), "missing top-level key `{key}`");
        }
        let metrics = val.get("metrics").expect("metrics obj");
        for mkey in [
            "compiled",
            "passed",
            "generated_tokens",
            "decode_tps",
            "mean_entropy",
            "dedicated_vram_mib",
            "shared_gpu_mib",
            "true_full_gpu",
            "clippy_clean",
        ] {
            assert!(metrics.get(mkey).is_some(), "missing metric key `{mkey}`");
        }
    }
}
