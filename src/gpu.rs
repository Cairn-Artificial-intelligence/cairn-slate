use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::process::Command;

/// Spillover threshold (MiB) separating true full-GPU residency from Windows
/// Shared GPU Memory paging over PCIe.
pub const SHARED_SPILLOVER_THRESHOLD_MIB: f64 = 128.0;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuTelemetry {
    pub gpu_name: String,
    pub available: bool,
    pub dedicated_vram_mib: f64,
    pub total_vram_mib: f64,
    pub shared_gpu_mib: f64,
    pub shared_delta_mib: f64,
    pub true_full_gpu: bool,
}

impl GpuTelemetry {
    pub fn unavailable() -> Self {
        Self {
            gpu_name: "Unavailable (no CUDA GPU detected)".to_string(),
            available: false,
            dedicated_vram_mib: 0.0,
            total_vram_mib: 0.0,
            shared_gpu_mib: 0.0,
            shared_delta_mib: 0.0,
            true_full_gpu: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct NvidiaSmiReading {
    pub gpu_name: String,
    pub dedicated_vram_mib: f64,
    pub total_vram_mib: f64,
}

/// Samples live GPU VRAM via `nvidia-smi` and Windows Shared GPU Memory via
/// `\GPU Adapter Memory(*)\Shared Usage` (correlating the discrete adapter via
/// `\Dedicated Usage`).
///
/// Pass `baseline_shared_mib` captured before model loading so
/// `shared_delta_mib = (shared_gpu_mib - baseline).max(0.0)` measures exact
/// model-induced spillover (`shared_delta_mib < 128.0 => true_full_gpu = true`).
pub fn sample_gpu(baseline_shared_mib: Option<f64>) -> GpuTelemetry {
    let smi = query_nvidia_smi();
    let shared_gpu_mib = query_windows_shared_gpu_mib().unwrap_or(0.0);

    let Some(smi) = smi else {
        return GpuTelemetry {
            shared_gpu_mib: round2(shared_gpu_mib),
            ..GpuTelemetry::unavailable()
        };
    };

    let shared_delta_mib = match baseline_shared_mib {
        Some(base) => (shared_gpu_mib - base).max(0.0),
        None => shared_gpu_mib,
    };

    let true_full_gpu = shared_delta_mib < SHARED_SPILLOVER_THRESHOLD_MIB;

    GpuTelemetry {
        gpu_name: smi.gpu_name,
        available: true,
        dedicated_vram_mib: round2(smi.dedicated_vram_mib),
        total_vram_mib: round2(smi.total_vram_mib),
        shared_gpu_mib: round2(shared_gpu_mib),
        shared_delta_mib: round2(shared_delta_mib),
        true_full_gpu,
    }
}

fn query_nvidia_smi() -> Option<NvidiaSmiReading> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;

    if !output.status.success() {
        return None;
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_nvidia_smi_csv(&stdout)
}

/// Parses the first GPU row from `nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader,nounits`.
pub fn parse_nvidia_smi_csv(stdout: &str) -> Option<NvidiaSmiReading> {
    let line = stdout.lines().map(str::trim).find(|l| !l.is_empty())?;
    let mut parts = line.split(',').map(str::trim);
    let gpu_name = parts.next()?.to_string();
    let dedicated_vram_mib = parts.next()?.parse::<f64>().ok()?;
    let total_vram_mib = parts.next()?.parse::<f64>().ok()?;

    Some(NvidiaSmiReading {
        gpu_name,
        dedicated_vram_mib,
        total_vram_mib,
    })
}

#[cfg(target_os = "windows")]
fn query_windows_shared_gpu_mib() -> Option<f64> {
    let script = concat!(
        "$s = (Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage',",
        "'\\GPU Adapter Memory(*)\\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples; ",
        "if ($s) { $s | ForEach-Object { \"{0}|{1}\" -f $_.Path, [double]$_.CookedValue } }"
    );

    let output = Command::new("powershell.exe")
        .args(["-NoProfile", "-NonInteractive", "-Command", script])
        .output()
        .ok()?;

    if !output.status.success() {
        return None;
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_windows_gpu_counters(&stdout)
}

#[cfg(not(target_os = "windows"))]
fn query_windows_shared_gpu_mib() -> Option<f64> {
    Some(0.0)
}

/// Parses `Path|CookedValue` lines emitted by PowerShell `Get-Counter` for
/// `\GPU Adapter Memory(*)\Dedicated Usage` and `\Shared Usage`.
///
/// Picks the discrete adapter (the LUID with the largest non-zero Dedicated
/// Usage) so integrated GPU shared memory does not pollute discrete VRAM
/// spillover detection.
pub fn parse_windows_gpu_counters(stdout: &str) -> Option<f64> {
    #[derive(Default)]
    struct AdapterMem {
        dedicated_bytes: f64,
        shared_bytes: f64,
    }

    let mut adapters: HashMap<String, AdapterMem> = HashMap::new();

    for line in stdout.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let Some((path, raw_val)) = line.rsplit_once('|') else {
            continue;
        };
        let Ok(bytes) = raw_val.trim().parse::<f64>() else {
            continue;
        };
        if !bytes.is_finite() || bytes < 0.0 {
            continue;
        }

        let lower = path.to_ascii_lowercase();
        let Some(open_paren) = lower.find("gpu adapter memory(") else {
            continue;
        };
        let after = &lower[open_paren + "gpu adapter memory(".len()..];
        let Some(close_paren) = after.find(')') else {
            continue;
        };
        let adapter_key = after[..close_paren].to_string();

        let entry = adapters.entry(adapter_key).or_default();
        if lower.ends_with("\\dedicated usage") {
            entry.dedicated_bytes = bytes;
        } else if lower.ends_with("\\shared usage") {
            entry.shared_bytes = bytes;
        }
    }

    if adapters.is_empty() {
        return None;
    }

    // Prefer the adapter holding active dedicated VRAM (discrete CUDA GPU).
    let best_discrete = adapters
        .values()
        .filter(|a| a.dedicated_bytes > 0.0)
        .max_by(|a, b| a.dedicated_bytes.total_cmp(&b.dedicated_bytes));

    let shared_bytes = match best_discrete {
        Some(adapter) => adapter.shared_bytes,
        None => adapters
            .values()
            .map(|a| a.shared_bytes)
            .fold(0.0_f64, f64::max),
    };

    Some(shared_bytes / (1024.0 * 1024.0))
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nvidia_smi_output() {
        let sample = "NVIDIA GeForce RTX 3050 Laptop GPU, 784, 4096\n";
        let reading = parse_nvidia_smi_csv(sample).expect("valid nvidia-smi line");
        assert_eq!(reading.gpu_name, "NVIDIA GeForce RTX 3050 Laptop GPU");
        assert!((reading.dedicated_vram_mib - 784.0).abs() < 1e-6);
        assert!((reading.total_vram_mib - 4096.0).abs() < 1e-6);
    }

    #[test]
    fn isolates_discrete_gpu_shared_memory_from_igpu() {
        let sample = "\
\\\\desktop-host\\gpu adapter memory(luid_0x00000000_0x0001225c_phys_0)\\dedicated usage|0\n\
\\\\desktop-host\\gpu adapter memory(luid_0x00000000_0x00012719_phys_0)\\dedicated usage|828256256\n\
\\\\desktop-host\\gpu adapter memory(luid_0x00000000_0x0001225c_phys_0)\\shared usage|467001344\n\
\\\\desktop-host\\gpu adapter memory(luid_0x00000000_0x00012719_phys_0)\\shared usage|40329216\n";

        let shared_mib = parse_windows_gpu_counters(sample).expect("parsed shared usage");
        // Discrete GPU has 40,329,216 bytes = 38.46 MiB, NOT the iGPU's 445 MiB.
        assert!((shared_mib - 38.4609375).abs() < 1e-3);
    }
}
