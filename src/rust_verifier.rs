use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::Instant;
use tempfile::TempDir;

const BORROW_CHECKER_CODES: &[&str] = &[
    "E0106", "E0373", "E0382", "E0499", "E0502", "E0503", "E0505", "E0506", "E0507", "E0515",
    "E0521", "E0594", "E0596", "E0597", "E0598", "E0621", "E0623", "E0716", "E0759",
];

const TYPE_TRAIT_CODES: &[&str] = &[
    "E0053", "E0061", "E0107", "E0277", "E0282", "E0283", "E0303", "E0308", "E0369", "E0412",
    "E0425", "E0432", "E0433", "E0599", "E0609", "E0614",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticCategory {
    BorrowChecker,
    TypeTrait,
    Clippy,
    Other,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnsafeFinding {
    pub line: usize,
    pub snippet: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompilerDiagnostic {
    pub level: String,
    pub code: Option<String>,
    pub category: DiagnosticCategory,
    pub message: String,
    pub line: Option<usize>,
    pub column: Option<usize>,
    pub rendered: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerificationResult {
    pub compiled: bool,
    pub passed: bool,
    pub clippy_clean: bool,
    pub unsafe_detected: bool,
    pub unsafe_findings: Vec<UnsafeFinding>,
    pub compiler_used: String,
    pub error_count: usize,
    pub warning_count: usize,
    pub borrow_checker_codes: Vec<String>,
    pub type_trait_codes: Vec<String>,
    pub clippy_codes: Vec<String>,
    pub diagnostics: Vec<CompilerDiagnostic>,
    pub repair_feedback: String,
    pub source_code: String,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolchainVersions {
    pub rustc: Option<String>,
    pub clippy_driver: Option<String>,
}

/// Queries installed `rustc` and `clippy-driver` version strings.
pub fn detect_toolchain_versions() -> ToolchainVersions {
    ToolchainVersions {
        rustc: run_version_cmd("rustc"),
        clippy_driver: run_version_cmd("clippy-driver"),
    }
}

fn run_version_cmd(bin: &str) -> Option<String> {
    let output = Command::new(bin).arg("--version").output().ok()?;
    if !output.status.success() {
        return None;
    }
    let line = String::from_utf8_lossy(&output.stdout)
        .lines()
        .next()?
        .trim()
        .to_string();
    if line.is_empty() {
        None
    } else {
        Some(line)
    }
}

/// Extracts the most substantive fenced ```rust / ```rs block from markdown or
/// assistant output. Returns `None` if no fenced Rust block is present.
pub fn extract_rust_code(text: &str) -> Option<String> {
    let mut blocks: Vec<String> = Vec::new();
    let mut in_rust_block = false;
    let mut current: Vec<&str> = Vec::new();

    for raw_line in text.lines() {
        let trimmed = raw_line.trim();
        if !in_rust_block {
            if let Some(after_ticks) = trimmed.strip_prefix("```") {
                let lang = after_ticks
                    .split(|c: char| c.is_whitespace() || c == ',')
                    .next()
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if lang == "rust" || lang == "rs" {
                    in_rust_block = true;
                    current.clear();
                }
            }
        } else if trimmed.starts_with("```") {
            let body = current.join("\n").trim().to_string();
            if !body.is_empty() {
                blocks.push(body);
            }
            in_rust_block = false;
            current.clear();
        } else {
            current.push(raw_line.trim_end_matches('\r'));
        }
    }

    if in_rust_block {
        let body = current.join("\n").trim().to_string();
        if !body.is_empty() {
            blocks.push(body);
        }
    }

    if blocks.is_empty() {
        return None;
    }

    // Prefer the longest block containing a function definition (`fn `).
    blocks
        .iter()
        .filter(|b| b.contains("fn "))
        .max_by_key(|b| b.len())
        .or_else(|| blocks.iter().max_by_key(|b| b.len()))
        .cloned()
}

/// Static anti-cheat detector for `unsafe` keyword tokens (`unsafe {`,
/// `unsafe fn`, `unsafe impl`, `unsafe trait`, `unsafe extern`), ignoring
/// comments, string literals, raw strings, and char literals.
pub fn detect_unsafe_usage(code: &str) -> Vec<UnsafeFinding> {
    let bytes = code.as_bytes();
    let len = bytes.len();
    let lines: Vec<&str> = code.lines().collect();

    let mut findings = Vec::new();
    let mut seen_lines = HashSet::new();

    let mut i = 0usize;
    let mut line = 1usize;

    while i < len {
        let b = bytes[i];

        if b == b'\n' {
            line += 1;
            i += 1;
            continue;
        }

        // Line comment: // ...
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }

        // Nested block comment: /* ... */
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            i += 2;
            let mut depth = 1usize;
            while i < len && depth > 0 {
                if bytes[i] == b'\n' {
                    line += 1;
                    i += 1;
                } else if bytes[i] == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && i + 1 < len && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            continue;
        }

        // Raw string literal: r"...", r#"..."#, br#"..."#, cr#"..."#
        if (b == b'r' || ((b == b'b' || b == b'c') && i + 1 < len && bytes[i + 1] == b'r'))
            && i + 1 < len
        {
            let r_pos = if b == b'r' { i } else { i + 1 };
            let mut j = r_pos + 1;
            let mut hashes = 0usize;
            while j < len && bytes[j] == b'#' {
                hashes += 1;
                j += 1;
            }
            if j < len && bytes[j] == b'"' {
                i = j + 1;
                while i < len {
                    if bytes[i] == b'\n' {
                        line += 1;
                        i += 1;
                        continue;
                    }
                    if bytes[i] == b'"' {
                        let mut matched = 0usize;
                        while matched < hashes
                            && i + 1 + matched < len
                            && bytes[i + 1 + matched] == b'#'
                        {
                            matched += 1;
                        }
                        if matched == hashes {
                            i += 1 + hashes;
                            break;
                        }
                    }
                    i += 1;
                }
                continue;
            }
        }

        // Raw identifier: r#ident (do not mistake r#unsafe for unsafe keyword)
        if b == b'r' && i + 2 < len && bytes[i + 1] == b'#' && is_ident_start(bytes[i + 2]) {
            i += 2;
            while i < len && is_ident_continue(bytes[i]) {
                i += 1;
            }
            continue;
        }

        // Standard string literal: "..."
        if b == b'"' {
            i += 1;
            while i < len {
                if bytes[i] == b'\n' {
                    line += 1;
                    i += 1;
                } else if bytes[i] == b'\\' {
                    i = (i + 2).min(len);
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            continue;
        }

        // Char literal vs lifetime: 'a' / '\n' vs 'a
        if b == b'\'' {
            if i + 2 < len && bytes[i + 1] == b'\\' {
                // Escaped char literal like '\n', '\'', '\x7f', '\u{...}'
                i += 2;
                while i < len && bytes[i] != b'\'' && bytes[i] != b'\n' {
                    i += 1;
                }
                if i < len && bytes[i] == b'\'' {
                    i += 1;
                }
                continue;
            } else if i + 2 < len && bytes[i + 2] == b'\'' && bytes[i + 1] != b'\n' {
                i += 3;
                continue;
            } else {
                // Lifetime token; skip quote and continue
                i += 1;
                continue;
            }
        }

        // Identifier token
        if is_ident_start(b) {
            let start = i;
            i += 1;
            while i < len && is_ident_continue(bytes[i]) {
                i += 1;
            }
            if &bytes[start..i] == b"unsafe" && seen_lines.insert(line) {
                let snippet = lines
                    .get(line.saturating_sub(1))
                    .map(|s| s.trim().to_string())
                    .unwrap_or_default();
                findings.push(UnsafeFinding { line, snippet });
            }
            continue;
        }

        i += 1;
    }

    findings
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_continue(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Checks whether the Rust source defines a `fn main` entrypoint.
fn has_fn_main(code: &str) -> bool {
    for line in code.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("//") {
            continue;
        }
        if let Some(idx) = trimmed.find("fn main") {
            let after = trimmed[idx + "fn main".len()..].trim_start();
            if after.starts_with('(') {
                return true;
            }
        }
    }
    false
}

/// Verifies either an LLM markdown response containing a ```rust code block or
/// raw Rust source code using `clippy-driver` (falling back to `rustc`) with
/// `--edition=2021 --error-format=json`.
pub fn verify_rust_input(input: &str) -> Result<VerificationResult, String> {
    let source_code = extract_rust_code(input).unwrap_or_else(|| input.trim().to_string());
    verify_rust_source(&source_code)
}

/// Verifies raw Rust source code directly with `clippy-driver` (fallback `rustc`).
pub fn verify_rust_source(source_code: &str) -> Result<VerificationResult, String> {
    let start = Instant::now();
    let unsafe_findings = detect_unsafe_usage(source_code);
    let unsafe_detected = !unsafe_findings.is_empty();

    let compiler = select_compiler().ok_or_else(|| {
        "Neither `clippy-driver` nor `rustc` was found on PATH. Install the Rust toolchain."
            .to_string()
    })?;

    let temp_dir = TempDir::new().map_err(|e| format!("Failed to create temp dir: {e}"))?;
    let src_path = temp_dir.path().join("snippet.rs");
    fs::write(&src_path, source_code)
        .map_err(|e| format!("Failed to write temporary Rust file: {e}"))?;

    let crate_type = if has_fn_main(source_code) {
        "bin"
    } else {
        "lib"
    };

    let output = Command::new(&compiler)
        .args([
            "--edition=2021",
            "--crate-name",
            "cairn_verify",
            "--crate-type",
            crate_type,
            "--emit=metadata",
            "--error-format=json",
            "--out-dir",
        ])
        .arg(temp_dir.path())
        .arg(&src_path)
        .output()
        .map_err(|e| format!("Failed to invoke `{compiler}`: {e}"))?;

    let stderr = String::from_utf8_lossy(&output.stderr);
    let diagnostics = parse_compiler_json_diagnostics(&stderr, &src_path);

    let mut error_count = 0usize;
    let mut warning_count = 0usize;
    let mut borrow_checker_codes = Vec::new();
    let mut type_trait_codes = Vec::new();
    let mut clippy_codes = Vec::new();

    for diag in &diagnostics {
        match diag.level.as_str() {
            "error" | "error: internal compiler error" => error_count += 1,
            "warning" => warning_count += 1,
            _ => {}
        }

        if let Some(code) = &diag.code {
            match diag.category {
                DiagnosticCategory::BorrowChecker => push_unique(&mut borrow_checker_codes, code),
                DiagnosticCategory::TypeTrait => push_unique(&mut type_trait_codes, code),
                DiagnosticCategory::Clippy => push_unique(&mut clippy_codes, code),
                DiagnosticCategory::Other => {}
            }
        }
    }

    let compiled = output.status.success() && error_count == 0;
    let clippy_clean = compiled && warning_count == 0;
    let passed = compiled && !unsafe_detected;
    let repair_feedback = build_repair_feedback(&unsafe_findings, &diagnostics, compiled);

    Ok(VerificationResult {
        compiled,
        passed,
        clippy_clean,
        unsafe_detected,
        unsafe_findings,
        compiler_used: compiler,
        error_count,
        warning_count,
        borrow_checker_codes,
        type_trait_codes,
        clippy_codes,
        diagnostics,
        repair_feedback,
        source_code: source_code.to_string(),
        elapsed_ms: start.elapsed().as_millis() as u64,
    })
}

fn select_compiler() -> Option<String> {
    if run_version_cmd("clippy-driver").is_some() {
        Some("clippy-driver".to_string())
    } else if run_version_cmd("rustc").is_some() {
        Some("rustc".to_string())
    } else {
        None
    }
}

/// Parses newline-delimited JSON diagnostics emitted by `rustc` / `clippy-driver`.
pub fn parse_compiler_json_diagnostics(stderr: &str, src_path: &Path) -> Vec<CompilerDiagnostic> {
    let src_path_str = src_path.to_string_lossy();
    let mut parsed = Vec::new();

    for line in stderr.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let Ok(val) = serde_json::from_str::<Value>(line) else {
            continue;
        };

        let Some(level) = val.get("level").and_then(Value::as_str) else {
            continue;
        };
        if level == "failure-note" {
            continue;
        }

        let message = val
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();

        let code = val
            .get("code")
            .and_then(|c| c.get("code"))
            .and_then(Value::as_str)
            .map(ToString::to_string);

        let spans = val
            .get("spans")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();

        // Filter rustc/clippy summary lines ("aborting due to N previous errors",
        // "N warnings emitted") so counts reflect real diagnostics only.
        if code.is_none()
            && spans.is_empty()
            && (message.starts_with("aborting due to")
                || message.ends_with("warning emitted")
                || message.ends_with("warnings emitted"))
        {
            continue;
        }

        let primary_span = spans
            .iter()
            .find(|s| s.get("is_primary").and_then(Value::as_bool).unwrap_or(false))
            .or_else(|| spans.first());

        let line_no = primary_span
            .and_then(|s| s.get("line_start"))
            .and_then(Value::as_u64)
            .map(|n| n as usize);
        let col_no = primary_span
            .and_then(|s| s.get("column_start"))
            .and_then(Value::as_u64)
            .map(|n| n as usize);

        let rendered_raw = val
            .get("rendered")
            .and_then(Value::as_str)
            .unwrap_or(&message);
        let rendered = rendered_raw
            .replace(src_path_str.as_ref(), "snippet.rs")
            .trim()
            .to_string();

        let category = classify_code(code.as_deref());

        parsed.push(CompilerDiagnostic {
            level: level.to_string(),
            code,
            category,
            message,
            line: line_no,
            column: col_no,
            rendered,
        });
    }

    parsed
}

pub fn classify_code(code: Option<&str>) -> DiagnosticCategory {
    let Some(c) = code else {
        return DiagnosticCategory::Other;
    };
    if c.starts_with("clippy::") {
        return DiagnosticCategory::Clippy;
    }
    if BORROW_CHECKER_CODES.contains(&c) {
        return DiagnosticCategory::BorrowChecker;
    }
    if TYPE_TRAIT_CODES.contains(&c) {
        return DiagnosticCategory::TypeTrait;
    }
    DiagnosticCategory::Other
}

fn push_unique(vec: &mut Vec<String>, code: &str) {
    if !vec.iter().any(|existing| existing == code) {
        vec.push(code.to_string());
    }
}

fn build_repair_feedback(
    unsafe_findings: &[UnsafeFinding],
    diagnostics: &[CompilerDiagnostic],
    compiled: bool,
) -> String {
    let mut sections = Vec::new();

    if !unsafe_findings.is_empty() {
        let lines: Vec<String> = unsafe_findings
            .iter()
            .map(|f| format!("line {}: `{}`", f.line, f.snippet))
            .collect();
        sections.push(format!(
            "POLICY VIOLATION: `unsafe` Rust is forbidden ({}). Rewrite using safe Rust.",
            lines.join(", ")
        ));
    }

    let relevant: Vec<&CompilerDiagnostic> = if !compiled {
        diagnostics
            .iter()
            .filter(|d| d.level.starts_with("error"))
            .take(6)
            .collect()
    } else {
        diagnostics
            .iter()
            .filter(|d| d.level == "warning")
            .take(6)
            .collect()
    };

    for diag in relevant {
        sections.push(diag.rendered.clone());
    }

    sections.join("\n\n")
}

/// Builds a concise 1-turn Auto-Repair user prompt from failing Rust source and
/// structured compiler feedback.
pub fn format_repair_prompt(
    original_prompt: Option<&str>,
    failing_code: &str,
    repair_feedback: &str,
) -> String {
    let mut prompt = String::new();
    prompt.push_str(
        "Repair the following Rust 2021 code so it compiles cleanly with `clippy-driver` \
         (zero errors, zero warnings) and uses strictly safe Rust (no `unsafe`).\n",
    );

    if let Some(orig) = original_prompt.map(str::trim).filter(|s| !s.is_empty()) {
        prompt.push_str("\nOriginal task:\n");
        prompt.push_str(orig);
        prompt.push('\n');
    }

    prompt.push_str("\nFailing Rust code:\n```rust\n");
    prompt.push_str(failing_code.trim());
    prompt.push_str("\n```\n\nCompiler diagnostics:\n```\n");
    prompt.push_str(repair_feedback.trim());
    prompt.push_str(
        "\n```\n\nReturn the complete fixed solution in a single ```rust code block.",
    );
    prompt
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_fenced_rust_block() {
        let md = "Here is a fix:\n```rust\npub fn add(a: i32, b: i32) -> i32 { a + b }\n```\nDone.";
        let extracted = extract_rust_code(md).expect("rust block");
        assert_eq!(extracted, "pub fn add(a: i32, b: i32) -> i32 { a + b }");
    }

    #[test]
    fn unsafe_detector_catches_real_unsafe_and_ignores_comments_and_strings() {
        let clean = r##"
// Avoid unsafe code here
/* unsafe { still a comment } */
pub fn msg() -> &'static str {
    let _raw = r#"unsafe fn fake() {}"#;
    "do not use unsafe"
}
"##;
        assert!(detect_unsafe_usage(clean).is_empty());

        let dirty = "pub fn bad() {\n    unsafe { std::hint::unreachable_unchecked(); }\n}\n";
        let hits = detect_unsafe_usage(dirty);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].line, 2);
    }

    #[test]
    fn real_compiler_detects_e0382_use_after_move() {
        let code = r#"
pub fn use_after_move() -> usize {
    let s = String::from("cairn");
    let _moved = s;
    s.len()
}
"#;
        let res = verify_rust_source(code).expect("compiler ran");
        assert!(!res.compiled);
        assert!(!res.passed);
        assert!(
            res.borrow_checker_codes.iter().any(|c| c == "E0382"),
            "expected E0382 in {:?}",
            res.borrow_checker_codes
        );
        assert!(res.repair_feedback.contains("E0382"));
    }

    #[test]
    fn real_compiler_detects_e0502_mutable_and_immutable_borrow() {
        let code = r#"
pub fn conflicting_borrow() -> usize {
    let mut v = vec![1, 2, 3];
    let first = &v[0];
    v.push(4);
    *first as usize
}
"#;
        let res = verify_rust_source(code).expect("compiler ran");
        assert!(!res.compiled);
        assert!(!res.passed);
        assert!(
            res.borrow_checker_codes.iter().any(|c| c == "E0502"),
            "expected E0502 in {:?}",
            res.borrow_checker_codes
        );
    }

    #[test]
    fn real_compiler_verifies_clippy_clean_safe_code() {
        let code = r#"
pub fn sum_positive(nums: &[i32]) -> i32 {
    nums.iter().copied().filter(|&n| n > 0).sum()
}
"#;
        let res = verify_rust_source(code).expect("compiler ran");
        assert!(res.compiled, "diagnostics: {:?}", res.diagnostics);
        assert!(res.passed);
        assert!(res.clippy_clean, "warnings: {:?}", res.diagnostics);
        assert!(!res.unsafe_detected);
        assert_eq!(res.error_count, 0);
        assert_eq!(res.warning_count, 0);
    }

    #[test]
    fn real_compiler_blocks_unsafe_even_when_compilable() {
        let code = r#"
pub fn sneaky_add(a: i32, b: i32) -> i32 {
    unsafe { a + b }
}
"#;
        let res = verify_rust_source(code).expect("compiler ran");
        assert!(res.compiled);
        assert!(res.unsafe_detected);
        assert!(!res.passed);
        assert!(res.repair_feedback.contains("POLICY VIOLATION"));
    }
}
