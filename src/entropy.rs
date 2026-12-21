use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Minimum Shannon entropy (in nats) required for a token to be flagged as a
/// high-entropy reasoning fork.
pub const FORK_MIN_ENTROPY_NATS: f64 = 0.35;

/// Candidate log-probability entry from OpenAI-compatible `top_logprobs`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TopLogprob {
    pub token: String,
    pub logprob: f64,
}

/// Single generated token entry from OpenAI-compatible `logprobs.content`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ContentLogprob {
    pub token: String,
    pub logprob: f64,
    #[serde(default)]
    pub top_logprobs: Vec<TopLogprob>,
}

/// Per-token Shannon entropy telemetry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenEntropy {
    pub token: String,
    pub entropy_nats: f64,
    pub prob: f64,
    pub is_fork: bool,
}

/// Sequence-level Shannon entropy statistics and per-token overlay entries.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EntropySummary {
    pub tokens: Vec<TokenEntropy>,
    pub mean_entropy: f64,
    pub p80_entropy: f64,
    pub max_entropy: f64,
    pub fork_threshold: f64,
    pub fork_count: usize,
}

impl EntropySummary {
    pub fn empty() -> Self {
        Self {
            tokens: Vec::new(),
            mean_entropy: 0.0,
            p80_entropy: 0.0,
            max_entropy: 0.0,
            fork_threshold: FORK_MIN_ENTROPY_NATS,
            fork_count: 0,
        }
    }
}

/// Computes exact Shannon entropy in nats:
/// `H_t = -sum_i (p_i * ln(p_i)) - r * ln(r)`
/// where `p_i = exp(logprob_i)` for finite candidate logprobs and
/// `r = max(0, 1 - sum_i p_i)` is the residual probability mass bound when the
/// top-k candidates do not cover the full probability simplex.
pub fn shannon_entropy_from_logprobs(
    chosen_token: &str,
    chosen_logprob: f64,
    top_logprobs: &[TopLogprob],
) -> (f64, f64) {
    let chosen_prob = if chosen_logprob.is_finite() {
        chosen_logprob.exp().clamp(0.0, 1.0)
    } else {
        0.0
    };

    let mut probs: Vec<f64> = Vec::with_capacity(top_logprobs.len() + 1);
    let mut chosen_included = false;

    for cand in top_logprobs {
        if !cand.logprob.is_finite() {
            continue;
        }
        let p = cand.logprob.exp().clamp(0.0, 1.0);
        if p > 0.0 {
            if cand.token == chosen_token && (cand.logprob - chosen_logprob).abs() < 1e-3 {
                chosen_included = true;
            }
            probs.push(p);
        }
    }

    if probs.is_empty() && chosen_prob > 0.0 {
        probs.push(chosen_prob);
    } else if !chosen_included && chosen_prob > 0.0 {
        let current_sum: f64 = probs.iter().sum();
        if current_sum + chosen_prob <= 1.0 + 1e-6 {
            probs.push(chosen_prob);
        }
    }

    if probs.is_empty() {
        return (0.0, chosen_prob);
    }

    let sum_p: f64 = probs.iter().sum();
    if sum_p > 1.0 + 1e-9 {
        for p in &mut probs {
            *p /= sum_p;
        }
    }

    let mut entropy = 0.0_f64;
    let mut covered = 0.0_f64;
    for p in probs {
        if p > 0.0 {
            entropy -= p * p.ln();
            covered += p;
        }
    }

    // Lumped residual probability mass bound when top-k sum < 1.0.
    let residual = (1.0 - covered).max(0.0);
    if residual > 1e-12 {
        entropy -= residual * residual.ln();
    }

    if !entropy.is_finite() || entropy < 0.0 {
        entropy = 0.0;
    }

    (round6(entropy), round6(chosen_prob))
}

/// Computes exact per-token Shannon entropy, summary statistics (`mean_entropy`,
/// `p80_entropy`, `max_entropy`), and marks high-entropy reasoning forks
/// (`H_t >= max(p80_entropy, 0.35)`).
pub fn analyze_content_logprobs(entries: &[ContentLogprob]) -> EntropySummary {
    if entries.is_empty() {
        return EntropySummary::empty();
    }

    let mut tokens = Vec::with_capacity(entries.len());
    let mut raw_entropies = Vec::with_capacity(entries.len());

    for entry in entries {
        let (h, prob) = shannon_entropy_from_logprobs(
            &entry.token,
            entry.logprob,
            &entry.top_logprobs,
        );
        raw_entropies.push(h);
        tokens.push(TokenEntropy {
            token: entry.token.clone(),
            entropy_nats: h,
            prob,
            is_fork: false,
        });
    }

    let mean_entropy =
        raw_entropies.iter().sum::<f64>() / (raw_entropies.len() as f64);

    let mut sorted = raw_entropies;
    sorted.sort_by(|a, b| a.total_cmp(b));

    let max_entropy = *sorted.last().unwrap_or(&0.0);
    let p80_entropy = percentile(&sorted, 0.80);
    let fork_threshold = p80_entropy.max(FORK_MIN_ENTROPY_NATS);

    let mut fork_count = 0usize;
    for tok in &mut tokens {
        if tok.entropy_nats >= fork_threshold {
            tok.is_fork = true;
            fork_count += 1;
        }
    }

    EntropySummary {
        tokens,
        mean_entropy: round6(mean_entropy),
        p80_entropy: round6(p80_entropy),
        max_entropy: round6(max_entropy),
        fork_threshold: round6(fork_threshold),
        fork_count,
    }
}

/// Parses OpenAI-compatible `choices[0].logprobs` JSON (supporting both
/// `{ "content": [...] }` and llama.cpp `top_logprobs` variants).
pub fn analyze_openai_logprobs(logprobs_value: &Value) -> EntropySummary {
    let Some(content_arr) = logprobs_value.get("content").and_then(Value::as_array) else {
        return EntropySummary::empty();
    };

    let mut parsed = Vec::with_capacity(content_arr.len());
    for item in content_arr {
        let token = item
            .get("token")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let logprob = item
            .get("logprob")
            .and_then(Value::as_f64)
            .unwrap_or(f64::NEG_INFINITY);

        let mut top = Vec::new();
        if let Some(arr) = item.get("top_logprobs").and_then(Value::as_array) {
            for cand in arr {
                if let (Some(ctok), Some(clp)) = (
                    cand.get("token").and_then(Value::as_str),
                    cand.get("logprob").and_then(Value::as_f64),
                ) {
                    top.push(TopLogprob {
                        token: ctok.to_string(),
                        logprob: clp,
                    });
                }
            }
        }

        parsed.push(ContentLogprob {
            token,
            logprob,
            top_logprobs: top,
        });
    }

    analyze_content_logprobs(&parsed)
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let idx = q.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = idx - (lo as f64);
        sorted[lo] + frac * (sorted[hi] - sorted[lo])
    }
}

fn round6(v: f64) -> f64 {
    (v * 1_000_000.0).round() / 1_000_000.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn deterministic_token_has_zero_entropy() {
        let (h, p) = shannon_entropy_from_logprobs(
            "fn",
            0.0,
            &[TopLogprob {
                token: "fn".into(),
                logprob: 0.0,
            }],
        );
        assert!((h - 0.0).abs() < 1e-6);
        assert!((p - 1.0).abs() < 1e-6);
    }

    #[test]
    fn uniform_binary_distribution_equals_ln2() {
        let lp = (0.5_f64).ln();
        let (h, p) = shannon_entropy_from_logprobs(
            "a",
            lp,
            &[
                TopLogprob {
                    token: "a".into(),
                    logprob: lp,
                },
                TopLogprob {
                    token: "b".into(),
                    logprob: lp,
                },
            ],
        );
        assert!((h - std::f64::consts::LN_2).abs() < 1e-5);
        assert!((p - 0.5).abs() < 1e-5);
    }

    #[test]
    fn residual_mass_bound_is_exact() {
        // p1 = 0.6, p2 = 0.2 => residual = 0.2
        // H = -0.6 ln(0.6) - 0.2 ln(0.2) - 0.2 ln(0.2)
        let expected = -0.6_f64 * 0.6_f64.ln() - 0.4_f64 * 0.2_f64.ln();
        let (h, _) = shannon_entropy_from_logprobs(
            "let",
            0.6_f64.ln(),
            &[
                TopLogprob {
                    token: "let".into(),
                    logprob: 0.6_f64.ln(),
                },
                TopLogprob {
                    token: "const".into(),
                    logprob: 0.2_f64.ln(),
                },
            ],
        );
        assert!((h - expected).abs() < 1e-5);
    }

    #[test]
    fn marks_top_20_percent_forks_above_floor() {
        let low = ContentLogprob {
            token: "x".into(),
            logprob: (0.99_f64).ln(),
            top_logprobs: vec![
                TopLogprob {
                    token: "x".into(),
                    logprob: (0.99_f64).ln(),
                },
                TopLogprob {
                    token: "y".into(),
                    logprob: (0.01_f64).ln(),
                },
            ],
        };
        let high = ContentLogprob {
            token: "match".into(),
            logprob: (0.5_f64).ln(),
            top_logprobs: vec![
                TopLogprob {
                    token: "match".into(),
                    logprob: (0.5_f64).ln(),
                },
                TopLogprob {
                    token: "if".into(),
                    logprob: (0.5_f64).ln(),
                },
            ],
        };

        let mut seq = vec![low; 8];
        seq.push(high.clone());
        seq.push(high);

        let summary = analyze_content_logprobs(&seq);
        assert_eq!(summary.tokens.len(), 10);
        assert_eq!(summary.fork_count, 2);
        assert!(!summary.tokens[0].is_fork);
        assert!(summary.tokens[8].is_fork);
        assert!(summary.tokens[9].is_fork);
        assert!(summary.max_entropy > 0.69);
        assert!(summary.mean_entropy > 0.15);
    }

    #[test]
    fn parses_openai_logprobs_json() {
        let neg_ln2 = -std::f64::consts::LN_2;
        let lp_json = json!({
            "content": [
                {
                    "token": "pub",
                    "logprob": neg_ln2,
                    "top_logprobs": [
                        { "token": "pub", "logprob": neg_ln2 },
                        { "token": "fn", "logprob": neg_ln2 }
                    ]
                }
            ]
        });

        let summary = analyze_openai_logprobs(&lp_json);
        assert_eq!(summary.tokens.len(), 1);
        assert!((summary.tokens[0].entropy_nats - std::f64::consts::LN_2).abs() < 1e-4);
        assert!(summary.tokens[0].is_fork);
    }
}
