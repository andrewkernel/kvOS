//! Multi-factor deterministic salience scoring:
//! - BM25 query relevance
//! - Structural role weight
//! - Positional recency
//! - Attention-sink preservation
//! - Information density (Shannon entropy + unique-token ratio)

use std::collections::{BTreeMap, BTreeSet};

use crate::hash::tokenize;
use crate::segment::{ContextSegment, SegmentRole};

/// Configurable weights for the deterministic salience model.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoringWeights {
    /// Weight for BM25 query relevance.
    pub query_relevance: f64,
    /// Weight for structural role priority.
    pub role_weight: f64,
    /// Weight for positional recency.
    pub recency: f64,
    /// Weight for attention-sink preservation.
    pub attention_sink: f64,
    /// Weight for information density (entropy + lexical diversity).
    pub info_density: f64,
    /// BM25 term-frequency saturation parameter `k1` (standard: 1.5).
    pub bm25_k1: f64,
    /// BM25 document-length normalization parameter `b` (standard: 0.75).
    pub bm25_b: f64,
}

impl Default for ScoringWeights {
    fn default() -> Self {
        Self {
            query_relevance: 0.40,
            role_weight: 0.22,
            recency: 0.14,
            attention_sink: 0.12,
            info_density: 0.12,
            bm25_k1: 1.5,
            bm25_b: 0.75,
        }
    }
}

/// Per-factor breakdown of a segment's salience score (each factor in `[0.0, 1.0]`).
#[derive(Debug, Clone, PartialEq)]
pub struct SalienceBreakdown {
    pub query_relevance: f64,
    pub role_weight: f64,
    pub recency: f64,
    pub attention_sink: f64,
    pub info_density: f64,
    /// Composite deterministic score in `[0.0, 1.0]`.
    pub deterministic_score: f64,
    /// Optional AI-provided score in `[0.0, 1.0]` when using AI/Hybrid prioritizers.
    pub ai_score: Option<f64>,
    /// Final score used by the packer.
    pub final_score: f64,
}

/// Computes normalized information density in `[0.0, 1.0]` combining
/// normalized Shannon token entropy and unique-token ratio.
pub fn compute_info_density(tokens: &[String]) -> f64 {
    if tokens.is_empty() {
        return 0.0;
    }
    let n = tokens.len() as f64;
    let mut freq: BTreeMap<&str, usize> = BTreeMap::new();
    for tok in tokens {
        *freq.entry(tok.as_str()).or_insert(0) += 1;
    }
    let unique = freq.len() as f64;
    let ttr = (unique / n).clamp(0.0, 1.0);

    // Shannon entropy normalized by log2(n) when n > 1.
    let norm_entropy = if tokens.len() <= 1 {
        0.5
    } else {
        let mut h = 0.0;
        for &count in freq.values() {
            let p = count as f64 / n;
            if p > 0.0 {
                h -= p * p.log2();
            }
        }
        let max_h = n.log2();
        if max_h > 0.0 {
            (h / max_h).clamp(0.0, 1.0)
        } else {
            0.0
        }
    };

    (0.55 * norm_entropy + 0.45 * ttr).clamp(0.0, 1.0)
}

/// Scores a slice of segments deterministically against an optional query string.
///
/// If `query_override` is `None`, query text is extracted by concatenating all
/// `SegmentRole::Query` segments.
pub fn score_segments_deterministic(
    segments: &[ContextSegment],
    query_override: Option<&str>,
    weights: &ScoringWeights,
) -> Vec<SalienceBreakdown> {
    if segments.is_empty() {
        return Vec::new();
    }

    // Tokenize all segments once.
    let doc_tokens: Vec<Vec<String>> = segments.iter().map(|s| tokenize(&s.content)).collect();
    let doc_tfs: Vec<BTreeMap<&str, usize>> = doc_tokens
        .iter()
        .map(|toks| {
            let mut tf = BTreeMap::new();
            for t in toks {
                *tf.entry(t.as_str()).or_insert(0) += 1;
            }
            tf
        })
        .collect();

    // Build query token list.
    let query_text: String = match query_override {
        Some(q) if !q.trim().is_empty() => q.to_string(),
        _ => segments
            .iter()
            .filter(|s| s.role == SegmentRole::Query)
            .map(|s| s.content.as_str())
            .collect::<Vec<_>>()
            .join(" "),
    };
    let query_tokens: Vec<String> = tokenize(&query_text);
    let unique_query_terms: BTreeSet<&str> = query_tokens.iter().map(|s| s.as_str()).collect();

    // Compute corpus document frequencies (DF) and average document length for BM25.
    let num_docs = segments.len() as f64;
    let avg_dl = (doc_tokens.iter().map(|t| t.len()).sum::<usize>() as f64 / num_docs).max(1.0);

    let mut df: BTreeMap<&str, usize> = BTreeMap::new();
    for tf in &doc_tfs {
        for &term in &unique_query_terms {
            if tf.contains_key(term) {
                *df.entry(term).or_insert(0) += 1;
            }
        }
    }

    // Compute raw BM25 scores.
    let mut raw_bm25 = vec![0.0f64; segments.len()];
    if !unique_query_terms.is_empty() {
        for (i, tf) in doc_tfs.iter().enumerate() {
            let dl = doc_tokens[i].len() as f64;
            let mut score = 0.0;
            for &term in &unique_query_terms {
                if let Some(&freq) = tf.get(term) {
                    let f = freq as f64;
                    let doc_freq = *df.get(term).unwrap_or(&0) as f64;
                    // Standard BM25+ smoothed IDF (always positive even in tiny corpora).
                    let idf = ((num_docs - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0).ln();
                    let denom =
                        f + weights.bm25_k1 * (1.0 - weights.bm25_b + weights.bm25_b * (dl / avg_dl));
                    score += idf * (f * (weights.bm25_k1 + 1.0)) / denom.max(1e-9);
                }
            }
            raw_bm25[i] = score;
        }
    }

    let max_bm25 = raw_bm25
        .iter()
        .copied()
        .fold(0.0f64, |acc, v| if v > acc { v } else { acc });

    let max_orig_idx = segments
        .iter()
        .map(|s| s.original_index)
        .max()
        .unwrap_or(0)
        .max(1) as f64;

    let weight_sum = (weights.query_relevance
        + weights.role_weight
        + weights.recency
        + weights.attention_sink
        + weights.info_density)
        .max(1e-9);

    segments
        .iter()
        .enumerate()
        .map(|(i, seg)| {
            // Normalize BM25 smoothly to [0, 1] combining relative max and saturation.
            let query_rel = if seg.role == SegmentRole::Query {
                1.0
            } else if max_bm25 > 1e-9 {
                let rel = raw_bm25[i] / max_bm25;
                let sat = raw_bm25[i] / (raw_bm25[i] + 1.5);
                (0.65 * rel + 0.35 * sat).clamp(0.0, 1.0)
            } else {
                0.0
            };

            let role_w = seg.role.default_weight();

            // Positional recency: later segments get higher recency score in [0.15, 1.0].
            let pos_ratio = (seg.original_index as f64 / max_orig_idx).clamp(0.0, 1.0);
            let recency = 0.15 + 0.85 * pos_ratio;

            // Attention sink boost: explicit sink flag or leading position (index 0).
            let sink = if seg.is_sink {
                1.0
            } else if seg.original_index == 0 {
                0.75
            } else {
                0.0
            };

            let info_density = compute_info_density(&doc_tokens[i]);

            let raw_total = weights.query_relevance * query_rel
                + weights.role_weight * role_w
                + weights.recency * recency
                + weights.attention_sink * sink
                + weights.info_density * info_density;

            let det_score = (raw_total / weight_sum).clamp(0.0, 1.0);

            SalienceBreakdown {
                query_relevance: query_rel,
                role_weight: role_w,
                recency,
                attention_sink: sink,
                info_density,
                deterministic_score: det_score,
                ai_score: None,
                final_score: det_score,
            }
        })
        .collect()
}
