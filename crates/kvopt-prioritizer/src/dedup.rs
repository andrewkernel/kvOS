//! Exact and near-duplicate block deduplication using 64-bit SimHash
//! and shingle Jaccard similarity.
//!
//! All data structures use deterministic ordering (`BTreeMap`/`BTreeSet`)
//! to guarantee bit-reproducibility across runs.

use std::collections::{BTreeMap, BTreeSet};

use crate::hash::{fnv1a_64, tokenize};
use crate::segment::{ContextSegment, SegmentRole};

/// Configuration for exact and near-duplicate context deduplication.
#[derive(Debug, Clone, PartialEq)]
pub struct DedupConfig {
    /// Whether deduplication is enabled.
    pub enabled: bool,
    /// Maximum Hamming distance between 64-bit SimHash fingerprints to trigger
    /// a near-duplicate candidate check (typical: 6..=12).
    pub simhash_max_hamming: u32,
    /// Minimum shingle Jaccard similarity in `[0.0, 1.0]` to classify two
    /// segments as near-duplicates (typical: 0.70..=0.85).
    pub jaccard_threshold: f64,
    /// Number of consecutive tokens per shingle (default: 3).
    pub shingle_size: usize,
    /// Never drop pinned, sink, System, or Query segments as duplicates.
    pub preserve_protected: bool,
}

impl Default for DedupConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            simhash_max_hamming: 18,
            jaccard_threshold: 0.72,
            shingle_size: 3,
            preserve_protected: true,
        }
    }
}

/// Record of a segment dropped as an exact or near duplicate.
#[derive(Debug, Clone, PartialEq)]
pub struct DuplicateRecord {
    /// Index into the input slice of the dropped segment.
    pub dropped_index: usize,
    /// Index into the input slice of the canonical kept segment.
    pub kept_index: usize,
    /// True if content hashes matched exactly.
    pub exact: bool,
    /// Shingle Jaccard similarity (`1.0` for exact matches).
    pub jaccard: f64,
    /// Hamming distance between 64-bit SimHash fingerprints (`0` for exact matches).
    pub hamming: u32,
}

/// Result of running deduplication over a list of segments.
#[derive(Debug, Clone, PartialEq)]
pub struct DedupResult {
    /// Indices into the original slice that survived deduplication (in ascending order).
    pub kept_indices: Vec<usize>,
    /// Records of all dropped duplicate segments.
    pub dropped_duplicates: Vec<DuplicateRecord>,
}

/// Extracts deterministic 64-bit hashed token shingles from text.
pub fn extract_shingles(text: &str, shingle_size: usize) -> BTreeSet<u64> {
    let tokens = tokenize(text);
    let mut shingles = BTreeSet::new();
    if tokens.is_empty() {
        return shingles;
    }
    let k = shingle_size.max(1).min(tokens.len());
    for window in tokens.windows(k) {
        let mut buf = String::new();
        for (i, tok) in window.iter().enumerate() {
            if i > 0 {
                buf.push('\x1f');
            }
            buf.push_str(tok);
        }
        shingles.insert(fnv1a_64(buf.as_bytes()));
    }
    shingles
}

/// Computes a 64-bit SimHash fingerprint from a set of shingle hashes.
pub fn compute_simhash(shingles: &BTreeSet<u64>) -> u64 {
    if shingles.is_empty() {
        return 0;
    }
    let mut weights = [0i64; 64];
    for &h in shingles {
        for (bit, w) in weights.iter_mut().enumerate() {
            if (h >> bit) & 1 == 1 {
                *w += 1;
            } else {
                *w -= 1;
            }
        }
    }
    let mut fp = 0u64;
    for (bit, &w) in weights.iter().enumerate() {
        if w >= 0 {
            fp |= 1u64 << bit;
        }
    }
    fp
}

/// Computes exact Hamming distance between two 64-bit fingerprints.
#[inline]
pub fn hamming_distance(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Computes Jaccard similarity `|A ∩ B| / |A ∪ B|` between two shingle sets.
pub fn jaccard_similarity(a: &BTreeSet<u64>, b: &BTreeSet<u64>) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let intersection = a.intersection(b).count();
    let union = a.len() + b.len() - intersection;
    if union == 0 {
        0.0
    } else {
        intersection as f64 / union as f64
    }
}

#[inline]
fn is_protected(seg: &ContextSegment, preserve_protected: bool) -> bool {
    preserve_protected
        && (seg.pinned
            || seg.is_sink
            || seg.role == SegmentRole::System
            || seg.role == SegmentRole::Query)
}

/// Deduplicates segments deterministically, keeping earlier occurrences to
/// preserve KV-cache prefix stability.
pub fn deduplicate_segments(segments: &[ContextSegment], config: &DedupConfig) -> DedupResult {
    if !config.enabled || segments.len() <= 1 {
        return DedupResult {
            kept_indices: (0..segments.len()).collect(),
            dropped_duplicates: Vec::new(),
        };
    }

    let mut exact_seen: BTreeMap<u64, usize> = BTreeMap::new();
    let mut kept_fingerprints: Vec<(usize, u64, BTreeSet<u64>)> = Vec::new();
    let mut kept_indices = Vec::with_capacity(segments.len());
    let mut dropped_duplicates = Vec::new();

    for (idx, seg) in segments.iter().enumerate() {
        let protected = is_protected(seg, config.preserve_protected);

        // 1. Exact duplicate check by content_hash.
        if let Some(&prev_idx) = exact_seen.get(&seg.content_hash) {
            if !protected {
                dropped_duplicates.push(DuplicateRecord {
                    dropped_index: idx,
                    kept_index: prev_idx,
                    exact: true,
                    jaccard: 1.0,
                    hamming: 0,
                });
                continue;
            }
        }

        // 2. Near-duplicate check via 64-bit SimHash pre-filter + exact shingle Jaccard.
        let shingles = extract_shingles(&seg.content, config.shingle_size);
        let fp = compute_simhash(&shingles);

        let mut near_dup_match: Option<(usize, u32, f64)> = None;
        if !protected && !shingles.is_empty() {
            for (kept_idx, kept_fp, kept_shingles) in &kept_fingerprints {
                let ham = hamming_distance(fp, *kept_fp);
                // Always verify Jaccard if SimHash is close, OR for short texts
                // where 64-bit SimHash variance is higher (fast on <= 24 shingles).
                if ham <= config.simhash_max_hamming || shingles.len() <= 24 {
                    let jac = jaccard_similarity(&shingles, kept_shingles);
                    if jac >= config.jaccard_threshold {
                        near_dup_match = Some((*kept_idx, ham, jac));
                        break;
                    }
                }
            }
        }

        if let Some((kept_idx, ham, jac)) = near_dup_match {
            dropped_duplicates.push(DuplicateRecord {
                dropped_index: idx,
                kept_index: kept_idx,
                exact: false,
                jaccard: jac,
                hamming: ham,
            });
            continue;
        }

        exact_seen.entry(seg.content_hash).or_insert(idx);
        kept_fingerprints.push((idx, fp, shingles));
        kept_indices.push(idx);
    }

    DedupResult {
        kept_indices,
        dropped_duplicates,
    }
}
