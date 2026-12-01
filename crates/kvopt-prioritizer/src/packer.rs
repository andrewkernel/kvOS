//! Budget-constrained context packer with segment-ordering preservation.
//!
//! Supports exact 0/1 Knapsack DP (with deterministic budget bucketing for large
//! budgets) and Fractional-Greedy packing, always restoring original segment
//! ordering to maximize KV-cache prefix reuse.

use std::cmp::Ordering;

use crate::scoring::SalienceBreakdown;
use crate::segment::ContextSegment;

/// Strategy used to pack scored segments into a token budget.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PackingStrategy {
    /// Exact 0/1 Knapsack dynamic programming. If `token_budget > max_dp_budget`,
    /// token weights are deterministically scaled into `max_dp_budget` buckets
    /// to guarantee sub-millisecond latency.
    ZeroOneKnapsack { max_dp_budget: usize },
    /// Value-density greedy packer (`score / tokens`). If `allow_truncation` is
    /// true, the highest-density remaining segment that partially fits may be
    /// truncated to fill leftover budget.
    FractionalGreedy { allow_truncation: bool },
}

impl Default for PackingStrategy {
    fn default() -> Self {
        Self::ZeroOneKnapsack {
            max_dp_budget: 4096,
        }
    }
}

/// Reason a segment was excluded from the packed context.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DropReason {
    ExactDuplicate,
    NearDuplicate,
    BudgetExceeded,
    BelowMinScore,
}

/// A segment selected into the compacted prompt.
#[derive(Debug, Clone, PartialEq)]
pub struct SelectedSegment {
    pub segment: ContextSegment,
    pub breakdown: SalienceBreakdown,
    /// If `Some(n)`, the segment was fractionally truncated to `n` tokens.
    pub truncated_tokens: Option<usize>,
}

/// Metadata for a dropped segment.
#[derive(Debug, Clone, PartialEq)]
pub struct DroppedSegment {
    pub segment_id: String,
    pub original_index: usize,
    pub token_count: usize,
    pub reason: DropReason,
}

/// Candidate item passed to the packer after deduplication and scoring.
#[derive(Debug, Clone)]
pub struct PackCandidate {
    pub segment: ContextSegment,
    pub breakdown: SalienceBreakdown,
}

/// Deterministic comparison for floating-point scores with stable tie-breaking.
fn cmp_candidate_density(a: &PackCandidate, b: &PackCandidate) -> Ordering {
    let da = a.breakdown.final_score / a.segment.token_count.max(1) as f64;
    let db = b.breakdown.final_score / b.segment.token_count.max(1) as f64;
    db.total_cmp(&da)
        .then_with(|| b.breakdown.final_score.total_cmp(&a.breakdown.final_score))
        .then_with(|| a.segment.original_index.cmp(&b.segment.original_index))
        .then_with(|| a.segment.content_hash.cmp(&b.segment.content_hash))
}

/// Truncates text deterministically to approximately `target_tokens` tokens.
fn truncate_text_to_tokens(text: &str, target_tokens: usize) -> String {
    if target_tokens == 0 {
        return String::new();
    }
    let approx_words = ((target_tokens * 10) / 13).max(1);
    let mut out = String::new();
    for (i, word) in text.split_whitespace().take(approx_words).enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(word);
    }
    out
}

/// Packs candidates under `token_budget` while preserving original segment order.
///
/// Pinned and attention-sink segments are reserved first (in original order),
/// then remaining candidates are packed using `strategy`.
pub fn pack_candidates(
    candidates: Vec<PackCandidate>,
    token_budget: usize,
    min_score: f64,
    strategy: PackingStrategy,
) -> (Vec<SelectedSegment>, Vec<DroppedSegment>) {
    let mut selected: Vec<SelectedSegment> = Vec::new();
    let mut dropped: Vec<DroppedSegment> = Vec::new();

    let mut must_keep: Vec<PackCandidate> = Vec::new();
    let mut optional: Vec<PackCandidate> = Vec::new();

    for cand in candidates {
        if cand.segment.pinned || cand.segment.is_sink {
            must_keep.push(cand);
        } else if cand.breakdown.final_score < min_score {
            dropped.push(DroppedSegment {
                segment_id: cand.segment.id,
                original_index: cand.segment.original_index,
                token_count: cand.segment.token_count,
                reason: DropReason::BelowMinScore,
            });
        } else {
            optional.push(cand);
        }
    }

    // Reserve pinned & sink segments first in deterministic original order.
    must_keep.sort_by_key(|c| (c.segment.original_index, c.segment.content_hash));
    let mut used_tokens = 0usize;
    for cand in must_keep {
        if used_tokens + cand.segment.token_count <= token_budget || cand.segment.pinned {
            // Pinned segments are always retained if they fit, and even if they exceed
            // a tiny budget we keep them if used_tokens < token_budget (or always if pinned).
            if used_tokens + cand.segment.token_count <= token_budget {
                used_tokens += cand.segment.token_count;
                selected.push(SelectedSegment {
                    segment: cand.segment,
                    breakdown: cand.breakdown,
                    truncated_tokens: None,
                });
            } else if cand.segment.pinned && token_budget > used_tokens {
                let rem = token_budget - used_tokens;
                let mut seg = cand.segment;
                seg.content = truncate_text_to_tokens(&seg.content, rem);
                seg.token_count = rem;
                used_tokens += rem;
                selected.push(SelectedSegment {
                    segment: seg,
                    breakdown: cand.breakdown,
                    truncated_tokens: Some(rem),
                });
            } else {
                dropped.push(DroppedSegment {
                    segment_id: cand.segment.id,
                    original_index: cand.segment.original_index,
                    token_count: cand.segment.token_count,
                    reason: DropReason::BudgetExceeded,
                });
            }
        }
    }

    let remaining_budget = token_budget.saturating_sub(used_tokens);
    if remaining_budget == 0 || optional.is_empty() {
        for cand in optional {
            dropped.push(DroppedSegment {
                segment_id: cand.segment.id,
                original_index: cand.segment.original_index,
                token_count: cand.segment.token_count,
                reason: DropReason::BudgetExceeded,
            });
        }
        selected.sort_by_key(|s| (s.segment.original_index, s.segment.content_hash));
        dropped.sort_by_key(|d| d.original_index);
        return (selected, dropped);
    }

    // Sort optional deterministically by original_index before DP/greedy.
    optional.sort_by_key(|c| (c.segment.original_index, c.segment.content_hash));

    match strategy {
        PackingStrategy::ZeroOneKnapsack { max_dp_budget } => {
            pack_knapsack_01(optional, remaining_budget, max_dp_budget.max(64), &mut selected, &mut dropped);
        }
        PackingStrategy::FractionalGreedy { allow_truncation } => {
            pack_fractional_greedy(optional, remaining_budget, allow_truncation, &mut selected, &mut dropped);
        }
    }

    // CRITICAL: Restore original segment ordering to preserve KV prefix cacheability!
    selected.sort_by_key(|s| (s.segment.original_index, s.segment.content_hash));
    dropped.sort_by_key(|d| d.original_index);

    (selected, dropped)
}

fn pack_knapsack_01(
    optional: Vec<PackCandidate>,
    remaining_budget: usize,
    max_dp_budget: usize,
    selected: &mut Vec<SelectedSegment>,
    dropped: &mut Vec<DroppedSegment>,
) {
    let n = optional.len();
    // Scale weights into [1..=cap] if remaining_budget exceeds max_dp_budget.
    let scale = if remaining_budget > max_dp_budget {
        (remaining_budget + max_dp_budget - 1) / max_dp_budget
    } else {
        1
    };
    let cap = remaining_budget / scale;

    // Integer-scaled salience values for exact deterministic DP without FP drift.
    // Value weights salience * sqrt(tokens) slightly? No — pure salience per segment
    // scaled by 1_000_000 so higher-salience segments always dominate.
    let weights: Vec<usize> = optional
        .iter()
        .map(|c| {
            let t = c.segment.token_count.max(1);
            if scale == 1 {
                t
            } else {
                (t + scale - 1) / scale
            }
        })
        .collect();

    let values: Vec<u64> = optional
        .iter()
        .map(|c| (c.breakdown.final_score.clamp(0.0, 1.0) * 1_000_000.0).round() as u64)
        .collect();

    // Standard 0/1 Knapsack DP table (rows = n + 1, cols = cap + 1).
    let width = cap + 1;
    let mut dp = vec![0u64; (n + 1) * width];

    for i in 0..n {
        let w = weights[i];
        let v = values[i];
        let prev_row = i * width;
        let curr_row = (i + 1) * width;
        for c in 0..=cap {
            let skip = dp[prev_row + c];
            let take = if w <= c {
                dp[prev_row + (c - w)].saturating_add(v)
            } else {
                0
            };
            dp[curr_row + c] = skip.max(take);
        }
    }

    // Backtrack deterministically to recover chosen indices.
    let mut chosen = vec![false; n];
    let mut rem = cap;
    for i in (0..n).rev() {
        let curr_val = dp[(i + 1) * width + rem];
        let prev_val = dp[i * width + rem];
        if curr_val != prev_val && weights[i] <= rem {
            chosen[i] = true;
            rem -= weights[i];
        }
    }

    // Verify exact unscaled token sum never exceeds remaining_budget (guaranteed by ceiling scaling).
    let mut exact_used = 0usize;
    for (i, cand) in optional.into_iter().enumerate() {
        if chosen[i] && exact_used + cand.segment.token_count <= remaining_budget {
            exact_used += cand.segment.token_count;
            selected.push(SelectedSegment {
                segment: cand.segment,
                breakdown: cand.breakdown,
                truncated_tokens: None,
            });
        } else {
            dropped.push(DroppedSegment {
                segment_id: cand.segment.id,
                original_index: cand.segment.original_index,
                token_count: cand.segment.token_count,
                reason: DropReason::BudgetExceeded,
            });
        }
    }
}

fn pack_fractional_greedy(
    mut optional: Vec<PackCandidate>,
    remaining_budget: usize,
    allow_truncation: bool,
    selected: &mut Vec<SelectedSegment>,
    dropped: &mut Vec<DroppedSegment>,
) {
    optional.sort_by(cmp_candidate_density);

    let mut used = 0usize;
    for cand in optional {
        let rem = remaining_budget.saturating_sub(used);
        if cand.segment.token_count <= rem {
            used += cand.segment.token_count;
            selected.push(SelectedSegment {
                segment: cand.segment,
                breakdown: cand.breakdown,
                truncated_tokens: None,
            });
        } else if allow_truncation && rem >= 8 {
            let mut seg = cand.segment;
            seg.content = truncate_text_to_tokens(&seg.content, rem);
            seg.token_count = rem;
            used += rem;
            selected.push(SelectedSegment {
                segment: seg,
                breakdown: cand.breakdown,
                truncated_tokens: Some(rem),
            });
        } else {
            dropped.push(DroppedSegment {
                segment_id: cand.segment.id,
                original_index: cand.segment.original_index,
                token_count: cand.segment.token_count,
                reason: DropReason::BudgetExceeded,
            });
        }
    }
}
