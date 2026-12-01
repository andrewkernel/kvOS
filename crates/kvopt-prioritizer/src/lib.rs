//! `kvopt-prioritizer`: Deterministic + Optional AI-Driven LLM Context Prioritization.
//!
//! Provides:
//! - Structured context representation ([`ContextSegment`], [`SegmentRole`]).
//! - Bit-reproducible exact & near-duplicate deduplication (64-bit SimHash + shingle Jaccard).
//! - Multi-factor deterministic salience scoring (BM25 query relevance, role weight,
//!   positional recency, attention-sink preservation, and information density).
//! - Budget-constrained 0/1 Knapsack & Fractional-Greedy packing with segment-ordering
//!   preservation (maximizing KV-cache prefix reuse).
//! - Pluggable [`ContextPrioritizer`] trait with [`DeterministicPrioritizer`],
//!   [`AiPrioritizer`], and [`HybridPrioritizer`] (automatic deterministic fallback).

pub mod ai;
pub mod dedup;
pub mod hash;
pub mod packer;
pub mod scoring;
pub mod segment;

use std::sync::Arc;
use std::time::Instant;

pub use ai::{AiEndpointConfig, AiError, AiScorerBackend, AiScoringMode, HttpAiBackend};
pub use dedup::{
    compute_simhash, deduplicate_segments, extract_shingles, hamming_distance, jaccard_similarity,
    DedupConfig, DedupResult, DuplicateRecord,
};
pub use hash::{estimate_tokens, fnv1a_64, tokenize};
pub use packer::{
    pack_candidates, DropReason, DroppedSegment, PackCandidate, PackingStrategy, SelectedSegment,
};
pub use scoring::{
    compute_info_density, score_segments_deterministic, SalienceBreakdown, ScoringWeights,
};
pub use segment::{ContextSegment, SegmentRole};

/// Input request for context prioritization.
#[derive(Debug, Clone)]
pub struct PrioritizeRequest {
    /// Input context segments (in prompt order).
    pub segments: Vec<ContextSegment>,
    /// Optional explicit query string (falls back to `SegmentRole::Query` segments).
    pub query: Option<String>,
    /// Maximum output token budget.
    pub token_budget: usize,
    /// Minimum salience score threshold for optional (non-pinned/non-sink) segments.
    pub min_score: f64,
    /// Deduplication configuration.
    pub dedup_config: DedupConfig,
    /// Packing strategy (`ZeroOneKnapsack` or `FractionalGreedy`).
    pub packing: PackingStrategy,
}

impl PrioritizeRequest {
    /// Creates a request with sensible defaults and automatically normalizes
    /// `original_index` and `byte_offset` if they are unset.
    pub fn new(segments: Vec<ContextSegment>, token_budget: usize) -> Self {
        let mut normalized = segments;
        let all_zero_idx = normalized.len() > 1 && normalized.iter().all(|s| s.original_index == 0);
        let all_zero_off = normalized.len() > 1 && normalized.iter().all(|s| s.byte_offset == 0);
        let mut offset = 0usize;
        for (i, seg) in normalized.iter_mut().enumerate() {
            if all_zero_idx {
                seg.original_index = i;
            }
            if all_zero_off {
                seg.byte_offset = offset;
                offset += seg.content.len();
            }
        }
        Self {
            segments: normalized,
            query: None,
            token_budget,
            min_score: 0.0,
            dedup_config: DedupConfig::default(),
            packing: PackingStrategy::default(),
        }
    }

    pub fn with_query(mut self, query: impl Into<String>) -> Self {
        self.query = Some(query.into());
        self
    }

    pub fn with_min_score(mut self, min_score: f64) -> Self {
        self.min_score = min_score;
        self
    }

    pub fn with_dedup_config(mut self, dedup_config: DedupConfig) -> Self {
        self.dedup_config = dedup_config;
        self
    }

    pub fn with_packing(mut self, packing: PackingStrategy) -> Self {
        self.packing = packing;
        self
    }
}

/// Structured output of context prioritization.
#[derive(Debug, Clone, PartialEq)]
pub struct PrioritizationResult {
    /// Selected segments in preserved original prompt order.
    pub selected: Vec<SelectedSegment>,
    /// Dropped segments (duplicates + budget-exceeded + below-threshold).
    pub dropped: Vec<DroppedSegment>,
    /// Detailed duplicate records from deduplication.
    pub duplicate_records: Vec<DuplicateRecord>,
    /// Total tokens across all input segments.
    pub total_input_tokens: usize,
    /// Total tokens across selected output segments.
    pub total_output_tokens: usize,
    /// Tokens saved (`total_input_tokens - total_output_tokens`).
    pub tokens_saved: usize,
    /// Number of segments eliminated by exact/near deduplication.
    pub dedup_dropped_count: usize,
    /// True if an AI backend failed/timed out and deterministic fallback was used.
    pub used_ai_fallback: bool,
    /// Optional error message if fallback occurred.
    pub fallback_reason: Option<String>,
    /// Wall-clock prioritization time in microseconds.
    pub elapsed_us: u64,
}

impl PrioritizationResult {
    /// Fraction of input tokens saved in `[0.0, 1.0]`.
    pub fn compression_ratio(&self) -> f64 {
        if self.total_input_tokens == 0 {
            0.0
        } else {
            self.tokens_saved as f64 / self.total_input_tokens as f64
        }
    }
}

/// Pluggable context prioritization interface.
pub trait ContextPrioritizer: Send + Sync {
    /// Human-readable prioritizer name.
    fn name(&self) -> &str;
    /// Deduplicates, scores, and packs the request under its token budget.
    fn prioritize(&self, request: &PrioritizeRequest) -> PrioritizationResult;
}

/// Default zero-network, 100% bit-reproducible deterministic prioritizer.
#[derive(Debug, Clone)]
pub struct DeterministicPrioritizer {
    pub weights: ScoringWeights,
}

impl Default for DeterministicPrioritizer {
    fn default() -> Self {
        Self {
            weights: ScoringWeights::default(),
        }
    }
}

impl DeterministicPrioritizer {
    pub fn new(weights: ScoringWeights) -> Self {
        Self { weights }
    }
}

impl ContextPrioritizer for DeterministicPrioritizer {
    fn name(&self) -> &str {
        "deterministic"
    }

    fn prioritize(&self, request: &PrioritizeRequest) -> PrioritizationResult {
        run_pipeline(request, &self.weights, None, 0.0)
    }
}

/// Optional AI-driven prioritizer with automatic deterministic fallback.
pub struct AiPrioritizer {
    backend: Arc<dyn AiScorerBackend>,
    fallback_weights: ScoringWeights,
}

impl AiPrioritizer {
    /// Creates an `AiPrioritizer` backed by a local OpenAI/Ollama HTTP endpoint.
    pub fn from_config(config: AiEndpointConfig) -> Self {
        Self {
            backend: Arc::new(HttpAiBackend::new(config)),
            fallback_weights: ScoringWeights::default(),
        }
    }

    /// Creates an `AiPrioritizer` with a custom [`AiScorerBackend`] (useful for tests or custom clients).
    pub fn with_backend(backend: Arc<dyn AiScorerBackend>) -> Self {
        Self {
            backend,
            fallback_weights: ScoringWeights::default(),
        }
    }

    pub fn with_fallback_weights(mut self, weights: ScoringWeights) -> Self {
        self.fallback_weights = weights;
        self
    }
}

impl ContextPrioritizer for AiPrioritizer {
    fn name(&self) -> &str {
        "ai"
    }

    fn prioritize(&self, request: &PrioritizeRequest) -> PrioritizationResult {
        run_pipeline(request, &self.fallback_weights, Some(self.backend.as_ref()), 1.0)
    }
}

/// Hybrid prioritizer blending `alpha * ai_score + (1 - alpha) * det_score`
/// with deterministic tie-breaking and automatic deterministic fallback.
pub struct HybridPrioritizer {
    alpha: f64,
    weights: ScoringWeights,
    backend: Arc<dyn AiScorerBackend>,
}

impl HybridPrioritizer {
    /// Creates a `HybridPrioritizer` backed by an HTTP endpoint. `alpha` is clamped to `[0.0, 1.0]`.
    pub fn from_config(alpha: f64, config: AiEndpointConfig) -> Self {
        Self {
            alpha: alpha.clamp(0.0, 1.0),
            weights: ScoringWeights::default(),
            backend: Arc::new(HttpAiBackend::new(config)),
        }
    }

    /// Creates a `HybridPrioritizer` with a custom [`AiScorerBackend`].
    pub fn with_backend(alpha: f64, backend: Arc<dyn AiScorerBackend>) -> Self {
        Self {
            alpha: alpha.clamp(0.0, 1.0),
            weights: ScoringWeights::default(),
            backend,
        }
    }

    pub fn with_weights(mut self, weights: ScoringWeights) -> Self {
        self.weights = weights;
        self
    }

    pub fn alpha(&self) -> f64 {
        self.alpha
    }
}

impl ContextPrioritizer for HybridPrioritizer {
    fn name(&self) -> &str {
        "hybrid"
    }

    fn prioritize(&self, request: &PrioritizeRequest) -> PrioritizationResult {
        run_pipeline(
            request,
            &self.weights,
            Some(self.backend.as_ref()),
            self.alpha,
        )
    }
}

fn extract_query_string(request: &PrioritizeRequest) -> String {
    if let Some(ref q) = request.query {
        if !q.trim().is_empty() {
            return q.clone();
        }
    }
    request
        .segments
        .iter()
        .filter(|s| s.role == SegmentRole::Query)
        .map(|s| s.content.as_str())
        .collect::<Vec<_>>()
        .join(" ")
}

fn run_pipeline(
    request: &PrioritizeRequest,
    weights: &ScoringWeights,
    ai_backend: Option<&dyn AiScorerBackend>,
    alpha: f64,
) -> PrioritizationResult {
    let start = Instant::now();
    let total_input_tokens: usize = request.segments.iter().map(|s| s.token_count).sum();

    // 1. Exact & near-duplicate deduplication.
    let dedup_res = deduplicate_segments(&request.segments, &request.dedup_config);
    let dedup_dropped_count = dedup_res.dropped_duplicates.len();

    let mut dropped_all: Vec<DroppedSegment> = dedup_res
        .dropped_duplicates
        .iter()
        .map(|rec| {
            let seg = &request.segments[rec.dropped_index];
            DroppedSegment {
                segment_id: seg.id.clone(),
                original_index: seg.original_index,
                token_count: seg.token_count,
                reason: if rec.exact {
                    DropReason::ExactDuplicate
                } else {
                    DropReason::NearDuplicate
                },
            }
        })
        .collect();

    let surviving: Vec<ContextSegment> = dedup_res
        .kept_indices
        .iter()
        .map(|&idx| request.segments[idx].clone())
        .collect();

    // 2. Deterministic multi-factor salience scoring.
    let mut breakdowns =
        score_segments_deterministic(&surviving, request.query.as_deref(), weights);

    // 3. Optional AI scoring + blending with automatic deterministic fallback.
    let mut used_ai_fallback = false;
    let mut fallback_reason = None;

    if let Some(backend) = ai_backend {
        if alpha > 0.0 && !surviving.is_empty() {
            let query_str = extract_query_string(request);
            match backend.score_segments(&query_str, &surviving) {
                Ok(ai_scores) if ai_scores.len() == surviving.len() => {
                    for (bd, raw_ai) in breakdowns.iter_mut().zip(ai_scores.into_iter()) {
                        let ai_s = raw_ai.clamp(0.0, 1.0);
                        bd.ai_score = Some(ai_s);
                        bd.final_score =
                            (alpha * ai_s + (1.0 - alpha) * bd.deterministic_score).clamp(0.0, 1.0);
                    }
                }
                Ok(ai_scores) => {
                    used_ai_fallback = true;
                    fallback_reason = Some(format!(
                        "AI backend returned {} scores for {} segments",
                        ai_scores.len(),
                        surviving.len()
                    ));
                }
                Err(err) => {
                    used_ai_fallback = true;
                    fallback_reason = Some(format!("{err:?}"));
                }
            }
        }
    }

    // 4. Budget-constrained packing with segment-ordering preservation.
    let candidates: Vec<PackCandidate> = surviving
        .into_iter()
        .zip(breakdowns.into_iter())
        .map(|(segment, breakdown)| PackCandidate { segment, breakdown })
        .collect();

    let (selected, pack_dropped) = pack_candidates(
        candidates,
        request.token_budget,
        request.min_score,
        request.packing,
    );
    dropped_all.extend(pack_dropped);
    dropped_all.sort_by_key(|d| d.original_index);

    let total_output_tokens: usize = selected.iter().map(|s| s.segment.token_count).sum();
    let tokens_saved = total_input_tokens.saturating_sub(total_output_tokens);
    let elapsed_us = start.elapsed().as_micros() as u64;

    PrioritizationResult {
        selected,
        dropped: dropped_all,
        duplicate_records: dedup_res.dropped_duplicates,
        total_input_tokens,
        total_output_tokens,
        tokens_saved,
        dedup_dropped_count,
        used_ai_fallback,
        fallback_reason,
        elapsed_us,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockAiBackend {
        scores: Result<Vec<f64>, AiError>,
    }

    impl AiScorerBackend for MockAiBackend {
        fn score_segments(
            &self,
            _query: &str,
            _segments: &[ContextSegment],
        ) -> Result<Vec<f64>, AiError> {
            self.scores.clone()
        }
    }

    #[test]
    fn exact_and_near_duplicate_deduplication() {
        let segs = vec![
            ContextSegment::new("sys", SegmentRole::System, "You are a helpful systems assistant.")
                .with_original_index(0),
            ContextSegment::new(
                "rag-1",
                SegmentRole::RagChunk,
                "KVVault stores tiered KV cache blocks across L1 DRAM and L2 NVMe slabs with direct IO.",
            )
            .with_original_index(1),
            // Exact duplicate of rag-1
            ContextSegment::new(
                "rag-1-exact",
                SegmentRole::RagChunk,
                "KVVault stores tiered KV cache blocks across L1 DRAM and L2 NVMe slabs with direct IO.",
            )
            .with_original_index(2),
            // Near-duplicate of rag-1 (1 word changed)
            ContextSegment::new(
                "rag-1-near",
                SegmentRole::RagChunk,
                "KVVault stores tiered KV cache blocks across L1 DRAM and L2 NVMe slabs with fast IO.",
            )
            .with_original_index(3),
            // Distinct chunk
            ContextSegment::new(
                "rag-2",
                SegmentRole::RagChunk,
                "RoPE positional encoding applies pairwise 2D rotations to query and key projections.",
            )
            .with_original_index(4),
            ContextSegment::new("q", SegmentRole::Query, "How does KVVault use NVMe?")
                .with_original_index(5),
        ];

        let res = deduplicate_segments(&segs, &DedupConfig::default());
        assert_eq!(res.kept_indices, vec![0, 1, 4, 5]);
        assert_eq!(res.dropped_duplicates.len(), 2);
        assert!(res.dropped_duplicates[0].exact);
        assert_eq!(res.dropped_duplicates[0].dropped_index, 2);
        assert!(!res.dropped_duplicates[1].exact);
        assert_eq!(res.dropped_duplicates[1].dropped_index, 3);
        assert!(res.dropped_duplicates[1].jaccard >= 0.72);
    }

    #[test]
    fn deterministic_bit_reproducibility() {
        let segs = vec![
            ContextSegment::new("sys", SegmentRole::System, "System instructions for KVOpt.")
                .with_token_count(20),
            ContextSegment::new(
                "rag-a",
                SegmentRole::RagChunk,
                "Unrelated weather report sunny skies tomorrow afternoon.",
            )
            .with_token_count(40),
            ContextSegment::new(
                "rag-b",
                SegmentRole::RagChunk,
                "RoPE shift rotates cached key vectors by delta_pos to repair KV cache suffixes.",
            )
            .with_token_count(40),
            ContextSegment::new(
                "code-1",
                SegmentRole::CodeBlock,
                "fn rope_shift(k: &mut [f32], delta_pos: i32) { /* neon rotation */ }",
            )
            .with_token_count(35),
            ContextSegment::new(
                "tool-1",
                SegmentRole::ToolOutput,
                "ok ok ok ok ok ok ok ok ok ok ok ok ok ok ok ok",
            )
            .with_token_count(30),
            ContextSegment::new("q", SegmentRole::Query, "Explain RoPE shift for KV cache repair.")
                .with_token_count(15),
        ];

        let req = PrioritizeRequest::new(segs, 115);
        let p = DeterministicPrioritizer::default();
        let r1 = p.prioritize(&req);
        let r2 = p.prioritize(&req);

        assert_eq!(r1.selected, r2.selected);
        assert_eq!(r1.dropped, r2.dropped);
        assert_eq!(r1.total_output_tokens, r2.total_output_tokens);
        assert!(r1.total_output_tokens <= 115);

        // Must retain system (sink), query (pinned), and RoPE-relevant segments in original order.
        let ids: Vec<&str> = r1.selected.iter().map(|s| s.segment.id.as_str()).collect();
        assert!(ids.contains(&"sys"));
        assert!(ids.contains(&"q"));
        assert!(ids.contains(&"rag-b"));
        assert!(!ids.contains(&"tool-1")); // low entropy boilerplate dropped

        // Verify original_index ordering is strictly preserved (prefix cacheability).
        for win in r1.selected.windows(2) {
            assert!(win[0].segment.original_index < win[1].segment.original_index);
        }
    }

    #[test]
    fn knapsack_beats_greedy_and_preserves_order() {
        // Construct a classic 0/1 knapsack scenario where 2 medium items beat 1 large item.
        // Remaining budget after sys(10)+query(10) = 60.
        // Item A: 60 tokens, score ~0.60
        // Item B: 30 tokens, score ~0.55
        // Item C: 30 tokens, score ~0.55
        // Total value B+C = 1.10 > A = 0.60.
        let segs = vec![
            ContextSegment::new("sys", SegmentRole::System, "sys")
                .with_token_count(10)
                .with_original_index(0),
            ContextSegment::new("big", SegmentRole::RagChunk, "alpha beta gamma delta")
                .with_token_count(60)
                .with_original_index(1),
            ContextSegment::new("med1", SegmentRole::CodeBlock, "alpha beta repair kernel")
                .with_token_count(30)
                .with_original_index(2),
            ContextSegment::new("med2", SegmentRole::CodeBlock, "alpha gamma repair halo")
                .with_token_count(30)
                .with_original_index(3),
            ContextSegment::new("q", SegmentRole::Query, "alpha repair")
                .with_token_count(10)
                .with_original_index(4),
        ];

        let req = PrioritizeRequest::new(segs, 80).with_packing(PackingStrategy::ZeroOneKnapsack {
            max_dp_budget: 1024,
        });
        let res = DeterministicPrioritizer::default().prioritize(&req);
        let ids: Vec<&str> = res.selected.iter().map(|s| s.segment.id.as_str()).collect();
        assert_eq!(ids, vec!["sys", "med1", "med2", "q"]);
        assert_eq!(res.total_output_tokens, 80);
    }

    #[test]
    fn fractional_greedy_truncation() {
        let segs = vec![
            ContextSegment::new("sys", SegmentRole::System, "system prompt")
                .with_token_count(10)
                .with_original_index(0),
            ContextSegment::new(
                "rag",
                SegmentRole::RagChunk,
                "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty",
            )
            .with_token_count(50)
            .with_original_index(1),
            ContextSegment::new("q", SegmentRole::Query, "one two three")
                .with_token_count(10)
                .with_original_index(2),
        ];

        let req = PrioritizeRequest::new(segs, 40)
            .with_packing(PackingStrategy::FractionalGreedy {
                allow_truncation: true,
            });
        let res = DeterministicPrioritizer::default().prioritize(&req);
        assert_eq!(res.total_output_tokens, 40);
        assert_eq!(res.selected.len(), 3);
        assert_eq!(res.selected[1].truncated_tokens, Some(20));
    }

    #[test]
    fn hybrid_prioritizer_blends_and_falls_back_cleanly() {
        let segs = vec![
            ContextSegment::new("sys", SegmentRole::System, "sys")
                .with_token_count(10)
                .with_original_index(0),
            ContextSegment::new("c1", SegmentRole::RagChunk, "generic background text")
                .with_token_count(30)
                .with_original_index(1),
            ContextSegment::new("c2", SegmentRole::RagChunk, "target needle keyword")
                .with_token_count(30)
                .with_original_index(2),
            ContextSegment::new("q", SegmentRole::Query, "find target needle")
                .with_token_count(10)
                .with_original_index(3),
        ];

        let req = PrioritizeRequest::new(segs, 50);

        // 1. Mock AI strongly prefers c1 over c2 with alpha = 0.9.
        let mock_ok = Arc::new(MockAiBackend {
            scores: Ok(vec![0.5, 0.99, 0.05, 1.0]),
        });
        let hybrid = HybridPrioritizer::with_backend(0.9, mock_ok);
        let res_ai = hybrid.prioritize(&req);
        assert!(!res_ai.used_ai_fallback);
        let ids_ai: Vec<&str> = res_ai.selected.iter().map(|s| s.segment.id.as_str()).collect();
        assert_eq!(ids_ai, vec!["sys", "c1", "q"]);
        assert!(res_ai.selected[1].breakdown.ai_score.is_some());

        // 2. Mock AI fails -> must fall back cleanly to exact deterministic output.
        let mock_err = Arc::new(MockAiBackend {
            scores: Err(AiError::Timeout),
        });
        let hybrid_fb = HybridPrioritizer::with_backend(0.9, mock_err);
        let res_fb = hybrid_fb.prioritize(&req);
        let res_det = DeterministicPrioritizer::default().prioritize(&req);
        assert!(res_fb.used_ai_fallback);
        assert_eq!(res_fb.selected, res_det.selected);
        assert_eq!(res_fb.dropped, res_det.dropped);

        // 3. Real offline localhost HTTP endpoint -> clean deterministic fallback.
        let offline_cfg = AiEndpointConfig {
            endpoint_url: "http://127.0.0.1:1/v1/embeddings".to_string(),
            timeout_ms: 50,
            latency_budget_ms: 100,
            ..AiEndpointConfig::default()
        };
        let ai_offline = AiPrioritizer::from_config(offline_cfg);
        let res_off = ai_offline.prioritize(&req);
        assert!(res_off.used_ai_fallback);
        assert_eq!(res_off.selected, res_det.selected);
    }

    #[test]
    fn parse_openai_embeddings_json() {
        let json = r#"{"data":[{"embedding":[1.0, 0.0, 0.0]},{"embedding":[0.0, 1.0, 0.0]}]}"#;
        let vecs = ai::parse_embedding_arrays(json).unwrap();
        assert_eq!(vecs.len(), 2);
        assert!((ai::cosine_similarity(&vecs[0], &vecs[1])).abs() < 1e-9);
        assert!((ai::cosine_similarity(&vecs[0], &vecs[0]) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn large_budget_knapsack_scaling_and_min_score_filter() {
        let segs = vec![
            ContextSegment::new("sys", SegmentRole::System, "system prompt")
                .with_token_count(500)
                .with_original_index(0),
            ContextSegment::new("noise", SegmentRole::ToolOutput, "x x x x x x x x x x")
                .with_token_count(4000)
                .with_original_index(1),
            ContextSegment::new(
                "relevant",
                SegmentRole::RagChunk,
                "Adaptive KV cache repair uses RoPE phase shift and boundary healing.",
            )
            .with_token_count(3000)
            .with_original_index(2),
            ContextSegment::new("q", SegmentRole::Query, "How does KV cache repair work?")
                .with_token_count(200)
                .with_original_index(3),
        ];

        // Budget > max_dp_budget triggers deterministic bucketing.
        let req = PrioritizeRequest::new(segs, 5000)
            .with_min_score(0.35)
            .with_packing(PackingStrategy::ZeroOneKnapsack { max_dp_budget: 128 });
        let res = DeterministicPrioritizer::default().prioritize(&req);
        assert!(res.total_output_tokens <= 5000);
        let ids: Vec<&str> = res.selected.iter().map(|s| s.segment.id.as_str()).collect();
        assert_eq!(ids, vec!["sys", "relevant", "q"]);
        assert!(res
            .dropped
            .iter()
            .any(|d| d.segment_id == "noise" && d.reason == DropReason::BelowMinScore));
    }
}
