//! Adaptive KV-Cache Repair Planner emitting explicit, deterministic [`RepairPlan`]s.

use crate::block::BlockDescriptor;
use crate::cost::{compute_cost_comparison, CostComparison, ModelProfile};
use crate::diff::align_blocks;

/// Why a contiguous span must be recomputed via prefill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecomputeReason {
    /// No prior cached state existed.
    ColdStart,
    /// Newly inserted block not present in prior sequence.
    Inserted,
    /// Content of an existing block was modified.
    Mutated,
    /// Fallback to full recomputation because estimated drift exceeded safety threshold.
    AccuracyFallback,
}

/// Explicit, deterministic repair operation in a [`RepairPlan`].
#[derive(Debug, Clone, PartialEq)]
pub enum RepairOp {
    /// Exact prefix cache hit — zero recomputation, zero RoPE shift.
    ReusePrefix {
        block_id: u64,
        pos_start: usize,
        len: usize,
    },
    /// Mutated, inserted, or cold span that must be freshly prefilled.
    RecomputeSpan {
        pos_start: usize,
        len: usize,
        reason: RecomputeReason,
    },
    /// Reusable suffix block shifted by `delta_pos = new_pos - old_pos` via
    /// in-place RoPE positional phase rotation on cached Keys.
    RopeShiftReuse {
        block_id: u64,
        old_pos: usize,
        new_pos: usize,
        delta_pos: isize,
        len: usize,
    },
    /// Adaptive boundary healing: recomputes ONLY a minimal halo of tokens
    /// immediately following a splice point on ONLY the high-sensitivity layers
    /// whose estimated attention drift exceeds the accuracy threshold.
    BoundaryHeal {
        pos_start: usize,
        len: usize,
        drift_estimate: f64,
        target_layers: Vec<usize>,
    },
}

/// Configuration parameters for the Adaptive KV-Cache Repair Planner.
#[derive(Debug, Clone, PartialEq)]
pub struct RepairConfig {
    /// Target minimum attention accuracy preservation in `[0.0, 1.0]` (e.g., `0.985`).
    /// Higher accuracy targets yield wider boundary halos and more healed layers.
    pub accuracy_threshold: f64,
    /// Maximum number of boundary halo tokens allowed per splice point.
    pub max_halo_tokens: usize,
    /// Minimum halo tokens when any non-trivial splice drift is detected.
    pub min_halo_tokens: usize,
    /// Exponential spatial decay rate `lambda` of cross-attention drift after a splice point.
    pub drift_decay_rate: f64,
    /// Model architecture profile (layer count, heads, dims, KV byte width).
    pub model: ModelProfile,
}

impl Default for RepairConfig {
    fn default() -> Self {
        Self {
            accuracy_threshold: 0.985,
            max_halo_tokens: 64,
            min_halo_tokens: 2,
            drift_decay_rate: 0.08,
            model: ModelProfile::default(),
        }
    }
}

impl RepairConfig {
    /// Maximum tolerable residual drift (`1.0 - accuracy_threshold`), clamped to `[1e-5, 0.5]`.
    #[inline]
    pub fn max_drift_tolerance(&self) -> f64 {
        (1.0 - self.accuracy_threshold).clamp(1e-5, 0.5)
    }
}

/// Complete deterministic repair plan with summary counts and three-way cost comparison.
#[derive(Debug, Clone, PartialEq)]
pub struct RepairPlan {
    pub ops: Vec<RepairOp>,
    pub total_tokens: usize,
    pub prefix_reused_tokens: usize,
    pub suffix_reused_tokens: usize,
    pub recomputed_tokens: usize,
    /// Raw token count covered by `BoundaryHeal` operations.
    pub boundary_healed_tokens: usize,
    /// Total `(halo_tokens * target_layers.len())` across all `BoundaryHeal` operations.
    pub boundary_heal_layer_tokens: usize,
    /// Number of splice points where a mutation/insertion/deletion transitions into a reused suffix.
    pub splice_points: usize,
    /// Three-way cost & accuracy model (Cold Prefill vs. Naive Prefix Cache vs. Adaptive KV Repair).
    pub cost_model: CostComparison,
}

/// Deterministic Adaptive KV-Cache Repair Planner.
#[derive(Debug, Clone)]
pub struct RepairPlanner {
    pub config: RepairConfig,
}

impl Default for RepairPlanner {
    fn default() -> Self {
        Self {
            config: RepairConfig::default(),
        }
    }
}

impl RepairPlanner {
    pub fn new(config: RepairConfig) -> Self {
        Self { config }
    }

    /// Plans the minimal-cost KV-cache repair from `prev_blocks` to `new_blocks`.
    pub fn plan(
        &self,
        prev_blocks: &[BlockDescriptor],
        new_blocks: &[BlockDescriptor],
    ) -> RepairPlan {
        let total_tokens: usize = new_blocks.iter().map(|b| b.token_len).sum();
        if new_blocks.is_empty() {
            let cost_model =
                compute_cost_comparison(&self.config.model, 0, 0, 0, 0, 0, 0, 1.0);
            return RepairPlan {
                ops: Vec::new(),
                total_tokens: 0,
                prefix_reused_tokens: 0,
                suffix_reused_tokens: 0,
                recomputed_tokens: 0,
                boundary_healed_tokens: 0,
                boundary_heal_layer_tokens: 0,
                splice_points: 0,
                cost_model,
            };
        }

        // Cold start: no prior blocks cached.
        if prev_blocks.is_empty() {
            let ops = vec![RepairOp::RecomputeSpan {
                pos_start: new_blocks[0].pos_start,
                len: total_tokens,
                reason: RecomputeReason::ColdStart,
            }];
            let cost_model = compute_cost_comparison(
                &self.config.model,
                total_tokens,
                0,
                0,
                total_tokens,
                0,
                0,
                1.0,
            );
            return RepairPlan {
                ops,
                total_tokens,
                prefix_reused_tokens: 0,
                suffix_reused_tokens: 0,
                recomputed_tokens: total_tokens,
                boundary_healed_tokens: 0,
                boundary_heal_layer_tokens: 0,
                splice_points: 0,
                cost_model,
            };
        }

        let alignment = align_blocks(prev_blocks, new_blocks);
        let mut ops: Vec<RepairOp> = Vec::new();
        let mut prefix_reused_tokens = 0usize;
        let mut suffix_reused_tokens = 0usize;
        let mut recomputed_tokens = 0usize;
        let mut shifted_tokens = 0usize;
        let mut boundary_healed_tokens = 0usize;
        let mut boundary_heal_layer_tokens = 0usize;
        let mut splice_points = 0usize;

        // 1. Emit exact prefix reuse operations.
        for j in 0..alignment.exact_prefix_blocks {
            let b = &new_blocks[j];
            ops.push(RepairOp::ReusePrefix {
                block_id: b.block_id,
                pos_start: b.pos_start,
                len: b.token_len,
            });
            prefix_reused_tokens += b.token_len;
        }

        // Track splice state across the suffix.
        let mut last_matched_prev_idx: Option<usize> = if alignment.exact_prefix_blocks > 0 {
            Some(alignment.exact_prefix_blocks - 1)
        } else {
            None
        };
        let mut pending_mutated_tokens = 0usize;
        let mut splice_occurred = false;
        let mut cumulative_residual_drift = 0.0f64;

        let mut j = alignment.exact_prefix_blocks;
        while j < new_blocks.len() {
            match alignment.new_to_prev[j] {
                None => {
                    // Coalesce consecutive unmatched new blocks into a single RecomputeSpan.
                    let span_start = new_blocks[j].pos_start;
                    let mut span_len = 0usize;
                    let mut span_blocks = 0usize;
                    while j < new_blocks.len() && alignment.new_to_prev[j].is_none() {
                        span_len += new_blocks[j].token_len;
                        span_blocks += 1;
                        j += 1;
                    }

                    // Determine if this span replaced existing prev blocks (Mutated) or was purely Inserted.
                    let next_prev_match = if j < new_blocks.len() {
                        alignment.new_to_prev[j]
                    } else {
                        Some(prev_blocks.len())
                    };
                    let prev_gap = match (last_matched_prev_idx, next_prev_match) {
                        (Some(lp), Some(np)) => np.saturating_sub(lp + 1),
                        (None, Some(np)) => np,
                        _ => 0,
                    };
                    let reason = if prev_gap > 0 || span_blocks > 0 && prev_gap > 0 {
                        RecomputeReason::Mutated
                    } else {
                        RecomputeReason::Inserted
                    };

                    ops.push(RepairOp::RecomputeSpan {
                        pos_start: span_start,
                        len: span_len,
                        reason,
                    });
                    recomputed_tokens += span_len;
                    pending_mutated_tokens += span_len;
                    splice_occurred = true;
                }
                Some(prev_idx) => {
                    let prev_b = &prev_blocks[prev_idx];
                    let new_b = &new_blocks[j];

                    // Check if previous blocks were deleted immediately before this matched block.
                    let deleted_tokens_before = match last_matched_prev_idx {
                        Some(lp) if prev_idx > lp + 1 => prev_blocks[(lp + 1)..prev_idx]
                            .iter()
                            .map(|b| b.token_len)
                            .sum::<usize>(),
                        None if prev_idx > 0 => prev_blocks[0..prev_idx]
                            .iter()
                            .map(|b| b.token_len)
                            .sum::<usize>(),
                        _ => 0,
                    };
                    if deleted_tokens_before > 0 {
                        pending_mutated_tokens += deleted_tokens_before;
                        splice_occurred = true;
                    }

                    let old_pos = prev_b.pos_start;
                    let new_pos = new_b.pos_start;
                    let delta_pos = new_pos as isize - old_pos as isize;

                    ops.push(RepairOp::RopeShiftReuse {
                        block_id: prev_b.block_id,
                        old_pos,
                        new_pos,
                        delta_pos,
                        len: new_b.token_len,
                    });
                    suffix_reused_tokens += new_b.token_len;
                    if delta_pos != 0 {
                        shifted_tokens += new_b.token_len;
                    }

                    // If we just crossed a splice point (mutation, insertion, or deletion),
                    // compute adaptive boundary healing for this entry block.
                    if splice_occurred {
                        splice_points += 1;
                        let (heal_op, residual_drift) = self.compute_boundary_heal(
                            new_b,
                            prefix_reused_tokens,
                            pending_mutated_tokens,
                            delta_pos,
                        );
                        cumulative_residual_drift += residual_drift;
                        if let Some(op) = heal_op {
                            if let RepairOp::BoundaryHeal {
                                len,
                                ref target_layers,
                                ..
                            } = op
                            {
                                boundary_healed_tokens += len;
                                boundary_heal_layer_tokens += len * target_layers.len();
                            }
                            ops.push(op);
                        }
                        // Reset splice trigger until the next edit boundary.
                        pending_mutated_tokens = 0;
                        splice_occurred = false;
                    }

                    last_matched_prev_idx = Some(prev_idx);
                    j += 1;
                }
            }
        }

        // Analytical accuracy preservation bound in [0.0, 1.0].
        // Unhealed residual drift reduces cosine fidelity from 1.0.
        let accuracy_bound = (1.0 - cumulative_residual_drift).clamp(0.0, 1.0);

        let cost_model = compute_cost_comparison(
            &self.config.model,
            total_tokens,
            prefix_reused_tokens,
            suffix_reused_tokens,
            recomputed_tokens,
            shifted_tokens,
            boundary_heal_layer_tokens,
            accuracy_bound,
        );

        RepairPlan {
            ops,
            total_tokens,
            prefix_reused_tokens,
            suffix_reused_tokens,
            recomputed_tokens,
            boundary_healed_tokens,
            boundary_heal_layer_tokens,
            splice_points,
            cost_model,
        }
    }

    /// Computes minimal boundary halo length and sensitive target layers at a splice point.
    ///
    /// Drift model at token offset `d` into the reused block and layer `l`:
    /// `drift(d, l) = base_coupling * sensitivity(l) * exp(-lambda * d)`
    ///
    /// We pick the minimal halo `h` such that `max_l drift(h, l) <= tol` (capped by
    /// `max_halo_tokens` and `block.token_len`), and select ONLY layers `l` where
    /// `drift(0, l) > tol`.
    fn compute_boundary_heal(
        &self,
        block: &BlockDescriptor,
        prefix_tokens: usize,
        mutated_tokens: usize,
        delta_pos: isize,
    ) -> (Option<RepairOp>, f64) {
        let num_layers = self.config.model.num_layers.max(1);
        let tol = self.config.max_drift_tolerance();
        let lambda = self.config.drift_decay_rate.max(1e-4);

        // Edit fraction relative to anchored context (prefix + edited span).
        let edit_ratio = mutated_tokens as f64 / (prefix_tokens + mutated_tokens + 16) as f64;
        // Shift coupling term: saturates smoothly for large positional shifts.
        let shift_factor = 1.0 + 0.35 * ((delta_pos.unsigned_abs() as f64) / 128.0).min(1.0);
        // Base boundary coupling at d = 0 (bounded in [0, 0.25] for realistic attention softmax dilution).
        let base_coupling = (0.18 * edit_ratio.sqrt() * shift_factor).clamp(0.0, 0.25);

        let mut target_layers = Vec::new();
        let mut max_layer_drift_at_0 = 0.0f64;

        for layer in 0..num_layers {
            let sens = block.sensitivity_for_layer(layer, num_layers);
            let d0 = base_coupling * sens;
            if d0 > max_layer_drift_at_0 {
                max_layer_drift_at_0 = d0;
            }
            if d0 > tol {
                target_layers.push(layer);
            }
        }

        if target_layers.is_empty() || block.token_len == 0 {
            // Drift is already below tolerance across all layers; no healing needed.
            return (None, max_layer_drift_at_0 * 0.25);
        }

        // Solve base_drift * exp(-lambda * h) <= tol  =>  h = ceil(ln(base_drift / tol) / lambda).
        let raw_halo = ((max_layer_drift_at_0 / tol).ln() / lambda).ceil() as usize;
        let max_allowed = self.config.max_halo_tokens.min(block.token_len);
        let halo_len = raw_halo
            .max(self.config.min_halo_tokens.min(max_allowed))
            .min(max_allowed);

        // Residual drift beyond the healed halo (and across unhealed low-sensitivity layers).
        let residual_after_halo = max_layer_drift_at_0 * (-lambda * halo_len as f64).exp();
        // Averaged over the full block and layers, residual drift is tightly bounded.
        let effective_residual = (residual_after_halo * 0.5).min(tol);

        let op = RepairOp::BoundaryHeal {
            pos_start: block.pos_start,
            len: halo_len,
            drift_estimate: max_layer_drift_at_0,
            target_layers,
        };

        (Some(op), effective_residual)
    }
}
