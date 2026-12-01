//! `kvopt-repair`: Adaptive KV-Cache Repair Planner.
//!
//! Detects exact prefix matches, mutated/inserted/deleted middle spans, and
//! shifted reusable suffix blocks via token-weighted block LCS alignment, then
//! emits an explicit, deterministic [`RepairPlan`] with:
//! - [`RepairOp::ReusePrefix`]
//! - [`RepairOp::RecomputeSpan`]
//! - [`RepairOp::RopeShiftReuse`]
//! - [`RepairOp::BoundaryHeal`] (minimal halo + high-sensitivity target layers)
//!
//! Includes an analytical FLOPs, memory-transfer, and accuracy-preservation
//! cost model comparing Cold Prefill vs. Naive Prefix Cache vs. Adaptive KV Repair.

pub mod block;
pub mod cost;
pub mod diff;
pub mod planner;

pub use block::BlockDescriptor;
pub use cost::{compute_cost_comparison, CostComparison, ModelProfile, StrategyMetrics};
pub use diff::{align_blocks, BlockAlignment};
pub use planner::{RecomputeReason, RepairConfig, RepairOp, RepairPlan, RepairPlanner};

#[cfg(test)]
mod tests {
    use super::*;

    fn make_seq(specs: &[(u64, u64, usize)]) -> Vec<BlockDescriptor> {
        let mut pos = 0usize;
        specs
            .iter()
            .map(|&(id, hash, len)| {
                let b = BlockDescriptor::new(id, hash, pos, len);
                pos += len;
                b
            })
            .collect()
    }

    #[test]
    fn exact_prefix_middle_edit_and_shifted_suffix_reuse() {
        // Prev: [B0(256), B1(256), B2(256), B3(512), B4(512)] = 1792 tokens
        let prev = make_seq(&[
            (10, 0xA0, 256),
            (11, 0xA1, 256),
            (12, 0xA2, 256), // will be mutated & resized
            (13, 0xA3, 512), // reusable suffix
            (14, 0xA4, 512), // reusable suffix
        ]);
        // New: B0, B1 unchanged; B2 replaced with B2'(384); B3, B4 shifted by +128
        let new = make_seq(&[
            (10, 0xA0, 256),
            (11, 0xA1, 256),
            (99, 0xFF, 384),
            (13, 0xA3, 512),
            (14, 0xA4, 512),
        ]);

        let planner = RepairPlanner::default();
        let plan = planner.plan(&prev, &new);

        assert_eq!(plan.total_tokens, 1920);
        assert_eq!(plan.prefix_reused_tokens, 512);
        assert_eq!(plan.recomputed_tokens, 384);
        assert_eq!(plan.suffix_reused_tokens, 1024);
        assert_eq!(plan.splice_points, 1);

        // Verify explicit operation sequence and exact delta_pos = +128.
        assert!(matches!(
            plan.ops[0],
            RepairOp::ReusePrefix {
                block_id: 10,
                pos_start: 0,
                len: 256
            }
        ));
        assert!(matches!(
            plan.ops[1],
            RepairOp::ReusePrefix {
                block_id: 11,
                pos_start: 256,
                len: 256
            }
        ));
        assert!(matches!(
            plan.ops[2],
            RepairOp::RecomputeSpan {
                pos_start: 512,
                len: 384,
                reason: RecomputeReason::Mutated
            }
        ));
        assert!(matches!(
            plan.ops[3],
            RepairOp::RopeShiftReuse {
                block_id: 13,
                old_pos: 768,
                new_pos: 896,
                delta_pos: 128,
                len: 512
            }
        ));
        assert!(matches!(
            plan.ops[4],
            RepairOp::BoundaryHeal { pos_start: 896, .. }
        ));
        assert!(matches!(
            plan.ops[5],
            RepairOp::RopeShiftReuse {
                block_id: 14,
                old_pos: 1280,
                new_pos: 1408,
                delta_pos: 128,
                len: 512
            }
        ));

        // Adaptive KV Repair must beat both Cold Prefill and Naive Prefix Cache on FLOPs.
        let cm = &plan.cost_model;
        assert!(cm.adaptive_kv_repair.total_flops < cm.naive_prefix_cache.total_flops);
        assert!(cm.naive_prefix_cache.total_flops < cm.cold_prefill.total_flops);
        assert!(cm.flops_reduction_vs_cold_pct > 70.0);
        assert!(cm.flops_reduction_vs_naive_pct > 60.0);
        assert!(cm.accuracy_preservation_bound >= 0.98);
    }

    #[test]
    fn middle_deletion_produces_negative_rope_delta() {
        // Prev: [B0(256), B1(300), B2(512)]
        let prev = make_seq(&[(1, 0x1, 256), (2, 0x2, 300), (3, 0x3, 512)]);
        // New: B1 deleted -> [B0(256), B2(512)] with delta_pos = -300
        let new = make_seq(&[(1, 0x1, 256), (3, 0x3, 512)]);

        let plan = RepairPlanner::default().plan(&prev, &new);
        assert_eq!(plan.prefix_reused_tokens, 256);
        assert_eq!(plan.recomputed_tokens, 0);
        assert_eq!(plan.suffix_reused_tokens, 512);
        assert_eq!(plan.splice_points, 1);

        let shift_op = plan
            .ops
            .iter()
            .find(|op| matches!(op, RepairOp::RopeShiftReuse { .. }))
            .expect("expected RopeShiftReuse op");
        assert_eq!(
            *shift_op,
            RepairOp::RopeShiftReuse {
                block_id: 3,
                old_pos: 556,
                new_pos: 256,
                delta_pos: -300,
                len: 512,
            }
        );
    }

    #[test]
    fn adaptive_boundary_healing_scales_with_accuracy_budget() {
        let prev = make_seq(&[
            (1, 0x10, 256),
            (2, 0x20, 256),
            (3, 0x30, 512),
        ]);
        let new = make_seq(&[
            (1, 0x10, 256),
            (9, 0x99, 256), // mutated middle
            (3, 0x30, 512), // suffix
        ]);

        // Loose accuracy budget (0.92 -> tol = 0.08)
        let loose_cfg = RepairConfig {
            accuracy_threshold: 0.92,
            max_halo_tokens: 64,
            ..RepairConfig::default()
        };
        // Tight accuracy budget (0.995 -> tol = 0.005)
        let tight_cfg = RepairConfig {
            accuracy_threshold: 0.995,
            max_halo_tokens: 64,
            ..RepairConfig::default()
        };

        let loose_plan = RepairPlanner::new(loose_cfg).plan(&prev, &new);
        let tight_plan = RepairPlanner::new(tight_cfg).plan(&prev, &new);

        assert!(
            tight_plan.boundary_heal_layer_tokens > loose_plan.boundary_heal_layer_tokens,
            "tighter accuracy budget should heal more layer-tokens: tight={} vs loose={}",
            tight_plan.boundary_heal_layer_tokens,
            loose_plan.boundary_heal_layer_tokens
        );
        assert!(
            tight_plan.boundary_healed_tokens >= loose_plan.boundary_healed_tokens,
            "tighter accuracy budget should use >= halo tokens"
        );
        assert!(
            tight_plan.cost_model.accuracy_preservation_bound
                >= loose_plan.cost_model.accuracy_preservation_bound
        );
    }

    #[test]
    fn custom_layer_sensitivity_targets_only_sensitive_layers() {
        let prev = make_seq(&[(1, 0x1, 128), (2, 0x2, 128), (3, 0x3, 256)]);
        let mut new = make_seq(&[(1, 0x1, 128), (9, 0x9, 128), (3, 0x3, 256)]);
        // Only layers 2 and 3 have high sensitivity; all others are near 0.
        let mut sens = vec![0.01f32; 8];
        sens[2] = 0.95;
        sens[3] = 0.90;
        new[2] = new[2].clone().with_layer_sensitivity(sens);

        let mut model = ModelProfile::llama3_8b();
        model.num_layers = 8;
        let cfg = RepairConfig {
            accuracy_threshold: 0.98,
            model,
            ..RepairConfig::default()
        };
        let plan = RepairPlanner::new(cfg).plan(&prev, &new);

        let heal = plan
            .ops
            .iter()
            .find_map(|op| match op {
                RepairOp::BoundaryHeal { target_layers, .. } => Some(target_layers.clone()),
                _ => None,
            })
            .expect("expected BoundaryHeal op");

        assert_eq!(heal, vec![2, 3]);
    }

    #[test]
    fn identical_sequences_produce_zero_recompute_and_zero_heal() {
        let seq = make_seq(&[(1, 0xA, 256), (2, 0xB, 256), (3, 0xC, 512)]);
        let plan = RepairPlanner::default().plan(&seq, &seq);

        assert_eq!(plan.prefix_reused_tokens, 1024);
        assert_eq!(plan.suffix_reused_tokens, 0);
        assert_eq!(plan.recomputed_tokens, 0);
        assert_eq!(plan.boundary_healed_tokens, 0);
        assert_eq!(plan.splice_points, 0);
        assert_eq!(plan.cost_model.adaptive_kv_repair.total_flops, 0.0);
        assert_eq!(plan.cost_model.flops_reduction_vs_cold_pct, 100.0);
    }

    #[test]
    fn cold_start_recomputes_everything() {
        let new = make_seq(&[(1, 0xA, 256), (2, 0xB, 256)]);
        let plan = RepairPlanner::default().plan(&[], &new);

        assert_eq!(plan.recomputed_tokens, 512);
        assert_eq!(plan.prefix_reused_tokens, 0);
        assert_eq!(plan.suffix_reused_tokens, 0);
        assert_eq!(
            plan.ops,
            vec![RepairOp::RecomputeSpan {
                pos_start: 0,
                len: 512,
                reason: RecomputeReason::ColdStart,
            }]
        );
    }

    #[test]
    fn multiple_splices_and_pure_insertion() {
        // Prev: [B0(256), B1(256), B2(256), B3(512)]
        let prev = make_seq(&[
            (1, 0x1, 256),
            (2, 0x2, 256),
            (3, 0x3, 256),
            (4, 0x4, 512),
        ]);
        // New: [B0(256), INS(128), B1(256), B2'(192), B3(512)]
        // B1 shifts by +128; B3 shifts by +128 + (192 - 256) = +64.
        let new = make_seq(&[
            (1, 0x1, 256),
            (50, 0x50, 128), // pure insertion
            (2, 0x2, 256),   // reused, delta = +128
            (60, 0x60, 192), // mutated B2
            (4, 0x4, 512),   // reused, delta = +64
        ]);

        let plan = RepairPlanner::default().plan(&prev, &new);
        assert_eq!(plan.prefix_reused_tokens, 256);
        assert_eq!(plan.recomputed_tokens, 128 + 192);
        assert_eq!(plan.suffix_reused_tokens, 256 + 512);
        assert_eq!(plan.splice_points, 2);

        assert!(plan.ops.iter().any(|op| matches!(
            op,
            RepairOp::RecomputeSpan {
                pos_start: 256,
                len: 128,
                reason: RecomputeReason::Inserted
            }
        )));
        assert!(plan.ops.iter().any(|op| matches!(
            op,
            RepairOp::RopeShiftReuse {
                block_id: 2,
                delta_pos: 128,
                ..
            }
        )));
        assert!(plan.ops.iter().any(|op| matches!(
            op,
            RepairOp::RopeShiftReuse {
                block_id: 4,
                delta_pos: 64,
                ..
            }
        )));
    }
}
