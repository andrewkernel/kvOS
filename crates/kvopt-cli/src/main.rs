//! `kvopt`: CLI and reproducible benchmark harness for the KVOpt LLM context optimization engine.

mod json;

use std::collections::HashMap;
use std::env;
use std::fs;
use std::hint::black_box;
use std::path::PathBuf;
use std::process;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use json::{jbool, jnum, jstr, ju64, jusize, obj, parse_json, JsonValue};
use kvopt_engine::{AttentionFidelity, EngineOptions, KvOptEngine, OptimizationReport};
use kvopt_ffi::{
    has_neon_simd, kv_drift_metrics_f32, rope_shift_f16, rope_shift_f32, QuantMode, RopeLayout,
};
use kvopt_hw::{
    allocate_blocks, plan_resources, probe_hardware, AllocationConstraints, AllocatorConfig,
    BlockDemand, HardwareProfile, ModelSpec, ResourcePlan,
};
use kvopt_prioritizer::{
    AiEndpointConfig, AiError, AiScorerBackend, ContextPrioritizer, ContextSegment,
    DeterministicPrioritizer, DropReason, HybridPrioritizer, PrioritizeRequest, SegmentRole,
};
use kvopt_repair::{ModelProfile, RecomputeReason, RepairConfig, RepairOp, StrategyMetrics};

const MIB: f64 = 1024.0 * 1024.0;
const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        print_usage();
        return;
    }

    let result = match args[0].as_str() {
        "hw-info" => cmd_hw_info(&args[1..]),
        "optimize" => cmd_optimize(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
        other => Err(format!("unknown subcommand: '{other}'\nRun `kvopt --help` for usage.")),
    };

    if let Err(err) = result {
        eprintln!("error: {err}");
        process::exit(1);
    }
}

fn print_usage() {
    println!("kvopt — Adaptive LLM Context Optimization & KV-Cache Repair Engine");
    println!();
    println!("USAGE:");
    println!("    kvopt <SUBCOMMAND> [OPTIONS]");
    println!();
    println!("SUBCOMMANDS:");
    println!("    hw-info   [--model 8b|14b|32b] [--json]");
    println!("              Probe host hardware and print recommended KV-cache allocation.");
    println!("    optimize  [--model 8b|14b|32b] [--budget <tokens>] [--mode deterministic|hybrid]");
    println!("              [--ai-endpoint <url>] [--input <path.json>] [--json]");
    println!("              Run context prioritization + adaptive KV repair on a multi-turn workload.");
    println!("    bench     [--json]");
    println!("              Run the full reproducible benchmark suite (end-to-end repair, NEON vs scalar,");
    println!("              prioritization quality/reproducibility, and hardware allocator ablation).");
}

fn parse_model(name: &str) -> Result<(ModelSpec, ModelProfile), String> {
    match name.to_ascii_lowercase().as_str() {
        "8b" | "llama8b" | "llama-8b" => Ok((ModelSpec::llama_8b_q4(), ModelProfile::llama3_8b())),
        "14b" | "qwen14b" | "qwen-14b" => Ok((ModelSpec::qwen_14b_q4(), ModelProfile::qwen25_14b())),
        "32b" | "qwen32b" | "qwen-32b" => Ok((ModelSpec::qwen_32b_q4(), ModelProfile::llama3_70b())),
        other => Err(format!("unknown model '{other}' (expected 8b, 14b, or 32b)")),
    }
}

fn model_name_from_params(params_b: f64) -> &'static str {
    if params_b <= 10.5 {
        "8b"
    } else if params_b <= 22.0 {
        "14b"
    } else {
        "32b"
    }
}

fn unique_temp_slab(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    env::temp_dir().join(format!("kvopt_cli_{tag}_{nanos}.slab"))
}

fn role_to_str(role: SegmentRole) -> &'static str {
    match role {
        SegmentRole::System => "system",
        SegmentRole::ToolOutput => "tool",
        SegmentRole::RagChunk => "rag",
        SegmentRole::ConversationTurn => "conversation",
        SegmentRole::CodeBlock => "code",
        SegmentRole::Query => "query",
    }
}

fn parse_role(s: &str) -> SegmentRole {
    match s.to_ascii_lowercase().as_str() {
        "system" | "sys" => SegmentRole::System,
        "tool" | "tool_output" | "tooloutput" => SegmentRole::ToolOutput,
        "rag" | "rag_chunk" | "ragchunk" | "doc" | "document" => SegmentRole::RagChunk,
        "conversation" | "conversation_turn" | "history" | "turn" | "chat" => {
            SegmentRole::ConversationTurn
        }
        "code" | "code_block" | "codeblock" => SegmentRole::CodeBlock,
        "query" | "user" | "question" => SegmentRole::Query,
        _ => SegmentRole::RagChunk,
    }
}

fn drop_reason_to_str(reason: DropReason) -> &'static str {
    match reason {
        DropReason::ExactDuplicate => "exact_duplicate",
        DropReason::NearDuplicate => "near_duplicate",
        DropReason::BelowMinScore => "below_min_score",
        DropReason::BudgetExceeded => "budget_exceeded",
    }
}

fn recompute_reason_to_str(reason: RecomputeReason) -> &'static str {
    match reason {
        RecomputeReason::ColdStart => "ColdStart",
        RecomputeReason::Inserted => "Inserted",
        RecomputeReason::Mutated => "Mutated",
        RecomputeReason::AccuracyFallback => "AccuracyFallback",
    }
}

fn hardware_plan_to_json(hw: &HardwareProfile, model: &ModelSpec, plan: &ResourcePlan) -> JsonValue {
    obj(vec![
        (
            "hardware",
            obj(vec![
                ("os", jstr(&hw.os)),
                ("arch", jstr(&hw.arch)),
                ("cpu_brand", jstr(&hw.cpu_brand)),
                ("is_apple_silicon", jbool(hw.is_apple_silicon)),
                ("is_unified_memory", jbool(hw.is_unified_memory)),
                ("neon_simd", jbool(has_neon_simd())),
                ("total_cores", ju64(hw.total_cores as u64)),
                ("p_cores", ju64(hw.p_cores as u64)),
                ("e_cores", ju64(hw.e_cores as u64)),
                ("total_ram_bytes", ju64(hw.total_ram_bytes)),
                ("available_ram_bytes", ju64(hw.available_ram_bytes)),
                ("free_ram_bytes", ju64(hw.free_ram_bytes)),
                ("wired_ram_bytes", ju64(hw.wired_ram_bytes)),
                ("compressed_ram_bytes", ju64(hw.compressed_ram_bytes)),
                ("memory_pressure", jstr(format!("{}", hw.memory_pressure))),
                ("cache_line_bytes", ju64(hw.cache_line_bytes as u64)),
                ("page_size_bytes", ju64(hw.page_size_bytes as u64)),
                ("l2_cache_bytes", ju64(hw.l2_cache_bytes)),
                ("memory_bandwidth_gbps", jnum(hw.memory_bandwidth_gbps)),
                ("nvme_read_gbps", jnum(hw.nvme_read_gbps)),
                ("nvme_write_gbps", jnum(hw.nvme_write_gbps)),
                ("nvme_random_read_us", jnum(hw.nvme_random_read_us)),
            ]),
        ),
        (
            "model",
            obj(vec![
                ("name", jstr(&model.name)),
                ("param_count_billions", jnum(model.param_count_billions)),
                ("weight_bytes", ju64(model.weight_bytes)),
                (
                    "activation_bytes",
                    ju64(model.estimated_activation_working_set_bytes()),
                ),
                ("num_layers", ju64(model.num_layers as u64)),
                ("num_kv_heads", ju64(model.num_kv_heads as u64)),
                ("head_dim", ju64(model.head_dim as u64)),
            ]),
        ),
        (
            "resource_plan",
            obj(vec![
                ("l1_dram_budget_bytes", ju64(plan.l1_dram_budget_bytes)),
                ("l2_nvme_budget_bytes", ju64(plan.l2_nvme_budget_bytes)),
                (
                    "model_and_activation_bytes",
                    ju64(plan.model_and_activation_bytes),
                ),
                ("os_reserve_bytes", ju64(plan.os_reserve_bytes)),
                ("ram_headroom_bytes", jnum(plan.ram_headroom_bytes as f64)),
                (
                    "unified_memory_contention",
                    jbool(plan.unified_memory_contention),
                ),
                ("default_codec", jstr(format!("{}", plan.default_codec))),
                ("use_direct_io", jbool(plan.use_direct_io)),
                ("async_write_behind", jbool(plan.async_write_behind)),
                ("io_threads", ju64(plan.io_threads as u64)),
                ("simd_repair_threads", ju64(plan.simd_repair_threads as u64)),
                (
                    "prefetch_depth_layers",
                    ju64(plan.prefetch_depth_layers as u64),
                ),
                ("rationale", jstr(&plan.rationale)),
            ]),
        ),
    ])
}

fn strategy_metrics_to_json(m: &StrategyMetrics) -> JsonValue {
    obj(vec![
        (
            "recomputed_tokens_effective",
            jnum(m.recomputed_tokens_effective),
        ),
        ("reused_tokens", jusize(m.reused_tokens)),
        ("total_flops", jnum(m.total_flops)),
        ("kv_bytes_transferred", ju64(m.kv_bytes_transferred)),
        ("accuracy_bound", jnum(m.accuracy_bound)),
    ])
}

fn fidelity_to_json(f: &AttentionFidelity) -> JsonValue {
    obj(vec![
        ("cosine_similarity", jnum(f.cosine_similarity as f64)),
        ("relative_l2_error", jnum(f.relative_l2_error as f64)),
        ("max_abs_diff", jnum(f.max_abs_diff as f64)),
        ("kl_divergence", jnum(f.kl_divergence as f64)),
        (
            "unshifted_cosine_similarity",
            jnum(f.unshifted_cosine_similarity as f64),
        ),
        (
            "unshifted_relative_l2_error",
            jnum(f.unshifted_relative_l2_error as f64),
        ),
    ])
}

/* =========================================================================
 * Subcommand: hw-info
 * ========================================================================= */

fn cmd_hw_info(args: &[String]) -> Result<(), String> {
    let mut model_name = "14b".to_string();
    let mut as_json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" if i + 1 < args.len() => {
                model_name = args[i + 1].clone();
                i += 2;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            flag => return Err(format!("unrecognized flag for hw-info: {flag}")),
        }
    }

    let hw = probe_hardware();
    let (model, _) = parse_model(&model_name)?;
    let cfg = AllocatorConfig::default();
    let plan = plan_resources(&hw, &model, &cfg);

    if as_json {
        println!("{}", hardware_plan_to_json(&hw, &model, &plan).to_json_string());
        return Ok(());
    }

    println!("=== KVOpt Hardware Profile ===");
    println!("Host CPU            : {} ({} / {})", hw.cpu_brand, hw.os, hw.arch);
    println!(
        "Apple Silicon / UMA : {} / {}",
        hw.is_apple_silicon, hw.is_unified_memory
    );
    println!("NEON SIMD Bridge    : {}", has_neon_simd());
    println!(
        "Core Topology       : {} total ({} P-cores, {} E-cores)",
        hw.total_cores, hw.p_cores, hw.e_cores
    );
    println!(
        "Memory              : {:.2} GiB total | {:.2} GiB avail | {:.2} GiB free | {:.2} GiB wired | {:.2} GiB compressed",
        hw.total_ram_bytes as f64 / GIB,
        hw.available_ram_bytes as f64 / GIB,
        hw.free_ram_bytes as f64 / GIB,
        hw.wired_ram_bytes as f64 / GIB,
        hw.compressed_ram_bytes as f64 / GIB
    );
    println!("Memory Pressure     : {}", hw.memory_pressure);
    println!(
        "Cache / Page        : {} B cache line | {} B page | {:.1} MiB L2",
        hw.cache_line_bytes,
        hw.page_size_bytes,
        hw.l2_cache_bytes as f64 / MIB
    );
    println!(
        "Bandwidth Profile   : DRAM {:.1} GB/s | NVMe R {:.1} GB/s / W {:.1} GB/s ({:.0} us random read)",
        hw.memory_bandwidth_gbps, hw.nvme_read_gbps, hw.nvme_write_gbps, hw.nvme_random_read_us
    );
    println!();
    println!("=== Recommended KV-Cache Allocation ({}) ===", model.name);
    println!(
        "Model + Activations : {:.2} GiB (weights {:.2} GiB, activations {:.2} GiB)",
        plan.model_and_activation_bytes as f64 / GIB,
        model.weight_bytes as f64 / GIB,
        model.estimated_activation_working_set_bytes() as f64 / GIB
    );
    println!(
        "OS Safety Reserve   : {:.2} GiB | RAM Headroom: {:.2} GiB",
        plan.os_reserve_bytes as f64 / GIB,
        plan.ram_headroom_bytes as f64 / GIB
    );
    println!("Unified Contention  : {}", plan.unified_memory_contention);
    println!(
        "L1 DRAM Budget      : {:.2} MiB ({:.2} GiB)",
        plan.l1_dram_budget_bytes as f64 / MIB,
        plan.l1_dram_budget_bytes as f64 / GIB
    );
    println!(
        "L2 NVMe Budget      : {:.2} GiB",
        plan.l2_nvme_budget_bytes as f64 / GIB
    );
    println!(
        "Default Codec       : {} (Direct I/O: {}, Async Write-Behind: {})",
        plan.default_codec, plan.use_direct_io, plan.async_write_behind
    );
    println!(
        "Concurrency         : {} NVMe I/O threads | {} SIMD repair threads | {} layers prefetch",
        plan.io_threads, plan.simd_repair_threads, plan.prefetch_depth_layers
    );
    println!("Rationale           : {}", plan.rationale);

    Ok(())
}

/* =========================================================================
 * Subcommand: optimize
 * ========================================================================= */

struct OptimizeInput {
    model: Option<String>,
    budget: Option<usize>,
    mode: Option<String>,
    ai_endpoint: Option<String>,
    query: Option<String>,
    prev_segments: Option<Vec<ContextSegment>>,
    segments: Vec<ContextSegment>,
}

fn parse_segment_array(arr: &[JsonValue]) -> Result<Vec<ContextSegment>, String> {
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let id = item
            .get("id")
            .and_then(|v| v.as_str())
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("seg-{idx}"));
        let role = item
            .get("role")
            .and_then(|v| v.as_str())
            .map(parse_role)
            .unwrap_or(SegmentRole::RagChunk);
        let content = item
            .get("content")
            .or_else(|| item.get("text"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        let mut seg = ContextSegment::new(id, role, content).with_original_index(idx);
        if let Some(toks) = item
            .get("token_count")
            .or_else(|| item.get("tokens"))
            .and_then(|v| v.as_usize())
        {
            if toks > 0 {
                seg = seg.with_token_count(toks);
            }
        }
        if let Some(pinned) = item.get("pinned").and_then(|v| v.as_bool()) {
            seg = seg.with_pinned(pinned);
        }
        if let Some(is_sink) = item.get("is_sink").and_then(|v| v.as_bool()) {
            seg = seg.with_sink(is_sink);
        }
        out.push(seg);
    }
    Ok(out)
}

fn load_optimize_input(path: &str) -> Result<OptimizeInput, String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("failed to read '{path}': {e}"))?;
    let val = parse_json(&raw).map_err(|e| format!("invalid JSON in '{path}': {e}"))?;

    let model = val
        .get("model")
        .and_then(|v| v.as_str())
        .map(ToString::to_string)
        .or_else(|| {
            val.get("model_params_b")
                .and_then(|v| v.as_f64())
                .map(|p| model_name_from_params(p).to_string())
        });
    let budget = val.get("budget").and_then(|v| v.as_usize());
    let mode = val
        .get("mode")
        .and_then(|v| v.as_str())
        .map(ToString::to_string);
    let ai_endpoint = val
        .get("ai_endpoint")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    let query = val
        .get("query")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(ToString::to_string);

    let segments_arr = val
        .get("segments")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "input JSON must contain a 'segments' array".to_string())?;
    let segments = parse_segment_array(segments_arr)?;

    let prev_segments = match val.get("prev_segments").and_then(|v| v.as_array()) {
        Some(arr) if !arr.is_empty() => Some(parse_segment_array(arr)?),
        _ => None,
    };

    Ok(OptimizeInput {
        model,
        budget,
        mode,
        ai_endpoint,
        query,
        prev_segments,
        segments,
    })
}

fn assemble_optimized_prompt(report: &OptimizationReport) -> String {
    let mut parts = Vec::with_capacity(report.prioritization.selected.len());
    for sel in &report.prioritization.selected {
        let seg = &sel.segment;
        let label = match seg.role {
            SegmentRole::System => "[System]",
            SegmentRole::RagChunk => "[Context]",
            SegmentRole::CodeBlock => "[Code]",
            SegmentRole::ToolOutput => "[Tool]",
            SegmentRole::ConversationTurn => "[History]",
            SegmentRole::Query => "[Query]",
        };
        parts.push(format!("{label}\n{}", seg.content));
    }
    parts.join("\n\n")
}

fn build_optimize_json(
    mode_name: &str,
    model_spec: &ModelSpec,
    input_segments: &[ContextSegment],
    report: &OptimizationReport,
) -> JsonValue {
    let mut kept_map: HashMap<usize, &kvopt_prioritizer::SelectedSegment> = HashMap::new();
    for sel in &report.prioritization.selected {
        kept_map.insert(sel.segment.original_index, sel);
    }
    let mut drop_map: HashMap<usize, &kvopt_prioritizer::DroppedSegment> = HashMap::new();
    for drp in &report.prioritization.dropped {
        drop_map.insert(drp.original_index, drp);
    }

    let mut seg_rows = Vec::with_capacity(input_segments.len());
    for seg in input_segments {
        let preview: String = seg.content.chars().take(160).collect();
        if let Some(sel) = kept_map.get(&seg.original_index) {
            let bd = &sel.breakdown;
            seg_rows.push(obj(vec![
                ("id", jstr(&seg.id)),
                ("role", jstr(role_to_str(seg.role))),
                ("status", jstr("kept")),
                ("drop_reason", JsonValue::Null),
                ("original_index", jusize(seg.original_index)),
                ("token_count", jusize(sel.segment.token_count)),
                ("pinned", jbool(seg.pinned)),
                ("is_sink", jbool(seg.is_sink)),
                ("content_preview", jstr(preview)),
                (
                    "salience",
                    obj(vec![
                        ("query_relevance", jnum(bd.query_relevance)),
                        ("role_weight", jnum(bd.role_weight)),
                        ("recency", jnum(bd.recency)),
                        ("sink_boost", jnum(bd.attention_sink)),
                        ("info_density", jnum(bd.info_density)),
                        ("deterministic_score", jnum(bd.deterministic_score)),
                        (
                            "ai_score",
                            bd.ai_score.map(jnum).unwrap_or(JsonValue::Null),
                        ),
                        ("final_score", jnum(bd.final_score)),
                    ]),
                ),
            ]));
        } else {
            let drp = drop_map.get(&seg.original_index);
            let (status, reason_str) = match drp.map(|d| d.reason) {
                Some(DropReason::ExactDuplicate) => ("deduplicated", Some("exact_duplicate")),
                Some(DropReason::NearDuplicate) => ("deduplicated", Some("near_duplicate")),
                Some(r) => ("pruned", Some(drop_reason_to_str(r))),
                None => ("pruned", Some("budget_exceeded")),
            };
            seg_rows.push(obj(vec![
                ("id", jstr(&seg.id)),
                ("role", jstr(role_to_str(seg.role))),
                ("status", jstr(status)),
                (
                    "drop_reason",
                    reason_str.map(jstr).unwrap_or(JsonValue::Null),
                ),
                ("original_index", jusize(seg.original_index)),
                ("token_count", jusize(seg.token_count)),
                ("pinned", jbool(seg.pinned)),
                ("is_sink", jbool(seg.is_sink)),
                ("content_preview", jstr(preview)),
                ("salience", JsonValue::Null),
            ]));
        }
    }

    let ops_json: Vec<JsonValue> = report
        .repair_plan
        .ops
        .iter()
        .map(|op| match op {
            RepairOp::ReusePrefix {
                block_id,
                pos_start,
                len,
            } => obj(vec![
                ("type", jstr("ReusePrefix")),
                ("block_id", jstr(format!("0x{block_id:016x}"))),
                ("pos_start", jusize(*pos_start)),
                ("len", jusize(*len)),
            ]),
            RepairOp::RecomputeSpan {
                pos_start,
                len,
                reason,
            } => obj(vec![
                ("type", jstr("RecomputeSpan")),
                ("pos_start", jusize(*pos_start)),
                ("len", jusize(*len)),
                ("reason", jstr(recompute_reason_to_str(*reason))),
            ]),
            RepairOp::RopeShiftReuse {
                block_id,
                old_pos,
                new_pos,
                delta_pos,
                len,
            } => obj(vec![
                ("type", jstr("RopeShiftReuse")),
                ("block_id", jstr(format!("0x{block_id:016x}"))),
                ("old_pos", jusize(*old_pos)),
                ("new_pos", jusize(*new_pos)),
                ("delta_pos", jnum(*delta_pos as f64)),
                ("len", jusize(*len)),
            ]),
            RepairOp::BoundaryHeal {
                pos_start,
                len,
                drift_estimate,
                target_layers,
            } => obj(vec![
                ("type", jstr("BoundaryHeal")),
                ("pos_start", jusize(*pos_start)),
                ("len", jusize(*len)),
                ("drift_estimate", jnum(*drift_estimate)),
                (
                    "target_layers",
                    JsonValue::Array(target_layers.iter().map(|&l| jusize(l)).collect()),
                ),
            ]),
        })
        .collect();

    let cm = &report.repair_plan.cost_model;
    let optimized_prompt = assemble_optimized_prompt(report);

    obj(vec![
        ("mode", jstr(mode_name)),
        (
            "hardware",
            hardware_plan_to_json(&report.hardware, model_spec, &report.resource_plan),
        ),
        (
            "prioritization",
            obj(vec![
                (
                    "total_input_tokens",
                    jusize(report.prioritization.total_input_tokens),
                ),
                (
                    "total_output_tokens",
                    jusize(report.prioritization.total_output_tokens),
                ),
                ("tokens_saved", jusize(report.prioritization.tokens_saved)),
                (
                    "compression_ratio",
                    jnum(report.prioritization.compression_ratio()),
                ),
                (
                    "dedup_dropped_count",
                    jusize(report.prioritization.dedup_dropped_count),
                ),
                (
                    "used_ai_fallback",
                    jbool(report.prioritization.used_ai_fallback),
                ),
                (
                    "fallback_reason",
                    report
                        .prioritization
                        .fallback_reason
                        .as_ref()
                        .map(jstr)
                        .unwrap_or(JsonValue::Null),
                ),
                ("latency_us", ju64(report.prioritization.elapsed_us)),
                ("segments", JsonValue::Array(seg_rows)),
            ]),
        ),
        (
            "repair_plan",
            obj(vec![
                ("total_tokens", jusize(report.repair_plan.total_tokens)),
                (
                    "prefix_reused_tokens",
                    jusize(report.repair_plan.prefix_reused_tokens),
                ),
                (
                    "recomputed_tokens",
                    jusize(report.repair_plan.recomputed_tokens),
                ),
                (
                    "suffix_reused_tokens",
                    jusize(report.repair_plan.suffix_reused_tokens),
                ),
                (
                    "boundary_healed_tokens",
                    jusize(report.repair_plan.boundary_healed_tokens),
                ),
                (
                    "boundary_heal_layer_tokens",
                    jusize(report.repair_plan.boundary_heal_layer_tokens),
                ),
                ("splice_points", jusize(report.repair_plan.splice_points)),
                ("ops", JsonValue::Array(ops_json)),
                (
                    "cost_comparison",
                    obj(vec![
                        ("cold_prefill", strategy_metrics_to_json(&cm.cold_prefill)),
                        (
                            "naive_prefix_cache",
                            strategy_metrics_to_json(&cm.naive_prefix_cache),
                        ),
                        (
                            "adaptive_kv_repair",
                            strategy_metrics_to_json(&cm.adaptive_kv_repair),
                        ),
                        (
                            "flops_reduction_vs_cold_pct",
                            jnum(cm.flops_reduction_vs_cold_pct),
                        ),
                        (
                            "flops_reduction_vs_naive_pct",
                            jnum(cm.flops_reduction_vs_naive_pct),
                        ),
                        (
                            "accuracy_preservation_bound",
                            jnum(cm.accuracy_preservation_bound),
                        ),
                    ]),
                ),
            ]),
        ),
        (
            "execution",
            obj(vec![
                ("dram_hits", ju64(report.dram_hits)),
                ("nvme_hits", ju64(report.nvme_hits)),
                ("cache_misses", ju64(report.cache_misses)),
                ("blocks_rope_shifted", jusize(report.blocks_rope_shifted)),
                (
                    "blocks_boundary_healed",
                    jusize(report.blocks_boundary_healed),
                ),
                ("compression_ratio", jnum(report.kv_stats.compression_ratio)),
                ("raw_bytes_stored", ju64(report.kv_stats.raw_bytes_stored)),
                (
                    "compressed_bytes_stored",
                    ju64(report.kv_stats.compressed_bytes_stored),
                ),
                ("memory_saved_bytes", ju64(report.memory_saved_bytes)),
                (
                    "prioritization_latency_us",
                    ju64(report.prioritization_latency_us),
                ),
                ("repair_latency_us", ju64(report.repair_latency_us)),
                ("total_latency_us", ju64(report.total_latency_us)),
                (
                    "attention_fidelity",
                    report
                        .attention_fidelity
                        .as_ref()
                        .map(fidelity_to_json)
                        .unwrap_or(JsonValue::Null),
                ),
            ]),
        ),
        ("optimized_prompt", jstr(optimized_prompt)),
    ])
}

fn cmd_optimize(args: &[String]) -> Result<(), String> {
    let mut model_name: Option<String> = None;
    let mut token_budget: Option<usize> = None;
    let mut mode: Option<String> = None;
    let mut ai_endpoint: Option<String> = None;
    let mut input_path: Option<String> = None;
    let mut as_json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" if i + 1 < args.len() => {
                model_name = Some(args[i + 1].clone());
                i += 2;
            }
            "--budget" if i + 1 < args.len() => {
                token_budget = Some(
                    args[i + 1]
                        .parse()
                        .map_err(|_| format!("invalid --budget value '{}'", args[i + 1]))?,
                );
                i += 2;
            }
            "--mode" if i + 1 < args.len() => {
                mode = Some(args[i + 1].clone());
                i += 2;
            }
            "--ai-endpoint" if i + 1 < args.len() => {
                ai_endpoint = Some(args[i + 1].clone());
                i += 2;
            }
            "--input" if i + 1 < args.len() => {
                input_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            flag => return Err(format!("unrecognized flag for optimize: {flag}")),
        }
    }

    let custom_input = match &input_path {
        Some(p) => Some(load_optimize_input(p)?),
        None => None,
    };

    let resolved_model = model_name
        .or_else(|| custom_input.as_ref().and_then(|c| c.model.clone()))
        .unwrap_or_else(|| "14b".to_string());
    let resolved_budget = token_budget
        .or_else(|| custom_input.as_ref().and_then(|c| c.budget))
        .unwrap_or(1600);
    let resolved_mode = mode
        .or_else(|| custom_input.as_ref().and_then(|c| c.mode.clone()))
        .unwrap_or_else(|| "deterministic".to_string());
    let resolved_ai_endpoint = ai_endpoint
        .or_else(|| custom_input.as_ref().and_then(|c| c.ai_endpoint.clone()))
        .unwrap_or_else(|| "http://127.0.0.1:11434/v1/embeddings".to_string());

    let (model_spec, model_profile) = parse_model(&resolved_model)?;
    let slab_path = unique_temp_slab("optimize");

    let mut opts = EngineOptions::new(&slab_path);
    opts.model_spec = model_spec.clone();
    opts.repair_config = RepairConfig {
        model: model_profile,
        ..RepairConfig::default()
    };
    opts.kv_block_tokens = 64;
    opts.kv_num_heads = 8;
    opts.kv_head_dim = 128;
    opts.dram_bytes_override = Some(opts.block_raw_bytes() * 8);
    opts.nvme_bytes_override = Some(64 * 1024 * 1024);
    opts.use_direct_io_override = Some(false);

    let mut engine = KvOptEngine::new(opts).map_err(|e| e.to_string())?;

    let prioritizer: Box<dyn ContextPrioritizer> = match resolved_mode.as_str() {
        "deterministic" => Box::new(DeterministicPrioritizer::default()),
        "hybrid" => {
            let mut cfg = AiEndpointConfig::default();
            cfg.endpoint_url = resolved_ai_endpoint;
            cfg.timeout_ms = 100;
            cfg.latency_budget_ms = 150;
            Box::new(HybridPrioritizer::from_config(0.5, cfg))
        }
        other => {
            let _ = fs::remove_file(&slab_path);
            return Err(format!(
                "unknown --mode '{other}' (expected deterministic or hybrid)"
            ));
        }
    };

    let (rep1_opt, rep2, final_input_segs) = if let Some(inp) = custom_input {
        let rep1_opt = if let Some(prev_segs) = inp.prev_segments {
            let mut req1 = PrioritizeRequest::new(prev_segs, resolved_budget);
            if let Some(ref q) = inp.query {
                req1 = req1.with_query(q.clone());
            }
            Some(
                engine
                    .optimize_turn(&req1, prioritizer.as_ref(), false)
                    .map_err(|e| e.to_string())?,
            )
        } else {
            None
        };

        let mut req2 = PrioritizeRequest::new(inp.segments.clone(), resolved_budget);
        if let Some(ref q) = inp.query {
            req2 = req2.with_query(q.clone());
        }
        let rep2 = engine
            .optimize_turn(&req2, prioritizer.as_ref(), true)
            .map_err(|e| e.to_string())?;
        (rep1_opt, rep2, req2.segments)
    } else {
        let turn1 = build_agentic_turn1();
        let req1 = PrioritizeRequest::new(turn1, resolved_budget);
        let rep1 = engine
            .optimize_turn(&req1, prioritizer.as_ref(), false)
            .map_err(|e| e.to_string())?;

        let turn2 = build_agentic_turn2();
        let req2 = PrioritizeRequest::new(turn2, resolved_budget);
        let rep2 = engine
            .optimize_turn(&req2, prioritizer.as_ref(), true)
            .map_err(|e| e.to_string())?;
        (Some(rep1), rep2, req2.segments)
    };

    if as_json {
        let payload = build_optimize_json(
            prioritizer.name(),
            &model_spec,
            &final_input_segs,
            &rep2,
        );
        println!("{}", payload.to_json_string());
        drop(engine);
        let _ = fs::remove_file(&slab_path);
        return Ok(());
    }

    println!("=== KVOpt Context Optimization & Adaptive KV Repair ===");
    println!(
        "Mode                : {} (fallback_used={})",
        prioritizer.name(),
        rep2.prioritization.used_ai_fallback
    );
    if let Some(ref rep1) = rep1_opt {
        println!(
            "Turn 1 (Cold)       : input={} tok -> kept={} tok (saved {} tok, {} dups dropped) | prefill={} tok",
            rep1.prioritization.total_input_tokens,
            rep1.prioritization.total_output_tokens,
            rep1.tokens_saved_prioritization,
            rep1.prioritization.dedup_dropped_count,
            rep1.tokens_recomputed
        );
    }
    println!(
        "Turn 2 (Edit)       : input={} tok -> kept={} tok (saved {} tok, {} dups dropped)",
        rep2.prioritization.total_input_tokens,
        rep2.prioritization.total_output_tokens,
        rep2.tokens_saved_prioritization,
        rep2.prioritization.dedup_dropped_count
    );
    println!(
        "Adaptive KV Plan    : prefix_reuse={} tok | recompute={} tok | rope_shift_reuse={} tok | halo_heal={} tok",
        rep2.tokens_reused_prefix,
        rep2.tokens_recomputed,
        rep2.tokens_reused_suffix,
        rep2.repair_plan.boundary_healed_tokens
    );
    println!(
        "FLOPs Savings       : {:.1}% vs Cold Prefill ({:.2} GFLOPs avoided) | {:.1}% vs Naive Prefix Cache",
        rep2.flops_reduction_vs_cold_pct,
        rep2.flops_avoided_vs_cold / 1e9,
        rep2.flops_reduction_vs_naive_pct
    );
    println!(
        "KVVault Storage     : DRAM hits={} | NVMe hits={} | misses={} | compression={:.2}x | saved={:.2} MiB",
        rep2.dram_hits,
        rep2.nvme_hits,
        rep2.cache_misses,
        rep2.kv_stats.compression_ratio,
        rep2.memory_saved_bytes as f64 / MIB
    );
    println!(
        "Latency             : prioritize={} us | repair={} us | total={} us",
        rep2.prioritization_latency_us, rep2.repair_latency_us, rep2.total_latency_us
    );
    if let Some(ref fid) = rep2.attention_fidelity {
        println!(
            "Attention Fidelity  : cosine={:.6} | rel_L2={:.6} | KL={:.6} (vs unshifted cosine={:.6})",
            fid.cosine_similarity,
            fid.relative_l2_error,
            fid.kl_divergence,
            fid.unshifted_cosine_similarity
        );
    }

    drop(engine);
    let _ = fs::remove_file(&slab_path);
    Ok(())
}

fn build_agentic_turn1() -> Vec<ContextSegment> {
    vec![
        ContextSegment::new(
            "sys",
            SegmentRole::System,
            "You are KVOpt-Agent, an expert Rust and C++ systems engineer optimizing LLM KV caches.",
        )
        .with_token_count(256)
        .with_original_index(0),
        ContextSegment::new(
            "rag-arch",
            SegmentRole::RagChunk,
            "KVVault uses a two-tier L1 DRAM + L2 NVMe slab engine with F_NOCACHE direct IO and INT8 quantization.",
        )
        .with_token_count(256)
        .with_original_index(1),
        ContextSegment::new(
            "rag-arch-dup",
            SegmentRole::RagChunk,
            "KVVault uses a two-tier L1 DRAM + L2 NVMe slab engine with F_NOCACHE direct IO and INT8 quantization.",
        )
        .with_token_count(256)
        .with_original_index(2),
        ContextSegment::new(
            "tool-log",
            SegmentRole::ToolOutput,
            "ok ok ok ok ok ok ok ok ok ok ok ok ok ok ok ok ok ok ok ok",
        )
        .with_token_count(256)
        .with_original_index(3),
        ContextSegment::new(
            "code-kernels",
            SegmentRole::CodeBlock,
            "int32_t kvopt_rope_shift_f32(float* keys, size_t seq_len, size_t num_heads, size_t head_dim, int32_t delta_pos);",
        )
        .with_token_count(512)
        .with_original_index(4),
        ContextSegment::new(
            "code-repair",
            SegmentRole::CodeBlock,
            "pub struct RepairPlanner { pub config: RepairConfig } // LCS alignment + RoPE shift + adaptive boundary halo",
        )
        .with_token_count(512)
        .with_original_index(5),
        ContextSegment::new(
            "query",
            SegmentRole::Query,
            "How does kvopt_rope_shift_f32 integrate with RepairPlanner and KVVault NVMe slabs?",
        )
        .with_token_count(64)
        .with_original_index(6),
    ]
}

fn build_agentic_turn2() -> Vec<ContextSegment> {
    vec![
        ContextSegment::new(
            "sys",
            SegmentRole::System,
            "You are KVOpt-Agent, an expert Rust and C++ systems engineer optimizing LLM KV caches.",
        )
        .with_token_count(256)
        .with_original_index(0),
        ContextSegment::new(
            "rag-arch-v2",
            SegmentRole::RagChunk,
            "KVVault v2 adds async prefetching, LZ4 lossless frames, and Pareto water-filling precision selection across NVMe slabs.",
        )
        .with_token_count(384)
        .with_original_index(1),
        ContextSegment::new(
            "code-kernels",
            SegmentRole::CodeBlock,
            "int32_t kvopt_rope_shift_f32(float* keys, size_t seq_len, size_t num_heads, size_t head_dim, int32_t delta_pos);",
        )
        .with_token_count(512)
        .with_original_index(2),
        ContextSegment::new(
            "code-repair",
            SegmentRole::CodeBlock,
            "pub struct RepairPlanner { pub config: RepairConfig } // LCS alignment + RoPE shift + adaptive boundary halo",
        )
        .with_token_count(512)
        .with_original_index(3),
        ContextSegment::new(
            "query",
            SegmentRole::Query,
            "How does kvopt_rope_shift_f32 integrate with RepairPlanner and KVVault NVMe slabs?",
        )
        .with_token_count(64)
        .with_original_index(4),
    ]
}

/* =========================================================================
 * Subcommand: bench
 * ========================================================================= */

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let mut as_json = false;
    for flag in args {
        match flag.as_str() {
            "--json" => as_json = true,
            other => return Err(format!("unrecognized flag for bench: {other}")),
        }
    }

    let hw = probe_hardware();
    if !as_json {
        println!("=============================================================================");
        println!(" KVOpt End-to-End Reproducible Benchmark Suite");
        println!(
            " Host: {} ({}/{}), {:.1} GiB RAM, {}P+{}E cores, ARM64 NEON={}",
            hw.cpu_brand,
            hw.os,
            hw.arch,
            hw.total_ram_bytes as f64 / GIB,
            hw.p_cores,
            hw.e_cores,
            has_neon_simd()
        );
        println!("=============================================================================\n");
    }

    let b1 = bench_1_end_to_end_repair(!as_json)?;
    let b2 = bench_2_neon_vs_scalar(!as_json)?;
    let b3 = bench_3_prioritization(!as_json)?;
    let b4 = bench_4_hardware_ablation(&hw, !as_json)?;

    if as_json {
        let out = obj(vec![
            (
                "host",
                obj(vec![
                    ("cpu_brand", jstr(&hw.cpu_brand)),
                    ("os", jstr(&hw.os)),
                    ("arch", jstr(&hw.arch)),
                    ("total_ram_gib", jnum(hw.total_ram_bytes as f64 / GIB)),
                    ("p_cores", ju64(hw.p_cores as u64)),
                    ("e_cores", ju64(hw.e_cores as u64)),
                    ("neon_simd", jbool(has_neon_simd())),
                ]),
            ),
            ("end_to_end_repair", b1),
            ("neon_vs_scalar", b2),
            ("prioritization", b3),
            ("hardware_ablation", b4),
        ]);
        println!("{}", out.to_json_string());
    }

    Ok(())
}

/// Benchmark 1: End-to-End Adaptive KV-Cache Repair vs. Cold Prefill vs. Naive Prefix Cache
fn bench_1_end_to_end_repair(print_human: bool) -> Result<JsonValue, String> {
    if print_human {
        println!("--- [1/4] End-to-End Adaptive KV-Cache Repair (Real KVVault DRAM+NVMe + NEON RoPE) ---");
    }

    let slab = unique_temp_slab("bench1");
    let mut opts = EngineOptions::new(&slab);
    opts.model_spec = ModelSpec::qwen_14b_q4();
    opts.repair_config = RepairConfig {
        model: ModelProfile::qwen25_14b(),
        accuracy_threshold: 0.99,
        ..RepairConfig::default()
    };
    opts.kv_block_tokens = 64;
    opts.kv_num_heads = 8;
    opts.kv_head_dim = 128;
    opts.dram_bytes_override = Some(opts.block_raw_bytes() * 12);
    opts.nvme_bytes_override = Some(128 * 1024 * 1024);
    opts.quant_mode_override = Some(QuantMode::Int8Symmetric);
    opts.use_direct_io_override = Some(false);

    let mut engine = KvOptEngine::new(opts).map_err(|e| e.to_string())?;
    let prio = DeterministicPrioritizer::default();

    let sys = ContextSegment::new(
        "sys",
        SegmentRole::System,
        "System prompt: Rust+C++ LLM kernel engineering.",
    )
    .with_token_count(512);
    let rag_a = ContextSegment::new(
        "rag-a",
        SegmentRole::RagChunk,
        "RAG Doc A: Tiered NVMe KV cache slab layout and alignment.",
    )
    .with_token_count(256);
    let rag_a_v2 = ContextSegment::new(
        "rag-a-v2",
        SegmentRole::RagChunk,
        "RAG Doc A (updated): Added INT8/INT4 group quantization and async prefetch.",
    )
    .with_token_count(384);
    let code_1 = ContextSegment::new(
        "code-1",
        SegmentRole::CodeBlock,
        "Module 1: TieredKVEngine DRAM LRU eviction and NVMe slab persistence.",
    )
    .with_token_count(1024);
    let code_2 = ContextSegment::new(
        "code-2",
        SegmentRole::CodeBlock,
        "Module 2: ARM64 NEON RoPE positional rotation and drift verification kernels.",
    )
    .with_token_count(1024);
    let code_3 = ContextSegment::new(
        "code-3",
        SegmentRole::CodeBlock,
        "Module 3: Multi-turn agentic context compaction and prefix index.",
    )
    .with_token_count(1024);
    let query = ContextSegment::new(
        "q",
        SegmentRole::Query,
        "Optimize KV cache repair latency while maintaining >0.99 attention cosine.",
    )
    .with_token_count(256);

    let t1_segs = vec![
        sys.clone(),
        rag_a.clone(),
        code_1.clone(),
        code_2.clone(),
        code_3.clone(),
        query.clone(),
    ];
    let rep1 = engine
        .optimize_turn(&PrioritizeRequest::new(t1_segs, 8192), &prio, false)
        .map_err(|e| e.to_string())?;

    let t2_segs = vec![
        sys.clone(),
        rag_a_v2.clone(),
        code_1.clone(),
        code_2.clone(),
        code_3.clone(),
        query.clone(),
    ];
    let rep2 = engine
        .optimize_turn(&PrioritizeRequest::new(t2_segs, 8192), &prio, true)
        .map_err(|e| e.to_string())?;

    let t3_segs = vec![
        sys.clone(),
        code_1.clone(),
        code_2.clone(),
        code_3.clone(),
        query.clone(),
    ];
    let rep3 = engine
        .optimize_turn(&PrioritizeRequest::new(t3_segs, 8192), &prio, true)
        .map_err(|e| e.to_string())?;

    let turns = [
        ("Turn 1 (Cold Prefill)", &rep1),
        ("Turn 2 (RAG Edit +128)", &rep2),
        ("Turn 3 (Compact -384)", &rep3),
    ];

    if print_human {
        println!(
            "{:<24} {:>7} {:>7} {:>8} {:>9} {:>9} {:>10} {:>10} {:>9} {:>9}",
            "Workload Turn",
            "Total",
            "Recomp",
            "Shifted",
            "vs Cold",
            "vs Naive",
            "Repair ms",
            "DRAM/NVMe",
            "Cosine",
            "UnshCos"
        );
        println!("{}", "-".repeat(109));
        for (label, rep) in &turns {
            let (cos, unsh) = match &rep.attention_fidelity {
                Some(f) => (
                    format!("{:.6}", f.cosine_similarity),
                    format!("{:.6}", f.unshifted_cosine_similarity),
                ),
                None => ("(exact)".to_string(), "-".to_string()),
            };
            println!(
                "{:<24} {:>7} {:>7} {:>8} {:>8.1}% {:>8.1}% {:>10.2} {:>4}/{:<5} {:>9} {:>9}",
                label,
                rep.repair_plan.total_tokens,
                rep.tokens_recomputed,
                rep.tokens_reused_suffix,
                rep.flops_reduction_vs_cold_pct,
                rep.flops_reduction_vs_naive_pct,
                rep.repair_latency_us as f64 / 1000.0,
                rep.dram_hits,
                rep.nvme_hits,
                cos,
                unsh
            );
        }
        if let Some(ref f2) = rep2.attention_fidelity {
            println!(
                "Turn 2 Fidelity Details : cosine={:.6}, rel_L2={:.6}, max_abs={:.6}, KL={:.6} (vs unshifted rel_L2={:.6})",
                f2.cosine_similarity,
                f2.relative_l2_error,
                f2.max_abs_diff,
                f2.kl_divergence,
                f2.unshifted_relative_l2_error
            );
        }
        println!(
            "KVVault NVMe Codec      : INT8 Symmetric compression={:.2}x | raw={:.2} MiB -> stored={:.2} MiB\n",
            rep3.kv_stats.compression_ratio,
            rep3.kv_stats.raw_bytes_stored as f64 / MIB,
            rep3.kv_stats.compressed_bytes_stored as f64 / MIB
        );
    }

    let turns_json: Vec<JsonValue> = turns
        .iter()
        .map(|(label, rep)| {
            obj(vec![
                ("label", jstr(*label)),
                ("total_tokens", jusize(rep.repair_plan.total_tokens)),
                ("recomputed_tokens", jusize(rep.tokens_recomputed)),
                ("shifted_tokens", jusize(rep.tokens_reused_suffix)),
                ("prefix_reused_tokens", jusize(rep.tokens_reused_prefix)),
                (
                    "flops_reduction_vs_cold_pct",
                    jnum(rep.flops_reduction_vs_cold_pct),
                ),
                (
                    "flops_reduction_vs_naive_pct",
                    jnum(rep.flops_reduction_vs_naive_pct),
                ),
                ("repair_ms", jnum(rep.repair_latency_us as f64 / 1000.0)),
                ("dram_hits", ju64(rep.dram_hits)),
                ("nvme_hits", ju64(rep.nvme_hits)),
                (
                    "attention_fidelity",
                    rep.attention_fidelity
                        .as_ref()
                        .map(fidelity_to_json)
                        .unwrap_or(JsonValue::Null),
                ),
            ])
        })
        .collect();

    let out = obj(vec![
        ("turns", JsonValue::Array(turns_json)),
        ("nvme_compression_ratio", jnum(rep3.kv_stats.compression_ratio)),
        ("raw_bytes_stored", ju64(rep3.kv_stats.raw_bytes_stored)),
        (
            "compressed_bytes_stored",
            ju64(rep3.kv_stats.compressed_bytes_stored),
        ),
    ]);

    drop(engine);
    let _ = fs::remove_file(&slab);
    Ok(out)
}

fn scalar_rope_shift_f32(
    keys: &mut [f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    delta_pos: i32,
    rope_theta: f32,
) {
    let half = head_dim / 2;
    let inv_hd = 1.0f64 / (head_dim as f64);
    let log_theta = (rope_theta as f64).ln();
    let dpos = delta_pos as f64;
    let mut cos_tbl = vec![0.0f32; half];
    let mut sin_tbl = vec![0.0f32; half];
    for j in 0..half {
        let freq = (-2.0 * (j as f64) * inv_hd * log_theta).exp();
        let angle = dpos * freq;
        cos_tbl[j] = angle.cos() as f32;
        sin_tbl[j] = angle.sin() as f32;
    }
    let stride = head_dim;
    for t in 0..(seq_len * num_heads) {
        let base = t * stride;
        for j in 0..half {
            let x0 = keys[base + j];
            let x1 = keys[base + half + j];
            let c = cos_tbl[j];
            let s = sin_tbl[j];
            keys[base + j] = x0 * c - x1 * s;
            keys[base + half + j] = x0 * s + x1 * c;
        }
    }
}

fn scalar_drift_metrics_f32(a: &[f32], b: &[f32]) -> (f32, f32) {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut diff_sq = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
        let d = xf - yf;
        diff_sq += d * d;
    }
    let cos = (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32;
    let l2 = diff_sq.sqrt() as f32;
    (cos, l2)
}

/// Benchmark 2: ARM64 NEON RoPE Shift & Drift Kernel Throughput (GB/s) vs. Scalar
fn bench_2_neon_vs_scalar(print_human: bool) -> Result<JsonValue, String> {
    if print_human {
        println!("--- [2/4] ARM64 NEON Kernel Throughput vs. Scalar (via kvopt-ffi) ---");
    }

    let seq_len = 1024usize;
    let num_heads = 8usize;
    let head_dim = 128usize;
    let elems = seq_len * num_heads * head_dim;
    let iters = 40usize;

    let base_f32: Vec<f32> = (0..elems)
        .map(|i| (((i * 17) % 1009) as f32 - 504.0) * 0.002)
        .collect();

    let mut neon_buf = base_f32.clone();
    rope_shift_f32(
        &mut neon_buf,
        seq_len,
        num_heads,
        head_dim,
        64,
        10000.0,
        RopeLayout::SplitHalf,
    )
    .map_err(|e| e.to_string())?;
    neon_buf.copy_from_slice(&base_f32);

    let t0 = Instant::now();
    for _ in 0..iters {
        rope_shift_f32(
            black_box(&mut neon_buf),
            seq_len,
            num_heads,
            head_dim,
            64,
            10000.0,
            RopeLayout::SplitHalf,
        )
        .map_err(|e| e.to_string())?;
    }
    let neon_rope_s = t0.elapsed().as_secs_f64() / iters as f64;
    let rope_f32_bytes = (elems * 4 * 2) as f64;
    let neon_rope_gbps = (rope_f32_bytes / neon_rope_s) / 1e9;

    let mut scalar_buf = base_f32.clone();
    let t1 = Instant::now();
    for _ in 0..iters {
        scalar_rope_shift_f32(
            black_box(&mut scalar_buf),
            seq_len,
            num_heads,
            head_dim,
            64,
            10000.0,
        );
    }
    let scalar_rope_s = t1.elapsed().as_secs_f64() / iters as f64;
    let scalar_rope_gbps = (rope_f32_bytes / scalar_rope_s) / 1e9;

    let mut p_neon = base_f32.clone();
    let mut p_scal = base_f32.clone();
    rope_shift_f32(
        &mut p_neon,
        seq_len,
        num_heads,
        head_dim,
        64,
        10000.0,
        RopeLayout::SplitHalf,
    )
    .map_err(|e| e.to_string())?;
    scalar_rope_shift_f32(&mut p_scal, seq_len, num_heads, head_dim, 64, 10000.0);
    let parity = kv_drift_metrics_f32(&p_neon, &p_scal).map_err(|e| e.to_string())?;

    let mut f16_buf: Vec<u16> = (0..elems)
        .map(|i| if i % 2 == 0 { 0x3C00 } else { 0xB800 })
        .collect();
    rope_shift_f16(
        &mut f16_buf,
        seq_len,
        num_heads,
        head_dim,
        64,
        10000.0,
        RopeLayout::SplitHalf,
    )
    .map_err(|e| e.to_string())?;
    let t2 = Instant::now();
    for _ in 0..iters {
        rope_shift_f16(
            black_box(&mut f16_buf),
            seq_len,
            num_heads,
            head_dim,
            64,
            10000.0,
            RopeLayout::SplitHalf,
        )
        .map_err(|e| e.to_string())?;
    }
    let neon_f16_s = t2.elapsed().as_secs_f64() / iters as f64;
    let rope_f16_bytes = (elems * 2 * 2) as f64;
    let neon_f16_gbps = (rope_f16_bytes / neon_f16_s) / 1e9;

    let other_f32: Vec<f32> = base_f32.iter().map(|&x| x * 0.995 + 0.001).collect();
    let _ = kv_drift_metrics_f32(&base_f32, &other_f32).map_err(|e| e.to_string())?;
    let t3 = Instant::now();
    for _ in 0..iters {
        let m = kv_drift_metrics_f32(black_box(&base_f32), black_box(&other_f32))
            .map_err(|e| e.to_string())?;
        black_box(m);
    }
    let neon_drift_s = t3.elapsed().as_secs_f64() / iters as f64;
    let drift_bytes = (elems * 4 * 2) as f64;
    let neon_drift_gbps = (drift_bytes / neon_drift_s) / 1e9;

    let t4 = Instant::now();
    for _ in 0..iters {
        let m = scalar_drift_metrics_f32(black_box(&base_f32), black_box(&other_f32));
        black_box(m);
    }
    let scalar_drift_s = t4.elapsed().as_secs_f64() / iters as f64;
    let scalar_drift_gbps = (drift_bytes / scalar_drift_s) / 1e9;

    if print_human {
        println!(
            "{:<28} {:>10} {:>11} {:>10} {:>11} {:>9}",
            "Kernel (1024x8x128)", "NEON ms", "NEON GB/s", "Scalar ms", "Scalar GB/s", "Speedup"
        );
        println!("{}", "-".repeat(84));
        println!(
            "{:<28} {:>10.3} {:>11.2} {:>10.3} {:>11.2} {:>8.2}x",
            "rope_shift_f32",
            neon_rope_s * 1000.0,
            neon_rope_gbps,
            scalar_rope_s * 1000.0,
            scalar_rope_gbps,
            scalar_rope_s / neon_rope_s
        );
        println!(
            "{:<28} {:>10.3} {:>11.2} {:>10} {:>11} {:>9}",
            "rope_shift_f16",
            neon_f16_s * 1000.0,
            neon_f16_gbps,
            "-",
            "-",
            "NEON-FP16"
        );
        println!(
            "{:<28} {:>10.3} {:>11.2} {:>10.3} {:>11.2} {:>8.2}x",
            "kv_drift_metrics_f32",
            neon_drift_s * 1000.0,
            neon_drift_gbps,
            scalar_drift_s * 1000.0,
            scalar_drift_gbps,
            scalar_drift_s / neon_drift_s
        );
        println!(
            "NEON vs Scalar Parity       : max_abs_diff={:.2e}, cosine={:.7}\n",
            parity.max_abs_diff, parity.cosine_similarity
        );
    }

    Ok(obj(vec![
        (
            "kernels",
            JsonValue::Array(vec![
                obj(vec![
                    ("name", jstr("rope_shift_f32")),
                    ("neon_ms", jnum(neon_rope_s * 1000.0)),
                    ("neon_gbps", jnum(neon_rope_gbps)),
                    ("scalar_ms", jnum(scalar_rope_s * 1000.0)),
                    ("scalar_gbps", jnum(scalar_rope_gbps)),
                    ("speedup", jnum(scalar_rope_s / neon_rope_s)),
                ]),
                obj(vec![
                    ("name", jstr("rope_shift_f16")),
                    ("neon_ms", jnum(neon_f16_s * 1000.0)),
                    ("neon_gbps", jnum(neon_f16_gbps)),
                    ("scalar_ms", JsonValue::Null),
                    ("scalar_gbps", JsonValue::Null),
                    ("speedup", JsonValue::Null),
                ]),
                obj(vec![
                    ("name", jstr("kv_drift_metrics_f32")),
                    ("neon_ms", jnum(neon_drift_s * 1000.0)),
                    ("neon_gbps", jnum(neon_drift_gbps)),
                    ("scalar_ms", jnum(scalar_drift_s * 1000.0)),
                    ("scalar_gbps", jnum(scalar_drift_gbps)),
                    ("speedup", jnum(scalar_drift_s / neon_drift_s)),
                ]),
            ]),
        ),
        ("parity_max_abs_diff", jnum(parity.max_abs_diff as f64)),
        ("parity_cosine", jnum(parity.cosine_similarity as f64)),
    ]))
}

struct SemanticMockBackend;

impl AiScorerBackend for SemanticMockBackend {
    fn score_segments(
        &self,
        _query: &str,
        segments: &[ContextSegment],
    ) -> Result<Vec<f64>, AiError> {
        Ok(segments
            .iter()
            .map(|s| {
                let lc = s.content.to_ascii_lowercase();
                if lc.contains("needle") || lc.contains("f_nocache") || lc.contains("rope") {
                    0.96
                } else if s.role == SegmentRole::System || s.role == SegmentRole::Query {
                    0.95
                } else {
                    0.15
                }
            })
            .collect())
    }
}

/// Benchmark 3: Deterministic vs. Hybrid AI Context Prioritization
fn bench_3_prioritization(print_human: bool) -> Result<JsonValue, String> {
    if print_human {
        println!("--- [3/4] Deterministic vs. Hybrid AI Context Prioritization (Needle Recall & Dedup) ---");
    }

    let mut segs = vec![
        ContextSegment::new(
            "sys",
            SegmentRole::System,
            "System: Answer using exact facts from context.",
        )
        .with_token_count(128)
        .with_original_index(0),
    ];

    for i in 0..8 {
        segs.push(
            ContextSegment::new(
                format!("distractor-{i}"),
                SegmentRole::RagChunk,
                format!("Quarterly logistics report section {i} covering warehouse pallets and regional shipping schedules."),
            )
            .with_token_count(200)
            .with_original_index(segs.len()),
        );
    }
    segs.push(
        ContextSegment::new(
            "needle-1",
            SegmentRole::RagChunk,
            "Critical fact: Apple Silicon NVMe Direct IO uses fcntl(F_NOCACHE) to prevent unified-memory page cache bloat during RoPE KV repair.",
        )
        .with_token_count(160)
        .with_original_index(segs.len()),
    );
    segs.push(
        ContextSegment::new(
            "needle-1-dup",
            SegmentRole::RagChunk,
            "Critical fact: Apple Silicon NVMe Direct IO uses fcntl(F_NOCACHE) to prevent unified-memory page cache bloat during RoPE KV repair.",
        )
        .with_token_count(160)
        .with_original_index(segs.len()),
    );
    segs.push(
        ContextSegment::new(
            "distractor-0-near",
            SegmentRole::RagChunk,
            "Quarterly logistics report section 0 covering warehouse pallets and regional shipping schedule.",
        )
        .with_token_count(200)
        .with_original_index(segs.len()),
    );
    segs.push(
        ContextSegment::new(
            "needle-2",
            SegmentRole::CodeBlock,
            "fn heal_boundary_halo() { /* needle: recompute only sensitive layers after splice point */ }",
        )
        .with_token_count(160)
        .with_original_index(segs.len()),
    );
    segs.push(
        ContextSegment::new(
            "query",
            SegmentRole::Query,
            "How does Apple Silicon NVMe F_NOCACHE prevent bloat during RoPE KV repair and boundary halo healing?",
        )
        .with_token_count(64)
        .with_original_index(segs.len()),
    );

    let budget = 800;
    let req = PrioritizeRequest::new(segs, budget);

    let det = DeterministicPrioritizer::default();
    let r_det_1 = det.prioritize(&req);
    let r_det_2 = det.prioritize(&req);
    let bit_reproducible = r_det_1.selected == r_det_2.selected && r_det_1.dropped == r_det_2.dropped;

    let mut offline_cfg = AiEndpointConfig::default();
    offline_cfg.endpoint_url = "http://127.0.0.1:1/v1/embeddings".to_string();
    offline_cfg.timeout_ms = 25;
    offline_cfg.latency_budget_ms = 50;
    let hybrid_offline = HybridPrioritizer::from_config(0.5, offline_cfg);
    let r_off = hybrid_offline.prioritize(&req);

    let hybrid_active = HybridPrioritizer::with_backend(0.5, Arc::new(SemanticMockBackend));
    let r_hyb = hybrid_active.prioritize(&req);

    let check_needles = |res: &kvopt_prioritizer::PrioritizationResult| -> usize {
        let ids: Vec<&str> = res.selected.iter().map(|s| s.segment.id.as_str()).collect();
        usize::from(ids.contains(&"needle-1")) + usize::from(ids.contains(&"needle-2"))
    };

    let modes = [
        ("Deterministic (default)", &r_det_1),
        ("Hybrid AI (semantic)", &r_hyb),
        ("Hybrid AI (offline)", &r_off),
    ];

    if print_human {
        println!(
            "{:<28} {:>8} {:>8} {:>9} {:>6} {:>10} {:>10} {:>10}",
            "Prioritizer", "In Tok", "Out Tok", "Saved %", "Dups", "Needles", "Latency", "Fallback"
        );
        println!("{}", "-".repeat(95));
        for (name, r) in &modes {
            println!(
                "{:<28} {:>8} {:>8} {:>8.1}% {:>6} {:>7}/2 {:>7} us {:>10}",
                name,
                r.total_input_tokens,
                r.total_output_tokens,
                r.compression_ratio() * 100.0,
                r.dedup_dropped_count,
                check_needles(r),
                r.elapsed_us,
                r.used_ai_fallback
            );
        }
        println!(
            "Deterministic Reproducibility: {} (repeated runs identical={}; offline fallback exact match={})\n",
            if bit_reproducible { "PASS" } else { "FAIL" },
            bit_reproducible,
            r_off.selected == r_det_1.selected
        );
    }

    let rows_json: Vec<JsonValue> = modes
        .iter()
        .map(|(name, r)| {
            obj(vec![
                ("name", jstr(*name)),
                ("input_tokens", jusize(r.total_input_tokens)),
                ("output_tokens", jusize(r.total_output_tokens)),
                ("saved_pct", jnum(r.compression_ratio() * 100.0)),
                ("dedup_dropped", jusize(r.dedup_dropped_count)),
                ("needles_recalled", jusize(check_needles(r))),
                ("needles_total", jusize(2)),
                ("latency_us", ju64(r.elapsed_us)),
                ("used_ai_fallback", jbool(r.used_ai_fallback)),
            ])
        })
        .collect();

    Ok(obj(vec![
        ("modes", JsonValue::Array(rows_json)),
        ("bit_reproducible", jbool(bit_reproducible)),
        (
            "offline_fallback_exact_match",
            jbool(r_off.selected == r_det_1.selected),
        ),
    ]))
}

/// Benchmark 4: Hardware-Aware Allocator Ablation (16 GiB Unified RAM vs 64 GiB Workstation)
fn bench_4_hardware_ablation(
    host_hw: &HardwareProfile,
    print_human: bool,
) -> Result<JsonValue, String> {
    if print_human {
        println!("--- [4/4] Hardware-Aware Allocator Ablation (Qwen2.5-14B-Q4_K_M + Pareto Water-Filling) ---");
    }

    let model = ModelSpec::qwen_14b_q4();
    let cfg = AllocatorConfig::default();

    let profiles: Vec<(&str, HardwareProfile)> = vec![
        ("16 GiB Apple M5 (Unified)", HardwareProfile::apple_m5_16gb()),
        ("64 GiB Workstation", HardwareProfile::workstation_64gb()),
        ("Live Host (Probed)", host_hw.clone()),
    ];

    let demands: Vec<BlockDemand> = (0..48u32)
        .map(|layer| {
            let sensitivity = if layer < 4 || layer >= 44 {
                5.0
            } else if layer < 10 || layer >= 38 {
                2.0
            } else {
                0.5
            };
            BlockDemand {
                id: layer as u64,
                layer_idx: layer,
                token_count: 4096,
                raw_bytes: 16 * 1024 * 1024,
                sensitivity,
                access_frequency: if layer < 8 { 4.0 } else { 1.0 },
                recompute_cost_ms: 12.0,
            }
        })
        .collect();

    if print_human {
        println!(
            "{:<26} {:>9} {:>10} {:>10} {:>10} {:>8} {:>9} {:>10}",
            "Hardware Profile",
            "Contend?",
            "L1 DRAM",
            "L2 NVMe",
            "Codec",
            "DirectIO",
            "MemSave%",
            "Distort"
        );
        println!("{}", "-".repeat(99));
    }

    let mut rows_json = Vec::with_capacity(profiles.len());
    for (label, hw) in &profiles {
        let plan = plan_resources(hw, &model, &cfg);
        let constraints = AllocationConstraints::from_plan(&plan, &cfg);
        let alloc = allocate_blocks(&demands, hw, &constraints);

        if print_human {
            println!(
                "{:<26} {:>9} {:>7.0} MiB {:>7.2} GiB {:>10} {:>8} {:>8.1}% {:>10.5}",
                label,
                plan.unified_memory_contention,
                plan.l1_dram_budget_bytes as f64 / MIB,
                plan.l2_nvme_budget_bytes as f64 / GIB,
                format!("{}", plan.default_codec),
                plan.use_direct_io,
                alloc.memory_savings_fraction * 100.0,
                alloc.total_estimated_distortion
            );
        }

        rows_json.push(obj(vec![
            ("profile", jstr(*label)),
            (
                "unified_memory_contention",
                jbool(plan.unified_memory_contention),
            ),
            ("l1_dram_mib", jnum(plan.l1_dram_budget_bytes as f64 / MIB)),
            ("l2_nvme_gib", jnum(plan.l2_nvme_budget_bytes as f64 / GIB)),
            ("default_codec", jstr(format!("{}", plan.default_codec))),
            ("use_direct_io", jbool(plan.use_direct_io)),
            ("mem_save_pct", jnum(alloc.memory_savings_fraction * 100.0)),
            ("weighted_distortion", jnum(alloc.total_estimated_distortion)),
        ]));
    }
    if print_human {
        println!();
    }

    Ok(obj(vec![("profiles", JsonValue::Array(rows_json))]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_parser_and_serializer_roundtrip() {
        let src = r#"{"model":"14b","budget":512,"segments":[{"id":"s1","role":"system","text":"Hello \"world\"\nline2","pinned":true}]}"#;
        let parsed = parse_json(src).expect("valid json");
        assert_eq!(parsed.get("model").and_then(|v| v.as_str()), Some("14b"));
        assert_eq!(parsed.get("budget").and_then(|v| v.as_usize()), Some(512));
        let segs = parse_segment_array(parsed.get("segments").unwrap().as_array().unwrap()).unwrap();
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].id, "s1");
        assert_eq!(segs[0].role, SegmentRole::System);
        assert_eq!(segs[0].content, "Hello \"world\"\nline2");
        assert!(segs[0].pinned);

        let re_encoded = parsed.to_json_string();
        let reparsed = parse_json(&re_encoded).expect("reparse serialized json");
        assert_eq!(parsed, reparsed);
    }
}
