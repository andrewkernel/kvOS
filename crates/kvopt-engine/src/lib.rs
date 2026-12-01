//! `kvopt-engine`: End-to-end LLM context optimization and adaptive KV-cache repair engine.
//!
//! Orchestrates:
//! 1. Hardware probing & unified-memory resource planning (`kvopt-hw`) -> configures KVVault.
//! 2. Deterministic or hybrid-AI context prioritization & deduplication (`kvopt-prioritizer`).
//! 3. Adaptive KV-cache repair planning (`kvopt-repair`) + execution via KVVault DRAM/NVMe
//!    and ARM64 NEON RoPE phase-shift & boundary-healing kernels (`kvopt-ffi`).
//! 4. Exact multi-head RoPE attention fidelity verification (cosine similarity, relative L2 error,
//!    KL divergence vs. full exact recomputation).

use std::collections::HashMap;
use std::fmt;
use std::path::PathBuf;
use std::time::Instant;

use kvopt_ffi::{
    attention_output_f32, kl_divergence_f32, kv_drift_metrics_f32, rope_shift_f32, BlockKey,
    DType, EngineConfig, EngineStats, FfiError, QuantMode, RopeLayout, Tier, TieredKvEngine,
};
use kvopt_hw::{
    plan_resources, probe_hardware, AllocatorConfig, CodecPrecision, HardwareProfile, ModelSpec,
    ResourcePlan,
};
use kvopt_prioritizer::{ContextPrioritizer, PrioritizationResult, PrioritizeRequest};
use kvopt_repair::{BlockDescriptor, ModelProfile, RepairConfig, RepairOp, RepairPlan, RepairPlanner};

/// Errors produced by [`KvOptEngine`].
#[derive(Debug)]
pub enum EngineError {
    Ffi(FfiError),
    InvalidConfig(String),
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EngineError::Ffi(e) => write!(f, "FFI error: {e}"),
            EngineError::InvalidConfig(msg) => write!(f, "invalid engine config: {msg}"),
        }
    }
}

impl std::error::Error for EngineError {}

impl From<FfiError> for EngineError {
    fn from(err: FfiError) -> Self {
        EngineError::Ffi(err)
    }
}

/// Configuration for [`KvOptEngine`].
#[derive(Clone, Debug)]
pub struct EngineOptions {
    pub hardware: HardwareProfile,
    pub model_spec: ModelSpec,
    pub allocator_config: AllocatorConfig,
    pub repair_config: RepairConfig,
    /// Fixed number of tokens per KVVault block (e.g. 64).
    pub kv_block_tokens: usize,
    /// Number of KV heads per stored block (for active attention verification & RoPE repair).
    pub kv_num_heads: usize,
    /// Dimension of each attention head (must be positive even, e.g. 64 or 128).
    pub kv_head_dim: usize,
    /// RoPE base frequency theta (default 10000.0).
    pub rope_theta: f32,
    /// RoPE rotation pair layout.
    pub rope_layout: RopeLayout,
    /// Path to the KVVault NVMe slab backing file.
    pub nvme_slab_path: PathBuf,
    /// Optional DRAM budget override for controlled benchmarking/testing.
    pub dram_bytes_override: Option<usize>,
    /// Optional NVMe slab size override for controlled benchmarking/testing.
    pub nvme_bytes_override: Option<usize>,
    /// Optional Direct I/O override (e.g. false on tmpfs or small test slabs).
    pub use_direct_io_override: Option<bool>,
    /// Optional quantization mode override.
    pub quant_mode_override: Option<QuantMode>,
    /// Deterministic salt mixed into block keys.
    pub model_salt: u64,
}

impl EngineOptions {
    pub fn new(nvme_slab_path: impl Into<PathBuf>) -> Self {
        let hardware = probe_hardware();
        let model_spec = ModelSpec::qwen_14b_q4();
        let repair_config = RepairConfig {
            model: ModelProfile::qwen25_14b(),
            ..RepairConfig::default()
        };
        Self {
            hardware,
            model_spec,
            allocator_config: AllocatorConfig::default(),
            repair_config,
            kv_block_tokens: 64,
            kv_num_heads: 4,
            kv_head_dim: 64,
            rope_theta: 10000.0,
            rope_layout: RopeLayout::SplitHalf,
            nvme_slab_path: nvme_slab_path.into(),
            dram_bytes_override: None,
            nvme_bytes_override: None,
            use_direct_io_override: None,
            quant_mode_override: None,
            model_salt: 0x4B56_4F50_5431_0001,
        }
    }

    /// Number of f32 elements in the Key (or Value) tensor of one block.
    pub fn kv_half_elems(&self) -> usize {
        self.kv_block_tokens * self.kv_num_heads * self.kv_head_dim
    }

    /// Raw uncompressed byte size of one `[K | V]` FP32 block in KVVault.
    pub fn block_raw_bytes(&self) -> usize {
        self.kv_half_elems() * 2 * std::mem::size_of::<f32>()
    }
}

/// Measured multi-head RoPE attention fidelity comparing Adaptive KV Repair
/// against exact full recomputation (and against unshifted naive reuse).
#[derive(Clone, Debug)]
pub struct AttentionFidelity {
    pub cosine_similarity: f32,
    pub relative_l2_error: f32,
    pub max_abs_diff: f32,
    pub kl_divergence: f32,
    /// Cosine similarity if shifted suffix blocks were reused WITHOUT RoPE phase shift.
    pub unshifted_cosine_similarity: f32,
    /// Relative L2 error if shifted suffix blocks were reused WITHOUT RoPE phase shift.
    pub unshifted_relative_l2_error: f32,
}

/// Structured report returned by [`KvOptEngine::optimize_turn`].
#[derive(Clone, Debug)]
pub struct OptimizationReport {
    pub hardware: HardwareProfile,
    pub resource_plan: ResourcePlan,
    pub prioritization: PrioritizationResult,
    pub repair_plan: RepairPlan,
    pub kv_stats: EngineStats,
    pub dram_hits: u64,
    pub nvme_hits: u64,
    pub cache_misses: u64,
    pub blocks_rope_shifted: usize,
    pub blocks_boundary_healed: usize,
    pub tokens_saved_prioritization: usize,
    pub tokens_reused_prefix: usize,
    pub tokens_reused_suffix: usize,
    pub tokens_recomputed: usize,
    pub flops_avoided_vs_cold: f64,
    pub flops_reduction_vs_cold_pct: f64,
    pub flops_reduction_vs_naive_pct: f64,
    pub memory_saved_bytes: u64,
    pub prioritization_latency_us: u64,
    pub repair_latency_us: u64,
    pub total_latency_us: u64,
    pub attention_fidelity: Option<AttentionFidelity>,
}

fn codec_to_quant_mode(codec: CodecPrecision) -> QuantMode {
    QuantMode::from_u8(codec.kvvault_quant_mode_id()).unwrap_or(QuantMode::Int8Symmetric)
}

/// Deterministic splitmix64 PRNG for reproducible synthetic KV projections.
#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn hash_to_unit_f32(seed: u64) -> f32 {
    let bits = (splitmix64(seed) >> 40) as u32;
    (bits as f32) * (1.0 / ((1u32 << 24) as f32)) * 2.0 - 1.0
}

/// Generate a deterministic KV block `[K_rotated | V]` for `block` given the preceding
/// context signature `prev_ctx_hash`.
///
/// Models realistic transformer KV projections:
/// - Each token's base K/V comes from its content hash and local token offset.
/// - A small exponentially decaying causal coupling from `prev_ctx_hash` affects the
///   first tokens of the block (capturing why boundary halo healing improves accuracy).
/// - Keys are rotated by their true absolute RoPE position `pos_start + t`.
fn synthesize_kv_block(
    block: &BlockDescriptor,
    prev_ctx_hash: u64,
    kv_block_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    rope_theta: f32,
    layout: RopeLayout,
) -> Result<(Vec<f32>, Vec<f32>), FfiError> {
    let half_elems = kv_block_tokens * num_heads * head_dim;
    let mut keys = vec![0.0f32; half_elems];
    let mut values = vec![0.0f32; half_elems];

    let active_tokens = block.token_len.min(kv_block_tokens);
    for t in 0..active_tokens {
        // Causal coupling to immediately preceding block decays exponentially with distance.
        let coupling = 0.045 * (-0.18 * (t as f32)).exp();
        for h in 0..num_heads {
            let base = (t * num_heads + h) * head_dim;
            let tok_seed = block
                .content_hash
                .wrapping_mul(0x517C_C1B7_2722_0A95)
                .wrapping_add(((t as u64) << 16) | (h as u64));
            let ctx_seed = prev_ctx_hash
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(((t as u64) << 16) | (h as u64));
            for d in 0..head_dim {
                let d64 = d as u64;
                let k_base = hash_to_unit_f32(tok_seed.wrapping_add(d64 * 2));
                let v_base = hash_to_unit_f32(tok_seed.wrapping_add(d64 * 2 + 1));
                let k_ctx = hash_to_unit_f32(ctx_seed.wrapping_add(d64 * 2));
                let v_ctx = hash_to_unit_f32(ctx_seed.wrapping_add(d64 * 2 + 1));
                keys[base + d] = k_base + coupling * k_ctx;
                values[base + d] = v_base + coupling * v_ctx;
            }
        }
        // Rotate this token's key slice by its absolute position `pos_start + t`.
        let tok_start = t * num_heads * head_dim;
        let tok_end = (t + 1) * num_heads * head_dim;
        let abs_pos = (block.pos_start + t) as i32;
        if abs_pos != 0 {
            rope_shift_f32(
                &mut keys[tok_start..tok_end],
                1,
                num_heads,
                head_dim,
                abs_pos,
                rope_theta,
                layout,
            )?;
        }
    }

    Ok((keys, values))
}

fn pack_kv_bytes(keys: &[f32], values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity((keys.len() + values.len()) * 4);
    for &x in keys {
        out.extend_from_slice(&x.to_le_bytes());
    }
    for &x in values {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn unpack_kv_bytes(raw: &[u8], half_elems: usize) -> (Vec<f32>, Vec<f32>) {
    let mut keys = Vec::with_capacity(half_elems);
    let mut values = Vec::with_capacity(half_elems);
    let split = half_elems * 4;
    for chunk in raw[..split].chunks_exact(4) {
        keys.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    for chunk in raw[split..split * 2].chunks_exact(4) {
        values.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    (keys, values)
}

/// Convert prioritized segments into fixed-width [`BlockDescriptor`]s suitable for
/// KVVault storage and `kvopt-repair` block alignment.
pub fn segments_to_blocks(
    prioritization: &PrioritizationResult,
    kv_block_tokens: usize,
) -> Vec<BlockDescriptor> {
    let mut blocks = Vec::new();
    let mut pos = 0usize;
    let block_w = kv_block_tokens.max(1);

    for sel in &prioritization.selected {
        let seg = &sel.segment;
        let mut remaining = seg.token_count.max(1);
        let mut chunk_idx = 0u64;
        while remaining > 0 {
            let len = remaining.min(block_w);
            let content_hash = splitmix64(
                seg.content_hash
                    .wrapping_mul(0xD6E8_FEB8_6659_FD93)
                    ^ chunk_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15),
            );
            let mut desc = BlockDescriptor::new(content_hash, content_hash, pos, len);
            if seg.is_sink {
                desc = desc.with_sink(true);
            }
            blocks.push(desc);
            pos += len;
            remaining -= len;
            chunk_idx += 1;
        }
    }
    blocks
}

/// Evaluate multi-head RoPE scaled dot-product attention for a query at the final
/// sequence position over a list of `(keys, values, token_len)` blocks.
fn evaluate_multihead_attention(
    blocks_kv: &[(Vec<f32>, Vec<f32>, usize)],
    num_heads: usize,
    head_dim: usize,
    query_pos: usize,
    rope_theta: f32,
    layout: RopeLayout,
) -> Result<(Vec<f32>, Vec<f32>), FfiError> {
    let total_seq: usize = blocks_kv.iter().map(|(_, _, len)| *len).sum();
    if total_seq == 0 {
        return Ok((vec![0.0; num_heads * head_dim], Vec::new()));
    }

    let mut concat_out = vec![0.0f32; num_heads * head_dim];
    let mut concat_weights = vec![0.0f32; num_heads * total_seq];

    for h in 0..num_heads {
        // Construct deterministic query vector for head `h` at `query_pos`.
        let mut q = vec![0.0f32; head_dim];
        for (d, qd) in q.iter_mut().enumerate() {
            *qd = hash_to_unit_f32(
                0xA5A5_1234_5678_9ABCu64
                    .wrapping_add((h as u64) << 16)
                    .wrapping_add(d as u64),
            );
        }
        if query_pos > 0 {
            rope_shift_f32(&mut q, 1, 1, head_dim, query_pos as i32, rope_theta, layout)?;
        }

        // Gather contiguous [total_seq, head_dim] for head `h`.
        let mut k_head = Vec::with_capacity(total_seq * head_dim);
        let mut v_head = Vec::with_capacity(total_seq * head_dim);
        for (k_blk, v_blk, active_len) in blocks_kv {
            for t in 0..*active_len {
                let offset = (t * num_heads + h) * head_dim;
                k_head.extend_from_slice(&k_blk[offset..offset + head_dim]);
                v_head.extend_from_slice(&v_blk[offset..offset + head_dim]);
            }
        }

        let mut head_out = vec![0.0f32; head_dim];
        let mut head_w = vec![0.0f32; total_seq];
        attention_output_f32(
            &q,
            &k_head,
            &v_head,
            total_seq,
            head_dim,
            0.0,
            &mut head_out,
            Some(&mut head_w),
        )?;

        concat_out[h * head_dim..(h + 1) * head_dim].copy_from_slice(&head_out);
        concat_weights[h * total_seq..(h + 1) * total_seq].copy_from_slice(&head_w);
    }

    Ok((concat_out, concat_weights))
}

/// High-level KVOpt orchestration engine combining `kvopt-hw`, `kvopt-prioritizer`,
/// `kvopt-repair`, and `kvopt-ffi` (KVVault + ARM64 NEON kernels).
pub struct KvOptEngine {
    options: EngineOptions,
    resource_plan: ResourcePlan,
    kv_engine: TieredKvEngine,
    repair_planner: RepairPlanner,
    prev_blocks: Vec<BlockDescriptor>,
    /// Maps `(block_id, pos_start)` -> KVVault `BlockKey`.
    cached_keys: HashMap<(u64, usize), BlockKey>,
}

impl KvOptEngine {
    /// Probe/configure hardware resources and initialize the backing KVVault engine.
    pub fn new(options: EngineOptions) -> Result<Self, EngineError> {
        if options.kv_block_tokens == 0 || options.kv_num_heads == 0 || options.kv_head_dim == 0 {
            return Err(EngineError::InvalidConfig(
                "kv_block_tokens, kv_num_heads, and kv_head_dim must be > 0".to_string(),
            ));
        }

        let resource_plan = plan_resources(
            &options.hardware,
            &options.model_spec,
            &options.allocator_config,
        );

        let block_raw_bytes = options.block_raw_bytes();
        let dram_bytes = options
            .dram_bytes_override
            .unwrap_or_else(|| (resource_plan.l1_dram_budget_bytes as usize).min(256 * 1024 * 1024))
            .max(block_raw_bytes * 2);
        let nvme_bytes = options
            .nvme_bytes_override
            .unwrap_or_else(|| (resource_plan.l2_nvme_budget_bytes as usize).min(512 * 1024 * 1024))
            .max(block_raw_bytes * 16);

        let mut kv_cfg = EngineConfig::new(&options.nvme_slab_path, block_raw_bytes);
        kv_cfg.dram_bytes = dram_bytes;
        kv_cfg.nvme_bytes = nvme_bytes;
        kv_cfg.quant_mode = options
            .quant_mode_override
            .unwrap_or_else(|| codec_to_quant_mode(resource_plan.default_codec));
        kv_cfg.dtype = DType::Fp32;
        kv_cfg.io_threads = resource_plan.io_threads;
        kv_cfg.use_direct_io = options
            .use_direct_io_override
            .unwrap_or(resource_plan.use_direct_io);
        kv_cfg.async_write_behind = resource_plan.async_write_behind;
        kv_cfg.recover_existing = false;

        let kv_engine = TieredKvEngine::new(&kv_cfg)?;
        let repair_planner = RepairPlanner::new(options.repair_config.clone());

        Ok(Self {
            options,
            resource_plan,
            kv_engine,
            repair_planner,
            prev_blocks: Vec::new(),
            cached_keys: HashMap::new(),
        })
    }

    pub fn hardware(&self) -> &HardwareProfile {
        &self.options.hardware
    }

    pub fn resource_plan(&self) -> &ResourcePlan {
        &self.resource_plan
    }

    pub fn kv_stats(&self) -> Result<EngineStats, EngineError> {
        Ok(self.kv_engine.stats()?)
    }

    pub fn reset(&mut self) -> Result<(), EngineError> {
        self.kv_engine.clear()?;
        self.prev_blocks.clear();
        self.cached_keys.clear();
        Ok(())
    }

    /// Execute one full optimization & adaptive KV-cache repair turn:
    /// 1. Context prioritization & deduplication.
    /// 2. Block alignment & adaptive KV repair planning.
    /// 3. Real KVVault DRAM/NVMe block loading, in-place ARM64 NEON RoPE positional shift,
    ///    adaptive boundary halo healing, and persistence back to KVVault.
    /// 4. Optional exact multi-head RoPE attention fidelity measurement vs. full recompute.
    pub fn optimize_turn(
        &mut self,
        request: &PrioritizeRequest,
        prioritizer: &dyn ContextPrioritizer,
        verify_attention: bool,
    ) -> Result<OptimizationReport, EngineError> {
        let total_start = Instant::now();

        // 1. Prioritize and deduplicate context segments.
        let prio_start = Instant::now();
        let prioritization = prioritizer.prioritize(request);
        let prioritization_latency_us = prio_start.elapsed().as_micros() as u64;

        // 2. Map prioritized segments to fixed-size KV blocks and compute adaptive repair plan.
        let new_blocks = segments_to_blocks(&prioritization, self.options.kv_block_tokens);
        let repair_plan = self.repair_planner.plan(&self.prev_blocks, &new_blocks);

        // Build lookup for boundary healing halos keyed by block pos_start.
        let mut heal_by_pos: HashMap<usize, usize> = HashMap::new();
        for op in &repair_plan.ops {
            if let RepairOp::BoundaryHeal { pos_start, len, .. } = op {
                heal_by_pos
                    .entry(*pos_start)
                    .and_modify(|e| *e = (*e).max(*len))
                    .or_insert(*len);
            }
        }

        // Build lookup for RopeShiftReuse keyed by new_pos.
        let mut shift_by_new_pos: HashMap<usize, (u64, usize, isize)> = HashMap::new();
        for op in &repair_plan.ops {
            if let RepairOp::RopeShiftReuse {
                block_id,
                old_pos,
                new_pos,
                delta_pos,
                ..
            } = op
            {
                shift_by_new_pos.insert(*new_pos, (*block_id, *old_pos, *delta_pos));
            }
        }

        // Build lookup for ReusePrefix keyed by pos_start.
        let mut prefix_by_pos: HashMap<usize, u64> = HashMap::new();
        for op in &repair_plan.ops {
            if let RepairOp::ReusePrefix {
                block_id, pos_start, ..
            } = op
            {
                prefix_by_pos.insert(*pos_start, *block_id);
            }
        }

        // 3. Execute repair plan against real KVVault storage + ARM64 NEON RoPE shift.
        let repair_start = Instant::now();
        let half_elems = self.options.kv_half_elems();
        let raw_bytes = self.options.block_raw_bytes();
        let mut read_buf = vec![0u8; raw_bytes];

        let mut dram_hits = 0u64;
        let mut nvme_hits = 0u64;
        let mut cache_misses = 0u64;
        let mut blocks_rope_shifted = 0usize;
        let mut blocks_boundary_healed = 0usize;

        let mut new_cached_keys: HashMap<(u64, usize), BlockKey> = HashMap::new();
        let mut repaired_blocks_kv: Vec<(Vec<f32>, Vec<f32>, usize)> = Vec::new();
        let mut unshifted_blocks_kv: Vec<(Vec<f32>, Vec<f32>, usize)> = Vec::new();
        let mut exact_blocks_kv: Vec<(Vec<f32>, Vec<f32>, usize)> = Vec::new();

        let mut parent_key = BlockKey::ZERO;
        let mut prev_ctx_hash = 0u64;

        for blk in &new_blocks {
            let block_key = BlockKey::compute(
                parent_key,
                &[blk.content_hash as i64, blk.pos_start as i64, blk.token_len as i64],
                self.options.model_salt,
                DType::Fp32,
            );

            // Ground truth for attention accuracy verification (only computed when requested).
            let exact_kv = if verify_attention {
                Some(synthesize_kv_block(
                    blk,
                    prev_ctx_hash,
                    self.options.kv_block_tokens,
                    self.options.kv_num_heads,
                    self.options.kv_head_dim,
                    self.options.rope_theta,
                    self.options.rope_layout,
                )?)
            } else {
                None
            };

            let (mut keys, mut values, unshifted_pair) = if let Some(&blk_id) =
                prefix_by_pos.get(&blk.pos_start)
            {
                // Exact prefix reuse: fetch directly from KVVault (DRAM or NVMe).
                if let Some(&old_key) = self.cached_keys.get(&(blk_id, blk.pos_start)) {
                    match self.kv_engine.get_block(old_key, &mut read_buf)? {
                        Some(Tier::Dram) => {
                            dram_hits += 1;
                            let (k, v) = unpack_kv_bytes(&read_buf, half_elems);
                            let unsh = if verify_attention {
                                Some((k.clone(), v.clone()))
                            } else {
                                None
                            };
                            (k, v, unsh)
                        }
                        Some(Tier::Nvme) => {
                            nvme_hits += 1;
                            let (k, v) = unpack_kv_bytes(&read_buf, half_elems);
                            let unsh = if verify_attention {
                                Some((k.clone(), v.clone()))
                            } else {
                                None
                            };
                            (k, v, unsh)
                        }
                        _ => {
                            cache_misses += 1;
                            let (k, v) = synthesize_kv_block(
                                blk,
                                prev_ctx_hash,
                                self.options.kv_block_tokens,
                                self.options.kv_num_heads,
                                self.options.kv_head_dim,
                                self.options.rope_theta,
                                self.options.rope_layout,
                            )?;
                            let bytes = pack_kv_bytes(&k, &v);
                            self.kv_engine.put_block(block_key, parent_key, &bytes)?;
                            let unsh = if verify_attention {
                                Some((k.clone(), v.clone()))
                            } else {
                                None
                            };
                            (k, v, unsh)
                        }
                    }
                } else {
                    cache_misses += 1;
                    let (k, v) = synthesize_kv_block(
                        blk,
                        prev_ctx_hash,
                        self.options.kv_block_tokens,
                        self.options.kv_num_heads,
                        self.options.kv_head_dim,
                        self.options.rope_theta,
                        self.options.rope_layout,
                    )?;
                    let bytes = pack_kv_bytes(&k, &v);
                    self.kv_engine.put_block(block_key, parent_key, &bytes)?;
                    let unsh = if verify_attention {
                        Some((k.clone(), v.clone()))
                    } else {
                        None
                    };
                    (k, v, unsh)
                }
            } else if let Some(&(blk_id, old_pos, delta_pos)) = shift_by_new_pos.get(&blk.pos_start)
            {
                // Shifted suffix reuse: fetch cached block from KVVault, apply in-place NEON RoPE shift.
                let loaded = if let Some(&old_key) = self.cached_keys.get(&(blk_id, old_pos)) {
                    match self.kv_engine.get_block(old_key, &mut read_buf)? {
                        Some(Tier::Dram) => {
                            dram_hits += 1;
                            Some(unpack_kv_bytes(&read_buf, half_elems))
                        }
                        Some(Tier::Nvme) => {
                            nvme_hits += 1;
                            Some(unpack_kv_bytes(&read_buf, half_elems))
                        }
                        _ => None,
                    }
                } else {
                    None
                };

                if let Some((mut k, v)) = loaded {
                    let unsh = if verify_attention {
                        Some((k.clone(), v.clone()))
                    } else {
                        None
                    };
                    if delta_pos != 0 {
                        let active_elems =
                            blk.token_len.min(self.options.kv_block_tokens)
                                * self.options.kv_num_heads
                                * self.options.kv_head_dim;
                        rope_shift_f32(
                            &mut k[..active_elems],
                            blk.token_len.min(self.options.kv_block_tokens),
                            self.options.kv_num_heads,
                            self.options.kv_head_dim,
                            delta_pos as i32,
                            self.options.rope_theta,
                            self.options.rope_layout,
                        )?;
                        blocks_rope_shifted += 1;
                    }
                    (k, v, unsh)
                } else {
                    cache_misses += 1;
                    let (k, v) = synthesize_kv_block(
                        blk,
                        prev_ctx_hash,
                        self.options.kv_block_tokens,
                        self.options.kv_num_heads,
                        self.options.kv_head_dim,
                        self.options.rope_theta,
                        self.options.rope_layout,
                    )?;
                    let unsh = if verify_attention {
                        Some((k.clone(), v.clone()))
                    } else {
                        None
                    };
                    (k, v, unsh)
                }
            } else {
                // RecomputeSpan (ColdStart, Inserted, or Mutated): compute fresh KV and persist.
                cache_misses += 1;
                let (k, v) = synthesize_kv_block(
                    blk,
                    prev_ctx_hash,
                    self.options.kv_block_tokens,
                    self.options.kv_num_heads,
                    self.options.kv_head_dim,
                    self.options.rope_theta,
                    self.options.rope_layout,
                )?;
                let bytes = pack_kv_bytes(&k, &v);
                self.kv_engine.put_block(block_key, parent_key, &bytes)?;
                let unsh = if verify_attention {
                    Some((k.clone(), v.clone()))
                } else {
                    None
                };
                (k, v, unsh)
            };

            // Adaptive Boundary Healing: overwrite only the minimal halo tokens after a splice point.
            if let Some(&halo_len) = heal_by_pos.get(&blk.pos_start) {
                let heal_tokens = halo_len.min(blk.token_len).min(self.options.kv_block_tokens);
                if heal_tokens > 0 {
                    let (healed_k, healed_v) = synthesize_kv_block(
                        blk,
                        prev_ctx_hash,
                        self.options.kv_block_tokens,
                        self.options.kv_num_heads,
                        self.options.kv_head_dim,
                        self.options.rope_theta,
                        self.options.rope_layout,
                    )?;
                    let heal_elems =
                        heal_tokens * self.options.kv_num_heads * self.options.kv_head_dim;
                    keys[..heal_elems].copy_from_slice(&healed_k[..heal_elems]);
                    values[..heal_elems].copy_from_slice(&healed_v[..heal_elems]);
                    blocks_boundary_healed += 1;
                }
            }

            // Persist repaired/shifted blocks under their new position key so subsequent turns hit.
            if shift_by_new_pos.contains_key(&blk.pos_start) || heal_by_pos.contains_key(&blk.pos_start) {
                let bytes = pack_kv_bytes(&keys, &values);
                self.kv_engine.put_block(block_key, parent_key, &bytes)?;
            }

            new_cached_keys.insert((blk.block_id, blk.pos_start), block_key);
            parent_key = block_key;
            prev_ctx_hash = splitmix64(prev_ctx_hash ^ blk.content_hash);

            if verify_attention {
                repaired_blocks_kv.push((keys, values, blk.token_len.min(self.options.kv_block_tokens)));
                if let Some((uk, uv)) = unshifted_pair {
                    unshifted_blocks_kv.push((uk, uv, blk.token_len.min(self.options.kv_block_tokens)));
                }
                if let Some((ek, ev)) = exact_kv {
                    exact_blocks_kv.push((ek, ev, blk.token_len.min(self.options.kv_block_tokens)));
                }
            }
        }

        let repair_latency_us = repair_start.elapsed().as_micros() as u64;
        self.prev_blocks = new_blocks;
        self.cached_keys = new_cached_keys;

        // 4. Optional exact multi-head RoPE attention fidelity verification.
        let attention_fidelity = if verify_attention && !exact_blocks_kv.is_empty() {
            let query_pos = repair_plan.total_tokens;
            let (exact_out, exact_w) = evaluate_multihead_attention(
                &exact_blocks_kv,
                self.options.kv_num_heads,
                self.options.kv_head_dim,
                query_pos,
                self.options.rope_theta,
                self.options.rope_layout,
            )?;
            let (repaired_out, repaired_w) = evaluate_multihead_attention(
                &repaired_blocks_kv,
                self.options.kv_num_heads,
                self.options.kv_head_dim,
                query_pos,
                self.options.rope_theta,
                self.options.rope_layout,
            )?;
            let (unshifted_out, _) = evaluate_multihead_attention(
                &unshifted_blocks_kv,
                self.options.kv_num_heads,
                self.options.kv_head_dim,
                query_pos,
                self.options.rope_theta,
                self.options.rope_layout,
            )?;

            let rep_drift = kv_drift_metrics_f32(&exact_out, &repaired_out)?;
            let unsh_drift = kv_drift_metrics_f32(&exact_out, &unshifted_out)?;
            let kl = kl_divergence_f32(&exact_w, &repaired_w)? / (self.options.kv_num_heads as f32);

            Some(AttentionFidelity {
                cosine_similarity: rep_drift.cosine_similarity,
                relative_l2_error: rep_drift.relative_l2_error,
                max_abs_diff: rep_drift.max_abs_diff,
                kl_divergence: kl,
                unshifted_cosine_similarity: unsh_drift.cosine_similarity,
                unshifted_relative_l2_error: unsh_drift.relative_l2_error,
            })
        } else {
            None
        };

        let kv_stats = self.kv_engine.stats()?;
        let memory_saved_bytes = kv_stats
            .raw_bytes_stored
            .saturating_sub(kv_stats.compressed_bytes_stored);
        let flops_avoided_vs_cold = (repair_plan.cost_model.cold_prefill.total_flops
            - repair_plan.cost_model.adaptive_kv_repair.total_flops)
            .max(0.0);

        let total_latency_us = total_start.elapsed().as_micros() as u64;

        Ok(OptimizationReport {
            hardware: self.options.hardware.clone(),
            resource_plan: self.resource_plan.clone(),
            tokens_saved_prioritization: prioritization.tokens_saved,
            tokens_reused_prefix: repair_plan.prefix_reused_tokens,
            tokens_reused_suffix: repair_plan.suffix_reused_tokens,
            tokens_recomputed: repair_plan.recomputed_tokens,
            flops_avoided_vs_cold,
            flops_reduction_vs_cold_pct: repair_plan.cost_model.flops_reduction_vs_cold_pct,
            flops_reduction_vs_naive_pct: repair_plan.cost_model.flops_reduction_vs_naive_pct,
            memory_saved_bytes,
            prioritization,
            repair_plan,
            kv_stats,
            dram_hits,
            nvme_hits,
            cache_misses,
            blocks_rope_shifted,
            blocks_boundary_healed,
            prioritization_latency_us,
            repair_latency_us,
            total_latency_us,
            attention_fidelity,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kvopt_prioritizer::{ContextSegment, DeterministicPrioritizer, SegmentRole};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_slab(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("kvopt_engine_test_{tag}_{nanos}.slab"))
    }

    #[test]
    fn end_to_end_multi_turn_repair_preserves_high_attention_fidelity() {
        let slab = temp_slab("multiturn");
        let mut opts = EngineOptions::new(&slab);
        opts.kv_block_tokens = 64;
        opts.kv_num_heads = 4;
        opts.kv_head_dim = 64;
        opts.dram_bytes_override = Some(opts.block_raw_bytes() * 4); // Force DRAM + NVMe mix
        opts.nvme_bytes_override = Some(16 * 1024 * 1024);
        opts.use_direct_io_override = Some(false);

        let mut engine = KvOptEngine::new(opts).unwrap();
        let prio = DeterministicPrioritizer::default();

        // Turn 1: System + RAG1 + Code1 + RAG2 + RAG3 + Query
        let turn1_segs = vec![
            ContextSegment::new("sys", SegmentRole::System, "You are a systems architecture assistant.")
                .with_token_count(128)
                .with_original_index(0),
            ContextSegment::new("rag-1", SegmentRole::RagChunk, "Original RAG document chunk about cache design.")
                .with_token_count(128)
                .with_original_index(1),
            ContextSegment::new("code-1", SegmentRole::CodeBlock, "fn kv_lookup(key: BlockKey) -> Option<Tier> { ... }")
                .with_token_count(256)
                .with_original_index(2),
            ContextSegment::new("rag-2", SegmentRole::RagChunk, "ARM64 NEON vectorized RoPE rotation rotates pairs of keys.")
                .with_token_count(256)
                .with_original_index(3),
            ContextSegment::new("q", SegmentRole::Query, "Explain RoPE shift and kv_lookup.")
                .with_token_count(64)
                .with_original_index(4),
        ];
        let req1 = PrioritizeRequest::new(turn1_segs, 2048);
        let rep1 = engine.optimize_turn(&req1, &prio, true).unwrap();
        assert_eq!(rep1.tokens_reused_prefix, 0);
        assert_eq!(rep1.tokens_recomputed, 832);

        // Turn 2: Mutate rag-1 (with different length: 192 tokens -> +64 shift for code-1, rag-2, q!)
        let turn2_segs = vec![
            ContextSegment::new("sys", SegmentRole::System, "You are a systems architecture assistant.")
                .with_token_count(128)
                .with_original_index(0),
            ContextSegment::new("rag-1-v2", SegmentRole::RagChunk, "Updated RAG document with expanded NVMe Direct-IO analysis.")
                .with_token_count(192)
                .with_original_index(1),
            ContextSegment::new("code-1", SegmentRole::CodeBlock, "fn kv_lookup(key: BlockKey) -> Option<Tier> { ... }")
                .with_token_count(256)
                .with_original_index(2),
            ContextSegment::new("rag-2", SegmentRole::RagChunk, "ARM64 NEON vectorized RoPE rotation rotates pairs of keys.")
                .with_token_count(256)
                .with_original_index(3),
            ContextSegment::new("q", SegmentRole::Query, "Explain RoPE shift and kv_lookup.")
                .with_token_count(64)
                .with_original_index(4),
        ];
        let req2 = PrioritizeRequest::new(turn2_segs, 2048);
        let rep2 = engine.optimize_turn(&req2, &prio, true).unwrap();

        assert_eq!(rep2.tokens_reused_prefix, 128);
        assert_eq!(rep2.tokens_recomputed, 192);
        assert_eq!(rep2.tokens_reused_suffix, 576);
        assert!(rep2.blocks_rope_shifted > 0);
        assert!(rep2.blocks_boundary_healed > 0);
        assert!(rep2.dram_hits + rep2.nvme_hits > 0);
        assert!(rep2.flops_reduction_vs_cold_pct > 70.0);
        assert!(rep2.flops_reduction_vs_naive_pct > 60.0);

        let fid = rep2.attention_fidelity.expect("attention fidelity");
        assert!(
            fid.cosine_similarity > 0.995,
            "repaired attention cosine too low: {}",
            fid.cosine_similarity
        );
        assert!(
            fid.cosine_similarity > fid.unshifted_cosine_similarity,
            "RoPE-shifted repair ({}) should beat unshifted reuse ({})",
            fid.cosine_similarity,
            fid.unshifted_cosine_similarity
        );

        drop(engine);
        let _ = std::fs::remove_file(&slab);
    }
}
