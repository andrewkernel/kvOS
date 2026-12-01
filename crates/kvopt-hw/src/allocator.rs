//! Unified-memory resource planning and deterministic Pareto distortion-rate KV-cache allocation.

use std::cmp::Ordering;
use std::fmt;

use crate::probe::{HardwareProfile, MemoryPressure};

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * 1024 * 1024;

/// Target storage tier for a KV-cache block or layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StorageTier {
    /// Resident in the L1 DRAM buffer pool (lowest latency, consumes host/unified RAM).
    L1Dram,
    /// Persisted in the L2 NVMe slab via Direct I/O (preserves RAM, moderate read latency).
    L2Nvme,
    /// Not cached; recomputed on demand during attention prefill (zero storage, high compute latency).
    Recompute,
}

impl fmt::Display for StorageTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StorageTier::L1Dram => write!(f, "L1Dram"),
            StorageTier::L2Nvme => write!(f, "L2Nvme"),
            StorageTier::Recompute => write!(f, "Recompute"),
        }
    }
}

/// KVVault-compatible KV-cache codec precision modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CodecPrecision {
    /// Raw FP16/BF16 with no compression (`kvvault::QuantMode::NONE = 0`).
    NoneFp16,
    /// Lossless LZ4 frame compression (`kvvault::QuantMode::LOSSLESS_LZ4 = 3`).
    LosslessLz4,
    /// Per-group symmetric INT8 quantization (`kvvault::QuantMode::INT8_SYMMETRIC = 1`).
    Int8Symmetric,
    /// Per-group symmetric INT4 quantization (`kvvault::QuantMode::INT4_SYMMETRIC = 2`).
    Int4Symmetric,
}

impl CodecPrecision {
    /// Integer discriminant matching `kvvault::QuantMode` in `kvvault/types.hpp`.
    pub const fn kvvault_quant_mode_id(self) -> u8 {
        match self {
            CodecPrecision::NoneFp16 => 0,
            CodecPrecision::Int8Symmetric => 1,
            CodecPrecision::Int4Symmetric => 2,
            CodecPrecision::LosslessLz4 => 3,
        }
    }

    /// Expected stored size relative to raw FP16 bytes (assuming group_size = 32 for INT8/INT4).
    ///
    /// - `NoneFp16`: 1.0000x (2 bytes/elem)
    /// - `LosslessLz4`: ~0.8500x (conservative FP16 KV tensor compressibility)
    /// - `Int8Symmetric`: 0.5625x (1 byte/elem + 4B scale per 32 elems = 36 / 64)
    /// - `Int4Symmetric`: 0.3125x (0.5 byte/elem + 4B scale per 32 elems = 20 / 64)
    pub const fn size_multiplier(self) -> f64 {
        match self {
            CodecPrecision::NoneFp16 => 1.0,
            CodecPrecision::LosslessLz4 => 0.85,
            CodecPrecision::Int8Symmetric => 0.5625,
            CodecPrecision::Int4Symmetric => 0.3125,
        }
    }

    /// Expected base relative attention-output distortion (unit-sensitivity cosine/L2 drift).
    pub const fn base_distortion(self) -> f64 {
        match self {
            CodecPrecision::NoneFp16 => 0.0,
            CodecPrecision::LosslessLz4 => 0.0,
            CodecPrecision::Int8Symmetric => 0.0008,
            CodecPrecision::Int4Symmetric => 0.0085,
        }
    }

    /// Estimated CPU/NEON decode overhead in microseconds per MiB of raw FP16 KV data.
    pub const fn decode_overhead_us_per_mib(self) -> f64 {
        match self {
            CodecPrecision::NoneFp16 => 0.0,
            CodecPrecision::LosslessLz4 => 220.0,
            CodecPrecision::Int8Symmetric => 85.0,
            CodecPrecision::Int4Symmetric => 130.0,
        }
    }

    /// Compressed byte size for a given raw FP16 block size (always >= 1 when `raw_bytes > 0`).
    pub fn compressed_bytes(self, raw_bytes: u64) -> u64 {
        if raw_bytes == 0 {
            return 0;
        }
        ((raw_bytes as f64) * self.size_multiplier()).ceil().max(1.0) as u64
    }

    /// Estimated decode latency in milliseconds for a given raw FP16 block size.
    pub fn decode_latency_ms(self, raw_bytes: u64) -> f64 {
        let mib = raw_bytes as f64 / (MIB as f64);
        (mib * self.decode_overhead_us_per_mib()) / 1000.0
    }
}

impl fmt::Display for CodecPrecision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CodecPrecision::NoneFp16 => write!(f, "NoneFp16"),
            CodecPrecision::LosslessLz4 => write!(f, "LosslessLz4"),
            CodecPrecision::Int8Symmetric => write!(f, "Int8Symmetric"),
            CodecPrecision::Int4Symmetric => write!(f, "Int4Symmetric"),
        }
    }
}

/// LLM architecture and memory footprint specification.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelSpec {
    /// Human-readable model identifier (e.g. `"Qwen2.5-14B-Q4_K_M"`).
    pub name: String,
    /// Parameter count in billions (e.g. `14.0`).
    pub param_count_billions: f64,
    /// Resident model weight footprint in bytes.
    pub weight_bytes: u64,
    /// Number of transformer layers.
    pub num_layers: u32,
    /// Number of KV heads per layer (GQA/MQA aware).
    pub num_kv_heads: u32,
    /// Dimension of each attention head.
    pub head_dim: u32,
    /// Bytes per KV element (2 for FP16/BF16, 4 for FP32).
    pub dtype_bytes: u32,
    /// Target maximum context length in tokens.
    pub max_context_tokens: u32,
    /// Concurrent active sequences / batch size.
    pub active_batch_size: u32,
    /// Tokens per KV-cache block (e.g. 16, 64, or 128).
    pub kv_block_tokens: u32,
}

impl ModelSpec {
    /// Construct a `ModelSpec` from parameter count and average bits per weight.
    #[allow(clippy::too_many_arguments)]
    pub fn from_params(
        name: impl Into<String>,
        param_count_billions: f64,
        bits_per_weight: f64,
        num_layers: u32,
        num_kv_heads: u32,
        head_dim: u32,
        max_context_tokens: u32,
    ) -> Self {
        let weight_bytes =
            (param_count_billions * 1e9 * (bits_per_weight.max(1.0) / 8.0)).ceil() as u64;
        Self {
            name: name.into(),
            param_count_billions,
            weight_bytes,
            num_layers: num_layers.max(1),
            num_kv_heads: num_kv_heads.max(1),
            head_dim: head_dim.max(1),
            dtype_bytes: 2,
            max_context_tokens: max_context_tokens.max(1),
            active_batch_size: 1,
            kv_block_tokens: 64,
        }
    }

    /// Preset for a 14B Q4_K_M model (e.g. Qwen2.5-14B-Instruct, ~8.9 GiB weights, 48 layers, 8 KV heads).
    pub fn qwen_14b_q4() -> Self {
        Self::from_params("Qwen2.5-14B-Q4_K_M", 14.7, 4.85, 48, 8, 128, 32768)
    }

    /// Preset for an 8B Q4_K_M model (e.g. Llama-3.1-8B-Instruct, ~4.9 GiB weights, 32 layers, 8 KV heads).
    pub fn llama_8b_q4() -> Self {
        Self::from_params("Llama-3.1-8B-Q4_K_M", 8.03, 4.85, 32, 8, 128, 32768)
    }

    /// Preset for a 32B Q4_K_M model (e.g. Qwen2.5-32B-Instruct, ~19.8 GiB weights, 64 layers, 8 KV heads).
    pub fn qwen_32b_q4() -> Self {
        Self::from_params("Qwen2.5-32B-Q4_K_M", 32.5, 4.85, 64, 8, 128, 32768)
    }

    /// Raw KV bytes (Key + Value) per token for a single layer.
    pub fn kv_bytes_per_token_per_layer(&self) -> u64 {
        2u64.saturating_mul(self.num_kv_heads as u64)
            .saturating_mul(self.head_dim as u64)
            .saturating_mul(self.dtype_bytes as u64)
    }

    /// Raw KV bytes (Key + Value) per token across all layers.
    pub fn kv_bytes_per_token_total(&self) -> u64 {
        self.kv_bytes_per_token_per_layer()
            .saturating_mul(self.num_layers as u64)
    }

    /// Raw KV bytes for one block (one layer, `kv_block_tokens` tokens).
    pub fn kv_block_raw_bytes(&self) -> u64 {
        self.kv_bytes_per_token_per_layer()
            .saturating_mul(self.kv_block_tokens as u64)
    }

    /// Total raw KV cache size for `max_context_tokens * active_batch_size` across all layers.
    pub fn full_context_kv_bytes(&self) -> u64 {
        self.kv_bytes_per_token_total()
            .saturating_mul(self.max_context_tokens as u64)
            .saturating_mul(self.active_batch_size.max(1) as u64)
    }

    /// Estimate GPU/Metal activation working set (MLP scratchpad, attention logits, command buffers).
    pub fn estimated_activation_working_set_bytes(&self) -> u64 {
        // Base Metal/CUDA runtime + compute graph buffers (~384 MiB)
        // + parameter-scaled activation buffers (~75 MiB per billion params)
        // + context-scaled attention scratchpad (~4 KiB per context token * batch)
        let base = 384 * MIB;
        let param_term = (self.param_count_billions.max(0.5) * 75.0 * (MIB as f64)) as u64;
        let ctx_term = (self.max_context_tokens as u64)
            .saturating_mul(self.active_batch_size.max(1) as u64)
            .saturating_mul(4096);
        base.saturating_add(param_term).saturating_add(ctx_term)
    }
}

/// Configuration knobs for [`plan_resources`].
#[derive(Debug, Clone, PartialEq)]
pub struct AllocatorConfig {
    /// Minimum OS / compositor safety reserve in bytes (if `None`, auto-computed from total RAM).
    pub os_safety_reserve_bytes: Option<u64>,
    /// Upper cap on L2 NVMe slab capacity in bytes.
    pub nvme_max_capacity_bytes: u64,
    /// Desired total KV-cache working capacity across L1 + L2 (if `None`, defaults to 2x full context KV).
    pub desired_kv_cache_bytes: Option<u64>,
    /// Maximum acceptable weighted accuracy loss (0.0 = lossless only, 0.01 = 1% budget).
    pub max_accuracy_loss: f64,
    /// Target per-turn KV restore/repair latency budget in milliseconds.
    pub target_latency_budget_ms: f64,
    /// Prefer Direct I/O (`F_NOCACHE` / `O_DIRECT`) for NVMe slabs to avoid OS page-cache bloat.
    pub prefer_direct_io: bool,
}

impl Default for AllocatorConfig {
    fn default() -> Self {
        Self {
            os_safety_reserve_bytes: None,
            nvme_max_capacity_bytes: 16 * GIB,
            desired_kv_cache_bytes: None,
            max_accuracy_loss: 0.005,
            target_latency_budget_ms: 50.0,
            prefer_direct_io: true,
        }
    }
}

/// Hardware-aware tiered KV-cache resource plan for configuring KVVault and repair workers.
#[derive(Debug, Clone, PartialEq)]
pub struct ResourcePlan {
    /// Safe L1 DRAM KV-cache capacity in bytes.
    pub l1_dram_budget_bytes: u64,
    /// Safe L2 NVMe slab KV-cache capacity in bytes.
    pub l2_nvme_budget_bytes: u64,
    /// Estimated model weights + GPU/Metal activation working set in bytes.
    pub model_and_activation_bytes: u64,
    /// Reserved OS/compositor safety headroom in bytes.
    pub os_reserve_bytes: u64,
    /// Signed RAM headroom after model, activations, and OS reserve (`available - model - os`).
    pub ram_headroom_bytes: i64,
    /// True when unified memory is under contention and L1 DRAM must stay lean to avoid OOM/thrashing.
    pub unified_memory_contention: bool,
    /// Recommended default KVVault codec precision for NVMe-tiered blocks.
    pub default_codec: CodecPrecision,
    /// Whether to enable Direct I/O (`F_NOCACHE` / `O_DIRECT`) on NVMe slabs.
    pub use_direct_io: bool,
    /// Whether to enable async write-behind DRAM queues (disabled under tight unified memory).
    pub async_write_behind: bool,
    /// Optimal NVMe I/O worker thread count.
    pub io_threads: u32,
    /// Optimal ARM64 NEON / SIMD KV-repair worker thread count.
    pub simd_repair_threads: u32,
    /// Optimal asynchronous layer prefetch depth (number of layers prefetched ahead).
    pub prefetch_depth_layers: u32,
    /// Human-readable summary explaining the allocation decisions.
    pub rationale: String,
}

/// Compute a hardware-aware L1 DRAM / L2 NVMe budget, codec, and concurrency plan.
///
/// On unified-memory systems (such as 16 GiB Apple Silicon running a 14B model), CPU DRAM and
/// GPU/Metal share the same physical pool. This planner models model weights + GPU activation
/// working set against available RAM, detects unified-memory contention, clamps L1 DRAM to a
/// safe minimal hot window, and offloads KV capacity to Direct-I/O NVMe to prevent Metal OOM
/// and OS page-cache thrashing.
pub fn plan_resources(
    hw: &HardwareProfile,
    model: &ModelSpec,
    cfg: &AllocatorConfig,
) -> ResourcePlan {
    let activation_bytes = model.estimated_activation_working_set_bytes();
    let model_and_activation_bytes = model.weight_bytes.saturating_add(activation_bytes);

    let os_reserve_bytes = cfg.os_safety_reserve_bytes.unwrap_or_else(|| {
        if hw.is_unified_memory {
            // Unified memory needs a stricter floor so WindowServer + Metal allocator stay healthy.
            let pct = (hw.total_ram_bytes as f64 * 0.12) as u64;
            pct.max(1536 * MIB)
        } else {
            let pct = (hw.total_ram_bytes as f64 * 0.10) as u64;
            pct.max(2 * GIB)
        }
    });

    // Apply a conservative available-RAM discount if OS memory pressure is already elevated.
    let effective_available_bytes = match hw.memory_pressure {
        MemoryPressure::Normal => hw.available_ram_bytes,
        MemoryPressure::Warning => (hw.available_ram_bytes as f64 * 0.80) as u64,
        MemoryPressure::Critical => (hw.available_ram_bytes as f64 * 0.50) as u64,
    };

    let required_non_kv = model_and_activation_bytes.saturating_add(os_reserve_bytes);
    let ram_headroom_bytes = (effective_available_bytes as i128 - required_non_kv as i128)
        .clamp(i64::MIN as i128, i64::MAX as i128) as i64;

    // Desired total KV capacity across L1 + L2 (defaults to 2x full context for multi-turn/prefix reuse).
    let full_ctx_kv = model.full_context_kv_bytes().max(256 * MIB);
    let desired_kv_total = cfg
        .desired_kv_cache_bytes
        .unwrap_or_else(|| full_ctx_kv.saturating_mul(2))
        .max(256 * MIB);

    // Unified-memory contention occurs when unified RAM has < 20% of total RAM left as headroom,
    // or when OS memory pressure is non-normal.
    let contention_threshold = (hw.total_ram_bytes as f64 * 0.20) as i64;
    let unified_memory_contention = hw.is_unified_memory
        && (ram_headroom_bytes < contention_threshold || hw.memory_pressure != MemoryPressure::Normal);

    // Compute safe L1 DRAM budget.
    let l1_dram_budget_bytes = if ram_headroom_bytes <= 0 {
        // Zero/negative headroom: keep only a tiny 64 MiB hot staging ring for active layer repair
        // so we never OOM unified DRAM and lean almost entirely on Direct-I/O NVMe.
        64 * MIB
    } else if unified_memory_contention {
        // Under unified memory contention, use at most 35% of remaining headroom, capped at 256 MiB,
        // with a 64 MiB floor for active block staging.
        let safe_slice = ((ram_headroom_bytes as u64) as f64 * 0.35) as u64;
        safe_slice.clamp(64 * MIB, 256 * MIB).min(desired_kv_total)
    } else {
        // Generous RAM headroom: allocate up to 60% of headroom, capped by desired KV total.
        let safe_slice = ((ram_headroom_bytes as u64) as f64 * 0.60) as u64;
        safe_slice.min(desired_kv_total).max(128 * MIB)
    };

    // Choose default NVMe codec based on contention, accuracy budget, and NVMe spill volume.
    let default_codec = if cfg.max_accuracy_loss <= 0.0 {
        if unified_memory_contention {
            CodecPrecision::LosslessLz4
        } else {
            CodecPrecision::NoneFp16
        }
    } else if unified_memory_contention {
        // Under tight unified memory, INT8 gives ~1.78x NVMe bandwidth & space savings with <0.08% drift.
        if cfg.max_accuracy_loss >= CodecPrecision::Int8Symmetric.base_distortion() {
            CodecPrecision::Int8Symmetric
        } else {
            CodecPrecision::LosslessLz4
        }
    } else if desired_kv_total > l1_dram_budget_bytes
        && cfg.max_accuracy_loss >= CodecPrecision::Int8Symmetric.base_distortion()
    {
        CodecPrecision::Int8Symmetric
    } else {
        CodecPrecision::LosslessLz4
    };

    // Compute L2 NVMe budget to absorb everything that does not fit in L1 DRAM (plus prefix archive).
    let nvme_needed_raw = if unified_memory_contention {
        // Always provision full desired KV cache on NVMe under tight unified RAM.
        desired_kv_total
    } else {
        desired_kv_total
            .saturating_sub(l1_dram_budget_bytes)
            .max(full_ctx_kv)
    };
    let nvme_needed_compressed = default_codec.compressed_bytes(nvme_needed_raw);
    // Align up to 64 MiB granularity and clamp to configured max capacity.
    let aligned_nvme = ((nvme_needed_compressed + 64 * MIB - 1) / (64 * MIB)) * (64 * MIB);
    let l2_nvme_budget_bytes = aligned_nvme
        .max(256 * MIB)
        .min(cfg.nvme_max_capacity_bytes.max(256 * MIB));

    // Direct I/O is mandatory under unified memory contention so OS page cache doesn't duplicate NVMe slabs.
    let use_direct_io = cfg.prefer_direct_io || unified_memory_contention;

    // Async write-behind queues extra dirty blocks in DRAM; disable when unified memory is tight.
    let async_write_behind = !unified_memory_contention && l1_dram_budget_bytes >= 512 * MIB;

    // Thread sizing:
    // - On Apple Silicon (hybrid P/E cores): run NVMe I/O workers on E-cores (up to 4) and
    //   SIMD RoPE/repair kernels on P-cores (leaving 1 P-core for Metal/main dispatch when possible).
    // - On symmetric CPUs: split cleanly without oversubscribing.
    let io_threads = if hw.e_cores > 0 {
        hw.e_cores.min(4).max(2)
    } else {
        (hw.total_cores / 4).clamp(2, 8)
    };

    let simd_repair_threads = if hw.is_apple_silicon {
        if hw.p_cores > 1 {
            hw.p_cores - 1
        } else {
            1
        }
    } else {
        (hw.p_cores / 2).clamp(1, 16)
    };

    // Async layer prefetch depth: how many layers to prefetch ahead to hide NVMe latency.
    // Compute single-layer KV transfer time at NVMe read bandwidth + random seek latency.
    let single_layer_raw_bytes = model
        .kv_bytes_per_token_per_layer()
        .saturating_mul((model.max_context_tokens / 4).max(model.kv_block_tokens) as u64);
    let single_layer_compressed = default_codec.compressed_bytes(single_layer_raw_bytes);
    let nvme_transfer_ms = (single_layer_compressed as f64)
        / (hw.nvme_read_gbps.max(0.1) * 1e6)
        + (hw.nvme_random_read_us / 1000.0);
    let per_layer_budget_ms =
        (cfg.target_latency_budget_ms / (model.num_layers.max(1) as f64)).max(0.25);
    let raw_prefetch_depth = (nvme_transfer_ms / per_layer_budget_ms).ceil() as u32;
    let prefetch_depth_layers = if unified_memory_contention {
        // Cap prefetch depth to 3 layers under tight unified RAM to bound in-flight staging buffers.
        raw_prefetch_depth.clamp(1, 3.min(model.num_layers))
    } else {
        raw_prefetch_depth.clamp(2, 8.min(model.num_layers))
    };

    let rationale = if unified_memory_contention {
        format!(
            "Tight unified memory on {} ({:.1} GiB total, {:.1} GiB avail vs {:.1} GiB model+activations): \
             clamping L1 DRAM to {} MiB and offloading {:.2} GiB KV cache to Direct-I/O NVMe ({})",
            hw.cpu_brand,
            hw.total_ram_gib(),
            hw.available_ram_gib(),
            model_and_activation_bytes as f64 / (GIB as f64),
            l1_dram_budget_bytes / MIB,
            l2_nvme_budget_bytes as f64 / (GIB as f64),
            default_codec
        )
    } else {
        format!(
            "Ample RAM headroom on {} ({:.1} GiB avail, {:.1} GiB headroom): \
             allocating {:.2} GiB L1 DRAM + {:.2} GiB L2 NVMe ({}, async_write_behind={})",
            hw.cpu_brand,
            hw.available_ram_gib(),
            ram_headroom_bytes as f64 / (GIB as f64),
            l1_dram_budget_bytes as f64 / (GIB as f64),
            l2_nvme_budget_bytes as f64 / (GIB as f64),
            default_codec,
            async_write_behind
        )
    };

    ResourcePlan {
        l1_dram_budget_bytes,
        l2_nvme_budget_bytes,
        model_and_activation_bytes,
        os_reserve_bytes,
        ram_headroom_bytes,
        unified_memory_contention,
        default_codec,
        use_direct_io,
        async_write_behind,
        io_threads,
        simd_repair_threads,
        prefetch_depth_layers,
        rationale,
    }
}

/// Demand descriptor for a single KV-cache block or layer passed to [`allocate_blocks`].
#[derive(Debug, Clone, PartialEq)]
pub struct BlockDemand {
    /// Unique deterministic block identifier.
    pub id: u64,
    /// Transformer layer index.
    pub layer_idx: u32,
    /// Number of tokens covered by this block.
    pub token_count: u32,
    /// Uncompressed FP16 byte size of this block.
    pub raw_bytes: u64,
    /// Accuracy sensitivity weight (> 0.0; higher means quantization hurts attention fidelity more).
    pub sensitivity: f64,
    /// Expected reuse/access frequency (>= 0.0; higher means stronger preference for L1 DRAM).
    pub access_frequency: f64,
    /// Wall-clock cost in milliseconds to recompute this block from scratch if not cached.
    pub recompute_cost_ms: f64,
}

/// Strict resource, accuracy, and latency constraints for [`allocate_blocks`].
#[derive(Debug, Clone, PartialEq)]
pub struct AllocationConstraints {
    /// Hard L1 DRAM byte ceiling.
    pub l1_dram_budget_bytes: u64,
    /// Hard L2 NVMe byte ceiling.
    pub l2_nvme_budget_bytes: u64,
    /// Strict maximum weighted distortion ceiling across all allocated blocks.
    pub max_total_distortion: f64,
    /// Strict maximum total restore/decode/recompute latency ceiling in milliseconds.
    pub max_total_latency_ms: f64,
}

impl AllocationConstraints {
    /// Derive default block constraints directly from a [`ResourcePlan`] and [`AllocatorConfig`].
    pub fn from_plan(plan: &ResourcePlan, cfg: &AllocatorConfig) -> Self {
        Self {
            l1_dram_budget_bytes: plan.l1_dram_budget_bytes,
            l2_nvme_budget_bytes: plan.l2_nvme_budget_bytes,
            max_total_distortion: cfg.max_accuracy_loss.max(0.0),
            max_total_latency_ms: cfg.target_latency_budget_ms.max(0.1),
        }
    }
}

/// Per-block tier and codec decision produced by [`allocate_blocks`].
#[derive(Debug, Clone, PartialEq)]
pub struct BlockAssignment {
    pub id: u64,
    pub layer_idx: u32,
    pub tier: StorageTier,
    pub codec: CodecPrecision,
    pub raw_bytes: u64,
    pub stored_bytes: u64,
    pub estimated_distortion: f64,
    pub estimated_latency_ms: f64,
}

/// Complete deterministic output of the Pareto distortion-rate water-filling allocator.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockAllocationPlan {
    /// Per-block assignments ordered by input `id` ascending for deterministic consumption.
    pub assignments: Vec<BlockAssignment>,
    pub total_raw_bytes: u64,
    pub total_l1_dram_bytes: u64,
    pub total_l2_nvme_bytes: u64,
    pub total_stored_bytes: u64,
    /// Fraction of raw bytes saved (`1.0 - total_stored_bytes / total_raw_bytes`).
    pub memory_savings_fraction: f64,
    pub total_estimated_distortion: f64,
    pub total_estimated_latency_ms: f64,
    pub blocks_in_dram: usize,
    pub blocks_in_nvme: usize,
    pub blocks_recomputed: usize,
}

#[derive(Debug, Clone, Copy)]
struct PrecisionStep {
    idx: usize,
    block_id: u64,
    from_codec: CodecPrecision,
    to_codec: CodecPrecision,
    delta_distortion: f64,
    delta_bytes_saved: u64,
    delta_decode_ms: f64,
    slope: f64,
}

fn nvme_read_ms(stored_bytes: u64, hw: &HardwareProfile) -> f64 {
    let transfer_ms = (stored_bytes as f64) / (hw.nvme_read_gbps.max(0.1) * 1e6);
    transfer_ms + (hw.nvme_random_read_us / 1000.0)
}

fn dram_read_ms(stored_bytes: u64, hw: &HardwareProfile) -> f64 {
    (stored_bytes as f64) / (hw.memory_bandwidth_gbps.max(1.0) * 1e6)
}

/// Deterministic Pareto Distortion-Rate Water-Filling & Tier Knapsack Allocator.
///
/// Stage 1 (Precision Water-Filling):
/// - Normalizes block sensitivities so total sensitivity weight sums to 1.0.
/// - Starts all blocks at lossless `NoneFp16` (0 distortion, 0 decode overhead).
/// - Upgrades to `LosslessLz4` where latency allows (0 distortion, ~15% free memory savings).
/// - Computes the marginal distortion-per-byte-saved slope (`lambda = delta_distortion / delta_bytes_saved`)
///   for discrete Pareto transitions (`-> Int8Symmetric -> Int4Symmetric`) and water-fills in
///   ascending order of `lambda` (ties broken deterministically by `block.id`) while strictly
///   respecting `constraints.max_total_distortion` and decode latency bounds.
///
/// Stage 2 (Tier Knapsack Placement):
/// - Ranks blocks by L1 DRAM residency value-per-byte (`access_frequency * nvme_read_ms / stored_bytes`,
///   ties broken by `block.id`) and packs into `L1Dram` up to `l1_dram_budget_bytes`.
/// - Places remaining blocks into `L2Nvme` if they fit `l2_nvme_budget_bytes` and NVMe restore is
///   faster than `recompute_cost_ms`; otherwise assigns `Recompute` (0 stored bytes, 0 distortion).
pub fn allocate_blocks(
    demands: &[BlockDemand],
    hw: &HardwareProfile,
    constraints: &AllocationConstraints,
) -> BlockAllocationPlan {
    if demands.is_empty() {
        return BlockAllocationPlan {
            assignments: Vec::new(),
            total_raw_bytes: 0,
            total_l1_dram_bytes: 0,
            total_l2_nvme_bytes: 0,
            total_stored_bytes: 0,
            memory_savings_fraction: 0.0,
            total_estimated_distortion: 0.0,
            total_estimated_latency_ms: 0.0,
            blocks_in_dram: 0,
            blocks_in_nvme: 0,
            blocks_recomputed: 0,
        };
    }

    // Sort a canonical working copy by block id ascending so output is independent of input order.
    let mut sorted: Vec<BlockDemand> = demands.to_vec();
    sorted.sort_by_key(|b| b.id);

    let total_sensitivity: f64 = sorted
        .iter()
        .map(|b| b.sensitivity.max(1e-9))
        .sum::<f64>()
        .max(1e-9);

    let norm_weights: Vec<f64> = sorted
        .iter()
        .map(|b| b.sensitivity.max(1e-9) / total_sensitivity)
        .collect();

    let n = sorted.len();
    let mut codecs = vec![CodecPrecision::NoneFp16; n];
    let mut total_distortion = 0.0f64;
    let mut total_decode_ms = 0.0f64;

    // Reserve at most 40% of total latency budget for codec decode overhead so I/O has headroom.
    let decode_latency_cap_ms = constraints.max_total_latency_ms * 0.40;

    // Phase 1a: Lossless LZ4 pass (zero distortion, maximizes lossless savings within decode budget).
    // Prioritize largest blocks first for best bytes-saved per decode-ms.
    let mut lz4_order: Vec<usize> = (0..n).collect();
    lz4_order.sort_by(|&a, &b| {
        sorted[b]
            .raw_bytes
            .cmp(&sorted[a].raw_bytes)
            .then_with(|| sorted[a].id.cmp(&sorted[b].id))
    });
    for idx in lz4_order {
        let raw = sorted[idx].raw_bytes;
        let dec_ms = CodecPrecision::LosslessLz4.decode_latency_ms(raw);
        if total_decode_ms + dec_ms <= decode_latency_cap_ms {
            codecs[idx] = CodecPrecision::LosslessLz4;
            total_decode_ms += dec_ms;
        }
    }

    // Phase 1b: Lossy Pareto Water-Filling (`current -> Int8Symmetric`, then `Int8Symmetric -> Int4Symmetric`).
    // Iteratively pick the globally lowest marginal distortion-per-byte-saved step until no feasible step remains.
    loop {
        let mut best_step: Option<PrecisionStep> = None;

        for idx in 0..n {
            let cur = codecs[idx];
            let next = match cur {
                CodecPrecision::NoneFp16 | CodecPrecision::LosslessLz4 => {
                    CodecPrecision::Int8Symmetric
                }
                CodecPrecision::Int8Symmetric => CodecPrecision::Int4Symmetric,
                CodecPrecision::Int4Symmetric => continue,
            };

            let raw = sorted[idx].raw_bytes;
            let cur_bytes = cur.compressed_bytes(raw);
            let next_bytes = next.compressed_bytes(raw);
            if next_bytes >= cur_bytes {
                continue;
            }
            let delta_bytes_saved = cur_bytes - next_bytes;

            let w = norm_weights[idx];
            let delta_distortion = w * (next.base_distortion() - cur.base_distortion());
            let delta_decode_ms = next.decode_latency_ms(raw) - cur.decode_latency_ms(raw);

            // Strictly enforce accuracy-loss ceiling (with tiny epsilon guard against FP rounding overshoot).
            if total_distortion + delta_distortion > constraints.max_total_distortion + 1e-12 {
                continue;
            }
            // Enforce decode latency cap.
            if total_decode_ms + delta_decode_ms > decode_latency_cap_ms + 1e-9 {
                continue;
            }

            let slope = delta_distortion / (delta_bytes_saved as f64);
            let candidate = PrecisionStep {
                idx,
                block_id: sorted[idx].id,
                from_codec: cur,
                to_codec: next,
                delta_distortion,
                delta_bytes_saved,
                delta_decode_ms,
                slope,
            };

            let is_better = match best_step {
                None => true,
                Some(ref best) => match candidate.slope.partial_cmp(&best.slope) {
                    Some(Ordering::Less) => true,
                    Some(Ordering::Equal) => {
                        candidate.delta_bytes_saved > best.delta_bytes_saved
                            || (candidate.delta_bytes_saved == best.delta_bytes_saved
                                && candidate.block_id < best.block_id)
                    }
                    _ => false,
                },
            };
            if is_better {
                best_step = Some(candidate);
            }
        }

        match best_step {
            Some(step) => {
                debug_assert_eq!(codecs[step.idx], step.from_codec);
                codecs[step.idx] = step.to_codec;
                total_distortion += step.delta_distortion;
                total_decode_ms = (total_decode_ms + step.delta_decode_ms).max(0.0);
            }
            None => break,
        }
    }

    // Phase 2: Tier Knapsack Placement (L1Dram vs L2Nvme vs Recompute).
    // Rank by L1 residency value per stored byte: hotter & higher-NVMe-latency blocks go to L1 DRAM.
    let mut tier_order: Vec<usize> = (0..n).collect();
    tier_order.sort_by(|&a, &b| {
        let bytes_a = codecs[a].compressed_bytes(sorted[a].raw_bytes).max(1);
        let bytes_b = codecs[b].compressed_bytes(sorted[b].raw_bytes).max(1);
        let val_a = (sorted[a].access_frequency.max(0.01) * nvme_read_ms(bytes_a, hw))
            / (bytes_a as f64);
        let val_b = (sorted[b].access_frequency.max(0.01) * nvme_read_ms(bytes_b, hw))
            / (bytes_b as f64);
        val_b
            .partial_cmp(&val_a)
            .unwrap_or(Ordering::Equal)
            .then_with(|| sorted[a].id.cmp(&sorted[b].id))
    });

    let mut used_l1 = 0u64;
    let mut used_l2 = 0u64;
    let mut tiers = vec![StorageTier::Recompute; n];
    let mut stored_bytes_vec = vec![0u64; n];
    let mut latencies_ms = vec![0.0f64; n];
    let mut distortions = vec![0.0f64; n];

    for idx in tier_order {
        let block = &sorted[idx];
        let codec = codecs[idx];
        let cbytes = codec.compressed_bytes(block.raw_bytes);
        let dec_ms = codec.decode_latency_ms(block.raw_bytes);
        let block_dist = norm_weights[idx] * codec.base_distortion();

        if used_l1.saturating_add(cbytes) <= constraints.l1_dram_budget_bytes {
            tiers[idx] = StorageTier::L1Dram;
            used_l1 = used_l1.saturating_add(cbytes);
            stored_bytes_vec[idx] = cbytes;
            latencies_ms[idx] = dram_read_ms(cbytes, hw) + dec_ms;
            distortions[idx] = block_dist;
        } else {
            let nvme_ms = nvme_read_ms(cbytes, hw) + dec_ms;
            let nvme_fits = used_l2.saturating_add(cbytes) <= constraints.l2_nvme_budget_bytes;
            let nvme_faster_than_recompute = nvme_ms <= block.recompute_cost_ms;

            if nvme_fits && nvme_faster_than_recompute {
                tiers[idx] = StorageTier::L2Nvme;
                used_l2 = used_l2.saturating_add(cbytes);
                stored_bytes_vec[idx] = cbytes;
                latencies_ms[idx] = nvme_ms;
                distortions[idx] = block_dist;
            } else {
                tiers[idx] = StorageTier::Recompute;
                codecs[idx] = CodecPrecision::NoneFp16;
                stored_bytes_vec[idx] = 0;
                latencies_ms[idx] = block.recompute_cost_ms;
                distortions[idx] = 0.0;
            }
        }
    }

    let mut assignments = Vec::with_capacity(n);
    let mut total_raw_bytes = 0u64;
    let mut total_stored_bytes = 0u64;
    let mut final_distortion = 0.0f64;
    let mut final_latency_ms = 0.0f64;
    let mut blocks_in_dram = 0usize;
    let mut blocks_in_nvme = 0usize;
    let mut blocks_recomputed = 0usize;

    for idx in 0..n {
        let b = &sorted[idx];
        total_raw_bytes = total_raw_bytes.saturating_add(b.raw_bytes);
        total_stored_bytes = total_stored_bytes.saturating_add(stored_bytes_vec[idx]);
        final_distortion += distortions[idx];
        final_latency_ms += latencies_ms[idx];
        match tiers[idx] {
            StorageTier::L1Dram => blocks_in_dram += 1,
            StorageTier::L2Nvme => blocks_in_nvme += 1,
            StorageTier::Recompute => blocks_recomputed += 1,
        }
        assignments.push(BlockAssignment {
            id: b.id,
            layer_idx: b.layer_idx,
            tier: tiers[idx],
            codec: codecs[idx],
            raw_bytes: b.raw_bytes,
            stored_bytes: stored_bytes_vec[idx],
            estimated_distortion: distortions[idx],
            estimated_latency_ms: latencies_ms[idx],
        });
    }

    let memory_savings_fraction = if total_raw_bytes > 0 {
        1.0 - (total_stored_bytes as f64 / total_raw_bytes as f64)
    } else {
        0.0
    };

    BlockAllocationPlan {
        assignments,
        total_raw_bytes,
        total_l1_dram_bytes: used_l1,
        total_l2_nvme_bytes: used_l2,
        total_stored_bytes,
        memory_savings_fraction,
        total_estimated_distortion: final_distortion,
        total_estimated_latency_ms: final_latency_ms,
        blocks_in_dram,
        blocks_in_nvme,
        blocks_recomputed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tight_16gb_unified_ram_14b_shifts_to_nvme_direct_io() {
        let hw = HardwareProfile::apple_m5_16gb();
        let model = ModelSpec::qwen_14b_q4();
        let cfg = AllocatorConfig::default();

        let plan = plan_resources(&hw, &model, &cfg);

        assert!(
            plan.unified_memory_contention,
            "16 GiB unified RAM + 14B Q4 model must detect unified memory contention"
        );
        assert!(
            plan.use_direct_io,
            "Direct I/O must be enabled under unified memory contention"
        );
        assert!(
            !plan.async_write_behind,
            "Async write-behind should be disabled when unified RAM is tight"
        );
        assert!(
            plan.l1_dram_budget_bytes <= 256 * MIB,
            "L1 DRAM budget ({} MiB) must stay small to avoid OOMing unified RAM",
            plan.l1_dram_budget_bytes / MIB
        );
        assert!(
            plan.l2_nvme_budget_bytes >= 4 * plan.l1_dram_budget_bytes,
            "L2 NVMe budget ({} MiB) must absorb the bulk of KV cache vs L1 DRAM ({} MiB)",
            plan.l2_nvme_budget_bytes / MIB,
            plan.l1_dram_budget_bytes / MIB
        );
        assert!(plan.io_threads >= 2 && plan.io_threads <= 4);
        assert_eq!(plan.simd_repair_threads, 3); // 4 P-cores - 1 for Metal dispatch
        assert!(plan.prefetch_depth_layers >= 1 && plan.prefetch_depth_layers <= 3);
    }

    #[test]
    fn test_64gb_workstation_14b_allocates_generous_dram() {
        let hw = HardwareProfile::workstation_64gb();
        let model = ModelSpec::qwen_14b_q4();
        let cfg = AllocatorConfig::default();

        let plan = plan_resources(&hw, &model, &cfg);

        assert!(!plan.unified_memory_contention);
        assert!(
            plan.l1_dram_budget_bytes >= 2 * GIB,
            "64 GiB workstation should allocate generous L1 DRAM (got {} MiB)",
            plan.l1_dram_budget_bytes / MIB
        );
        assert!(plan.async_write_behind);
        assert!(plan.simd_repair_threads >= 4);
    }

    #[test]
    fn test_water_filling_respects_accuracy_ceiling_and_prioritizes_sensitivity() {
        let hw = HardwareProfile::apple_m5_16gb();
        // 12 blocks: 4 high-sensitivity (attention sinks / early layers),
        // 4 medium-sensitivity, 4 low-sensitivity (middle redundant layers).
        let mut demands = Vec::new();
        for i in 0..12u64 {
            let sensitivity = if i < 4 {
                10.0 // critical
            } else if i < 8 {
                2.0 // moderate
            } else {
                0.2 // low sensitivity
            };
            demands.push(BlockDemand {
                id: i,
                layer_idx: i as u32,
                token_count: 64,
                raw_bytes: 2 * MIB,
                sensitivity,
                access_frequency: if i < 4 { 5.0 } else { 1.0 },
                recompute_cost_ms: 8.0,
            });
        }

        // Strict accuracy-loss ceiling: 0.0015 (allows low-sensitivity blocks to drop to INT4/INT8
        // while forcing high-sensitivity blocks to stay higher precision).
        let constraints = AllocationConstraints {
            l1_dram_budget_bytes: 8 * MIB,
            l2_nvme_budget_bytes: 64 * MIB,
            max_total_distortion: 0.0015,
            max_total_latency_ms: 100.0,
        };

        let plan = allocate_blocks(&demands, &hw, &constraints);

        assert!(
            plan.total_estimated_distortion <= constraints.max_total_distortion + 1e-12,
            "Distortion {} exceeded strict ceiling {}",
            plan.total_estimated_distortion,
            constraints.max_total_distortion
        );
        assert!(
            plan.memory_savings_fraction > 0.30,
            "Expected meaningful memory savings, got {:.2}%",
            plan.memory_savings_fraction * 100.0
        );
        assert!(plan.total_l1_dram_bytes <= constraints.l1_dram_budget_bytes);
        assert!(plan.total_l2_nvme_bytes <= constraints.l2_nvme_budget_bytes);

        // Low-sensitivity blocks (ids 8..12) must be quantized at least as aggressively as
        // high-sensitivity blocks (ids 0..4).
        let avg_hi_mult: f64 = plan.assignments[0..4]
            .iter()
            .map(|a| a.codec.size_multiplier())
            .sum::<f64>()
            / 4.0;
        let avg_lo_mult: f64 = plan.assignments[8..12]
            .iter()
            .map(|a| a.codec.size_multiplier())
            .sum::<f64>()
            / 4.0;
        assert!(
            avg_lo_mult < avg_hi_mult,
            "Low-sensitivity blocks (avg mult {:.3}) should be quantized more aggressively than high-sensitivity blocks (avg mult {:.3})",
            avg_lo_mult,
            avg_hi_mult
        );

        // Zero-distortion ceiling must produce strictly 0.0 distortion.
        let lossless_constraints = AllocationConstraints {
            max_total_distortion: 0.0,
            ..constraints.clone()
        };
        let lossless_plan = allocate_blocks(&demands, &hw, &lossless_constraints);
        assert_eq!(lossless_plan.total_estimated_distortion, 0.0);
        for a in &lossless_plan.assignments {
            assert!(
                matches!(
                    a.codec,
                    CodecPrecision::NoneFp16 | CodecPrecision::LosslessLz4
                ),
                "Zero distortion ceiling must only use lossless codecs, got {:?}",
                a.codec
            );
        }

        // Determinism check: reversed input order yields bit-identical plan.
        let mut reversed = demands.clone();
        reversed.reverse();
        let plan_rev = allocate_blocks(&reversed, &hw, &constraints);
        assert_eq!(plan, plan_rev);
    }

    #[test]
    fn test_tier_recompute_fallback_when_budgets_exhausted() {
        let hw = HardwareProfile::apple_m5_16gb();
        let demands: Vec<BlockDemand> = (0..6)
            .map(|i| BlockDemand {
                id: i,
                layer_idx: i as u32,
                token_count: 64,
                raw_bytes: 4 * MIB,
                sensitivity: 1.0,
                access_frequency: (6 - i) as f64,
                recompute_cost_ms: 10.0,
            })
            .collect();

        // Even with INT4 compression (4 MiB -> 1.25 MiB/block), 2 MiB L1 fits 1 block
        // and 3 MiB L2 fits 2 blocks, forcing the remaining 3 blocks to Recompute.
        let constraints = AllocationConstraints {
            l1_dram_budget_bytes: 2 * MIB,
            l2_nvme_budget_bytes: 3 * MIB,
            max_total_distortion: 0.01,
            max_total_latency_ms: 200.0,
        };

        let plan = allocate_blocks(&demands, &hw, &constraints);
        assert!(plan.blocks_in_dram >= 1);
        assert!(plan.blocks_in_nvme >= 1);
        assert!(plan.blocks_recomputed >= 1);
        assert_eq!(
            plan.blocks_in_dram + plan.blocks_in_nvme + plan.blocks_recomputed,
            6
        );
        assert!(plan.total_l1_dram_bytes <= constraints.l1_dram_budget_bytes);
        assert!(plan.total_l2_nvme_bytes <= constraints.l2_nvme_budget_bytes);
    }

    #[test]
    fn test_kvvault_quant_mode_mapping() {
        assert_eq!(CodecPrecision::NoneFp16.kvvault_quant_mode_id(), 0);
        assert_eq!(CodecPrecision::Int8Symmetric.kvvault_quant_mode_id(), 1);
        assert_eq!(CodecPrecision::Int4Symmetric.kvvault_quant_mode_id(), 2);
        assert_eq!(CodecPrecision::LosslessLz4.kvvault_quant_mode_id(), 3);
    }
}
