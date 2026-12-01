//! Raw C ABI declarations matching `cpp/include/kvopt_ffi.h`.

#![allow(non_camel_case_types)]

use std::ffi::{c_char, c_void};

pub const KVOPT_OK: i32 = 0;
pub const KVOPT_ERR_INVALID_ARG: i32 = -1;
pub const KVOPT_ERR_IO: i32 = -2;
pub const KVOPT_ERR_NOT_FOUND: i32 = -3;
pub const KVOPT_ERR_INTERNAL: i32 = -4;
pub const KVOPT_ERR_OOM: i32 = -5;

pub const KVOPT_DTYPE_FP16: u8 = 0;
pub const KVOPT_DTYPE_BF16: u8 = 1;
pub const KVOPT_DTYPE_FP32: u8 = 2;

pub const KVOPT_QUANT_NONE: u8 = 0;
pub const KVOPT_QUANT_INT8_SYMMETRIC: u8 = 1;
pub const KVOPT_QUANT_INT4_SYMMETRIC: u8 = 2;
pub const KVOPT_QUANT_LOSSLESS_LZ4: u8 = 3;

pub const KVOPT_TIER_NONE: u8 = 0;
pub const KVOPT_TIER_DRAM: u8 = 1;
pub const KVOPT_TIER_NVME: u8 = 2;

pub const KVOPT_ROPE_SPLIT_HALF: u32 = 0;
pub const KVOPT_ROPE_INTERLEAVED: u32 = 1;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct KvoptBlockKey {
    pub lo: u64,
    pub hi: u64,
}

#[repr(C)]
#[derive(Debug)]
pub struct KvoptEngineConfig {
    pub nvme_path: *const c_char,
    pub dram_bytes: usize,
    pub nvme_bytes: usize,
    pub block_raw_bytes: usize,
    pub quant_mode: u8,
    pub dtype: u8,
    pub quant_group_size: u32,
    pub io_threads: u32,
    pub use_direct_io: bool,
    pub recover_existing: bool,
    pub async_write_behind: bool,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct KvoptEngineStats {
    pub dram_hits: u64,
    pub nvme_hits: u64,
    pub misses: u64,
    pub puts: u64,
    pub dram_evictions: u64,
    pub nvme_evictions: u64,
    pub bytes_written_nvme: u64,
    pub bytes_read_nvme: u64,
    pub raw_bytes_stored: u64,
    pub compressed_bytes_stored: u64,
    pub dram_blocks: u64,
    pub nvme_blocks: u64,
    pub dram_bytes: u64,
    pub nvme_bytes: u64,
    pub async_writes_enqueued: u64,
    pub async_writes_completed: u64,
    pub prefetch_hits: u64,
    pub compression_ratio: f64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct KvoptDriftMetrics {
    pub l2_norm_a: f32,
    pub l2_norm_b: f32,
    pub l2_diff: f32,
    pub relative_l2_error: f32,
    pub cosine_similarity: f32,
    pub max_abs_diff: f32,
    pub mean_abs_diff: f32,
}

#[repr(C)]
pub struct KvoptEngine {
    _private: [u8; 0],
}

extern "C" {
    pub fn kvopt_engine_create(
        config: *const KvoptEngineConfig,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> *mut KvoptEngine;

    pub fn kvopt_engine_destroy(engine: *mut KvoptEngine);

    pub fn kvopt_engine_put_block(
        engine: *mut KvoptEngine,
        key: KvoptBlockKey,
        parent: KvoptBlockKey,
        src: *const c_void,
        raw_bytes: usize,
    ) -> i32;

    pub fn kvopt_engine_get_block(
        engine: *mut KvoptEngine,
        key: KvoptBlockKey,
        dst: *mut c_void,
        raw_bytes: usize,
        out_tier: *mut u8,
    ) -> i32;

    pub fn kvopt_engine_has_block(engine: *const KvoptEngine, key: KvoptBlockKey) -> bool;

    pub fn kvopt_engine_prefetch_blocks(
        engine: *mut KvoptEngine,
        keys: *const KvoptBlockKey,
        num_keys: usize,
    ) -> u64;

    pub fn kvopt_engine_consume_prefetch(
        engine: *mut KvoptEngine,
        handle: u64,
        keys: *const KvoptBlockKey,
        dsts: *const *mut c_void,
        num_blocks: usize,
        raw_bytes: usize,
        out_tiers: *mut u8,
    ) -> i32;

    pub fn kvopt_engine_cancel_prefetch(engine: *mut KvoptEngine, handle: u64);

    pub fn kvopt_engine_flush(engine: *mut KvoptEngine) -> i32;

    pub fn kvopt_engine_clear(engine: *mut KvoptEngine) -> i32;

    pub fn kvopt_engine_stats(
        engine: *const KvoptEngine,
        out_stats: *mut KvoptEngineStats,
    ) -> i32;

    pub fn kvopt_compute_block_key(
        parent: KvoptBlockKey,
        tokens: *const i64,
        num_tokens: usize,
        model_salt: u64,
        dtype: u8,
    ) -> KvoptBlockKey;

    pub fn kvopt_has_neon_simd() -> bool;

    pub fn kvopt_rope_shift_f32(
        keys: *mut f32,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        delta_pos: i32,
        rope_theta: f32,
        layout: u32,
    ) -> i32;

    pub fn kvopt_rope_shift_f16(
        keys: *mut u16,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        delta_pos: i32,
        rope_theta: f32,
        layout: u32,
    ) -> i32;

    pub fn kvopt_kv_drift_metrics_f32(
        a: *const f32,
        b: *const f32,
        count: usize,
        out_metrics: *mut KvoptDriftMetrics,
    ) -> i32;

    pub fn kvopt_attention_output_f32(
        query: *const f32,
        keys: *const f32,
        values: *const f32,
        seq_len: usize,
        head_dim: usize,
        scale: f32,
        out_output: *mut f32,
        out_weights_opt: *mut f32,
    ) -> i32;

    pub fn kvopt_kl_divergence_f32(p: *const f32, q: *const f32, count: usize) -> f32;
}
