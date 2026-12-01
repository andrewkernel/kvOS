//! Safe, idiomatic Rust wrappers for KVVault `TieredKVEngine` and ARM64 NEON
//! KV-cache repair and attention verification kernels.

pub mod sys;

use std::ffi::{c_char, c_void, CStr, CString};
use std::fmt;
use std::path::PathBuf;
use std::ptr::{self, NonNull};

/// Errors returned by the KVOpt C++ FFI bridge.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FfiError {
    InvalidArg(String),
    Io(String),
    NotFound,
    Internal(String),
    Oom,
    Unknown(i32),
}

impl fmt::Display for FfiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FfiError::InvalidArg(msg) => write!(f, "invalid argument: {msg}"),
            FfiError::Io(msg) => write!(f, "I/O error: {msg}"),
            FfiError::NotFound => write!(f, "block not found"),
            FfiError::Internal(msg) => write!(f, "internal error: {msg}"),
            FfiError::Oom => write!(f, "out of memory"),
            FfiError::Unknown(code) => write!(f, "unknown FFI status code: {code}"),
        }
    }
}

impl std::error::Error for FfiError {}

fn status_to_result(code: i32, context: &str) -> Result<(), FfiError> {
    match code {
        sys::KVOPT_OK => Ok(()),
        sys::KVOPT_ERR_INVALID_ARG => Err(FfiError::InvalidArg(context.to_string())),
        sys::KVOPT_ERR_IO => Err(FfiError::Io(context.to_string())),
        sys::KVOPT_ERR_NOT_FOUND => Err(FfiError::NotFound),
        sys::KVOPT_ERR_INTERNAL => Err(FfiError::Internal(context.to_string())),
        sys::KVOPT_ERR_OOM => Err(FfiError::Oom),
        other => Err(FfiError::Unknown(other)),
    }
}

/// Element data type of raw KV tensors stored in KVVault.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DType {
    Fp16,
    Bf16,
    Fp32,
}

impl DType {
    pub fn as_u8(self) -> u8 {
        match self {
            DType::Fp16 => sys::KVOPT_DTYPE_FP16,
            DType::Bf16 => sys::KVOPT_DTYPE_BF16,
            DType::Fp32 => sys::KVOPT_DTYPE_FP32,
        }
    }
}

/// Compression / quantization codec for L2 NVMe storage.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum QuantMode {
    None,
    Int8Symmetric,
    Int4Symmetric,
    LosslessLz4,
}

impl QuantMode {
    pub fn as_u8(self) -> u8 {
        match self {
            QuantMode::None => sys::KVOPT_QUANT_NONE,
            QuantMode::Int8Symmetric => sys::KVOPT_QUANT_INT8_SYMMETRIC,
            QuantMode::Int4Symmetric => sys::KVOPT_QUANT_INT4_SYMMETRIC,
            QuantMode::LosslessLz4 => sys::KVOPT_QUANT_LOSSLESS_LZ4,
        }
    }

    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            sys::KVOPT_QUANT_NONE => Some(QuantMode::None),
            sys::KVOPT_QUANT_INT8_SYMMETRIC => Some(QuantMode::Int8Symmetric),
            sys::KVOPT_QUANT_INT4_SYMMETRIC => Some(QuantMode::Int4Symmetric),
            sys::KVOPT_QUANT_LOSSLESS_LZ4 => Some(QuantMode::LosslessLz4),
            _ => None,
        }
    }
}

/// Storage tier from which a block was retrieved.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Tier {
    None,
    Dram,
    Nvme,
}

impl Tier {
    fn from_u8(v: u8) -> Self {
        match v {
            sys::KVOPT_TIER_DRAM => Tier::Dram,
            sys::KVOPT_TIER_NVME => Tier::Nvme,
            _ => Tier::None,
        }
    }
}

/// Memory layout of RoPE rotation pairs along `head_dim`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RopeLayout {
    SplitHalf,
    Interleaved,
}

impl RopeLayout {
    fn as_u32(self) -> u32 {
        match self {
            RopeLayout::SplitHalf => sys::KVOPT_ROPE_SPLIT_HALF,
            RopeLayout::Interleaved => sys::KVOPT_ROPE_INTERLEAVED,
        }
    }
}

/// 128-bit content-addressed KV block key.
pub type BlockKey = sys::KvoptBlockKey;

impl BlockKey {
    pub const ZERO: Self = Self { lo: 0, hi: 0 };

    pub fn new(lo: u64, hi: u64) -> Self {
        Self { lo, hi }
    }

    /// Compute a deterministic 128-bit content-addressed key chained from `parent`.
    pub fn compute(parent: BlockKey, tokens: &[i64], model_salt: u64, dtype: DType) -> Self {
        let ptr = if tokens.is_empty() {
            ptr::null()
        } else {
            tokens.as_ptr()
        };
        unsafe { sys::kvopt_compute_block_key(parent, ptr, tokens.len(), model_salt, dtype.as_u8()) }
    }
}

/// Configuration for [`TieredKvEngine`].
#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub nvme_path: PathBuf,
    pub dram_bytes: usize,
    pub nvme_bytes: usize,
    pub block_raw_bytes: usize,
    pub quant_mode: QuantMode,
    pub dtype: DType,
    pub quant_group_size: u32,
    pub io_threads: u32,
    pub use_direct_io: bool,
    pub recover_existing: bool,
    pub async_write_behind: bool,
}

impl EngineConfig {
    pub fn new(nvme_path: impl Into<PathBuf>, block_raw_bytes: usize) -> Self {
        Self {
            nvme_path: nvme_path.into(),
            dram_bytes: 64 * 1024 * 1024,
            nvme_bytes: 256 * 1024 * 1024,
            block_raw_bytes,
            quant_mode: QuantMode::Int8Symmetric,
            dtype: DType::Fp32,
            quant_group_size: 32,
            io_threads: 4,
            use_direct_io: true,
            recover_existing: false,
            async_write_behind: true,
        }
    }
}

/// Runtime telemetry snapshot from [`TieredKvEngine`].
pub type EngineStats = sys::KvoptEngineStats;

/// Drift and accuracy metrics comparing two FP32 KV buffers.
pub type DriftMetrics = sys::KvoptDriftMetrics;

/// RAII handle to an asynchronous NVMe prefetch batch.
/// Cancels the prefetch automatically on drop if not consumed.
pub struct PrefetchGuard<'a> {
    engine: &'a TieredKvEngine,
    handle: u64,
}

impl<'a> PrefetchGuard<'a> {
    /// Wait for the prefetch to finish and copy decoded blocks into `dsts`.
    pub fn consume(
        mut self,
        keys: &[BlockKey],
        dsts: &mut [&mut [u8]],
    ) -> Result<Vec<Tier>, FfiError> {
        if keys.len() != dsts.len() {
            return Err(FfiError::InvalidArg(format!(
                "keys length ({}) != dsts length ({})",
                keys.len(),
                dsts.len()
            )));
        }
        let expected = self.engine.block_raw_bytes;
        for (i, buf) in dsts.iter().enumerate() {
            if buf.len() != expected {
                return Err(FfiError::InvalidArg(format!(
                    "dsts[{i}] length ({}) != block_raw_bytes ({expected})",
                    buf.len()
                )));
            }
        }

        let mut ptrs: Vec<*mut c_void> = dsts
            .iter_mut()
            .map(|b| b.as_mut_ptr() as *mut c_void)
            .collect();
        let mut raw_tiers = vec![0u8; keys.len()];

        let handle = self.handle;
        // Mark consumed before FFI call so Drop will not cancel an already-consumed handle.
        self.handle = 0;

        let rc = unsafe {
            sys::kvopt_engine_consume_prefetch(
                self.engine.ptr.as_ptr(),
                handle,
                keys.as_ptr(),
                ptrs.as_mut_ptr(),
                keys.len(),
                expected,
                raw_tiers.as_mut_ptr(),
            )
        };
        status_to_result(rc, "kvopt_engine_consume_prefetch")?;
        Ok(raw_tiers.into_iter().map(Tier::from_u8).collect())
    }
}

impl Drop for PrefetchGuard<'_> {
    fn drop(&mut self) {
        if self.handle != 0 {
            unsafe {
                sys::kvopt_engine_cancel_prefetch(self.engine.ptr.as_ptr(), self.handle);
            }
            self.handle = 0;
        }
    }
}

/// Safe RAII wrapper around KVVault's C++20 `TieredKVEngine`.
pub struct TieredKvEngine {
    ptr: NonNull<sys::KvoptEngine>,
    block_raw_bytes: usize,
}

// KVVault's TieredKVEngine internally synchronizes all operations via mutexes/atomics.
unsafe impl Send for TieredKvEngine {}
unsafe impl Sync for TieredKvEngine {}

impl TieredKvEngine {
    /// Create a new KVVault tiered engine with the provided configuration.
    pub fn new(config: &EngineConfig) -> Result<Self, FfiError> {
        if config.block_raw_bytes == 0 {
            return Err(FfiError::InvalidArg(
                "block_raw_bytes must be > 0".to_string(),
            ));
        }
        let path_str = config.nvme_path.to_str().ok_or_else(|| {
            FfiError::InvalidArg("nvme_path is not valid UTF-8".to_string())
        })?;
        if path_str.is_empty() {
            return Err(FfiError::InvalidArg(
                "nvme_path must not be empty".to_string(),
            ));
        }
        let c_path = CString::new(path_str).map_err(|_| {
            FfiError::InvalidArg("nvme_path contains interior NUL byte".to_string())
        })?;

        let raw_cfg = sys::KvoptEngineConfig {
            nvme_path: c_path.as_ptr(),
            dram_bytes: config.dram_bytes,
            nvme_bytes: config.nvme_bytes,
            block_raw_bytes: config.block_raw_bytes,
            quant_mode: config.quant_mode.as_u8(),
            dtype: config.dtype.as_u8(),
            quant_group_size: config.quant_group_size,
            io_threads: config.io_threads,
            use_direct_io: config.use_direct_io,
            recover_existing: config.recover_existing,
            async_write_behind: config.async_write_behind,
        };

        let mut err_buf = [0 as c_char; 512];
        let raw_ptr =
            unsafe { sys::kvopt_engine_create(&raw_cfg, err_buf.as_mut_ptr(), err_buf.len()) };

        match NonNull::new(raw_ptr) {
            Some(ptr) => Ok(Self {
                ptr,
                block_raw_bytes: config.block_raw_bytes,
            }),
            None => {
                let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                    .to_string_lossy()
                    .into_owned();
                let msg = if msg.is_empty() {
                    "kvopt_engine_create returned NULL".to_string()
                } else {
                    msg
                };
                Err(FfiError::Internal(msg))
            }
        }
    }

    /// Fixed uncompressed raw byte size of each KV block.
    pub fn block_raw_bytes(&self) -> usize {
        self.block_raw_bytes
    }

    /// Store a KV block into the engine.
    pub fn put_block(&self, key: BlockKey, parent: BlockKey, data: &[u8]) -> Result<(), FfiError> {
        if data.len() != self.block_raw_bytes {
            return Err(FfiError::InvalidArg(format!(
                "data length ({}) != block_raw_bytes ({})",
                data.len(),
                self.block_raw_bytes
            )));
        }
        let rc = unsafe {
            sys::kvopt_engine_put_block(
                self.ptr.as_ptr(),
                key,
                parent,
                data.as_ptr() as *const c_void,
                data.len(),
            )
        };
        status_to_result(rc, "kvopt_engine_put_block")
    }

    /// Fetch a KV block into `dst`. Returns `Ok(Some(tier))` on hit or `Ok(None)` on miss.
    pub fn get_block(&self, key: BlockKey, dst: &mut [u8]) -> Result<Option<Tier>, FfiError> {
        if dst.len() != self.block_raw_bytes {
            return Err(FfiError::InvalidArg(format!(
                "dst length ({}) != block_raw_bytes ({})",
                dst.len(),
                self.block_raw_bytes
            )));
        }
        let mut raw_tier: u8 = sys::KVOPT_TIER_NONE;
        let rc = unsafe {
            sys::kvopt_engine_get_block(
                self.ptr.as_ptr(),
                key,
                dst.as_mut_ptr() as *mut c_void,
                dst.len(),
                &mut raw_tier,
            )
        };
        if rc == sys::KVOPT_ERR_NOT_FOUND {
            return Ok(None);
        }
        status_to_result(rc, "kvopt_engine_get_block")?;
        Ok(Some(Tier::from_u8(raw_tier)))
    }

    /// Check if a block is currently cached in DRAM or NVMe.
    pub fn has_block(&self, key: BlockKey) -> bool {
        unsafe { sys::kvopt_engine_has_block(self.ptr.as_ptr(), key) }
    }

    /// Asynchronously prefetch `keys` from NVMe into staging buffers.
    pub fn prefetch_blocks(&self, keys: &[BlockKey]) -> Option<PrefetchGuard<'_>> {
        if keys.is_empty() {
            return None;
        }
        let handle =
            unsafe { sys::kvopt_engine_prefetch_blocks(self.ptr.as_ptr(), keys.as_ptr(), keys.len()) };
        if handle == 0 {
            None
        } else {
            Some(PrefetchGuard {
                engine: self,
                handle,
            })
        }
    }

    /// Flush all DRAM-resident blocks to NVMe and fsync.
    pub fn flush(&self) -> Result<(), FfiError> {
        let rc = unsafe { sys::kvopt_engine_flush(self.ptr.as_ptr()) };
        status_to_result(rc, "kvopt_engine_flush")
    }

    /// Evict and invalidate all blocks across DRAM, NVMe, and the prefix index.
    pub fn clear(&self) -> Result<(), FfiError> {
        let rc = unsafe { sys::kvopt_engine_clear(self.ptr.as_ptr()) };
        status_to_result(rc, "kvopt_engine_clear")
    }

    /// Retrieve a consistent snapshot of engine telemetry counters.
    pub fn stats(&self) -> Result<EngineStats, FfiError> {
        let mut stats = EngineStats::default();
        let rc = unsafe { sys::kvopt_engine_stats(self.ptr.as_ptr(), &mut stats) };
        status_to_result(rc, "kvopt_engine_stats")?;
        Ok(stats)
    }
}

impl Drop for TieredKvEngine {
    fn drop(&mut self) {
        unsafe {
            sys::kvopt_engine_destroy(self.ptr.as_ptr());
        }
    }
}

/* =========================================================================
 * ARM64 NEON KV-Cache Repair & Attention Verification Kernels
 * ========================================================================= */

/// Returns `true` if `libkvopt_bridge.a` was compiled with ARM64 NEON SIMD acceleration.
pub fn has_neon_simd() -> bool {
    unsafe { sys::kvopt_has_neon_simd() }
}

fn validate_rope_args(
    slice_len: usize,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    rope_theta: f32,
) -> Result<(), FfiError> {
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(FfiError::InvalidArg(format!(
            "head_dim must be a positive even integer, got {head_dim}"
        )));
    }
    if !rope_theta.is_finite() || rope_theta <= 0.0 {
        return Err(FfiError::InvalidArg(format!(
            "rope_theta must be positive and finite, got {rope_theta}"
        )));
    }
    let expected = seq_len
        .checked_mul(num_heads)
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or_else(|| FfiError::InvalidArg("tensor dimensions overflow usize".to_string()))?;
    if slice_len != expected {
        return Err(FfiError::InvalidArg(format!(
            "keys slice length ({slice_len}) != seq_len * num_heads * head_dim ({expected})"
        )));
    }
    Ok(())
}

/// In-place RoPE positional phase rotation of FP32 cached Key tensors by `delta_pos = new_pos - old_pos`.
pub fn rope_shift_f32(
    keys: &mut [f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    delta_pos: i32,
    rope_theta: f32,
    layout: RopeLayout,
) -> Result<(), FfiError> {
    validate_rope_args(keys.len(), seq_len, num_heads, head_dim, rope_theta)?;
    if keys.is_empty() || delta_pos == 0 {
        return Ok(());
    }
    let rc = unsafe {
        sys::kvopt_rope_shift_f32(
            keys.as_mut_ptr(),
            seq_len,
            num_heads,
            head_dim,
            delta_pos,
            rope_theta,
            layout.as_u32(),
        )
    };
    status_to_result(rc, "kvopt_rope_shift_f32")
}

/// In-place RoPE positional phase rotation of IEEE-754 FP16 cached Key tensors (stored as `u16`).
pub fn rope_shift_f16(
    keys: &mut [u16],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    delta_pos: i32,
    rope_theta: f32,
    layout: RopeLayout,
) -> Result<(), FfiError> {
    validate_rope_args(keys.len(), seq_len, num_heads, head_dim, rope_theta)?;
    if keys.is_empty() || delta_pos == 0 {
        return Ok(());
    }
    let rc = unsafe {
        sys::kvopt_rope_shift_f16(
            keys.as_mut_ptr(),
            seq_len,
            num_heads,
            head_dim,
            delta_pos,
            rope_theta,
            layout.as_u32(),
        )
    };
    status_to_result(rc, "kvopt_rope_shift_f16")
}

/// Fast NEON L2 norm, cosine similarity, relative L2 error, and max/mean abs drift
/// between two equal-length FP32 KV buffers.
pub fn kv_drift_metrics_f32(a: &[f32], b: &[f32]) -> Result<DriftMetrics, FfiError> {
    if a.len() != b.len() {
        return Err(FfiError::InvalidArg(format!(
            "buffer lengths differ: {} vs {}",
            a.len(),
            b.len()
        )));
    }
    if a.is_empty() {
        return Err(FfiError::InvalidArg(
            "buffers must be non-empty".to_string(),
        ));
    }
    let mut metrics = DriftMetrics::default();
    let rc = unsafe {
        sys::kvopt_kv_drift_metrics_f32(a.as_ptr(), b.as_ptr(), a.len(), &mut metrics)
    };
    status_to_result(rc, "kvopt_kv_drift_metrics_f32")?;
    Ok(metrics)
}

/// Fast NEON single-query scaled dot-product attention over a KV cache sequence.
///
/// - `query`: `[head_dim]`
/// - `keys`: `[seq_len, head_dim]`
/// - `values`: `[seq_len, head_dim]`
/// - `scale`: if `<= 0.0`, defaults to `1.0 / sqrt(head_dim)`
/// - `out_output`: `[head_dim]`
/// - `out_weights`: optional `[seq_len]` softmax weights
#[allow(clippy::too_many_arguments)]
pub fn attention_output_f32(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    seq_len: usize,
    head_dim: usize,
    scale: f32,
    out_output: &mut [f32],
    out_weights: Option<&mut [f32]>,
) -> Result<(), FfiError> {
    if seq_len == 0 || head_dim == 0 {
        return Err(FfiError::InvalidArg(
            "seq_len and head_dim must be > 0".to_string(),
        ));
    }
    let kv_len = seq_len
        .checked_mul(head_dim)
        .ok_or_else(|| FfiError::InvalidArg("seq_len * head_dim overflow".to_string()))?;
    if query.len() != head_dim {
        return Err(FfiError::InvalidArg(format!(
            "query length ({}) != head_dim ({head_dim})",
            query.len()
        )));
    }
    if keys.len() != kv_len || values.len() != kv_len {
        return Err(FfiError::InvalidArg(format!(
            "keys ({}) / values ({}) length != seq_len * head_dim ({kv_len})",
            keys.len(),
            values.len()
        )));
    }
    if out_output.len() != head_dim {
        return Err(FfiError::InvalidArg(format!(
            "out_output length ({}) != head_dim ({head_dim})",
            out_output.len()
        )));
    }
    let weights_ptr = match out_weights {
        Some(w) => {
            if w.len() != seq_len {
                return Err(FfiError::InvalidArg(format!(
                    "out_weights length ({}) != seq_len ({seq_len})",
                    w.len()
                )));
            }
            w.as_mut_ptr()
        }
        None => ptr::null_mut(),
    };

    let rc = unsafe {
        sys::kvopt_attention_output_f32(
            query.as_ptr(),
            keys.as_ptr(),
            values.as_ptr(),
            seq_len,
            head_dim,
            scale,
            out_output.as_mut_ptr(),
            weights_ptr,
        )
    };
    status_to_result(rc, "kvopt_attention_output_f32")
}

/// Compute KL divergence `D_KL(p || q)` between two equal-length softmax distributions.
pub fn kl_divergence_f32(p: &[f32], q: &[f32]) -> Result<f32, FfiError> {
    if p.len() != q.len() || p.is_empty() {
        return Err(FfiError::InvalidArg(format!(
            "p ({}) and q ({}) must be non-empty and equal length",
            p.len(),
            q.len()
        )));
    }
    Ok(unsafe { sys::kvopt_kl_divergence_f32(p.as_ptr(), q.as_ptr(), p.len()) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_slab_path(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("kvopt_ffi_test_{tag}_{nanos}.slab"))
    }

    #[test]
    fn neon_simd_available_on_arm64() {
        #[cfg(target_arch = "aarch64")]
        assert!(has_neon_simd());
        #[cfg(not(target_arch = "aarch64"))]
        let _ = has_neon_simd();
    }

    #[test]
    fn rope_shift_f32_invertibility_and_bounds() {
        let seq_len = 16;
        let num_heads = 4;
        let head_dim = 64;
        let original: Vec<f32> = (0..(seq_len * num_heads * head_dim))
            .map(|i| ((i % 97) as f32 - 48.0) * 0.03)
            .collect();

        for layout in [RopeLayout::SplitHalf, RopeLayout::Interleaved] {
            let mut buf = original.clone();
            rope_shift_f32(&mut buf, seq_len, num_heads, head_dim, 37, 10000.0, layout).unwrap();
            rope_shift_f32(&mut buf, seq_len, num_heads, head_dim, -37, 10000.0, layout).unwrap();
            let metrics = kv_drift_metrics_f32(&original, &buf).unwrap();
            assert!(metrics.cosine_similarity > 0.999_999);
            assert!(metrics.max_abs_diff < 1e-5, "max_abs_diff={}", metrics.max_abs_diff);
        }

        // Bounds and invalid arg checks
        let mut small = vec![0.0f32; 10];
        assert!(rope_shift_f32(&mut small, 2, 2, 4, 5, 10000.0, RopeLayout::SplitHalf).is_err());
        assert!(rope_shift_f32(&mut small, 1, 1, 3, 5, 10000.0, RopeLayout::SplitHalf).is_err());
        assert!(rope_shift_f32(&mut small, 1, 1, 10, 5, -1.0, RopeLayout::SplitHalf).is_err());
    }

    #[test]
    fn rope_shift_f16_roundtrip() {
        // Simple IEEE-754 FP16 values: 1.0 = 0x3C00, -0.5 = 0xB800
        let seq_len = 4;
        let num_heads = 2;
        let head_dim = 16;
        let original: Vec<u16> = (0..(seq_len * num_heads * head_dim))
            .map(|i| if i % 2 == 0 { 0x3C00 } else { 0xB800 })
            .collect();
        let mut buf = original.clone();
        rope_shift_f16(&mut buf, seq_len, num_heads, head_dim, 12, 10000.0, RopeLayout::SplitHalf)
            .unwrap();
        rope_shift_f16(&mut buf, seq_len, num_heads, head_dim, -12, 10000.0, RopeLayout::SplitHalf)
            .unwrap();
        // FP16 round-trip should match within a couple ULPs
        let max_ulp = original
            .iter()
            .zip(buf.iter())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap();
        assert!(max_ulp <= 4, "max FP16 ULP diff: {max_ulp}");
    }

    #[test]
    fn attention_rope_relative_invariance_and_kl() {
        let seq_len = 32;
        let head_dim = 64;
        let mut q: Vec<f32> = (0..head_dim).map(|i| ((i as f32) * 0.17).sin()).collect();
        let mut k: Vec<f32> = (0..(seq_len * head_dim))
            .map(|i| ((i as f32) * 0.13).cos())
            .collect();
        let v: Vec<f32> = (0..(seq_len * head_dim))
            .map(|i| ((i as f32) * 0.07).sin())
            .collect();

        let mut out_orig = vec![0.0f32; head_dim];
        let mut w_orig = vec![0.0f32; seq_len];
        attention_output_f32(&q, &k, &v, seq_len, head_dim, 0.0, &mut out_orig, Some(&mut w_orig))
            .unwrap();

        // Shift both query and keys by the same +delta_pos: RoPE dot products are invariant!
        rope_shift_f32(&mut q, 1, 1, head_dim, 128, 10000.0, RopeLayout::SplitHalf).unwrap();
        rope_shift_f32(&mut k, seq_len, 1, head_dim, 128, 10000.0, RopeLayout::SplitHalf).unwrap();

        let mut out_shifted = vec![0.0f32; head_dim];
        let mut w_shifted = vec![0.0f32; seq_len];
        attention_output_f32(
            &q,
            &k,
            &v,
            seq_len,
            head_dim,
            0.0,
            &mut out_shifted,
            Some(&mut w_shifted),
        )
        .unwrap();

        let drift = kv_drift_metrics_f32(&out_orig, &out_shifted).unwrap();
        assert!(drift.cosine_similarity > 0.999_99);
        assert!(drift.relative_l2_error < 1e-5);
        let kl = kl_divergence_f32(&w_orig, &w_shifted).unwrap();
        assert!(kl < 1e-6, "expected near-zero KL divergence, got {kl}");
    }

    #[test]
    fn tiered_kv_engine_dram_nvme_prefetch_roundtrip() {
        let slab_path = temp_slab_path("roundtrip");
        let block_raw_bytes = 4096; // 1024 f32 values
        let mut cfg = EngineConfig::new(&slab_path, block_raw_bytes);
        cfg.dram_bytes = block_raw_bytes * 2; // Force spill to NVMe after 2 blocks
        cfg.nvme_bytes = 4 * 1024 * 1024;
        cfg.quant_mode = QuantMode::Int8Symmetric;
        cfg.dtype = DType::Fp32;
        cfg.use_direct_io = false;
        cfg.async_write_behind = false;

        let engine = TieredKvEngine::new(&cfg).expect("create TieredKvEngine");

        let mut keys = Vec::new();
        let mut parent = BlockKey::ZERO;
        let mut payloads = Vec::new();

        for i in 0..6u32 {
            let tokens = [i as i64, (i + 100) as i64, (i + 200) as i64];
            let key = BlockKey::compute(parent, &tokens, 0xCAFE_BABE, DType::Fp32);
            let floats: Vec<f32> = (0..(block_raw_bytes / 4))
                .map(|j| ((i as f32) * 0.5) + ((j as f32) * 0.001).sin())
                .collect();
            let bytes: Vec<u8> = floats.iter().flat_map(|f| f.to_le_bytes()).collect();
            engine.put_block(key, parent, &bytes).unwrap();
            keys.push(key);
            payloads.push(floats);
            parent = key;
        }

        // First block should have been evicted from DRAM and served from NVMe
        let mut read_buf = vec![0u8; block_raw_bytes];
        let tier = engine.get_block(keys[0], &mut read_buf).unwrap();
        assert_eq!(tier, Some(Tier::Nvme));

        // Verify INT8 symmetric quantization preserved high cosine similarity
        let recovered: Vec<f32> = read_buf
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let drift = kv_drift_metrics_f32(&payloads[0], &recovered).unwrap();
        assert!(
            drift.cosine_similarity > 0.999,
            "unexpected INT8 cosine similarity: {}",
            drift.cosine_similarity
        );

        // Prefetch two blocks
        let pf_keys = [keys[1], keys[2]];
        let guard = engine.prefetch_blocks(&pf_keys).expect("prefetch handle");
        let mut b1 = vec![0u8; block_raw_bytes];
        let mut b2 = vec![0u8; block_raw_bytes];
        let mut dsts: [&mut [u8]; 2] = [&mut b1, &mut b2];
        let tiers = guard.consume(&pf_keys, &mut dsts).unwrap();
        assert_eq!(tiers.len(), 2);
        assert!(tiers.iter().all(|&t| t != Tier::None));

        // Check miss
        let missing = BlockKey::new(0xDEAD, 0xBEEF);
        assert!(!engine.has_block(missing));
        assert_eq!(engine.get_block(missing, &mut read_buf).unwrap(), None);

        // Check stats
        let stats = engine.stats().unwrap();
        assert_eq!(stats.puts, 6);
        assert!(stats.compression_ratio > 2.5, "ratio={}", stats.compression_ratio);

        engine.clear().unwrap();
        assert!(!engine.has_block(keys[0]));

        drop(engine);
        let _ = std::fs::remove_file(&slab_path);
    }

    #[test]
    fn invalid_engine_config_returns_err() {
        let cfg = EngineConfig::new("", 0);
        assert!(TieredKvEngine::new(&cfg).is_err());
    }
}
