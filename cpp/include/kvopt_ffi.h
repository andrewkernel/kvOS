#ifndef KVOPT_FFI_H
#define KVOPT_FFI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Status codes & enumerations
 * ========================================================================= */

typedef enum KvoptStatus {
    KVOPT_OK = 0,
    KVOPT_ERR_INVALID_ARG = -1,
    KVOPT_ERR_IO = -2,
    KVOPT_ERR_NOT_FOUND = -3,
    KVOPT_ERR_INTERNAL = -4,
    KVOPT_ERR_OOM = -5,
} KvoptStatus;

typedef enum KvoptDType {
    KVOPT_DTYPE_FP16 = 0,
    KVOPT_DTYPE_BF16 = 1,
    KVOPT_DTYPE_FP32 = 2,
} KvoptDType;

typedef enum KvoptQuantMode {
    KVOPT_QUANT_NONE = 0,
    KVOPT_QUANT_INT8_SYMMETRIC = 1,
    KVOPT_QUANT_INT4_SYMMETRIC = 2,
    KVOPT_QUANT_LOSSLESS_LZ4 = 3,
} KvoptQuantMode;

typedef enum KvoptTier {
    KVOPT_TIER_NONE = 0,
    KVOPT_TIER_DRAM = 1,
    KVOPT_TIER_NVME = 2,
} KvoptTier;

typedef enum KvoptRopeLayout {
    KVOPT_ROPE_SPLIT_HALF = 0,
    KVOPT_ROPE_INTERLEAVED = 1,
} KvoptRopeLayout;

/* =========================================================================
 * Core POD types
 * ========================================================================= */

/// 128-bit content-addressed KV block key (matches kvvault::BlockKey).
typedef struct KvoptBlockKey {
    uint64_t lo;
    uint64_t hi;
} KvoptBlockKey;

/// Configuration for creating a KVVault TieredKVEngine instance.
typedef struct KvoptEngineConfig {
    /// Path to the NVMe slab backing file (required, non-null, non-empty).
    const char* nvme_path;
    /// L1 DRAM buffer pool capacity in bytes.
    size_t dram_bytes;
    /// L2 NVMe slab file capacity in bytes.
    size_t nvme_bytes;
    /// Fixed uncompressed raw byte size of each KV block (must be > 0).
    size_t block_raw_bytes;
    /// KvoptQuantMode for NVMe storage.
    uint8_t quant_mode;
    /// KvoptDType of raw KV tensor elements.
    uint8_t dtype;
    /// Elements per scale group for INT8/INT4 quantization (0 -> default 32).
    uint32_t quant_group_size;
    /// Number of persistent NVMe I/O worker threads (0 -> default 4).
    uint32_t io_threads;
    /// Enable Direct I/O (F_NOCACHE on macOS, O_DIRECT on Linux).
    bool use_direct_io;
    /// Recover valid committed blocks from existing slab file on startup.
    bool recover_existing;
    /// Enable background write-behind NVMe persistence queue.
    bool async_write_behind;
} KvoptEngineConfig;

/// Runtime telemetry snapshot from TieredKVEngine.
typedef struct KvoptEngineStats {
    uint64_t dram_hits;
    uint64_t nvme_hits;
    uint64_t misses;
    uint64_t puts;
    uint64_t dram_evictions;
    uint64_t nvme_evictions;
    uint64_t bytes_written_nvme;
    uint64_t bytes_read_nvme;
    uint64_t raw_bytes_stored;
    uint64_t compressed_bytes_stored;
    uint64_t dram_blocks;
    uint64_t nvme_blocks;
    /// Current raw bytes resident in L1 DRAM (`dram_blocks * block_raw_bytes`).
    uint64_t dram_bytes;
    /// Current compressed bytes stored in L2 NVMe (`compressed_bytes_stored`).
    uint64_t nvme_bytes;
    uint64_t async_writes_enqueued;
    uint64_t async_writes_completed;
    uint64_t prefetch_hits;
    /// Effective compression ratio (`raw_bytes_stored / compressed_bytes_stored`, or 1.0).
    double compression_ratio;
} KvoptEngineStats;

/// Drift and accuracy metrics comparing two FP32 KV tensors.
typedef struct KvoptDriftMetrics {
    float l2_norm_a;
    float l2_norm_b;
    float l2_diff;
    float relative_l2_error;
    float cosine_similarity;
    float max_abs_diff;
    float mean_abs_diff;
} KvoptDriftMetrics;

/// Opaque handle to a KVVault TieredKVEngine.
typedef struct KvoptEngine KvoptEngine;

/* =========================================================================
 * KVVault TieredKVEngine C FFI
 * ========================================================================= */

/// Create a new KVVault TieredKVEngine. Returns NULL on error and writes a
/// null-terminated diagnostic into `err_buf` (if `err_buf != NULL && err_buf_len > 0`).
KvoptEngine* kvopt_engine_create(const KvoptEngineConfig* config,
                                 char* err_buf,
                                 size_t err_buf_len);

/// Destroy a TieredKVEngine instance. Safe to pass NULL.
void kvopt_engine_destroy(KvoptEngine* engine);

/// Store a KV block into the engine. Returns KVOPT_OK (0) on success.
int32_t kvopt_engine_put_block(KvoptEngine* engine,
                               KvoptBlockKey key,
                               KvoptBlockKey parent,
                               const void* src,
                               size_t raw_bytes);

/// Fetch a KV block into `dst`.
/// Sets `*out_tier` (if non-null) to KVOPT_TIER_DRAM, KVOPT_TIER_NVME, or KVOPT_TIER_NONE.
/// Returns KVOPT_OK on hit, KVOPT_ERR_NOT_FOUND on miss, or another negative KvoptStatus on error.
int32_t kvopt_engine_get_block(KvoptEngine* engine,
                               KvoptBlockKey key,
                               void* dst,
                               size_t raw_bytes,
                               uint8_t* out_tier);

/// Returns true if `key` is currently cached in DRAM or NVMe.
bool kvopt_engine_has_block(const KvoptEngine* engine, KvoptBlockKey key);

/// Asynchronously prefetch `num_keys` blocks from NVMe into staging buffers.
/// Returns a non-zero prefetch handle on success, or 0 if `num_keys == 0` or on error.
uint64_t kvopt_engine_prefetch_blocks(KvoptEngine* engine,
                                      const KvoptBlockKey* keys,
                                      size_t num_keys);

/// Wait for an asynchronous prefetch handle and copy decoded blocks into `dsts[0..num_blocks-1]`.
/// `out_tiers` (optional, length `num_blocks`) receives per-block KvoptTier outcomes.
/// Returns KVOPT_OK on success.
int32_t kvopt_engine_consume_prefetch(KvoptEngine* engine,
                                      uint64_t handle,
                                      const KvoptBlockKey* keys,
                                      void* const* dsts,
                                      size_t num_blocks,
                                      size_t raw_bytes,
                                      uint8_t* out_tiers);

/// Cancel an unconsumed prefetch handle. Safe to pass 0.
void kvopt_engine_cancel_prefetch(KvoptEngine* engine, uint64_t handle);

/// Flush all DRAM-resident blocks to NVMe and fsync.
int32_t kvopt_engine_flush(KvoptEngine* engine);

/// Evict and invalidate all blocks across DRAM, NVMe, and the prefix index.
int32_t kvopt_engine_clear(KvoptEngine* engine);

/// Retrieve a consistent snapshot of engine telemetry counters.
int32_t kvopt_engine_stats(const KvoptEngine* engine, KvoptEngineStats* out_stats);

/// Compute a deterministic 128-bit content-addressed block key by chaining
/// `parent` with `tokens[0..num_tokens-1]`, `model_salt`, and `dtype`.
KvoptBlockKey kvopt_compute_block_key(KvoptBlockKey parent,
                                      const int64_t* tokens,
                                      size_t num_tokens,
                                      uint64_t model_salt,
                                      uint8_t dtype);

/// Returns true if compiled with ARM64 NEON SIMD acceleration.
bool kvopt_has_neon_simd(void);

/* =========================================================================
 * ARM64 NEON KV-Cache Repair & Attention Verification Kernels
 * ========================================================================= */

/// In-place RoPE positional phase rotation of FP32 cached Key tensors by
/// `delta_pos = new_pos - old_pos`.
/// Layout: contiguous `[seq_len, num_heads, head_dim]`.
/// `layout`: KVOPT_ROPE_SPLIT_HALF (0) or KVOPT_ROPE_INTERLEAVED (1).
int32_t kvopt_rope_shift_f32(float* keys,
                             size_t seq_len,
                             size_t num_heads,
                             size_t head_dim,
                             int32_t delta_pos,
                             float rope_theta,
                             uint32_t layout);

/// In-place RoPE positional phase rotation of IEEE-754 FP16 cached Key tensors
/// (passed as `uint16_t*`) by `delta_pos = new_pos - old_pos`.
int32_t kvopt_rope_shift_f16(uint16_t* keys,
                             size_t seq_len,
                             size_t num_heads,
                             size_t head_dim,
                             int32_t delta_pos,
                             float rope_theta,
                             uint32_t layout);

/// Fast NEON L2 norm, cosine similarity, relative L2 error, and max/mean abs drift
/// between two FP32 KV buffers `a` and `b` of length `count`.
int32_t kvopt_kv_drift_metrics_f32(const float* a,
                                   const float* b,
                                   size_t count,
                                   KvoptDriftMetrics* out_metrics);

/// Fast NEON single-query scaled dot-product attention over a KV cache sequence.
/// - `query`: `[head_dim]`
/// - `keys`: `[seq_len, head_dim]`
/// - `values`: `[seq_len, head_dim]`
/// - `scale`: if <= 0.0f, defaults to `1.0f / sqrt(head_dim)`
/// - `out_output`: `[head_dim]`
/// - `out_weights_opt`: optional `[seq_len]` softmax weights (may be NULL)
int32_t kvopt_attention_output_f32(const float* query,
                                   const float* keys,
                                   const float* values,
                                   size_t seq_len,
                                   size_t head_dim,
                                   float scale,
                                   float* out_output,
                                   float* out_weights_opt);

/// Compute KL divergence D_KL(p || q) between two softmax distributions of length `count`.
float kvopt_kl_divergence_f32(const float* p, const float* q, size_t count);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // KVOPT_FFI_H
