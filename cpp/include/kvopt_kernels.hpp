#pragma once

#include <cstddef>
#include <cstdint>

namespace kvopt {

/// RoPE pair pairing convention inside each head vector of length `head_dim`.
enum class RopeLayout : uint32_t {
    /// Split-half / GPT-NeoX / Llama style: pairs are (x[i], x[i + head_dim/2]).
    SPLIT_HALF = 0,
    /// Interleaved / GPT-J style: pairs are (x[2*i], x[2*i + 1]).
    INTERLEAVED = 1,
};

/// Drift / fidelity statistics comparing two FP32 KV tensors `a` (reference) and `b` (repaired/quantized).
struct DriftMetrics {
    float l2_norm_a = 0.0f;
    float l2_norm_b = 0.0f;
    float l2_diff = 0.0f;
    float relative_l2_error = 0.0f;
    float cosine_similarity = 1.0f;
    float max_abs_diff = 0.0f;
    float mean_abs_diff = 0.0f;
};

/// Returns true if compiled with ARM64 NEON SIMD acceleration.
bool has_neon_simd() noexcept;

/// In-place RoPE positional phase rotation of FP32 cached Key tensors by
/// `delta_pos = new_pos - old_pos`.
///
/// Tensor layout: contiguous `[seq_len, num_heads, head_dim]`.
/// Returns 0 on success, -1 on invalid arguments.
int32_t rope_shift_f32(float* keys,
                       size_t seq_len,
                       size_t num_heads,
                       size_t head_dim,
                       int32_t delta_pos,
                       float rope_theta,
                       RopeLayout layout = RopeLayout::SPLIT_HALF) noexcept;

/// Scalar reference implementation of `rope_shift_f32` (for parity testing & fallback).
int32_t rope_shift_f32_scalar(float* keys,
                              size_t seq_len,
                              size_t num_heads,
                              size_t head_dim,
                              int32_t delta_pos,
                              float rope_theta,
                              RopeLayout layout = RopeLayout::SPLIT_HALF) noexcept;

/// In-place RoPE positional phase rotation of IEEE-754 binary16 (FP16) cached Key tensors
/// by `delta_pos = new_pos - old_pos`.
///
/// Computations are promoted to FP32 internally and converted back to FP16 to preserve
/// phase precision across large shifts.
/// Tensor layout: contiguous `[seq_len, num_heads, head_dim]` stored as `uint16_t`.
/// Returns 0 on success, -1 on invalid arguments.
int32_t rope_shift_f16(uint16_t* keys,
                       size_t seq_len,
                       size_t num_heads,
                       size_t head_dim,
                       int32_t delta_pos,
                       float rope_theta,
                       RopeLayout layout = RopeLayout::SPLIT_HALF) noexcept;

/// Scalar reference implementation of `rope_shift_f16` (for parity testing & fallback).
int32_t rope_shift_f16_scalar(uint16_t* keys,
                              size_t seq_len,
                              size_t num_heads,
                              size_t head_dim,
                              int32_t delta_pos,
                              float rope_theta,
                              RopeLayout layout = RopeLayout::SPLIT_HALF) noexcept;

/// Fast NEON L2 norm, cosine similarity, relative L2 error, and max/mean abs drift
/// between two FP32 buffers `a` and `b` of length `count`.
/// Returns 0 on success, -1 on invalid arguments.
int32_t kv_drift_metrics_f32(const float* a,
                             const float* b,
                             size_t count,
                             DriftMetrics* out_metrics) noexcept;

/// Scalar reference implementation of `kv_drift_metrics_f32`.
int32_t kv_drift_metrics_f32_scalar(const float* a,
                                    const float* b,
                                    size_t count,
                                    DriftMetrics* out_metrics) noexcept;

/// Fast NEON single-query scaled dot-product attention over a KV cache sequence:
///   scores[t] = dot(query, keys[t]) * scale
///   weights   = softmax(scores)
///   output[d] = sum_t weights[t] * values[t, d]
///
/// - `query`:  `[head_dim]`
/// - `keys`:   `[seq_len, head_dim]`
/// - `values`: `[seq_len, head_dim]`
/// - `scale`:  if `<= 0.0f`, defaults to `1.0f / sqrt(head_dim)`
/// - `out_output`: `[head_dim]`
/// - `out_weights_opt`: optional `[seq_len]` softmax weights output (may be nullptr)
/// Returns 0 on success, -1 on invalid arguments.
int32_t attention_output_f32(const float* query,
                             const float* keys,
                             const float* values,
                             size_t seq_len,
                             size_t head_dim,
                             float scale,
                             float* out_output,
                             float* out_weights_opt = nullptr) noexcept;

/// Scalar reference implementation of `attention_output_f32`.
int32_t attention_output_f32_scalar(const float* query,
                                    const float* keys,
                                    const float* values,
                                    size_t seq_len,
                                    size_t head_dim,
                                    float scale,
                                    float* out_output,
                                    float* out_weights_opt = nullptr) noexcept;

/// Compute KL divergence D_KL(p || q) = sum_i p[i] * log((p[i] + eps) / (q[i] + eps))
/// for two non-negative probability distributions of length `count`.
float kl_divergence_f32(const float* p, const float* q, size_t count) noexcept;

/// Portable IEEE-754 binary16 <-> binary32 conversion helpers.
float f16_to_f32_scalar(uint16_t bits) noexcept;
uint16_t f32_to_f16_scalar(float val) noexcept;

}  // namespace kvopt
