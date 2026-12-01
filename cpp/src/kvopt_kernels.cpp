#include "kvopt_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define KVOPT_HAS_NEON 1
#else
#define KVOPT_HAS_NEON 0
#endif

namespace kvopt {

bool has_neon_simd() noexcept {
#if KVOPT_HAS_NEON
    return true;
#else
    return false;
#endif
}

// ============================================================================
// Portable IEEE-754 binary16 <-> binary32 conversion (round-to-nearest-even)
// ============================================================================

float f16_to_f32_scalar(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;

    uint32_t f_bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            f_bits = sign;
        } else {
            // Subnormal half -> normalized float
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            const uint32_t f_exp = static_cast<uint32_t>(e + 127) << 23;
            const uint32_t f_mant = m << 13;
            f_bits = sign | f_exp | f_mant;
        }
    } else if (exp == 31) {
        // Inf or NaN
        f_bits = sign | 0x7F800000u | (mant << 13);
        if (mant != 0) {
            f_bits |= 0x00400000u;  // quiet NaN
        }
    } else {
        const uint32_t f_exp = (exp + (127u - 15u)) << 23;
        const uint32_t f_mant = mant << 13;
        f_bits = sign | f_exp | f_mant;
    }

    float out = 0.0f;
    std::memcpy(&out, &f_bits, sizeof(out));
    return out;
}

uint16_t f32_to_f16_scalar(float val) noexcept {
    uint32_t f_bits = 0;
    std::memcpy(&f_bits, &val, sizeof(f_bits));

    const uint32_t sign = (f_bits >> 16) & 0x8000u;
    const uint32_t exp = (f_bits >> 23) & 0xFFu;
    const uint32_t mant = f_bits & 0x007FFFFFu;

    if (exp == 255) {
        // Inf or NaN
        if (mant == 0) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        uint16_t nan_mant = static_cast<uint16_t>(mant >> 13);
        if (nan_mant == 0) {
            nan_mant = 1;
        }
        return static_cast<uint16_t>(sign | 0x7E00u | nan_mant);
    }

    const int32_t unbiased = static_cast<int32_t>(exp) - 127;
    if (unbiased > 15) {
        // Overflow to Inf
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (unbiased < -24) {
        // Underflow to signed zero
        return static_cast<uint16_t>(sign);
    }

    if (unbiased < -14) {
        // Subnormal half
        const uint32_t full_mant = mant | 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(-14 - unbiased) + 13u;
        uint32_t sub = full_mant >> shift;
        const uint32_t rem_mask = (1u << shift) - 1u;
        const uint32_t rem = full_mant & rem_mask;
        const uint32_t half_bit = 1u << (shift - 1u);
        if (rem > half_bit || (rem == half_bit && (sub & 1u) != 0u)) {
            ++sub;
        }
        return static_cast<uint16_t>(sign | sub);
    }

    // Normal half with round-to-nearest-even
    uint32_t h_exp = static_cast<uint32_t>(unbiased + 15);
    uint32_t h_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u) != 0u)) {
        ++h_mant;
        if (h_mant == 0x0400u) {
            h_mant = 0;
            ++h_exp;
            if (h_exp >= 31u) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
    }
    return static_cast<uint16_t>(sign | (h_exp << 10) | h_mant);
}

// ============================================================================
// Helper: precompute RoPE cos/sin tables for a uniform positional shift delta
// ============================================================================

namespace {

constexpr size_t kStackTrigCap = 512;

void build_rope_trig_tables(size_t head_dim,
                            int32_t delta_pos,
                            float rope_theta,
                            float* cos_out,
                            float* sin_out) noexcept {
    const size_t half = head_dim / 2;
    const double theta = static_cast<double>(rope_theta);
    const double inv_dim = -2.0 / static_cast<double>(head_dim);
    const double delta = static_cast<double>(delta_pos);
    for (size_t i = 0; i < half; ++i) {
        const double inv_freq = std::pow(theta, static_cast<double>(i) * inv_dim);
        const double angle = delta * inv_freq;
        cos_out[i] = static_cast<float>(std::cos(angle));
        sin_out[i] = static_cast<float>(std::sin(angle));
    }
}

bool validate_rope_args(const void* keys,
                        size_t seq_len,
                        size_t num_heads,
                        size_t head_dim,
                        float rope_theta) noexcept {
    if (head_dim == 0 || (head_dim & 1u) != 0u) {
        return false;
    }
    if (!(rope_theta > 0.0f) || !std::isfinite(rope_theta)) {
        return false;
    }
    if (seq_len > 0 && num_heads > 0 && keys == nullptr) {
        return false;
    }
    return true;
}

}  // namespace

// ============================================================================
// Kernel 1a: RoPE positional shift (FP32)
// ============================================================================

int32_t rope_shift_f32_scalar(float* keys,
                              size_t seq_len,
                              size_t num_heads,
                              size_t head_dim,
                              int32_t delta_pos,
                              float rope_theta,
                              RopeLayout layout) noexcept {
    if (!validate_rope_args(keys, seq_len, num_heads, head_dim, rope_theta)) {
        return -1;
    }
    const size_t total_vecs = seq_len * num_heads;
    if (total_vecs == 0 || delta_pos == 0) {
        return 0;
    }

    const size_t half = head_dim / 2;
    float cos_stack[kStackTrigCap];
    float sin_stack[kStackTrigCap];
    std::vector<float> cos_heap;
    std::vector<float> sin_heap;
    float* cos_t = cos_stack;
    float* sin_t = sin_stack;
    if (half > kStackTrigCap) {
        cos_heap.resize(half);
        sin_heap.resize(half);
        cos_t = cos_heap.data();
        sin_t = sin_heap.data();
    }
    build_rope_trig_tables(head_dim, delta_pos, rope_theta, cos_t, sin_t);

    if (layout == RopeLayout::SPLIT_HALF) {
        for (size_t v = 0; v < total_vecs; ++v) {
            float* vec = keys + v * head_dim;
            float* vec_hi = vec + half;
            for (size_t i = 0; i < half; ++i) {
                const float x0 = vec[i];
                const float x1 = vec_hi[i];
                const float c = cos_t[i];
                const float s = sin_t[i];
                vec[i] = x0 * c - x1 * s;
                vec_hi[i] = x0 * s + x1 * c;
            }
        }
    } else {
        for (size_t v = 0; v < total_vecs; ++v) {
            float* vec = keys + v * head_dim;
            for (size_t i = 0; i < half; ++i) {
                const float x0 = vec[2 * i];
                const float x1 = vec[2 * i + 1];
                const float c = cos_t[i];
                const float s = sin_t[i];
                vec[2 * i] = x0 * c - x1 * s;
                vec[2 * i + 1] = x0 * s + x1 * c;
            }
        }
    }
    return 0;
}

int32_t rope_shift_f32(float* keys,
                       size_t seq_len,
                       size_t num_heads,
                       size_t head_dim,
                       int32_t delta_pos,
                       float rope_theta,
                       RopeLayout layout) noexcept {
#if KVOPT_HAS_NEON
    if (!validate_rope_args(keys, seq_len, num_heads, head_dim, rope_theta)) {
        return -1;
    }
    const size_t total_vecs = seq_len * num_heads;
    if (total_vecs == 0 || delta_pos == 0) {
        return 0;
    }

    const size_t half = head_dim / 2;
    float cos_stack[kStackTrigCap];
    float sin_stack[kStackTrigCap];
    std::vector<float> cos_heap;
    std::vector<float> sin_heap;
    float* cos_t = cos_stack;
    float* sin_t = sin_stack;
    if (half > kStackTrigCap) {
        cos_heap.resize(half);
        sin_heap.resize(half);
        cos_t = cos_heap.data();
        sin_t = sin_heap.data();
    }
    build_rope_trig_tables(head_dim, delta_pos, rope_theta, cos_t, sin_t);

    if (layout == RopeLayout::SPLIT_HALF) {
        for (size_t v = 0; v < total_vecs; ++v) {
            float* vec0 = keys + v * head_dim;
            float* vec1 = vec0 + half;
            size_t i = 0;
            for (; i + 8 <= half; i += 8) {
                const float32x4_t x0_a = vld1q_f32(vec0 + i);
                const float32x4_t x1_a = vld1q_f32(vec1 + i);
                const float32x4_t c_a = vld1q_f32(cos_t + i);
                const float32x4_t s_a = vld1q_f32(sin_t + i);

                const float32x4_t x0_b = vld1q_f32(vec0 + i + 4);
                const float32x4_t x1_b = vld1q_f32(vec1 + i + 4);
                const float32x4_t c_b = vld1q_f32(cos_t + i + 4);
                const float32x4_t s_b = vld1q_f32(sin_t + i + 4);

                const float32x4_t o0_a = vfmsq_f32(vmulq_f32(x0_a, c_a), x1_a, s_a);
                const float32x4_t o1_a = vfmaq_f32(vmulq_f32(x0_a, s_a), x1_a, c_a);
                const float32x4_t o0_b = vfmsq_f32(vmulq_f32(x0_b, c_b), x1_b, s_b);
                const float32x4_t o1_b = vfmaq_f32(vmulq_f32(x0_b, s_b), x1_b, c_b);

                vst1q_f32(vec0 + i, o0_a);
                vst1q_f32(vec1 + i, o1_a);
                vst1q_f32(vec0 + i + 4, o0_b);
                vst1q_f32(vec1 + i + 4, o1_b);
            }
            for (; i + 4 <= half; i += 4) {
                const float32x4_t x0 = vld1q_f32(vec0 + i);
                const float32x4_t x1 = vld1q_f32(vec1 + i);
                const float32x4_t c = vld1q_f32(cos_t + i);
                const float32x4_t s = vld1q_f32(sin_t + i);
                vst1q_f32(vec0 + i, vfmsq_f32(vmulq_f32(x0, c), x1, s));
                vst1q_f32(vec1 + i, vfmaq_f32(vmulq_f32(x0, s), x1, c));
            }
            for (; i < half; ++i) {
                const float x0 = vec0[i];
                const float x1 = vec1[i];
                const float c = cos_t[i];
                const float s = sin_t[i];
                vec0[i] = x0 * c - x1 * s;
                vec1[i] = x0 * s + x1 * c;
            }
        }
    } else {
        for (size_t v = 0; v < total_vecs; ++v) {
            float* vec = keys + v * head_dim;
            size_t i = 0;
            for (; i + 4 <= half; i += 4) {
                const float32x4x2_t pair = vld2q_f32(vec + 2 * i);
                const float32x4_t c = vld1q_f32(cos_t + i);
                const float32x4_t s = vld1q_f32(sin_t + i);
                float32x4x2_t out;
                out.val[0] = vfmsq_f32(vmulq_f32(pair.val[0], c), pair.val[1], s);
                out.val[1] = vfmaq_f32(vmulq_f32(pair.val[0], s), pair.val[1], c);
                vst2q_f32(vec + 2 * i, out);
            }
            for (; i < half; ++i) {
                const float x0 = vec[2 * i];
                const float x1 = vec[2 * i + 1];
                const float c = cos_t[i];
                const float s = sin_t[i];
                vec[2 * i] = x0 * c - x1 * s;
                vec[2 * i + 1] = x0 * s + x1 * c;
            }
        }
    }
    return 0;
#else
    return rope_shift_f32_scalar(keys, seq_len, num_heads, head_dim, delta_pos, rope_theta, layout);
#endif
}

// ============================================================================
// Kernel 1b: RoPE positional shift (FP16)
// ============================================================================

int32_t rope_shift_f16_scalar(uint16_t* keys,
                              size_t seq_len,
                              size_t num_heads,
                              size_t head_dim,
                              int32_t delta_pos,
                              float rope_theta,
                              RopeLayout layout) noexcept {
    if (!validate_rope_args(keys, seq_len, num_heads, head_dim, rope_theta)) {
        return -1;
    }
    const size_t total_vecs = seq_len * num_heads;
    if (total_vecs == 0 || delta_pos == 0) {
        return 0;
    }

    const size_t half = head_dim / 2;
    float cos_stack[kStackTrigCap];
    float sin_stack[kStackTrigCap];
    std::vector<float> cos_heap;
    std::vector<float> sin_heap;
    float* cos_t = cos_stack;
    float* sin_t = sin_stack;
    if (half > kStackTrigCap) {
        cos_heap.resize(half);
        sin_heap.resize(half);
        cos_t = cos_heap.data();
        sin_t = sin_heap.data();
    }
    build_rope_trig_tables(head_dim, delta_pos, rope_theta, cos_t, sin_t);

    if (layout == RopeLayout::SPLIT_HALF) {
        for (size_t v = 0; v < total_vecs; ++v) {
            uint16_t* vec0 = keys + v * head_dim;
            uint16_t* vec1 = vec0 + half;
            for (size_t i = 0; i < half; ++i) {
                const float x0 = f16_to_f32_scalar(vec0[i]);
                const float x1 = f16_to_f32_scalar(vec1[i]);
                const float c = cos_t[i];
                const float s = sin_t[i];
                vec0[i] = f32_to_f16_scalar(x0 * c - x1 * s);
                vec1[i] = f32_to_f16_scalar(x0 * s + x1 * c);
            }
        }
    } else {
        for (size_t v = 0; v < total_vecs; ++v) {
            uint16_t* vec = keys + v * head_dim;
            for (size_t i = 0; i < half; ++i) {
                const float x0 = f16_to_f32_scalar(vec[2 * i]);
                const float x1 = f16_to_f32_scalar(vec[2 * i + 1]);
                const float c = cos_t[i];
                const float s = sin_t[i];
                vec[2 * i] = f32_to_f16_scalar(x0 * c - x1 * s);
                vec[2 * i + 1] = f32_to_f16_scalar(x0 * s + x1 * c);
            }
        }
    }
    return 0;
}

int32_t rope_shift_f16(uint16_t* keys,
                       size_t seq_len,
                       size_t num_heads,
                       size_t head_dim,
                       int32_t delta_pos,
                       float rope_theta,
                       RopeLayout layout) noexcept {
#if KVOPT_HAS_NEON
    if (!validate_rope_args(keys, seq_len, num_heads, head_dim, rope_theta)) {
        return -1;
    }
    const size_t total_vecs = seq_len * num_heads;
    if (total_vecs == 0 || delta_pos == 0) {
        return 0;
    }

    const size_t half = head_dim / 2;
    float cos_stack[kStackTrigCap];
    float sin_stack[kStackTrigCap];
    std::vector<float> cos_heap;
    std::vector<float> sin_heap;
    float* cos_t = cos_stack;
    float* sin_t = sin_stack;
    if (half > kStackTrigCap) {
        cos_heap.resize(half);
        sin_heap.resize(half);
        cos_t = cos_heap.data();
        sin_t = sin_heap.data();
    }
    build_rope_trig_tables(head_dim, delta_pos, rope_theta, cos_t, sin_t);

    if (layout == RopeLayout::SPLIT_HALF) {
        for (size_t v = 0; v < total_vecs; ++v) {
            uint16_t* vec0 = keys + v * head_dim;
            uint16_t* vec1 = vec0 + half;
            size_t i = 0;
            for (; i + 8 <= half; i += 8) {
                const float16x8_t h0 = vreinterpretq_f16_u16(vld1q_u16(vec0 + i));
                const float16x8_t h1 = vreinterpretq_f16_u16(vld1q_u16(vec1 + i));

                const float32x4_t x0_lo = vcvt_f32_f16(vget_low_f16(h0));
                const float32x4_t x1_lo = vcvt_f32_f16(vget_low_f16(h1));
                const float32x4_t x0_hi = vcvt_high_f32_f16(h0);
                const float32x4_t x1_hi = vcvt_high_f32_f16(h1);

                const float32x4_t c_lo = vld1q_f32(cos_t + i);
                const float32x4_t s_lo = vld1q_f32(sin_t + i);
                const float32x4_t c_hi = vld1q_f32(cos_t + i + 4);
                const float32x4_t s_hi = vld1q_f32(sin_t + i + 4);

                const float32x4_t o0_lo = vfmsq_f32(vmulq_f32(x0_lo, c_lo), x1_lo, s_lo);
                const float32x4_t o1_lo = vfmaq_f32(vmulq_f32(x0_lo, s_lo), x1_lo, c_lo);
                const float32x4_t o0_hi = vfmsq_f32(vmulq_f32(x0_hi, c_hi), x1_hi, s_hi);
                const float32x4_t o1_hi = vfmaq_f32(vmulq_f32(x0_hi, s_hi), x1_hi, c_hi);

                const float16x8_t out0 = vcombine_f16(vcvt_f16_f32(o0_lo), vcvt_f16_f32(o0_hi));
                const float16x8_t out1 = vcombine_f16(vcvt_f16_f32(o1_lo), vcvt_f16_f32(o1_hi));

                vst1q_u16(vec0 + i, vreinterpretq_u16_f16(out0));
                vst1q_u16(vec1 + i, vreinterpretq_u16_f16(out1));
            }
            for (; i + 4 <= half; i += 4) {
                const float32x4_t x0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(vec0 + i)));
                const float32x4_t x1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(vec1 + i)));
                const float32x4_t c = vld1q_f32(cos_t + i);
                const float32x4_t s = vld1q_f32(sin_t + i);
                const float32x4_t o0 = vfmsq_f32(vmulq_f32(x0, c), x1, s);
                const float32x4_t o1 = vfmaq_f32(vmulq_f32(x0, s), x1, c);
                vst1_u16(vec0 + i, vreinterpret_u16_f16(vcvt_f16_f32(o0)));
                vst1_u16(vec1 + i, vreinterpret_u16_f16(vcvt_f16_f32(o1)));
            }
            for (; i < half; ++i) {
                const float x0 = f16_to_f32_scalar(vec0[i]);
                const float x1 = f16_to_f32_scalar(vec1[i]);
                const float c = cos_t[i];
                const float s = sin_t[i];
                vec0[i] = f32_to_f16_scalar(x0 * c - x1 * s);
                vec1[i] = f32_to_f16_scalar(x0 * s + x1 * c);
            }
        }
    } else {
        for (size_t v = 0; v < total_vecs; ++v) {
            uint16_t* vec = keys + v * head_dim;
            size_t i = 0;
            for (; i + 4 <= half; i += 4) {
                const uint16x4x2_t pair = vld2_u16(vec + 2 * i);
                const float32x4_t x0 = vcvt_f32_f16(vreinterpret_f16_u16(pair.val[0]));
                const float32x4_t x1 = vcvt_f32_f16(vreinterpret_f16_u16(pair.val[1]));
                const float32x4_t c = vld1q_f32(cos_t + i);
                const float32x4_t s = vld1q_f32(sin_t + i);
                const float32x4_t o0 = vfmsq_f32(vmulq_f32(x0, c), x1, s);
                const float32x4_t o1 = vfmaq_f32(vmulq_f32(x0, s), x1, c);
                uint16x4x2_t out;
                out.val[0] = vreinterpret_u16_f16(vcvt_f16_f32(o0));
                out.val[1] = vreinterpret_u16_f16(vcvt_f16_f32(o1));
                vst2_u16(vec + 2 * i, out);
            }
            for (; i < half; ++i) {
                const float x0 = f16_to_f32_scalar(vec[2 * i]);
                const float x1 = f16_to_f32_scalar(vec[2 * i + 1]);
                const float c = cos_t[i];
                const float s = sin_t[i];
                vec[2 * i] = f32_to_f16_scalar(x0 * c - x1 * s);
                vec[2 * i + 1] = f32_to_f16_scalar(x0 * s + x1 * c);
            }
        }
    }
    return 0;
#else
    return rope_shift_f16_scalar(keys, seq_len, num_heads, head_dim, delta_pos, rope_theta, layout);
#endif
}

// ============================================================================
// Kernel 2: Fast KV Drift Metrics (FP32)
// ============================================================================

namespace {

void finalize_drift_metrics(double sum_a2,
                            double sum_b2,
                            double sum_ab,
                            double sum_diff2,
                            double sum_abs,
                            float max_abs,
                            size_t count,
                            DriftMetrics* out) noexcept {
    const double norm_a = std::sqrt(sum_a2);
    const double norm_b = std::sqrt(sum_b2);
    const double l2_diff = std::sqrt(sum_diff2);

    out->l2_norm_a = static_cast<float>(norm_a);
    out->l2_norm_b = static_cast<float>(norm_b);
    out->l2_diff = static_cast<float>(l2_diff);
    out->max_abs_diff = max_abs;
    out->mean_abs_diff = count > 0 ? static_cast<float>(sum_abs / static_cast<double>(count)) : 0.0f;

    if (norm_a > 1e-12) {
        out->relative_l2_error = static_cast<float>(l2_diff / norm_a);
    } else {
        out->relative_l2_error = (l2_diff > 1e-12) ? static_cast<float>(l2_diff) : 0.0f;
    }

    const double denom = norm_a * norm_b;
    if (denom > 1e-24) {
        double cos_sim = sum_ab / denom;
        if (cos_sim > 1.0) cos_sim = 1.0;
        if (cos_sim < -1.0) cos_sim = -1.0;
        out->cosine_similarity = static_cast<float>(cos_sim);
    } else {
        out->cosine_similarity = (norm_a <= 1e-12 && norm_b <= 1e-12) ? 1.0f : 0.0f;
    }
}

}  // namespace

int32_t kv_drift_metrics_f32_scalar(const float* a,
                                    const float* b,
                                    size_t count,
                                    DriftMetrics* out_metrics) noexcept {
    if (out_metrics == nullptr || (count > 0 && (a == nullptr || b == nullptr))) {
        return -1;
    }
    if (count == 0) {
        *out_metrics = DriftMetrics{};
        return 0;
    }

    double sum_a2 = 0.0;
    double sum_b2 = 0.0;
    double sum_ab = 0.0;
    double sum_diff2 = 0.0;
    double sum_abs = 0.0;
    float max_abs = 0.0f;

    for (size_t i = 0; i < count; ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        const double d = va - vb;
        const float ad = std::fabs(a[i] - b[i]);
        sum_a2 += va * va;
        sum_b2 += vb * vb;
        sum_ab += va * vb;
        sum_diff2 += d * d;
        sum_abs += static_cast<double>(ad);
        if (ad > max_abs) {
            max_abs = ad;
        }
    }

    finalize_drift_metrics(sum_a2, sum_b2, sum_ab, sum_diff2, sum_abs, max_abs, count, out_metrics);
    return 0;
}

int32_t kv_drift_metrics_f32(const float* a,
                             const float* b,
                             size_t count,
                             DriftMetrics* out_metrics) noexcept {
#if KVOPT_HAS_NEON
    if (out_metrics == nullptr || (count > 0 && (a == nullptr || b == nullptr))) {
        return -1;
    }
    if (count == 0) {
        *out_metrics = DriftMetrics{};
        return 0;
    }

    double total_a2 = 0.0;
    double total_b2 = 0.0;
    double total_ab = 0.0;
    double total_diff2 = 0.0;
    double total_abs = 0.0;
    float max_abs = 0.0f;

    // Reduce NEON f32 accumulators into double every 4096 floats to prevent precision loss.
    constexpr size_t kChunk = 4096;
    size_t i = 0;
    while (i < count) {
        const size_t chunk_end = std::min(i + kChunk, count);

        float32x4_t sa2_0 = vdupq_n_f32(0.0f);
        float32x4_t sa2_1 = vdupq_n_f32(0.0f);
        float32x4_t sb2_0 = vdupq_n_f32(0.0f);
        float32x4_t sb2_1 = vdupq_n_f32(0.0f);
        float32x4_t sab_0 = vdupq_n_f32(0.0f);
        float32x4_t sab_1 = vdupq_n_f32(0.0f);
        float32x4_t sd2_0 = vdupq_n_f32(0.0f);
        float32x4_t sd2_1 = vdupq_n_f32(0.0f);
        float32x4_t sabs_0 = vdupq_n_f32(0.0f);
        float32x4_t sabs_1 = vdupq_n_f32(0.0f);
        float32x4_t vmax_0 = vdupq_n_f32(0.0f);
        float32x4_t vmax_1 = vdupq_n_f32(0.0f);

        for (; i + 8 <= chunk_end; i += 8) {
            const float32x4_t va0 = vld1q_f32(a + i);
            const float32x4_t vb0 = vld1q_f32(b + i);
            const float32x4_t va1 = vld1q_f32(a + i + 4);
            const float32x4_t vb1 = vld1q_f32(b + i + 4);

            const float32x4_t vd0 = vsubq_f32(va0, vb0);
            const float32x4_t vd1 = vsubq_f32(va1, vb1);
            const float32x4_t vad0 = vabsq_f32(vd0);
            const float32x4_t vad1 = vabsq_f32(vd1);

            sa2_0 = vfmaq_f32(sa2_0, va0, va0);
            sa2_1 = vfmaq_f32(sa2_1, va1, va1);
            sb2_0 = vfmaq_f32(sb2_0, vb0, vb0);
            sb2_1 = vfmaq_f32(sb2_1, vb1, vb1);
            sab_0 = vfmaq_f32(sab_0, va0, vb0);
            sab_1 = vfmaq_f32(sab_1, va1, vb1);
            sd2_0 = vfmaq_f32(sd2_0, vd0, vd0);
            sd2_1 = vfmaq_f32(sd2_1, vd1, vd1);
            sabs_0 = vaddq_f32(sabs_0, vad0);
            sabs_1 = vaddq_f32(sabs_1, vad1);
            vmax_0 = vmaxq_f32(vmax_0, vad0);
            vmax_1 = vmaxq_f32(vmax_1, vad1);
        }

        for (; i + 4 <= chunk_end; i += 4) {
            const float32x4_t va = vld1q_f32(a + i);
            const float32x4_t vb = vld1q_f32(b + i);
            const float32x4_t vd = vsubq_f32(va, vb);
            const float32x4_t vad = vabsq_f32(vd);

            sa2_0 = vfmaq_f32(sa2_0, va, va);
            sb2_0 = vfmaq_f32(sb2_0, vb, vb);
            sab_0 = vfmaq_f32(sab_0, va, vb);
            sd2_0 = vfmaq_f32(sd2_0, vd, vd);
            sabs_0 = vaddq_f32(sabs_0, vad);
            vmax_0 = vmaxq_f32(vmax_0, vad);
        }

        total_a2 += static_cast<double>(vaddvq_f32(vaddq_f32(sa2_0, sa2_1)));
        total_b2 += static_cast<double>(vaddvq_f32(vaddq_f32(sb2_0, sb2_1)));
        total_ab += static_cast<double>(vaddvq_f32(vaddq_f32(sab_0, sab_1)));
        total_diff2 += static_cast<double>(vaddvq_f32(vaddq_f32(sd2_0, sd2_1)));
        total_abs += static_cast<double>(vaddvq_f32(vaddq_f32(sabs_0, sabs_1)));
        const float chunk_max = vmaxvq_f32(vmaxq_f32(vmax_0, vmax_1));
        if (chunk_max > max_abs) {
            max_abs = chunk_max;
        }

        for (; i < chunk_end; ++i) {
            const double va = static_cast<double>(a[i]);
            const double vb = static_cast<double>(b[i]);
            const double d = va - vb;
            const float ad = std::fabs(a[i] - b[i]);
            total_a2 += va * va;
            total_b2 += vb * vb;
            total_ab += va * vb;
            total_diff2 += d * d;
            total_abs += static_cast<double>(ad);
            if (ad > max_abs) {
                max_abs = ad;
            }
        }
    }

    finalize_drift_metrics(
        total_a2, total_b2, total_ab, total_diff2, total_abs, max_abs, count, out_metrics);
    return 0;
#else
    return kv_drift_metrics_f32_scalar(a, b, count, out_metrics);
#endif
}

// ============================================================================
// Kernel 3: Single-Query Scaled Dot-Product Attention (FP32)
// ============================================================================

namespace {

constexpr size_t kStackSeqCap = 4096;

#if KVOPT_HAS_NEON
inline float dot_f32_neon(const float* a, const float* b, size_t n) noexcept {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);

    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        acc2 = vfmaq_f32(acc2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        acc3 = vfmaq_f32(acc3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    for (; i + 4 <= n; i += 4) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    }

    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

inline void axpy_f32_neon(float* dst, const float* src, float alpha, size_t n) noexcept {
    const float32x4_t va = vdupq_n_f32(alpha);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vld1q_f32(src + i), va));
        vst1q_f32(dst + i + 4, vfmaq_f32(vld1q_f32(dst + i + 4), vld1q_f32(src + i + 4), va));
        vst1q_f32(dst + i + 8, vfmaq_f32(vld1q_f32(dst + i + 8), vld1q_f32(src + i + 8), va));
        vst1q_f32(dst + i + 12, vfmaq_f32(vld1q_f32(dst + i + 12), vld1q_f32(src + i + 12), va));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vld1q_f32(src + i), va));
    }
    for (; i < n; ++i) {
        dst[i] += alpha * src[i];
    }
}
#endif

}  // namespace

int32_t attention_output_f32_scalar(const float* query,
                                    const float* keys,
                                    const float* values,
                                    size_t seq_len,
                                    size_t head_dim,
                                    float scale,
                                    float* out_output,
                                    float* out_weights_opt) noexcept {
    if (head_dim == 0 || out_output == nullptr) {
        return -1;
    }
    if (seq_len == 0) {
        std::memset(out_output, 0, head_dim * sizeof(float));
        return 0;
    }
    if (query == nullptr || keys == nullptr || values == nullptr) {
        return -1;
    }

    const float eff_scale =
        (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));

    float scores_stack[kStackSeqCap];
    std::vector<float> scores_heap;
    float* scores = scores_stack;
    if (seq_len > kStackSeqCap) {
        scores_heap.resize(seq_len);
        scores = scores_heap.data();
    }

    float max_score = -std::numeric_limits<float>::infinity();
    for (size_t t = 0; t < seq_len; ++t) {
        const float* k_row = keys + t * head_dim;
        double dot = 0.0;
        for (size_t d = 0; d < head_dim; ++d) {
            dot += static_cast<double>(query[d]) * static_cast<double>(k_row[d]);
        }
        const float s = static_cast<float>(dot) * eff_scale;
        scores[t] = s;
        if (s > max_score) {
            max_score = s;
        }
    }

    double sum_w = 0.0;
    for (size_t t = 0; t < seq_len; ++t) {
        const float w = std::exp(scores[t] - max_score);
        scores[t] = w;
        sum_w += static_cast<double>(w);
    }

    const float inv_sum = (sum_w > 0.0) ? static_cast<float>(1.0 / sum_w) : 0.0f;
    for (size_t t = 0; t < seq_len; ++t) {
        scores[t] *= inv_sum;
    }
    if (out_weights_opt != nullptr) {
        std::memcpy(out_weights_opt, scores, seq_len * sizeof(float));
    }

    std::memset(out_output, 0, head_dim * sizeof(float));
    for (size_t t = 0; t < seq_len; ++t) {
        const float w = scores[t];
        const float* v_row = values + t * head_dim;
        for (size_t d = 0; d < head_dim; ++d) {
            out_output[d] += w * v_row[d];
        }
    }
    return 0;
}

int32_t attention_output_f32(const float* query,
                             const float* keys,
                             const float* values,
                             size_t seq_len,
                             size_t head_dim,
                             float scale,
                             float* out_output,
                             float* out_weights_opt) noexcept {
#if KVOPT_HAS_NEON
    if (head_dim == 0 || out_output == nullptr) {
        return -1;
    }
    if (seq_len == 0) {
        std::memset(out_output, 0, head_dim * sizeof(float));
        return 0;
    }
    if (query == nullptr || keys == nullptr || values == nullptr) {
        return -1;
    }

    const float eff_scale =
        (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));

    float scores_stack[kStackSeqCap];
    std::vector<float> scores_heap;
    float* scores = scores_stack;
    if (seq_len > kStackSeqCap) {
        scores_heap.resize(seq_len);
        scores = scores_heap.data();
    }

    float max_score = -std::numeric_limits<float>::infinity();
    for (size_t t = 0; t < seq_len; ++t) {
        const float s = dot_f32_neon(query, keys + t * head_dim, head_dim) * eff_scale;
        scores[t] = s;
        if (s > max_score) {
            max_score = s;
        }
    }

    double sum_w = 0.0;
    for (size_t t = 0; t < seq_len; ++t) {
        const float w = std::exp(scores[t] - max_score);
        scores[t] = w;
        sum_w += static_cast<double>(w);
    }

    const float inv_sum = (sum_w > 0.0) ? static_cast<float>(1.0 / sum_w) : 0.0f;
    {
        const float32x4_t vinv = vdupq_n_f32(inv_sum);
        size_t t = 0;
        for (; t + 4 <= seq_len; t += 4) {
            vst1q_f32(scores + t, vmulq_f32(vld1q_f32(scores + t), vinv));
        }
        for (; t < seq_len; ++t) {
            scores[t] *= inv_sum;
        }
    }
    if (out_weights_opt != nullptr) {
        std::memcpy(out_weights_opt, scores, seq_len * sizeof(float));
    }

    std::memset(out_output, 0, head_dim * sizeof(float));
    for (size_t t = 0; t < seq_len; ++t) {
        const float w = scores[t];
        if (w != 0.0f) {
            axpy_f32_neon(out_output, values + t * head_dim, w, head_dim);
        }
    }
    return 0;
#else
    return attention_output_f32_scalar(
        query, keys, values, seq_len, head_dim, scale, out_output, out_weights_opt);
#endif
}

float kl_divergence_f32(const float* p, const float* q, size_t count) noexcept {
    if (p == nullptr || q == nullptr || count == 0) {
        return 0.0f;
    }
    constexpr double kEps = 1e-12;
    double kl = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double pi = static_cast<double>(p[i]);
        const double qi = static_cast<double>(q[i]);
        if (pi > kEps) {
            kl += pi * std::log((pi + kEps) / (qi + kEps));
        }
    }
    return kl < 0.0 ? 0.0f : static_cast<float>(kl);
}

}  // namespace kvopt
