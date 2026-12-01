#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "kvopt_ffi.h"
#include "kvopt_kernels.hpp"

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));         \
            ++g_failures;                                                                  \
            return;                                                                        \
        }                                                                                  \
    } while (0)

#define CHECK_NEAR(a, b, tol, label)                                                       \
    do {                                                                                   \
        double _diff = std::fabs(static_cast<double>(a) - static_cast<double>(b));         \
        if (_diff > static_cast<double>(tol)) {                                            \
            std::fprintf(stderr,                                                           \
                         "[FAIL] %s:%d: %s: got=%.8g expected=%.8g diff=%.8g > tol=%.8g\n",\
                         __FILE__, __LINE__, (label), static_cast<double>(a),              \
                         static_cast<double>(b), _diff, static_cast<double>(tol));         \
            ++g_failures;                                                                  \
            return;                                                                        \
        }                                                                                  \
    } while (0)

std::vector<float> make_random_f32(size_t n, uint64_t seed, float lo = -2.0f, float hi = 2.0f) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = dist(rng);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Test 1: RoPE Shift FP32 NEON vs Scalar Parity (Split-Half & Interleaved)
// ---------------------------------------------------------------------------
void test_rope_shift_f32_parity() {
    const size_t head_dims[] = {16, 64, 128, 130};  // includes non-multiple-of-4 half
    const int32_t deltas[] = {1, -7, 37, -128, 512, 0};
    const kvopt::RopeLayout layouts[] = {kvopt::RopeLayout::SPLIT_HALF,
                                         kvopt::RopeLayout::INTERLEAVED};

    for (kvopt::RopeLayout layout : layouts) {
        for (size_t head_dim : head_dims) {
            const size_t seq_len = 17;
            const size_t num_heads = 8;
            const size_t n = seq_len * num_heads * head_dim;
            const auto base = make_random_f32(n, 1000 + head_dim);

            for (int32_t delta : deltas) {
                auto neon_buf = base;
                auto scalar_buf = base;

                CHECK(kvopt::rope_shift_f32(neon_buf.data(), seq_len, num_heads, head_dim, delta,
                                            500000.0f, layout) == 0,
                      "rope_shift_f32 failed");
                CHECK(kvopt::rope_shift_f32_scalar(scalar_buf.data(), seq_len, num_heads, head_dim,
                                                   delta, 500000.0f, layout) == 0,
                      "rope_shift_f32_scalar failed");

                float max_err = 0.0f;
                for (size_t i = 0; i < n; ++i) {
                    max_err = std::max(max_err, std::fabs(neon_buf[i] - scalar_buf[i]));
                }
                CHECK_NEAR(max_err, 0.0, 1e-5, "rope_shift_f32 neon vs scalar max_err");
            }
        }
    }
    std::printf("[PASS] test_rope_shift_f32_parity (NEON=%d)\n", kvopt::has_neon_simd() ? 1 : 0);
}

// ---------------------------------------------------------------------------
// Test 2: RoPE Shift FP16 NEON vs Scalar Parity (Split-Half & Interleaved)
// ---------------------------------------------------------------------------
void test_rope_shift_f16_parity() {
    const size_t head_dims[] = {16, 64, 128, 130};
    const int32_t deltas[] = {1, -13, 64, -256, 0};
    const kvopt::RopeLayout layouts[] = {kvopt::RopeLayout::SPLIT_HALF,
                                         kvopt::RopeLayout::INTERLEAVED};

    for (kvopt::RopeLayout layout : layouts) {
        for (size_t head_dim : head_dims) {
            const size_t seq_len = 13;
            const size_t num_heads = 4;
            const size_t n = seq_len * num_heads * head_dim;
            const auto base_f32 = make_random_f32(n, 2000 + head_dim, -3.0f, 3.0f);
            std::vector<uint16_t> base_f16(n);
            for (size_t i = 0; i < n; ++i) {
                base_f16[i] = kvopt::f32_to_f16_scalar(base_f32[i]);
            }

            for (int32_t delta : deltas) {
                auto neon_buf = base_f16;
                auto scalar_buf = base_f16;

                CHECK(kvopt::rope_shift_f16(neon_buf.data(), seq_len, num_heads, head_dim, delta,
                                            10000.0f, layout) == 0,
                      "rope_shift_f16 failed");
                CHECK(kvopt::rope_shift_f16_scalar(scalar_buf.data(), seq_len, num_heads, head_dim,
                                                   delta, 10000.0f, layout) == 0,
                      "rope_shift_f16_scalar failed");

                float max_err = 0.0f;
                for (size_t i = 0; i < n; ++i) {
                    const float a = kvopt::f16_to_f32_scalar(neon_buf[i]);
                    const float b = kvopt::f16_to_f32_scalar(scalar_buf[i]);
                    max_err = std::max(max_err, std::fabs(a - b));
                }
                // FMA vs non-FMA can differ by at most 1 ULP in FP16 (~2e-3 at magnitude 3)
                CHECK_NEAR(max_err, 0.0, 2e-3, "rope_shift_f16 neon vs scalar max_err");
            }
        }
    }
    std::printf("[PASS] test_rope_shift_f16_parity\n");
}

// ---------------------------------------------------------------------------
// Test 3: RoPE Shift Round-Trip Invertibility & Composition
// ---------------------------------------------------------------------------
void test_rope_shift_invertibility() {
    const size_t seq_len = 32;
    const size_t num_heads = 8;
    const size_t head_dim = 128;
    const size_t n = seq_len * num_heads * head_dim;
    const auto orig = make_random_f32(n, 3001);

    // Test +delta followed by -delta == identity
    {
        auto buf = orig;
        CHECK(kvopt_rope_shift_f32(buf.data(), seq_len, num_heads, head_dim, 73, 500000.0f,
                                   KVOPT_ROPE_SPLIT_HALF) == KVOPT_OK,
              "forward shift failed");
        CHECK(kvopt_rope_shift_f32(buf.data(), seq_len, num_heads, head_dim, -73, 500000.0f,
                                   KVOPT_ROPE_SPLIT_HALF) == KVOPT_OK,
              "inverse shift failed");

        KvoptDriftMetrics m{};
        CHECK(kvopt_kv_drift_metrics_f32(orig.data(), buf.data(), n, &m) == KVOPT_OK,
              "drift metrics failed");
        CHECK_NEAR(m.max_abs_diff, 0.0, 1e-5, "f32 round-trip max_abs_diff");
        CHECK_NEAR(m.cosine_similarity, 1.0, 1e-6, "f32 round-trip cosine_similarity");
    }

    // Test group composition: shift(+29) then shift(+44) == shift(+73)
    {
        auto composed = orig;
        auto direct = orig;
        CHECK(kvopt_rope_shift_f32(composed.data(), seq_len, num_heads, head_dim, 29, 500000.0f,
                                   KVOPT_ROPE_SPLIT_HALF) == KVOPT_OK,
              "shift +29 failed");
        CHECK(kvopt_rope_shift_f32(composed.data(), seq_len, num_heads, head_dim, 44, 500000.0f,
                                   KVOPT_ROPE_SPLIT_HALF) == KVOPT_OK,
              "shift +44 failed");
        CHECK(kvopt_rope_shift_f32(direct.data(), seq_len, num_heads, head_dim, 73, 500000.0f,
                                   KVOPT_ROPE_SPLIT_HALF) == KVOPT_OK,
              "shift +73 failed");

        KvoptDriftMetrics m{};
        CHECK(kvopt_kv_drift_metrics_f32(direct.data(), composed.data(), n, &m) == KVOPT_OK,
              "drift metrics failed");
        CHECK_NEAR(m.max_abs_diff, 0.0, 1e-5, "f32 composition max_abs_diff");
        CHECK_NEAR(m.cosine_similarity, 1.0, 1e-6, "f32 composition cosine");
    }

    // Test FP16 round-trip invertibility
    {
        std::vector<uint16_t> orig_h(n);
        for (size_t i = 0; i < n; ++i) {
            orig_h[i] = kvopt::f32_to_f16_scalar(orig[i]);
        }
        auto buf_h = orig_h;
        CHECK(kvopt_rope_shift_f16(buf_h.data(), seq_len, num_heads, head_dim, 41, 500000.0f,
                                   KVOPT_ROPE_SPLIT_HALF) == KVOPT_OK,
              "f16 forward shift failed");
        CHECK(kvopt_rope_shift_f16(buf_h.data(), seq_len, num_heads, head_dim, -41, 500000.0f,
                                   KVOPT_ROPE_SPLIT_HALF) == KVOPT_OK,
              "f16 inverse shift failed");

        std::vector<float> a(n), b(n);
        for (size_t i = 0; i < n; ++i) {
            a[i] = kvopt::f16_to_f32_scalar(orig_h[i]);
            b[i] = kvopt::f16_to_f32_scalar(buf_h[i]);
        }
        KvoptDriftMetrics m{};
        CHECK(kvopt_kv_drift_metrics_f32(a.data(), b.data(), n, &m) == KVOPT_OK,
              "drift metrics failed");
        CHECK(m.cosine_similarity > 0.99999f, "f16 round-trip cosine_similarity > 0.99999");
        CHECK(m.max_abs_diff < 5e-3f, "f16 round-trip max_abs_diff < 5e-3");
    }

    std::printf("[PASS] test_rope_shift_invertibility\n");
}

// ---------------------------------------------------------------------------
// Test 4: Drift Metrics NEON vs Scalar Parity
// ---------------------------------------------------------------------------
void test_drift_metrics_parity() {
    const size_t sizes[] = {1, 3, 7, 16, 127, 4096, 16387};
    for (size_t n : sizes) {
        auto a = make_random_f32(n, 4000 + n);
        auto b = a;
        auto noise = make_random_f32(n, 5000 + n, -0.05f, 0.05f);
        for (size_t i = 0; i < n; ++i) {
            b[i] += noise[i];
        }

        kvopt::DriftMetrics m_neon{};
        kvopt::DriftMetrics m_scalar{};
        CHECK(kvopt::kv_drift_metrics_f32(a.data(), b.data(), n, &m_neon) == 0,
              "kv_drift_metrics_f32 failed");
        CHECK(kvopt::kv_drift_metrics_f32_scalar(a.data(), b.data(), n, &m_scalar) == 0,
              "kv_drift_metrics_f32_scalar failed");

        CHECK_NEAR(m_neon.l2_norm_a, m_scalar.l2_norm_a, 1e-4, "l2_norm_a");
        CHECK_NEAR(m_neon.l2_norm_b, m_scalar.l2_norm_b, 1e-4, "l2_norm_b");
        CHECK_NEAR(m_neon.l2_diff, m_scalar.l2_diff, 1e-5, "l2_diff");
        CHECK_NEAR(m_neon.relative_l2_error, m_scalar.relative_l2_error, 1e-5, "relative_l2_error");
        CHECK_NEAR(m_neon.cosine_similarity, m_scalar.cosine_similarity, 1e-5, "cosine_similarity");
        CHECK_NEAR(m_neon.max_abs_diff, m_scalar.max_abs_diff, 1e-6, "max_abs_diff");
        CHECK_NEAR(m_neon.mean_abs_diff, m_scalar.mean_abs_diff, 1e-5, "mean_abs_diff");
    }
    std::printf("[PASS] test_drift_metrics_parity\n");
}

// ---------------------------------------------------------------------------
// Test 5: Attention Output NEON vs Scalar Parity + RoPE Shift Invariance
// ---------------------------------------------------------------------------
void test_attention_output_parity() {
    const size_t seq_lens[] = {1, 7, 64, 513};
    const size_t head_dims[] = {16, 64, 128, 130};

    for (size_t seq_len : seq_lens) {
        for (size_t head_dim : head_dims) {
            const auto q = make_random_f32(head_dim, 6000 + seq_len + head_dim, -1.0f, 1.0f);
            const auto k = make_random_f32(seq_len * head_dim, 7000 + seq_len + head_dim, -1.0f, 1.0f);
            const auto v = make_random_f32(seq_len * head_dim, 8000 + seq_len + head_dim, -1.0f, 1.0f);

            std::vector<float> out_neon(head_dim), out_scalar(head_dim);
            std::vector<float> w_neon(seq_len), w_scalar(seq_len);

            CHECK(kvopt::attention_output_f32(q.data(), k.data(), v.data(), seq_len, head_dim, 0.0f,
                                              out_neon.data(), w_neon.data()) == 0,
                  "attention_output_f32 failed");
            CHECK(kvopt::attention_output_f32_scalar(q.data(), k.data(), v.data(), seq_len,
                                                     head_dim, 0.0f, out_scalar.data(),
                                                     w_scalar.data()) == 0,
                  "attention_output_f32_scalar failed");

            float max_out_err = 0.0f;
            for (size_t d = 0; d < head_dim; ++d) {
                max_out_err = std::max(max_out_err, std::fabs(out_neon[d] - out_scalar[d]));
            }
            CHECK_NEAR(max_out_err, 0.0, 1e-5, "attention output neon vs scalar");

            float kl = kvopt_kl_divergence_f32(w_scalar.data(), w_neon.data(), seq_len);
            CHECK(kl < 1e-6f, "attention weights KL divergence < 1e-6");
        }
    }

    // Verify RoPE relative-position invariance: rotating BOTH Q and K by +delta_pos
    // preserves dot(Q, K) and therefore produces identical attention output!
    {
        const size_t seq_len = 64;
        const size_t head_dim = 128;
        auto q = make_random_f32(head_dim, 9001, -1.0f, 1.0f);
        auto k = make_random_f32(seq_len * head_dim, 9002, -1.0f, 1.0f);
        const auto v = make_random_f32(seq_len * head_dim, 9003, -1.0f, 1.0f);

        std::vector<float> out_orig(head_dim), w_orig(seq_len);
        CHECK(kvopt_attention_output_f32(q.data(), k.data(), v.data(), seq_len, head_dim, 0.0f,
                                         out_orig.data(), w_orig.data()) == KVOPT_OK,
              "orig attention failed");

        CHECK(kvopt_rope_shift_f32(q.data(), 1, 1, head_dim, 123, 500000.0f,
                                   KVOPT_ROPE_SPLIT_HALF) == KVOPT_OK,
              "q rope shift failed");
        CHECK(kvopt_rope_shift_f32(k.data(), seq_len, 1, head_dim, 123, 500000.0f,
                                   KVOPT_ROPE_SPLIT_HALF) == KVOPT_OK,
              "k rope shift failed");

        std::vector<float> out_shifted(head_dim), w_shifted(seq_len);
        CHECK(kvopt_attention_output_f32(q.data(), k.data(), v.data(), seq_len, head_dim, 0.0f,
                                         out_shifted.data(), w_shifted.data()) == KVOPT_OK,
              "shifted attention failed");

        KvoptDriftMetrics m{};
        CHECK(kvopt_kv_drift_metrics_f32(out_orig.data(), out_shifted.data(), head_dim, &m) ==
                  KVOPT_OK,
              "drift metrics failed");
        CHECK_NEAR(m.cosine_similarity, 1.0, 1e-6, "RoPE shift invariance cosine");
        CHECK_NEAR(m.max_abs_diff, 0.0, 1e-5, "RoPE shift invariance max_abs_diff");
    }

    std::printf("[PASS] test_attention_output_parity\n");
}

// ---------------------------------------------------------------------------
// Test 6: KVVault TieredKVEngine FFI Round-Trip (DRAM -> NVMe spill -> reload)
// ---------------------------------------------------------------------------
void test_kvvault_ffi_roundtrip() {
    namespace fs = std::filesystem;
    const std::string slab_path =
        (fs::temp_directory_path() / "kvopt_test_slab.kvv").string();
    std::error_code ec;
    fs::remove(slab_path, ec);

    const size_t block_floats = 4096;  // 16 KiB per block in FP32
    const size_t block_bytes = block_floats * sizeof(float);

    KvoptEngineConfig cfg{};
    cfg.nvme_path = slab_path.c_str();
    cfg.dram_bytes = block_bytes * 2;  // Hold only 2 blocks in DRAM to force NVMe spill
    cfg.nvme_bytes = 8ULL * 1024 * 1024;
    cfg.block_raw_bytes = block_bytes;
    cfg.quant_mode = KVOPT_QUANT_INT8_SYMMETRIC;
    cfg.dtype = KVOPT_DTYPE_FP32;
    cfg.quant_group_size = 32;
    cfg.io_threads = 2;
    cfg.use_direct_io = false;
    cfg.recover_existing = true;
    cfg.async_write_behind = false;

    char err_buf[256] = {};
    KvoptEngine* eng = kvopt_engine_create(&cfg, err_buf, sizeof(err_buf));
    CHECK(eng != nullptr, err_buf);

    constexpr size_t kNumBlocks = 6;
    std::vector<KvoptBlockKey> keys(kNumBlocks);
    std::vector<std::vector<float>> blocks(kNumBlocks);

    KvoptBlockKey parent{0, 0};
    for (size_t b = 0; b < kNumBlocks; ++b) {
        int64_t toks[4] = {static_cast<int64_t>(b * 4 + 1), static_cast<int64_t>(b * 4 + 2),
                           static_cast<int64_t>(b * 4 + 3), static_cast<int64_t>(b * 4 + 4)};
        keys[b] = kvopt_compute_block_key(parent, toks, 4, 0xCAFEBABEULL, KVOPT_DTYPE_FP32);
        blocks[b] = make_random_f32(block_floats, 10000 + b, -1.0f, 1.0f);
        CHECK(kvopt_engine_put_block(eng, keys[b], parent, blocks[b].data(), block_bytes) ==
                  KVOPT_OK,
              "put_block failed");
        CHECK(kvopt_engine_has_block(eng, keys[b]), "has_block returned false after put");
        parent = keys[b];
    }

    // Flush all blocks to NVMe and inspect stats
    CHECK(kvopt_engine_flush(eng) == KVOPT_OK, "flush failed");

    KvoptEngineStats st{};
    CHECK(kvopt_engine_stats(eng, &st) == KVOPT_OK, "stats failed");
    CHECK(st.puts == kNumBlocks, "stats.puts mismatch");
    CHECK(st.dram_evictions > 0, "expected DRAM evictions into NVMe");
    CHECK(st.nvme_blocks > 0 && st.dram_blocks + st.nvme_blocks == kNumBlocks,
          "expected DRAM+NVMe blocks == kNumBlocks with NVMe spillover");
    CHECK(st.compression_ratio > 2.5, "expected INT8 FP32 compression ratio > 2.5x");

    // Fetch a spilled block and verify quantized fidelity via our NEON drift kernel
    std::vector<float> fetched(block_floats);
    uint8_t tier = KVOPT_TIER_NONE;
    CHECK(kvopt_engine_get_block(eng, keys[0], fetched.data(), block_bytes, &tier) == KVOPT_OK,
          "get_block failed");
    CHECK(tier == KVOPT_TIER_DRAM || tier == KVOPT_TIER_NVME, "unexpected tier");

    KvoptDriftMetrics dm{};
    CHECK(kvopt_kv_drift_metrics_f32(blocks[0].data(), fetched.data(), block_floats, &dm) ==
              KVOPT_OK,
          "drift metrics failed");
    CHECK(dm.cosine_similarity > 0.9999f, "INT8 roundtrip cosine > 0.9999");

    // Test async prefetch + consume
    uint64_t pf = kvopt_engine_prefetch_blocks(eng, &keys[2], 3);
    CHECK(pf != 0, "prefetch_blocks returned 0");
    std::vector<std::vector<float>> pf_bufs(3, std::vector<float>(block_floats));
    void* dst_ptrs[3] = {pf_bufs[0].data(), pf_bufs[1].data(), pf_bufs[2].data()};
    uint8_t pf_tiers[3] = {};
    CHECK(kvopt_engine_consume_prefetch(eng, pf, &keys[2], dst_ptrs, 3, block_bytes, pf_tiers) ==
              KVOPT_OK,
          "consume_prefetch failed");
    for (size_t i = 0; i < 3; ++i) {
        CHECK(pf_tiers[i] != KVOPT_TIER_NONE, "prefetched block missed");
        KvoptDriftMetrics pm{};
        CHECK(kvopt_kv_drift_metrics_f32(blocks[2 + i].data(), pf_bufs[i].data(), block_floats,
                                         &pm) == KVOPT_OK,
              "prefetch drift metrics failed");
        CHECK(pm.cosine_similarity > 0.9999f, "prefetched block cosine > 0.9999");
    }

    // Close and reopen engine to verify NVMe recovery across restart
    kvopt_engine_destroy(eng);
    eng = kvopt_engine_create(&cfg, err_buf, sizeof(err_buf));
    CHECK(eng != nullptr, err_buf);

    for (size_t b = 0; b < kNumBlocks; ++b) {
        CHECK(kvopt_engine_has_block(eng, keys[b]), "recovered engine missing block");
        uint8_t rec_tier = KVOPT_TIER_NONE;
        CHECK(kvopt_engine_get_block(eng, keys[b], fetched.data(), block_bytes, &rec_tier) ==
                  KVOPT_OK,
              "get_block after reload failed");
        CHECK(rec_tier == KVOPT_TIER_NVME, "expected NVME hit after reload");
    }

    // Clear and verify empty
    CHECK(kvopt_engine_clear(eng) == KVOPT_OK, "clear failed");
    CHECK(!kvopt_engine_has_block(eng, keys[0]), "block still present after clear");

    kvopt_engine_destroy(eng);
    fs::remove(slab_path, ec);
    std::printf("[PASS] test_kvvault_ffi_roundtrip (compression=%.2fx)\n", st.compression_ratio);
}

// ---------------------------------------------------------------------------
// Microbenchmarks: NEON vs Scalar throughput on Apple Silicon
// ---------------------------------------------------------------------------
void run_microbenchmarks() {
    using Clock = std::chrono::steady_clock;
    std::printf("\n=== ARM64 NEON Microbenchmarks (NEON=%s) ===\n",
                kvopt::has_neon_simd() ? "ON" : "OFF");

    // 1. RoPE Shift FP32: 1024 tokens x 8 KV heads x 128 head_dim = 4 MiB
    {
        const size_t seq_len = 1024, num_heads = 8, head_dim = 128;
        const size_t n = seq_len * num_heads * head_dim;
        const double bytes_rw = static_cast<double>(n) * sizeof(float) * 2.0;  // read + write
        auto buf_neon = make_random_f32(n, 42);
        auto buf_scalar = buf_neon;

        // Warmup
        kvopt::rope_shift_f32(buf_neon.data(), seq_len, num_heads, head_dim, 16, 500000.0f);
        kvopt::rope_shift_f32_scalar(buf_scalar.data(), seq_len, num_heads, head_dim, 16,
                                     500000.0f);

        constexpr int kIters = 100;
        auto t0 = Clock::now();
        for (int i = 0; i < kIters; ++i) {
            kvopt::rope_shift_f32(buf_neon.data(), seq_len, num_heads, head_dim, 16, 500000.0f);
        }
        double neon_s = std::chrono::duration<double>(Clock::now() - t0).count() / kIters;

        auto t1 = Clock::now();
        for (int i = 0; i < kIters; ++i) {
            kvopt::rope_shift_f32_scalar(buf_scalar.data(), seq_len, num_heads, head_dim, 16,
                                         500000.0f);
        }
        double scalar_s = std::chrono::duration<double>(Clock::now() - t1).count() / kIters;

        std::printf("  rope_shift_f32 (1024x8x128): NEON=%.3f ms (%.1f GB/s) | Scalar=%.3f ms (%.1f GB/s) | Speedup=%.2fx\n",
                    neon_s * 1e3, (bytes_rw / neon_s) / 1e9,
                    scalar_s * 1e3, (bytes_rw / scalar_s) / 1e9,
                    scalar_s / neon_s);
    }

    // 2. RoPE Shift FP16: 1024 tokens x 8 KV heads x 128 head_dim = 2 MiB
    {
        const size_t seq_len = 1024, num_heads = 8, head_dim = 128;
        const size_t n = seq_len * num_heads * head_dim;
        const double bytes_rw = static_cast<double>(n) * sizeof(uint16_t) * 2.0;
        auto tmp = make_random_f32(n, 43);
        std::vector<uint16_t> buf_neon(n);
        for (size_t i = 0; i < n; ++i) buf_neon[i] = kvopt::f32_to_f16_scalar(tmp[i]);
        auto buf_scalar = buf_neon;

        kvopt::rope_shift_f16(buf_neon.data(), seq_len, num_heads, head_dim, 16, 500000.0f);
        kvopt::rope_shift_f16_scalar(buf_scalar.data(), seq_len, num_heads, head_dim, 16,
                                     500000.0f);

        constexpr int kIters = 100;
        auto t0 = Clock::now();
        for (int i = 0; i < kIters; ++i) {
            kvopt::rope_shift_f16(buf_neon.data(), seq_len, num_heads, head_dim, 16, 500000.0f);
        }
        double neon_s = std::chrono::duration<double>(Clock::now() - t0).count() / kIters;

        auto t1 = Clock::now();
        for (int i = 0; i < kIters; ++i) {
            kvopt::rope_shift_f16_scalar(buf_scalar.data(), seq_len, num_heads, head_dim, 16,
                                         500000.0f);
        }
        double scalar_s = std::chrono::duration<double>(Clock::now() - t1).count() / kIters;

        std::printf("  rope_shift_f16 (1024x8x128): NEON=%.3f ms (%.1f GB/s) | Scalar=%.3f ms (%.1f GB/s) | Speedup=%.2fx\n",
                    neon_s * 1e3, (bytes_rw / neon_s) / 1e9,
                    scalar_s * 1e3, (bytes_rw / scalar_s) / 1e9,
                    scalar_s / neon_s);
    }

    // 3. Drift Metrics FP32: 1M floats (8 MiB read)
    {
        const size_t n = 1024 * 1024;
        const double bytes_r = static_cast<double>(n) * sizeof(float) * 2.0;
        auto a = make_random_f32(n, 44);
        auto b = make_random_f32(n, 45);
        kvopt::DriftMetrics m{};

        kvopt::kv_drift_metrics_f32(a.data(), b.data(), n, &m);
        kvopt::kv_drift_metrics_f32_scalar(a.data(), b.data(), n, &m);

        constexpr int kIters = 100;
        auto t0 = Clock::now();
        for (int i = 0; i < kIters; ++i) {
            kvopt::kv_drift_metrics_f32(a.data(), b.data(), n, &m);
        }
        double neon_s = std::chrono::duration<double>(Clock::now() - t0).count() / kIters;

        auto t1 = Clock::now();
        for (int i = 0; i < kIters; ++i) {
            kvopt::kv_drift_metrics_f32_scalar(a.data(), b.data(), n, &m);
        }
        double scalar_s = std::chrono::duration<double>(Clock::now() - t1).count() / kIters;

        std::printf("  kv_drift_metrics_f32 (1M):   NEON=%.3f ms (%.1f GB/s) | Scalar=%.3f ms (%.1f GB/s) | Speedup=%.2fx\n",
                    neon_s * 1e3, (bytes_r / neon_s) / 1e9,
                    scalar_s * 1e3, (bytes_r / scalar_s) / 1e9,
                    scalar_s / neon_s);
    }

    // 4. Attention Output FP32: seq_len=2048, head_dim=128
    {
        const size_t seq_len = 2048, head_dim = 128;
        const double bytes_r = static_cast<double>(seq_len * head_dim) * sizeof(float) * 2.0;
        auto q = make_random_f32(head_dim, 46);
        auto k = make_random_f32(seq_len * head_dim, 47);
        auto v = make_random_f32(seq_len * head_dim, 48);
        std::vector<float> out(head_dim);

        kvopt::attention_output_f32(q.data(), k.data(), v.data(), seq_len, head_dim, 0.0f,
                                    out.data());
        kvopt::attention_output_f32_scalar(q.data(), k.data(), v.data(), seq_len, head_dim, 0.0f,
                                           out.data());

        constexpr int kIters = 200;
        auto t0 = Clock::now();
        for (int i = 0; i < kIters; ++i) {
            kvopt::attention_output_f32(q.data(), k.data(), v.data(), seq_len, head_dim, 0.0f,
                                        out.data());
        }
        double neon_s = std::chrono::duration<double>(Clock::now() - t0).count() / kIters;

        auto t1 = Clock::now();
        for (int i = 0; i < kIters; ++i) {
            kvopt::attention_output_f32_scalar(q.data(), k.data(), v.data(), seq_len, head_dim,
                                               0.0f, out.data());
        }
        double scalar_s = std::chrono::duration<double>(Clock::now() - t1).count() / kIters;

        std::printf("  attention_f32 (2048x128):    NEON=%.3f ms (%.1f GB/s) | Scalar=%.3f ms (%.1f GB/s) | Speedup=%.2fx\n",
                    neon_s * 1e3, (bytes_r / neon_s) / 1e9,
                    scalar_s * 1e3, (bytes_r / scalar_s) / 1e9,
                    scalar_s / neon_s);
    }
}

}  // namespace

int main() {
    test_rope_shift_f32_parity();
    test_rope_shift_f16_parity();
    test_rope_shift_invertibility();
    test_drift_metrics_parity();
    test_attention_output_parity();
    test_kvvault_ffi_roundtrip();

    if (g_failures == 0) {
        run_microbenchmarks();
        std::printf("\nAll C++ tests PASSED.\n");
        return 0;
    }
    std::fprintf(stderr, "\n%d test(s) FAILED.\n", g_failures);
    return 1;
}
