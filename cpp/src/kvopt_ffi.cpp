#include "kvopt_ffi.h"

#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "kvopt_kernels.hpp"
#include "kvvault/codec.hpp"
#include "kvvault/engine.hpp"
#include "kvvault/types.hpp"

struct KvoptEngine {
    std::unique_ptr<kvvault::TieredKVEngine> inner;
};

namespace {

void write_err(char* err_buf, size_t err_buf_len, const char* msg) noexcept {
    if (err_buf == nullptr || err_buf_len == 0) {
        return;
    }
    if (msg == nullptr) {
        err_buf[0] = '\0';
        return;
    }
    std::snprintf(err_buf, err_buf_len, "%s", msg);
}

inline kvvault::BlockKey to_kv_key(KvoptBlockKey k) noexcept {
    return kvvault::BlockKey{k.lo, k.hi};
}

inline KvoptBlockKey from_kv_key(kvvault::BlockKey k) noexcept {
    return KvoptBlockKey{k.lo, k.hi};
}

bool parse_dtype(uint8_t raw, kvvault::DType* out) noexcept {
    switch (raw) {
        case KVOPT_DTYPE_FP16:
            *out = kvvault::DType::FP16;
            return true;
        case KVOPT_DTYPE_BF16:
            *out = kvvault::DType::BF16;
            return true;
        case KVOPT_DTYPE_FP32:
            *out = kvvault::DType::FP32;
            return true;
        default:
            return false;
    }
}

bool parse_quant_mode(uint8_t raw, kvvault::QuantMode* out) noexcept {
    switch (raw) {
        case KVOPT_QUANT_NONE:
            *out = kvvault::QuantMode::NONE;
            return true;
        case KVOPT_QUANT_INT8_SYMMETRIC:
            *out = kvvault::QuantMode::INT8_SYMMETRIC;
            return true;
        case KVOPT_QUANT_INT4_SYMMETRIC:
            *out = kvvault::QuantMode::INT4_SYMMETRIC;
            return true;
        case KVOPT_QUANT_LOSSLESS_LZ4:
            *out = kvvault::QuantMode::LOSSLESS_LZ4;
            return true;
        default:
            return false;
    }
}

inline uint8_t to_c_tier(kvvault::Tier t) noexcept {
    switch (t) {
        case kvvault::Tier::DRAM:
            return KVOPT_TIER_DRAM;
        case kvvault::Tier::NVME:
            return KVOPT_TIER_NVME;
        case kvvault::Tier::NONE:
        default:
            return KVOPT_TIER_NONE;
    }
}

bool parse_rope_layout(uint32_t raw, kvopt::RopeLayout* out) noexcept {
    if (raw == KVOPT_ROPE_SPLIT_HALF) {
        *out = kvopt::RopeLayout::SPLIT_HALF;
        return true;
    }
    if (raw == KVOPT_ROPE_INTERLEAVED) {
        *out = kvopt::RopeLayout::INTERLEAVED;
        return true;
    }
    return false;
}

}  // namespace

extern "C" {

KvoptEngine* kvopt_engine_create(const KvoptEngineConfig* config,
                                 char* err_buf,
                                 size_t err_buf_len) {
    if (config == nullptr) {
        write_err(err_buf, err_buf_len, "config must not be null");
        return nullptr;
    }
    if (config->nvme_path == nullptr || config->nvme_path[0] == '\0') {
        write_err(err_buf, err_buf_len, "config->nvme_path must be a non-empty string");
        return nullptr;
    }
    if (config->block_raw_bytes == 0) {
        write_err(err_buf, err_buf_len, "config->block_raw_bytes must be > 0");
        return nullptr;
    }

    kvvault::DType dtype = kvvault::DType::FP16;
    if (!parse_dtype(config->dtype, &dtype)) {
        write_err(err_buf, err_buf_len, "invalid config->dtype");
        return nullptr;
    }

    kvvault::QuantMode quant_mode = kvvault::QuantMode::INT8_SYMMETRIC;
    if (!parse_quant_mode(config->quant_mode, &quant_mode)) {
        write_err(err_buf, err_buf_len, "invalid config->quant_mode");
        return nullptr;
    }

    try {
        kvvault::EngineConfig kv_cfg;
        kv_cfg.nvme_path = std::string(config->nvme_path);
        kv_cfg.dram_capacity_bytes = config->dram_bytes;
        kv_cfg.nvme_capacity_bytes = config->nvme_bytes;
        kv_cfg.block_raw_bytes = config->block_raw_bytes;
        kv_cfg.quant_mode = quant_mode;
        kv_cfg.dtype = dtype;
        kv_cfg.quant_group_size = (config->quant_group_size == 0) ? 32u : config->quant_group_size;
        kv_cfg.io_threads = (config->io_threads == 0) ? 4u : config->io_threads;
        kv_cfg.use_direct_io = config->use_direct_io;
        kv_cfg.recover_existing = config->recover_existing;
        kv_cfg.async_write_behind = config->async_write_behind;

        auto handle = std::make_unique<KvoptEngine>();
        handle->inner = std::make_unique<kvvault::TieredKVEngine>(kv_cfg);
        return handle.release();
    } catch (const std::exception& e) {
        write_err(err_buf, err_buf_len, e.what());
        return nullptr;
    } catch (...) {
        write_err(err_buf, err_buf_len, "unknown C++ exception in kvopt_engine_create");
        return nullptr;
    }
}

void kvopt_engine_destroy(KvoptEngine* engine) {
    delete engine;
}

int32_t kvopt_engine_put_block(KvoptEngine* engine,
                               KvoptBlockKey key,
                               KvoptBlockKey parent,
                               const void* src,
                               size_t raw_bytes) {
    if (engine == nullptr || engine->inner == nullptr || src == nullptr || raw_bytes == 0) {
        return KVOPT_ERR_INVALID_ARG;
    }
    try {
        const bool ok =
            engine->inner->put_block(to_kv_key(key), to_kv_key(parent), src, raw_bytes);
        return ok ? KVOPT_OK : KVOPT_ERR_IO;
    } catch (const std::invalid_argument&) {
        return KVOPT_ERR_INVALID_ARG;
    } catch (const std::bad_alloc&) {
        return KVOPT_ERR_OOM;
    } catch (...) {
        return KVOPT_ERR_INTERNAL;
    }
}

int32_t kvopt_engine_get_block(KvoptEngine* engine,
                               KvoptBlockKey key,
                               void* dst,
                               size_t raw_bytes,
                               uint8_t* out_tier) {
    if (engine == nullptr || engine->inner == nullptr || dst == nullptr || raw_bytes == 0) {
        if (out_tier != nullptr) {
            *out_tier = KVOPT_TIER_NONE;
        }
        return KVOPT_ERR_INVALID_ARG;
    }
    try {
        const kvvault::Tier tier = engine->inner->get_block(to_kv_key(key), dst, raw_bytes);
        if (out_tier != nullptr) {
            *out_tier = to_c_tier(tier);
        }
        return (tier == kvvault::Tier::NONE) ? KVOPT_ERR_NOT_FOUND : KVOPT_OK;
    } catch (const std::invalid_argument&) {
        if (out_tier != nullptr) {
            *out_tier = KVOPT_TIER_NONE;
        }
        return KVOPT_ERR_INVALID_ARG;
    } catch (const std::bad_alloc&) {
        return KVOPT_ERR_OOM;
    } catch (...) {
        return KVOPT_ERR_INTERNAL;
    }
}

bool kvopt_engine_has_block(const KvoptEngine* engine, KvoptBlockKey key) {
    if (engine == nullptr || engine->inner == nullptr) {
        return false;
    }
    try {
        return engine->inner->contains(to_kv_key(key));
    } catch (...) {
        return false;
    }
}

uint64_t kvopt_engine_prefetch_blocks(KvoptEngine* engine,
                                      const KvoptBlockKey* keys,
                                      size_t num_keys) {
    if (engine == nullptr || engine->inner == nullptr || keys == nullptr || num_keys == 0) {
        return 0;
    }
    try {
        std::vector<kvvault::BlockKey> kv_keys;
        kv_keys.reserve(num_keys);
        for (size_t i = 0; i < num_keys; ++i) {
            kv_keys.push_back(to_kv_key(keys[i]));
        }
        return engine->inner->prefetch_blocks_async(kv_keys);
    } catch (...) {
        return 0;
    }
}

int32_t kvopt_engine_consume_prefetch(KvoptEngine* engine,
                                      uint64_t handle,
                                      const KvoptBlockKey* keys,
                                      void* const* dsts,
                                      size_t num_blocks,
                                      size_t raw_bytes,
                                      uint8_t* out_tiers) {
    if (engine == nullptr || engine->inner == nullptr) {
        return KVOPT_ERR_INVALID_ARG;
    }
    if (num_blocks > 0 && (keys == nullptr || dsts == nullptr || raw_bytes == 0)) {
        return KVOPT_ERR_INVALID_ARG;
    }
    try {
        std::vector<kvvault::GetBlockItem> items;
        items.reserve(num_blocks);
        for (size_t i = 0; i < num_blocks; ++i) {
            if (dsts[i] == nullptr) {
                return KVOPT_ERR_INVALID_ARG;
            }
            items.push_back(kvvault::GetBlockItem{to_kv_key(keys[i]), dsts[i], raw_bytes});
        }
        const std::vector<kvvault::Tier> tiers = engine->inner->consume_prefetch(handle, items);
        if (out_tiers != nullptr) {
            for (size_t i = 0; i < num_blocks && i < tiers.size(); ++i) {
                out_tiers[i] = to_c_tier(tiers[i]);
            }
        }
        return KVOPT_OK;
    } catch (const std::invalid_argument&) {
        return KVOPT_ERR_INVALID_ARG;
    } catch (const std::bad_alloc&) {
        return KVOPT_ERR_OOM;
    } catch (...) {
        return KVOPT_ERR_INTERNAL;
    }
}

void kvopt_engine_cancel_prefetch(KvoptEngine* engine, uint64_t handle) {
    if (engine == nullptr || engine->inner == nullptr || handle == 0) {
        return;
    }
    try {
        engine->inner->cancel_prefetch(handle);
    } catch (...) {
    }
}

int32_t kvopt_engine_flush(KvoptEngine* engine) {
    if (engine == nullptr || engine->inner == nullptr) {
        return KVOPT_ERR_INVALID_ARG;
    }
    try {
        engine->inner->flush();
        return KVOPT_OK;
    } catch (...) {
        return KVOPT_ERR_IO;
    }
}

int32_t kvopt_engine_clear(KvoptEngine* engine) {
    if (engine == nullptr || engine->inner == nullptr) {
        return KVOPT_ERR_INVALID_ARG;
    }
    try {
        engine->inner->clear();
        return KVOPT_OK;
    } catch (...) {
        return KVOPT_ERR_INTERNAL;
    }
}

int32_t kvopt_engine_stats(const KvoptEngine* engine, KvoptEngineStats* out_stats) {
    if (engine == nullptr || engine->inner == nullptr || out_stats == nullptr) {
        return KVOPT_ERR_INVALID_ARG;
    }
    try {
        const kvvault::EngineStats st = engine->inner->stats();
        const size_t block_bytes = engine->inner->config().block_raw_bytes;
        out_stats->dram_hits = st.dram_hits;
        out_stats->nvme_hits = st.nvme_hits;
        out_stats->misses = st.misses;
        out_stats->puts = st.puts;
        out_stats->dram_evictions = st.dram_evictions;
        out_stats->nvme_evictions = st.nvme_evictions;
        out_stats->bytes_written_nvme = st.bytes_written_nvme;
        out_stats->bytes_read_nvme = st.bytes_read_nvme;
        out_stats->raw_bytes_stored = st.raw_bytes_stored;
        out_stats->compressed_bytes_stored = st.compressed_bytes_stored;
        out_stats->dram_blocks = st.dram_blocks;
        out_stats->nvme_blocks = st.nvme_blocks;
        out_stats->dram_bytes = st.dram_blocks * static_cast<uint64_t>(block_bytes);
        out_stats->nvme_bytes = st.compressed_bytes_stored;
        out_stats->async_writes_enqueued = st.async_writes_enqueued;
        out_stats->async_writes_completed = st.async_writes_completed;
        out_stats->prefetch_hits = st.prefetch_hits;
        if (st.compressed_bytes_stored > 0) {
            out_stats->compression_ratio = static_cast<double>(st.raw_bytes_stored) /
                                           static_cast<double>(st.compressed_bytes_stored);
        } else {
            out_stats->compression_ratio = 1.0;
        }
        return KVOPT_OK;
    } catch (...) {
        return KVOPT_ERR_INTERNAL;
    }
}

KvoptBlockKey kvopt_compute_block_key(KvoptBlockKey parent,
                                      const int64_t* tokens,
                                      size_t num_tokens,
                                      uint64_t model_salt,
                                      uint8_t dtype_raw) {
    kvvault::DType dtype = kvvault::DType::FP16;
    if (!parse_dtype(dtype_raw, &dtype)) {
        dtype = kvvault::DType::FP16;
    }
    return from_kv_key(
        kvvault::compute_block_key(to_kv_key(parent), tokens, num_tokens, model_salt, dtype));
}

bool kvopt_has_neon_simd(void) {
    return kvopt::has_neon_simd();
}

int32_t kvopt_rope_shift_f32(float* keys,
                             size_t seq_len,
                             size_t num_heads,
                             size_t head_dim,
                             int32_t delta_pos,
                             float rope_theta,
                             uint32_t layout_raw) {
    kvopt::RopeLayout layout = kvopt::RopeLayout::SPLIT_HALF;
    if (!parse_rope_layout(layout_raw, &layout)) {
        return KVOPT_ERR_INVALID_ARG;
    }
    return kvopt::rope_shift_f32(keys, seq_len, num_heads, head_dim, delta_pos, rope_theta, layout);
}

int32_t kvopt_rope_shift_f16(uint16_t* keys,
                             size_t seq_len,
                             size_t num_heads,
                             size_t head_dim,
                             int32_t delta_pos,
                             float rope_theta,
                             uint32_t layout_raw) {
    kvopt::RopeLayout layout = kvopt::RopeLayout::SPLIT_HALF;
    if (!parse_rope_layout(layout_raw, &layout)) {
        return KVOPT_ERR_INVALID_ARG;
    }
    return kvopt::rope_shift_f16(keys, seq_len, num_heads, head_dim, delta_pos, rope_theta, layout);
}

int32_t kvopt_kv_drift_metrics_f32(const float* a,
                                   const float* b,
                                   size_t count,
                                   KvoptDriftMetrics* out_metrics) {
    if (out_metrics == nullptr) {
        return KVOPT_ERR_INVALID_ARG;
    }
    kvopt::DriftMetrics m{};
    const int32_t rc = kvopt::kv_drift_metrics_f32(a, b, count, &m);
    if (rc != 0) {
        return rc;
    }
    out_metrics->l2_norm_a = m.l2_norm_a;
    out_metrics->l2_norm_b = m.l2_norm_b;
    out_metrics->l2_diff = m.l2_diff;
    out_metrics->relative_l2_error = m.relative_l2_error;
    out_metrics->cosine_similarity = m.cosine_similarity;
    out_metrics->max_abs_diff = m.max_abs_diff;
    out_metrics->mean_abs_diff = m.mean_abs_diff;
    return KVOPT_OK;
}

int32_t kvopt_attention_output_f32(const float* query,
                                   const float* keys,
                                   const float* values,
                                   size_t seq_len,
                                   size_t head_dim,
                                   float scale,
                                   float* out_output,
                                   float* out_weights_opt) {
    return kvopt::attention_output_f32(
        query, keys, values, seq_len, head_dim, scale, out_output, out_weights_opt);
}

float kvopt_kl_divergence_f32(const float* p, const float* q, size_t count) {
    return kvopt::kl_divergence_f32(p, q, count);
}

}  // extern "C"
