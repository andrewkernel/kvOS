//! Analytical FLOPs, memory transfer, and accuracy-preservation cost model
//! comparing Cold Prefill vs. Naive Prefix Cache vs. Adaptive KV Repair.

/// Transformer architecture parameters used for exact analytical FLOPs and KV-byte modeling.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelProfile {
    pub name: String,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub hidden_dim: usize,
    pub ffn_dim: usize,
    /// Bytes per stored KV scalar element (e.g., 2.0 for FP16, 1.0 for INT8, 0.5 for INT4).
    pub bytes_per_kv_elem: f64,
}

impl ModelProfile {
    /// Llama-3 8B (GQA 8 KV heads, 32 layers, d=4096, ffn=14336, FP16 KV).
    pub fn llama3_8b() -> Self {
        Self {
            name: "Llama-3-8B".to_string(),
            num_layers: 32,
            num_heads: 32,
            num_kv_heads: 8,
            head_dim: 128,
            hidden_dim: 4096,
            ffn_dim: 14336,
            bytes_per_kv_elem: 2.0,
        }
    }

    /// Qwen2.5 14B (GQA 8 KV heads, 48 layers, d=5120, ffn=13824, FP16 KV).
    pub fn qwen25_14b() -> Self {
        Self {
            name: "Qwen2.5-14B".to_string(),
            num_layers: 48,
            num_heads: 40,
            num_kv_heads: 8,
            head_dim: 128,
            hidden_dim: 5120,
            ffn_dim: 13824,
            bytes_per_kv_elem: 2.0,
        }
    }

    /// Llama-3 70B (GQA 8 KV heads, 80 layers, d=8192, ffn=28672, FP16 KV).
    pub fn llama3_70b() -> Self {
        Self {
            name: "Llama-3-70B".to_string(),
            num_layers: 80,
            num_heads: 64,
            num_kv_heads: 8,
            head_dim: 128,
            hidden_dim: 8192,
            ffn_dim: 28672,
            bytes_per_kv_elem: 2.0,
        }
    }

    /// KV cache bytes per token across all layers (both K and V).
    #[inline]
    pub fn kv_bytes_per_token(&self) -> f64 {
        2.0 * self.num_layers as f64
            * self.num_kv_heads as f64
            * self.head_dim as f64
            * self.bytes_per_kv_elem
    }

    /// Exact prefill FLOPs for a single layer processing `tokens` tokens
    /// attending over an average context length of `avg_ctx_len`.
    ///
    /// Includes:
    /// - Q/K/V/O projections: `2 * T * (2*d^2 + 2*d*(n_kv*d_h))`
    /// - SwiGLU FFN (3 matrices): `2 * T * (3 * d * d_ffn)`
    /// - Causal attention matmuls (QK^T + AV): `4 * T * avg_ctx_len * d`
    #[inline]
    pub fn prefill_flops_per_layer(&self, tokens: usize, avg_ctx_len: f64) -> f64 {
        let t = tokens as f64;
        let d = self.hidden_dim as f64;
        let kv_d = (self.num_kv_heads * self.head_dim) as f64;
        let ffn = self.ffn_dim as f64;

        let proj_flops = 2.0 * t * (2.0 * d * d + 2.0 * d * kv_d);
        let ffn_flops = 2.0 * t * (3.0 * d * ffn);
        let attn_flops = 4.0 * t * avg_ctx_len * d;
        proj_flops + ffn_flops + attn_flops
    }

    /// Total prefill FLOPs across all layers for `tokens` tokens attending over `avg_ctx_len`.
    #[inline]
    pub fn prefill_flops(&self, tokens: usize, avg_ctx_len: f64) -> f64 {
        self.num_layers as f64 * self.prefill_flops_per_layer(tokens, avg_ctx_len)
    }

    /// FLOPs for in-place RoPE positional phase shift on cached Key tensors.
    ///
    /// Each complex pair `(k0, k1)` takes 6 FLOPs (`k0*cos - k1*sin`, `k0*sin + k1*cos`),
    /// so `3 * head_dim` FLOPs per head per token per layer (orders of magnitude cheaper than prefill).
    #[inline]
    pub fn rope_shift_flops(&self, shifted_tokens: usize) -> f64 {
        3.0 * self.num_layers as f64
            * self.num_kv_heads as f64
            * self.head_dim as f64
            * shifted_tokens as f64
    }
}

impl Default for ModelProfile {
    fn default() -> Self {
        Self::llama3_8b()
    }
}

/// Metrics for a single KV-cache execution strategy.
#[derive(Debug, Clone, PartialEq)]
pub struct StrategyMetrics {
    /// Number of tokens requiring full-layer prefill recomputation (plus effective layer-weighted heal tokens).
    pub recomputed_tokens_effective: f64,
    /// Number of tokens reused directly from cache (prefix + shifted suffix).
    pub reused_tokens: usize,
    /// Total floating-point operations (prefill + RoPE shift + boundary healing).
    pub total_flops: f64,
    /// Estimated KV-cache bytes read/written across storage tiers.
    pub kv_bytes_transferred: u64,
    /// Analytical accuracy-preservation lower bound in `[0.0, 1.0]` (cosine fidelity vs. exact cold prefill).
    pub accuracy_bound: f64,
}

/// Side-by-side comparison of Cold Prefill, Naive Prefix Cache, and Adaptive KV Repair.
#[derive(Debug, Clone, PartialEq)]
pub struct CostComparison {
    pub cold_prefill: StrategyMetrics,
    pub naive_prefix_cache: StrategyMetrics,
    pub adaptive_kv_repair: StrategyMetrics,
    /// Exact FLOPs saved by Adaptive KV Repair vs. Cold Prefill.
    pub flops_saved_vs_cold: f64,
    /// Exact FLOPs saved by Adaptive KV Repair vs. Naive Prefix Cache.
    pub flops_saved_vs_naive: f64,
    /// Percentage FLOPs reduction vs. Cold Prefill (`0.0..=100.0`).
    pub flops_reduction_vs_cold_pct: f64,
    /// Percentage FLOPs reduction vs. Naive Prefix Cache (`0.0..=100.0`).
    pub flops_reduction_vs_naive_pct: f64,
    /// Redundant prefill tokens eliminated vs. Cold Prefill.
    pub redundant_tokens_eliminated_vs_cold: usize,
    /// Redundant prefill tokens eliminated vs. Naive Prefix Cache.
    pub redundant_tokens_eliminated_vs_naive: usize,
    /// Analytical accuracy-preservation bound of the Adaptive KV Repair plan (`[0.0, 1.0]`).
    pub accuracy_preservation_bound: f64,
}

/// Computes the full three-way [`CostComparison`] for a repair plan.
#[allow(clippy::too_many_arguments)]
pub fn compute_cost_comparison(
    model: &ModelProfile,
    total_tokens: usize,
    prefix_reused_tokens: usize,
    suffix_reused_tokens: usize,
    recomputed_tokens: usize,
    shifted_tokens: usize,
    heal_layer_tokens: usize,
    accuracy_preservation_bound: f64,
) -> CostComparison {
    let avg_ctx_full = (total_tokens as f64) * 0.5;
    let kv_per_tok = model.kv_bytes_per_token();

    // 1. Cold Prefill: recomputes every token from scratch and writes all KV.
    let cold_flops = model.prefill_flops(total_tokens, avg_ctx_full);
    let cold_bytes = (total_tokens as f64 * kv_per_tok).round() as u64;
    let cold_prefill = StrategyMetrics {
        recomputed_tokens_effective: total_tokens as f64,
        reused_tokens: 0,
        total_flops: cold_flops,
        kv_bytes_transferred: cold_bytes,
        accuracy_bound: 1.0,
    };

    // 2. Naive Prefix Cache: reuses only exact prefix; recomputes entire remainder after first mutation.
    let naive_recompute = total_tokens.saturating_sub(prefix_reused_tokens);
    let naive_avg_ctx = prefix_reused_tokens as f64 + (naive_recompute as f64) * 0.5;
    let naive_flops = model.prefill_flops(naive_recompute, naive_avg_ctx);
    // Reads prefix KV + writes recomputed KV.
    let naive_bytes = ((prefix_reused_tokens + naive_recompute) as f64 * kv_per_tok).round() as u64;
    let naive_prefix_cache = StrategyMetrics {
        recomputed_tokens_effective: naive_recompute as f64,
        reused_tokens: prefix_reused_tokens,
        total_flops: naive_flops,
        kv_bytes_transferred: naive_bytes,
        accuracy_bound: 1.0,
    };

    // 3. Adaptive KV Repair:
    //    - Reuses prefix + shifted suffix blocks
    //    - Recomputes only mutated/inserted spans (all layers)
    //    - Applies cheap NEON RoPE shift on shifted suffix keys
    //    - Recomputes only boundary halo tokens on sensitive target layers
    let avg_ctx_repair = (total_tokens as f64) * 0.5;
    let span_recompute_flops = model.prefill_flops(recomputed_tokens, avg_ctx_repair);
    let rope_flops = model.rope_shift_flops(shifted_tokens);
    let heal_flops = model.prefill_flops_per_layer(heal_layer_tokens, avg_ctx_repair);
    let adaptive_flops = span_recompute_flops + rope_flops + heal_flops;

    let effective_heal_tokens = if model.num_layers > 0 {
        heal_layer_tokens as f64 / model.num_layers as f64
    } else {
        0.0
    };
    let effective_recomputed = recomputed_tokens as f64 + effective_heal_tokens;
    let reused_total = prefix_reused_tokens + suffix_reused_tokens;

    // Bytes transferred: read prefix + read/write shifted suffix + write recomputed spans + partial heal layers.
    let heal_bytes = if model.num_layers > 0 {
        (heal_layer_tokens as f64 / model.num_layers as f64) * kv_per_tok
    } else {
        0.0
    };
    let adaptive_bytes = ((prefix_reused_tokens + recomputed_tokens + suffix_reused_tokens) as f64
        * kv_per_tok
        + heal_bytes)
        .round() as u64;

    let adaptive_kv_repair = StrategyMetrics {
        recomputed_tokens_effective: effective_recomputed,
        reused_tokens: reused_total,
        total_flops: adaptive_flops,
        kv_bytes_transferred: adaptive_bytes,
        accuracy_bound: accuracy_preservation_bound.clamp(0.0, 1.0),
    };

    let flops_saved_vs_cold = (cold_flops - adaptive_flops).max(0.0);
    let flops_saved_vs_naive = (naive_flops - adaptive_flops).max(0.0);
    let flops_reduction_vs_cold_pct = if cold_flops > 0.0 {
        (flops_saved_vs_cold / cold_flops * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };
    let flops_reduction_vs_naive_pct = if naive_flops > 0.0 {
        (flops_saved_vs_naive / naive_flops * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };

    let eff_recomp_ceil = effective_recomputed.ceil() as usize;
    let redundant_tokens_eliminated_vs_cold = total_tokens.saturating_sub(eff_recomp_ceil);
    let redundant_tokens_eliminated_vs_naive = naive_recompute.saturating_sub(eff_recomp_ceil);

    CostComparison {
        cold_prefill,
        naive_prefix_cache,
        adaptive_kv_repair,
        flops_saved_vs_cold,
        flops_saved_vs_naive,
        flops_reduction_vs_cold_pct,
        flops_reduction_vs_naive_pct,
        redundant_tokens_eliminated_vs_cold,
        redundant_tokens_eliminated_vs_naive,
        accuracy_preservation_bound: accuracy_preservation_bound.clamp(0.0, 1.0),
    }
}
