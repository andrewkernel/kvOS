//! Cached KV block descriptors for adaptive repair planning.

/// Metadata describing a contiguous block of cached KV tokens.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockDescriptor {
    /// Unique block identifier (e.g., KVVault cache key).
    pub block_id: u64,
    /// Deterministic 64-bit content hash of the tokens in this block.
    pub content_hash: u64,
    /// Starting token position in the prompt sequence.
    pub pos_start: usize,
    /// Number of tokens in this block.
    pub token_len: usize,
    /// Per-layer attention sensitivity weights in `[0.0, 1.0]`.
    /// Higher values indicate layers with stronger cross-token semantic coupling
    /// (typically early/middle layers) that benefit most from boundary healing.
    /// If empty, the planner assumes a standard sensitivity profile.
    pub layer_sensitivity: Vec<f32>,
    /// True if this block contains attention-sink tokens (e.g. initial system tokens).
    pub is_sink: bool,
}

impl BlockDescriptor {
    /// Creates a new `BlockDescriptor` with empty (default) per-layer sensitivity.
    pub fn new(block_id: u64, content_hash: u64, pos_start: usize, token_len: usize) -> Self {
        Self {
            block_id,
            content_hash,
            pos_start,
            token_len,
            layer_sensitivity: Vec::new(),
            is_sink: pos_start == 0,
        }
    }

    pub fn with_layer_sensitivity(mut self, layer_sensitivity: Vec<f32>) -> Self {
        self.layer_sensitivity = layer_sensitivity;
        self
    }

    pub fn with_sink(mut self, is_sink: bool) -> Self {
        self.is_sink = is_sink;
        self
    }

    /// Exclusive end token position (`pos_start + token_len`).
    #[inline]
    pub fn pos_end(&self) -> usize {
        self.pos_start + self.token_len
    }

    /// Returns effective sensitivity for layer `l` out of `num_layers`.
    ///
    /// When `layer_sensitivity` is not explicitly provided, uses a realistic
    /// transformer layer sensitivity curve where early/middle semantic-mixing
    /// layers have higher cross-position coupling than deep refinement layers.
    pub fn sensitivity_for_layer(&self, layer: usize, num_layers: usize) -> f64 {
        if let Some(&s) = self.layer_sensitivity.get(layer) {
            return (s as f64).clamp(0.0, 1.0);
        }
        if num_layers <= 1 {
            return 0.7;
        }
        // Smooth bell-like profile peaking in early-mid layers (~25-40% depth),
        // tapering in late layers. Deterministic and analytical.
        let depth = layer as f64 / (num_layers - 1) as f64;
        let peak = 0.30;
        let dist = depth - peak;
        let val = 0.35 + 0.65 * (-((dist * dist) / 0.12)).exp();
        val.clamp(0.0, 1.0)
    }
}
