//! Structured context segment representation.

use crate::hash::{estimate_tokens, fnv1a_64, hash_combine};

/// Structural role of a context segment within an LLM prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SegmentRole {
    System,
    ToolOutput,
    RagChunk,
    ConversationTurn,
    CodeBlock,
    Query,
}

impl SegmentRole {
    /// Stable numeric discriminant for deterministic hashing.
    #[inline]
    pub fn tag(self) -> u64 {
        match self {
            SegmentRole::System => 1,
            SegmentRole::ToolOutput => 2,
            SegmentRole::RagChunk => 3,
            SegmentRole::ConversationTurn => 4,
            SegmentRole::CodeBlock => 5,
            SegmentRole::Query => 6,
        }
    }

    /// Default structural salience weight in `[0.0, 1.0]`.
    #[inline]
    pub fn default_weight(self) -> f64 {
        match self {
            SegmentRole::Query => 1.00,
            SegmentRole::System => 0.95,
            SegmentRole::CodeBlock => 0.78,
            SegmentRole::RagChunk => 0.68,
            SegmentRole::ConversationTurn => 0.62,
            SegmentRole::ToolOutput => 0.55,
        }
    }
}

/// A discrete, structured unit of prompt context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextSegment {
    /// Unique identifier for this segment (e.g., `"sys-0"`, `"rag-4"`).
    pub id: String,
    /// Structural role in the prompt.
    pub role: SegmentRole,
    /// Raw text payload of the segment.
    pub content: String,
    /// Pinned segments are always retained when budget permits (highest priority).
    pub pinned: bool,
    /// Attention-sink flag (e.g., leading system prompt tokens anchored for attention stability).
    pub is_sink: bool,
    /// Token count (user-provided or deterministically estimated).
    pub token_count: usize,
    /// Byte offset in the original uncompacted prompt.
    pub byte_offset: usize,
    /// Deterministic 64-bit content hash (role-independent for cross-role exact dedup).
    pub content_hash: u64,
    /// Deterministic 64-bit hash combining role and content.
    pub scoped_hash: u64,
    /// Original positional index in the prompt (used for recency & prefix-preserving order).
    pub original_index: usize,
}

impl ContextSegment {
    /// Creates a new `ContextSegment` with auto-computed token estimate and content hash.
    pub fn new(id: impl Into<String>, role: SegmentRole, content: impl Into<String>) -> Self {
        let content = content.into();
        let content_hash = fnv1a_64(content.as_bytes());
        let scoped_hash = hash_combine(content_hash, role.tag());
        let token_count = estimate_tokens(&content);
        let is_sink = role == SegmentRole::System;
        let pinned = role == SegmentRole::Query;
        Self {
            id: id.into(),
            role,
            content,
            pinned,
            is_sink,
            token_count,
            byte_offset: 0,
            content_hash,
            scoped_hash,
            original_index: 0,
        }
    }

    pub fn with_pinned(mut self, pinned: bool) -> Self {
        self.pinned = pinned;
        self
    }

    pub fn with_sink(mut self, is_sink: bool) -> Self {
        self.is_sink = is_sink;
        self
    }

    pub fn with_token_count(mut self, token_count: usize) -> Self {
        self.token_count = token_count;
        self
    }

    pub fn with_byte_offset(mut self, byte_offset: usize) -> Self {
        self.byte_offset = byte_offset;
        self
    }

    pub fn with_original_index(mut self, original_index: usize) -> Self {
        self.original_index = original_index;
        self
    }
}
