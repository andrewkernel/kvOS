//! Deterministic hashing and lightweight tokenization utilities.
//!
//! All functions in this module are 100% deterministic and bit-reproducible
//! across platforms and runs (no randomized hash seeds).

/// 64-bit FNV-1a hash (deterministic across runs and architectures).
#[inline]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0100_0000_01b3;
    let mut hash = FNV_OFFSET;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Mix a secondary integer into a 64-bit hash deterministically.
#[inline]
pub fn hash_combine(h1: u64, h2: u64) -> u64 {
    let mut x = h1 ^ h2.wrapping_add(0x9e37_79b9_7f4a_7c15).wrapping_add(h1 << 6).wrapping_add(h1 >> 2);
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Tokenizes text into lowercased alphanumeric/underscore terms.
pub fn tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            for lc in ch.to_lowercase() {
                current.push(lc);
            }
        } else if !current.is_empty() {
            tokens.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

/// Deterministic LLM token count estimator (~BPE subword approximation).
///
/// Estimates tokens from character length and word boundaries without
/// requiring an external tokenizer vocabulary. Always returns at least 1
/// for non-empty text and 0 for empty text.
pub fn estimate_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let words = text.split_whitespace().count();
    let char_est = (text.len() + 3) / 4;
    let word_est = (words * 13 + 9) / 10;
    char_est.max(word_est).max(1)
}
