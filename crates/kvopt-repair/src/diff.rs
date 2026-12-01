//! Block-level exact prefix matching and LCS diff alignment.

use crate::block::BlockDescriptor;

/// Result of aligning a `new` block sequence against a `prev` cached block sequence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockAlignment {
    /// Number of leading blocks that match identically in content, length, and position.
    pub exact_prefix_blocks: usize,
    /// For each index `j` in `0..new_blocks.len()`, `Some(i)` if `new_blocks[j]`
    /// is aligned to reusable cached block `prev_blocks[i]`, or `None` if it must
    /// be recomputed.
    pub new_to_prev: Vec<Option<usize>>,
    /// Number of blocks in `prev` that were deleted or mutated (not reused).
    pub deleted_or_mutated_prev_blocks: usize,
}

#[inline]
fn blocks_match_content(a: &BlockDescriptor, b: &BlockDescriptor) -> bool {
    a.content_hash == b.content_hash && a.token_len == b.token_len
}

/// Computes a deterministic block-level alignment between `prev` and `new`:
/// 1. Finds the longest exact prefix (same content_hash, token_len, and pos_start).
/// 2. Runs longest common subsequence (LCS) weighted by token length on the
///    remaining slices `prev[prefix..]` and `new[prefix..]` so maximum reusable
///    suffix tokens are preserved.
pub fn align_blocks(prev: &[BlockDescriptor], new: &[BlockDescriptor]) -> BlockAlignment {
    let mut prefix = 0usize;
    let min_len = prev.len().min(new.len());
    while prefix < min_len
        && blocks_match_content(&prev[prefix], &new[prefix])
        && prev[prefix].pos_start == new[prefix].pos_start
    {
        prefix += 1;
    }

    let mut new_to_prev = vec![None; new.len()];
    for i in 0..prefix {
        new_to_prev[i] = Some(i);
    }

    let rem_prev = &prev[prefix..];
    let rem_new = &new[prefix..];
    let m = rem_prev.len();
    let n = rem_new.len();

    if m > 0 && n > 0 {
        // Token-weighted LCS DP table: maximizes total reused tokens in the suffix.
        let width = n + 1;
        let mut dp = vec![0usize; (m + 1) * width];

        for i in (0..m).rev() {
            for j in (0..n).rev() {
                let mut best = dp[(i + 1) * width + j].max(dp[i * width + (j + 1)]);
                if blocks_match_content(&rem_prev[i], &rem_new[j]) {
                    let take = rem_new[j].token_len.max(1) + dp[(i + 1) * width + (j + 1)];
                    if take > best {
                        best = take;
                    }
                }
                dp[i * width + j] = best;
            }
        }

        // Deterministic forward backtrack preferring earlier matches on ties.
        let mut i = 0usize;
        let mut j = 0usize;
        while i < m && j < n {
            if blocks_match_content(&rem_prev[i], &rem_new[j])
                && dp[i * width + j] == rem_new[j].token_len.max(1) + dp[(i + 1) * width + (j + 1)]
            {
                new_to_prev[prefix + j] = Some(prefix + i);
                i += 1;
                j += 1;
            } else if dp[(i + 1) * width + j] >= dp[i * width + (j + 1)] {
                i += 1;
            } else {
                j += 1;
            }
        }
    }

    let matched_prev_count = new_to_prev.iter().filter(|x| x.is_some()).count();
    let deleted_or_mutated_prev_blocks = prev.len().saturating_sub(matched_prev_count);

    BlockAlignment {
        exact_prefix_blocks: prefix,
        new_to_prev,
        deleted_or_mutated_prev_blocks,
    }
}
