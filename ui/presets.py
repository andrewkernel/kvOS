"""Built-in interactive workload presets for the KVOpt Speed Lab & Context Visualizer."""

from __future__ import annotations

from typing import Any


def _est_tokens(text: str) -> int:
    """Fast deterministic token estimator (~4 chars/token) for UI previews."""
    if not text:
        return 0
    return max(1, round(len(text) / 4.0))


def _seg(
    seg_id: str,
    role: str,
    title: str,
    text: str,
    *,
    pinned: bool = False,
    is_sink: bool = False,
    turn: int = 0,
    tokens: int | None = None,
) -> dict[str, Any]:
    return {
        "id": seg_id,
        "role": role,
        "title": title,
        "text": text,
        "pinned": pinned,
        "is_sink": is_sink,
        "turn": turn,
        "tokens": tokens if tokens is not None else _est_tokens(text),
    }


def build_presets() -> list[dict[str, Any]]:
    """Return 4 rich built-in interactive presets demonstrating KVOpt's core capabilities."""

    # ------------------------------------------------------------------
    # Preset 1: RAG Mid-Context Edit (Signature Adaptive KV Repair demo)
    # ------------------------------------------------------------------
    rag_sys = (
        "You are KVOpt-Architect, a senior systems engineer auditing distributed storage "
        "and LLM inference engines. Answer concisely, factually, and cite exact constants "
        "from the retrieved technical specification below."
    )
    rag_chunk_a = (
        "### Architecture Spec: Tiered KV-Cache Storage\n"
        "KVVault implements a two-tier cache hierarchy: L1 DRAM slab pool backed by L2 Direct-I/O "
        "NVMe storage (F_NOCACHE on macOS arm64, O_DIRECT on Linux). Every NVMe slot is 4096-byte "
        "aligned with a 128-byte 64-byte-aligned SlotHeader bearing magic bytes KVVLT001 and a "
        "XXH3 checksum. Eviction follows a leaf-first LRU PrefixIndex so shared system prefixes stay hot."
    )
    rag_chunk_b_old = (
        "### Draft Spec v1 (Outdated): Quantization Codec\n"
        "Version 1 stored raw FP16 tensors uncompressed on NVMe with 1.0x storage ratio and "
        "required synchronous write-through on every decode step, causing tail-latency spikes "
        "under unified memory pressure."
    )
    rag_chunk_b_new = (
        "### Updated Spec v2 (Edited Mid-Context): ARM64 NEON Quantization & Repair\n"
        "Version 2 introduces ARM64 NEON symmetric INT8 quantization (group size 32, 3.56x-3.66x "
        "NVMe compression, KL divergence 4.6e-6 nats) plus asynchronous write-behind I/O threads. "
        "When a mid-context RAG document is replaced and shifts suffix token positions by delta_pos, "
        "KVOpt applies in-place NEON RoPE phase rotation (kvopt_rope_shift_f32 at 101.8 GB/s) to "
        "reuse shifted suffix KV blocks and selectively heals boundary layers via a narrow halo window, "
        "preserving 0.9999 attention cosine similarity while avoiding 90%+ of prefill FLOPs."
    )
    rag_chunk_dup = (
        "### Duplicate Retrieval Mirror: Tiered KV-Cache Storage\n"
        "KVVault implements a two-tier cache hierarchy: L1 DRAM slab pool backed by L2 Direct-I/O "
        "NVMe storage (F_NOCACHE on macOS arm64, O_DIRECT on Linux). Every NVMe slot is 4096-byte "
        "aligned with a 128-byte 64-byte-aligned SlotHeader bearing magic bytes KVVLT001 and a "
        "XXH3 checksum. Eviction follows a leaf-first LRU PrefixIndex so shared system prefixes stay hot."
    )
    rag_boilerplate = (
        "### Healthcheck Log (Boilerplate)\n"
        + "status=ok heartbeat=alive worker=idle queue_depth=0 latency_ms=0.1\n" * 18
    )
    rag_suffix_code = (
        "### Reference C ABI: include/kvopt_ffi.h\n"
        "```c\n"
        "int32_t kvopt_rope_shift_f32(\n"
        "    float* keys, size_t seq_len, size_t num_heads, size_t head_dim,\n"
        "    int32_t delta_pos, float rope_theta, int32_t layout);\n"
        "int32_t kvopt_kv_drift_metrics_f32(\n"
        "    const float* orig, const float* repaired, size_t n,\n"
        "    KvOptDriftMetrics* out_metrics);\n"
        "int32_t kvopt_attention_output_f32(\n"
        "    const float* q, const float* k, const float* v,\n"
        "    size_t seq_len, size_t head_dim, float* out);\n"
        "```\n"
        "All kernels maintain <1e-6 FP32 parity against exact scalar reference implementations "
        "and round-trip invertibility: shift(+delta) followed by shift(-delta) equals identity."
    )
    rag_suffix_bench = (
        "### Verified Benchmark Telemetry (Apple M5 arm64)\n"
        "- Cold Prefill vs KVOpt Adaptive Repair: 90.0%-99.1% FLOPs saved on mid-context edits.\n"
        "- Attention Fidelity: 0.999898 cosine similarity vs exact recompute (vs 0.9324 unshifted).\n"
        "- NVMe INT8 Compression: 3.66x storage reduction (4.90 MiB vs 17.44 MiB FP16 payload).\n"
        "- Unified-Memory Allocator: dynamically shrinks L1 DRAM under 16 GiB contention and "
        "leans on Direct-I/O NVMe with async write-behind."
    )
    rag_query = (
        "Summarize the v2 quantization ratio, the NEON RoPE shift throughput, and the exact "
        "attention cosine similarity achieved after a mid-context RAG edit."
    )

    preset_rag = {
        "id": "rag-mid-edit",
        "name": "RAG Mid-Context Edit",
        "description": (
            "Replaces a mid-prompt RAG document (+128 tok shift) while keeping prefix & suffix "
            "intact — triggering SimHash dedup, NEON RoPE shift reuse, and boundary halo healing."
        ),
        "badge": "Adaptive KV Repair",
        "query": rag_query,
        "budget": 900,
        "mode": "deterministic",
        "model_profile": "14b",
        "prev_segments": [
            _seg("sys-prompt", "system", "System Prompt (Sink)", rag_sys, pinned=True, is_sink=True, turn=0, tokens=128),
            _seg("rag-storage", "rag", "RAG: Tiered Storage Spec", rag_chunk_a, turn=1, tokens=256),
            _seg("rag-codec-v1", "rag", "RAG: Quantization v1 (Old)", rag_chunk_b_old, turn=1, tokens=128),
            _seg("rag-storage-dup", "rag", "RAG: Duplicate Mirror", rag_chunk_dup, turn=1, tokens=256),
            _seg("tool-heartbeat", "tool", "Tool: Heartbeat Noise", rag_boilerplate, turn=1, tokens=256),
            _seg("code-ffi", "code", "Code: kvopt_ffi.h ABI", rag_suffix_code, turn=2, tokens=256),
            _seg("rag-bench", "rag", "RAG: Verified Telemetry", rag_suffix_bench, turn=2, tokens=256),
        ],
        "segments": [
            _seg("sys-prompt", "system", "System Prompt (Sink)", rag_sys, pinned=True, is_sink=True, turn=0, tokens=128),
            _seg("rag-storage", "rag", "RAG: Tiered Storage Spec", rag_chunk_a, turn=1, tokens=256),
            _seg("rag-codec-v2", "rag", "RAG: NEON Codec v2 (Edited +128 tok)", rag_chunk_b_new, turn=3, tokens=256),
            _seg("rag-storage-dup", "rag", "RAG: Duplicate Mirror", rag_chunk_dup, turn=1, tokens=256),
            _seg("tool-heartbeat", "tool", "Tool: Heartbeat Noise", rag_boilerplate, turn=1, tokens=256),
            _seg("code-ffi", "code", "Code: kvopt_ffi.h ABI", rag_suffix_code, turn=2, tokens=256),
            _seg("rag-bench", "rag", "RAG: Verified Telemetry", rag_suffix_bench, turn=2, tokens=256),
        ],
    }

    # ------------------------------------------------------------------
    # Preset 2: Multi-Turn Coding Agent
    # ------------------------------------------------------------------
    code_sys = (
        "You are an autonomous Rust/C++ coding agent debugging a lock-free ring buffer and "
        "allocator. Give exact root-cause analysis and a minimal, safe code fix."
    )
    code_file_main = (
        "### File: crates/kvopt-hw/src/allocator.rs\n"
        "```rust\n"
        "pub fn plan_resources(hw: &HardwareProfile, model: &ModelSpec, cfg: &AllocatorConfig) -> ResourcePlan {\n"
        "    let working_set = model.weight_bytes + model.estimated_activation_working_set_bytes();\n"
        "    let headroom = hw.available_ram_bytes.saturating_sub(working_set + os_reserve);\n"
        "    let contention = hw.is_unified_memory && headroom < cfg.min_comfortable_headroom_bytes;\n"
        "    let l1_dram = if contention { headroom / 4 } else { (headroom / 2).min(cfg.max_dram_bytes) };\n"
        "    // Under unified-memory contention, prefer INT8 + Direct I/O NVMe spill\n"
        "    ResourcePlan { l1_dram_budget_bytes: l1_dram, unified_memory_contention: contention, .. }\n"
        "}\n"
        "```"
    )
    code_old_test_fail = (
        "### Turn 1 Cargo Test Failure\n"
        "FAILED: test_unified_memory_16gb_contention\n"
        "assertion failed: plan.l1_dram_budget_bytes <= 256 * MIB\n"
        "  left: 536870912 (512 MiB)\n"
        "  right: 268435456 (256 MiB)\n"
        "Cause: When headroom is 2.0 GiB on a 16 GiB M5 running a 14B Q4 model, `headroom / 4` "
        "still allocates 512 MiB L1 DRAM which competes with Metal GPU command buffers."
    )
    code_new_patch = (
        "### Turn 2 Candidate Patch (Edited)\n"
        "```rust\n"
        "let l1_dram = if contention {\n"
        "    (headroom / 8).clamp(64 * MIB, 256 * MIB)\n"
        "} else {\n"
        "    (headroom / 2).min(cfg.max_dram_bytes)\n"
        "};\n"
        "```\n"
        "Also force `use_direct_io = true` and `default_codec = Codec::Int8Symmetric` whenever "
        "`unified_memory_contention` is true so page-cache bloat cannot evict Metal weights."
    )
    code_build_noise = (
        "### Cargo Verbose Build Log (Low-Salience Noise)\n"
        + "   Compiling libc v0.2.159\n   Compiling cfg-if v1.0.0\n   Compiling cc v1.1.30\n" * 14
    )
    code_test_suite = (
        "### File: crates/kvopt-hw/tests/allocator_tests.rs\n"
        "```rust\n"
        "#[test]\n"
        "fn test_unified_memory_16gb_contention() {\n"
        "    let hw = HardwareProfile::mock_apple_m5_16gb();\n"
        "    let plan = plan_resources(&hw, &ModelSpec::qwen_14b_q4(), &AllocatorConfig::default());\n"
        "    assert!(plan.unified_memory_contention);\n"
        "    assert!(plan.l1_dram_budget_bytes <= 256 * MIB);\n"
        "    assert!(plan.use_direct_io);\n"
        "}\n"
        "```"
    )
    code_query = (
        "Does the Turn 2 candidate patch satisfy test_unified_memory_16gb_contention and prevent "
        "Metal GPU memory pressure? Explain briefly."
    )

    preset_coding = {
        "id": "multi-turn-coding",
        "name": "Multi-Turn Coding Agent",
        "description": (
            "Agentic Rust debugging session where a mid-history failure log is updated with a "
            "candidate patch while verbose cargo build output is pruned."
        ),
        "badge": "Agentic Coding",
        "query": code_query,
        "budget": 850,
        "mode": "deterministic",
        "model_profile": "14b",
        "prev_segments": [
            _seg("sys-coder", "system", "System: Rust Agent", code_sys, pinned=True, is_sink=True, turn=0, tokens=128),
            _seg("code-allocator", "code", "Code: allocator.rs", code_file_main, turn=1, tokens=256),
            _seg("tool-fail-t1", "tool", "Tool: Turn 1 Test Failure", code_old_test_fail, turn=1, tokens=192),
            _seg("tool-cargo-log", "tool", "Tool: Verbose Cargo Log", code_build_noise, turn=1, tokens=320),
            _seg("code-tests", "code", "Code: allocator_tests.rs", code_test_suite, turn=2, tokens=256),
        ],
        "segments": [
            _seg("sys-coder", "system", "System: Rust Agent", code_sys, pinned=True, is_sink=True, turn=0, tokens=128),
            _seg("code-allocator", "code", "Code: allocator.rs", code_file_main, turn=1, tokens=256),
            _seg("code-patch-t2", "code", "Code: Turn 2 Candidate Patch", code_new_patch, turn=3, tokens=256),
            _seg("tool-cargo-log", "tool", "Tool: Verbose Cargo Log", code_build_noise, turn=1, tokens=320),
            _seg("code-tests", "code", "Code: allocator_tests.rs", code_test_suite, turn=2, tokens=256),
        ],
    }

    # ------------------------------------------------------------------
    # Preset 3: Needle-in-Haystack 4K
    # ------------------------------------------------------------------
    nih_sys = (
        "You are a precision forensic auditor. Extract the exact codename, telemetry token, "
        "and release gate ID from the audit notes buried in the document corpus below. "
        "Respond in 3 concise bullet points."
    )
    nih_filler_1 = (
        "### Archive Section 01: Quarterly Capacity Review\n"
        "Routine rack utilization remained between 41% and 48% across Zone A and Zone B. "
        "Cooling loops operated within nominal thermal envelopes with zero fan replacements. "
        "Standard firmware patches were scheduled during the Sunday maintenance window. " * 6
    )
    nih_needle_1 = (
        "### Archive Section 02: Storage Audit\n"
        "[AUDIT-NOTE-01] Cluster codename: HELIOS-9. Verified 4096-byte Direct I/O alignment "
        "(F_NOCACHE) on Apple Silicon NVMe with zero kernel page-cache amplification."
    )
    nih_filler_2 = (
        "### Archive Section 03: Network Inventory\n"
        "Switch fabric ports 1 through 48 reported clean CRC counters and stable 25GbE link "
        "negotiation. Optical transceivers passed quarterly DOM power checks without warnings. " * 6
    )
    nih_needle_2 = (
        "### Archive Section 04: Latency Audit\n"
        "[AUDIT-NOTE-02] Telemetry token: KV-2026-ALPHA-7741. Measured NVMe reload p50 latency: "
        "14.59 ms under F_NOCACHE Direct I/O with async prefetch threads."
    )
    nih_filler_3 = (
        "### Archive Section 05: Backup Rotation\n"
        "Weekly cold snapshots completed on schedule and replicated to archival object buckets. "
        "Retention policies remain unchanged at 90 days for staging and 365 days for production. " * 6
    )
    nih_needle_3 = (
        "### Archive Section 06: Release Verification\n"
        "[AUDIT-NOTE-03] Release gate ID: TITAN-404. Build tag: v0.2.0-m5-verified. "
        "All 288 kv-cache-bench requests passed exact logit verification."
    )
    nih_query = (
        "List the exact cluster codename, telemetry token, and release gate ID from the "
        "AUDIT-NOTE entries."
    )

    nih_prev = [
        _seg("sys-nih", "system", "System: Forensic Auditor", nih_sys, pinned=True, is_sink=True, turn=0, tokens=128),
        _seg("haystack-1", "rag", "Haystack: Capacity Review", nih_filler_1, turn=1, tokens=512),
        _seg("needle-1", "rag", "Needle 1: HELIOS-9", nih_needle_1, turn=1, tokens=192),
        _seg("haystack-2", "rag", "Haystack: Network Inventory", nih_filler_2, turn=1, tokens=512),
        _seg("needle-2", "rag", "Needle 2: KV-2026-ALPHA-7741", nih_needle_2, turn=1, tokens=192),
        _seg("haystack-3", "rag", "Haystack: Backup Rotation", nih_filler_3, turn=1, tokens=512),
        _seg("needle-3", "rag", "Needle 3: TITAN-404", nih_needle_3, turn=1, tokens=192),
    ]
    nih_curr = list(nih_prev)
    nih_curr[3] = _seg(
        "haystack-2-ext",
        "rag",
        "Haystack: Network Inventory (Appended)",
        nih_filler_2 + " Additional BGP peer audit confirmed 0 route flaps over 30 days.",
        turn=2,
        tokens=576,
    )

    preset_nih = {
        "id": "needle-haystack-4k",
        "name": "Needle-in-Haystack 4K",
        "description": (
            "Preserves all 3 high-salience AUDIT-NOTE needles under a tight token budget while "
            "pruning 1,500+ tokens of low-relevance filler."
        ),
        "badge": "Salience Recall",
        "query": nih_query,
        "budget": 800,
        "mode": "deterministic",
        "model_profile": "14b",
        "prev_segments": nih_prev,
        "segments": nih_curr,
    }

    # ------------------------------------------------------------------
    # Preset 4: Redundant Tool-Output Compaction
    # ------------------------------------------------------------------
    tool_sys = (
        "You are an SRE incident responder analyzing repetitive microservice logs and duplicate "
        "metrics dumps. Identify the single failing service and root cause concisely."
    )
    tool_dump_1 = (
        "### Prometheus Scrape #1 (12:01:00)\n"
        "service=auth-gateway status=200 p99_ms=11.4 cpu=22% mem=410MB\n"
        "service=billing-api status=200 p99_ms=18.2 cpu=19% mem=380MB\n"
        "service=kv-router status=200 p99_ms=6.1 cpu=14% mem=290MB\n" * 4
    )
    tool_dump_dup1 = (
        "### Prometheus Scrape #2 (12:01:15 — Near Duplicate)\n"
        "service=auth-gateway status=200 p99_ms=11.4 cpu=22% mem=410MB\n"
        "service=billing-api status=200 p99_ms=18.2 cpu=19% mem=380MB\n"
        "service=kv-router status=200 p99_ms=6.1 cpu=14% mem=290MB\n" * 4
    )
    tool_dump_dup2 = (
        "### Prometheus Scrape #3 (12:01:30 — Near Duplicate)\n"
        "service=auth-gateway status=200 p99_ms=11.4 cpu=22% mem=410MB\n"
        "service=billing-api status=200 p99_ms=18.2 cpu=19% mem=380MB\n"
        "service=kv-router status=200 p99_ms=6.1 cpu=14% mem=290MB\n" * 4
    )
    tool_incident = (
        "### Critical Alert: checkout-worker OOM\n"
        "ERROR [12:01:42Z] service=checkout-worker pod=checkout-7f9b exited with code 137 (OOMKilled). "
        "Root cause: unbounded JSON deserialization buffer grew to 4.2 GiB on malformed webhook batch "
        "ID WH-99182. Fix: cap request body size at 8 MiB and enable streaming parser."
    )
    tool_ok_spam = (
        "### Kubernetes Probe Stream\n"
        + "livenessProbe=PASS readinessProbe=PASS startupProbe=PASS\n" * 24
    )
    tool_query = (
        "Which service failed, what was the exit code and webhook batch ID, and what is the recommended fix?"
    )

    preset_tool = {
        "id": "tool-compaction",
        "name": "Redundant Tool-Output Compaction",
        "description": (
            "Eliminates duplicate Prometheus scrapes via 64-bit SimHash and prunes repetitive "
            "Kubernetes probe spam while keeping the critical OOMKilled alert."
        ),
        "badge": "SimHash Dedup",
        "query": tool_query,
        "budget": 600,
        "mode": "deterministic",
        "model_profile": "8b",
        "prev_segments": [
            _seg("sys-sre", "system", "System: SRE Responder", tool_sys, pinned=True, is_sink=True, turn=0, tokens=128),
            _seg("tool-prom-1", "tool", "Tool: Prometheus #1", tool_dump_1, turn=1, tokens=256),
            _seg("tool-prom-2", "tool", "Tool: Prometheus #2 (Dup)", tool_dump_dup1, turn=1, tokens=256),
            _seg("tool-k8s-spam", "tool", "Tool: K8s Probe Spam", tool_ok_spam, turn=1, tokens=320),
        ],
        "segments": [
            _seg("sys-sre", "system", "System: SRE Responder", tool_sys, pinned=True, is_sink=True, turn=0, tokens=128),
            _seg("tool-prom-1", "tool", "Tool: Prometheus #1", tool_dump_1, turn=1, tokens=256),
            _seg("tool-prom-2", "tool", "Tool: Prometheus #2 (Dup)", tool_dump_dup1, turn=1, tokens=256),
            _seg("tool-prom-3", "tool", "Tool: Prometheus #3 (Dup)", tool_dump_dup2, turn=2, tokens=256),
            _seg("tool-incident", "tool", "Tool: Critical OOM Alert", tool_incident, turn=3, tokens=192),
            _seg("tool-k8s-spam", "tool", "Tool: K8s Probe Spam", tool_ok_spam, turn=1, tokens=320),
        ],
    }

    return [preset_rag, preset_coding, preset_nih, preset_tool]
