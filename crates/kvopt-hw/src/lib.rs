//! `kvopt-hw`: Hardware-aware resource probing and unified-memory KV-cache allocation.
//!
//! This crate provides:
//! 1. [`probe`] — Real macOS (`sysctl` / `vm_stat`) and Linux (`/proc/meminfo`, `/proc/cpuinfo`)
//!    hardware probing with deterministic presets and overrides for reproducible benchmarking.
//! 2. [`allocator`] — Unified-memory contention modeling (L1 DRAM vs. L2 Direct-I/O NVMe budgets,
//!    I/O & SIMD thread sizing, async prefetch depth) and a deterministic Pareto distortion-rate
//!    water-filling / knapsack allocator that assigns each KV block/layer its optimal storage tier
//!    and KVVault codec precision under strict memory, latency, and accuracy-loss ceilings.

pub mod allocator;
pub mod probe;

pub use allocator::{
    allocate_blocks, plan_resources, AllocationConstraints, AllocatorConfig, BlockAllocationPlan,
    BlockAssignment, BlockDemand, CodecPrecision, ModelSpec, ResourcePlan, StorageTier,
};
pub use probe::{probe_hardware, HardwareProfile, MemoryPressure};
