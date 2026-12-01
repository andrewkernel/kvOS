//! Hardware probe for macOS (`sysctl` / `vm_stat`), Linux (`/proc`), and deterministic mock profiles.

use std::fmt;

/// Host memory pressure state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryPressure {
    /// Ample free/reclaimable memory; no OS pressure.
    Normal,
    /// Elevated memory pressure; OS may reclaim caches or compress pages.
    Warning,
    /// Critical memory pressure; aggressive paging/Jetsam risk.
    Critical,
}

impl fmt::Display for MemoryPressure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MemoryPressure::Normal => write!(f, "Normal"),
            MemoryPressure::Warning => write!(f, "Warning"),
            MemoryPressure::Critical => write!(f, "Critical"),
        }
    }
}

/// Complete hardware profile used by the KV-cache resource allocator.
#[derive(Debug, Clone, PartialEq)]
pub struct HardwareProfile {
    /// Operating system identifier (e.g. `"macos"`, `"linux"`).
    pub os: String,
    /// CPU architecture (e.g. `"aarch64"`, `"x86_64"`).
    pub arch: String,
    /// Human-readable CPU brand string (e.g. `"Apple M5"`).
    pub cpu_brand: String,
    /// True if running on Apple Silicon (M-series ARM64).
    pub is_apple_silicon: bool,
    /// True if CPU and GPU share a single unified physical memory pool.
    pub is_unified_memory: bool,
    /// Total physical RAM in bytes.
    pub total_ram_bytes: u64,
    /// Estimated available/reclaimable RAM in bytes (free + inactive + speculative + purgeable on macOS).
    pub available_ram_bytes: u64,
    /// Strictly free (unallocated) RAM in bytes.
    pub free_ram_bytes: u64,
    /// Wired/non-pageable kernel & GPU RAM in bytes.
    pub wired_ram_bytes: u64,
    /// RAM currently occupied by the OS memory compressor in bytes.
    pub compressed_ram_bytes: u64,
    /// Current OS memory pressure level.
    pub memory_pressure: MemoryPressure,
    /// Total logical/physical CPU cores available.
    pub total_cores: u32,
    /// Performance core (P-core) count (equals `total_cores` on symmetric CPUs).
    pub p_cores: u32,
    /// Efficiency core (E-core) count (`0` on symmetric CPUs).
    pub e_cores: u32,
    /// L1/coherency cache line size in bytes (128 on Apple Silicon, 64 on x86_64).
    pub cache_line_bytes: u32,
    /// Virtual memory page size in bytes (16384 on Apple Silicon, 4096 on x86_64).
    pub page_size_bytes: u32,
    /// L2 cache size in bytes (per cluster or per core as reported by OS).
    pub l2_cache_bytes: u64,
    /// Estimated peak DRAM / unified memory bandwidth in GB/s.
    pub memory_bandwidth_gbps: f64,
    /// Estimated L2 NVMe Direct-I/O sequential read bandwidth in GB/s.
    pub nvme_read_gbps: f64,
    /// Estimated L2 NVMe Direct-I/O sequential write bandwidth in GB/s.
    pub nvme_write_gbps: f64,
    /// Estimated NVMe Direct-I/O random block read latency in microseconds.
    pub nvme_random_read_us: f64,
}

/// Parsed macOS `vm_stat` page counts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VmStatSnapshot {
    pub page_size_bytes: u64,
    pub free_pages: u64,
    pub active_pages: u64,
    pub inactive_pages: u64,
    pub speculative_pages: u64,
    pub wired_pages: u64,
    pub purgeable_pages: u64,
    pub compressor_pages: u64,
}

impl VmStatSnapshot {
    /// Strictly free bytes.
    pub fn free_bytes(&self) -> u64 {
        self.free_pages.saturating_mul(self.page_size_bytes)
    }

    /// Reclaimable + free bytes available for new allocations without swapping.
    pub fn available_bytes(&self) -> u64 {
        self.free_pages
            .saturating_add(self.inactive_pages)
            .saturating_add(self.speculative_pages)
            .saturating_add(self.purgeable_pages)
            .saturating_mul(self.page_size_bytes)
    }

    /// Wired (pinned) bytes.
    pub fn wired_bytes(&self) -> u64 {
        self.wired_pages.saturating_mul(self.page_size_bytes)
    }

    /// Bytes occupied by the macOS VM compressor.
    pub fn compressed_bytes(&self) -> u64 {
        self.compressor_pages.saturating_mul(self.page_size_bytes)
    }
}

impl HardwareProfile {
    /// Deterministic preset representing a 16 GiB Apple M5 MacBook Pro (unified memory).
    pub fn apple_m5_16gb() -> Self {
        const GIB: u64 = 1024 * 1024 * 1024;
        Self {
            os: "macos".to_string(),
            arch: "aarch64".to_string(),
            cpu_brand: "Apple M5".to_string(),
            is_apple_silicon: true,
            is_unified_memory: true,
            total_ram_bytes: 16 * GIB,
            available_ram_bytes: 12 * GIB + 512 * 1024 * 1024, // 12.5 GiB available
            free_ram_bytes: 7 * GIB,
            wired_ram_bytes: 2 * GIB + 512 * 1024 * 1024,
            compressed_ram_bytes: GIB,
            memory_pressure: MemoryPressure::Normal,
            total_cores: 10,
            p_cores: 4,
            e_cores: 6,
            cache_line_bytes: 128,
            page_size_bytes: 16384,
            l2_cache_bytes: 6 * 1024 * 1024,
            memory_bandwidth_gbps: 153.6,
            nvme_read_gbps: 6.2,
            nvme_write_gbps: 5.0,
            nvme_random_read_us: 55.0,
        }
    }

    /// Deterministic preset representing a 64 GiB high-memory workstation (e.g., Apple Max/Ultra or Linux server).
    pub fn workstation_64gb() -> Self {
        const GIB: u64 = 1024 * 1024 * 1024;
        Self {
            os: "linux".to_string(),
            arch: "x86_64".to_string(),
            cpu_brand: "Workstation 64GiB (16C)".to_string(),
            is_apple_silicon: false,
            is_unified_memory: false,
            total_ram_bytes: 64 * GIB,
            available_ram_bytes: 52 * GIB,
            free_ram_bytes: 40 * GIB,
            wired_ram_bytes: 6 * GIB,
            compressed_ram_bytes: 0,
            memory_pressure: MemoryPressure::Normal,
            total_cores: 16,
            p_cores: 16,
            e_cores: 0,
            cache_line_bytes: 64,
            page_size_bytes: 4096,
            l2_cache_bytes: 16 * 1024 * 1024,
            memory_bandwidth_gbps: 102.4,
            nvme_read_gbps: 7.0,
            nvme_write_gbps: 6.0,
            nvme_random_read_us: 45.0,
        }
    }

    /// Deterministic override helper: set total RAM in GiB (clamps `available_ram_bytes` if needed).
    pub fn with_total_ram_gib(mut self, gib: f64) -> Self {
        let bytes = (gib.max(0.5) * 1024.0 * 1024.0 * 1024.0) as u64;
        self.total_ram_bytes = bytes;
        if self.available_ram_bytes > bytes {
            self.available_ram_bytes = bytes;
        }
        self
    }

    /// Deterministic override helper: set available RAM in GiB (clamped to `total_ram_bytes`).
    pub fn with_available_ram_gib(mut self, gib: f64) -> Self {
        let bytes = (gib.max(0.0) * 1024.0 * 1024.0 * 1024.0) as u64;
        self.available_ram_bytes = bytes.min(self.total_ram_bytes);
        self
    }

    /// Deterministic override helper: set memory pressure.
    pub fn with_memory_pressure(mut self, pressure: MemoryPressure) -> Self {
        self.memory_pressure = pressure;
        self
    }

    /// Deterministic override helper: set unified-memory mode.
    pub fn with_unified_memory(mut self, unified: bool) -> Self {
        self.is_unified_memory = unified;
        self
    }

    /// Deterministic override helper: set NVMe read/write bandwidth (GB/s) and random read latency (us).
    pub fn with_nvme_profile(mut self, read_gbps: f64, write_gbps: f64, random_read_us: f64) -> Self {
        self.nvme_read_gbps = read_gbps.max(0.1);
        self.nvme_write_gbps = write_gbps.max(0.1);
        self.nvme_random_read_us = random_read_us.max(1.0);
        self
    }

    /// Total RAM in GiB.
    pub fn total_ram_gib(&self) -> f64 {
        self.total_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    /// Available RAM in GiB.
    pub fn available_ram_gib(&self) -> f64 {
        self.available_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    }
}

/// Probe the live host machine's hardware capabilities.
///
/// - On macOS: queries `sysctl` and `vm_stat` for real physical memory, VM pressure, P/E core
///   topology, cache line size, page size, and Apple Silicon unified-memory/NVMe profiles.
/// - On Linux: reads `/proc/meminfo`, `/proc/cpuinfo`, and `/sys` cache topology.
/// - On other platforms: returns conservative defaults based on `std::thread::available_parallelism`.
pub fn probe_hardware() -> HardwareProfile {
    #[cfg(target_os = "macos")]
    {
        probe_macos()
    }
    #[cfg(target_os = "linux")]
    {
        probe_linux()
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        probe_fallback()
    }
}

/// Parse macOS `vm_stat` text output into a structured [`VmStatSnapshot`].
pub fn parse_vm_stat(output: &str, default_page_size: u64) -> VmStatSnapshot {
    let mut snap = VmStatSnapshot {
        page_size_bytes: default_page_size.max(4096),
        ..VmStatSnapshot::default()
    };

    for line in output.lines() {
        let trimmed = line.trim();
        if trimmed.contains("page size of ") {
            if let Some(after) = trimmed.split("page size of ").nth(1) {
                if let Some(num_str) = after.split_whitespace().next() {
                    if let Ok(ps) = num_str.parse::<u64>() {
                        if ps >= 4096 {
                            snap.page_size_bytes = ps;
                        }
                    }
                }
            }
            continue;
        }

        if let Some((key, val)) = trimmed.split_once(':') {
            let num = val
                .trim()
                .trim_end_matches('.')
                .parse::<u64>()
                .unwrap_or(0);
            match key.trim() {
                "Pages free" => snap.free_pages = num,
                "Pages active" => snap.active_pages = num,
                "Pages inactive" => snap.inactive_pages = num,
                "Pages speculative" => snap.speculative_pages = num,
                "Pages wired down" => snap.wired_pages = num,
                "Pages purgeable" => snap.purgeable_pages = num,
                "Pages occupied by compressor" => snap.compressor_pages = num,
                _ => {}
            }
        }
    }

    snap
}

/// Parse Linux `/proc/meminfo` into `(total_bytes, available_bytes, free_bytes)`.
pub fn parse_proc_meminfo(output: &str) -> (u64, u64, u64) {
    let mut total_kib = 0u64;
    let mut avail_kib = 0u64;
    let mut free_kib = 0u64;
    let mut buffers_kib = 0u64;
    let mut cached_kib = 0u64;

    for line in output.lines() {
        if let Some((key, rest)) = line.split_once(':') {
            let val_kib = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            match key.trim() {
                "MemTotal" => total_kib = val_kib,
                "MemAvailable" => avail_kib = val_kib,
                "MemFree" => free_kib = val_kib,
                "Buffers" => buffers_kib = val_kib,
                "Cached" => cached_kib = val_kib,
                _ => {}
            }
        }
    }

    if avail_kib == 0 {
        avail_kib = free_kib.saturating_add(buffers_kib).saturating_add(cached_kib);
    }

    (
        total_kib.saturating_mul(1024),
        avail_kib.saturating_mul(1024),
        free_kib.saturating_mul(1024),
    )
}

/// Estimate Apple Silicon unified memory bandwidth (GB/s) and internal NVMe bandwidth (read, write, random_us).
fn estimate_apple_silicon_bandwidth(cpu_brand: &str, total_ram_bytes: u64) -> (f64, f64, f64, f64) {
    let brand_lower = cpu_brand.to_ascii_lowercase();
    let is_ultra = brand_lower.contains("ultra");
    let is_max = brand_lower.contains("max");
    let is_pro = brand_lower.contains("pro");

    let mem_bw = if is_ultra {
        800.0
    } else if is_max {
        if brand_lower.contains("m4") || brand_lower.contains("m5") {
            546.0
        } else {
            400.0
        }
    } else if is_pro {
        if brand_lower.contains("m4") || brand_lower.contains("m5") {
            273.0
        } else {
            200.0
        }
    } else if brand_lower.contains("m5") {
        153.6
    } else if brand_lower.contains("m4") {
        120.0
    } else if brand_lower.contains("m3") || brand_lower.contains("m2") {
        100.0
    } else {
        68.25
    };

    // Newer / higher-tier Apple Silicon SSDs have wider NAND channels.
    let (nvme_read, nvme_write, random_us) = if is_max || is_ultra || total_ram_bytes >= 32 * 1024 * 1024 * 1024 {
        (6.8, 5.8, 50.0)
    } else if brand_lower.contains("m4") || brand_lower.contains("m5") {
        (6.2, 5.0, 55.0)
    } else {
        (4.5, 3.8, 65.0)
    };

    (mem_bw, nvme_read, nvme_write, random_us)
}

#[cfg(target_os = "macos")]
fn run_sysctl_string(key: &str) -> Option<String> {
    use std::process::Command;
    let out = Command::new("/usr/sbin/sysctl")
        .args(["-n", key])
        .output()
        .or_else(|_| Command::new("sysctl").args(["-n", key]).output())
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() {
        None
    } else {
        Some(s)
    }
}

#[cfg(target_os = "macos")]
fn run_sysctl_u64(key: &str) -> Option<u64> {
    run_sysctl_string(key)?.parse::<u64>().ok()
}

#[cfg(target_os = "macos")]
fn probe_macos() -> HardwareProfile {
    use std::process::Command;

    let arch = std::env::consts::ARCH.to_string();
    let cpu_brand = run_sysctl_string("machdep.cpu.brand_string")
        .unwrap_or_else(|| format!("macOS {}", arch));
    let is_apple_silicon = arch == "aarch64" || cpu_brand.to_ascii_lowercase().contains("apple");
    let is_unified_memory = is_apple_silicon;

    let total_ram_bytes = run_sysctl_u64("hw.memsize").unwrap_or(16 * 1024 * 1024 * 1024);
    let total_cores = run_sysctl_u64("hw.ncpu")
        .map(|v| v as u32)
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get() as u32)
                .unwrap_or(4)
        });
    let p_cores = run_sysctl_u64("hw.perflevel0.physicalcpu")
        .map(|v| v as u32)
        .unwrap_or(total_cores);
    let e_cores = run_sysctl_u64("hw.perflevel1.physicalcpu")
        .map(|v| v as u32)
        .unwrap_or(0);
    let cache_line_bytes = run_sysctl_u64("hw.cachelinesize")
        .map(|v| v as u32)
        .unwrap_or(if is_apple_silicon { 128 } else { 64 });
    let page_size_bytes = run_sysctl_u64("hw.pagesize")
        .map(|v| v as u32)
        .unwrap_or(if is_apple_silicon { 16384 } else { 4096 });
    let l2_cache_bytes = run_sysctl_u64("hw.l2cachesize").unwrap_or(4 * 1024 * 1024);

    let vm_snap = Command::new("/usr/bin/vm_stat")
        .output()
        .or_else(|_| Command::new("vm_stat").output())
        .ok()
        .filter(|o| o.status.success())
        .map(|o| {
            let text = String::from_utf8_lossy(&o.stdout);
            parse_vm_stat(&text, page_size_bytes as u64)
        })
        .unwrap_or_else(|| VmStatSnapshot {
            page_size_bytes: page_size_bytes as u64,
            free_pages: (total_ram_bytes / 2) / (page_size_bytes as u64),
            ..VmStatSnapshot::default()
        });

    let available_ram_bytes = vm_snap.available_bytes().min(total_ram_bytes);
    let free_ram_bytes = vm_snap.free_bytes().min(total_ram_bytes);
    let wired_ram_bytes = vm_snap.wired_bytes().min(total_ram_bytes);
    let compressed_ram_bytes = vm_snap.compressed_bytes().min(total_ram_bytes);

    let memory_pressure = match run_sysctl_u64("kern.memorystatus_vm_pressure_level") {
        Some(1) => MemoryPressure::Normal,
        Some(2) => MemoryPressure::Warning,
        Some(v) if v >= 4 => MemoryPressure::Critical,
        _ => {
            let avail_ratio = available_ram_bytes as f64 / total_ram_bytes.max(1) as f64;
            if avail_ratio < 0.10 {
                MemoryPressure::Critical
            } else if avail_ratio < 0.20 {
                MemoryPressure::Warning
            } else {
                MemoryPressure::Normal
            }
        }
    };

    let (memory_bandwidth_gbps, nvme_read_gbps, nvme_write_gbps, nvme_random_read_us) =
        if is_apple_silicon {
            estimate_apple_silicon_bandwidth(&cpu_brand, total_ram_bytes)
        } else {
            (51.2, 3.5, 3.0, 80.0)
        };

    HardwareProfile {
        os: "macos".to_string(),
        arch,
        cpu_brand,
        is_apple_silicon,
        is_unified_memory,
        total_ram_bytes,
        available_ram_bytes,
        free_ram_bytes,
        wired_ram_bytes,
        compressed_ram_bytes,
        memory_pressure,
        total_cores,
        p_cores,
        e_cores,
        cache_line_bytes,
        page_size_bytes,
        l2_cache_bytes,
        memory_bandwidth_gbps,
        nvme_read_gbps,
        nvme_write_gbps,
        nvme_random_read_us,
    }
}

#[cfg(target_os = "linux")]
fn probe_linux() -> HardwareProfile {
    use std::fs;

    let arch = std::env::consts::ARCH.to_string();
    let meminfo = fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let (mut total_ram_bytes, mut available_ram_bytes, free_ram_bytes) =
        parse_proc_meminfo(&meminfo);
    if total_ram_bytes == 0 {
        total_ram_bytes = 16 * 1024 * 1024 * 1024;
        available_ram_bytes = 8 * 1024 * 1024 * 1024;
    }

    let cpuinfo = fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let cpu_brand = cpuinfo
        .lines()
        .find_map(|l| {
            let (k, v) = l.split_once(':')?;
            if k.trim() == "model name" || k.trim() == "Model" {
                Some(v.trim().to_string())
            } else {
                None
            }
        })
        .unwrap_or_else(|| format!("Linux {}", arch));

    let total_cores = std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(4);

    let cache_line_bytes = fs::read_to_string(
        "/sys/devices/system/cpu/cpu0/cache/index0/coherency_line_size",
    )
    .ok()
    .and_then(|s| s.trim().parse::<u32>().ok())
    .unwrap_or(64);

    let avail_ratio = available_ram_bytes as f64 / total_ram_bytes.max(1) as f64;
    let memory_pressure = if avail_ratio < 0.10 {
        MemoryPressure::Critical
    } else if avail_ratio < 0.20 {
        MemoryPressure::Warning
    } else {
        MemoryPressure::Normal
    };

    HardwareProfile {
        os: "linux".to_string(),
        arch,
        cpu_brand,
        is_apple_silicon: false,
        is_unified_memory: false,
        total_ram_bytes,
        available_ram_bytes,
        free_ram_bytes,
        wired_ram_bytes: 0,
        compressed_ram_bytes: 0,
        memory_pressure,
        total_cores,
        p_cores: total_cores,
        e_cores: 0,
        cache_line_bytes,
        page_size_bytes: 4096,
        l2_cache_bytes: 8 * 1024 * 1024,
        memory_bandwidth_gbps: 76.8,
        nvme_read_gbps: 5.5,
        nvme_write_gbps: 4.5,
        nvme_random_read_us: 60.0,
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn probe_fallback() -> HardwareProfile {
    let total_cores = std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(4);
    const GIB: u64 = 1024 * 1024 * 1024;
    HardwareProfile {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        cpu_brand: format!("Generic {}", std::env::consts::ARCH),
        is_apple_silicon: false,
        is_unified_memory: false,
        total_ram_bytes: 16 * GIB,
        available_ram_bytes: 10 * GIB,
        free_ram_bytes: 6 * GIB,
        wired_ram_bytes: 2 * GIB,
        compressed_ram_bytes: 0,
        memory_pressure: MemoryPressure::Normal,
        total_cores,
        p_cores: total_cores,
        e_cores: 0,
        cache_line_bytes: 64,
        page_size_bytes: 4096,
        l2_cache_bytes: 4 * 1024 * 1024,
        memory_bandwidth_gbps: 51.2,
        nvme_read_gbps: 3.5,
        nvme_write_gbps: 3.0,
        nvme_random_read_us: 80.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_real_host_hardware_probe() {
        let hw = probe_hardware();
        assert!(hw.total_ram_bytes >= 1024 * 1024 * 1024, "total RAM should be >= 1 GiB");
        assert!(hw.available_ram_bytes <= hw.total_ram_bytes);
        assert!(hw.total_cores >= 1);
        assert!(hw.p_cores >= 1);
        assert!(hw.cache_line_bytes >= 32);
        assert!(hw.page_size_bytes >= 4096);
        assert!(!hw.cpu_brand.is_empty());
        assert!(hw.memory_bandwidth_gbps > 0.0);
        assert!(hw.nvme_read_gbps > 0.0);

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            assert!(hw.is_apple_silicon, "expected Apple Silicon detection on macOS arm64");
            assert!(hw.is_unified_memory, "Apple Silicon should report unified memory");
            assert_eq!(hw.cache_line_bytes, 128);
            assert_eq!(hw.page_size_bytes, 16384);
            assert!(hw.p_cores + hw.e_cores == hw.total_cores);
        }
    }

    #[test]
    fn test_parse_vm_stat_macos_sample() {
        let sample = "\
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                   458099.
Pages active:                                 136949.
Pages inactive:                               120030.
Pages speculative:                             15945.
Pages wired down:                             173533.
Pages purgeable:                                6487.
Pages occupied by compressor:                  90681.
";
        let snap = parse_vm_stat(sample, 4096);
        assert_eq!(snap.page_size_bytes, 16384);
        assert_eq!(snap.free_pages, 458099);
        assert_eq!(snap.inactive_pages, 120030);
        assert_eq!(snap.speculative_pages, 15945);
        assert_eq!(snap.purgeable_pages, 6487);
        assert_eq!(snap.wired_pages, 173533);
        assert_eq!(snap.compressor_pages, 90681);
        assert_eq!(
            snap.available_bytes(),
            (458099 + 120030 + 15945 + 6487) * 16384
        );
    }

    #[test]
    fn test_parse_proc_meminfo_linux_sample() {
        let sample = "\
MemTotal:       65536000 kB
MemFree:        20000000 kB
MemAvailable:   48000000 kB
Buffers:         1000000 kB
Cached:         25000000 kB
";
        let (total, avail, free) = parse_proc_meminfo(sample);
        assert_eq!(total, 65536000 * 1024);
        assert_eq!(avail, 48000000 * 1024);
        assert_eq!(free, 20000000 * 1024);
    }

    #[test]
    fn test_presets_and_overrides() {
        let m5 = HardwareProfile::apple_m5_16gb()
            .with_available_ram_gib(10.0)
            .with_memory_pressure(MemoryPressure::Warning);
        assert!(m5.is_unified_memory);
        assert!((m5.total_ram_gib() - 16.0).abs() < 1e-6);
        assert!((m5.available_ram_gib() - 10.0).abs() < 1e-6);
        assert_eq!(m5.memory_pressure, MemoryPressure::Warning);

        let ws = HardwareProfile::workstation_64gb();
        assert!(!ws.is_unified_memory);
        assert!((ws.total_ram_gib() - 64.0).abs() < 1e-6);
    }
}
