//! Hardware probing for Yttrium: NVML GPU discovery, Windows physical P-core
//! topology, RAM/commit-charge snapshot, and a fast RAM read-bandwidth probe.

use nvml_wrapper::Nvml;
use nvml_wrapper::enum_wrappers::device::{Clock, PcieUtilCounter, TemperatureSensor};
use serde::{Deserialize, Serialize};
use std::time::Instant;
use thiserror::Error;

/// Errors emitted by hardware discovery.
#[derive(Debug, Error)]
pub enum HwError {
    #[error("no supported NVIDIA GPU detected")]
    NoSupportedGpu,
    #[error(
        "unsupported CUDA compute capability sm_{major}{minor} (supported: sm_75, sm_80, sm_86, sm_89, sm_120)"
    )]
    UnsupportedArchitecture { major: u32, minor: u32 },
    #[error("hardware probe failed: {0}")]
    ProbeFailed(String),
}

/// Active PCIe link generation and lane width.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PcieLink {
    pub generation: u8,
    pub width: u8,
}

impl PcieLink {
    /// Theoretical unidirectional payload bandwidth in GB/s (approximate).
    pub fn theoretical_gb_s(self) -> f32 {
        let per_lane = match self.generation {
            1 => 0.25,
            2 => 0.50,
            3 => 0.985,
            4 => 1.969,
            5 => 3.938,
            _ => 0.0,
        };
        per_lane * f32::from(self.width)
    }
}

/// Static and memory metadata for a single NVIDIA GPU.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuInfo {
    pub index: u32,
    pub name: String,
    pub compute_major: u32,
    pub compute_minor: u32,
    pub vram_total_mib: u64,
    pub vram_free_mib: u64,
    pub pcie_link: PcieLink,
    pub pcie_max_link: PcieLink,
    pub driver_version: String,
}

impl GpuInfo {
    /// Returns true if the GPU matches PolyStrata CUDA 13 target architectures
    /// (`sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_120`).
    pub fn is_supported_target(&self) -> bool {
        matches!(
            (self.compute_major, self.compute_minor),
            (7, 5) | (8, 0) | (8, 6) | (8, 9) | (12, 0)
        )
    }

    /// Returns the compute capability formatted as `sm_XX` (e.g. `sm_86`).
    pub fn arch_tag(&self) -> String {
        format!("sm_{}{}", self.compute_major, self.compute_minor)
    }
}

/// Dynamic GPU telemetry sampled via NVML.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GpuDynamicStats {
    pub temperature_c: u32,
    pub power_w: f32,
    pub graphics_clock_mhz: u32,
    pub memory_clock_mhz: u32,
    pub gpu_util_pct: u32,
    pub mem_ctrl_util_pct: u32,
    pub pcie_tx_kb_s: u32,
    pub pcie_rx_kb_s: u32,
    pub vram_used_mib: u64,
    pub vram_free_mib: u64,
}

/// CPU topology focused on pinning MoE expert threads to physical P-cores.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CpuTopology {
    pub brand: String,
    pub physical_cores: usize,
    pub logical_processors: usize,
    pub p_core_count: usize,
    pub e_core_count: usize,
    pub has_avx2: bool,
    pub has_avx512: bool,
    /// Bitmask selecting physical performance cores only (e.g. `0x5555` on an 8-core SMT CPU).
    pub physical_core_mask: u64,
}

/// Host memory snapshot used by the planner and commit-charge guard.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MemorySnapshot {
    pub ram_total_mib: u64,
    pub ram_available_mib: u64,
    pub commit_limit_mib: u64,
    pub commit_used_mib: u64,
}

impl MemorySnapshot {
    /// Available virtual commit headroom in MiB before hitting OS pagefile pressure.
    pub fn commit_available_mib(self) -> u64 {
        self.commit_limit_mib.saturating_sub(self.commit_used_mib)
    }
}

/// Complete hardware profile consumed by `yttrium-planner`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub gpu: GpuInfo,
    pub cpu: CpuTopology,
    pub memory: MemorySnapshot,
    /// Measured host-RAM sequential read bandwidth (GB/s).
    pub measured_ram_bw_gb_s: Option<f32>,
    /// Measured PCIe H2D transfer bandwidth (GB/s), populated by CUDA micro-bench.
    pub measured_pcie_h2d_gb_s: Option<f32>,
}

/// Initializes NVML trying the default loader and standard Windows driver paths.
pub fn init_nvml() -> Result<Nvml, HwError> {
    if let Ok(nvml) = Nvml::init() {
        return Ok(nvml);
    }
    #[cfg(windows)]
    {
        let candidates = [
            std::env::var("ProgramW6432")
                .map(|p| format!("{p}\\NVIDIA Corporation\\NVSMI\\nvml.dll"))
                .unwrap_or_default(),
            r"C:\Windows\System32\nvml.dll".to_string(),
        ];
        for path in candidates.iter().filter(|s| !s.is_empty()) {
            if std::path::Path::new(path).is_file()
                && let Ok(nvml) = Nvml::builder().lib_path(path.as_ref()).init()
            {
                return Ok(nvml);
            }
        }
    }
    Err(HwError::ProbeFailed(
        "failed to load NVML library (ensure NVIDIA driver is installed)".to_string(),
    ))
}

/// Queries static and memory info for GPU `index` via NVML.
pub fn probe_gpu(index: u32) -> Result<GpuInfo, HwError> {
    let nvml = init_nvml()?;
    let device = nvml
        .device_by_index(index)
        .map_err(|e| HwError::ProbeFailed(format!("NVML device {index}: {e}")))?;

    let name = device
        .name()
        .map_err(|e| HwError::ProbeFailed(format!("NVML name: {e}")))?;
    let cc = device
        .cuda_compute_capability()
        .map_err(|e| HwError::ProbeFailed(format!("NVML compute capability: {e}")))?;
    let mem = device
        .memory_info()
        .map_err(|e| HwError::ProbeFailed(format!("NVML memory_info: {e}")))?;
    let driver_version = nvml
        .sys_driver_version()
        .unwrap_or_else(|_| "unknown".to_string());

    let pcie_gen = device.current_pcie_link_gen().unwrap_or(0) as u8;
    let pcie_width = device.current_pcie_link_width().unwrap_or(0) as u8;
    let max_gen = device.max_pcie_link_gen().unwrap_or(pcie_gen.into()) as u8;
    let max_width = device.max_pcie_link_width().unwrap_or(pcie_width.into()) as u8;

    Ok(GpuInfo {
        index,
        name,
        compute_major: cc.major as u32,
        compute_minor: cc.minor as u32,
        vram_total_mib: mem.total / (1024 * 1024),
        vram_free_mib: mem.free / (1024 * 1024),
        pcie_link: PcieLink {
            generation: pcie_gen,
            width: pcie_width,
        },
        pcie_max_link: PcieLink {
            generation: max_gen,
            width: max_width,
        },
        driver_version,
    })
}

/// Samples dynamic telemetry (thermals, power, clocks, utilization, PCIe) for GPU `index`.
pub fn sample_gpu_dynamic(nvml: &Nvml, index: u32) -> Result<GpuDynamicStats, HwError> {
    let device = nvml
        .device_by_index(index)
        .map_err(|e| HwError::ProbeFailed(format!("NVML device {index}: {e}")))?;
    let mem = device
        .memory_info()
        .map_err(|e| HwError::ProbeFailed(format!("NVML memory_info: {e}")))?;
    let util = device.utilization_rates().ok();
    Ok(GpuDynamicStats {
        temperature_c: device.temperature(TemperatureSensor::Gpu).unwrap_or(0),
        power_w: device
            .power_usage()
            .map(|mw| mw as f32 / 1000.0)
            .unwrap_or(0.0),
        graphics_clock_mhz: device.clock_info(Clock::Graphics).unwrap_or(0),
        memory_clock_mhz: device.clock_info(Clock::Memory).unwrap_or(0),
        gpu_util_pct: util.as_ref().map(|u| u.gpu).unwrap_or(0),
        mem_ctrl_util_pct: util.as_ref().map(|u| u.memory).unwrap_or(0),
        pcie_tx_kb_s: device.pcie_throughput(PcieUtilCounter::Send).unwrap_or(0),
        pcie_rx_kb_s: device
            .pcie_throughput(PcieUtilCounter::Receive)
            .unwrap_or(0),
        vram_used_mib: mem.used / (1024 * 1024),
        vram_free_mib: mem.free / (1024 * 1024),
    })
}

/// Probes host CPU topology (physical P-cores vs SMT siblings and E-cores) and SIMD features.
pub fn probe_cpu() -> CpuTopology {
    let brand = read_cpu_brand();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let has_avx2 = false;

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let has_avx512 = std::arch::is_x86_feature_detected!("avx512f");
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let has_avx512 = false;

    #[cfg(windows)]
    {
        if let Some((physical, logical, p_cores, e_cores, mask)) = windows_cpu_topology() {
            return CpuTopology {
                brand,
                physical_cores: physical,
                logical_processors: logical,
                p_core_count: p_cores,
                e_core_count: e_cores,
                has_avx2,
                has_avx512,
                physical_core_mask: mask,
            };
        }
    }

    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    CpuTopology {
        brand,
        physical_cores: logical,
        logical_processors: logical,
        p_core_count: logical,
        e_core_count: 0,
        has_avx2,
        has_avx512,
        physical_core_mask: if logical >= 64 {
            u64::MAX
        } else {
            (1u64 << logical) - 1
        },
    }
}

/// Computes a physical P-core mask from `(efficiency_class, group_mask)` pairs.
///
/// On hybrid Intel CPUs (12th–14th gen), higher `EfficiencyClass` denotes P-cores;
/// we prefer P-cores when building the default pinning mask for MoE expert threads.
pub fn compute_physical_p_core_mask(cores: &[(u8, u64)]) -> (usize, usize, usize, u64) {
    let total = cores.len();
    let max_eff = cores.iter().map(|(e, _)| *e).max().unwrap_or(0);
    let mut p_cores = 0usize;
    let mut e_cores = 0usize;
    let mut mask = 0u64;
    for &(eff, core_mask) in cores {
        if eff == max_eff {
            p_cores += 1;
            if core_mask != 0 {
                let first_logical = core_mask.trailing_zeros();
                if first_logical < 64 {
                    mask |= 1u64 << first_logical;
                }
            }
        } else {
            e_cores += 1;
        }
    }
    (total, p_cores, e_cores, mask)
}

#[cfg(windows)]
fn windows_cpu_topology() -> Option<(usize, usize, usize, usize, u64)> {
    use windows_sys::Win32::System::SystemInformation::{
        GetLogicalProcessorInformationEx, RelationProcessorCore,
        SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
    };

    let mut needed: u32 = 0;
    unsafe {
        GetLogicalProcessorInformationEx(RelationProcessorCore, std::ptr::null_mut(), &mut needed);
    }
    if needed == 0 {
        return None;
    }

    let mut buf = vec![0u8; needed as usize];
    let ok = unsafe {
        GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            buf.as_mut_ptr()
                .cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(),
            &mut needed,
        )
    };
    if ok == 0 {
        return None;
    }

    let mut offset = 0usize;
    let mut cores = Vec::new();
    let mut logical = 0usize;
    while offset + 8 <= needed as usize {
        let info = unsafe {
            &*(buf
                .as_ptr()
                .add(offset)
                .cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>())
        };
        let entry_size = info.Size as usize;
        if entry_size < 8 || offset + entry_size > needed as usize {
            break;
        }
        if info.Relationship == RelationProcessorCore {
            let proc = unsafe { &info.Anonymous.Processor };
            let eff = proc.EfficiencyClass;
            if proc.GroupCount > 0 {
                let group = &proc.GroupMask[0];
                if group.Group == 0 {
                    let gmask = group.Mask as u64;
                    logical += gmask.count_ones() as usize;
                    cores.push((eff, gmask));
                }
            }
        }
        offset += entry_size;
    }

    if cores.is_empty() {
        return None;
    }
    let (physical, p_cores, e_cores, mask) = compute_physical_p_core_mask(&cores);
    Some((physical, logical, p_cores, e_cores, mask))
}

#[cfg(target_arch = "x86_64")]
fn read_cpu_brand() -> String {
    let mut out = [0u8; 48];
    for i in 0..3u32 {
        let res = std::arch::x86_64::__cpuid(0x8000_0002 + i);
        let base = (i as usize) * 16;
        out[base..base + 4].copy_from_slice(&res.eax.to_le_bytes());
        out[base + 4..base + 8].copy_from_slice(&res.ebx.to_le_bytes());
        out[base + 8..base + 12].copy_from_slice(&res.ecx.to_le_bytes());
        out[base + 12..base + 16].copy_from_slice(&res.edx.to_le_bytes());
    }
    String::from_utf8_lossy(&out)
        .trim_end_matches('\0')
        .trim()
        .to_string()
}

#[cfg(not(any(target_arch = "x86_64")))]
fn read_cpu_brand() -> String {
    std::env::consts::ARCH.to_string()
}

/// Probes host RAM and Windows virtual commit-charge headroom.
pub fn probe_memory() -> Result<MemorySnapshot, HwError> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::ProcessStatus::{
            GetPerformanceInfo, PERFORMANCE_INFORMATION,
        };
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

        let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 {
            return Err(HwError::ProbeFailed(
                "GlobalMemoryStatusEx failed".to_string(),
            ));
        }

        let mut perf: PERFORMANCE_INFORMATION = unsafe { std::mem::zeroed() };
        perf.cb = std::mem::size_of::<PERFORMANCE_INFORMATION>() as u32;
        let (commit_limit_mib, commit_used_mib) =
            if unsafe { GetPerformanceInfo(&mut perf, perf.cb) } != 0 {
                let page_size = perf.PageSize as u64;
                (
                    (perf.CommitLimit as u64 * page_size) / (1024 * 1024),
                    (perf.CommitTotal as u64 * page_size) / (1024 * 1024),
                )
            } else {
                (
                    status.ullTotalPageFile / (1024 * 1024),
                    status
                        .ullTotalPageFile
                        .saturating_sub(status.ullAvailPageFile)
                        / (1024 * 1024),
                )
            };

        Ok(MemorySnapshot {
            ram_total_mib: status.ullTotalPhys / (1024 * 1024),
            ram_available_mib: status.ullAvailPhys / (1024 * 1024),
            commit_limit_mib,
            commit_used_mib,
        })
    }

    #[cfg(not(windows))]
    Err(HwError::ProbeFailed(
        "probe_memory is currently only implemented on Windows".to_string(),
    ))
}

/// Runs a short multi-threaded sequential read bandwidth micro-benchmark (~1-2 s).
pub fn measure_ram_bandwidth_gb_s(threads: usize) -> f32 {
    let threads = threads.clamp(1, 16);
    let total_bytes: usize = 512 * 1024 * 1024;
    let chunk_bytes = total_bytes / threads;
    let passes = 4usize;

    let buf = vec![0xA5u8; total_bytes];
    let start = Instant::now();
    std::thread::scope(|s| {
        for t in 0..threads {
            let slice = &buf[t * chunk_bytes..(t + 1) * chunk_bytes];
            s.spawn(move || {
                let mut acc = 0u64;
                let words = slice.chunks_exact(8);
                for _ in 0..passes {
                    for w in words.clone() {
                        acc = acc.wrapping_add(u64::from_ne_bytes(w.try_into().unwrap()));
                    }
                }
                std::hint::black_box(acc);
            });
        }
    });
    let elapsed = start.elapsed().as_secs_f64();
    if elapsed <= 0.0 {
        return 0.0;
    }
    ((total_bytes * passes) as f64 / elapsed / 1e9) as f32
}

/// Performs a complete hardware probe on GPU `gpu_index`.
pub fn probe_hardware(gpu_index: u32, run_microbench: bool) -> Result<HardwareProfile, HwError> {
    let gpu = probe_gpu(gpu_index)?;
    let cpu = probe_cpu();
    let memory = probe_memory()?;
    let measured_ram_bw_gb_s = if run_microbench {
        Some(measure_ram_bandwidth_gb_s(cpu.p_core_count.max(1)))
    } else {
        None
    };
    Ok(HardwareProfile {
        gpu,
        cpu,
        memory,
        measured_ram_bw_gb_s,
        measured_pcie_h2d_gb_s: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supported_cuda_targets_include_turing_through_blackwell() {
        let rtx3070 = GpuInfo {
            index: 0,
            name: "NVIDIA GeForce RTX 3070".to_string(),
            compute_major: 8,
            compute_minor: 6,
            vram_total_mib: 8192,
            vram_free_mib: 7200,
            pcie_link: PcieLink {
                generation: 4,
                width: 16,
            },
            pcie_max_link: PcieLink {
                generation: 4,
                width: 16,
            },
            driver_version: "621.47".to_string(),
        };
        assert!(rtx3070.is_supported_target());
        assert_eq!(rtx3070.arch_tag(), "sm_86");
        assert!((rtx3070.pcie_link.theoretical_gb_s() - 31.50).abs() < 0.2);

        let blackwell = GpuInfo {
            compute_major: 12,
            compute_minor: 0,
            ..rtx3070.clone()
        };
        assert!(blackwell.is_supported_target());

        let pascal = GpuInfo {
            compute_major: 6,
            compute_minor: 1,
            ..rtx3070
        };
        assert!(!pascal.is_supported_target());
    }

    #[test]
    fn physical_core_mask_handles_smt_and_hybrid_p_cores() {
        // 8-core / 16-thread SMT layout -> 0x5555
        let smt_8: Vec<(u8, u64)> = (0..8).map(|i| (0, 0b11u64 << (i * 2))).collect();
        let (total, p, e, mask) = compute_physical_p_core_mask(&smt_8);
        assert_eq!((total, p, e, mask), (8, 8, 0, 0x5555));

        // Hybrid: 2 P-cores (eff=1, SMT) + 2 E-cores (eff=0, single thread)
        let hybrid = vec![(1, 0b000011), (1, 0b001100), (0, 0b010000), (0, 0b100000)];
        let (total, p, e, mask) = compute_physical_p_core_mask(&hybrid);
        assert_eq!((total, p, e, mask), (4, 2, 2, 0b000101));
    }
}
