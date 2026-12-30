//! Deterministic PolyStrata (`strata-poly`) execution planner for consumer
//! NVIDIA GPUs (especially 8–12 GB VRAM / <=32 GB RAM).
//!
//! Computes VRAM/WDDM/RAM estimates, resolves high-fidelity exact KV cache strategies
//! (`--kv-block-cache`, `q8_0`, `fp16`, `int8`, `int8k`, `fp8`), lossless embedded MTP
//! speculative drafting with unconditional `--leviathan` rejection sampling, and VRAM
//! hot-expert caching, emitting both `strata-poly` CLI arguments and a ready-to-run
//! PolyStrata `serve/server.py` JSON run config.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::path::Path;
use thiserror::Error;
use yttrium_gguf::{
    ModelArchitecture, MoeTensorMap, is_polystrata_supported_arch, server_arch_key,
    supports_kv_block_cache, supports_q8_kv,
};
use yttrium_hw::HardwareProfile;

/// Default WDDM VRAM safety margin left outside the `strata-poly` VRAM pool.
pub const DEFAULT_VRAM_RESERVE_MIB: u64 = 550;
/// Realistic OS/desktop/compositor VRAM floor after Windows WDDM evicts idle app surfaces.
pub const DEFAULT_DESKTOP_VRAM_FLOOR_MIB: u64 = 650;
/// Baseline CUDA graph / prompt scratch / runtime workspace overhead in MiB.
const RUNTIME_SCRATCH_MIB: u64 = 360;
/// Minimum `--max-context` above which `strata-poly`'s default 4096-block `--kv-block-cache` activates
/// (4096-row ring + 4096*4 block cache + 512*4 bypass = 22,528 rows).
pub const KV_BLOCK_CACHE_MIN_CONTEXT: u32 = 22_528;

/// Planner errors emitted when a model cannot run safely on the detected hardware.
#[derive(Debug, Error)]
pub enum PlanError {
    #[error(
        "architecture '{0}' is not supported by PolyStrata strata-poly (supported MoE architectures: qwen4exp, qwen35moe, qwen3next, clover_moe, inkling2, inkling2_loop, kolibri1, flint, lfm2moe, laguna, gemma4, glm5next/glm5-next, deepseek4, nemochonk)"
    )]
    UnsupportedArchitecture(String),
    #[error(
        "model architecture '{0}' is dense (0 routed experts); PolyStrata strata-poly only runs MoE variants of supported families"
    )]
    UnsupportedDenseModel(String),
    #[error(
        "GGUF stores mismatched quantization types between ffn_gate_exps and ffn_up_exps, which strata-poly refuses at load"
    )]
    MixedGateUpQuantization,
    #[error(
        "insufficient free VRAM: need {needed_mib} MiB (incl. {reserve_mib} MiB reserve), have {free_mib} MiB"
    )]
    InsufficientVram {
        needed_mib: u64,
        reserve_mib: u64,
        free_mib: u64,
    },
    #[error(
        "insufficient system RAM/commit budget: need {needed_mib} MiB, have {available_mib} MiB"
    )]
    InsufficientRam { needed_mib: u64, available_mib: u64 },
}

/// Selectable PolyStrata (`strata-poly`) exact KV cache modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvCacheMode {
    /// Picks the optimal high-fidelity KV mode supported by the model architecture, GPU, and context size.
    Auto,
    /// Native FP16 KV cache in VRAM (`--kv fp16`).
    Fp16,
    /// GGML Q8_0 KV cache in VRAM (`--kv q8_0`).
    Q8_0,
    /// Split INT8 KV cache (`--kv int8`, Gemma 4).
    Int8,
    /// Keys INT8 / Values FP16 (`--kv int8k`, Gemma 4).
    Int8K,
    /// FP8 KV cache (`--kv fp8`, Inkling 2 on SM80+).
    Fp8,
    /// Exact RAM-backed 4-cell KV block cache (`--kv fp16 --kv-block-cache`, Qwen4 >22.5K ctx).
    KvBlockCacheFp16,
    /// Exact RAM-backed 4-cell KV block cache (`--kv q8_0 --kv-block-cache`, Qwen4 >22.5K ctx).
    KvBlockCacheQ8,
}

impl KvCacheMode {
    /// Human-readable short tag for CLI, Markdown tables, and UI badges.
    pub fn label(self) -> &'static str {
        match self {
            KvCacheMode::Auto => "auto",
            KvCacheMode::Fp16 => "fp16",
            KvCacheMode::Q8_0 => "q8_0",
            KvCacheMode::Int8 => "int8",
            KvCacheMode::Int8K => "int8k",
            KvCacheMode::Fp8 => "fp8",
            KvCacheMode::KvBlockCacheFp16 => "kv-block-cache/fp16",
            KvCacheMode::KvBlockCacheQ8 => "kv-block-cache/q8_0",
        }
    }

    /// Returns true if this mode enables exact `--kv-block-cache`.
    pub fn is_kv_block_cache(self) -> bool {
        matches!(
            self,
            KvCacheMode::KvBlockCacheFp16 | KvCacheMode::KvBlockCacheQ8
        )
    }

    fn best_in_vram_for_arch(lower_arch: &str, sm80_plus: bool) -> KvCacheMode {
        if lower_arch == "gemma4" {
            KvCacheMode::Int8
        } else if lower_arch.starts_with("inkling2") {
            if sm80_plus {
                KvCacheMode::Fp8
            } else {
                KvCacheMode::Q8_0
            }
        } else if supports_q8_kv(lower_arch) {
            KvCacheMode::Q8_0
        } else {
            KvCacheMode::Fp16
        }
    }

    /// Resolves `Auto` and sanitizes unsupported modes cleanly for the target model, GPU, and context size.
    pub fn resolve_for_model(
        self,
        arch: &str,
        hw: &HardwareProfile,
        context_size: u32,
    ) -> (KvCacheMode, Option<String>) {
        let sm80_plus = hw.gpu.compute_major >= 8;
        let small_vram = hw.gpu.vram_total_mib <= 12_288;
        let lower = arch.to_ascii_lowercase();

        let requested = match self {
            KvCacheMode::Auto => {
                if supports_kv_block_cache(&lower)
                    && small_vram
                    && context_size > KV_BLOCK_CACHE_MIN_CONTEXT
                {
                    KvCacheMode::KvBlockCacheQ8
                } else {
                    Self::best_in_vram_for_arch(&lower, sm80_plus)
                }
            }
            other => other,
        };

        if requested.is_kv_block_cache() && !supports_kv_block_cache(&lower) {
            let fallback = Self::best_in_vram_for_arch(&lower, sm80_plus);
            return (
                fallback,
                Some(format!(
                    "--kv-block-cache is only supported on qwen4exp (model is '{arch}'); falling back to {}.",
                    fallback.label()
                )),
            );
        }

        if requested.is_kv_block_cache() && context_size <= KV_BLOCK_CACHE_MIN_CONTEXT {
            let fallback = match requested {
                KvCacheMode::KvBlockCacheFp16 => KvCacheMode::Fp16,
                _ => KvCacheMode::Q8_0,
            };
            return (
                fallback,
                Some(format!(
                    "--kv-block-cache requires context > {KV_BLOCK_CACHE_MIN_CONTEXT} tokens (have {context_size}); keeping full {} KV in VRAM.",
                    fallback.label()
                )),
            );
        }

        if requested == KvCacheMode::Q8_0 && !supports_q8_kv(&lower) {
            let fallback = Self::best_in_vram_for_arch(&lower, sm80_plus);
            return (
                fallback,
                Some(format!(
                    "--kv q8_0 is not supported on '{arch}' in strata-poly; falling back to {}.",
                    fallback.label()
                )),
            );
        }

        if matches!(requested, KvCacheMode::Int8 | KvCacheMode::Int8K) && lower != "gemma4" {
            let fallback = Self::best_in_vram_for_arch(&lower, sm80_plus);
            return (
                fallback,
                Some(format!(
                    "--kv {} is Gemma 4 specific (model is '{arch}'); falling back to {}.",
                    requested.label(),
                    fallback.label()
                )),
            );
        }

        if requested == KvCacheMode::Fp8 && (!lower.starts_with("inkling2") || !sm80_plus) {
            let fallback = if lower.starts_with("inkling2") {
                KvCacheMode::Q8_0
            } else {
                Self::best_in_vram_for_arch(&lower, sm80_plus)
            };
            return (
                fallback,
                Some(format!(
                    "--kv fp8 requires Inkling 2 on CUDA SM80+ (have '{arch}' on {}); falling back to {}.",
                    hw.gpu.arch_tag(),
                    fallback.label()
                )),
            );
        }

        (requested, None)
    }

    /// Approximate bytes per element `(K, V)` when KV lives in VRAM.
    pub fn bytes_per_element(self) -> (f64, f64) {
        match self {
            KvCacheMode::Fp16 | KvCacheMode::KvBlockCacheFp16 => (2.0, 2.0),
            KvCacheMode::Q8_0
            | KvCacheMode::Int8
            | KvCacheMode::Fp8
            | KvCacheMode::KvBlockCacheQ8
            | KvCacheMode::Auto => (1.0625, 1.0625),
            KvCacheMode::Int8K => (1.0625, 2.0),
        }
    }
}

/// Selectable PolyStrata speculative drafting modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DraftingMode {
    /// Uses embedded MTP if present in the GGUF, else disables drafting.
    Auto,
    /// Disables speculative drafting (`--no-draft`).
    Off,
    /// Embedded MTP drafter.
    Mtp,
}

impl DraftingMode {
    pub fn as_server_key(self) -> &'static str {
        match self {
            DraftingMode::Off => "off",
            DraftingMode::Auto | DraftingMode::Mtp => "mtp",
        }
    }
}

/// Qwen4 PLE n-gram table memory mapping policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PleMode {
    /// Uses `mmap` when host RAM >= 28 GiB, otherwise `--ple-direct` to save RAM.
    Auto,
    /// Standard OS page-cache mapping (`--ple-mmap`).
    Mmap,
    /// Unbuffered direct SSD row reader (`--ple-direct`, ~100 MiB RAM cache).
    Direct,
}

/// Native reasoning effort level passed to PolyStrata `serve/server.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningEffort {
    Off,
    Low,
    High,
    Xhigh,
}

impl ReasoningEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            ReasoningEffort::Off => "off",
            ReasoningEffort::Low => "low",
            ReasoningEffort::High => "high",
            ReasoningEffort::Xhigh => "xhigh",
        }
    }
}

fn default_true() -> bool {
    true
}

fn default_vram_reserve_mib() -> u64 {
    DEFAULT_VRAM_RESERVE_MIB
}

fn default_desktop_vram_floor_mib() -> u64 {
    DEFAULT_DESKTOP_VRAM_FLOOR_MIB
}

fn default_parallel() -> u32 {
    1
}

fn default_kv_mode() -> KvCacheMode {
    KvCacheMode::Auto
}

fn default_drafting() -> DraftingMode {
    DraftingMode::Auto
}

fn default_ple_mode() -> PleMode {
    PleMode::Auto
}

fn default_reasoning_effort() -> ReasoningEffort {
    ReasoningEffort::Off
}

/// Per-run sampling parameters written into the PolyStrata `server.py` run config.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SamplingConfig {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    #[serde(default)]
    pub presence_penalty: f32,
    pub repeat_penalty: f32,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.80,
            top_k: 20,
            min_p: 0.0,
            presence_penalty: 0.0,
            repeat_penalty: 1.0,
        }
    }
}

/// User-facing per-model PolyStrata profile (`profiles/*.toml`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelProfile {
    pub id: String,
    pub name: String,
    pub gguf_path: String,
    pub context_size: u32,
    #[serde(default = "default_kv_mode")]
    pub kv_mode: KvCacheMode,
    /// Optional exact streaming KV residency (`--kv-resident N`, mutually exclusive with `--kv-block-cache`).
    #[serde(default)]
    pub kv_resident: Option<u32>,
    #[serde(default = "default_drafting")]
    pub drafting: DraftingMode,
    #[serde(default)]
    pub draft_vocab_file: Option<String>,
    #[serde(default = "default_true")]
    pub draft_head_q4: bool,
    #[serde(default = "default_true")]
    pub vram_pool: bool,
    #[serde(default = "default_vram_reserve_mib")]
    pub vram_reserve_mib: u64,
    #[serde(default = "default_true")]
    pub assume_wddm_eviction: bool,
    #[serde(default = "default_desktop_vram_floor_mib")]
    pub desktop_vram_floor_mib: u64,
    #[serde(default)]
    pub strict_vram_guard: bool,
    #[serde(default)]
    pub max_vram_mib: Option<u64>,
    #[serde(default = "default_ple_mode")]
    pub ple_mode: PleMode,
    #[serde(default)]
    pub ple_gguf_path: Option<String>,
    /// Cold expert RAM pool budget in MiB (`Some(-1)` maps all experts, `None` = auto, `Some(N)` caps pool).
    #[serde(default)]
    pub ram_experts_mib: Option<i64>,
    #[serde(default)]
    pub lock_experts: bool,
    #[serde(default)]
    pub expert_profile_path: Option<String>,
    #[serde(default)]
    pub expert_swaps: Option<u32>,
    #[serde(default = "default_true")]
    pub stage_ring: bool,
    #[serde(default = "default_true")]
    pub stage_next: bool,
    #[serde(default)]
    pub conversation_cache_mib: Option<u32>,
    #[serde(default)]
    pub radix_prefix: bool,
    #[serde(default = "default_parallel")]
    pub parallel: u32,
    #[serde(default)]
    pub cpu_threads_override: Option<usize>,
    #[serde(default = "default_reasoning_effort")]
    pub reasoning_effort: ReasoningEffort,
    #[serde(default)]
    pub sampling: Option<SamplingConfig>,
    #[serde(default)]
    pub mmproj_path: Option<String>,
    #[serde(default = "default_true")]
    pub mmproj_cpu_only: bool,
}

impl ModelProfile {
    /// Builds a high-performance default PolyStrata profile for a given GGUF and context size.
    pub fn default_for_model(
        id: String,
        name: String,
        gguf_path: String,
        context_size: u32,
    ) -> Self {
        Self {
            id,
            name,
            gguf_path,
            context_size,
            kv_mode: KvCacheMode::Auto,
            kv_resident: None,
            drafting: DraftingMode::Auto,
            draft_vocab_file: None,
            draft_head_q4: true,
            vram_pool: true,
            vram_reserve_mib: DEFAULT_VRAM_RESERVE_MIB,
            assume_wddm_eviction: true,
            desktop_vram_floor_mib: DEFAULT_DESKTOP_VRAM_FLOOR_MIB,
            strict_vram_guard: false,
            max_vram_mib: None,
            ple_mode: PleMode::Auto,
            ple_gguf_path: None,
            ram_experts_mib: None,
            lock_experts: false,
            expert_profile_path: None,
            expert_swaps: None,
            stage_ring: true,
            stage_next: true,
            conversation_cache_mib: None,
            radix_prefix: false,
            parallel: 1,
            cpu_threads_override: None,
            reasoning_effort: ReasoningEffort::Off,
            sampling: None,
            mmproj_path: None,
            mmproj_cpu_only: true,
        }
    }
}

/// Detailed VRAM allocation estimate for PolyStrata's dynamic VRAM pool.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VramBreakdown {
    pub vram_total_mib: u64,
    pub os_desktop_vram_mib: u64,
    pub nvml_currently_used_mib: u64,
    pub wddm_reclaimable_mib: u64,
    pub dense_trunk_mib: u64,
    pub output_embed_mib: u64,
    pub kv_cache_mib: u64,
    pub draft_overhead_mib: u64,
    pub vision_vram_mib: u64,
    pub runtime_scratch_mib: u64,
    pub estimated_expert_cache_mib: u64,
    pub vram_reserve_mib: u64,
    pub total_mib: u64,
    pub predicted_free_after_load_mib: i64,
}

/// Optional host asset paths supplied by `yttrium-supervisor` when building the run config.
#[derive(Debug, Clone)]
pub struct PolyRunConfigContext<'a> {
    pub engine_binary: &'a Path,
    pub model_path: &'a Path,
    pub terminal_cwd: &'a Path,
    pub tokenizer_dir: &'a Path,
    pub lib_dirs: &'a [String],
    pub log_path: Option<&'a Path>,
    pub model_alias: &'a str,
    pub display_name: &'a str,
    pub gpu_index: u32,
    pub port: u16,
    pub api_key: &'a str,
    pub vision_binary: Option<&'a Path>,
    pub mmproj_path: Option<&'a Path>,
    pub mmproj_cpu_only: bool,
    pub default_expert_profile: Option<&'a Path>,
    pub default_draft_vocab: Option<&'a Path>,
}

/// Concrete PolyStrata (`strata-poly`) launch plan handed to `yttrium-supervisor`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutionPlan {
    pub arch_name: String,
    pub is_moe: bool,
    pub layer_count: u32,
    pub total_experts: u32,
    pub estimated_gpu_experts: u32,
    pub context_size: u32,
    pub resolved_kv_mode: KvCacheMode,
    pub kv_resident: Option<u32>,
    pub resolved_drafting: DraftingMode,
    pub draft_vocab_file: Option<String>,
    pub draft_head_q4: bool,
    pub resolved_ple_mode: PleMode,
    pub ple_gguf_path: Option<String>,
    pub vram_pool: bool,
    pub vram_reserve_mib: u64,
    pub strict_vram_guard: bool,
    pub max_vram_mib: Option<u64>,
    pub resolved_ram_experts_mib: Option<i64>,
    pub lock_experts: bool,
    pub expert_profile_path: Option<String>,
    pub expert_swaps: Option<u32>,
    pub stage_ring: bool,
    pub stage_next: bool,
    pub conversation_cache_mib: Option<u32>,
    pub radix_prefix: bool,
    pub parallel: u32,
    pub cpu_threads: usize,
    pub reasoning_effort: ReasoningEffort,
    pub sampling: Option<SamplingConfig>,
    pub estimated_vram_mib: u64,
    pub estimated_ram_mib: u64,
    pub ram_cold_experts_mib: u64,
    pub ram_ple_mib: u64,
    pub ram_kv_pinned_mib: u64,
    pub vram_breakdown: VramBreakdown,
    pub advisories: Vec<String>,
}

impl ExecutionPlan {
    /// Generates exact CLI arguments for `strata-poly.exe` (without `--serve`, which `server.py` prepends).
    pub fn to_engine_args(
        &self,
        model_path: &str,
        default_expert_profile: Option<&Path>,
        default_draft_vocab: Option<&Path>,
    ) -> Vec<String> {
        let mut args = vec![
            "--model".to_string(),
            model_path.to_string(),
            "--max-context".to_string(),
            self.context_size.to_string(),
            "--threads".to_string(),
            self.cpu_threads.to_string(),
        ];

        if self.vram_pool {
            args.push("--vram-pool".to_string());
        }
        if self.vram_reserve_mib >= 256 {
            args.push("--vram-reserve-mib".to_string());
            args.push(self.vram_reserve_mib.to_string());
        }
        if let Some(cap) = self.max_vram_mib.filter(|&v| v > 0) {
            args.push("--max-vram-mib".to_string());
            args.push(cap.to_string());
        }

        // Exact KV cache & long-context strategy
        match self.resolved_kv_mode {
            KvCacheMode::KvBlockCacheFp16 => {
                args.push("--kv".to_string());
                args.push("fp16".to_string());
                args.push("--kv-block-cache".to_string());
            }
            KvCacheMode::KvBlockCacheQ8 => {
                args.push("--kv".to_string());
                args.push("q8_0".to_string());
                args.push("--kv-block-cache".to_string());
            }
            KvCacheMode::Fp16 => {
                args.push("--kv".to_string());
                args.push("fp16".to_string());
            }
            KvCacheMode::Q8_0 | KvCacheMode::Auto => {
                args.push("--kv".to_string());
                args.push("q8_0".to_string());
            }
            KvCacheMode::Int8 => {
                args.push("--kv".to_string());
                args.push("int8".to_string());
            }
            KvCacheMode::Int8K => {
                args.push("--kv".to_string());
                args.push("int8k".to_string());
            }
            KvCacheMode::Fp8 => {
                args.push("--kv".to_string());
                args.push("fp8".to_string());
            }
        }

        if let Some(res) = self.kv_resident
            && !self.resolved_kv_mode.is_kv_block_cache()
            && matches!(
                self.arch_name.to_ascii_lowercase().as_str(),
                "qwen35moe" | "clover_moe" | "qwen4exp"
            )
        {
            args.push("--kv-resident".to_string());
            args.push(res.to_string());
        }

        // PLE handling (Qwen4)
        if self.arch_name.eq_ignore_ascii_case("qwen4exp") {
            match self.resolved_ple_mode {
                PleMode::Direct => args.push("--ple-direct".to_string()),
                PleMode::Mmap => args.push("--ple-mmap".to_string()),
                PleMode::Auto => {}
            }
            if let Some(ref ple) = self.ple_gguf_path
                && !ple.trim().is_empty()
            {
                args.push("--ple-gguf".to_string());
                args.push(ple.clone());
            }
        }

        // Cold expert RAM management
        if let Some(ram_mib) = self.resolved_ram_experts_mib {
            args.push("--ram-experts-mib".to_string());
            args.push(ram_mib.to_string());
        }
        if self.lock_experts {
            args.push("--lock-experts".to_string());
        }

        // Expert hotness profile
        let profile_arg = self
            .expert_profile_path
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
            .or_else(|| {
                if self.arch_name.eq_ignore_ascii_case("qwen4exp") {
                    default_expert_profile
                        .filter(|p| p.is_file())
                        .map(|p| p.to_string_lossy().into_owned())
                } else {
                    None
                }
            });
        if let Some(ep) = profile_arg {
            args.push("--expert-profile".to_string());
            args.push(ep);
        }
        if let Some(swaps) = self.expert_swaps {
            args.push("--expert-swaps".to_string());
            args.push(swaps.to_string());
        }

        // Speculative drafting (embedded MTP; always pair with lossless --leviathan so API
        // requests with temperature > 0 keep speculative drafting active with zero quality drift).
        match self.resolved_drafting {
            DraftingMode::Off => {
                args.push("--no-draft".to_string());
            }
            DraftingMode::Mtp | DraftingMode::Auto => {}
        }

        if self.resolved_drafting != DraftingMode::Off {
            if self.arch_name.eq_ignore_ascii_case("qwen4exp") {
                let vocab_arg = self
                    .draft_vocab_file
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .map(str::to_string)
                    .or_else(|| {
                        default_draft_vocab
                            .filter(|p| p.is_file())
                            .map(|p| p.to_string_lossy().into_owned())
                    });
                if let Some(vf) = vocab_arg {
                    args.push("--draft-vocab-file".to_string());
                    args.push(vf);
                }
                if self.draft_head_q4 {
                    args.push("--draft-head-q4".to_string());
                }
            }
            args.push("--leviathan".to_string());
        }

        // Double-buffered PCIe prefill staging
        if self.stage_ring {
            args.push("--stage-ring".to_string());
            args.push("1".to_string());
            if self.stage_next {
                args.push("--stage-next".to_string());
                args.push("1".to_string());
            }
        }

        // Conversation / Radix prefix caches
        if let Some(cc_mib) = self.conversation_cache_mib
            && cc_mib > 0
        {
            args.push("--conversation-cache-mib".to_string());
            args.push(cc_mib.to_string());
        }
        if self.radix_prefix {
            args.push("--radix-prefix".to_string());
        }

        if self.parallel > 1 {
            args.push("--batch".to_string());
            args.push(self.parallel.min(16).to_string());
        }

        args
    }

    /// Builds the complete PolyStrata `serve/server.py` JSON run config.
    pub fn to_run_config_json(&self, ctx: &PolyRunConfigContext<'_>) -> Value {
        let engine_args = self.to_engine_args(
            &ctx.model_path.to_string_lossy(),
            ctx.default_expert_profile,
            ctx.default_draft_vocab,
        );
        let mut obj = Map::new();
        obj.insert(
            "exe".to_string(),
            Value::String(ctx.engine_binary.to_string_lossy().into_owned()),
        );
        obj.insert(
            "args".to_string(),
            Value::Array(engine_args.iter().cloned().map(Value::String).collect()),
        );
        obj.insert(
            "args_written".to_string(),
            Value::Array(engine_args.into_iter().map(Value::String).collect()),
        );
        // Pass `--vram-reserve-mib` in `user_args` so `serve/server.py` honors the exact reserve
        // chosen by the user (preventing silent Windows Qwen4 overrides of 512 MiB to 640/960/1280).
        if self.vram_reserve_mib >= 256 {
            obj.insert(
                "user_args".to_string(),
                json!(["--vram-reserve-mib", self.vram_reserve_mib.to_string()]),
            );
        }
        obj.insert(
            "cwd".to_string(),
            Value::String(ctx.terminal_cwd.to_string_lossy().into_owned()),
        );
        obj.insert(
            "tokenizer".to_string(),
            Value::String(ctx.tokenizer_dir.to_string_lossy().into_owned()),
        );
        obj.insert(
            "model_name".to_string(),
            Value::String(ctx.model_alias.to_string()),
        );
        obj.insert(
            "display_name".to_string(),
            Value::String(ctx.display_name.to_string()),
        );
        if let Some(arch_key) = server_arch_key(&self.arch_name) {
            obj.insert("arch".to_string(), Value::String(arch_key.to_string()));
        }
        obj.insert("backend".to_string(), Value::String("cuda".to_string()));
        obj.insert("gpu".to_string(), json!(ctx.gpu_index));
        obj.insert("host".to_string(), Value::String("127.0.0.1".to_string()));
        obj.insert("port".to_string(), json!(ctx.port));
        if !ctx.api_key.is_empty() {
            obj.insert(
                "api_key".to_string(),
                Value::String(ctx.api_key.to_string()),
            );
        }
        obj.insert("open_browser".to_string(), Value::Bool(false));
        obj.insert("strict_model".to_string(), Value::Bool(false));
        obj.insert(
            "lib_dirs".to_string(),
            Value::Array(ctx.lib_dirs.iter().cloned().map(Value::String).collect()),
        );
        if let Some(log) = ctx.log_path {
            obj.insert(
                "log".to_string(),
                Value::String(log.to_string_lossy().into_owned()),
            );
        }
        obj.insert(
            "drafting".to_string(),
            Value::String(self.resolved_drafting.as_server_key().to_string()),
        );
        obj.insert(
            "mtp".to_string(),
            Value::Bool(self.resolved_drafting != DraftingMode::Off),
        );
        obj.insert(
            "reasoning_effort".to_string(),
            Value::String(self.reasoning_effort.as_str().to_string()),
        );
        obj.insert("parallel".to_string(), json!(self.parallel.max(1)));

        if let Some(ref s) = self.sampling {
            obj.insert(
                "sampling".to_string(),
                json!({
                    "temperature": s.temperature,
                    "top_p": s.top_p,
                    "top_k": s.top_k.clamp(0, 64),
                    "min_p": s.min_p,
                    "presence_penalty": s.presence_penalty,
                    "repetition_penalty": s.repeat_penalty,
                }),
            );
        }

        if let (Some(vbin), Some(mmproj)) = (ctx.vision_binary, ctx.mmproj_path)
            && vbin.is_file()
            && mmproj.is_file()
        {
            obj.insert(
                "vision".to_string(),
                json!({
                    "exe": vbin.to_string_lossy(),
                    "mmproj": mmproj.to_string_lossy(),
                    "model": ctx.model_path.to_string_lossy(),
                    "gpu": !ctx.mmproj_cpu_only,
                    "max_tokens": if ctx.mmproj_cpu_only { 300 } else { 1024 },
                    "threads": self.cpu_threads,
                }),
            );
        }

        Value::Object(obj)
    }
}

/// Estimates GPU VRAM and pinned Host RAM consumed by exact KV cache modes.
///
/// Returns `(vram_kv_mib, ram_kv_pinned_mib)`.
pub fn estimate_polystrata_kv_mib(
    gguf: &MoeTensorMap,
    context_size: u32,
    mode: KvCacheMode,
) -> (u64, u64) {
    let effective_kv_layers = if let Some(n) = gguf.kv_layer_count.filter(|&n| n > 0) {
        f64::from(n)
    } else if gguf.arch_name.eq_ignore_ascii_case("nemochonk") {
        // NemoChonk-Nano 40 blocks -> 8 full-MQA attention layers (1/5 of blocks).
        (gguf.layer_count as f64 / 5.0).ceil().max(1.0)
    } else if gguf.arch_name.contains("qwen4") || gguf.arch_name.contains("qwen35") {
        (gguf.layer_count as f64 / 4.0).ceil().max(1.0)
    } else {
        gguf.layer_count.max(1) as f64
    };
    let head_kv = f64::from(if gguf.head_count_kv > 0 {
        gguf.head_count_kv
    } else {
        2
    });
    let k_dim = f64::from(gguf.key_length.max(64));
    let v_dim = f64::from(gguf.value_length.max(64));

    match mode {
        KvCacheMode::KvBlockCacheFp16 | KvCacheMode::KvBlockCacheQ8 => {
            // Fixed ring (45 MiB) + 4096-block cache (~200 MiB) + indexer (~1.3 KB/tok)
            let idx_mib = (f64::from(context_size) * 1.35 / 1024.0).ceil() as u64;
            let vram_mib = 245 + idx_mib;
            let (bk, bv) = mode.bytes_per_element();
            let ram_bytes =
                effective_kv_layers * head_kv * (k_dim * bk + v_dim * bv) * f64::from(context_size);
            (
                vram_mib,
                (ram_bytes * 1.1 / (1024.0 * 1024.0)).ceil() as u64,
            )
        }
        other => {
            let (bk, bv) = other.bytes_per_element();
            // NemoChonk retains a 128-dim FP16 DSA indexer key cache per attention layer.
            let indexer_bytes = if gguf.arch_name.eq_ignore_ascii_case("nemochonk") {
                effective_kv_layers * 128.0 * 2.0 * f64::from(context_size)
            } else {
                0.0
            };
            let bytes =
                effective_kv_layers * head_kv * (k_dim * bk + v_dim * bv) * f64::from(context_size)
                    + indexer_bytes;
            (((bytes * 1.15) / (1024.0 * 1024.0)).ceil() as u64, 0)
        }
    }
}

/// Computes a deterministic, 8 GB-optimized PolyStrata execution plan.
pub fn plan_execution(
    hw: &HardwareProfile,
    gguf: &MoeTensorMap,
    profile: &ModelProfile,
) -> Result<ExecutionPlan, PlanError> {
    if !is_polystrata_supported_arch(&gguf.arch_name) {
        return Err(PlanError::UnsupportedArchitecture(gguf.arch_name.clone()));
    }
    if gguf.classification != ModelArchitecture::Moe {
        return Err(PlanError::UnsupportedDenseModel(gguf.arch_name.clone()));
    }
    if gguf.has_mixed_gate_up_types {
        return Err(PlanError::MixedGateUpQuantization);
    }

    let mut advisories = Vec::new();
    let is_moe = gguf.classification == ModelArchitecture::Moe;
    let small_vram = hw.gpu.vram_total_mib <= 12_288;

    let effective_ctx =
        if gguf.max_context_length > 0 && profile.context_size > gguf.max_context_length {
            advisories.push(format!(
                "Clamped context from {} to model native max_context_length ({}).",
                profile.context_size, gguf.max_context_length
            ));
            gguf.max_context_length
        } else {
            profile.context_size.max(16)
        };

    let (resolved_kv_mode, kv_advisory) =
        profile
            .kv_mode
            .resolve_for_model(&gguf.arch_name, hw, effective_ctx);
    if let Some(msg) = kv_advisory {
        advisories.push(msg);
    }

    let kv_resident = if profile.kv_resident.is_some()
        && !matches!(
            gguf.arch_name.to_ascii_lowercase().as_str(),
            "qwen35moe" | "clover_moe" | "qwen4exp"
        ) {
        advisories.push(format!(
            "--kv-resident is only supported on qwen35moe/clover_moe/qwen4exp (model is '{}'); ignoring kv_resident.",
            gguf.arch_name
        ));
        None
    } else {
        profile.kv_resident
    };

    // Resolve drafting
    let mut resolved_drafting = match profile.drafting {
        DraftingMode::Auto => {
            if gguf.has_mtp_head {
                DraftingMode::Mtp
            } else {
                DraftingMode::Off
            }
        }
        other => other,
    };
    if resolved_drafting == DraftingMode::Mtp && !gguf.has_mtp_head {
        advisories.push("Model has no embedded MTP block; drafting disabled.".to_string());
        resolved_drafting = DraftingMode::Off;
    }

    // Resolve PLE mode (Qwen4)
    let resolved_ple_mode = match profile.ple_mode {
        PleMode::Auto => {
            if gguf.total_ple_bytes > 0 && hw.memory.ram_total_mib < 28_000 {
                advisories.push(
                    "System RAM < 28 GiB with PLE n-gram table: enabling --ple-direct to keep RAM free for routed experts."
                        .to_string(),
                );
                PleMode::Direct
            } else {
                PleMode::Mmap
            }
        }
        other => other,
    };

    // Resolve cold-expert RAM pool policy
    let resolved_ram_experts_mib = match profile.ram_experts_mib {
        Some(v) => Some(v),
        None if hw.memory.ram_total_mib >= 28_000 => Some(-1),
        None => None,
    };
    if profile.lock_experts && hw.memory.ram_total_mib <= 34_000 && gguf.total_ple_bytes > 0 {
        advisories.push(
            "Warning: --lock-experts on <=32 GiB RAM with a PLE shard can evict the PLE table from OS cache; consider disabling lock_experts."
                .to_string(),
        );
    }

    // CPU threads: default to physical P-cores (clamped >= 1)
    let cpu_threads = profile
        .cpu_threads_override
        .unwrap_or_else(|| hw.cpu.p_core_count.max(hw.cpu.physical_cores).max(1));

    // Estimate native GGUF dense trunk VRAM (never requantized)
    let dense_trunk_mib =
        (gguf.total_trunk_bytes + gguf.total_shared_expert_bytes).div_ceil(1024 * 1024);
    let output_embed_mib = gguf.total_output_embed_bytes.div_ceil(1024 * 1024);

    let (kv_cache_mib, ram_kv_pinned_mib) =
        estimate_polystrata_kv_mib(gguf, effective_ctx, resolved_kv_mode);

    let draft_overhead_mib = match resolved_drafting {
        DraftingMode::Off | DraftingMode::Auto => 0,
        DraftingMode::Mtp => {
            if profile.draft_head_q4 {
                245
            } else {
                355
            }
        }
    };

    let vision_vram_mib = if !profile.mmproj_cpu_only
        && profile
            .mmproj_path
            .as_deref()
            .map(str::trim)
            .is_some_and(|s| !s.is_empty())
    {
        1050
    } else {
        0
    };

    let reserve_mib = profile.vram_reserve_mib.max(256);
    let nvml_currently_used_mib = hw.gpu.vram_total_mib.saturating_sub(hw.gpu.vram_free_mib);
    let (os_desktop_vram_mib, wddm_reclaimable_mib) = if profile.assume_wddm_eviction {
        let floor = nvml_currently_used_mib.min(profile.desktop_vram_floor_mib);
        (floor, nvml_currently_used_mib.saturating_sub(floor))
    } else {
        (nvml_currently_used_mib, 0)
    };
    let effective_free_mib = hw.gpu.vram_total_mib.saturating_sub(os_desktop_vram_mib);
    let available_after_reserve = effective_free_mib.saturating_sub(reserve_mib);
    let vram_budget_mib = match profile.max_vram_mib {
        Some(cap) if cap > 0 => available_after_reserve.min(cap),
        _ => available_after_reserve,
    };

    let fixed_vram_mib = dense_trunk_mib
        + output_embed_mib
        + kv_cache_mib
        + draft_overhead_mib
        + vision_vram_mib
        + RUNTIME_SCRATCH_MIB;

    if fixed_vram_mib > vram_budget_mib
        && (profile.strict_vram_guard || profile.max_vram_mib.is_some())
    {
        return Err(PlanError::InsufficientVram {
            needed_mib: fixed_vram_mib + reserve_mib,
            reserve_mib,
            free_mib: vram_budget_mib + reserve_mib,
        });
    }

    let spare_for_experts_mib = vram_budget_mib.saturating_sub(fixed_vram_mib);
    let routed_total_mib = gguf.total_routed_expert_bytes.div_ceil(1024 * 1024);
    let estimated_expert_cache_mib = if is_moe {
        spare_for_experts_mib.min(routed_total_mib)
    } else {
        0
    };

    // Total logical expert slots = (layer_count + optional MTP layer) * expert_count
    let mtp_layers = u32::from(gguf.has_mtp_head && resolved_drafting != DraftingMode::Off);
    let total_experts = gguf
        .layer_count
        .saturating_add(mtp_layers)
        .saturating_mul(gguf.expert_count);
    let estimated_gpu_experts = if total_experts > 0 && routed_total_mib > 0 {
        let ratio = (estimated_expert_cache_mib as f64 / routed_total_mib as f64).clamp(0.0, 1.0);
        (f64::from(total_experts) * ratio).round() as u32
    } else {
        0
    };

    let total_vram_mib = fixed_vram_mib + estimated_expert_cache_mib;
    let predicted_free_after_load_mib = effective_free_mib as i64 - total_vram_mib as i64;

    let ram_cold_experts_mib = routed_total_mib.saturating_sub(estimated_expert_cache_mib);
    let ram_ple_mib = if resolved_ple_mode == PleMode::Direct {
        110
    } else {
        gguf.total_ple_bytes.div_ceil(1024 * 1024)
    };
    let estimated_ram_mib = ram_cold_experts_mib + ram_ple_mib + ram_kv_pinned_mib + 600;

    if hw.gpu.pcie_link.generation <= 3 && small_vram {
        advisories.push(format!(
            "PCIe Gen 3 + <=12 GB VRAM detected: --vram-pool, --stage-ring 1 --stage-next 1, and exact {} KV enabled to maximize VRAM expert residency.",
            resolved_kv_mode.label()
        ));
    }

    let vram_breakdown = VramBreakdown {
        vram_total_mib: hw.gpu.vram_total_mib,
        os_desktop_vram_mib,
        nvml_currently_used_mib,
        wddm_reclaimable_mib,
        dense_trunk_mib,
        output_embed_mib,
        kv_cache_mib,
        draft_overhead_mib,
        vision_vram_mib,
        runtime_scratch_mib: RUNTIME_SCRATCH_MIB,
        estimated_expert_cache_mib,
        vram_reserve_mib: reserve_mib,
        total_mib: total_vram_mib,
        predicted_free_after_load_mib,
    };

    Ok(ExecutionPlan {
        arch_name: gguf.arch_name.clone(),
        is_moe,
        layer_count: gguf.layer_count,
        total_experts,
        estimated_gpu_experts,
        context_size: effective_ctx,
        resolved_kv_mode,
        kv_resident,
        resolved_drafting,
        draft_vocab_file: profile.draft_vocab_file.clone(),
        draft_head_q4: profile.draft_head_q4,
        resolved_ple_mode,
        ple_gguf_path: profile.ple_gguf_path.clone(),
        vram_pool: profile.vram_pool,
        vram_reserve_mib: reserve_mib,
        strict_vram_guard: profile.strict_vram_guard,
        max_vram_mib: profile.max_vram_mib,
        resolved_ram_experts_mib,
        lock_experts: profile.lock_experts,
        expert_profile_path: profile.expert_profile_path.clone(),
        expert_swaps: profile.expert_swaps,
        stage_ring: profile.stage_ring,
        stage_next: profile.stage_next,
        conversation_cache_mib: profile.conversation_cache_mib,
        radix_prefix: profile.radix_prefix,
        parallel: profile.parallel.clamp(1, 16),
        cpu_threads,
        reasoning_effort: profile.reasoning_effort,
        sampling: profile.sampling.clone(),
        estimated_vram_mib: total_vram_mib,
        estimated_ram_mib,
        ram_cold_experts_mib,
        ram_ple_mib,
        ram_kv_pinned_mib,
        vram_breakdown,
        advisories,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use yttrium_hw::{CpuTopology, GpuInfo, MemorySnapshot, PcieLink};

    fn rtx3070_hw() -> HardwareProfile {
        HardwareProfile {
            gpu: GpuInfo {
                index: 0,
                name: "NVIDIA GeForce RTX 3070".to_string(),
                compute_major: 8,
                compute_minor: 6,
                vram_total_mib: 8192,
                vram_free_mib: 7200,
                pcie_link: PcieLink {
                    generation: 3,
                    width: 16,
                },
                pcie_max_link: PcieLink {
                    generation: 4,
                    width: 16,
                },
                driver_version: "617.14".to_string(),
            },
            cpu: CpuTopology {
                brand: "Intel Core i7-10700KF".to_string(),
                physical_cores: 8,
                logical_processors: 16,
                p_core_count: 8,
                e_core_count: 0,
                has_avx2: true,
                has_avx512: false,
                physical_core_mask: 0x5555,
            },
            memory: MemorySnapshot {
                ram_total_mib: 32683,
                ram_available_mib: 22000,
                commit_limit_mib: 42000,
                commit_used_mib: 10000,
            },
            measured_ram_bw_gb_s: Some(41.0),
            measured_pcie_h2d_gb_s: None,
        }
    }

    fn qwen4_gguf() -> MoeTensorMap {
        MoeTensorMap {
            primary_path: PathBuf::from("qwen4-00001-of-00002.gguf"),
            shards: vec![
                PathBuf::from("qwen4-00001-of-00002.gguf"),
                PathBuf::from("qwen4-00002-of-00002.gguf"),
            ],
            arch_name: "qwen4exp".to_string(),
            classification: ModelArchitecture::Moe,
            layer_count: 40,
            expert_count: 256,
            active_experts: 8,
            head_count_kv: 2,
            kv_layer_count: None,
            key_length: 256,
            value_length: 256,
            max_context_length: 262_144,
            has_mtp_head: true,
            total_file_bytes: 29 * 1024 * 1024 * 1024,
            total_trunk_bytes: 1900 * 1024 * 1024,
            total_shared_expert_bytes: 300 * 1024 * 1024,
            total_routed_expert_bytes: 15_500 * 1024 * 1024,
            total_ple_bytes: 11_800 * 1024 * 1024,
            total_mtp_bytes: 420 * 1024 * 1024,
            total_output_embed_bytes: 600 * 1024 * 1024,
            routed_bytes_per_layer: vec![388 * 1024 * 1024; 40],
            layer_bytes_per_layer: vec![440 * 1024 * 1024; 40],
            has_mixed_gate_up_types: false,
            tensors: Vec::new(),
        }
    }

    #[test]
    fn rtx3070_auto_plan_selects_kvblock_q8_native_dense_and_leviathan() {
        let hw = rtx3070_hw();
        let gguf = qwen4_gguf();
        let profile = ModelProfile::default_for_model(
            "qwen4".to_string(),
            "Qwen4 35B A3B".to_string(),
            "qwen4.gguf".to_string(),
            98_304,
        );
        let plan = plan_execution(&hw, &gguf, &profile).unwrap();
        assert_eq!(plan.resolved_kv_mode, KvCacheMode::KvBlockCacheQ8);
        assert_eq!(plan.resolved_drafting, DraftingMode::Mtp);
        assert_eq!(plan.resolved_ram_experts_mib, Some(-1));
        assert!(plan.vram_pool);
        assert!(plan.estimated_gpu_experts > 1000);

        let args = plan.to_engine_args("qwen4.gguf", None, None);
        assert!(args.contains(&"--kv".to_string()));
        assert!(args.contains(&"q8_0".to_string()));
        assert!(args.contains(&"--kv-block-cache".to_string()));
        assert!(args.contains(&"--leviathan".to_string()));
        assert!(!args.contains(&"--dense-requant".to_string()));
        assert!(!args.contains(&"--snap-dtype".to_string()));
        assert!(!args.contains(&"--tail-skip".to_string()));
        assert!(!args.contains(&"--defer-rank".to_string()));
        assert!(!args.contains(&"--basinkv".to_string()));
        assert!(args.contains(&"--vram-pool".to_string()));
        assert!(args.contains(&"--draft-head-q4".to_string()));
        assert!(args.contains(&"--ram-experts-mib".to_string()));
    }

    #[test]
    fn auto_kv_respects_arch_capability_and_short_context_block_cache() {
        let mut hw = rtx3070_hw();
        let gguf = qwen4_gguf();
        let short_profile = ModelProfile::default_for_model(
            "qwen4".to_string(),
            "Qwen4".to_string(),
            "qwen4.gguf".to_string(),
            16_384,
        );
        let short_plan = plan_execution(&hw, &gguf, &short_profile).unwrap();
        assert_eq!(short_plan.resolved_kv_mode, KvCacheMode::Q8_0);
        assert!(
            !short_plan
                .to_engine_args("qwen4.gguf", None, None)
                .contains(&"--kv-block-cache".to_string())
        );

        // Architectures without Q8_0 KV support must resolve Auto -> Fp16.
        for arch in [
            "glm5next",
            "glm5-next",
            "deepseek4",
            "clover_moe",
            "qwen3next",
        ] {
            let mut m = qwen4_gguf();
            m.arch_name = arch.to_string();
            m.has_mtp_head = false;
            let p = ModelProfile::default_for_model(
                arch.to_string(),
                arch.to_string(),
                "m.gguf".to_string(),
                32_768,
            );
            let plan = plan_execution(&hw, &m, &p).unwrap();
            assert_eq!(plan.resolved_kv_mode, KvCacheMode::Fp16, "arch={arch}");
        }

        // Inkling 2 on Turing (SM75) must not select FP8 (requires SM80+).
        hw.gpu.compute_major = 7;
        hw.gpu.compute_minor = 5;
        let mut ink = qwen4_gguf();
        ink.arch_name = "inkling2_loop".to_string();
        ink.has_mtp_head = false;
        let p = ModelProfile::default_for_model(
            "inkling2".to_string(),
            "Inkling 2".to_string(),
            "ink.gguf".to_string(),
            32_768,
        );
        let plan = plan_execution(&hw, &ink, &p).unwrap();
        assert_eq!(plan.resolved_kv_mode, KvCacheMode::Q8_0);
    }

    #[test]
    fn rejects_unsupported_and_dense_architectures() {
        let hw = rtx3070_hw();
        let mut gguf = qwen4_gguf();
        gguf.arch_name = "llama".to_string();
        let profile = ModelProfile::default_for_model(
            "llama".to_string(),
            "Llama".to_string(),
            "llama.gguf".to_string(),
            8192,
        );
        assert!(matches!(
            plan_execution(&hw, &gguf, &profile),
            Err(PlanError::UnsupportedArchitecture(_))
        ));

        let mut dense_gemma = qwen4_gguf();
        dense_gemma.arch_name = "gemma4".to_string();
        dense_gemma.classification = ModelArchitecture::Dense;
        dense_gemma.expert_count = 0;
        assert!(matches!(
            plan_execution(&hw, &dense_gemma, &profile),
            Err(PlanError::UnsupportedDenseModel(_))
        ));
    }

    #[test]
    fn rtx3070_nemochonk_95b_auto_plan_selects_q8_and_fits_8gb_vram() {
        let hw = rtx3070_hw();
        let mib = 1024 * 1024u64;
        let gguf = MoeTensorMap {
            primary_path: PathBuf::from("NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"),
            shards: vec![PathBuf::from(
                "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf",
            )],
            arch_name: "nemochonk".to_string(),
            classification: ModelArchitecture::Moe,
            layer_count: 40,
            expert_count: 512,
            active_experts: 10,
            head_count_kv: 1,
            kv_layer_count: Some(8),
            key_length: 256,
            value_length: 256,
            max_context_length: 1_048_576,
            has_mtp_head: false,
            total_file_bytes: 25_450 * mib,
            total_trunk_bytes: 2_900 * mib,
            total_shared_expert_bytes: 450 * mib,
            total_routed_expert_bytes: 21_800 * mib,
            total_ple_bytes: 0,
            total_mtp_bytes: 0,
            total_output_embed_bytes: 300 * mib,
            routed_bytes_per_layer: vec![],
            layer_bytes_per_layer: vec![],
            has_mixed_gate_up_types: false,
            tensors: Vec::new(),
        };

        let mut profile = ModelProfile::default_for_model(
            "nemochonk".to_string(),
            "NemoChonk Nano 95B A7B".to_string(),
            "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf".to_string(),
            32_768,
        );
        profile.kv_resident = Some(4096);
        let plan = plan_execution(&hw, &gguf, &profile).unwrap();

        assert_eq!(plan.resolved_kv_mode, KvCacheMode::Q8_0);
        assert_eq!(plan.kv_resident, None);
        assert_eq!(plan.resolved_drafting, DraftingMode::Off);
        assert_eq!(plan.resolved_ram_experts_mib, Some(-1));
        assert!(plan.vram_breakdown.kv_cache_mib < 500);

        let args = plan.to_engine_args("nemochonk.gguf", None, None);
        assert!(args.windows(2).any(|w| w == ["--kv", "q8_0"]));
        assert!(args.contains(&"--vram-pool".to_string()));
        assert!(args.contains(&"--no-draft".to_string()));
        assert!(args.windows(2).any(|w| w == ["--ram-experts-mib", "-1"]));
        assert!(!args.contains(&"--kv-block-cache".to_string()));
        assert!(!args.contains(&"--ple-direct".to_string()));
        assert!(!args.contains(&"--ple-mmap".to_string()));
        assert!(!args.contains(&"--draft-head-q4".to_string()));
        assert!(!args.contains(&"--kv-resident".to_string()));
    }
}
