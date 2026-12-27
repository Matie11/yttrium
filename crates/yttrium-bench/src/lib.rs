//! Reproducible native-Rust A/B benchmarking harness for **Yttrium (PolyStrata Edition)**.
//!
//! Launches isolated PolyStrata (`serve/server.py` + `strata-poly.exe`) configurations
//! via `yttrium-supervisor`, polls NVML free VRAM and Windows RAM commit charge every
//! 250 ms, extracts exact per-request timings, expert VRAM hit rates, and drafting
//! acceptance directly from PolyStrata `GET /metrics`, and exports JSON + Markdown reports.

use reqwest::header::AUTHORIZATION;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use thiserror::Error;
use tracing::{info, warn};
use yttrium_gateway::{GatewayError, generate_api_key};
use yttrium_gguf::{GgufError, inspect_gguf_file};
use yttrium_hw::{HardwareProfile, HwError, probe_gpu, probe_hardware, probe_memory};
use yttrium_planner::{
    DraftingMode, KvCacheMode, ModelProfile, PlanError, PleMode, plan_execution,
};
use yttrium_supervisor::{ManagedWorker, PolyStrataRuntime, SupervisorError, WorkerConfig};
use yttrium_telemetry::parse_polystrata_metrics;

/// Standardized deterministic English benchmark tasks.
pub const DEFAULT_TASKS: &[(&str, &str)] = &[
    (
        "rust_lockfree_design",
        "Write a concise technical explanation of how a single-producer single-consumer lock-free ring buffer maintains memory ordering in Rust using Acquire and Release atomics. Include a minimal struct skeleton.",
    ),
    (
        "moe_routing_tradeoffs",
        "Compare static layer offloading versus dynamic hot-expert caching for sparse Mixture-of-Experts LLM inference over PCIe Gen 3 x16 with 8 GB VRAM and 32 GB system RAM. Focus on bandwidth bottlenecks.",
    ),
    (
        "sql_query_optimization",
        "Given a PostgreSQL events table with 200 million rows indexed only on (created_at), explain three concrete steps to optimize a query filtering by (tenant_id, event_type) over the last 7 days with a LIMIT 50.",
    ),
];

/// Errors raised during benchmark suite initialization or execution.
#[derive(Debug, Error)]
pub enum BenchError {
    #[error("hardware probe error: {0}")]
    Hw(#[from] HwError),
    #[error("GGUF inspection error: {0}")]
    Gguf(#[from] GgufError),
    #[error("execution planning error: {0}")]
    Plan(#[from] PlanError),
    #[error("worker supervisor error: {0}")]
    Supervisor(#[from] SupervisorError),
    #[error("gateway key error: {0}")]
    Gateway(#[from] GatewayError),
    #[error("HTTP error: {0}")]
    Http(#[from] reqwest::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Single PolyStrata configuration variant inside a benchmark matrix.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchVariant {
    pub name: String,
    pub context_size: u32,
    pub kv_mode: KvCacheMode,
    pub drafting: DraftingMode,
    pub ple_mode: PleMode,
    pub ram_experts_mib: Option<i64>,
    pub vram_reserve_mib: u64,
}

/// Full benchmark run configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchConfig {
    pub runtime: PolyStrataRuntime,
    pub model_path: PathBuf,
    pub gpu_index: u32,
    pub worker_port: u16,
    pub mmproj_path: Option<PathBuf>,
    pub mmproj_cpu_only: bool,
    pub max_tokens: u32,
    pub request_timeout_secs: u64,
    pub startup_timeout_secs: u64,
    pub variants: Vec<BenchVariant>,
}

/// Returns the 3-configuration high-fidelity exact-routing PolyStrata 8 GB VRAM matrix.
pub fn poly_rtx8gb_matrix(ctx: u32) -> Vec<BenchVariant> {
    vec![
        BenchVariant {
            name: "kvblock_q8_native".to_string(),
            context_size: ctx,
            kv_mode: KvCacheMode::KvBlockCacheQ8,
            drafting: DraftingMode::Mtp,
            ple_mode: PleMode::Auto,
            ram_experts_mib: Some(-1),
            vram_reserve_mib: 550,
        },
        BenchVariant {
            name: "kvblock_fp16_native".to_string(),
            context_size: ctx,
            kv_mode: KvCacheMode::KvBlockCacheFp16,
            drafting: DraftingMode::Mtp,
            ple_mode: PleMode::Auto,
            ram_experts_mib: Some(-1),
            vram_reserve_mib: 550,
        },
        BenchVariant {
            name: "vram_q8_native".to_string(),
            context_size: ctx,
            kv_mode: KvCacheMode::Q8_0,
            drafting: DraftingMode::Mtp,
            ple_mode: PleMode::Auto,
            ram_experts_mib: Some(-1),
            vram_reserve_mib: 550,
        },
    ]
}

/// Returns a fast 2-configuration comparison (`kvblock_q8_native` vs `kvblock_fp16_native`).
pub fn quick_matrix(ctx: u32) -> Vec<BenchVariant> {
    vec![
        BenchVariant {
            name: "kvblock_q8_native".to_string(),
            context_size: ctx,
            kv_mode: KvCacheMode::KvBlockCacheQ8,
            drafting: DraftingMode::Mtp,
            ple_mode: PleMode::Auto,
            ram_experts_mib: Some(-1),
            vram_reserve_mib: 550,
        },
        BenchVariant {
            name: "kvblock_fp16_native".to_string(),
            context_size: ctx,
            kv_mode: KvCacheMode::KvBlockCacheFp16,
            drafting: DraftingMode::Mtp,
            ple_mode: PleMode::Auto,
            ram_experts_mib: Some(-1),
            vram_reserve_mib: 550,
        },
    ]
}

/// Timing and throughput measurement for one benchmark prompt.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskMeasurement {
    pub task_id: String,
    pub prompt_tokens: u64,
    pub prompt_ms: f64,
    pub prompt_per_second: f64,
    pub predicted_tokens: u64,
    pub predicted_ms: f64,
    pub predicted_per_second: f64,
    pub hit_rate: Option<f64>,
    pub drafts_offered: u64,
    pub drafts_accepted: u64,
}

/// Complete outcome for one variant in a benchmark suite.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchRunResult {
    pub variant: BenchVariant,
    pub status: String,
    pub error_message: Option<String>,
    pub engine_version: Option<String>,
    pub gpu_experts_loaded: Option<u32>,
    pub gpu_experts_total: Option<u32>,
    pub expert_cache_mib: Option<u64>,
    pub expert_hit_rate_median: Option<f64>,
    pub vram_free_ready_mib: Option<u64>,
    pub vram_min_free_mib: Option<u64>,
    pub ram_commit_ready_mib: Option<u64>,
    pub ram_commit_peak_mib: Option<u64>,
    pub prefill_tok_s_median: Option<f64>,
    pub decode_tok_s_aggregate: Option<f64>,
    pub decode_tok_s_median: Option<f64>,
    pub draft_acceptance_rate: Option<f64>,
    pub tasks: Vec<TaskMeasurement>,
}

/// Top-level JSON report produced by `run_bench_suite`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchSuiteReport {
    pub timestamp_unix_s: u64,
    pub model_path: String,
    pub model_arch: String,
    pub max_tokens: u32,
    pub hardware: HardwareProfile,
    pub results: Vec<BenchRunResult>,
}

/// Computes aggregate decode throughput (`sum_tokens / (sum_ms / 1000.0)`).
pub fn aggregate_tok_s(tasks: &[TaskMeasurement]) -> f64 {
    let total_tokens: u64 = tasks.iter().map(|t| t.predicted_tokens).sum();
    let total_ms: f64 = tasks.iter().map(|t| t.predicted_ms).sum();
    if total_ms <= 0.0 {
        0.0
    } else {
        total_tokens as f64 / (total_ms / 1000.0)
    }
}

/// Computes the median of a slice of `f64` values (returns `0.0` if empty).
pub fn median_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    }
}

/// Executes every variant in `cfg.variants`, guaranteeing clean worker teardown between runs.
pub async fn run_bench_suite(cfg: &BenchConfig) -> Result<BenchSuiteReport, BenchError> {
    let initial_hw = probe_hardware(cfg.gpu_index, true)?;
    let gguf = inspect_gguf_file(&cfg.model_path)?;
    let timestamp_unix_s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();

    let mut results = Vec::with_capacity(cfg.variants.len());
    for (idx, variant) in cfg.variants.iter().enumerate() {
        info!(
            run = idx + 1,
            total = cfg.variants.len(),
            variant = %variant.name,
            "Starting PolyStrata benchmark variant"
        );
        let result = run_single_variant(cfg, &gguf, variant).await;
        if let Some(err) = &result.error_message {
            warn!(variant = %variant.name, error = %err, "Benchmark variant failed");
        } else {
            info!(
                variant = %variant.name,
                decode_agg = ?result.decode_tok_s_aggregate,
                hit_rate = ?result.expert_hit_rate_median,
                vram_min_free = ?result.vram_min_free_mib,
                "Benchmark variant completed"
            );
        }
        results.push(result);
        tokio::time::sleep(Duration::from_millis(1500)).await;
    }

    Ok(BenchSuiteReport {
        timestamp_unix_s,
        model_path: cfg.model_path.display().to_string(),
        model_arch: gguf.arch_name,
        max_tokens: cfg.max_tokens,
        hardware: initial_hw,
        results,
    })
}

async fn run_single_variant(
    cfg: &BenchConfig,
    gguf: &yttrium_gguf::MoeTensorMap,
    variant: &BenchVariant,
) -> BenchRunResult {
    let mut base_result = BenchRunResult {
        variant: variant.clone(),
        status: "error".to_string(),
        error_message: None,
        engine_version: None,
        gpu_experts_loaded: None,
        gpu_experts_total: None,
        expert_cache_mib: None,
        expert_hit_rate_median: None,
        vram_free_ready_mib: None,
        vram_min_free_mib: None,
        ram_commit_ready_mib: None,
        ram_commit_peak_mib: None,
        prefill_tok_s_median: None,
        decode_tok_s_aggregate: None,
        decode_tok_s_median: None,
        draft_acceptance_rate: None,
        tasks: Vec::new(),
    };

    let hw = match probe_hardware(cfg.gpu_index, false) {
        Ok(h) => h,
        Err(e) => {
            base_result.error_message = Some(format!("hardware probe failed: {e}"));
            return base_result;
        }
    };

    let mut profile = ModelProfile::default_for_model(
        variant.name.clone(),
        gguf.arch_name.clone(),
        cfg.model_path.display().to_string(),
        variant.context_size,
    );
    profile.kv_mode = variant.kv_mode;
    profile.drafting = variant.drafting;
    profile.ple_mode = variant.ple_mode;
    profile.ram_experts_mib = variant.ram_experts_mib;
    profile.vram_reserve_mib = variant.vram_reserve_mib;

    let plan = match plan_execution(&hw, gguf, &profile) {
        Ok(p) => p,
        Err(e) => {
            base_result.error_message = Some(format!("plan failed: {e}"));
            return base_result;
        }
    };

    let internal_key = match generate_api_key("sk-yt-bench-") {
        Ok(k) => k,
        Err(e) => {
            base_result.error_message = Some(format!("key gen failed: {e}"));
            return base_result;
        }
    };

    let worker_cfg = WorkerConfig {
        runtime: cfg.runtime.clone(),
        model_path: cfg.model_path.clone(),
        model_alias: "yttrium-bench".to_string(),
        display_name: variant.name.clone(),
        loopback_port: cfg.worker_port,
        gpu_index: cfg.gpu_index,
        mmproj_path: cfg.mmproj_path.clone(),
        mmproj_cpu_only: cfg.mmproj_cpu_only,
        internal_api_key: internal_key.clone(),
        log_path: None,
        plan,
    };

    let mut managed = match ManagedWorker::spawn(
        &worker_cfg,
        gguf,
        Duration::from_secs(cfg.startup_timeout_secs),
    )
    .await
    {
        Ok(w) => w,
        Err(e) => {
            base_result.error_message = Some(format!("worker spawn failed: {e}"));
            return base_result;
        }
    };

    let ready_vram_free = probe_gpu(cfg.gpu_index).ok().map(|g| g.vram_free_mib);
    let ready_commit = probe_memory().ok().map(|m| m.commit_used_mib);
    base_result.vram_free_ready_mib = ready_vram_free;
    base_result.ram_commit_ready_mib = ready_commit;

    let stop_flag = Arc::new(AtomicBool::new(false));
    let stop_poll = Arc::clone(&stop_flag);
    let gpu_idx = cfg.gpu_index;
    let poll_handle = tokio::spawn(async move {
        let mut min_free = ready_vram_free;
        let mut peak_commit = ready_commit;
        while !stop_poll.load(Ordering::Relaxed) {
            if let Ok(g) = probe_gpu(gpu_idx) {
                min_free = Some(min_free.map_or(g.vram_free_mib, |v| v.min(g.vram_free_mib)));
            }
            if let Ok(m) = probe_memory() {
                peak_commit =
                    Some(peak_commit.map_or(m.commit_used_mib, |v| v.max(m.commit_used_mib)));
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
        (min_free, peak_commit)
    });

    let client = match reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(cfg.request_timeout_secs))
        .build()
    {
        Ok(c) => c,
        Err(e) => {
            stop_flag.store(true, Ordering::Relaxed);
            let _ = poll_handle.await;
            managed.stop();
            base_result.error_message = Some(format!("HTTP client failed: {e}"));
            return base_result;
        }
    };

    let base_url = managed.base_url();
    let auth_header = format!("Bearer {internal_key}");

    // Warmup prompt (captures CUDA graphs & primes dynamic expert cache; excluded from reported tasks).
    if let Err(e) = send_polystrata_completion(
        &client,
        &base_url,
        &auth_header,
        "Explain briefly what CUDA Graphs do during LLM token decoding.",
        48,
    )
    .await
    {
        stop_flag.store(true, Ordering::Relaxed);
        let (min_free, peak_commit) = poll_handle.await.unwrap_or((ready_vram_free, ready_commit));
        managed.stop();
        base_result.vram_min_free_mib = min_free;
        base_result.ram_commit_peak_mib = peak_commit;
        base_result.error_message = Some(format!("warmup failed: {e}"));
        return base_result;
    }

    let mut tasks = Vec::with_capacity(DEFAULT_TASKS.len());
    for &(task_id, prompt) in DEFAULT_TASKS {
        match send_polystrata_completion(&client, &base_url, &auth_header, prompt, cfg.max_tokens)
            .await
        {
            Ok(mut m) => {
                m.task_id = task_id.to_string();
                tasks.push(m);
            }
            Err(e) => {
                stop_flag.store(true, Ordering::Relaxed);
                let (min_free, peak_commit) =
                    poll_handle.await.unwrap_or((ready_vram_free, ready_commit));
                managed.stop();
                base_result.vram_min_free_mib = min_free;
                base_result.ram_commit_peak_mib = peak_commit;
                base_result.tasks = tasks;
                base_result.error_message = Some(format!("task '{task_id}' failed: {e}"));
                return base_result;
            }
        }
    }

    // Scrape final PolyStrata engine state before shutdown.
    if let Ok(resp) = client
        .get(format!("{base_url}/metrics"))
        .header(AUTHORIZATION, &auth_header)
        .send()
        .await
        && resp.status().is_success()
        && let Ok(text) = resp.text().await
        && let Some(pm) = parse_polystrata_metrics(&text)
    {
        base_result.engine_version = Some(pm.engine.version);
        base_result.gpu_experts_loaded = Some(pm.engine.expert_slots);
        base_result.gpu_experts_total = Some(pm.engine.experts_total);
        base_result.expert_cache_mib = Some(pm.engine.expert_cache_mib);
    }

    stop_flag.store(true, Ordering::Relaxed);
    let (min_free, peak_commit) = poll_handle.await.unwrap_or((ready_vram_free, ready_commit));
    managed.stop();

    let prefills: Vec<f64> = tasks.iter().map(|t| t.prompt_per_second).collect();
    let decodes: Vec<f64> = tasks.iter().map(|t| t.predicted_per_second).collect();
    let hit_rates: Vec<f64> = tasks.iter().filter_map(|t| t.hit_rate).collect();
    let total_offered: u64 = tasks.iter().map(|t| t.drafts_offered).sum();
    let total_accepted: u64 = tasks.iter().map(|t| t.drafts_accepted).sum();

    base_result.status = "ok".to_string();
    base_result.vram_min_free_mib = min_free;
    base_result.ram_commit_peak_mib = peak_commit;
    base_result.prefill_tok_s_median = Some(median_f64(&prefills));
    base_result.decode_tok_s_aggregate = Some(aggregate_tok_s(&tasks));
    base_result.decode_tok_s_median = Some(median_f64(&decodes));
    if !hit_rates.is_empty() {
        base_result.expert_hit_rate_median = Some(median_f64(&hit_rates));
    }
    if total_offered > 0 {
        base_result.draft_acceptance_rate = Some(total_accepted as f64 / total_offered as f64);
    }
    base_result.tasks = tasks;
    base_result
}

async fn send_polystrata_completion(
    client: &reqwest::Client,
    base_url: &str,
    auth_header: &str,
    prompt: &str,
    max_tokens: u32,
) -> Result<TaskMeasurement, reqwest::Error> {
    let body = serde_json::json!({
        "model": "yttrium-bench",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": max_tokens,
        "stream": false,
        "enable_thinking": false
    });
    let resp = client
        .post(format!("{base_url}/v1/chat/completions"))
        .header(AUTHORIZATION, auth_header)
        .json(&body)
        .send()
        .await?
        .error_for_status()?;
    let json: serde_json::Value = resp.json().await?;
    let usage = json
        .get("usage")
        .cloned()
        .unwrap_or(serde_json::Value::Null);
    let mut prompt_tokens = usage
        .get("prompt_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let mut predicted_tokens = usage
        .get("completion_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let mut prompt_ms = 0.0;
    let mut predicted_ms = 0.0;
    let mut hit_rate = None;
    let mut drafts_offered = 0;
    let mut drafts_accepted = 0;

    // Fetch exact per-request timings & MoE hit rate from PolyStrata's `/metrics` ring.
    if let Ok(mresp) = client
        .get(format!("{base_url}/metrics"))
        .header(AUTHORIZATION, auth_header)
        .send()
        .await
        && mresp.status().is_success()
        && let Ok(text) = mresp.text().await
        && let Some(pm) = parse_polystrata_metrics(&text)
    {
        if pm.last_prompt_tokens > 0 {
            prompt_tokens = pm.last_prompt_tokens;
        }
        if pm.last_output_tokens > 0 {
            predicted_tokens = pm.last_output_tokens;
        }
        prompt_ms = pm.last_prompt_ms;
        predicted_ms = pm.last_decode_ms;
        hit_rate = pm.last_hit_rate;
        drafts_offered = pm.last_drafts_offered;
        drafts_accepted = pm.last_drafts_accepted;
    }

    let prompt_per_second = if prompt_ms > 0.0 {
        prompt_tokens as f64 / (prompt_ms / 1000.0)
    } else {
        0.0
    };
    let predicted_per_second = if predicted_ms > 0.0 {
        predicted_tokens as f64 / (predicted_ms / 1000.0)
    } else {
        0.0
    };

    Ok(TaskMeasurement {
        task_id: String::new(),
        prompt_tokens,
        prompt_ms,
        prompt_per_second,
        predicted_tokens,
        predicted_ms,
        predicted_per_second,
        hit_rate,
        drafts_offered,
        drafts_accepted,
    })
}

/// Formats a `BenchSuiteReport` into a reproducible Markdown table.
pub fn format_markdown_report(report: &BenchSuiteReport) -> String {
    let hw = &report.hardware;
    let mut out = String::new();
    out.push_str("# Yttrium (PolyStrata) Benchmark Report\n\n");
    out.push_str(&format!(
        "- **GPU:** {} (`{}`, PCIe Gen {} x{}, {} MiB VRAM)\n",
        hw.gpu.name,
        hw.gpu.arch_tag(),
        hw.gpu.pcie_link.generation,
        hw.gpu.pcie_link.width,
        hw.gpu.vram_total_mib
    ));
    out.push_str(&format!(
        "- **CPU:** {} ({}P/{}E, AVX2={}, AVX-512={})\n",
        hw.cpu.brand, hw.cpu.p_core_count, hw.cpu.e_core_count, hw.cpu.has_avx2, hw.cpu.has_avx512
    ));
    if let Some(bw) = hw.measured_ram_bw_gb_s {
        out.push_str(&format!(
            "- **RAM:** {} MiB total ({:.1} GB/s measured read bandwidth)\n",
            hw.memory.ram_total_mib, bw
        ));
    } else {
        out.push_str(&format!(
            "- **RAM:** {} MiB total\n",
            hw.memory.ram_total_mib
        ));
    }
    out.push_str(&format!(
        "- **Model:** `{}` (arch `{}`) | `temperature=0`, `seed=42`, `max_tokens={}`, thinking off\n\n",
        report.model_path, report.model_arch, report.max_tokens
    ));

    out.push_str("| Variant | KV Mode | VRAM Experts | Hit Rate | Min Free VRAM (MiB) | RAM Commit Peak (MiB) | Prefill med | Decode agg | Decode med | Draft Accept % | Status |\n");
    out.push_str("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|\n");

    for r in &report.results {
        let experts = match (r.gpu_experts_loaded, r.gpu_experts_total) {
            (Some(l), Some(t)) if t > 0 => format!("{l}/{t}"),
            _ => "-".to_string(),
        };
        let hit = r
            .expert_hit_rate_median
            .map(|v| format!("{:.1}%", v * 100.0))
            .unwrap_or_else(|| "-".to_string());
        let min_vram = r
            .vram_min_free_mib
            .map(|v| v.to_string())
            .unwrap_or_else(|| "-".to_string());
        let peak_commit = r
            .ram_commit_peak_mib
            .map(|v| v.to_string())
            .unwrap_or_else(|| "-".to_string());
        let prefill = r
            .prefill_tok_s_median
            .map(|v| format!("{v:.1}"))
            .unwrap_or_else(|| "-".to_string());
        let decode_agg = r
            .decode_tok_s_aggregate
            .map(|v| format!("**{v:.2}**"))
            .unwrap_or_else(|| "-".to_string());
        let decode_med = r
            .decode_tok_s_median
            .map(|v| format!("{v:.2}"))
            .unwrap_or_else(|| "-".to_string());
        let accept = r
            .draft_acceptance_rate
            .map(|v| format!("{:.1}%", v * 100.0))
            .unwrap_or_else(|| "-".to_string());

        out.push_str(&format!(
            "| `{}` | `{}` | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
            r.variant.name,
            r.variant.kv_mode.label(),
            experts,
            hit,
            min_vram,
            peak_commit,
            prefill,
            decode_agg,
            decode_med,
            accept,
            r.status
        ));
    }

    let errors: Vec<&BenchRunResult> = report
        .results
        .iter()
        .filter(|r| r.error_message.is_some())
        .collect();
    if !errors.is_empty() {
        out.push_str("\n## Variant Errors\n\n");
        for e in errors {
            out.push_str(&format!(
                "- `{}`: {}\n",
                e.variant.name,
                e.error_message.as_deref().unwrap_or("unknown error")
            ));
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use yttrium_hw::{CpuTopology, GpuInfo, MemorySnapshot, PcieLink};

    #[test]
    fn aggregate_and_markdown_formatting() {
        let tasks = vec![
            TaskMeasurement {
                task_id: "t1".to_string(),
                prompt_tokens: 100,
                prompt_ms: 200.0,
                prompt_per_second: 500.0,
                predicted_tokens: 128,
                predicted_ms: 2000.0,
                predicted_per_second: 64.0,
                hit_rate: Some(0.84),
                drafts_offered: 90,
                drafts_accepted: 72,
            },
            TaskMeasurement {
                task_id: "t2".to_string(),
                prompt_tokens: 100,
                prompt_ms: 250.0,
                prompt_per_second: 400.0,
                predicted_tokens: 128,
                predicted_ms: 2000.0,
                predicted_per_second: 64.0,
                hit_rate: Some(0.86),
                drafts_offered: 90,
                drafts_accepted: 70,
            },
        ];
        assert!((aggregate_tok_s(&tasks) - 64.0).abs() < 1e-6);

        let report = BenchSuiteReport {
            timestamp_unix_s: 1_798_052_400,
            model_path: "qwen4.gguf".to_string(),
            model_arch: "qwen4exp".to_string(),
            max_tokens: 128,
            hardware: HardwareProfile {
                gpu: GpuInfo {
                    index: 0,
                    name: "NVIDIA GeForce RTX 3070".to_string(),
                    compute_major: 8,
                    compute_minor: 6,
                    vram_total_mib: 8192,
                    vram_free_mib: 6000,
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
                    ram_available_mib: 24576,
                    commit_limit_mib: 40000,
                    commit_used_mib: 12000,
                },
                measured_ram_bw_gb_s: Some(41.1),
                measured_pcie_h2d_gb_s: None,
            },
            results: vec![BenchRunResult {
                variant: quick_matrix(96_000).remove(1),
                status: "ok".to_string(),
                error_message: None,
                engine_version: Some("0.1.66".to_string()),
                gpu_experts_loaded: Some(2625),
                gpu_experts_total: Some(10496),
                expert_cache_mib: Some(3785),
                expert_hit_rate_median: Some(0.85),
                vram_free_ready_mib: Some(400),
                vram_min_free_mib: Some(260),
                ram_commit_ready_mib: Some(25000),
                ram_commit_peak_mib: Some(27500),
                prefill_tok_s_median: Some(450.0),
                decode_tok_s_aggregate: Some(66.20),
                decode_tok_s_median: Some(66.20),
                draft_acceptance_rate: Some(0.791),
                tasks,
            }],
        };

        let md = format_markdown_report(&report);
        assert!(md.contains("kvblock_fp16_native"));
        assert!(md.contains("**66.20**"));
        assert!(md.contains("85.0%"));
        assert!(md.contains("2625/10496"));
    }
}
