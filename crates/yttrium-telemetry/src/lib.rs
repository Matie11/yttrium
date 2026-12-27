//! Live 5 Hz telemetry snapshot schema, PolyStrata `GET /metrics` JSON parser,
//! ring buffer, and async collector for **Yttrium**.
//!
//! UI-agnostic: every structure serializes cleanly to JSON over `/api/v1/telemetry/stream`.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::{RwLock, broadcast};
use yttrium_hw::{init_nvml, probe_memory, sample_gpu_dynamic};
use yttrium_planner::{DraftingMode, KvCacheMode};

/// Panel 1: VRAM/RAM allocation breakdown, GPU expert cache occupancy, and WDDM spill detection.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AllocationMap {
    pub vram_total_mib: u64,
    pub vram_os_wddm_mib: u64,
    pub vram_dense_trunk_mib: u64,
    pub vram_gpu_expert_cache_mib: u64,
    pub vram_kv_cache_mib: u64,
    pub vram_draft_mib: u64,
    pub vram_free_mib: u64,
    pub wddm_shared_gpu_spill_mib: u64,
    pub gpu_experts_loaded: u32,
    pub gpu_experts_total: u32,
    pub ram_total_mib: u64,
    pub ram_cold_experts_mib: u64,
    pub ram_ple_mib: u64,
    pub ram_kv_pinned_mib: u64,
    pub ram_process_rss_mib: u64,
    pub ram_free_mib: u64,
    pub kv_mode: Option<KvCacheMode>,
}

/// Panel 2: Token flow and prefill/decode latency profile.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TokenFlow {
    pub decode_tok_s: f64,
    pub decode_tok_s_3s_avg: f64,
    pub decode_tok_s_median: f64,
    pub prefill_tok_s: f64,
    pub first_engine_token_ms: Option<f64>,
    pub itl_current_ms: f64,
    pub itl_p50_ms: f64,
    pub itl_p95_ms: f64,
    pub prompt_prefix_cache_ratio: f64,
    pub context_tokens_used: u32,
    pub context_tokens_limit: u32,
    pub phase: String,
    pub prefill_tokens_total: u32,
    pub prefill_tokens_done: u32,
    pub decode_tokens_done: u32,
}

/// Panel 3: Speculative drafting telemetry (Embedded MTP).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SpeculationStats {
    pub mode: Option<DraftingMode>,
    pub drafts_offered: u64,
    pub drafts_accepted: u64,
    pub acceptance_rate: f64,
}

impl SpeculationStats {
    /// Computes acceptance ratio `drafts_accepted / drafts_offered` in `[0.0, 1.0]`.
    pub fn compute_acceptance_rate(offered: u64, accepted: u64) -> f64 {
        if offered == 0 {
            0.0
        } else {
            (accepted as f64 / offered as f64).clamp(0.0, 1.0)
        }
    }
}

/// Panel 4: GPU thermals, power, clocks, PCIe link throughput, and MoE cache hit rate.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HardwareBusStats {
    pub gpu_temp_c: u32,
    pub gpu_power_w: f32,
    pub gpu_clock_mhz: u32,
    pub gpu_mem_clock_mhz: u32,
    pub gpu_util_pct: u32,
    pub gpu_mem_ctrl_util_pct: u32,
    pub pcie_tx_mb_s: f64,
    pub pcie_rx_mb_s: f64,
    pub expert_hit_rate: Option<f64>,
    pub pcie_share: Option<f64>,
    pub disk_read_mb_s: f64,
    pub cpu_util_pct: f32,
}

/// Panel 5: Dual API gateway health summary.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GatewayStats {
    pub openai_listening: bool,
    pub openai_port: u16,
    pub anthropic_listening: bool,
    pub anthropic_port: u16,
    pub total_requests: u64,
    pub active_requests: u32,
}

/// Native PolyStrata (`strata-poly` + `serve/server.py`) engine telemetry summary.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PolyEngineTelemetry {
    pub version: String,
    pub expert_slots: u32,
    pub experts_total: u32,
    pub expert_cache_mib: u64,
    pub all_cached: bool,
    pub pool_workers: u32,
    pub vram_elastic: bool,
    pub ple_direct: bool,
    pub conversation_cache_parked: u32,
    pub conversation_cache_mib: u64,
    pub drafting: String,
    pub last_hit_rate: Option<f64>,
    pub last_decode_tok_s: Option<f64>,
    pub last_prompt_tok_s: Option<f64>,
    pub total_requests: u64,
    pub total_prompt_tokens: u64,
    pub total_output_tokens: u64,
    pub total_reused_tokens: u64,
}

/// Complete telemetry frame streamed over SSE to any UI or CLI consumer.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TelemetrySnapshot {
    pub timestamp_unix_ms: u64,
    pub allocation: AllocationMap,
    pub token_flow: TokenFlow,
    pub speculation: SpeculationStats,
    pub hardware: HardwareBusStats,
    pub gateway: GatewayStats,
    pub engine: Option<PolyEngineTelemetry>,
}

/// Parsed subset of PolyStrata's `GET /metrics` JSON response.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PolyMetricsSample {
    pub state: String,
    pub live_tok_s: Option<f64>,
    pub live_prefill_tok_s: Option<f64>,
    pub live_prompt_tokens: u32,
    pub live_prompt_read: u32,
    pub live_generated: u32,
    pub live_reused: u32,
    pub last_request_id: Option<String>,
    pub last_prompt_tokens: u64,
    pub last_prompt_ms: f64,
    pub last_output_tokens: u64,
    pub last_decode_ms: f64,
    pub last_decode_tok_s: Option<f64>,
    pub last_first_engine_token_s: Option<f64>,
    pub last_hit_rate: Option<f64>,
    pub last_pcie_share: Option<f64>,
    pub last_drafts_offered: u64,
    pub last_drafts_accepted: u64,
    pub totals_drafts_offered: u64,
    pub totals_drafts_accepted: u64,
    pub totals_requests: u64,
    pub totals_prompt_tokens: u64,
    pub totals_output_tokens: u64,
    pub totals_reused: u64,
    pub hw_disk_read_mb_s: f64,
    pub hw_cpu_pct: f32,
    pub engine: PolyEngineTelemetry,
}

/// Parses PolyStrata's `GET /metrics` JSON body into strongly typed `PolyMetricsSample`.
pub fn parse_polystrata_metrics(json_text: &str) -> Option<PolyMetricsSample> {
    let val: serde_json::Value = serde_json::from_str(json_text).ok()?;
    let eng = val.get("engine").unwrap_or(&serde_json::Value::Null);
    let live = val.get("live").unwrap_or(&serde_json::Value::Null);
    let totals = val.get("totals").unwrap_or(&serde_json::Value::Null);
    let hw = val.get("hardware").unwrap_or(&serde_json::Value::Null);
    let cc = val
        .get("conversation_cache")
        .unwrap_or(&serde_json::Value::Null);
    let last_req = val
        .get("requests")
        .and_then(|v| v.as_array())
        .and_then(|a| a.first());

    let mut sample = PolyMetricsSample {
        state: live
            .get("state")
            .and_then(|v| v.as_str())
            .unwrap_or("idle")
            .to_string(),
        live_tok_s: live.get("tok_s").and_then(|v| v.as_f64()),
        live_prefill_tok_s: live.get("prefill_tok_s_mean").and_then(|v| v.as_f64()),
        live_prompt_tokens: live
            .get("prompt_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32,
        live_prompt_read: live
            .get("prompt_read")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32,
        live_generated: live.get("generated").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
        live_reused: live.get("reused").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
        totals_drafts_offered: totals
            .get("drafts_offered")
            .and_then(|v| v.as_u64())
            .unwrap_or(0),
        totals_drafts_accepted: totals
            .get("drafts_accepted")
            .and_then(|v| v.as_u64())
            .unwrap_or(0),
        totals_requests: totals.get("requests").and_then(|v| v.as_u64()).unwrap_or(0),
        totals_prompt_tokens: totals
            .get("prompt_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0),
        totals_output_tokens: totals
            .get("output_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0),
        totals_reused: totals.get("reused").and_then(|v| v.as_u64()).unwrap_or(0),
        hw_disk_read_mb_s: hw
            .get("disk_read_mb")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0),
        hw_cpu_pct: hw.get("cpu").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
        ..Default::default()
    };

    if let Some(req) = last_req {
        sample.last_request_id = req.get("id").and_then(|v| v.as_str()).map(str::to_string);
        sample.last_prompt_tokens = req
            .get("prompt_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        sample.last_prompt_ms = req.get("prompt_ms").and_then(|v| v.as_f64()).unwrap_or(0.0);
        sample.last_output_tokens = req
            .get("output_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        sample.last_decode_ms = req.get("decode_ms").and_then(|v| v.as_f64()).unwrap_or(0.0);
        sample.last_decode_tok_s = req.get("decode_tok_s").and_then(|v| v.as_f64());
        sample.last_first_engine_token_s = req.get("first_engine_token_s").and_then(|v| v.as_f64());
        sample.last_hit_rate = req.get("hit_rate").and_then(|v| v.as_f64());
        sample.last_pcie_share = req.get("pcie_share").and_then(|v| v.as_f64());
        sample.last_drafts_offered = req
            .get("drafts_offered")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        sample.last_drafts_accepted = req
            .get("drafts_accepted")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
    }

    let last_prompt_tok_s = if sample.last_prompt_ms > 0.0 && sample.last_prompt_tokens > 0 {
        Some(sample.last_prompt_tokens as f64 / (sample.last_prompt_ms / 1000.0))
    } else {
        None
    };

    sample.engine = PolyEngineTelemetry {
        version: eng
            .get("version")
            .or_else(|| eng.get("engine"))
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string(),
        expert_slots: eng
            .get("expert_slots")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32,
        experts_total: eng.get("experts").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
        expert_cache_mib: eng
            .get("expert_cache_mib")
            .and_then(|v| v.as_u64())
            .unwrap_or(0),
        all_cached: eng.get("all_cached").and_then(|v| v.as_u64()).unwrap_or(0) != 0,
        pool_workers: eng
            .get("pool_workers")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32,
        vram_elastic: eng
            .get("vram_elastic")
            .and_then(|v| v.as_u64())
            .unwrap_or(0)
            != 0,
        ple_direct: eng.get("ple_direct").and_then(|v| v.as_u64()).unwrap_or(0) != 0,
        conversation_cache_parked: cc.get("parked").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
        conversation_cache_mib: cc.get("budget_mib").and_then(|v| v.as_u64()).unwrap_or(0),
        drafting: eng
            .get("drafting")
            .and_then(|v| v.as_str())
            .unwrap_or("auto")
            .to_string(),
        last_hit_rate: sample.last_hit_rate,
        last_decode_tok_s: sample.last_decode_tok_s,
        last_prompt_tok_s,
        total_requests: sample.totals_requests,
        total_prompt_tokens: sample.totals_prompt_tokens,
        total_output_tokens: sample.totals_output_tokens,
        total_reused_tokens: sample.totals_reused,
    };

    Some(sample)
}

/// Bounded ring buffer holding recent telemetry snapshots (default: 5 min @ 5 Hz = 1500 frames).
pub struct TelemetryRingBuffer {
    capacity: usize,
    frames: VecDeque<TelemetrySnapshot>,
}

impl TelemetryRingBuffer {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            frames: VecDeque::with_capacity(capacity.min(4096)),
        }
    }

    pub fn push(&mut self, frame: TelemetrySnapshot) {
        if self.frames.len() >= self.capacity {
            self.frames.pop_front();
        }
        self.frames.push_back(frame);
    }

    pub fn latest(&self) -> Option<&TelemetrySnapshot> {
        self.frames.back()
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }
}

/// Static allocation seed computed by `yttrium-planner` so live telemetry can
/// display exact VRAM/RAM segments alongside live PolyStrata `/metrics` updates.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PlanAllocationSeed {
    pub dense_trunk_mib: u64,
    pub output_embed_mib: u64,
    pub estimated_expert_cache_mib: u64,
    pub kv_cache_mib: u64,
    pub draft_overhead_mib: u64,
    pub vram_reserve_mib: u64,
    pub ram_cold_experts_mib: u64,
    pub ram_ple_mib: u64,
    pub ram_kv_pinned_mib: u64,
    pub total_experts: u32,
}

/// Shared atomic request counters updated live by `yttrium-gateway`.
#[derive(Debug, Clone, Default)]
pub struct GatewayCounters {
    pub total_requests: Arc<AtomicU64>,
    pub active_requests: Arc<AtomicU32>,
}

/// Computes `(avg_3s, median, p50_itl_ms, p95_itl_ms)` from recent non-zero decode speeds.
pub fn rolling_decode_stats(samples: &[f64]) -> (f64, f64, f64, f64) {
    if samples.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let tail_start = samples.len().saturating_sub(15);
    let tail = &samples[tail_start..];
    let avg_3s = tail.iter().sum::<f64>() / tail.len() as f64;

    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = sorted.len() / 2;
    let median = if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    };

    let mut itls: Vec<f64> = samples
        .iter()
        .filter(|&&s| s > 0.0)
        .map(|&s| 1000.0 / s)
        .collect();
    itls.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p50_itl = if median > 0.0 { 1000.0 / median } else { 0.0 };
    let p95_itl = if itls.is_empty() {
        0.0
    } else {
        let idx = ((itls.len() - 1) as f64 * 0.95).round() as usize;
        itls[idx.min(itls.len() - 1)]
    };
    (avg_3s, median, p50_itl, p95_itl)
}

/// Configuration for the live background `TelemetryCollector`.
#[derive(Debug, Clone)]
pub struct CollectorConfig {
    pub gpu_index: u32,
    pub vram_total_mib: u64,
    pub worker_base_url: String,
    pub worker_api_key: String,
    pub context_limit: u32,
    pub kv_mode: KvCacheMode,
    pub drafting_mode: DraftingMode,
    pub interval_ms: u64,
    pub gateway_stats: GatewayStats,
    pub allocation_seed: Option<PlanAllocationSeed>,
    pub gateway_counters: Option<GatewayCounters>,
}

/// Shared handle exposing the latest telemetry ring buffer and live SSE broadcast channel.
#[derive(Clone)]
pub struct TelemetryHub {
    pub ring: Arc<RwLock<TelemetryRingBuffer>>,
    pub tx: broadcast::Sender<TelemetrySnapshot>,
}

impl TelemetryHub {
    pub fn new(capacity: usize) -> Self {
        let (tx, _) = broadcast::channel(64);
        Self {
            ring: Arc::new(RwLock::new(TelemetryRingBuffer::new(capacity))),
            tx,
        }
    }

    pub async fn latest(&self) -> Option<TelemetrySnapshot> {
        self.ring.read().await.latest().cloned()
    }

    pub async fn history(&self, limit: usize) -> Vec<TelemetrySnapshot> {
        let guard = self.ring.read().await;
        let len = guard.frames.len();
        let skip = len.saturating_sub(limit);
        guard.frames.iter().skip(skip).cloned().collect()
    }

    /// Spawns a 5 Hz background loop scraping NVML, Win32 memory, and PolyStrata `GET /metrics`.
    pub fn spawn_collector(&self, cfg: CollectorConfig) -> tokio::task::JoinHandle<()> {
        let hub = self.clone();
        tokio::spawn(async move {
            let nvml = init_nvml().ok();
            let client = reqwest::Client::builder()
                .no_proxy()
                .timeout(Duration::from_millis(800))
                .build()
                .unwrap_or_default();
            let metrics_url = format!("{}/metrics", cfg.worker_base_url);
            let auth_header = format!("Bearer {}", cfg.worker_api_key);
            let mut decode_samples: VecDeque<f64> = VecDeque::with_capacity(60);

            let mut ticker = tokio::time::interval(Duration::from_millis(cfg.interval_ms.max(100)));
            loop {
                ticker.tick().await;
                let now_ms = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_millis() as u64)
                    .unwrap_or(0);

                let mut snap = TelemetrySnapshot {
                    timestamp_unix_ms: now_ms,
                    gateway: cfg.gateway_stats.clone(),
                    ..Default::default()
                };
                snap.allocation.vram_total_mib = cfg.vram_total_mib;
                snap.allocation.kv_mode = Some(cfg.kv_mode);
                if let Some(ref seed) = cfg.allocation_seed {
                    snap.allocation.vram_dense_trunk_mib =
                        seed.dense_trunk_mib + seed.output_embed_mib;
                    snap.allocation.vram_gpu_expert_cache_mib = seed.estimated_expert_cache_mib;
                    snap.allocation.vram_kv_cache_mib = seed.kv_cache_mib;
                    snap.allocation.vram_draft_mib = seed.draft_overhead_mib;
                    snap.allocation.gpu_experts_total = seed.total_experts;
                    snap.allocation.ram_cold_experts_mib = seed.ram_cold_experts_mib;
                    snap.allocation.ram_ple_mib = seed.ram_ple_mib;
                    snap.allocation.ram_kv_pinned_mib = seed.ram_kv_pinned_mib;
                }
                if let Some(ref counters) = cfg.gateway_counters {
                    snap.gateway.total_requests = counters.total_requests.load(Ordering::Relaxed);
                    snap.gateway.active_requests = counters.active_requests.load(Ordering::Relaxed);
                }
                snap.token_flow.context_tokens_limit = cfg.context_limit;
                snap.token_flow.phase = "idle".to_string();
                snap.speculation.mode = Some(cfg.drafting_mode);

                if let Some(ref n) = nvml
                    && let Ok(g) = sample_gpu_dynamic(n, cfg.gpu_index)
                {
                    snap.allocation.vram_free_mib = g.vram_free_mib;
                    snap.hardware.gpu_temp_c = g.temperature_c;
                    snap.hardware.gpu_power_w = g.power_w;
                    snap.hardware.gpu_clock_mhz = g.graphics_clock_mhz;
                    snap.hardware.gpu_mem_clock_mhz = g.memory_clock_mhz;
                    snap.hardware.gpu_util_pct = g.gpu_util_pct;
                    snap.hardware.gpu_mem_ctrl_util_pct = g.mem_ctrl_util_pct;
                    snap.hardware.pcie_tx_mb_s = g.pcie_tx_kb_s as f64 / 1024.0;
                    snap.hardware.pcie_rx_mb_s = g.pcie_rx_kb_s as f64 / 1024.0;
                }
                if let Ok(mem) = probe_memory() {
                    snap.allocation.ram_total_mib = mem.ram_total_mib;
                    snap.allocation.ram_free_mib = mem.ram_available_mib;
                    snap.allocation.ram_process_rss_mib = mem.commit_used_mib;
                }

                let mut req = client.get(&metrics_url);
                if !cfg.worker_api_key.is_empty() {
                    req = req.header("Authorization", &auth_header);
                }
                if let Ok(resp) = req.send().await
                    && resp.status().is_success()
                    && let Ok(text) = resp.text().await
                    && let Some(pm) = parse_polystrata_metrics(&text)
                {
                    snap.allocation.vram_gpu_expert_cache_mib = pm.engine.expert_cache_mib;
                    snap.allocation.gpu_experts_loaded = pm.engine.expert_slots;
                    if pm.engine.experts_total > 0 {
                        snap.allocation.gpu_experts_total = pm.engine.experts_total;
                    }

                    // Derive OS/WDDM overhead from NVML total used minus known PolyStrata allocations.
                    let total_used_mib = snap
                        .allocation
                        .vram_total_mib
                        .saturating_sub(snap.allocation.vram_free_mib);
                    let worker_est_mib = snap.allocation.vram_dense_trunk_mib
                        + snap.allocation.vram_gpu_expert_cache_mib
                        + snap.allocation.vram_kv_cache_mib
                        + snap.allocation.vram_draft_mib;
                    snap.allocation.vram_os_wddm_mib =
                        total_used_mib.saturating_sub(worker_est_mib);
                    if let Some(ref seed) = cfg.allocation_seed
                        && snap.allocation.vram_free_mib > 0
                        && snap.allocation.vram_free_mib < seed.vram_reserve_mib
                    {
                        snap.allocation.wddm_shared_gpu_spill_mib =
                            seed.vram_reserve_mib - snap.allocation.vram_free_mib;
                    }

                    snap.token_flow.phase = match pm.state.as_str() {
                        "reading" => "prefill".to_string(),
                        "generating" => "decode".to_string(),
                        other => other.to_string(),
                    };
                    snap.token_flow.prefill_tokens_total = pm.live_prompt_tokens;
                    snap.token_flow.prefill_tokens_done = pm.live_prompt_read;
                    snap.token_flow.decode_tokens_done = pm.live_generated;

                    if pm.state == "reading" || pm.state == "generating" {
                        snap.token_flow.context_tokens_used = pm
                            .live_prompt_tokens
                            .max(pm.live_prompt_read)
                            .saturating_add(pm.live_generated);
                        if pm.live_prompt_tokens > 0 {
                            snap.token_flow.prompt_prefix_cache_ratio = (pm.live_reused as f64
                                / pm.live_prompt_tokens as f64)
                                .clamp(0.0, 1.0);
                        }
                    } else if pm.last_prompt_tokens > 0 || pm.last_output_tokens > 0 {
                        snap.token_flow.context_tokens_used =
                            (pm.last_prompt_tokens + pm.last_output_tokens) as u32;
                        if pm.totals_prompt_tokens > 0 {
                            snap.token_flow.prompt_prefix_cache_ratio = (pm.totals_reused as f64
                                / pm.totals_prompt_tokens as f64)
                                .clamp(0.0, 1.0);
                        }
                    }

                    let current_decode = pm.live_tok_s.or(pm.last_decode_tok_s).unwrap_or(0.0);
                    let current_prefill = pm
                        .live_prefill_tok_s
                        .or(pm.engine.last_prompt_tok_s)
                        .unwrap_or(0.0);
                    snap.token_flow.decode_tok_s = current_decode;
                    snap.token_flow.prefill_tok_s = current_prefill;
                    snap.token_flow.first_engine_token_ms =
                        pm.last_first_engine_token_s.map(|s| s * 1000.0);

                    if pm.live_tok_s.is_some_and(|v| v > 0.0) {
                        if decode_samples.len() >= 60 {
                            decode_samples.pop_front();
                        }
                        decode_samples.push_back(current_decode);
                    } else if decode_samples.is_empty() && current_decode > 0.0 {
                        decode_samples.push_back(current_decode);
                    }
                    if current_decode > 0.0 {
                        snap.token_flow.itl_current_ms = 1000.0 / current_decode;
                    }
                    let slice: Vec<f64> = decode_samples.iter().copied().collect();
                    let (avg_3s, median, p50_itl, p95_itl) = rolling_decode_stats(&slice);
                    snap.token_flow.decode_tok_s_3s_avg = avg_3s;
                    snap.token_flow.decode_tok_s_median = median;
                    snap.token_flow.itl_p50_ms = p50_itl;
                    snap.token_flow.itl_p95_ms = p95_itl;

                    snap.speculation.drafts_offered = pm.totals_drafts_offered;
                    snap.speculation.drafts_accepted = pm.totals_drafts_accepted;
                    snap.speculation.acceptance_rate = SpeculationStats::compute_acceptance_rate(
                        pm.totals_drafts_offered,
                        pm.totals_drafts_accepted,
                    );

                    snap.hardware.expert_hit_rate = pm.last_hit_rate;
                    snap.hardware.pcie_share = pm.last_pcie_share;
                    snap.hardware.disk_read_mb_s = pm.hw_disk_read_mb_s;
                    snap.hardware.cpu_util_pct = pm.hw_cpu_pct;
                    snap.engine = Some(pm.engine);
                }

                hub.ring.write().await.push(snap.clone());
                let _ = hub.tx.send(snap);
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_real_polystrata_metrics_json() {
        let sample = r#"{
            "engine": {
                "version": "0.1.66",
                "expert_slots": 2625,
                "experts": 10496,
                "expert_cache_mib": 3785,
                "all_cached": 0,
                "pool_workers": 8,
                "vram_elastic": 1,
                "ple_direct": 0,
                "drafting": "mtp"
            },
            "live": {
                "state": "generating",
                "prompt_tokens": 128,
                "prompt_read": 128,
                "generated": 42,
                "reused": 64,
                "tok_s": 66.2,
                "prefill_tok_s_mean": 820.5
            },
            "requests": [
                {
                    "id": "abc123",
                    "prompt_tokens": 128,
                    "prompt_ms": 156.0,
                    "output_tokens": 128,
                    "decode_ms": 1933.5,
                    "decode_tok_s": 66.2,
                    "first_engine_token_s": 0.19,
                    "hit_rate": 0.832,
                    "pcie_share": 0.04,
                    "drafts_offered": 91,
                    "drafts_accepted": 72
                }
            ],
            "totals": {
                "requests": 2,
                "prompt_tokens": 256,
                "reused": 64,
                "output_tokens": 256,
                "drafts_offered": 170,
                "drafts_accepted": 135
            },
            "conversation_cache": { "parked": 1, "budget_mib": 2048 },
            "hardware": { "disk_read_mb": 0.5, "cpu": 28.4 }
        }"#;
        let pm = parse_polystrata_metrics(sample).expect("parse ok");
        assert_eq!(pm.state, "generating");
        assert_eq!(pm.engine.expert_slots, 2625);
        assert_eq!(pm.engine.experts_total, 10496);
        assert_eq!(pm.engine.expert_cache_mib, 3785);
        assert!((pm.live_tok_s.unwrap() - 66.2).abs() < 1e-6);
        assert!((pm.last_hit_rate.unwrap() - 0.832).abs() < 1e-6);
        assert_eq!(pm.totals_drafts_offered, 170);
        assert_eq!(pm.totals_drafts_accepted, 135);
        assert_eq!(pm.engine.conversation_cache_parked, 1);
    }

    #[test]
    fn rolling_stats_and_ring_buffer_work() {
        let mut rb = TelemetryRingBuffer::new(2);
        rb.push(TelemetrySnapshot {
            timestamp_unix_ms: 1,
            ..Default::default()
        });
        rb.push(TelemetrySnapshot {
            timestamp_unix_ms: 2,
            ..Default::default()
        });
        rb.push(TelemetrySnapshot {
            timestamp_unix_ms: 3,
            ..Default::default()
        });
        assert_eq!(rb.len(), 2);
        assert_eq!(rb.latest().unwrap().timestamp_unix_ms, 3);

        let (avg, median, p50, p95) = rolling_decode_stats(&[40.0, 50.0, 50.0, 60.0, 60.0]);
        assert!((avg - 52.0).abs() < 1e-6);
        assert!((median - 50.0).abs() < 1e-6);
        assert!((p50 - 20.0).abs() < 1e-6);
        assert!((p95 - 25.0).abs() < 1e-6);
    }
}
