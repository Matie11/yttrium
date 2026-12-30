export interface PcieLink {
  generation: number;
  width: number;
}

export interface GpuInfo {
  index: number;
  name: string;
  compute_major: number;
  compute_minor: number;
  vram_total_mib: number;
  vram_free_mib: number;
  pcie_link: PcieLink;
  pcie_max_link: PcieLink;
  driver_version: string;
}

export interface CpuTopology {
  brand: string;
  physical_cores: number;
  logical_processors: number;
  p_core_count: number;
  e_core_count: number;
  has_avx2: boolean;
  has_avx512: boolean;
  physical_core_mask: number;
}

export interface MemorySnapshot {
  ram_total_mib: number;
  ram_available_mib: number;
  commit_limit_mib: number;
  commit_used_mib: number;
}

export interface HardwareProfile {
  gpu: GpuInfo;
  cpu: CpuTopology;
  memory: MemorySnapshot;
  measured_ram_bw_gb_s: number | null;
  measured_pcie_h2d_gb_s: number | null;
}

export interface LocalLiveSample {
  vram_total_mib: number;
  vram_free_mib: number;
  gpu_temp_c: number;
  gpu_power_w: number;
  gpu_clock_mhz: number;
  gpu_mem_clock_mhz: number;
  gpu_util_pct: number;
  gpu_mem_ctrl_util_pct: number;
  pcie_tx_mb_s: number;
  pcie_rx_mb_s: number;
  ram_total_mib: number;
  ram_available_mib: number;
  commit_used_mib: number;
  commit_limit_mib: number;
}

export interface LocalModelEntry {
  name: string;
  path: string;
  size_bytes: number;
  shard_count: number;
  sibling_mmprojs: string[];
}

export interface MoeTensorMap {
  primary_path: string;
  shards: string[];
  arch_name: string;
  classification: "moe" | "dense";
  layer_count: number;
  expert_count: number;
  active_experts: number;
  head_count_kv: number;
  key_length: number;
  value_length: number;
  max_context_length: number;
  has_mtp_head: boolean;
  total_file_bytes: number;
  total_trunk_bytes: number;
  total_shared_expert_bytes: number;
  total_routed_expert_bytes: number;
  total_ple_bytes: number;
  total_mtp_bytes: number;
  total_output_embed_bytes: number;
  routed_bytes_per_layer: number[];
}

export interface SamplingConfig {
  temperature: number;
  top_p: number;
  top_k: number;
  min_p: number;
  presence_penalty?: number;
  repeat_penalty: number;
}

export type KvCacheMode =
  | "auto"
  | "fp16"
  | "q8_0"
  | "int8"
  | "int8_k"
  | "fp8"
  | "kv_block_cache_fp16"
  | "kv_block_cache_q8";

export type DraftingMode = "auto" | "off" | "mtp";
export type PleMode = "auto" | "mmap" | "direct";
export type ReasoningEffort = "off" | "low" | "high" | "xhigh";

export interface ModelProfile {
  id: string;
  name: string;
  gguf_path: string;
  context_size: number;
  kv_mode: KvCacheMode;
  kv_resident?: number | null;
  drafting: DraftingMode;
  draft_vocab_file?: string | null;
  draft_head_q4: boolean;
  vram_pool: boolean;
  vram_reserve_mib: number;
  assume_wddm_eviction?: boolean;
  desktop_vram_floor_mib?: number;
  strict_vram_guard?: boolean;
  max_vram_mib: number | null;
  ple_mode: PleMode;
  ple_gguf_path?: string | null;
  ram_experts_mib: number | null;
  lock_experts: boolean;
  expert_profile_path?: string | null;
  expert_swaps?: number | null;
  stage_ring: boolean;
  stage_next: boolean;
  conversation_cache_mib?: number | null;
  radix_prefix: boolean;
  parallel: number;
  cpu_threads_override: number | null;
  reasoning_effort: ReasoningEffort;
  sampling: SamplingConfig | null;
  mmproj_path: string | null;
  mmproj_cpu_only: boolean;
}

export interface HfFileInfo {
  path: string;
  size_bytes: number;
  sha256: string | null;
  download_url: string;
}

export interface HfModelSummary {
  id: string;
  author: string;
  name: string;
  downloads: number;
  likes: number;
  gated: boolean;
  pipeline_tag: string | null;
  tags: string[];
  last_modified: string | null;
  polystrata_family?: string | null;
}

export interface AppPathsInfo {
  app_data_dir: string;
  models_dir: string;
  profiles_dir: string;
}

export interface RuntimeStatus {
  ready: boolean;
  polystrata_version: string;
  installed_version?: string | null;
  update_available?: boolean;
  install_root: string;
  engine_binary: string | null;
  terminal_dir: string | null;
  python_exe: string | null;
  cuda_dlls_ready: boolean;
  missing: string[];
}

export interface RuntimeInstallProgress {
  step_index: number;
  step_count: number;
  step_label: string;
  downloaded_bytes: number;
  total_bytes: number | null;
  detail: string;
}

export interface AppUpdateStatus {
  current_version: string;
  latest_version: string;
  latest_tag: string;
  update_available: boolean;
  release_name: string;
  release_notes: string;
  release_url: string;
  published_at: string | null;
  installer_name: string | null;
  installer_url: string | null;
  installer_size_bytes: number | null;
  sha256_sums_url: string | null;
}

export interface AppUpdateProgress {
  stage: string;
  downloaded_bytes: number;
  total_bytes: number | null;
  detail: string;
}

export interface RemoteFitReport {
  arch_name: string;
  classification: "moe" | "dense";
  polystrata_supported: boolean;
  layer_count: number;
  expert_count: number;
  active_experts: number;
  total_size_mib: number;
  fits_moe_policy: boolean;
  fits_ram: boolean;
  advisories: string[];
}

export interface DownloadResult {
  path: string;
  bytes_total: number;
  resumed_from_bytes: number;
  sha256: string;
  verified: boolean;
}

export interface HubDownloadProgressEvent {
  file_index: number;
  file_count: number;
  file_path: string;
  downloaded_bytes: number;
  total_bytes: number | null;
  resumed_from_bytes: number;
}

export interface AllocationMap {
  vram_total_mib: number;
  vram_os_wddm_mib: number;
  vram_dense_trunk_mib: number;
  vram_gpu_expert_cache_mib: number;
  vram_kv_cache_mib: number;
  vram_draft_mib: number;
  vram_free_mib: number;
  wddm_shared_gpu_spill_mib: number;
  gpu_experts_loaded: number;
  gpu_experts_total: number;
  ram_total_mib: number;
  ram_cold_experts_mib: number;
  ram_ple_mib: number;
  ram_kv_pinned_mib: number;
  ram_process_rss_mib: number;
  ram_free_mib: number;
  kv_mode: string | null;
}

export interface TokenFlow {
  decode_tok_s: number;
  decode_tok_s_3s_avg: number;
  decode_tok_s_median: number;
  prefill_tok_s: number;
  first_engine_token_ms: number | null;
  itl_current_ms: number;
  itl_p50_ms: number;
  itl_p95_ms: number;
  prompt_prefix_cache_ratio: number;
  context_tokens_used: number;
  context_tokens_limit: number;
  phase: string;
  prefill_tokens_total: number;
  prefill_tokens_done: number;
  decode_tokens_done: number;
}

export interface SpeculationStats {
  mode: string | null;
  drafts_offered: number;
  drafts_accepted: number;
  acceptance_rate: number;
}

export interface HardwareBusStats {
  gpu_temp_c: number;
  gpu_power_w: number;
  gpu_clock_mhz: number;
  gpu_mem_clock_mhz: number;
  gpu_util_pct: number;
  gpu_mem_ctrl_util_pct: number;
  pcie_tx_mb_s: number;
  pcie_rx_mb_s: number;
  expert_hit_rate: number | null;
  pcie_share: number | null;
  disk_read_mb_s: number;
  cpu_util_pct: number;
}

export interface GatewayStats {
  openai_listening: boolean;
  openai_port: number;
  anthropic_listening: boolean;
  anthropic_port: number;
  total_requests: number;
  active_requests: number;
}

export interface PolyEngineTelemetry {
  version: string;
  expert_slots: number;
  experts_total: number;
  expert_cache_mib: number;
  all_cached: boolean;
  pool_workers: number;
  vram_elastic: boolean;
  ple_direct: boolean;
  conversation_cache_parked: number;
  conversation_cache_mib: number;
  drafting: string;
  last_hit_rate: number | null;
  last_decode_tok_s: number | null;
  last_prompt_tok_s: number | null;
  total_requests: number;
  total_prompt_tokens: number;
  total_output_tokens: number;
  total_reused_tokens: number;
}

export interface TelemetrySnapshot {
  timestamp_unix_ms: number;
  allocation: AllocationMap;
  token_flow: TokenFlow;
  speculation: SpeculationStats;
  hardware: HardwareBusStats;
  gateway: GatewayStats;
  engine: PolyEngineTelemetry | null;
}

export interface EndpointMeta {
  base_url: string;
  port: number;
  model: string;
  loaded_model?: string;
  model_override?: string | null;
  enabled: boolean;
  key_suffix: string;
}

export interface PublicEndpoints {
  openai: EndpointMeta;
  anthropic: EndpointMeta;
}

export interface EndpointKeys {
  openai_key: string;
  anthropic_key: string;
  openai_base_url: string;
  anthropic_base_url: string;
  require_api_key: boolean;
  openai_model_override: string | null;
  anthropic_model_override: string | null;
}

export interface EndpointModelOverrides {
  openai_model_override: string | null;
  anthropic_model_override: string | null;
  openai_effective_model: string;
  anthropic_effective_model: string;
}

export interface EndpointTestResult {
  ok: boolean;
  status: number;
  latency_ms: number;
  reply: string;
  model?: string | null;
  error: string | null;
}

export interface VramBreakdown {
  vram_total_mib: number;
  os_desktop_vram_mib: number;
  nvml_currently_used_mib: number;
  wddm_reclaimable_mib: number;
  dense_trunk_mib: number;
  output_embed_mib: number;
  kv_cache_mib: number;
  draft_overhead_mib: number;
  vision_vram_mib: number;
  runtime_scratch_mib: number;
  estimated_expert_cache_mib: number;
  vram_reserve_mib: number;
  total_mib: number;
  predicted_free_after_load_mib: number;
}

export interface ExecutionPlan {
  arch_name: string;
  is_moe: boolean;
  layer_count: number;
  total_experts: number;
  estimated_gpu_experts: number;
  context_size: number;
  resolved_kv_mode: string;
  kv_resident: number | null;
  resolved_drafting: string;
  draft_vocab_file: string | null;
  draft_head_q4: boolean;
  resolved_ple_mode: string;
  ple_gguf_path: string | null;
  vram_pool: boolean;
  vram_reserve_mib: number;
  strict_vram_guard: boolean;
  max_vram_mib: number | null;
  resolved_ram_experts_mib: number | null;
  lock_experts: boolean;
  expert_profile_path: string | null;
  expert_swaps: number | null;
  stage_ring: boolean;
  stage_next: boolean;
  conversation_cache_mib: number | null;
  radix_prefix: boolean;
  parallel: number;
  cpu_threads: number;
  reasoning_effort: string;
  sampling: SamplingConfig | null;
  estimated_vram_mib: number;
  estimated_ram_mib: number;
  ram_cold_experts_mib: number;
  ram_ple_mib: number;
  ram_kv_pinned_mib: number;
  vram_breakdown: VramBreakdown;
  advisories: string[];
}

export interface EngineLaunchInfo {
  model_alias: string;
  openai_url: string;
  anthropic_url: string;
  control_url: string;
  plan: ExecutionPlan;
}

export type DeckView = "telemetry" | "hub" | "engine" | "benchmarks" | "gateway";
