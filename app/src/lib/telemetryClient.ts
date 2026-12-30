import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import type {
  AppPathsInfo,
  AppUpdateProgress,
  AppUpdateStatus,
  DownloadResult,
  EngineLaunchInfo,
  EndpointKeys,
  EndpointModelOverrides,
  EndpointTestResult,
  ExecutionPlan,
  HardwareProfile,
  HfFileInfo,
  HfModelSummary,
  HubDownloadProgressEvent,
  LocalLiveSample,
  LocalModelEntry,
  ModelProfile,
  MoeTensorMap,
  PublicEndpoints,
  RemoteFitReport,
  RuntimeInstallProgress,
  RuntimeStatus,
  TelemetrySnapshot,
} from "../types/telemetry";

export const CONTROL_BASE = "http://127.0.0.1:7860";

declare global {
  interface Window {
    __TAURI_INTERNALS__?: Record<string, unknown>;
  }
}

export function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && Boolean(window.__TAURI_INTERNALS__);
}

export async function invokeProbeHardware(gpu = 0): Promise<HardwareProfile | null> {
  if (!isTauriRuntime()) return null;
  try {
    return await invoke<HardwareProfile>("probe_local_hardware", { gpu });
  } catch {
    return null;
  }
}

export async function invokeSampleHardware(gpu = 0): Promise<LocalLiveSample | null> {
  if (!isTauriRuntime()) return null;
  try {
    return await invoke<LocalLiveSample>("sample_local_hardware", { gpu });
  } catch {
    return null;
  }
}

export async function invokeListLocalModels(extraDir?: string): Promise<LocalModelEntry[]> {
  if (!isTauriRuntime()) return [];
  try {
    return await invoke<LocalModelEntry[]>("list_local_models", {
      extraDir: extraDir?.trim() ? extraDir.trim() : null,
    });
  } catch {
    return [];
  }
}

export async function invokeGetAppPaths(): Promise<AppPathsInfo | null> {
  if (!isTauriRuntime()) return null;
  try {
    return await invoke<AppPathsInfo>("get_app_paths");
  } catch {
    return null;
  }
}

export async function invokeCheckRuntimeStatus(): Promise<RuntimeStatus | null> {
  if (!isTauriRuntime()) return null;
  try {
    return await invoke<RuntimeStatus>("check_runtime_status");
  } catch {
    return null;
  }
}

export async function invokeInstallRuntime(): Promise<RuntimeStatus> {
  return await invoke<RuntimeStatus>("install_runtime");
}

export async function listenRuntimeSetupProgress(
  handler: (event: RuntimeInstallProgress) => void,
): Promise<UnlistenFn> {
  if (!isTauriRuntime()) return () => {};
  return await listen<RuntimeInstallProgress>("runtime-setup-progress", (ev) => {
    handler(ev.payload);
  });
}

export async function invokeCheckAppUpdate(): Promise<AppUpdateStatus | null> {
  if (!isTauriRuntime()) return null;
  return await invoke<AppUpdateStatus>("check_app_update");
}

export async function invokeInstallAppUpdate(): Promise<string> {
  return await invoke<string>("install_app_update");
}

export async function listenAppUpdateProgress(
  handler: (event: AppUpdateProgress) => void,
): Promise<UnlistenFn> {
  if (!isTauriRuntime()) return () => {};
  return await listen<AppUpdateProgress>("app-update-progress", (ev) => {
    handler(ev.payload);
  });
}

export async function invokePickModelFile(): Promise<string | null> {
  if (!isTauriRuntime()) return null;
  return await invoke<string | null>("pick_model_file");
}

export async function invokePickDirectory(initial?: string): Promise<string | null> {
  if (!isTauriRuntime()) return null;
  return await invoke<string | null>("pick_directory", {
    initial: initial?.trim() ? initial.trim() : null,
  });
}

const LS_PROFILES_KEY = "yttrium_user_profiles_v1";
const LS_LAST_SESSION_KEY = "yttrium_last_session_v1";

export async function invokeSaveUserProfile(profile: ModelProfile): Promise<string> {
  if (isTauriRuntime()) {
    return await invoke<string>("save_user_profile", { profile });
  }
  const existing = await invokeListUserProfiles();
  const slug = profile.id.trim().toLowerCase().replace(/[^a-z0-9_-]+/g, "-") || "default-profile";
  const normalized = { ...profile, id: slug };
  const next = [...existing.filter((p) => p.id !== slug), normalized];
  localStorage.setItem(LS_PROFILES_KEY, JSON.stringify(next));
  localStorage.setItem(LS_LAST_SESSION_KEY, JSON.stringify(normalized));
  return `localStorage:${slug}`;
}

export async function invokeListUserProfiles(): Promise<ModelProfile[]> {
  if (isTauriRuntime()) {
    try {
      return await invoke<ModelProfile[]>("list_user_profiles");
    } catch {
      return [];
    }
  }
  try {
    const raw = localStorage.getItem(LS_PROFILES_KEY);
    return raw ? (JSON.parse(raw) as ModelProfile[]) : [];
  } catch {
    return [];
  }
}

export async function invokeDeleteUserProfile(id: string): Promise<void> {
  if (isTauriRuntime()) {
    await invoke("delete_user_profile", { id });
    return;
  }
  const existing = await invokeListUserProfiles();
  localStorage.setItem(
    LS_PROFILES_KEY,
    JSON.stringify(existing.filter((p) => p.id !== id)),
  );
}

export async function invokeLoadLastSession(): Promise<ModelProfile | null> {
  if (isTauriRuntime()) {
    try {
      return await invoke<ModelProfile | null>("load_last_session");
    } catch {
      return null;
    }
  }
  try {
    const raw = localStorage.getItem(LS_LAST_SESSION_KEY);
    return raw ? (JSON.parse(raw) as ModelProfile) : null;
  } catch {
    return null;
  }
}

export async function invokeInspectModel(path: string): Promise<MoeTensorMap> {
  return await invoke<MoeTensorMap>("inspect_local_model", { path });
}

export async function invokeComputePlan(
  profile: ModelProfile,
  gpu = 0,
): Promise<ExecutionPlan> {
  return await invoke<ExecutionPlan>("compute_execution_plan", { profile, gpu });
}

export async function invokeHfSearchModels(
  query: string,
  sort = "downloads",
  limit = 24,
  hfToken?: string,
): Promise<HfModelSummary[]> {
  if (isTauriRuntime()) {
    return await invoke<HfModelSummary[]>("hf_search_models", {
      query,
      sort,
      limit,
      hfToken: hfToken?.trim() ? hfToken.trim() : null,
    });
  }
  // Browser-preview read-only fallback against public Hugging Face REST API (strictly PolyStrata).
  const params = new URLSearchParams({
    filter: "gguf",
    sort,
    direction: "-1",
    limit: "100",
  });
  const trimmed = query.trim();
  params.set("search", trimmed || "Qwen4-35B-A3B");
  const headers: Record<string, string> = {};
  if (hfToken?.trim()) headers.Authorization = `Bearer ${hfToken.trim()}`;
  const resp = await fetch(`https://huggingface.co/api/models?${params.toString()}`, { headers });
  if (!resp.ok) throw new Error(`Hugging Face API returned HTTP ${resp.status}`);
  const raw = (await resp.json()) as Array<Record<string, unknown>>;
  const excludeRegex = /(dflash|dblaze|dspark|control[-_]?vector|lora|deepseek[-_]?v4[._]1|deepseek41)/i;
  const polyRegex =
    /(qwen[-_]?4|nemochonk|nemo[-_]?chonk|mistral[-_]?5[-_]?nano|qwen3[._-]6|qwen3\.5.*(?:35b|a3b|moe)|qwen3[-_]?next|gemma[-_]?4.*(?:26b|a4b|moe)|lfm2\.5[-_]?24b|inkling[-_]?2|ornith|tiel[-_]?coder|occamy|groot[-_]?19b|flint[-_.]?40b|clover[-_]?35b|kolibri[-_]?1|laguna[-_]?s|glm[-_]?5\.3|deepseek[-_]?v4)/i;
  return raw
    .map((item): HfModelSummary | null => {
      const id = typeof item.id === "string" ? item.id : typeof item.modelId === "string" ? item.modelId : null;
      if (!id || excludeRegex.test(id) || !polyRegex.test(id)) return null;
      const slash = id.indexOf("/");
      const author =
        typeof item.author === "string" && item.author
          ? item.author
          : slash > 0
            ? id.slice(0, slash)
            : "huggingface";
      const name = slash >= 0 ? id.slice(slash + 1) : id;
      const gatedVal = item.gated;
      const gated =
        gatedVal === true ||
        (typeof gatedVal === "string" && gatedVal.length > 0 && gatedVal.toLowerCase() !== "false");
      return {
        id,
        author,
        name,
        downloads: typeof item.downloads === "number" ? item.downloads : 0,
        likes: typeof item.likes === "number" ? item.likes : 0,
        gated,
        pipeline_tag: typeof item.pipeline_tag === "string" ? item.pipeline_tag : null,
        tags: Array.isArray(item.tags) ? item.tags.filter((t): t is string => typeof t === "string") : [],
        last_modified: typeof item.lastModified === "string" ? item.lastModified : null,
        polystrata_family: "PolyStrata Compatible",
      };
    })
    .filter((v): v is HfModelSummary => v !== null)
    .slice(0, limit);
}

export async function invokeHfListGguf(
  repoId: string,
  revision: string,
  hfToken?: string,
): Promise<HfFileInfo[]> {
  if (isTauriRuntime()) {
    return await invoke<HfFileInfo[]>("hf_list_gguf", {
      repoId,
      revision,
      hfToken: hfToken?.trim() ? hfToken.trim() : null,
    });
  }
  const headers: Record<string, string> = {};
  if (hfToken?.trim()) headers.Authorization = `Bearer ${hfToken.trim()}`;
  const resp = await fetch(
    `https://huggingface.co/api/models/${repoId}/tree/${revision}?recursive=true`,
    { headers },
  );
  if (!resp.ok) throw new Error(`Hugging Face tree API returned HTTP ${resp.status}`);
  const entries = (await resp.json()) as Array<{
    type: string;
    path: string;
    size?: number;
    lfs?: { oid: string; size: number };
  }>;
  return entries
    .filter((e) => e.type === "file" && e.path.toLowerCase().endsWith(".gguf"))
    .map((e) => ({
      path: e.path,
      size_bytes: e.lfs?.size ?? e.size ?? 0,
      sha256: e.lfs?.oid ?? null,
      download_url: `https://huggingface.co/${repoId}/resolve/${revision}/${e.path}`,
    }))
    .sort((a, b) => a.path.localeCompare(b.path));
}

export async function invokeHfCheckFit(
  url: string,
  totalBytes: number,
  hfToken?: string,
  gpu = 0,
): Promise<RemoteFitReport> {
  return await invoke<RemoteFitReport>("hf_check_fit", {
    url,
    totalBytes,
    hfToken: hfToken?.trim() ? hfToken.trim() : null,
    gpu,
  });
}

export async function invokeHfDownloadFiles(
  files: HfFileInfo[],
  destDir: string,
  hfToken?: string,
): Promise<DownloadResult[]> {
  return await invoke<DownloadResult[]>("hf_download_files", {
    files,
    destDir,
    hfToken: hfToken?.trim() ? hfToken.trim() : null,
  });
}

export async function listenHubProgress(
  handler: (event: HubDownloadProgressEvent) => void,
): Promise<UnlistenFn> {
  if (!isTauriRuntime()) {
    return () => {};
  }
  return await listen<HubDownloadProgressEvent>("hub-download-progress", (ev) => {
    handler(ev.payload);
  });
}

export async function invokeStartEngine(
  profile: ModelProfile,
  gpu = 0,
): Promise<EngineLaunchInfo> {
  return await invoke<EngineLaunchInfo>("start_engine", {
    profile,
    gpu,
    workerBinary: null,
  });
}

export async function invokeStopEngine(): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("stop_engine");
}

export async function invokeGetEndpointKeys(): Promise<EndpointKeys | null> {
  if (!isTauriRuntime()) return null;
  try {
    return await invoke<EndpointKeys>("get_endpoint_keys");
  } catch {
    return null;
  }
}

export async function invokeSetGatewayAuth(requireApiKey: boolean): Promise<boolean> {
  if (!isTauriRuntime()) return requireApiKey;
  return await invoke<boolean>("set_gateway_auth", { requireApiKey });
}

export async function invokeSetEndpointModelOverride(
  protocol: "openai" | "anthropic" | "both",
  modelId: string | null,
): Promise<EndpointModelOverrides | null> {
  if (!isTauriRuntime()) return null;
  return await invoke<EndpointModelOverrides>("set_endpoint_model_override", {
    protocol,
    modelId,
  });
}

export async function invokeTestEndpoint(
  protocol: "openai" | "anthropic",
): Promise<EndpointTestResult> {
  if (!isTauriRuntime()) {
    return {
      ok: false,
      status: 0,
      latency_ms: 0,
      reply: "",
      error: "Live endpoint test requires the native yttrium-deck.exe desktop app.",
    };
  }
  return await invoke<EndpointTestResult>("test_endpoint", { protocol });
}

export async function invokeEngineStatus(): Promise<boolean> {
  if (!isTauriRuntime()) return false;
  try {
    return await invoke<boolean>("engine_runtime_status");
  } catch {
    return false;
  }
}

export interface LiveBootstrap {
  model: string;
  hardware: HardwareProfile | null;
  endpoints: PublicEndpoints | null;
  plan: ExecutionPlan | null;
  history: TelemetrySnapshot[];
}

export async function fetchLiveBootstrap(signal?: AbortSignal): Promise<LiveBootstrap | null> {
  try {
    const statusResp = await fetch(`${CONTROL_BASE}/api/v1/status`, { signal });
    if (!statusResp.ok) return null;
    const statusJson = (await statusResp.json()) as { status: string; model?: string };

    const [hwResp, epResp, planResp, histResp] = await Promise.all([
      fetch(`${CONTROL_BASE}/api/v1/hardware`, { signal }).catch(() => null),
      fetch(`${CONTROL_BASE}/api/v1/endpoints`, { signal }).catch(() => null),
      fetch(`${CONTROL_BASE}/api/v1/plan`, { signal }).catch(() => null),
      fetch(`${CONTROL_BASE}/api/v1/telemetry/history`, { signal }).catch(() => null),
    ]);

    const hardware = hwResp?.ok ? ((await hwResp.json()) as HardwareProfile) : null;
    const endpoints = epResp?.ok ? ((await epResp.json()) as PublicEndpoints) : null;
    const planRaw = planResp?.ok ? ((await planResp.json()) as Partial<ExecutionPlan>) : null;
    const plan =
      planRaw && typeof planRaw.context_size === "number" ? (planRaw as ExecutionPlan) : null;
    const history = histResp?.ok ? ((await histResp.json()) as TelemetrySnapshot[]) : [];

    return {
      model: statusJson.model ?? "yttrium-moe",
      hardware,
      endpoints,
      plan,
      history,
    };
  } catch {
    return null;
  }
}

export function openTelemetryStream(
  onSnapshot: (snap: TelemetrySnapshot) => void,
  onError: () => void,
): () => void {
  const es = new EventSource(`${CONTROL_BASE}/api/v1/telemetry/stream`);
  es.onmessage = (event) => {
    try {
      const parsed = JSON.parse(event.data) as TelemetrySnapshot;
      onSnapshot(parsed);
    } catch {
      // Ignore malformed keepalive frames.
    }
  };
  es.onerror = () => {
    onError();
  };
  return () => es.close();
}

export function formatKvLabel(mode: string | null | undefined): string {
  switch (mode) {
    case "kv_block_cache_q8":
      return "KV Block Cache · Q8_0";
    case "kv_block_cache_fp16":
      return "KV Block Cache · FP16";
    case "q8_0":
      return "Q8_0";
    case "int8":
      return "INT8";
    case "int8_k":
      return "INT8-K / FP16-V";
    case "fp8":
      return "FP8";
    case "fp16":
      return "FP16";
    case "auto":
      return "Auto (Adaptive Exact)";
    default:
      return mode ?? "—";
  }
}

export function formatSpecLabel(mode: string | null | undefined): string {
  switch (mode) {
    case "mtp":
      return "Embedded MTP";
    case "off":
      return "Disabled";
    case "auto":
      return "Auto";
    default:
      return mode ?? "Inactive";
  }
}
