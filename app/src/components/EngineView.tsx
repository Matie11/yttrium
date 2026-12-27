import {
  Check,
  Copy,
  Download,
  Flame,
  FolderOpen,
  Play,
  RotateCcw,
  Save,
  ShieldAlert,
  ShieldCheck,
  Square,
  Trash2,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import {
  formatKvLabel,
  formatSpecLabel,
  invokeComputePlan,
  invokeDeleteUserProfile,
  invokeInspectModel,
  invokeListUserProfiles,
  invokeLoadLastSession,
  invokePickModelFile,
  invokeSaveUserProfile,
  invokeStartEngine,
  isTauriRuntime,
} from "../lib/telemetryClient";
import type {
  DeckView,
  DraftingMode,
  ExecutionPlan,
  HardwareProfile,
  KvCacheMode,
  LocalModelEntry,
  ModelProfile,
  MoeTensorMap,
  PleMode,
  ReasoningEffort,
  SamplingConfig,
} from "../types/telemetry";

interface DocEntry {
  title: string;
  flag: string;
  summary: string;
  detail: string;
  tip: string;
}

const PARAM_DOCS: Record<string, DocEntry> = {
  overview: {
    title: "PolyStrata Parameter Deep-Dive",
    flag: "hover any control",
    summary:
      "Inspect any exact KV cache, lossless speculative drafting, PLE table, or RAM pooling knob.",
    detail:
      "Yttrium natively orchestrates PolyStrata (`strata-poly`) with 100% native GGUF weights, 100% exact MoE routing (zero expert skipping or deferral), dynamic 2 MiB VRAM pooling, automatic GGUF tokenizer extraction, and Windows Job Object lifecycle safety.",
    tip: "Leave KV Mode and Drafting on Auto so the planner automatically matches your GPU VRAM, compute capability, and model architecture.",
  },
  kv_mode: {
    title: "Exact KV Cache & RAM Block Cache",
    flag: "--kv q8_0|fp16|int8|fp8 [--kv-block-cache]",
    summary: "Controls exact full-history KV cache precision and RAM offloading.",
    detail:
      "Auto picks the highest-fidelity KV format supported by the loaded architecture and GPU: exact Q8_0 Block Cache on Qwen4 (<=12 GB VRAM, >22.5K context), INT8 on Gemma 4, FP8 on Inkling 2 (SM80+), Q8_0 where supported, and FP16 elsewhere.",
    tip: "Keep Auto for optimal quality across any architecture and context window.",
  },
  drafting: {
    title: "Lossless Speculative Drafting (Embedded MTP)",
    flag: "--draft-vocab-file ... --draft-head-q4 --leviathan",
    summary: "Predicts multiple future tokens per verify step with zero output quality loss.",
    detail:
      "Combining curated EN+CJK draft_vocab.bin with --draft-head-q4 shrinks the draft LM head from 220.6 MiB to 116.8 MiB with 0% quality loss (target output.weight stays untouched, verified bit-exact). Byte-identical F32 rollback snapshots and --leviathan rejection sampling stay enabled.",
    tip: "Keep Auto (Embedded MTP) + --draft-head-q4 enabled for free lossless decode speedup.",
  },
  ram_experts: {
    title: "Cold Expert RAM Mapping",
    flag: "--ram-experts-mib -1 | N",
    summary: "Controls how much host RAM strata-poly uses for experts outside VRAM.",
    detail:
      "On 32 GB RAM PCs, setting -1 maps all cold experts into OS page cache so they serve at ~40 GB/s RAM bandwidth instead of throttling to a 1 GB cap and reading from SSD (zero quality loss).",
    tip: "Use -1 (All Mapped) on >=32 GB RAM; use Auto or 6144 MiB on 16 GB laptops.",
  },
  ple: {
    title: "Qwen4 PLE N-Gram Table Policy",
    flag: "--ple-mmap | --ple-direct",
    summary: "Selects OS mmap vs unbuffered Direct SSD reader for Qwen4's 11.5 GiB PLE table.",
    detail:
      "Mmap gives fastest prefill when RAM >= 32 GB. --ple-direct keeps PLE out of RAM (~100 MiB cache) so larger 4-bit quants like UD-Q4_K_XL keep all cold experts in RAM on 32 GB systems (zero quality loss).",
    tip: "Use Auto (Mmap on 32 GB RAM) or Direct if loading a >34 GB GGUF on 32 GB RAM.",
  },
  sampling: {
    title: "Default Sampling & Lossless Leviathan Rejection",
    flag: "sampling.* + --leviathan (always active with drafting)",
    summary: "Controls default temperature, top-p, top-k (0..64), and presence penalty for API requests.",
    detail:
      "Whenever speculative drafting is active, Yttrium always enables PolyStrata's --leviathan lossless rejection sampling so stochastic API requests (temperature > 0) keep speculative drafting active with zero quality drift while greedy (T=0) stays untouched.",
    tip: "Use Engine Default to let clients control sampling, Greedy (0.0) for deterministic code, Thinking (0.6) for reasoning, or Chat (0.7).",
  },
};

const KV_OPTIONS: { value: KvCacheMode; title: string; desc: string }[] = [
  {
    value: "auto",
    title: "Auto (Adaptive Exact)",
    desc: "Picks optimal exact format per architecture, GPU & context",
  },
  {
    value: "kv_block_cache_q8",
    title: "KV Block Cache · Q8_0",
    desc: "Exact full-history Q8_0 in RAM (Qwen4 >22.5K ctx)",
  },
  {
    value: "kv_block_cache_fp16",
    title: "KV Block Cache · FP16",
    desc: "Exact uncompressed FP16 in RAM (Qwen4 >22.5K ctx)",
  },
  { value: "q8_0", title: "VRAM Q8_0", desc: "8-bit KV in VRAM (~98–100% FP16 parity where supported)" },
  { value: "fp16", title: "VRAM FP16", desc: "Uncompressed FP16 KV cache in VRAM (universal)" },
  { value: "int8", title: "VRAM INT8 (Gemma 4)", desc: "Split INT8 KV for Gemma 4 MoE" },
  { value: "int8_k", title: "VRAM INT8-K / FP16-V", desc: "INT8 keys + FP16 values for Gemma 4 MoE" },
  { value: "fp8", title: "VRAM FP8 (Inkling 2)", desc: "8-bit FP8 KV for Inkling 2 (SM80+)" },
];

const CTX_PRESETS = [8192, 16384, 32768, 65536, 98304, 131072, 262144];

interface EngineViewProps {
  hardware: HardwareProfile | null;
  localModels: LocalModelEntry[];
  selectedModel: LocalModelEntry | null;
  managedRunning: boolean;
  engineLaunching: boolean;
  runtimeReady: boolean;
  onLaunchingChange: (loading: boolean) => void;
  onNavigate: (view: DeckView) => void;
  onEngineStarted: () => void;
  onEngineStopped: () => void;
}

function defaultProfile(modelPath = ""): ModelProfile {
  return {
    id: "",
    name: "",
    gguf_path: modelPath,
    context_size: 32768,
    kv_mode: "auto",
    kv_resident: null,
    drafting: "auto",
    draft_vocab_file: null,
    draft_head_q4: true,
    vram_pool: true,
    vram_reserve_mib: 550,
    assume_wddm_eviction: true,
    desktop_vram_floor_mib: 650,
    strict_vram_guard: false,
    max_vram_mib: null,
    ple_mode: "auto",
    ple_gguf_path: null,
    ram_experts_mib: -1,
    lock_experts: false,
    expert_profile_path: null,
    expert_swaps: null,
    stage_ring: true,
    stage_next: true,
    conversation_cache_mib: null,
    radix_prefix: false,
    parallel: 1,
    cpu_threads_override: null,
    reasoning_effort: "off",
    sampling: null,
    mmproj_path: null,
    mmproj_cpu_only: true,
  };
}

function slugFromPath(filePath: string): { id: string; name: string } {
  const base = (filePath.split(/[\\/]/).pop() ?? "polystrata-model")
    .replace(/\.gguf$/i, "")
    .replace(/-\d{5}-of-\d{5}$/i, "");
  const id = base.toLowerCase().replace(/[^a-z0-9_-]+/g, "-").replace(/^-+|-+$/g, "") || "polystrata-model";
  return { id, name: base || id };
}

export function EngineView({
  hardware,
  localModels,
  selectedModel,
  managedRunning,
  engineLaunching,
  runtimeReady,
  onLaunchingChange,
  onNavigate,
  onEngineStarted,
  onEngineStopped,
}: EngineViewProps) {
  const [profile, setProfile] = useState<ModelProfile>(() =>
    defaultProfile(selectedModel?.path ?? localModels[0]?.path ?? ""),
  );
  const [savedProfiles, setSavedProfiles] = useState<ModelProfile[]>([]);
  const [inspection, setInspection] = useState<MoeTensorMap | null>(null);
  const [plan, setPlan] = useState<ExecutionPlan | null>(null);
  const [planError, setPlanError] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [activeDoc, setActiveDoc] = useState<string>("overview");
  const [copiedCmd, setCopiedCmd] = useState(false);

  const doc = PARAM_DOCS[activeDoc] ?? PARAM_DOCS.overview;

  useEffect(() => {
    invokeListUserProfiles().then(setSavedProfiles);
    invokeLoadLastSession().then((last) => {
      if (last && last.gguf_path) {
        setProfile((prev) => ({ ...prev, ...last }));
      }
    });
  }, []);

  useEffect(() => {
    if (selectedModel && selectedModel.path && selectedModel.path !== profile.gguf_path) {
      setProfile((prev) => ({
        ...prev,
        id: selectedModel.name.toLowerCase().replace(/[^a-z0-9_-]+/g, "-"),
        name: selectedModel.name,
        gguf_path: selectedModel.path,
        mmproj_path: selectedModel.sibling_mmprojs[0] ?? null,
      }));
    }
  }, [selectedModel]);

  useEffect(() => {
    if (!isTauriRuntime() || !profile.gguf_path.trim()) {
      setInspection(null);
      return;
    }
    let active = true;
    invokeInspectModel(profile.gguf_path)
      .then((res) => {
        if (active) setInspection(res);
      })
      .catch(() => {
        if (active) setInspection(null);
      });
    return () => {
      active = false;
    };
  }, [profile.gguf_path]);

  useEffect(() => {
    if (!isTauriRuntime() || !profile.gguf_path.trim()) {
      setPlan(null);
      return;
    }
    let active = true;
    invokeComputePlan(profile, 0)
      .then((p) => {
        if (active) {
          setPlan(p);
          setPlanError(null);
        }
      })
      .catch((err) => {
        if (active) {
          setPlan(null);
          setPlanError(String(err));
        }
      });
    return () => {
      active = false;
    };
  }, [profile]);

  const cliPreview = useMemo(() => {
    const parts = [
      "yttrium.exe serve",
      `--model "${profile.gguf_path || "path/to/model.gguf"}"`,
      `--ctx ${profile.context_size}`,
      `--kv ${profile.kv_mode.replace(/_/g, "-")}`,
      `--drafting ${profile.drafting}`,
      `--ple ${profile.ple_mode}`,
      `--effort ${profile.reasoning_effort}`,
    ];
    if (profile.ram_experts_mib !== null) {
      parts.push(`--ram-experts-mib ${profile.ram_experts_mib}`);
    }
    return parts.join(" ");
  }, [profile]);

  const applySamplingPreset = (kind: "default" | "greedy" | "thinking" | "chat") => {
    if (kind === "default") {
      setProfile((p) => ({ ...p, sampling: null }));
      return;
    }
    const preset: SamplingConfig =
      kind === "greedy"
        ? { temperature: 0.0, top_p: 1.0, top_k: 1, min_p: 0.0, presence_penalty: 0.0, repeat_penalty: 1.0 }
        : kind === "thinking"
          ? { temperature: 0.6, top_p: 0.95, top_k: 20, min_p: 0.0, presence_penalty: 0.0, repeat_penalty: 1.0 }
          : { temperature: 0.7, top_p: 0.8, top_k: 20, min_p: 0.0, presence_penalty: 0.0, repeat_penalty: 1.0 };
    setProfile((p) => ({ ...p, sampling: preset }));
  };

  const updateSamplingField = <K extends keyof SamplingConfig>(key: K, value: SamplingConfig[K]) => {
    setProfile((p) => {
      const base: SamplingConfig = p.sampling ?? {
        temperature: 0.7,
        top_p: 0.8,
        top_k: 20,
        min_p: 0.0,
        presence_penalty: 0.0,
        repeat_penalty: 1.0,
      };
      return { ...p, sampling: { ...base, [key]: value } };
    });
  };

  const handlePickModelFile = async () => {
    const picked = await invokePickModelFile();
    if (!picked) return;
    const derived = slugFromPath(picked);
    setProfile((p) => ({
      ...p,
      gguf_path: picked,
      id: p.id.trim() ? p.id : derived.id,
      name: p.name.trim() ? p.name : derived.name,
    }));
  };

  const handleSaveProfile = async () => {
    try {
      const savedPath = await invokeSaveUserProfile(profile);
      const updated = await invokeListUserProfiles();
      setSavedProfiles(updated);
      setStatusMsg(`Saved profile '${profile.id}' to ${savedPath}`);
    } catch (err) {
      setStatusMsg(`Save failed: ${String(err)}`);
    }
  };

  const handleDeleteProfile = async (id: string) => {
    await invokeDeleteUserProfile(id);
    setSavedProfiles(await invokeListUserProfiles());
    setStatusMsg(`Deleted profile '${id}'.`);
  };

  const handleLaunch = async () => {
    if (!isTauriRuntime()) {
      setStatusMsg("Engine launch requires the native yttrium-deck.exe desktop app.");
      return;
    }
    onLaunchingChange(true);
    setStatusMsg("Extracting tokenizer (if first run) & booting PolyStrata strata-poly...");
    try {
      await invokeStartEngine(profile, 0);
      setStatusMsg("PolyStrata engine ready!");
      onEngineStarted();
    } catch (err) {
      setStatusMsg(String(err));
    } finally {
      onLaunchingChange(false);
    }
  };

  const currentModelEntry = localModels.find((m) => m.path === profile.gguf_path) ?? null;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      {/* Top Action & Preset Bar */}
      <section className="deck deck-hero">
        <div className="deck-header" style={{ flexWrap: "wrap", gap: 12 }}>
          <div>
            <div className="deck-kicker">PolyStrata Engine Tuning · strata-poly</div>
            <div className="deck-submeta" style={{ marginTop: 4 }}>
              {hardware
                ? `${hardware.gpu.name} (${hardware.gpu.vram_total_mib} MiB VRAM) · ${(hardware.memory.ram_total_mib / 1024).toFixed(0)} GiB RAM`
                : "Configure exact KV cache, lossless speculative drafting, and RAM expert pooling"}
            </div>
          </div>

          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            <button
              type="button"
              className="chip-btn"
              onClick={() => {
                setProfile((p) => ({
                  ...defaultProfile(p.gguf_path),
                  id: p.id,
                  name: p.name,
                  mmproj_path: p.mmproj_path,
                }));
                setStatusMsg("Reset to adaptive hardware-aware defaults (Auto KV + native weights + exact routing).");
              }}
            >
              <RotateCcw size={12} style={{ marginRight: 4, verticalAlign: -2 }} />
              Reset to Auto Defaults
            </button>
          </div>
        </div>

        {/* Saved Profiles Row */}
        <div className="chip-row" style={{ marginBottom: 14 }}>
          {savedProfiles.map((sp) => (
            <div key={sp.id} style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
              <button
                type="button"
                className={`chip-btn${sp.id === profile.id ? " selected" : ""}`}
                onClick={() => {
                  setProfile({ ...defaultProfile(sp.gguf_path), ...sp });
                  setStatusMsg(`Loaded saved profile '${sp.id}'.`);
                }}
              >
                {sp.name || sp.id}
              </button>
              <button
                type="button"
                className="chip-btn"
                title={`Delete ${sp.id}`}
                onClick={() => handleDeleteProfile(sp.id)}
                style={{ padding: "5px 7px" }}
              >
                <Trash2 size={11} />
              </button>
            </div>
          ))}
          <button type="button" className="chip-btn" onClick={handleSaveProfile}>
            <Save size={12} style={{ marginRight: 4, verticalAlign: -2 }} />
            Save Profile
          </button>
        </div>

        {statusMsg && <div className="inline-notice ok mono">{statusMsg}</div>}
        {planError && <div className="inline-notice warn mono">{planError}</div>}
      </section>

      {/* Main Asymmetric Two-Column Tuning Layout */}
      <div className="two-col-asymmetric">
        <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
          {/* Model Selection */}
          <section className="deck">
            <div className="deck-header">
              <span className="deck-kicker">Model &amp; Vision Attachment</span>
              {inspection && (
                <span className="soft-pill mono" style={{ fontSize: 11 }}>
                  {inspection.arch_name} · {inspection.layer_count}L · {inspection.expert_count}E (
                  {inspection.active_experts} active)
                </span>
              )}
            </div>

            {localModels.length > 0 ? (
              <div className="chip-row" style={{ marginBottom: 12 }}>
                {localModels.map((m) => (
                  <button
                    key={m.path}
                    type="button"
                    className={`chip-btn${profile.gguf_path === m.path ? " selected" : ""}`}
                    onClick={() =>
                      setProfile((p) => ({
                        ...p,
                        id: m.name.toLowerCase().replace(/[^a-z0-9_-]+/g, "-"),
                        name: m.name,
                        gguf_path: m.path,
                        mmproj_path: m.sibling_mmprojs[0] ?? null,
                      }))
                    }
                  >
                    {m.name} ({(m.size_bytes / (1024 ** 3)).toFixed(1)} GiB)
                  </button>
                ))}
              </div>
            ) : (
              <div
                className="deck-recessed"
                style={{
                  padding: "12px 14px",
                  marginBottom: 12,
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 12,
                  flexWrap: "wrap",
                }}
              >
                <span className="deck-submeta">
                  No local PolyStrata GGUF models detected yet. Download one from the Model Hub or browse an existing GGUF file.
                </span>
                <button
                  type="button"
                  className="chip-btn selected"
                  onClick={() => onNavigate("hub")}
                >
                  <Download size={12} style={{ marginRight: 5, verticalAlign: -2 }} />
                  Open Model Hub
                </button>
              </div>
            )}

            <div className="hub-form-grid">
              <div className="hub-field">
                <label className="hub-field-label">Primary GGUF Path (Shard 1)</label>
                <div style={{ display: "flex", gap: 8 }}>
                  <input
                    className="obsidian-input mono"
                    style={{ flex: 1 }}
                    value={profile.gguf_path}
                    onChange={(e) => {
                      const val = e.target.value;
                      setProfile((p) => {
                        const derived = val.trim() ? slugFromPath(val) : null;
                        return {
                          ...p,
                          gguf_path: val,
                          id: p.id.trim() || !derived ? p.id : derived.id,
                          name: p.name.trim() || !derived ? p.name : derived.name,
                        };
                      });
                    }}
                    placeholder="Select a PolyStrata-compatible .gguf file..."
                  />
                  {isTauriRuntime() && (
                    <button
                      type="button"
                      className="chip-btn"
                      onClick={handlePickModelFile}
                      style={{ whiteSpace: "nowrap" }}
                    >
                      <FolderOpen size={12} style={{ marginRight: 4, verticalAlign: -2 }} />
                      Browse…
                    </button>
                  )}
                </div>
              </div>
              <div className="hub-field">
                <label className="hub-field-label">Profile ID / API Model Alias</label>
                <input
                  className="obsidian-input mono"
                  value={profile.id}
                  placeholder="auto-derived from GGUF filename"
                  onChange={(e) => setProfile((p) => ({ ...p, id: e.target.value }))}
                />
              </div>
            </div>

            {currentModelEntry && currentModelEntry.sibling_mmprojs.length > 0 && (
              <div style={{ marginTop: 12 }}>
                <div className="toggle-row">
                  <span>Vision Projector ({currentModelEntry.sibling_mmprojs[0].split(/[\\/]/).pop()})</span>
                  <button
                    type="button"
                    className={`toggle-pill${profile.mmproj_path ? " on" : ""}`}
                    onClick={() =>
                      setProfile((p) => ({
                        ...p,
                        mmproj_path: p.mmproj_path ? null : currentModelEntry.sibling_mmprojs[0],
                      }))
                    }
                  >
                    <span className="toggle-knob" />
                  </button>
                </div>
                {profile.mmproj_path && (
                  <div className="toggle-row">
                    <span>Keep Vision Encoder on CPU (recommended on 8 GB VRAM)</span>
                    <button
                      type="button"
                      className={`toggle-pill${profile.mmproj_cpu_only ? " on" : ""}`}
                      onClick={() => setProfile((p) => ({ ...p, mmproj_cpu_only: !p.mmproj_cpu_only }))}
                    >
                      <span className="toggle-knob" />
                    </button>
                  </div>
                )}
              </div>
            )}
          </section>

          {/* Context & KV Cache Mode */}
          <section className="deck" onMouseEnter={() => setActiveDoc("kv_mode")}>
            <div className="deck-header">
              <span className="deck-kicker">Context Window &amp; KV Offload Strategy</span>
              <span className="soft-pill mono" style={{ fontSize: 11 }}>
                {Math.round(profile.context_size / 1024)}K · {formatKvLabel(profile.kv_mode)}
              </span>
            </div>

            <div className="chip-row" style={{ marginBottom: 14 }}>
              {CTX_PRESETS.map((c) => (
                <button
                  key={c}
                  type="button"
                  className={`chip-btn${profile.context_size === c ? " selected" : ""}`}
                  onClick={() => setProfile((p) => ({ ...p, context_size: c }))}
                >
                  {c >= 1000 ? `${Math.round(c / 1024)}K` : c}
                </button>
              ))}
            </div>

            <div className="option-grid">
              {KV_OPTIONS.map((opt) => (
                <button
                  key={opt.value}
                  type="button"
                  className={`option-tile${profile.kv_mode === opt.value ? " selected" : ""}`}
                  onClick={() => setProfile((p) => ({ ...p, kv_mode: opt.value }))}
                >
                  <span className="option-tile-title">{opt.title}</span>
                  <span className="option-tile-desc">{opt.desc}</span>
                </button>
              ))}
            </div>
          </section>

          {/* VRAM Pool & Expert Cache Optimization */}
          <section className="deck" onMouseEnter={() => setActiveDoc("ram_experts")}>
            <div className="deck-header">
              <span className="deck-kicker">VRAM Pool, PLE Table &amp; Cold RAM Experts</span>
              <span className="soft-pill mono" style={{ fontSize: 11 }}>
                Reserve {profile.vram_reserve_mib} MiB
              </span>
            </div>

            <div className="hub-form-grid">
              <div className="hub-field" onMouseEnter={() => setActiveDoc("ple")}>
                <label className="hub-field-label">PLE N-Gram Table Mode</label>
                <select
                  className="obsidian-input mono"
                  value={profile.ple_mode}
                  onChange={(e) =>
                    setProfile((p) => ({ ...p, ple_mode: e.target.value as PleMode }))
                  }
                >
                  <option value="auto">Auto (Mmap on 32 GB, Direct on &lt;28 GB)</option>
                  <option value="mmap">Mmap (fastest prefill)</option>
                  <option value="direct">Direct SSD Reader (~100 MiB RAM)</option>
                </select>
              </div>

              <div className="hub-field" onMouseEnter={() => setActiveDoc("ram_experts")}>
                <label className="hub-field-label">Cold Expert RAM Pool (--ram-experts-mib)</label>
                <select
                  className="obsidian-input mono"
                  value={profile.ram_experts_mib === null ? "auto" : String(profile.ram_experts_mib)}
                  onChange={(e) =>
                    setProfile((p) => ({
                      ...p,
                      ram_experts_mib: e.target.value === "auto" ? null : Number(e.target.value),
                    }))
                  }
                >
                  <option value="-1">-1 · Map all cold experts (best on 32 GB RAM)</option>
                  <option value="auto">Auto (engine free-RAM budget)</option>
                  <option value="12288">12288 MiB (12 GiB pool)</option>
                  <option value="8192">8192 MiB (8 GiB pool)</option>
                  <option value="6144">6144 MiB (6 GiB low-RAM pool)</option>
                </select>
              </div>

              <div className="hub-field">
                <label className="hub-field-label">
                  WDDM VRAM Reserve: {profile.vram_reserve_mib} MiB
                </label>
                <input
                  type="range"
                  className="obsidian-slider"
                  min={256}
                  max={1536}
                  step={32}
                  value={profile.vram_reserve_mib}
                  onChange={(e) =>
                    setProfile((p) => ({ ...p, vram_reserve_mib: Number(e.target.value) }))
                  }
                />
              </div>
            </div>

            <div style={{ marginTop: 12 }}>
              <div className="toggle-row">
                <span>Unified 2 MiB VRAM Pool (--vram-pool)</span>
                <button
                  type="button"
                  className={`toggle-pill${profile.vram_pool ? " on" : ""}`}
                  onClick={() => setProfile((p) => ({ ...p, vram_pool: !p.vram_pool }))}
                >
                  <span className="toggle-knob" />
                </button>
              </div>
              <div className="toggle-row">
                <span>Double-Buffered Prefill Staging (--stage-ring 1 --stage-next 1)</span>
                <button
                  type="button"
                  className={`toggle-pill${profile.stage_ring ? " on" : ""}`}
                  onClick={() =>
                    setProfile((p) => ({
                      ...p,
                      stage_ring: !p.stage_ring,
                      stage_next: !p.stage_ring,
                    }))
                  }
                >
                  <span className="toggle-knob" />
                </button>
              </div>
              <div className="toggle-row">
                <span>Radix Multi-Turn Prefix Cache (--radix-prefix)</span>
                <button
                  type="button"
                  className={`toggle-pill${profile.radix_prefix ? " on" : ""}`}
                  onClick={() => setProfile((p) => ({ ...p, radix_prefix: !p.radix_prefix }))}
                >
                  <span className="toggle-knob" />
                </button>
              </div>
            </div>
          </section>

          {/* Speculative Drafting & Reasoning */}
          <section className="deck" onMouseEnter={() => setActiveDoc("drafting")}>
            <div className="deck-header">
              <span className="deck-kicker">Lossless Speculative Drafting &amp; Reasoning</span>
              <span className="soft-pill mono" style={{ fontSize: 11 }}>
                {formatSpecLabel(profile.drafting)} · Exact Routing
              </span>
            </div>

            <div className="hub-form-grid">
              <div className="hub-field" onMouseEnter={() => setActiveDoc("drafting")}>
                <label className="hub-field-label">Speculative Drafting</label>
                <select
                  className="obsidian-input mono"
                  value={profile.drafting}
                  onChange={(e) =>
                    setProfile((p) => ({ ...p, drafting: e.target.value as DraftingMode }))
                  }
                >
                  <option value="auto">Auto (Embedded MTP if present)</option>
                  <option value="mtp">Embedded MTP</option>
                  <option value="off">Off (--no-draft)</option>
                </select>
              </div>

              <div className="hub-field">
                <label className="hub-field-label">Reasoning Effort</label>
                <select
                  className="obsidian-input mono"
                  value={profile.reasoning_effort}
                  onChange={(e) =>
                    setProfile((p) => ({
                      ...p,
                      reasoning_effort: e.target.value as ReasoningEffort,
                    }))
                  }
                >
                  <option value="off">Off (fastest direct replies)</option>
                  <option value="low">Low</option>
                  <option value="high">High</option>
                  <option value="xhigh">XHigh</option>
                </select>
              </div>
            </div>

            <div style={{ marginTop: 10 }}>
              <div className="toggle-row" onMouseEnter={() => setActiveDoc("drafting")}>
                <span>4-bit Draft LM Head (--draft-head-q4 · lossless, saves 104 MiB VRAM)</span>
                <button
                  type="button"
                  className={`toggle-pill${profile.draft_head_q4 ? " on" : ""}`}
                  onClick={() => setProfile((p) => ({ ...p, draft_head_q4: !p.draft_head_q4 }))}
                >
                  <span className="toggle-knob" />
                </button>
              </div>
            </div>

            <div
              style={{ marginTop: 14, paddingTop: 12, borderTop: "1px solid rgba(255,255,255,0.06)" }}
              onMouseEnter={() => setActiveDoc("sampling")}
            >
              <div className="mem-label-row" style={{ marginBottom: 8 }}>
                <span className="hub-field-label" style={{ margin: 0 }}>
                  Default Sampling Policy
                </span>
                <span className="deck-submeta mono" style={{ fontSize: 11 }}>
                  {profile.sampling
                    ? `T=${profile.sampling.temperature.toFixed(2)} · top_p=${profile.sampling.top_p.toFixed(2)} · top_k=${Math.min(64, profile.sampling.top_k)}`
                    : "Engine Default"}
                  {profile.drafting !== "off" ? " · --leviathan" : ""}
                </span>
              </div>
              <div className="chip-row" style={{ marginBottom: profile.sampling ? 12 : 0 }}>
                <button
                  type="button"
                  className={`chip-btn${profile.sampling === null ? " selected" : ""}`}
                  onClick={() => applySamplingPreset("default")}
                >
                  Engine Default
                </button>
                <button
                  type="button"
                  className={`chip-btn${profile.sampling?.temperature === 0 ? " selected" : ""}`}
                  onClick={() => applySamplingPreset("greedy")}
                >
                  Greedy (0.0)
                </button>
                <button
                  type="button"
                  className={`chip-btn${profile.sampling?.temperature === 0.6 && profile.sampling?.top_p === 0.95 ? " selected" : ""}`}
                  onClick={() => applySamplingPreset("thinking")}
                >
                  Thinking (0.6 / 0.95)
                </button>
                <button
                  type="button"
                  className={`chip-btn${profile.sampling?.temperature === 0.7 && profile.sampling?.top_p === 0.8 ? " selected" : ""}`}
                  onClick={() => applySamplingPreset("chat")}
                >
                  Chat (0.7 / 0.80)
                </button>
              </div>

              {profile.sampling && (
                <div className="hub-form-grid">
                  <div className="hub-field">
                    <label className="hub-field-label">
                      Temperature: {profile.sampling.temperature.toFixed(2)}
                    </label>
                    <input
                      type="range"
                      className="obsidian-slider"
                      min={0}
                      max={1.5}
                      step={0.05}
                      value={profile.sampling.temperature}
                      onChange={(e) => updateSamplingField("temperature", Number(e.target.value))}
                    />
                  </div>
                  <div className="hub-field">
                    <label className="hub-field-label">
                      Top-P: {profile.sampling.top_p.toFixed(2)}
                    </label>
                    <input
                      type="range"
                      className="obsidian-slider"
                      min={0.1}
                      max={1.0}
                      step={0.05}
                      value={profile.sampling.top_p}
                      onChange={(e) => updateSamplingField("top_p", Number(e.target.value))}
                    />
                  </div>
                  <div className="hub-field">
                    <label className="hub-field-label">
                      Top-K: {Math.min(64, profile.sampling.top_k)}
                    </label>
                    <input
                      type="range"
                      className="obsidian-slider"
                      min={0}
                      max={64}
                      step={1}
                      value={Math.min(64, profile.sampling.top_k)}
                      onChange={(e) => updateSamplingField("top_k", Number(e.target.value))}
                    />
                  </div>
                  <div className="hub-field">
                    <label className="hub-field-label">
                      Presence Penalty: {(profile.sampling.presence_penalty ?? 0).toFixed(2)}
                    </label>
                    <input
                      type="range"
                      className="obsidian-slider"
                      min={0}
                      max={2.0}
                      step={0.1}
                      value={profile.sampling.presence_penalty ?? 0}
                      onChange={(e) => updateSamplingField("presence_penalty", Number(e.target.value))}
                    />
                  </div>
                </div>
              )}
            </div>
          </section>
        </div>

        {/* Right Sticky Inspector & Launch Panel */}
        <aside className="sticky-inspector">
          <div className="deck">
            <div className="deck-header">
              <span className="deck-kicker">Execution Plan Preview</span>
              <span className="soft-pill mono" style={{ fontSize: 11 }}>
                {plan ? (
                  <>
                    <ShieldCheck size={12} /> Ready
                  </>
                ) : (
                  <>
                    <ShieldAlert size={12} /> Pending
                  </>
                )}
              </span>
            </div>

            {plan && (
              <>
                <div className="pred-grid">
                  <div className="pred-cell">
                    <span className="pred-lbl">Est. GPU Experts</span>
                    <span className="pred-val mono tabular">
                      ~{plan.estimated_gpu_experts.toLocaleString()} /{" "}
                      {plan.total_experts.toLocaleString()}
                    </span>
                  </div>
                  <div className="pred-cell">
                    <span className="pred-lbl">Expert Cache VRAM</span>
                    <span className="pred-val mono tabular">
                      {plan.vram_breakdown.estimated_expert_cache_mib} MiB
                    </span>
                  </div>
                  <div className="pred-cell">
                    <span className="pred-lbl">KV VRAM / RAM</span>
                    <span className="pred-val mono tabular">
                      {plan.vram_breakdown.kv_cache_mib} / {plan.ram_kv_pinned_mib} MiB
                    </span>
                  </div>
                  <div className="pred-cell">
                    <span className="pred-lbl">Est. Host RAM</span>
                    <span className="pred-val mono tabular">
                      {(plan.estimated_ram_mib / 1024).toFixed(1)} GiB
                    </span>
                  </div>
                </div>

                {plan.advisories.length > 0 && (
                  <div style={{ display: "flex", flexDirection: "column", gap: 6, marginTop: 10 }}>
                    {plan.advisories.map((adv, idx) => (
                      <div key={idx} className="inline-notice ok mono" style={{ fontSize: 11 }}>
                        {adv}
                      </div>
                    ))}
                  </div>
                )}
              </>
            )}

            <div style={{ display: "flex", gap: 10, marginTop: 16 }}>
              <button
                type="button"
                className="primary-violet-btn"
                style={{ flex: 1 }}
                disabled={!runtimeReady || engineLaunching || !profile.gguf_path.trim()}
                onClick={handleLaunch}
              >
                <Play size={14} />
                <span>
                  {!runtimeReady
                    ? "Install PolyStrata First"
                    : engineLaunching
                      ? "Loading PolyStrata..."
                      : "Launch PolyStrata"}
                </span>
              </button>
              {(managedRunning || engineLaunching) && (
                <button
                  type="button"
                  className="ghost-action-btn"
                  title={engineLaunching ? "Cancel model load" : "Stop engine"}
                  onClick={onEngineStopped}
                  style={{ width: "auto", padding: "0 14px", color: "#e8b4c0" }}
                >
                  <Square size={13} />
                  <span style={{ marginLeft: 6 }}>
                    {engineLaunching ? "Cancel" : "Stop"}
                  </span>
                </button>
              )}
            </div>

            <div style={{ marginTop: 14 }}>
              <div className="mem-label-row" style={{ marginBottom: 6 }}>
                <span className="deck-submeta mono">CLI Equivalent</span>
                <button
                  type="button"
                  className="chip-btn"
                  onClick={() => {
                    navigator.clipboard?.writeText(cliPreview);
                    setCopiedCmd(true);
                    setTimeout(() => setCopiedCmd(false), 1500);
                  }}
                >
                  {copiedCmd ? <Check size={11} /> : <Copy size={11} />}
                </button>
              </div>
              <div className="cmd-box mono">{cliPreview}</div>
            </div>
          </div>

          <div className="deck deep-dive-card" style={{ marginTop: 16 }}>
            <div className="deck-header" style={{ marginBottom: 8 }}>
              <span className="deck-kicker">
                <Flame size={12} style={{ marginRight: 5, verticalAlign: -2 }} />
                {doc.title}
              </span>
            </div>
            <div className="mono" style={{ fontSize: 11, color: "#a78bfa", marginBottom: 8 }}>
              {doc.flag}
            </div>
            <p style={{ fontSize: 12.5, color: "#e2dde9", margin: "0 0 8px" }}>{doc.summary}</p>
            <p style={{ fontSize: 12, color: "#9c94b3", margin: "0 0 10px", lineHeight: 1.5 }}>
              {doc.detail}
            </p>
            <div className="deep-dive-tip">{doc.tip}</div>
          </div>
        </aside>
      </div>
    </div>
  );
}
