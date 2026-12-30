import {
  CheckCircle2,
  ChevronDown,
  Download,
  Eye,
  FolderOpen,
  HardDrive,
  Heart,
  KeyRound,
  Lock,
  Search,
  Settings2,
  ShieldCheck,
} from "lucide-react";
import { useEffect, useState } from "react";
import {
  invokeHfCheckFit,
  invokeHfDownloadFiles,
  invokeHfListGguf,
  invokeHfSearchModels,
  invokePickDirectory,
  isTauriRuntime,
  listenHubProgress,
} from "../lib/telemetryClient";
import type {
  HardwareProfile,
  HfFileInfo,
  HfModelSummary,
  HubDownloadProgressEvent,
  LocalModelEntry,
  RemoteFitReport,
} from "../types/telemetry";

interface HubViewProps {
  hardware: HardwareProfile | null;
  localModels: LocalModelEntry[];
  defaultModelsDir: string;
  onRefreshLocal: (extraDir?: string) => void;
  onSelectLocalModel: (entry: LocalModelEntry) => void;
}

const POLYSTRATA_FAMILY_CHIPS: { label: string; query: string }[] = [
  { label: "All PolyStrata", query: "" },
  { label: "Qwen4", query: "Qwen4-35B-A3B" },
  { label: "NemoChonk 95B", query: "NemoChonk-Nano-95B" },
  { label: "Qwen3.6 / 3.5", query: "Qwen3.6-35B-A3B" },
  { label: "Gemma 4", query: "Gemma-4-26B" },
  { label: "LFM2.5", query: "LFM2.5-24B" },
  { label: "Inkling 2", query: "Inkling-2-Mini" },
  { label: "Ornith / Tiel", query: "Tiel-Coder" },
  { label: "Flint", query: "Flint-40B" },
  { label: "GLM 5.3", query: "GLM-5.3-Flash" },
];

interface QuantPackage {
  id: string;
  label: string;
  quantBadge: string;
  qualityClass: string;
  files: HfFileInfo[];
  totalBytes: number;
  hasSha256: boolean;
  isSubfolder: boolean;
}

interface CategorizedRepo {
  quants: QuantPackage[];
  mmprojs: HfFileInfo[];
  hasSubfolderQuants: boolean;
}

const SORT_OPTIONS: { id: "downloads" | "likes" | "lastModified"; label: string }[] = [
  { id: "downloads", label: "Most Downloaded" },
  { id: "likes", label: "Most Liked" },
  { id: "lastModified", label: "Recently Updated" },
];

function formatCompact(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}K`;
  return String(n);
}

function formatGiB(bytes: number): string {
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GiB`;
}

function extractQuantInfo(filename: string): { badge: string; quality: string } {
  const m = filename.match(
    /(UD-)?(IQ[1-4]_(?:XXS|XS|S|M|L|XL)|Q[2-8]_(?:K_(?:S|M|L|XL)|K|0|1)|TQ[1-4]_[0-9A-Z]+|MXFP4(?:_MOE)?|BF16|F16|F32)/i,
  );
  if (!m) {
    return { badge: "GGUF", quality: "Standard build" };
  }
  const badge = m[0].toUpperCase();
  if (badge.includes("MXFP4")) {
    return { badge, quality: "4-bit Native MoE" };
  }
  if (badge.includes("IQ1") || badge.includes("Q2") || badge.includes("IQ2")) {
    return { badge, quality: "2-bit Compact" };
  }
  if (badge.includes("IQ3") || badge.includes("Q3")) {
    return { badge, quality: "3-bit Balanced" };
  }
  if (badge.includes("IQ4") || badge.includes("Q4")) {
    return { badge, quality: "4-bit High Quality" };
  }
  if (badge.includes("Q5") || badge.includes("Q6")) {
    return { badge, quality: "5–6-bit Near-Lossless" };
  }
  if (badge.includes("Q8")) {
    return { badge, quality: "8-bit Reference" };
  }
  return { badge, quality: "Full Precision" };
}

function detectTraits(model: HfModelSummary): string[] {
  const hay = `${model.id} ${model.tags.join(" ")} ${model.pipeline_tag ?? ""}`.toLowerCase();
  const traits: string[] = [];
  if (/(a\d+b|\bmoe\b|mixtral|deepseek)/i.test(hay)) traits.push("MoE");
  if (/(abliterat|uncensored|heretic)/i.test(hay)) traits.push("Abliterated");
  if (/(image-text-to-text|vision|\bvl\b|minicpm-v)/i.test(hay)) traits.push("Vision");
  if (hay.includes("imatrix")) traits.push("imatrix");
  return traits;
}

function categorizeRepoFiles(files: HfFileInfo[]): CategorizedRepo {
  const mmprojs: HfFileInfo[] = [];
  const quantGroups = new Map<string, HfFileInfo[]>();

  for (const f of files) {
    const lower = f.path.toLowerCase();
    const base = lower.split("/").pop() ?? lower;
    if (base.includes("mmproj")) {
      // Keep top-level mmproj files cleanly first
      if (!f.path.includes("/") || mmprojs.length === 0) {
        mmprojs.push(f);
      }
      continue;
    }
    // Exclude non-runnable helper / adapter / standalone drafter GGUFs so users cannot
    // accidentally download a file that strata-poly cannot load as a base model.
    if (
      base.includes("lora") ||
      base.startsWith("mtp-") ||
      base.includes("/mtp-") ||
      lower.startsWith("mtp/") ||
      base.includes("dflash") ||
      base.includes("dblaze") ||
      base.includes("dspark") ||
      base.includes("draft") ||
      base.includes("control-vector") ||
      base.includes("controlvector")
    ) {
      continue;
    }
    const key = f.path.replace(/-\d{4,5}-of-\d{4,5}(?=\.gguf$)/i, "");
    const list = quantGroups.get(key) ?? [];
    list.push(f);
    quantGroups.set(key, list);
  }

  let hasSubfolderQuants = false;
  const quants: QuantPackage[] = [];
  for (const [id, list] of quantGroups.entries()) {
    list.sort((a, b) => a.path.localeCompare(b.path));
    const totalBytes = list.reduce((sum, item) => sum + item.size_bytes, 0);
    const label = id.split("/").pop()?.replace(/\.gguf$/i, "") ?? id;
    const isSubfolder = id.includes("/");
    if (isSubfolder) hasSubfolderQuants = true;
    const info = extractQuantInfo(label);
    quants.push({
      id,
      label,
      quantBadge: info.badge,
      qualityClass: info.quality,
      files: list,
      totalBytes,
      hasSha256: list.every((item) => Boolean(item.sha256)),
      isSubfolder,
    });
  }
  quants.sort((a, b) => a.totalBytes - b.totalBytes);
  mmprojs.sort((a, b) => a.path.localeCompare(b.path));

  return { quants, mmprojs, hasSubfolderQuants };
}

export function HubView({
  hardware,
  localModels,
  defaultModelsDir,
  onRefreshLocal,
  onSelectLocalModel,
}: HubViewProps) {
  const inTauri = isTauriRuntime();
  const hostRamMib = hardware?.memory.ram_total_mib ?? 32683;
  const hostRamGib = Math.round(hostRamMib / 1024);

  const [query, setQuery] = useState("");
  const [sort, setSort] = useState<"downloads" | "likes" | "lastModified">("downloads");
  const [showSettings, setShowSettings] = useState(false);
  const [revision, setRevision] = useState("main");
  const [hfToken, setHfToken] = useState("");
  const [destRoot, setDestRoot] = useState(defaultModelsDir || "models");

  useEffect(() => {
    if (defaultModelsDir && (destRoot === "models" || !destRoot.trim())) {
      setDestRoot(defaultModelsDir);
    }
  }, [defaultModelsDir, destRoot]);

  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [models, setModels] = useState<HfModelSummary[]>([]);

  const [expandedRepo, setExpandedRepo] = useState<string | null>(null);
  const [repoFilesCache, setRepoFilesCache] = useState<Record<string, HfFileInfo[]>>({});
  const [repoLoading, setRepoLoading] = useState<string | null>(null);
  const [repoErrors, setRepoErrors] = useState<Record<string, string>>({});
  const [quantFilter, setQuantFilter] = useState("");
  const [showSubfolders, setShowSubfolders] = useState(false);

  const [selectedMmproj, setSelectedMmproj] = useState<Record<string, string[]>>({});

  const [fitReports, setFitReports] = useState<Record<string, RemoteFitReport>>({});
  const [fitLoadingId, setFitLoadingId] = useState<string | null>(null);

  const [downloadingId, setDownloadingId] = useState<string | null>(null);
  const [progress, setProgress] = useState<HubDownloadProgressEvent | null>(null);
  const [downloadStatus, setDownloadStatus] = useState<string | null>(null);
  const [completedMeta, setCompletedMeta] = useState<Record<string, LocalModelEntry>>({});

  useEffect(() => {
    let unlisten: (() => void) | null = null;
    listenHubProgress((ev) => setProgress(ev)).then((fn) => {
      unlisten = fn;
    });
    return () => {
      if (unlisten) unlisten();
    };
  }, []);

  const runSearch = async (targetQuery?: string, targetSort?: "downloads" | "likes" | "lastModified") => {
    const q = (targetQuery ?? query).trim();
    const s = targetSort ?? sort;
    if (targetQuery !== undefined) setQuery(targetQuery);
    if (targetSort !== undefined) setSort(targetSort);
    setSearching(true);
    setSearchError(null);
    try {
      const results = await invokeHfSearchModels(q, s, 24, hfToken);
      setModels(results);
      if (results.length === 0) {
        setSearchError(
          q
            ? `No PolyStrata-compatible GGUF repositories matched "${q}". Only models supported by strata-poly (Qwen4, NemoChonk 95B, Qwen3.6/3.5 MoE, Gemma 4, LFM2.5-24B, Inkling 2, Ornith/Tiel, Flint, Clover, Kolibri, GLM 5.3, DeepSeek V4) are shown.`
            : "No PolyStrata-compatible GGUF repositories returned right now. Check internet connectivity or retry.",
        );
      }
    } catch (err) {
      setSearchError(err instanceof Error ? err.message : String(err));
    } finally {
      setSearching(false);
    }
  };

  // Load generic top GGUF repositories on open (no hardcoded suggestions).
  useEffect(() => {
    runSearch("", "downloads");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const toggleExpandRepo = async (repoId: string) => {
    if (expandedRepo === repoId) {
      setExpandedRepo(null);
      return;
    }
    setExpandedRepo(repoId);
    setQuantFilter("");
    setShowSubfolders(false);
    if (repoFilesCache[repoId]) return;

    setRepoLoading(repoId);
    setRepoErrors((prev) => {
      const copy = { ...prev };
      delete copy[repoId];
      return copy;
    });
    try {
      const files = await invokeHfListGguf(repoId, revision, hfToken);
      setRepoFilesCache((prev) => ({ ...prev, [repoId]: files }));
    } catch (err) {
      setRepoErrors((prev) => ({
        ...prev,
        [repoId]: err instanceof Error ? err.message : String(err),
      }));
    } finally {
      setRepoLoading(null);
    }
  };

  const handleCheckFit = async (pkg: QuantPackage) => {
    if (!inTauri || pkg.files.length === 0) {
      setSearchError("4 MiB HTTP Range GGUF fit checks run natively inside yttrium-deck.exe.");
      return;
    }
    setFitLoadingId(pkg.id);
    setSearchError(null);
    try {
      const report = await invokeHfCheckFit(pkg.files[0].download_url, pkg.totalBytes, hfToken, 0);
      setFitReports((prev) => ({ ...prev, [pkg.id]: report }));
    } catch (err) {
      setSearchError(err instanceof Error ? err.message : String(err));
    } finally {
      setFitLoadingId(null);
    }
  };

  const toggleAddon = (
    setter: React.Dispatch<React.SetStateAction<Record<string, string[]>>>,
    repoId: string,
    path: string,
  ) => {
    setter((prev) => {
      const cur = prev[repoId] ?? [];
      const next = cur.includes(path) ? cur.filter((p) => p !== path) : [...cur, path];
      return { ...prev, [repoId]: next };
    });
  };

  const handleDownload = async (repoId: string, pkg: QuantPackage, cat: CategorizedRepo) => {
    if (!inTauri) {
      setSearchError("Downloads require the native yttrium-deck.exe desktop app.");
      return;
    }
    const mmPaths = selectedMmproj[repoId] ?? [];
    const extraMm = cat.mmprojs.filter((f) => mmPaths.includes(f.path));
    const bundle = [...pkg.files, ...extraMm];

    const slug = repoId.replace(/[^a-zA-Z0-9._-]/g, "-");
    const targetDir = `${destRoot.replace(/[\\/]+$/, "")}\\${slug}`;
    setDownloadingId(pkg.id);
    setProgress(null);
    setDownloadStatus(
      `Verifying PolyStrata GGUF header & downloading ${pkg.label}${extraMm.length ? ` (+${extraMm.length} vision)` : ""} to ${targetDir}...`,
    );
    setSearchError(null);
    try {
      const results = await invokeHfDownloadFiles(bundle, targetDir, hfToken);
      const shard1 = results[0]?.path ?? targetDir;
      const dlMm = results
        .filter((r) => r.path.toLowerCase().includes("mmproj"))
        .map((r) => r.path);
      const verifiedAll = results.every((r) => r.verified);
      setCompletedMeta((prev) => ({
        ...prev,
        [pkg.id]: {
          name: pkg.label,
          path: shard1,
          size_bytes: bundle.reduce((s, f) => s + f.size_bytes, 0),
          shard_count: pkg.files.length,
          sibling_mmprojs: dlMm,
        },
      }));
      setDownloadStatus(
        verifiedAll
          ? `Downloaded & SHA-256 verified ${results.length} file(s).`
          : `Downloaded ${results.length} file(s).`,
      );
      onRefreshLocal(destRoot);
    } catch (err) {
      setSearchError(err instanceof Error ? err.message : String(err));
      setDownloadStatus(null);
    } finally {
      setDownloadingId(null);
    }
  };

  return (
    <div className="two-col-asymmetric">
      {/* Left Column — Universal Search & Expandable Accordion Model Browser */}
      <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
        <section className="deck deck-hero">
          <div className="deck-header" style={{ marginBottom: 14 }}>
            <span className="deck-kicker">PolyStrata-Compatible GGUF Hub</span>
            <button
              type="button"
              className="soft-pill"
              style={{ border: "none", cursor: "pointer" }}
              onClick={() => setShowSettings((v) => !v)}
            >
              <Settings2 size={12} />
              <span>{showSettings ? "Hide Folder & Token" : "Folder & HF Token"}</span>
            </button>
          </div>

          <div className="hub-search-bar">
            <Search size={16} color="#9891aa" style={{ flexShrink: 0 }} />
            <input
              type="text"
              className="hub-search-input"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search PolyStrata-compatible models (Qwen4, NemoChonk 95B, Qwen3.6, Gemma 4, LFM2.5, Inkling 2...)"
              onKeyDown={(e) => {
                if (e.key === "Enter") runSearch();
              }}
            />
            <button
              type="button"
              className="primary-violet-btn"
              disabled={searching}
              onClick={() => runSearch()}
            >
              <span>{searching ? "Searching..." : "Search"}</span>
            </button>
          </div>

          <div className="chip-row" style={{ marginTop: 10, marginBottom: 10 }}>
            {POLYSTRATA_FAMILY_CHIPS.map((chip) => (
              <button
                key={chip.label}
                type="button"
                className={`chip-btn${query.trim().toLowerCase() === chip.query.toLowerCase() ? " selected" : ""}`}
                onClick={() => runSearch(chip.query, sort)}
              >
                {chip.label}
              </button>
            ))}
          </div>

          <div className="hub-toolbar-row" style={{ justifyContent: "space-between" }}>
            <span className="deck-submeta">
              Strictly filtered to architectures natively supported by PolyStrata (strata-poly)
            </span>

            <div className="mode-switch">
              {SORT_OPTIONS.map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  className={`mode-switch-btn${sort === opt.id ? " active" : ""}`}
                  onClick={() => runSearch(query, opt.id)}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          {showSettings && (
            <div className="deck-recessed hub-form-grid" style={{ padding: 14, marginTop: 14 }}>
              <label className="hub-field">
                <span className="hub-field-label">
                  <FolderOpen size={11} />
                  <span>Download Folder</span>
                </span>
                <div style={{ display: "flex", gap: 6 }}>
                  <input
                    type="text"
                    className="obsidian-input mono"
                    style={{ flex: 1 }}
                    value={destRoot}
                    onChange={(e) => setDestRoot(e.target.value)}
                  />
                  {inTauri && (
                    <button
                      type="button"
                      className="chip-btn"
                      onClick={async () => {
                        const picked = await invokePickDirectory(destRoot);
                        if (picked) {
                          setDestRoot(picked);
                          onRefreshLocal(picked);
                        }
                      }}
                    >
                      Browse…
                    </button>
                  )}
                </div>
              </label>

              <label className="hub-field">
                <span className="hub-field-label">Branch / Revision</span>
                <input
                  type="text"
                  className="obsidian-input mono"
                  value={revision}
                  onChange={(e) => setRevision(e.target.value)}
                  placeholder="main"
                />
              </label>

              <label className="hub-field" style={{ gridColumn: "1 / -1" }}>
                <span className="hub-field-label">
                  <KeyRound size={11} />
                  <span>Hugging Face Access Token (optional, for gated models — memory only)</span>
                </span>
                <input
                  type="password"
                  className="obsidian-input mono"
                  value={hfToken}
                  onChange={(e) => setHfToken(e.target.value)}
                  placeholder="hf_••••••••"
                />
              </label>
            </div>
          )}

          {searchError && <div className="inline-notice warn">{searchError}</div>}
          {downloadStatus && <div className="inline-notice ok">{downloadStatus}</div>}

          {downloadingId && progress && (
            <div className="deck-recessed" style={{ padding: "12px 14px", marginTop: 12 }}>
              <div className="mem-label-row mono" style={{ fontSize: 11.5 }}>
                <span>
                  File {progress.file_index + 1}/{progress.file_count}: {progress.file_path}
                </span>
                <span className="tabular">
                  {progress.total_bytes
                    ? `${((progress.downloaded_bytes / progress.total_bytes) * 100).toFixed(1)}%`
                    : `${(progress.downloaded_bytes / (1024 * 1024)).toFixed(0)} MiB`}
                </span>
              </div>
              <div className="context-track">
                <div
                  className="context-fill"
                  style={{
                    width: progress.total_bytes
                      ? `${Math.min(100, (progress.downloaded_bytes / progress.total_bytes) * 100).toFixed(1)}%`
                      : "35%",
                  }}
                />
              </div>
            </div>
          )}
        </section>

        {/* Expandable Search Results Accordion */}
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div className="deck-header" style={{ marginBottom: 0, padding: "0 4px" }}>
            <span className="deck-kicker">
              {models.length > 0 ? `${models.length} GGUF Repositories` : "Search Results"}
            </span>
            <span className="deck-submeta">
              Click any model to inspect quantizations &amp; optional Vision (mmproj) files
            </span>
          </div>

          {models.map((model) => {
            const isExpanded = expandedRepo === model.id;
            const traits = detectTraits(model);
            const rawFiles = repoFilesCache[model.id];
            const cat = maybeCategorize(rawFiles);
            const filterNeedle = quantFilter.trim().toLowerCase();
            const hasTopLevelQuants = cat ? cat.quants.some((q) => !q.isSubfolder) : false;
            const visibleQuants = cat
              ? cat.quants.filter((q) => {
                  if (!showSubfolders && hasTopLevelQuants && q.isSubfolder) return false;
                  if (!filterNeedle) return true;
                  return (
                    q.label.toLowerCase().includes(filterNeedle) ||
                    q.quantBadge.toLowerCase().includes(filterNeedle)
                  );
                })
              : [];

            return (
              <section key={model.id} className={`deck hub-result-card${isExpanded ? " expanded" : ""}`}>
                <button
                  type="button"
                  className="hub-result-header"
                  onClick={() => toggleExpandRepo(model.id)}
                  aria-expanded={isExpanded}
                >
                  <div style={{ minWidth: 0, textAlign: "left" }}>
                    <div className="hub-result-title-row">
                      <span className="hub-result-name">{model.name}</span>
                      <span className="hub-author-pill mono">by {model.author}</span>
                      {model.gated && (
                        <span className="fit-badge warn" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                          <Lock size={10} /> Gated
                        </span>
                      )}
                    </div>
                    <div className="chip-row" style={{ marginTop: 7 }}>
                      {model.polystrata_family && (
                        <span className="fit-badge ok mono">{model.polystrata_family}</span>
                      )}
                      {traits.map((t) => (
                        <span key={t} className="hub-trait-pill">
                          {t}
                        </span>
                      ))}
                      <span className="deck-submeta mono" style={{ fontSize: 10.5, alignSelf: "center" }}>
                        {model.id}
                      </span>
                    </div>
                  </div>

                  <div className="hub-result-stats mono tabular">
                    <span title="Downloads">
                      <Download size={12} /> {formatCompact(model.downloads)}
                    </span>
                    <span title="Likes">
                      <Heart size={12} /> {formatCompact(model.likes)}
                    </span>
                    <ChevronDown
                      size={18}
                      style={{
                        transform: isExpanded ? "rotate(180deg)" : "rotate(0deg)",
                        transition: "transform 220ms ease",
                        color: "#a78bfa",
                      }}
                    />
                  </div>
                </button>

                {isExpanded && (
                  <div className="hub-result-body">
                    {repoLoading === model.id && (
                      <div className="deck-submeta mono" style={{ padding: "14px 4px" }}>
                        Fetching GGUF files and quantizations from Hugging Face...
                      </div>
                    )}

                    {repoErrors[model.id] && (
                      <div className="inline-notice warn">{repoErrors[model.id]}</div>
                    )}

                    {cat && repoLoading !== model.id && (
                      <>
                        <div className="hub-expanded-toolbar">
                          <input
                            type="text"
                            className="obsidian-input mono"
                            style={{ maxWidth: 280, padding: "7px 12px" }}
                            value={quantFilter}
                            onChange={(e) => setQuantFilter(e.target.value)}
                            placeholder="Filter quant (IQ3_S, Q4_K_M, Q8_0)..."
                          />
                          {cat.hasSubfolderQuants && hasTopLevelQuants && (
                            <button
                              type="button"
                              className="chip-btn"
                              onClick={() => setShowSubfolders((v) => !v)}
                            >
                              {showSubfolders ? "Hide archive subfolders" : "Show archive subfolders"}
                            </button>
                          )}
                        </div>

                        <div className="hub-subsection-title">
                          Model Quantizations ({visibleQuants.length})
                        </div>

                        {visibleQuants.length === 0 ? (
                          <div className="deck-submeta" style={{ padding: "8px 0" }}>
                            No matching quantization files found for this filter.
                          </div>
                        ) : (
                          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                            {visibleQuants.map((pkg) => {
                              const fit = fitReports[pkg.id];
                              const doneMeta = completedMeta[pkg.id];
                              const isBusy = downloadingId === pkg.id;
                              const sizeGib = pkg.totalBytes / (1024 * 1024 * 1024);
                              const fitsRamRough = sizeGib <= hostRamGib + 2;

                              return (
                                <div key={pkg.id} className="hub-quant-row">
                                  <div style={{ minWidth: 0 }}>
                                    <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                                      <span className="quant-badge mono">{pkg.quantBadge}</span>
                                      <span className="deck-submeta" style={{ fontSize: 11.5 }}>
                                        {pkg.qualityClass}
                                      </span>
                                      <span className={`fit-badge ${fitsRamRough ? "ok" : "warn"} mono`}>
                                        {fitsRamRough
                                          ? `Fits ${hostRamGib}G RAM`
                                          : `Heavy vs ${hostRamGib}G RAM`}
                                      </span>
                                    </div>
                                    <div className="deck-submeta mono" style={{ fontSize: 10.5, marginTop: 4 }}>
                                      {formatGiB(pkg.totalBytes)} · {pkg.files.length}{" "}
                                      {pkg.files.length === 1 ? "shard" : "shards"} ·{" "}
                                      {pkg.hasSha256 ? "SHA-256 verified" : "no LFS hash"}
                                      {pkg.isSubfolder ? " · subfolder" : ""}
                                    </div>
                                  </div>

                                  <div style={{ display: "flex", gap: 8, flexShrink: 0, flexWrap: "wrap" }}>
                                    <button
                                      type="button"
                                      className="soft-pill"
                                      style={{ border: "none", cursor: "pointer" }}
                                      disabled={fitLoadingId === pkg.id}
                                      onClick={() => handleCheckFit(pkg)}
                                    >
                                      <Eye size={12} />
                                      <span>{fitLoadingId === pkg.id ? "Checking..." : "Check Fit"}</span>
                                    </button>

                                    {doneMeta ? (
                                      <button
                                        type="button"
                                        className="soft-pill soft-pill-violet"
                                        style={{ border: "none", cursor: "pointer" }}
                                        onClick={() => onSelectLocalModel(doneMeta)}
                                      >
                                        <CheckCircle2 size={12} />
                                        <span>Load in Engine</span>
                                      </button>
                                    ) : (
                                        <button
                                          type="button"
                                          className="primary-violet-btn"
                                          style={{ padding: "7px 13px", fontSize: 12 }}
                                          disabled={
                                            Boolean(downloadingId) ||
                                            (fit !== undefined && !fit.polystrata_supported)
                                          }
                                          onClick={() => handleDownload(model.id, pkg, cat)}
                                        >
                                          <Download size={12} />
                                          <span>
                                            {fit && !fit.polystrata_supported
                                              ? "Unsupported Arch"
                                              : isBusy
                                                ? "Downloading..."
                                                : "Download"}
                                          </span>
                                        </button>
                                    )}
                                  </div>

                                  {fit && (
                                    <div className="hub-fit-row mono" style={{ gridColumn: "1 / -1" }}>
                                      <span className={`fit-badge ${fit.polystrata_supported ? "ok" : "warn"}`}>
                                        {fit.arch_name} · {fit.classification.toUpperCase()}
                                      </span>
                                      <span>
                                        {fit.layer_count}L · {fit.expert_count} experts ({fit.active_experts} active)
                                      </span>
                                      <span className={`fit-badge ${fit.fits_ram ? "ok" : "warn"}`}>
                                        {fit.fits_ram ? "Verified RAM Fit" : "Exceeds RAM"}
                                      </span>
                                      {fit.advisories.map((adv, idx) => (
                                        <div key={idx} style={{ width: "100%", color: "#e6bc8f", fontSize: 10.5 }}>
                                          {adv}
                                        </div>
                                      ))}
                                    </div>
                                  )}
                                </div>
                              );
                            })}
                          </div>
                        )}

                        {cat.mmprojs.length > 0 && (
                          <div style={{ marginTop: 14 }}>
                            <div className="hub-subsection-title">
                              Optional Vision Module (mmproj) — bundle with download
                            </div>
                            <div className="addon-list">
                              {cat.mmprojs.map((f) => {
                                const checked = (selectedMmproj[model.id] ?? []).includes(f.path);
                                return (
                                  <label key={f.path} className={`addon-row${checked ? " checked" : ""}`}>
                                    <input
                                      type="checkbox"
                                      checked={checked}
                                      onChange={() => toggleAddon(setSelectedMmproj, model.id, f.path)}
                                    />
                                    <span className="mono">{f.path}</span>
                                    <span className="deck-submeta mono tabular">{formatGiB(f.size_bytes)}</span>
                                  </label>
                                );
                              })}
                            </div>
                          </div>
                        )}
                      </>
                    )}
                  </div>
                )}
              </section>
            );
          })}
        </div>
      </div>

      {/* Right Column — Local Discovered GGUF Library */}
      <div className="sticky-inspector">
        <section className="deck deck-hero">
          <div className="deck-header">
            <span className="deck-kicker">Local Model Library</span>
            <button
              type="button"
              className="soft-pill"
              style={{ border: "none", cursor: "pointer" }}
              onClick={() => onRefreshLocal(destRoot)}
            >
              <HardDrive size={12} />
              <span>Rescan Disk</span>
            </button>
          </div>

          {localModels.length === 0 ? (
            <div className="deck-submeta" style={{ lineHeight: 1.6 }}>
              No local GGUF models discovered yet under{" "}
              <span className="mono">{destRoot || "your models folder"}</span>. Expand any
              PolyStrata-compatible model on the left to download it directly with SHA-256
              verification.
            </div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              {localModels.map((entry) => (
                <div key={entry.path} className="hub-pkg-card">
                  <div className="mono" style={{ fontSize: 12.5, color: "#e2dde9", fontWeight: 600 }}>
                    {entry.name}
                  </div>
                  <div className="deck-submeta mono" style={{ fontSize: 11, marginTop: 4 }}>
                    {formatGiB(entry.size_bytes)} · {entry.shard_count} shard(s)
                  </div>
                  <div className="chip-row" style={{ marginTop: 8 }}>
                    {entry.sibling_mmprojs.length > 0 && (
                      <span className="soft-pill mono" style={{ fontSize: 10.5, padding: "4px 9px" }}>
                        Vision mmproj ({entry.sibling_mmprojs.length})
                      </span>
                    )}
                  </div>
                  <button
                    type="button"
                    className="ghost-action-btn"
                    style={{ marginTop: 10 }}
                    onClick={() => onSelectLocalModel(entry)}
                  >
                    <span>Configure in Engine Tuning</span>
                  </button>
                </div>
              ))}
            </div>
          )}
        </section>

        <section className="deck">
          <div className="deck-header" style={{ marginBottom: 10 }}>
            <span className="deck-kicker">Download Integrity</span>
            <ShieldCheck size={14} color="#a78bfa" />
          </div>
          <div className="deck-submeta" style={{ lineHeight: 1.65 }}>
            Search by any model name, creator, or tag. Every download automatically runs a 4 MiB
            remote GGUF v3 header verification before writing to disk so incompatible or dense
            models are blocked upfront, with SHA-256 verification and optional Vision (mmproj)
            bundling.
          </div>
        </section>
      </div>
    </div>
  );
}

function maybeCategorize(files: HfFileInfo[] | undefined): CategorizedRepo | null {
  return files ? categorizeRepoFiles(files) : null;
}
