import { AlertTriangle, ArrowUpRight, DownloadCloud, ShieldCheck, SlidersHorizontal } from "lucide-react";
import { useMemo, useState } from "react";
import { formatKvLabel, formatSpecLabel } from "../lib/telemetryClient";
import type {
  DeckView,
  ExecutionPlan,
  HardwareProfile,
  LocalLiveSample,
  TelemetrySnapshot,
} from "../types/telemetry";

interface TelemetryDeckViewProps {
  liveConnected: boolean;
  snapshot: TelemetrySnapshot | null;
  history: TelemetrySnapshot[];
  hardware: HardwareProfile | null;
  localSample: LocalLiveSample | null;
  activePlan: ExecutionPlan | null;
  onNavigate: (view: DeckView) => void;
}

function buildSmoothPath(points: { x: number; y: number }[]): string {
  if (points.length === 0) return "";
  if (points.length === 1) return `M ${points[0].x} ${points[0].y}`;
  let d = `M ${points[0].x.toFixed(1)} ${points[0].y.toFixed(1)}`;
  for (let i = 0; i < points.length - 1; i++) {
    const p0 = points[i - 1] ?? points[i];
    const p1 = points[i];
    const p2 = points[i + 1];
    const p3 = points[i + 2] ?? p2;
    const cp1x = p1.x + (p2.x - p0.x) / 6;
    const cp1y = p1.y + (p2.y - p0.y) / 6;
    const cp2x = p2.x - (p3.x - p1.x) / 6;
    const cp2y = p2.y - (p3.y - p1.y) / 6;
    d += ` C ${cp1x.toFixed(1)} ${cp1y.toFixed(1)}, ${cp2x.toFixed(1)} ${cp2y.toFixed(1)}, ${p2.x.toFixed(1)} ${p2.y.toFixed(1)}`;
  }
  return d;
}

export function TelemetryDeckView({
  liveConnected,
  snapshot,
  history,
  hardware,
  localSample,
  activePlan,
  onNavigate,
}: TelemetryDeckViewProps) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const isLive = liveConnected && snapshot !== null;
  const alloc = isLive ? snapshot.allocation : null;
  const flow = isLive ? snapshot.token_flow : null;
  const spec = isLive ? snapshot.speculation : null;
  const eng = isLive ? snapshot.engine : null;

  const vramTotal =
    alloc?.vram_total_mib || localSample?.vram_total_mib || hardware?.gpu.vram_total_mib || 0;
  const vramFree =
    alloc?.vram_free_mib ?? localSample?.vram_free_mib ?? hardware?.gpu.vram_free_mib ?? 0;
  const vramUsed = Math.max(0, vramTotal - vramFree);
  const ramTotal =
    alloc?.ram_total_mib || localSample?.ram_total_mib || hardware?.memory.ram_total_mib || 0;
  const ramFree =
    alloc?.ram_free_mib ?? localSample?.ram_available_mib ?? hardware?.memory.ram_available_mib ?? 0;
  const commitUsed =
    alloc?.ram_process_rss_mib || localSample?.commit_used_mib || hardware?.memory.commit_used_mib || 0;

  const gpuTemp = isLive ? snapshot.hardware.gpu_temp_c : (localSample?.gpu_temp_c ?? 0);
  const gpuPower = isLive ? snapshot.hardware.gpu_power_w : (localSample?.gpu_power_w ?? 0);
  const gpuClock = isLive ? snapshot.hardware.gpu_clock_mhz : (localSample?.gpu_clock_mhz ?? 0);
  const gpuUtil = isLive ? snapshot.hardware.gpu_util_pct : (localSample?.gpu_util_pct ?? 0);
  const pcieTx = isLive ? snapshot.hardware.pcie_tx_mb_s : (localSample?.pcie_tx_mb_s ?? 0);
  const pcieRx = isLive ? snapshot.hardware.pcie_rx_mb_s : (localSample?.pcie_rx_mb_s ?? 0);
  const hitRate = isLive ? (snapshot.hardware.expert_hit_rate ?? eng?.last_hit_rate ?? null) : null;
  const diskReadMb = isLive ? snapshot.hardware.disk_read_mb_s : 0;

  const pcieGen = hardware?.gpu.pcie_link.generation ?? 3;
  const pcieCeilingMb = pcieGen >= 4 ? 31500 : 15800;

  const chart = useMemo(() => {
    const w = 680;
    const h = 164;
    const padX = 12;
    const padY = 18;
    if (!isLive || history.length < 2) {
      const y = h - 22;
      const line = `M ${padX} ${y} L ${w - padX} ${y}`;
      return { w, h, pts: [], line, area: "" };
    }
    const values = history.map((s) => s.token_flow.decode_tok_s);
    const maxVal = Math.max(10, ...values) * 1.15;
    const minVal = 0;
    const span = Math.max(4, maxVal - minVal);
    const pts = values.map((v, i) => ({
      x: padX + (i / Math.max(1, values.length - 1)) * (w - padX * 2),
      y: h - padY - ((v - minVal) / span) * (h - padY * 2),
      v,
    }));
    const line = buildSmoothPath(pts);
    const area = `${line} L ${pts[pts.length - 1].x.toFixed(1)} ${h} L ${pts[0].x.toFixed(1)} ${h} Z`;
    return { w, h, pts, line, area };
  }, [isLive, history]);

  const hoveredPoint = hoverIdx !== null && chart.pts[hoverIdx] ? chart.pts[hoverIdx] : null;
  const pctVram = (mib: number) =>
    vramTotal > 0 ? `${Math.max(0, Math.min(100, (mib / vramTotal) * 100)).toFixed(2)}%` : "0%";
  const pctRam = (mib: number) =>
    ramTotal > 0 ? `${Math.max(0, Math.min(100, (mib / ramTotal) * 100)).toFixed(2)}%` : "0%";
  const wddmReserveLinePct = vramTotal > 0 ? ((vramTotal - 550) / vramTotal) * 100 : 93;

  const acceptRatio = spec ? spec.acceptance_rate : 0;
  const acceptPct = acceptRatio * 100;
  const ringCircumference = 2 * Math.PI * 50;
  const ringOffset = ringCircumference * (1 - Math.min(1, acceptRatio));

  const ctxUsed = flow?.context_tokens_used ?? 0;
  const ctxLimit = Math.max(1, flow?.context_tokens_limit ?? 0);
  const ctxPct = flow && flow.context_tokens_limit > 0 ? Math.min(100, (ctxUsed / ctxLimit) * 100) : 0;

  const phase = isLive ? (flow?.phase || (flow && flow.decode_tok_s > 0 ? "decode" : "idle")) : "idle";
  const isPrefilling = isLive && phase === "prefill";
  const prefillDone = flow?.prefill_tokens_done ?? 0;
  const prefillTotal = flow?.prefill_tokens_total ?? 0;
  const prefillPct = prefillTotal > 0 ? Math.min(100, (prefillDone / prefillTotal) * 100) : 0;
  const expertsLoaded = alloc?.gpu_experts_loaded ?? eng?.expert_slots ?? 0;
  const expertsTotal = alloc?.gpu_experts_total ?? eng?.experts_total ?? 0;
  const expertPct = expertsTotal > 0 ? Math.min(100, (expertsLoaded / expertsTotal) * 100) : 0;

  const wddmSpillDetected =
    isLive &&
    ((alloc?.wddm_shared_gpu_spill_mib ?? 0) > 250 && vramFree < 200 && pcieTx + pcieRx > 4000);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      {wddmSpillDetected && (
        <div
          className="inline-notice warn mono"
          style={{ marginTop: 0, display: "flex", alignItems: "center", gap: 10 }}
        >
          <AlertTriangle size={15} />
          <span>
            Tight VRAM Headroom ({vramFree} MiB free · PCIe {(pcieTx + pcieRx).toFixed(0)} MB/s) —
            increase --vram-reserve-mib or enable KV Block Cache Q8_0 / Q5_K dense requant in Engine
            Tuning.
          </span>
        </div>
      )}

      {/* Row 1 — Hero Live Token Flow + PolyStrata Memory Topography */}
      <div className="bento-row-top">
        <section className="deck deck-hero" aria-label="Token Flow and Decode Profile">
          <div className="deck-header">
            <span className="deck-kicker">PolyStrata Token Flow &amp; Decode Profile</span>
            <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
              {isLive && (
                <span
                  className={`soft-pill mono${isPrefilling || phase === "decode" ? " soft-pill-violet" : ""}`}
                  style={{ fontSize: 10.5 }}
                >
                  {isPrefilling
                    ? `PREFILL ${prefillDone}/${prefillTotal}`
                    : phase === "decode"
                      ? `DECODING (${flow?.decode_tokens_done ?? 0})`
                      : "IDLE"}
                </span>
              )}
              <span className="soft-pill mono" style={{ fontSize: 11 }}>
                {isLive ? formatKvLabel(alloc?.kv_mode) : "No worker loaded"}
              </span>
            </div>
          </div>

          <div className="hero-metrics-bar">
            <div className="hero-primary-readout">
              <span
                className="hero-number tabular"
                style={{ color: isLive ? "#e2dde9" : "#88809f" }}
              >
                {isLive
                  ? (isPrefilling
                      ? flow!.prefill_tok_s
                      : hoveredPoint
                        ? hoveredPoint.v
                        : flow!.decode_tok_s
                    ).toFixed(2)
                  : "0.00"}
              </span>
              <span className="hero-unit">{isPrefilling ? "prefill tok/s" : "tok/s"}</span>
            </div>

            <div className="hero-submetrics">
              <div className="submetric">
                <span className="submetric-label">3s avg</span>
                <span className="submetric-value tabular mono">
                  {isLive ? flow!.decode_tok_s_3s_avg.toFixed(1) : "—"}
                </span>
              </div>
              <div className="submetric">
                <span className="submetric-label">Median</span>
                <span className="submetric-value tabular mono">
                  {isLive ? flow!.decode_tok_s_median.toFixed(1) : "—"}
                </span>
              </div>
              <div className="submetric">
                <span className="submetric-label">Prefill</span>
                <span className="submetric-value tabular mono">
                  {isLive ? flow!.prefill_tok_s.toFixed(1) : "—"}
                </span>
              </div>
              <div className="submetric">
                <span className="submetric-label">ITL p50 / p95</span>
                <span className="submetric-value tabular mono">
                  {isLive
                    ? `${flow!.itl_p50_ms.toFixed(1)} / ${flow!.itl_p95_ms.toFixed(1)} ms`
                    : "— / —"}
                </span>
              </div>
            </div>
          </div>

          {isPrefilling && (
            <div
              className="deck-recessed"
              style={{ padding: "10px 14px", marginBottom: 12 }}
              aria-label="Live prefill progress"
            >
              <div className="mem-label-row" style={{ marginBottom: 6 }}>
                <span className="mem-label-title">Prompt Prefill</span>
                <span className="mem-label-val mono tabular">
                  {prefillDone.toLocaleString()} / {prefillTotal.toLocaleString()} tok (
                  {prefillPct.toFixed(0)}%) · {flow!.prefill_tok_s.toFixed(1)} tok/s
                </span>
              </div>
              <div className="context-track" style={{ height: 8 }}>
                <div className="context-fill" style={{ width: `${prefillPct.toFixed(1)}%` }} />
              </div>
            </div>
          )}

          <div
            className="waveform-stage"
            onMouseLeave={() => setHoverIdx(null)}
            onMouseMove={(e) => {
              if (!isLive || chart.pts.length < 2) return;
              const rect = e.currentTarget.getBoundingClientRect();
              const relX = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
              setHoverIdx(Math.round(relX * (chart.pts.length - 1)));
            }}
          >
            {hoveredPoint && (
              <div className="waveform-tooltip mono tabular">
                sample #{(hoverIdx ?? 0) + 1} · {hoveredPoint.v.toFixed(2)} tok/s
              </div>
            )}

            {!isLive && (
              <div className="idle-overlay">
                <div className="idle-overlay-title">No active PolyStrata worker on :7860</div>
                <div className="idle-overlay-sub">
                  Showing real local GPU &amp; RAM readings only. Launch a GGUF model in Engine
                  Tuning or download one from Model Hub to stream live PolyStrata telemetry.
                </div>
                <div
                  style={{
                    display: "flex",
                    gap: 10,
                    marginTop: 12,
                    flexWrap: "wrap",
                    justifyContent: "center",
                  }}
                >
                  <button
                    type="button"
                    className="soft-pill soft-pill-violet"
                    style={{ border: "none", cursor: "pointer" }}
                    onClick={() => onNavigate("engine")}
                  >
                    <SlidersHorizontal size={13} />
                    <span>Open Engine Tuning</span>
                  </button>
                  <button
                    type="button"
                    className="soft-pill"
                    style={{ border: "none", cursor: "pointer" }}
                    onClick={() => onNavigate("hub")}
                  >
                    <DownloadCloud size={13} />
                    <span>Browse Model Hub</span>
                  </button>
                </div>
              </div>
            )}

            <svg
              viewBox={`0 0 ${chart.w} ${chart.h}`}
              width="100%"
              height="100%"
              preserveAspectRatio="none"
              role="img"
              aria-label="Live decode throughput waveform"
            >
              <defs>
                <linearGradient id="wave-fill" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#8b5cf6" stopOpacity="0.42" />
                  <stop offset="55%" stopColor="#4c1d95" stopOpacity="0.18" />
                  <stop offset="100%" stopColor="#090612" stopOpacity="0" />
                </linearGradient>
                <linearGradient id="wave-stroke" x1="0" y1="0" x2="1" y2="0">
                  <stop offset="0%" stopColor="#7c3aed" stopOpacity="0.65" />
                  <stop offset="52%" stopColor="#c4b5fd" stopOpacity="0.92" />
                  <stop offset="100%" stopColor="#e2dde9" stopOpacity="0.96" />
                </linearGradient>
                <filter id="wave-halo" x="-10%" y="-40%" width="120%" height="180%">
                  <feGaussianBlur stdDeviation="7" />
                </filter>
              </defs>

              {chart.area && <path d={chart.area} fill="url(#wave-fill)" />}
              {isLive && (
                <path
                  d={chart.line}
                  fill="none"
                  stroke="#8b5cf6"
                  strokeWidth="8"
                  strokeLinecap="round"
                  opacity="0.34"
                  filter="url(#wave-halo)"
                />
              )}
              <path
                d={chart.line}
                fill="none"
                stroke={isLive ? "url(#wave-stroke)" : "rgba(136,128,159,0.28)"}
                strokeWidth={isLive ? "2.4" : "1.5"}
                strokeLinecap="round"
                strokeDasharray={isLive ? undefined : "5 6"}
              />

              {hoveredPoint && (
                <>
                  <line
                    x1={hoveredPoint.x}
                    y1={0}
                    x2={hoveredPoint.x}
                    y2={chart.h}
                    stroke="rgba(226,221,233,0.18)"
                    strokeWidth="1"
                  />
                  <circle
                    cx={hoveredPoint.x}
                    cy={hoveredPoint.y}
                    r="11"
                    fill="rgba(167,139,250,0.28)"
                  />
                  <circle cx={hoveredPoint.x} cy={hoveredPoint.y} r="4" fill="#f1edf7" />
                </>
              )}
            </svg>
          </div>

          <div className="context-horizon">
            <span className="deck-submeta mono">
              {isLive
                ? `Context ${ctxUsed.toLocaleString()} / ${ctxLimit.toLocaleString()}`
                : "Context — / —"}
            </span>
            <div className="context-track">
              <div className="context-fill" style={{ width: `${ctxPct.toFixed(1)}%` }} />
            </div>
            <span className="deck-submeta mono tabular">
              {isLive ? `${ctxPct.toFixed(1)}%` : "0.0%"}
            </span>
          </div>
        </section>

        {/* Panel 1 — Real-Time Memory & Dynamic Expert Pool Topography */}
        <section className="deck" aria-label="Memory Topography">
          <div className="deck-header">
            <span className="deck-kicker">VRAM Pool &amp; Expert Residency</span>
            <span className="soft-pill mono" style={{ fontSize: 11 }}>
              {isLive && eng ? `strata-poly ${eng.version}` : "Live NVML / RAM"}
            </span>
          </div>

          <div className="mem-section">
            <div className="mem-label-row">
              <span className="mem-label-title">
                VRAM · {vramTotal > 0 ? `${vramTotal} MiB` : "—"}
              </span>
              <span className="mem-label-val mono tabular">
                {vramTotal > 0 ? (
                  <>
                    {vramUsed} used · <strong style={{ color: "#e2dde9" }}>{vramFree}</strong> free
                  </>
                ) : (
                  "Awaiting NVML"
                )}
              </span>
            </div>
            <div className="segmented-bar" title="VRAM pool allocation with WDDM reserve">
              {isLive ? (
                <>
                  <div
                    className="seg seg-trunk"
                    style={{ width: pctVram(alloc!.vram_dense_trunk_mib) }}
                  />
                  <div
                    className="seg seg-gpu-exp"
                    style={{ width: pctVram(alloc!.vram_gpu_expert_cache_mib) }}
                  />
                  <div
                    className="seg seg-kv"
                    style={{ width: pctVram(alloc!.vram_kv_cache_mib) }}
                  />
                  <div
                    className="seg seg-spec"
                    style={{ width: pctVram(alloc!.vram_draft_mib) }}
                  />
                  <div
                    className="seg seg-wddm"
                    style={{ width: pctVram(alloc!.vram_os_wddm_mib) }}
                  />
                </>
              ) : (
                <div className="seg seg-wddm" style={{ width: pctVram(vramUsed) }} />
              )}
              <span className="wddm-marker" style={{ left: `${wddmReserveLinePct.toFixed(1)}%` }} />
            </div>
            <div className="legend-flow mono">
              {isLive ? (
                <>
                  <span className="legend-item">
                    <i className="legend-dot" style={{ background: "#5b21b6" }} />
                    Dense {alloc!.vram_dense_trunk_mib}
                  </span>
                  <span className="legend-item">
                    <i className="legend-dot" style={{ background: "#8b5cf6" }} />
                    Experts {alloc!.vram_gpu_expert_cache_mib}
                  </span>
                  <span className="legend-item">
                    <i className="legend-dot" style={{ background: "#a78bfa" }} />
                    KV {alloc!.vram_kv_cache_mib}
                  </span>
                  <span className="legend-item">
                    <i className="legend-dot" style={{ background: "#cbc3de" }} />
                    Draft {alloc!.vram_draft_mib}
                  </span>
                </>
              ) : (
                <span className="legend-item">
                  <i className="legend-dot" style={{ background: "rgba(112,102,134,0.8)" }} />
                  OS / Desktop {vramUsed} MiB
                </span>
              )}
              <span className="legend-item">
                <i className="legend-dot" style={{ background: "#d4a373" }} />
                550 MiB floor
              </span>
            </div>
          </div>

          <div className="mem-section">
            <div className="mem-label-row">
              <span className="mem-label-title">
                System RAM · {ramTotal > 0 ? `${(ramTotal / 1024).toFixed(1)} GiB` : "—"}
              </span>
              <span className="mem-label-val mono tabular">
                {ramTotal > 0
                  ? `${(commitUsed / 1024).toFixed(1)} GiB commit · ${(ramFree / 1024).toFixed(1)} free`
                  : "—"}
              </span>
            </div>
            <div className="segmented-bar">
              {isLive ? (
                <>
                  <div
                    className="seg seg-ram-exp"
                    style={{ width: pctRam(alloc!.ram_cold_experts_mib) }}
                  />
                  <div className="seg seg-ple" style={{ width: pctRam(alloc!.ram_ple_mib) }} />
                  <div
                    className="seg seg-kv"
                    style={{ width: pctRam(alloc!.ram_kv_pinned_mib) }}
                  />
                  <div
                    className="seg seg-rss"
                    style={{
                      width: pctRam(
                        Math.max(
                          0,
                          commitUsed -
                            alloc!.ram_cold_experts_mib -
                            alloc!.ram_ple_mib -
                            alloc!.ram_kv_pinned_mib,
                        ),
                      ),
                    }}
                  />
                </>
              ) : (
                <div className="seg seg-rss" style={{ width: pctRam(commitUsed) }} />
              )}
            </div>
            <div className="legend-flow mono">
              {isLive ? (
                <>
                  <span className="legend-item">
                    <i className="legend-dot" style={{ background: "#6638b8" }} />
                    Cold Exps {(alloc!.ram_cold_experts_mib / 1024).toFixed(1)}G
                  </span>
                  <span className="legend-item">
                    <i className="legend-dot" style={{ background: "#7a7099" }} />
                    PLE {(alloc!.ram_ple_mib / 1024).toFixed(1)}G
                  </span>
                  <span className="legend-item">
                    <i className="legend-dot" style={{ background: "#a78bfa" }} />
                    Pinned KV {(alloc!.ram_kv_pinned_mib / 1024).toFixed(2)}G
                  </span>
                </>
              ) : (
                <span className="legend-item">Host commit charge (no offloaded MoE weights)</span>
              )}
            </div>
          </div>

          <div className="deck-recessed layer-strip-deck">
            <div className="layer-strip-header mono">
              <span>Dynamic Hot-Expert Cache</span>
              <span>
                {expertsTotal > 0
                  ? `${expertsLoaded.toLocaleString()} / ${expertsTotal.toLocaleString()} (${expertPct.toFixed(1)}%)`
                  : "Awaiting worker"}
              </span>
            </div>
            <div className="context-track" style={{ height: 10, margin: "8px 0" }}>
              <div className="context-fill" style={{ width: `${expertPct.toFixed(1)}%` }} />
            </div>
            <div className="layer-detail-row mono">
              <span>
                VRAM Hit Rate:{" "}
                <strong style={{ color: "#e2dde9" }}>
                  {hitRate !== null ? `${(hitRate * 100).toFixed(1)}%` : "—"}
                </strong>
              </span>
              <span>
                Exact KV · {eng?.ple_direct ? "PLE Direct" : "PLE Mmap"} · {eng?.pool_workers ?? 0}T
              </span>
            </div>
          </div>
        </section>
      </div>

      {/* Row 2 — Lower Telemetry Triad */}
      <div className="bento-row-bottom">
        {/* Panel 3 — Speculative Drafting Inspector */}
        <section className="deck" aria-label="Speculative Drafting Inspector">
          <div className="deck-header">
            <span className="deck-kicker">Speculative Drafting</span>
            <span className="soft-pill mono" style={{ fontSize: 11 }}>
              {isLive ? formatSpecLabel(spec?.mode) : "Inactive"}
            </span>
          </div>

          <div className="spec-body">
            <div className="spec-ring-wrap">
              <svg width="128" height="128" viewBox="0 0 128 128" aria-hidden="true">
                <defs>
                  <linearGradient id="spec-ring-grad" x1="0" y1="0" x2="1" y2="1">
                    <stop offset="0%" stopColor="#6d28d9" />
                    <stop offset="60%" stopColor="#a78bfa" />
                    <stop offset="100%" stopColor="#e2dde9" />
                  </linearGradient>
                  <filter id="ring-glow" x="-30%" y="-30%" width="160%" height="160%">
                    <feGaussianBlur stdDeviation="5" />
                  </filter>
                </defs>
                <circle
                  cx="64"
                  cy="64"
                  r="50"
                  fill="none"
                  stroke="rgba(42,30,68,0.5)"
                  strokeWidth="9"
                />
                {isLive && (
                  <>
                    <circle
                      cx="64"
                      cy="64"
                      r="50"
                      fill="none"
                      stroke="#8b5cf6"
                      strokeWidth="12"
                      strokeLinecap="round"
                      strokeDasharray={ringCircumference}
                      strokeDashoffset={ringOffset}
                      transform="rotate(-90 64 64)"
                      opacity="0.35"
                      filter="url(#ring-glow)"
                    />
                    <circle
                      cx="64"
                      cy="64"
                      r="50"
                      fill="none"
                      stroke="url(#spec-ring-grad)"
                      strokeWidth="8.5"
                      strokeLinecap="round"
                      strokeDasharray={ringCircumference}
                      strokeDashoffset={ringOffset}
                      transform="rotate(-90 64 64)"
                      style={{ transition: "stroke-dashoffset 450ms cubic-bezier(0.22,1,0.36,1)" }}
                    />
                  </>
                )}
              </svg>
              <div className="spec-ring-center">
                <span className="spec-ring-pct tabular">
                  {isLive ? `${acceptPct.toFixed(1)}%` : "0.0%"}
                </span>
                <span className="spec-ring-sub mono">accept</span>
              </div>
            </div>

            <div className="spec-bars">
              <div className="spec-pos-row">
                <div className="spec-pos-label mono">
                  <span>Drafts Accepted</span>
                  <span className="tabular">{isLive ? spec!.drafts_accepted : 0}</span>
                </div>
                <div className="spec-pos-track">
                  <div className="spec-pos-fill" style={{ width: `${acceptPct.toFixed(1)}%` }} />
                </div>
              </div>
              <div className="spec-pos-row">
                <div className="spec-pos-label mono">
                  <span>Expert VRAM Hit Rate</span>
                  <span className="tabular">
                    {hitRate !== null ? `${(hitRate * 100).toFixed(1)}%` : "—"}
                  </span>
                </div>
                <div className="spec-pos-track">
                  <div
                    className="spec-pos-fill"
                    style={{ width: `${hitRate !== null ? (hitRate * 100).toFixed(1) : 0}%` }}
                  />
                </div>
              </div>
              <div className="deck-submeta mono" style={{ marginTop: 4 }}>
                {isLive
                  ? `${spec!.drafts_accepted} / ${spec!.drafts_offered} draft tokens accepted`
                  : "0 / 0 draft tokens accepted"}
              </div>
            </div>
          </div>
        </section>

        {/* Panel 4 — Live Hardware, Thermals & PCIe Bus */}
        <section className="deck" aria-label="Hardware and PCIe Bus">
          <div className="deck-header">
            <span className="deck-kicker">Hardware &amp; PCIe Bus</span>
            <span className="soft-pill mono" style={{ fontSize: 11 }}>
              Disk IO: {diskReadMb.toFixed(1)} MB/s
            </span>
          </div>

          <div className="hw-grid">
            <div className="hw-cell">
              <div className="hw-cell-label">GPU Temp</div>
              <div className="hw-cell-val tabular">
                {gpuTemp > 0 ? gpuTemp : "—"}
                {gpuTemp > 0 && <span className="hw-cell-unit">°C</span>}
              </div>
            </div>
            <div className="hw-cell">
              <div className="hw-cell-label">Power</div>
              <div className="hw-cell-val tabular">
                {gpuPower > 0 ? gpuPower.toFixed(0) : "—"}
                {gpuPower > 0 && <span className="hw-cell-unit">W</span>}
              </div>
            </div>
            <div className="hw-cell">
              <div className="hw-cell-label">Core Clock</div>
              <div className="hw-cell-val tabular">
                {gpuClock > 0 ? gpuClock : "—"}
                {gpuClock > 0 && <span className="hw-cell-unit">MHz</span>}
              </div>
            </div>
            <div className="hw-cell">
              <div className="hw-cell-label">GPU Util</div>
              <div className="hw-cell-val tabular">
                {localSample || isLive ? gpuUtil : "—"}
                {(localSample || isLive) && <span className="hw-cell-unit">%</span>}
              </div>
            </div>
          </div>

          <div className="pcie-bars">
            <div className="pcie-row mono">
              <span>PCIe TX</span>
              <div className="context-track">
                <div
                  className="context-fill"
                  style={{
                    width: `${Math.min(100, (pcieTx / pcieCeilingMb) * 100 * 6).toFixed(1)}%`,
                  }}
                />
              </div>
              <span className="tabular" style={{ textAlign: "right" }}>
                {pcieTx.toFixed(0)} MB/s
              </span>
            </div>
            <div className="pcie-row mono">
              <span>PCIe RX</span>
              <div className="context-track">
                <div
                  className="context-fill"
                  style={{
                    width: `${Math.min(100, (pcieRx / pcieCeilingMb) * 100 * 6).toFixed(1)}%`,
                  }}
                />
              </div>
              <span className="tabular" style={{ textAlign: "right" }}>
                {pcieRx.toFixed(0)} MB/s
              </span>
            </div>
          </div>

          <div className="core-strip mono">
            <span className="deck-submeta">
              {hardware
                ? `CPU ${hardware.cpu.p_core_count}P/${hardware.cpu.e_core_count}E · AVX2=${hardware.cpu.has_avx2 ? "yes" : "no"}`
                : "CPU Topology Pending"}
            </span>
            <span className="deck-submeta tabular">
              {isLive ? `CPU ${snapshot.hardware.cpu_util_pct.toFixed(0)}%` : ""}
            </span>
          </div>
        </section>

        {/* Panel 5 — Dual API Gateway Pulse */}
        <section className="deck" aria-label="API Gateway Pulse">
          <div className="deck-header">
            <span className="deck-kicker">Gateway</span>
            <span className="soft-pill" style={{ fontSize: 11 }}>
              <ShieldCheck size={12} />
              <span>DPAPI</span>
            </span>
          </div>

          <div className="gw-stack">
            <div className="gw-mini-card">
              <div>
                <div className="gw-name">OpenAI API</div>
                <div className="gw-port mono">127.0.0.1:8787/v1</div>
              </div>
              <span className={`gw-aura-dot${isLive && snapshot!.gateway.openai_listening ? "" : " off"}`} />
            </div>

            <div className="gw-mini-card">
              <div>
                <div className="gw-name">Anthropic API</div>
                <div className="gw-port mono">127.0.0.1:8788</div>
              </div>
              <span
                className={`gw-aura-dot${isLive && snapshot!.gateway.anthropic_listening ? "" : " off"}`}
              />
            </div>

            <div className="deck-submeta mono" style={{ padding: "2px 4px" }}>
              Requests:{" "}
              <strong style={{ color: "#e2dde9" }}>
                {isLive ? snapshot!.gateway.total_requests : 0}
              </strong>{" "}
              · Active:{" "}
              <strong style={{ color: "#e2dde9" }}>
                {isLive ? snapshot!.gateway.active_requests : 0}
              </strong>
            </div>

            <button
              type="button"
              className="ghost-action-btn"
              onClick={() => onNavigate("gateway")}
            >
              <span>Endpoints &amp; snippets</span>
              <ArrowUpRight size={14} />
            </button>
          </div>
        </section>
      </div>

      {/* Row 3 — Active PolyStrata Profile Telemetry */}
      <section className="deck" aria-label="Active PolyStrata Execution Profile">
        <div className="deck-header" style={{ marginBottom: 12 }}>
          <span className="deck-kicker">Active PolyStrata Execution Profile</span>
          <span className="soft-pill mono" style={{ fontSize: 11 }}>
            {activePlan
              ? `${activePlan.arch_name} · ${activePlan.vram_pool ? "VRAM Pool" : "Dynamic"} · Exact Routing`
              : "Idle · Configure in Engine Tuning"}
          </span>
        </div>
        {activePlan ? (
          <div className="hw-grid" style={{ marginBottom: 0 }}>
            <div className="hw-cell">
              <div className="hw-cell-label">Context &amp; KV Mode</div>
              <div className="hw-cell-val mono" style={{ fontSize: 13 }}>
                {Math.round(activePlan.context_size / 1024)}K ·{" "}
                {formatKvLabel(activePlan.resolved_kv_mode)}
              </div>
            </div>
            <div className="hw-cell">
              <div className="hw-cell-label">Weights &amp; PLE</div>
              <div className="hw-cell-val mono" style={{ fontSize: 13 }}>
                Native GGUF · PLE {activePlan.resolved_ple_mode}
              </div>
            </div>
            <div className="hw-cell">
              <div className="hw-cell-label">Drafting &amp; Head</div>
              <div className="hw-cell-val mono" style={{ fontSize: 13 }}>
                {formatSpecLabel(activePlan.resolved_drafting)} ·{" "}
                {activePlan.draft_head_q4 ? "Q4 head" : "native"}
              </div>
            </div>
            <div className="hw-cell">
              <div className="hw-cell-label">CPU &amp; Cold Experts</div>
              <div className="hw-cell-val mono" style={{ fontSize: 13 }}>
                {activePlan.cpu_threads}T · RAM{" "}
                {activePlan.resolved_ram_experts_mib === -1
                  ? "all mapped"
                  : activePlan.resolved_ram_experts_mib
                    ? `${activePlan.resolved_ram_experts_mib} MiB`
                    : "auto"}
              </div>
            </div>
          </div>
        ) : (
          <div className="deck-submeta">
            Launch a model from Engine Tuning to inspect active PolyStrata KV offload, expert VRAM
            residency, and live token throughput here.
          </div>
        )}
      </section>
    </div>
  );
}
