/**
 * Freshly measured RTX 3070 8 GB PolyStrata benchmark datasets
 * (`yttrium.exe bench --matrix poly-rtx8gb --ctx 96000`).
 */

export interface BenchRowData {
  id: string;
  kv: string;
  routing: string;
  experts: string;
  hitPct: number | null;
  ctx: string;
  minFreeVramMib: number;
  commitPeakMib: number;
  prefillMed: number;
  decodeAgg: number;
  decodeMed: number;
  acceptPct: number | null;
  winner?: boolean;
}

export interface LiveTelemetryMetric {
  id: string;
  label: string;
  contextState: string;
  value: string;
  detail: string;
}

export const REFERENCE_HARDWARE_LABEL =
  "35B-A3B qwen4exp MoE (UD-Q3_K_XL, 28.76 GiB) · 96K ctx · RTX 3070 8 GB (CUDA 13 sm_86, PCIe 4.0 x16) · i5-13400F · 32 GiB RAM (63.8 GB/s)";

export const POLYSTRATA_RTX3070_MATRIX: BenchRowData[] = [
  {
    id: "vram_q8_native",
    ctx: "96K",
    kv: "Q8_0 (VRAM)",
    routing: "exact full-history",
    experts: "1925/10496",
    hitPct: 55.0,
    minFreeVramMib: 268,
    commitPeakMib: 39250,
    prefillMed: 141.3,
    decodeAgg: 62.1,
    decodeMed: 61.77,
    acceptPct: 80.9,
    winner: true,
  },
  {
    id: "kvblock_fp16_native",
    ctx: "96K",
    kv: "KV Block Cache · FP16",
    routing: "exact full-history",
    experts: "1814/10496",
    hitPct: 51.5,
    minFreeVramMib: 283,
    commitPeakMib: 27594,
    prefillMed: 119.8,
    decodeAgg: 58.26,
    decodeMed: 58.92,
    acceptPct: 81.7,
  },
  {
    id: "kvblock_q8_native",
    ctx: "96K",
    kv: "KV Block Cache · Q8_0",
    routing: "exact full-history",
    experts: "1817/10496",
    hitPct: 52.9,
    minFreeVramMib: 206,
    commitPeakMib: 26611,
    prefillMed: 131.3,
    decodeAgg: 56.55,
    decodeMed: 57.48,
    acceptPct: 76.9,
  },
];

export const LIVE_AGENTIC_TELEMETRY: LiveTelemetryMetric[] = [
  {
    id: "short-prefill",
    label: "Short-Prompt Prefill",
    contextState: "96K max context",
    value: "~8,000 tok/s",
    detail: "Observed live Telemetry Deck prefill rate on short prompts",
  },
  {
    id: "system-prefill-30k",
    label: "30K System-Prompt Prefill",
    contextState: "30K prompt / 96K max",
    value: "1,500–1,800 tok/s",
    detail: "Observed live prefill rate on full 30K agentic system prompt",
  },
  {
    id: "decode-median-34k",
    label: "Decode Median (Filled Context)",
    contextState: "34K filled / 96K max",
    value: "~64 tok/s",
    detail: "Sustained live median decode speed during multi-turn coding session",
  },
  {
    id: "decode-3s-avg-34k",
    label: "Decode 3-Second Average",
    contextState: "34K filled / 96K max",
    value: "~75 tok/s",
    detail: "Observed live 3s rolling decode throughput at 34K/96K context",
  },
];
