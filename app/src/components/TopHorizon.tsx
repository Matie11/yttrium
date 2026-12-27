import { Cpu, SlidersHorizontal, Square } from "lucide-react";
import type { DeckView, HardwareProfile } from "../types/telemetry";

interface TopHorizonProps {
  modelAlias: string | null;
  hardware: HardwareProfile | null;
  liveConnected: boolean;
  managedRunning: boolean;
  engineLaunching: boolean;
  stopping: boolean;
  onStopEngine: () => void;
  onNavigate: (view: DeckView) => void;
}

export function TopHorizon({
  modelAlias,
  hardware,
  liveConnected,
  managedRunning,
  engineLaunching,
  stopping,
  onStopEngine,
  onNavigate,
}: TopHorizonProps) {
  const shortGpu = hardware
    ? hardware.gpu.name.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "")
    : "GPU Probe Pending";
  const gpuPillText = hardware
    ? `${shortGpu} · sm_${hardware.gpu.compute_major}${hardware.gpu.compute_minor} · PCIe ${hardware.gpu.pcie_link.generation}.0 x${hardware.gpu.pcie_link.width}`
    : "Awaiting NVML hardware probe";

  return (
    <header className="top-horizon">
      <div className="horizon-left">
        <div className="horizon-title-group">
          <span className="brand-wordmark">Yttrium</span>
          {modelAlias && <span className="model-subtitle mono">{modelAlias}</span>}
        </div>

        <span className="soft-pill mono">
          <Cpu size={12} />
          <span>{gpuPillText}</span>
        </span>
      </div>

      <div className="horizon-right">
        <span className={`soft-pill mono ${liveConnected || engineLaunching ? "soft-pill-violet" : ""}`}>
          <span
            className={`pulse-orb ${liveConnected ? "live" : engineLaunching ? "recorded" : ""}`}
            style={{ width: 8, height: 8 }}
          />
          <span>
            {stopping
              ? "STOPPING..."
              : engineLaunching
                ? "LOADING WEIGHTS..."
                : liveConnected
                  ? "LIVE · 5 Hz (:7860)"
                  : "IDLE · Engine Stopped"}
          </span>
        </span>

        {managedRunning || engineLaunching ? (
          <button
            type="button"
            className="soft-pill"
            disabled={stopping}
            style={{ border: "none", cursor: stopping ? "wait" : "pointer", color: "#e8b4c0" }}
            onClick={onStopEngine}
          >
            <Square size={11} />
            <span>
              {stopping
                ? "Stopping..."
                : engineLaunching
                  ? "Cancel Load"
                  : "Stop Engine"}
            </span>
          </button>
        ) : (
          !liveConnected && (
            <button
              type="button"
              className="soft-pill soft-pill-violet"
              style={{ border: "none", cursor: "pointer" }}
              onClick={() => onNavigate("engine")}
            >
              <SlidersHorizontal size={12} />
              <span>Engine Tuning</span>
            </button>
          )
        )}
      </div>
    </header>
  );
}
