import {
  Activity,
  BarChart3,
  DownloadCloud,
  Network,
  SlidersHorizontal,
} from "lucide-react";
import type { DeckView } from "../types/telemetry";

interface OrbitalRailProps {
  activeView: DeckView;
  onSelectView: (view: DeckView) => void;
  liveConnected: boolean;
}

const NAV_ITEMS: { id: DeckView; label: string; icon: typeof Activity }[] = [
  { id: "telemetry", label: "Telemetry Deck", icon: Activity },
  { id: "hub", label: "Model Hub", icon: DownloadCloud },
  { id: "engine", label: "Engine Tuning", icon: SlidersHorizontal },
  { id: "benchmarks", label: "Benchmarks", icon: BarChart3 },
  { id: "gateway", label: "API Gateway", icon: Network },
];

export function OrbitalRail({
  activeView,
  onSelectView,
  liveConnected,
}: OrbitalRailProps) {
  return (
    <aside className="orbital-rail" aria-label="Primary navigation">
      <div className="rail-brand" title="Yttrium">
        <svg width="24" height="24" viewBox="0 0 28 28" fill="none" aria-hidden="true">
          <defs>
            <linearGradient id="yt-mark" x1="0" y1="0" x2="28" y2="28">
              <stop offset="0%" stopColor="#e2dde9" />
              <stop offset="55%" stopColor="#a78bfa" />
              <stop offset="100%" stopColor="#5b21b6" />
            </linearGradient>
          </defs>
          <ellipse
            cx="14"
            cy="14"
            rx="11"
            ry="5.5"
            transform="rotate(-32 14 14)"
            stroke="url(#yt-mark)"
            strokeWidth="1.4"
            opacity="0.72"
          />
          <path
            d="M8.5 7.5L14 15.2L19.5 7.5M14 15.2V22"
            stroke="#e2dde9"
            strokeWidth="2.1"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
      </div>

      <nav className="rail-nav">
        {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
          const active = activeView === id;
          return (
            <button
              key={id}
              type="button"
              className={`rail-btn${active ? " active" : ""}`}
              onClick={() => onSelectView(id)}
              aria-label={label}
              aria-current={active ? "page" : undefined}
            >
              <Icon size={19} strokeWidth={active ? 2 : 1.7} />
              <span className="rail-tooltip">{label}</span>
            </button>
          );
        })}
      </nav>

      <div
        className="rail-orb-wrap"
        title={liveConnected ? "Connected to live worker on :7860" : "Engine idle (no active worker)"}
      >
        <span className={`pulse-orb ${liveConnected ? "live" : ""}`} />
        <span className="rail-mode-tag mono">{liveConnected ? "live" : "idle"}</span>
      </div>
    </aside>
  );
}
