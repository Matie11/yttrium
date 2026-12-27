import { useState } from "react";
import {
  LIVE_AGENTIC_TELEMETRY,
  POLYSTRATA_RTX3070_MATRIX,
  REFERENCE_HARDWARE_LABEL,
} from "../lib/referenceBenchmarks";

export function BenchmarksView() {
  const [section, setSection] = useState<"matrix" | "live">("matrix");
  const maxDecode = Math.max(...POLYSTRATA_RTX3070_MATRIX.map((r) => r.decodeAgg));

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      <section className="deck deck-hero">
        <div className="deck-header" style={{ flexWrap: "wrap" }}>
          <div>
            <div className="deck-kicker">
              Verified RTX 3070 8 GB Benchmarks · PolyStrata v0.2.20-poly.17
            </div>
            <div className="deck-submeta" style={{ marginTop: 4 }}>
              {REFERENCE_HARDWARE_LABEL}
            </div>
          </div>

          <div className="mode-switch">
            <button
              type="button"
              className={`mode-switch-btn${section === "matrix" ? " active" : ""}`}
              onClick={() => setSection("matrix")}
            >
              Deterministic Matrix
            </button>
            <button
              type="button"
              className={`mode-switch-btn${section === "live" ? " active" : ""}`}
              onClick={() => setSection("live")}
            >
              Live 96K Telemetry
            </button>
          </div>
        </div>

        {section === "matrix" ? (
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            {POLYSTRATA_RTX3070_MATRIX.map((row) => {
              const pct = (row.decodeAgg / maxDecode) * 100;
              return (
                <div key={row.id} className={`bench-row${row.winner ? " winner" : ""}`}>
                  <div style={{ minWidth: 0 }}>
                    <div
                      className="mono"
                      style={{
                        fontSize: 12.5,
                        color: row.winner ? "#f0ecf8" : "#c9c2d4",
                        fontWeight: row.winner ? 600 : 500,
                        overflow: "hidden",
                        textOverflow: "ellipsis",
                        whiteSpace: "nowrap",
                      }}
                    >
                      {row.id}
                    </div>
                    <div className="deck-submeta mono" style={{ fontSize: 11, marginTop: 2 }}>
                      {row.ctx} · {row.kv} · {row.routing} · {row.experts} · commit{" "}
                      {(row.commitPeakMib / 1024).toFixed(1)} GiB
                    </div>
                  </div>

                  <div className="bench-bar-track">
                    <div
                      className={`bench-bar-fill${row.winner ? "" : " muted"}`}
                      style={{ width: `${pct.toFixed(1)}%` }}
                    />
                  </div>

                  <div className="mono tabular" style={{ textAlign: "right" }}>
                    <div style={{ fontSize: 15, fontWeight: 600, color: "#e2dde9" }}>
                      {row.decodeAgg.toFixed(2)}
                    </div>
                    <div className="deck-submeta" style={{ fontSize: 10 }}>
                      decode tok/s
                    </div>
                  </div>

                  <div className="mono tabular" style={{ textAlign: "right" }}>
                    <div style={{ fontSize: 13.5, color: "#c9c2d4" }}>
                      {row.hitPct !== null ? `${row.hitPct.toFixed(1)}%` : "—"}
                    </div>
                    <div className="deck-submeta" style={{ fontSize: 10 }}>
                      VRAM hit
                    </div>
                  </div>

                  <div className="mono tabular" style={{ textAlign: "right" }}>
                    <div style={{ fontSize: 13.5, color: "#a78bfa" }}>
                      {row.acceptPct !== null ? `${row.acceptPct.toFixed(1)}%` : "—"}
                    </div>
                    <div className="deck-submeta" style={{ fontSize: 10 }}>
                      MTP accept
                    </div>
                  </div>
                </div>
              );
            })}
            <div className="deck-submeta mono" style={{ fontSize: 11, marginTop: 4 }}>
              Measured with `yttrium.exe bench --matrix poly-rtx8gb --ctx 96000` (temperature=0,
              seed=42, max_tokens=128, thinking off, 100% native weights &amp; exact routing).
            </div>
          </div>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <div className="hw-grid" style={{ marginBottom: 0 }}>
              {LIVE_AGENTIC_TELEMETRY.map((item) => (
                <div key={item.id} className="hw-cell">
                  <div className="hw-cell-label">{item.label}</div>
                  <div className="hw-cell-val mono tabular" style={{ fontSize: 20 }}>
                    {item.value}
                  </div>
                  <div className="deck-submeta mono" style={{ fontSize: 10.5, marginTop: 4 }}>
                    {item.contextState}
                  </div>
                  <div className="deck-submeta" style={{ fontSize: 11, marginTop: 4 }}>
                    {item.detail}
                  </div>
                </div>
              ))}
            </div>
            <div className="deck-submeta mono" style={{ fontSize: 11, marginTop: 4 }}>
              Live Telemetry Deck readings during multi-turn 96K agentic coding sessions on the
              same RTX 3070 8 GB + PCIe 4.0 x16 host (not deterministic `yttrium bench` runs).
            </div>
          </div>
        )}
      </section>

      <div className="bento-row-bottom">
        <div className="deck">
          <div className="deck-kicker" style={{ marginBottom: 8 }}>
            Exact-Routing Decode
          </div>
          <div className="hero-number tabular" style={{ fontSize: 38, marginBottom: 6 }}>
            62.10
          </div>
          <div className="deck-submeta">
            Deterministic `vram_q8_native` hits 62.10 tok/s (80.9% MTP accept); RAM-backed exact
            `kvblock_fp16_native` hits 58.26 tok/s (81.7% MTP accept) with 11.4 GiB lower commit.
          </div>
        </div>
        <div className="deck">
          <div className="deck-kicker" style={{ marginBottom: 8 }}>
            Hot Expert Residency
          </div>
          <div className="hero-number tabular" style={{ fontSize: 38, marginBottom: 6 }}>
            1,925
          </div>
          <div className="deck-submeta">
            Unified 2 MiB VRAM pooling keeps up to 1,925 routed experts resident on an 8 GB GPU
            (55.0% hit rate) alongside exact full-history KV cache and zero expert pruning.
          </div>
        </div>
        <div className="deck">
          <div className="deck-kicker" style={{ marginBottom: 8 }}>
            Low-Commit 96K KV Cache
          </div>
          <div className="hero-number tabular" style={{ fontSize: 38, marginBottom: 6 }}>
            26.0 GiB
          </div>
          <div className="deck-submeta">
            `kvblock_q8_native` (`--kv q8_0 --kv-block-cache` + `--ram-experts-mib -1`) holds peak
            commit at 26,611 MiB on 32 GiB DDR5 (63.8 GB/s) for sustained 96K agentic sessions.
          </div>
        </div>
      </div>
    </div>
  );
}
