import { Download } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { BenchmarksView } from "./components/BenchmarksView";
import { EngineView } from "./components/EngineView";
import { GatewayView } from "./components/GatewayView";
import { HubView } from "./components/HubView";
import { NebulaBackdrop } from "./components/NebulaBackdrop";
import { OrbitalRail } from "./components/OrbitalRail";
import { TelemetryDeckView } from "./components/TelemetryDeckView";
import { TopHorizon } from "./components/TopHorizon";
import {
  fetchLiveBootstrap,
  invokeCheckAppUpdate,
  invokeCheckRuntimeStatus,
  invokeEngineStatus,
  invokeGetAppPaths,
  invokeInstallAppUpdate,
  invokeInstallRuntime,
  invokeListLocalModels,
  invokeProbeHardware,
  invokeSampleHardware,
  invokeStopEngine,
  isTauriRuntime,
  listenAppUpdateProgress,
  listenRuntimeSetupProgress,
  openTelemetryStream,
} from "./lib/telemetryClient";
import type {
  AppPathsInfo,
  AppUpdateProgress,
  AppUpdateStatus,
  DeckView,
  ExecutionPlan,
  HardwareProfile,
  LocalLiveSample,
  LocalModelEntry,
  PublicEndpoints,
  RuntimeInstallProgress,
  RuntimeStatus,
  TelemetrySnapshot,
} from "./types/telemetry";

const EMPTY_ENDPOINTS: PublicEndpoints = {
  openai: {
    base_url: "http://127.0.0.1:8787/v1",
    port: 8787,
    model: "—",
    enabled: false,
    key_suffix: "DPAPI",
  },
  anthropic: {
    base_url: "http://127.0.0.1:8788",
    port: 8788,
    model: "—",
    enabled: false,
    key_suffix: "DPAPI",
  },
};

export function App() {
  const [activeView, setActiveView] = useState<DeckView>("telemetry");
  const [liveConnected, setLiveConnected] = useState(false);
  const [managedRunning, setManagedRunning] = useState(false);
  const [engineLaunching, setEngineLaunching] = useState(false);
  const [stopping, setStopping] = useState(false);
  const closeStreamRef = useRef<(() => void) | null>(null);

  const [hardware, setHardware] = useState<HardwareProfile | null>(null);
  const [localSample, setLocalSample] = useState<LocalLiveSample | null>(null);
  const [localModels, setLocalModels] = useState<LocalModelEntry[]>([]);
  const [selectedModel, setSelectedModel] = useState<LocalModelEntry | null>(null);
  const [appPaths, setAppPaths] = useState<AppPathsInfo | null>(null);
  const [runtimeStatus, setRuntimeStatus] = useState<RuntimeStatus | null>(null);
  const [installingRuntime, setInstallingRuntime] = useState(false);
  const [runtimeProgress, setRuntimeProgress] = useState<RuntimeInstallProgress | null>(null);
  const [runtimeError, setRuntimeError] = useState<string | null>(null);

  const [appUpdate, setAppUpdate] = useState<AppUpdateStatus | null>(null);
  const [checkingAppUpdate, setCheckingAppUpdate] = useState(false);
  const [appUpdateDismissed, setAppUpdateDismissed] = useState(false);
  const [installingAppUpdate, setInstallingAppUpdate] = useState(false);
  const [appUpdateProgress, setAppUpdateProgress] = useState<AppUpdateProgress | null>(null);
  const [appUpdateError, setAppUpdateError] = useState<string | null>(null);
  const [appUpdateNotice, setAppUpdateNotice] = useState<string | null>(null);

  const [endpoints, setEndpoints] = useState<PublicEndpoints>(EMPTY_ENDPOINTS);
  const [activePlan, setActivePlan] = useState<ExecutionPlan | null>(null);
  const [modelAlias, setModelAlias] = useState<string | null>(null);
  const [history, setHistory] = useState<TelemetrySnapshot[]>([]);
  const [snapshot, setSnapshot] = useState<TelemetrySnapshot | null>(null);

  const refreshLocalModels = useCallback((extraDir?: string) => {
    invokeListLocalModels(extraDir).then((list) => {
      setLocalModels(list);
      setSelectedModel((prev) => prev ?? list[0] ?? null);
    });
  }, []);

  // Probe real local hardware, runtime readiness & local GGUF library on startup (inside Tauri).
  useEffect(() => {
    let active = true;
    invokeProbeHardware(0).then((hw) => {
      if (active && hw) setHardware(hw);
    });
    invokeGetAppPaths().then((paths) => {
      if (active && paths) setAppPaths(paths);
    });
    invokeCheckRuntimeStatus().then((rt) => {
      if (active && rt) setRuntimeStatus(rt);
    });
    invokeCheckAppUpdate()
      .then((u) => {
        if (active && u) setAppUpdate(u);
      })
      .catch(() => {});
    refreshLocalModels();
    invokeEngineStatus().then((running) => {
      if (active) setManagedRunning(running);
    });
    let unlisten: (() => void) | null = null;
    listenRuntimeSetupProgress((p) => {
      if (active) setRuntimeProgress(p);
    }).then((fn) => {
      unlisten = fn;
    });
    let unlistenUpdate: (() => void) | null = null;
    listenAppUpdateProgress((p) => {
      if (active) setAppUpdateProgress(p);
    }).then((fn) => {
      unlistenUpdate = fn;
    });
    return () => {
      active = false;
      if (unlisten) unlisten();
      if (unlistenUpdate) unlistenUpdate();
    };
  }, [refreshLocalModels]);

  const handleCheckAppUpdate = async () => {
    if (checkingAppUpdate) return;
    setCheckingAppUpdate(true);
    setAppUpdateError(null);
    setAppUpdateNotice(null);
    try {
      const [status, rt] = await Promise.all([
        invokeCheckAppUpdate(),
        invokeCheckRuntimeStatus(),
      ]);
      if (rt) setRuntimeStatus(rt);
      if (status) {
        setAppUpdate(status);
        setAppUpdateDismissed(false);
        if (!status.update_available) {
          const msg = rt?.update_available
            ? `Yttrium v${status.current_version} is up to date · PolyStrata ${rt.polystrata_version} update available below.`
            : `Yttrium v${status.current_version} is up to date · PolyStrata ${rt?.polystrata_version ?? "runtime"} ready.`;
          setAppUpdateNotice(msg);
          window.setTimeout(() => setAppUpdateNotice(null), 5000);
        }
      }
    } catch (err) {
      setAppUpdateError(err instanceof Error ? err.message : String(err));
    } finally {
      setCheckingAppUpdate(false);
    }
  };

  const handleInstallAppUpdate = async () => {
    if (installingAppUpdate) return;
    setInstallingAppUpdate(true);
    setAppUpdateError(null);
    setAppUpdateProgress(null);
    try {
      await invokeInstallAppUpdate();
    } catch (err) {
      setAppUpdateError(err instanceof Error ? err.message : String(err));
      setInstallingAppUpdate(false);
    }
  };

  const handleInstallRuntime = async () => {
    if (installingRuntime) return;
    setInstallingRuntime(true);
    setRuntimeError(null);
    setRuntimeProgress(null);
    try {
      const updated = await invokeInstallRuntime();
      setRuntimeStatus(updated);
    } catch (err) {
      setRuntimeError(err instanceof Error ? err.message : String(err));
    } finally {
      setInstallingRuntime(false);
    }
  };

  // Poll real live NVML GPU & RAM metrics every 1.5s when inside Tauri so idle state stays truthful.
  useEffect(() => {
    if (!isTauriRuntime()) return;
    let active = true;
    const tick = () => {
      invokeSampleHardware(0).then((s) => {
        if (active && s) setLocalSample(s);
      });
    };
    tick();
    const id = window.setInterval(tick, 1500);
    return () => {
      active = false;
      window.clearInterval(id);
    };
  }, []);

  // Connect strictly to the real loopback :7860 control/telemetry SSE stream (zero fake replay).
  useEffect(() => {
    let cancelled = false;

    const connect = async () => {
      const boot = await fetchLiveBootstrap();
      if (cancelled) return;
      if (!boot) {
        setLiveConnected(false);
        setSnapshot(null);
        setHistory([]);
        setModelAlias(null);
        setEndpoints(EMPTY_ENDPOINTS);
        setActivePlan(null);
        return;
      }
      setLiveConnected(true);
      setModelAlias(boot.model);
      if (boot.hardware) setHardware(boot.hardware);
      if (boot.endpoints) setEndpoints(boot.endpoints);
      setActivePlan(boot.plan ?? null);
      if (boot.history.length > 0) {
        setHistory(boot.history.slice(-60));
        setSnapshot(boot.history[boot.history.length - 1]);
      }
      if (closeStreamRef.current) {
        closeStreamRef.current();
        closeStreamRef.current = null;
      }
      closeStreamRef.current = openTelemetryStream(
        (frame) => {
          if (cancelled) return;
          setLiveConnected(true);
          setSnapshot(frame);
          setHistory((prev) => [...prev.slice(-59), frame]);
        },
        () => {
          if (cancelled) return;
          setLiveConnected(false);
          if (closeStreamRef.current) {
            closeStreamRef.current();
            closeStreamRef.current = null;
          }
        },
      );
    };

    connect();
    const retry = window.setInterval(() => {
      if (!closeStreamRef.current) connect();
    }, 3000);

    return () => {
      cancelled = true;
      window.clearInterval(retry);
      if (closeStreamRef.current) {
        closeStreamRef.current();
        closeStreamRef.current = null;
      }
    };
  }, [managedRunning]);

  const handleStopEngine = async () => {
    if (stopping) return;
    setStopping(true);
    // Close SSE stream BEFORE invoking stop_engine so :7860 has zero open clients.
    if (closeStreamRef.current) {
      closeStreamRef.current();
      closeStreamRef.current = null;
    }
    try {
      await invokeStopEngine();
    } finally {
      setStopping(false);
      setEngineLaunching(false);
      setManagedRunning(false);
      setLiveConnected(false);
      setSnapshot(null);
      setHistory([]);
      setModelAlias(null);
      setEndpoints(EMPTY_ENDPOINTS);
      setActivePlan(null);
    }
  };

  return (
    <>
      <NebulaBackdrop />
      <div className="app-shell">
        <OrbitalRail
          activeView={activeView}
          onSelectView={setActiveView}
          liveConnected={liveConnected}
        />

        <main className="main-stage">
          <TopHorizon
            modelAlias={modelAlias}
            hardware={hardware}
            liveConnected={liveConnected}
            managedRunning={managedRunning}
            engineLaunching={engineLaunching}
            stopping={stopping}
            appUpdate={appUpdate}
            checkingAppUpdate={checkingAppUpdate}
            onCheckAppUpdate={handleCheckAppUpdate}
            onRevealAppUpdate={() => setAppUpdateDismissed(false)}
            onStopEngine={handleStopEngine}
            onNavigate={setActiveView}
          />

          {appUpdateNotice && (
            <div className="inline-notice ok mono" style={{ marginBottom: 14 }}>
              {appUpdateNotice}
            </div>
          )}

          {appUpdateError && (!appUpdate?.update_available || appUpdateDismissed) && (
            <div className="inline-notice warn mono" style={{ marginBottom: 14 }}>
              {appUpdateError}
            </div>
          )}

          {appUpdate?.update_available && !appUpdateDismissed && (
            <section className="deck" style={{ marginBottom: 18, borderColor: "rgba(167,139,250,0.42)" }}>
              <div
                className="deck-header"
                style={{
                  flexWrap: "wrap",
                  gap: 12,
                  marginBottom: appUpdateProgress || appUpdateError ? 12 : 0,
                }}
              >
                <div>
                  <div className="deck-kicker">
                    Yttrium Update Available ({appUpdate.latest_tag})
                  </div>
                  <div className="deck-submeta" style={{ marginTop: 4 }}>
                    <span className="mono">
                      v{appUpdate.current_version} → v{appUpdate.latest_version}
                    </span>
                    {" · "}
                    {appUpdate.release_name} — downloads from GitHub Releases and verifies{" "}
                    <span className="mono">SHA256SUMS.txt</span> before launching the installer.
                  </div>
                </div>
                <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                  <button
                    type="button"
                    className="chip-btn"
                    disabled={installingAppUpdate}
                    onClick={() => setAppUpdateDismissed(true)}
                  >
                    Later
                  </button>
                  <button
                    type="button"
                    className="primary-violet-btn"
                    disabled={installingAppUpdate}
                    onClick={handleInstallAppUpdate}
                  >
                    <Download size={14} />
                    <span>
                      {installingAppUpdate
                        ? "Updating..."
                        : `Update to ${appUpdate.latest_tag}`}
                    </span>
                  </button>
                </div>
              </div>
              {appUpdateProgress && (
                <div className="deck-recessed" style={{ padding: "10px 12px" }}>
                  <div className="mem-label-row mono" style={{ fontSize: 11.5 }}>
                    <span>
                      [{appUpdateProgress.stage}] {appUpdateProgress.detail}
                    </span>
                    <span className="tabular">
                      {appUpdateProgress.total_bytes
                        ? `${((appUpdateProgress.downloaded_bytes / appUpdateProgress.total_bytes) * 100).toFixed(1)}%`
                        : ""}
                    </span>
                  </div>
                  <div className="context-track" style={{ marginTop: 6 }}>
                    <div
                      className="context-fill"
                      style={{
                        width: appUpdateProgress.total_bytes
                          ? `${Math.min(100, (appUpdateProgress.downloaded_bytes / appUpdateProgress.total_bytes) * 100).toFixed(1)}%`
                          : appUpdateProgress.stage === "launching"
                            ? "100%"
                            : "65%",
                      }}
                    />
                  </div>
                </div>
              )}
              {appUpdateError && <div className="inline-notice warn mono">{appUpdateError}</div>}
            </section>
          )}

          {runtimeStatus && (!runtimeStatus.ready || runtimeStatus.update_available) && (
            <section className="deck" style={{ marginBottom: 18, borderColor: "rgba(167,139,250,0.35)" }}>
              <div className="deck-header" style={{ flexWrap: "wrap", gap: 12, marginBottom: runtimeProgress || runtimeError ? 12 : 0 }}>
                <div>
                  <div className="deck-kicker">
                    {runtimeStatus.ready && runtimeStatus.update_available
                      ? `PolyStrata Runtime Update Available (${runtimeStatus.polystrata_version})`
                      : `PolyStrata Engine Setup Required (${runtimeStatus.polystrata_version})`}
                  </div>
                  <div className="deck-submeta" style={{ marginTop: 4 }}>
                    {runtimeStatus.ready && runtimeStatus.update_available ? (
                      <>
                        Installed:{" "}
                        <span className="mono">{runtimeStatus.installed_version ?? "older / unversioned"}</span>{" "}
                        → Target: <span className="mono">{runtimeStatus.polystrata_version}</span>{" "}
                        (enables NemoChonk 95B &amp; latest CUDA optimizations) into{" "}
                        <span className="mono">{runtimeStatus.install_root}</span>.
                      </>
                    ) : (
                      <>
                        Downloads PolyStrata (MIT), portable Python 3.12 (PSF-2.0), and NVIDIA CUDA 13
                        runtime wheels from PyPI (governed by the NVIDIA CUDA Toolkit EULA) into{" "}
                        <span className="mono">{runtimeStatus.install_root}</span> (no admin required).
                      </>
                    )}
                  </div>
                </div>
                <button
                  type="button"
                  className="primary-violet-btn"
                  disabled={installingRuntime}
                  onClick={handleInstallRuntime}
                >
                  <Download size={14} />
                  <span>
                    {installingRuntime
                      ? runtimeStatus.ready && runtimeStatus.update_available
                        ? "Updating PolyStrata..."
                        : "Installing PolyStrata..."
                      : runtimeStatus.ready && runtimeStatus.update_available
                        ? "Update PolyStrata Runtime"
                        : "Install PolyStrata Runtime"}
                  </span>
                </button>
              </div>
              {runtimeProgress && (
                <div className="deck-recessed" style={{ padding: "10px 12px" }}>
                  <div className="mem-label-row mono" style={{ fontSize: 11.5 }}>
                    <span>
                      [{Math.min(runtimeProgress.step_index + 1, runtimeProgress.step_count)}/
                      {runtimeProgress.step_count}] {runtimeProgress.step_label} — {runtimeProgress.detail}
                    </span>
                    <span className="tabular">
                      {runtimeProgress.total_bytes
                        ? `${((runtimeProgress.downloaded_bytes / runtimeProgress.total_bytes) * 100).toFixed(1)}%`
                        : ""}
                    </span>
                  </div>
                  <div className="context-track" style={{ marginTop: 6 }}>
                    <div
                      className="context-fill"
                      style={{
                        width: runtimeProgress.total_bytes
                          ? `${Math.min(100, (runtimeProgress.downloaded_bytes / runtimeProgress.total_bytes) * 100).toFixed(1)}%`
                          : `${Math.min(100, ((runtimeProgress.step_index + 0.5) / runtimeProgress.step_count) * 100).toFixed(0)}%`,
                      }}
                    />
                  </div>
                </div>
              )}
              {runtimeError && <div className="inline-notice warn mono">{runtimeError}</div>}
            </section>
          )}

          {activeView === "telemetry" && (
            <TelemetryDeckView
              liveConnected={liveConnected}
              snapshot={snapshot}
              history={history}
              hardware={hardware}
              localSample={localSample}
              activePlan={activePlan}
              onNavigate={setActiveView}
            />
          )}
          {activeView === "hub" && (
            <HubView
              hardware={hardware}
              localModels={localModels}
              defaultModelsDir={appPaths?.models_dir ?? ""}
              onRefreshLocal={refreshLocalModels}
              onSelectLocalModel={(entry) => {
                setSelectedModel(entry);
                setActiveView("engine");
              }}
            />
          )}
          {activeView === "engine" && (
            <EngineView
              hardware={hardware}
              localModels={localModels}
              selectedModel={selectedModel}
              managedRunning={managedRunning}
              engineLaunching={engineLaunching}
              runtimeReady={runtimeStatus?.ready ?? true}
              onLaunchingChange={setEngineLaunching}
              onNavigate={setActiveView}
              onEngineStarted={() => {
                setEngineLaunching(false);
                setManagedRunning(true);
                setActiveView("telemetry");
              }}
              onEngineStopped={handleStopEngine}
            />
          )}
          {activeView === "benchmarks" && <BenchmarksView />}
          {activeView === "gateway" && (
            <GatewayView
              endpoints={endpoints}
              liveConnected={liveConnected}
              totalRequests={snapshot?.gateway.total_requests ?? 0}
              activeRequests={snapshot?.gateway.active_requests ?? 0}
              onOverridesUpdated={(updated) => {
                setEndpoints((prev) => ({
                  openai: {
                    ...prev.openai,
                    model: updated.openai_effective_model,
                    model_override: updated.openai_model_override,
                  },
                  anthropic: {
                    ...prev.anthropic,
                    model: updated.anthropic_effective_model,
                    model_override: updated.anthropic_model_override,
                  },
                }));
              }}
            />
          )}
        </main>
      </div>
    </>
  );
}
export default App;
