import {
  Check,
  Copy,
  Eye,
  EyeOff,
  KeyRound,
  Lock,
  Play,
  RotateCcw,
  ShieldCheck,
  Tag,
  Unlock,
} from "lucide-react";
import { useEffect, useState } from "react";
import {
  invokeGetEndpointKeys,
  invokeSetEndpointModelOverride,
  invokeSetGatewayAuth,
  invokeTestEndpoint,
  isTauriRuntime,
} from "../lib/telemetryClient";
import type {
  EndpointKeys,
  EndpointModelOverrides,
  EndpointTestResult,
  PublicEndpoints,
} from "../types/telemetry";

interface GatewayViewProps {
  endpoints: PublicEndpoints;
  liveConnected: boolean;
  totalRequests: number;
  activeRequests: number;
  onOverridesUpdated?: (updated: EndpointModelOverrides) => void;
}

function maskKey(key: string): string {
  if (key.length <= 14) return "•".repeat(key.length);
  return `${key.slice(0, 10)}${"•".repeat(12)}${key.slice(-4)}`;
}

export function GatewayView({
  endpoints,
  liveConnected,
  totalRequests,
  activeRequests,
  onOverridesUpdated,
}: GatewayViewProps) {
  const inTauri = isTauriRuntime();
  const [keys, setKeys] = useState<EndpointKeys | null>(null);
  const [requireApiKey, setRequireApiKey] = useState(false);
  const [authSaving, setAuthSaving] = useState(false);
  const [showOpenaiKey, setShowOpenaiKey] = useState(false);
  const [showAnthropicKey, setShowAnthropicKey] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [testingOpenai, setTestingOpenai] = useState(false);
  const [testingAnthropic, setTestingAnthropic] = useState(false);
  const [openaiTest, setOpenaiTest] = useState<EndpointTestResult | null>(null);
  const [anthropicTest, setAnthropicTest] = useState<EndpointTestResult | null>(null);
  const [openaiModelDraft, setOpenaiModelDraft] = useState(endpoints.openai.model_override ?? "");
  const [anthropicModelDraft, setAnthropicModelDraft] = useState(
    endpoints.anthropic.model_override ?? "",
  );
  const [savingModelProto, setSavingModelProto] = useState<"openai" | "anthropic" | "both" | null>(
    null,
  );
  const [modelSaveNotice, setModelSaveNotice] = useState<{
    openai: { ok: boolean; text: string } | null;
    anthropic: { ok: boolean; text: string } | null;
  }>({ openai: null, anthropic: null });

  useEffect(() => {
    let active = true;
    invokeGetEndpointKeys().then((res) => {
      if (active && res) {
        setKeys(res);
        setRequireApiKey(res.require_api_key);
        setOpenaiModelDraft(res.openai_model_override ?? "");
        setAnthropicModelDraft(res.anthropic_model_override ?? "");
      }
    });
    return () => {
      active = false;
    };
  }, [endpoints.openai.key_suffix, endpoints.anthropic.key_suffix]);

  const handleSaveModelOverride = async (
    protocol: "openai" | "anthropic" | "both",
    rawValue: string | null,
  ) => {
    const trimmed = rawValue?.trim() ?? "";
    const normalized = trimmed.length > 0 ? trimmed : null;
    setSavingModelProto(protocol);
    setModelSaveNotice((prev) => ({
      openai: protocol === "openai" || protocol === "both" ? null : prev.openai,
      anthropic: protocol === "anthropic" || protocol === "both" ? null : prev.anthropic,
    }));
    try {
      const updated = await invokeSetEndpointModelOverride(protocol, normalized);
      if (!updated) {
        const notice = { ok: false, text: "Available in native yttrium-deck.exe" };
        setModelSaveNotice((prev) => ({
          openai: protocol === "openai" || protocol === "both" ? notice : prev.openai,
          anthropic: protocol === "anthropic" || protocol === "both" ? notice : prev.anthropic,
        }));
        return;
      }
      setKeys((prev) =>
        prev
          ? {
              ...prev,
              openai_model_override: updated.openai_model_override,
              anthropic_model_override: updated.anthropic_model_override,
            }
          : prev,
      );
      if (protocol === "openai" || protocol === "both") {
        setOpenaiModelDraft(updated.openai_model_override ?? "");
      }
      if (protocol === "anthropic" || protocol === "both") {
        setAnthropicModelDraft(updated.anthropic_model_override ?? "");
      }
      onOverridesUpdated?.(updated);
      const okText =
        normalized === null
          ? "Reverted to loaded model ID"
          : protocol === "both"
            ? "Applied to OpenAI & Anthropic"
            : "Saved & applied live";
      const notice = { ok: true, text: okText };
      setModelSaveNotice((prev) => ({
        openai: protocol === "openai" || protocol === "both" ? notice : prev.openai,
        anthropic: protocol === "anthropic" || protocol === "both" ? notice : prev.anthropic,
      }));
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      const notice = { ok: false, text: msg };
      setModelSaveNotice((prev) => ({
        openai: protocol === "openai" || protocol === "both" ? notice : prev.openai,
        anthropic: protocol === "anthropic" || protocol === "both" ? notice : prev.anthropic,
      }));
    } finally {
      setSavingModelProto(null);
    }
  };

  const handleToggleAuth = async () => {
    const next = !requireApiKey;
    setAuthSaving(true);
    try {
      const saved = await invokeSetGatewayAuth(next);
      setRequireApiKey(saved);
    } finally {
      setAuthSaving(false);
    }
  };

  const handleTest = async (protocol: "openai" | "anthropic") => {
    if (protocol === "openai") {
      setTestingOpenai(true);
      setOpenaiTest(null);
      try {
        setOpenaiTest(await invokeTestEndpoint("openai"));
      } finally {
        setTestingOpenai(false);
      }
    } else {
      setTestingAnthropic(true);
      setAnthropicTest(null);
      try {
        setAnthropicTest(await invokeTestEndpoint("anthropic"));
      } finally {
        setTestingAnthropic(false);
      }
    }
  };

  const realOpenaiKey = keys?.openai_key ?? "";
  const realAnthropicKey = keys?.anthropic_key ?? "";

  const displayOpenaiKey = realOpenaiKey
    ? showOpenaiKey
      ? realOpenaiKey
      : maskKey(realOpenaiKey)
    : "<OPENAI_KEY_FROM_DPAPI>";
  const displayAnthropicKey = realAnthropicKey
    ? showAnthropicKey
      ? realAnthropicKey
      : maskKey(realAnthropicKey)
    : "<ANTHROPIC_KEY_FROM_DPAPI>";

  const copyOpenaiKey = realOpenaiKey || "yttrium-local";
  const copyAnthropicKey = realAnthropicKey || "yttrium-local";

  const savedOpenaiOverride =
    keys?.openai_model_override ?? endpoints.openai.model_override ?? null;
  const savedAnthropicOverride =
    keys?.anthropic_model_override ?? endpoints.anthropic.model_override ?? null;
  const loadedOpenaiModel =
    endpoints.openai.loaded_model ??
    (liveConnected && endpoints.openai.model !== "—" ? endpoints.openai.model : null);
  const loadedAnthropicModel =
    endpoints.anthropic.loaded_model ??
    (liveConnected && endpoints.anthropic.model !== "—" ? endpoints.anthropic.model : null);
  const effectiveOpenaiModel =
    savedOpenaiOverride ||
    (endpoints.openai.model !== "—" ? endpoints.openai.model : "yttrium-local");
  const effectiveAnthropicModel =
    savedAnthropicOverride ||
    (endpoints.anthropic.model !== "—" ? endpoints.anthropic.model : "yttrium-local");

  const openaiCurlDisplay = `curl ${endpoints.openai.base_url}/chat/completions \\
  -H "Authorization: Bearer ${displayOpenaiKey}" \\
  -H "Content-Type: application/json" \\
  -d '{"model":"${effectiveOpenaiModel}","messages":[{"role":"user","content":"Hello"}]}'`;

  const openaiCurlCopy = `curl ${endpoints.openai.base_url}/chat/completions \\
  -H "Authorization: Bearer ${copyOpenaiKey}" \\
  -H "Content-Type: application/json" \\
  -d '{"model":"${effectiveOpenaiModel}","messages":[{"role":"user","content":"Hello"}]}'`;

  const anthropicEnvDisplay = `set ANTHROPIC_BASE_URL=${endpoints.anthropic.base_url}
set ANTHROPIC_API_KEY=${displayAnthropicKey}
set ANTHROPIC_MODEL=${effectiveAnthropicModel}`;

  const anthropicEnvCopy = `set ANTHROPIC_BASE_URL=${endpoints.anthropic.base_url}
set ANTHROPIC_API_KEY=${copyAnthropicKey}
set ANTHROPIC_MODEL=${effectiveAnthropicModel}`;

  const copyText = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId(null), 1800);
    } catch {
      // Ignore clipboard failures.
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      {/* Top Gateway Status & Live Auth Mode */}
      <section className="deck">
        <div className="deck-header" style={{ marginBottom: 12 }}>
          <span className="deck-kicker">Local Gateway Status &amp; Auth Mode</span>
          <span
            className={`soft-pill mono${liveConnected ? " soft-pill-violet" : ""}`}
            style={{ fontSize: 11 }}
          >
            {liveConnected ? "Listening on :8787 & :8788" : "Engine Stopped — Start in Engine Tuning"}
          </span>
        </div>
        <div className="toggle-row">
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            {requireApiKey ? (
              <Lock size={15} color="#a78bfa" />
            ) : (
              <Unlock size={15} color="#a78bfa" />
            )}
            <div>
              <div className="mem-label-title">Require API Key on 127.0.0.1</div>
              <div className="option-tile-desc">
                {requireApiKey
                  ? "Strict DPAPI Key Required — Bearer, x-api-key, or api-key checked"
                  : "Open Localhost — any or blank API key works (CORS enabled, single-model auto-routing)"}
              </div>
            </div>
          </div>
          <button
            type="button"
            className={`toggle-pill${requireApiKey ? " on" : ""}`}
            disabled={authSaving}
            onClick={handleToggleAuth}
            aria-label="Toggle API key enforcement on localhost"
          >
            <span className="toggle-knob" />
          </button>
        </div>
      </section>

      <div className="bento-row-top">
        <section className="deck deck-hero">
          <div className="deck-header">
            <span className="deck-kicker">OpenAI-Compatible Endpoint</span>
            <span className="soft-pill mono" style={{ fontSize: 11 }}>
              <Lock size={11} />
              <span>{realOpenaiKey ? `...${realOpenaiKey.slice(-4)}` : endpoints.openai.key_suffix}</span>
            </span>
          </div>
          <div className="mono" style={{ fontSize: 18, color: "#e2dde9", marginBottom: 6 }}>
            {endpoints.openai.base_url}
          </div>
          <div className="deck-submeta" style={{ marginBottom: 14 }}>
            Supports /v1/models, /v1/chat/completions, /v1/completions, /v1/responses (+ /no-v1
            aliases, full CORS, any model name routed to loaded model).
          </div>

          <div
            className="deck-recessed"
            style={{
              padding: "10px 12px",
              marginBottom: 12,
              display: "flex",
              alignItems: "center",
              gap: 8,
              flexWrap: "wrap",
            }}
          >
            <KeyRound size={14} color="#a78bfa" />
            <span
              className="mono"
              style={{
                flex: "1 1 180px",
                minWidth: 0,
                fontSize: 12,
                color: realOpenaiKey ? "#e2dde9" : "var(--text-slate)",
                overflowWrap: "anywhere",
                userSelect: "all",
              }}
            >
              {realOpenaiKey
                ? showOpenaiKey
                  ? realOpenaiKey
                  : maskKey(realOpenaiKey)
                : inTauri
                  ? "Loading DPAPI key..."
                  : "Available in native yttrium-deck.exe"}
            </span>
            {realOpenaiKey && (
              <>
                <button
                  type="button"
                  className="soft-pill"
                  style={{ border: "none", cursor: "pointer" }}
                  onClick={() => setShowOpenaiKey((v) => !v)}
                  aria-label={showOpenaiKey ? "Hide OpenAI API key" : "Show OpenAI API key"}
                >
                  {showOpenaiKey ? <EyeOff size={12} /> : <Eye size={12} />}
                  <span>{showOpenaiKey ? "Hide" : "Show"}</span>
                </button>
                <button
                  type="button"
                  className="soft-pill soft-pill-violet"
                  style={{ border: "none", cursor: "pointer" }}
                  onClick={() => copyText("openai-key", realOpenaiKey)}
                >
                  {copiedId === "openai-key" ? <Check size={12} /> : <Copy size={12} />}
                  <span>{copiedId === "openai-key" ? "Copied" : "Copy Key"}</span>
                </button>
              </>
            )}
          </div>

          <div
            className="deck-recessed"
            style={{
              padding: "10px 12px",
              marginBottom: 12,
              display: "flex",
              flexDirection: "column",
              gap: 8,
            }}
          >
            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: 8,
                flexWrap: "wrap",
              }}
            >
              <span
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  gap: 6,
                  fontSize: 11.5,
                  fontWeight: 600,
                  color: "#e2dde9",
                }}
              >
                <Tag size={13} color="#a78bfa" />
                <span>Model ID Override</span>
              </span>
              <span
                className={`soft-pill mono${savedOpenaiOverride ? " soft-pill-violet" : ""}`}
                style={{ fontSize: 10.5 }}
              >
                {savedOpenaiOverride ? "Custom" : "Auto (Loaded Model)"}
              </span>
            </div>
            <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
              <input
                type="text"
                className="obsidian-input mono"
                style={{ flex: "1 1 180px", minWidth: 0, padding: "7px 10px" }}
                value={openaiModelDraft}
                onChange={(e) => setOpenaiModelDraft(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && savingModelProto === null) {
                    handleSaveModelOverride("openai", openaiModelDraft);
                  }
                }}
                placeholder={
                  loadedOpenaiModel ? `Auto (${loadedOpenaiModel})` : "e.g. local-coder"
                }
                aria-label="OpenAI custom model ID override"
              />
              <button
                type="button"
                className="soft-pill soft-pill-violet"
                style={{ border: "none", cursor: "pointer" }}
                disabled={savingModelProto !== null}
                onClick={() => handleSaveModelOverride("openai", openaiModelDraft)}
              >
                <Check size={12} />
                <span>{savingModelProto === "openai" ? "Saving..." : "Save"}</span>
              </button>
              <button
                type="button"
                className="soft-pill"
                style={{ border: "none", cursor: "pointer" }}
                disabled={savingModelProto !== null}
                onClick={() => handleSaveModelOverride("both", openaiModelDraft)}
              >
                <span>{savingModelProto === "both" ? "Applying..." : "Apply Both"}</span>
              </button>
              {(savedOpenaiOverride || openaiModelDraft.trim()) && (
                <button
                  type="button"
                  className="soft-pill"
                  style={{ border: "none", cursor: "pointer" }}
                  disabled={savingModelProto !== null}
                  onClick={() => handleSaveModelOverride("openai", null)}
                  aria-label="Reset OpenAI model ID override"
                >
                  <RotateCcw size={12} />
                  <span>Reset</span>
                </button>
              )}
            </div>
            <div style={{ fontSize: 11, color: "var(--text-slate)" }}>
              Advertised on /v1/models and all JSON/SSE responses. PolyStrata keeps using the loaded
              model internally.
            </div>
            {modelSaveNotice.openai && (
              <div
                className={`inline-notice ${modelSaveNotice.openai.ok ? "ok" : "warn"} mono`}
                style={{ marginTop: 2, padding: "6px 10px", fontSize: 11 }}
              >
                {modelSaveNotice.openai.text}
              </div>
            )}
          </div>

          <div className="cmd-box" style={{ marginBottom: 10 }}>
            {openaiCurlDisplay}
          </div>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            <button
              type="button"
              className="ghost-action-btn"
              onClick={() => copyText("openai", openaiCurlCopy)}
            >
              {copiedId === "openai" ? <Check size={14} /> : <Copy size={14} />}
              <span>{copiedId === "openai" ? "Copied cURL snippet" : "Copy cURL snippet"}</span>
            </button>
            <button
              type="button"
              className="primary-violet-btn"
              disabled={testingOpenai}
              onClick={() => handleTest("openai")}
            >
              <Play size={13} />
              <span>{testingOpenai ? "Testing..." : "Test OpenAI Endpoint"}</span>
            </button>
          </div>
          {openaiTest && (
            <div className={`inline-notice ${openaiTest.ok ? "ok" : "warn"} mono`}>
              {openaiTest.ok
                ? `HTTP ${openaiTest.status} · ${openaiTest.latency_ms} ms${openaiTest.model ? ` · model: ${openaiTest.model}` : ""} · "${openaiTest.reply}"`
                : `HTTP ${openaiTest.status || "ERR"} · ${openaiTest.error ?? "Request failed"}`}
            </div>
          )}
        </section>

        <section className="deck">
          <div className="deck-header">
            <span className="deck-kicker">Anthropic-Compatible Endpoint</span>
            <span className="soft-pill mono" style={{ fontSize: 11 }}>
              <Lock size={11} />
              <span>
                {realAnthropicKey ? `...${realAnthropicKey.slice(-4)}` : endpoints.anthropic.key_suffix}
              </span>
            </span>
          </div>
          <div className="mono" style={{ fontSize: 18, color: "#e2dde9", marginBottom: 6 }}>
            {endpoints.anthropic.base_url}
          </div>
          <div className="deck-submeta" style={{ marginBottom: 14 }}>
            Compatible with Claude Code &amp; Anthropic SDKs via /v1/messages (x-api-key, api-key,
            or Bearer).
          </div>

          <div
            className="deck-recessed"
            style={{
              padding: "10px 12px",
              marginBottom: 12,
              display: "flex",
              alignItems: "center",
              gap: 8,
              flexWrap: "wrap",
            }}
          >
            <KeyRound size={14} color="#a78bfa" />
            <span
              className="mono"
              style={{
                flex: "1 1 180px",
                minWidth: 0,
                fontSize: 12,
                color: realAnthropicKey ? "#e2dde9" : "var(--text-slate)",
                overflowWrap: "anywhere",
                userSelect: "all",
              }}
            >
              {realAnthropicKey
                ? showAnthropicKey
                  ? realAnthropicKey
                  : maskKey(realAnthropicKey)
                : inTauri
                  ? "Loading DPAPI key..."
                  : "Available in native yttrium-deck.exe"}
            </span>
            {realAnthropicKey && (
              <>
                <button
                  type="button"
                  className="soft-pill"
                  style={{ border: "none", cursor: "pointer" }}
                  onClick={() => setShowAnthropicKey((v) => !v)}
                  aria-label={showAnthropicKey ? "Hide Anthropic API key" : "Show Anthropic API key"}
                >
                  {showAnthropicKey ? <EyeOff size={12} /> : <Eye size={12} />}
                  <span>{showAnthropicKey ? "Hide" : "Show"}</span>
                </button>
                <button
                  type="button"
                  className="soft-pill soft-pill-violet"
                  style={{ border: "none", cursor: "pointer" }}
                  onClick={() => copyText("anthropic-key", realAnthropicKey)}
                >
                  {copiedId === "anthropic-key" ? <Check size={12} /> : <Copy size={12} />}
                  <span>{copiedId === "anthropic-key" ? "Copied" : "Copy Key"}</span>
                </button>
              </>
            )}
          </div>

          <div
            className="deck-recessed"
            style={{
              padding: "10px 12px",
              marginBottom: 12,
              display: "flex",
              flexDirection: "column",
              gap: 8,
            }}
          >
            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: 8,
                flexWrap: "wrap",
              }}
            >
              <span
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  gap: 6,
                  fontSize: 11.5,
                  fontWeight: 600,
                  color: "#e2dde9",
                }}
              >
                <Tag size={13} color="#a78bfa" />
                <span>Model ID Override</span>
              </span>
              <span
                className={`soft-pill mono${savedAnthropicOverride ? " soft-pill-violet" : ""}`}
                style={{ fontSize: 10.5 }}
              >
                {savedAnthropicOverride ? "Custom" : "Auto (Loaded Model)"}
              </span>
            </div>
            <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
              <input
                type="text"
                className="obsidian-input mono"
                style={{ flex: "1 1 180px", minWidth: 0, padding: "7px 10px" }}
                value={anthropicModelDraft}
                onChange={(e) => setAnthropicModelDraft(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && savingModelProto === null) {
                    handleSaveModelOverride("anthropic", anthropicModelDraft);
                  }
                }}
                placeholder={
                  loadedAnthropicModel
                    ? `Auto (${loadedAnthropicModel})`
                    : "e.g. claude-sonnet-4-5"
                }
                aria-label="Anthropic custom model ID override"
              />
              <button
                type="button"
                className="soft-pill soft-pill-violet"
                style={{ border: "none", cursor: "pointer" }}
                disabled={savingModelProto !== null}
                onClick={() => handleSaveModelOverride("anthropic", anthropicModelDraft)}
              >
                <Check size={12} />
                <span>{savingModelProto === "anthropic" ? "Saving..." : "Save"}</span>
              </button>
              <button
                type="button"
                className="soft-pill"
                style={{ border: "none", cursor: "pointer" }}
                disabled={savingModelProto !== null}
                onClick={() => handleSaveModelOverride("both", anthropicModelDraft)}
              >
                <span>{savingModelProto === "both" ? "Applying..." : "Apply Both"}</span>
              </button>
              {(savedAnthropicOverride || anthropicModelDraft.trim()) && (
                <button
                  type="button"
                  className="soft-pill"
                  style={{ border: "none", cursor: "pointer" }}
                  disabled={savingModelProto !== null}
                  onClick={() => handleSaveModelOverride("anthropic", null)}
                  aria-label="Reset Anthropic model ID override"
                >
                  <RotateCcw size={12} />
                  <span>Reset</span>
                </button>
              )}
            </div>
            <div style={{ fontSize: 11, color: "var(--text-slate)" }}>
              Advertised on /v1/models and all JSON/SSE responses. PolyStrata keeps using the loaded
              model internally.
            </div>
            {modelSaveNotice.anthropic && (
              <div
                className={`inline-notice ${modelSaveNotice.anthropic.ok ? "ok" : "warn"} mono`}
                style={{ marginTop: 2, padding: "6px 10px", fontSize: 11 }}
              >
                {modelSaveNotice.anthropic.text}
              </div>
            )}
          </div>

          <div className="cmd-box" style={{ marginBottom: 10 }}>
            {anthropicEnvDisplay}
          </div>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            <button
              type="button"
              className="ghost-action-btn"
              onClick={() => copyText("anthropic", anthropicEnvCopy)}
            >
              {copiedId === "anthropic" ? <Check size={14} /> : <Copy size={14} />}
              <span>
                {copiedId === "anthropic" ? "Copied environment vars" : "Copy environment vars"}
              </span>
            </button>
            <button
              type="button"
              className="primary-violet-btn"
              disabled={testingAnthropic}
              onClick={() => handleTest("anthropic")}
            >
              <Play size={13} />
              <span>{testingAnthropic ? "Testing..." : "Test Anthropic Endpoint"}</span>
            </button>
          </div>
          {anthropicTest && (
            <div className={`inline-notice ${anthropicTest.ok ? "ok" : "warn"} mono`}>
              {anthropicTest.ok
                ? `HTTP ${anthropicTest.status} · ${anthropicTest.latency_ms} ms${anthropicTest.model ? ` · model: ${anthropicTest.model}` : ""} · "${anthropicTest.reply}"`
                : `HTTP ${anthropicTest.status || "ERR"} · ${anthropicTest.error ?? "Request failed"}`}
            </div>
          )}
        </section>
      </div>

      <section className="deck">
        <div className="deck-header">
          <span className="deck-kicker">Security &amp; Live Gateway Counters</span>
          <span className="soft-pill">
            <ShieldCheck size={12} />
            <span>
              {requireApiKey
                ? "Strict DPAPI key · Cross-key 401 · CORS on"
                : "Open 127.0.0.1 · CORS on · Foreign Control Origin 403"}
            </span>
          </span>
        </div>
        <div className="hw-grid" style={{ marginBottom: 0 }}>
          <div className="hw-cell">
            <div className="hw-cell-label">Bind Scope</div>
            <div className="hw-cell-val mono" style={{ fontSize: 15 }}>
              127.0.0.1
            </div>
          </div>
          <div className="hw-cell">
            <div className="hw-cell-label">Key Storage</div>
            <div className="hw-cell-val" style={{ fontSize: 15 }}>
              Win DPAPI
            </div>
          </div>
          <div className="hw-cell">
            <div className="hw-cell-label">Total Requests</div>
            <div className="hw-cell-val tabular">{totalRequests}</div>
          </div>
          <div className="hw-cell">
            <div className="hw-cell-label">Active Streams</div>
            <div className="hw-cell-val tabular">{activeRequests}</div>
          </div>
        </div>
      </section>
    </div>
  );
}
