# Yttrium Architecture (PolyStrata Edition)

**Yttrium** is a native Rust + Tauri v2 control plane, API gateway, telemetry hub, and A/B benchmarker engineered purely around **PolyStrata (`strata-poly`)** for consumer NVIDIA GPUs (**8–12 GB VRAM**, **<=32 GB RAM**).

---

## 1. System Topology

```mermaid
flowchart LR
    subgraph Clients["Local API Clients & Harnesses"]
        OAI["OpenAI-Compatible\n(OpenCode, Codex CLI, Cursor)"]
        ANT["Anthropic-Compatible\n(Claude Desktop, Claude Code)"]
        UI["Tauri v2 Telemetry Deck\n(yttrium-deck.exe) / CLI"]
    end

    subgraph RustHost["Yttrium Rust Runtime (crates/*)"]
        GW["yttrium-gateway\n:8787 OpenAI | :8788 Anthropic\n:7860 Control/SSE\nDPAPI KeyStore + Origin 403\nLive Model ID Override Rewriter"]
        TEL["yttrium-telemetry\n5 Hz Collector + Ring Buffer\nPolyStrata /metrics JSON Parser"]
        PLAN["yttrium-planner\nVRAM Pool / Adaptive Exact KV\nNative Weights / Lossless MTP"]
        SUP["yttrium-supervisor\nAuto Tokenizer + Run-Config JSON\nWindows Job Object Tree Guard"]
        HW["yttrium-hw\nNVML + CPU P-Core + RAM BW"]
        GGUF["yttrium-gguf\nGGUF v3 Shard Parser\nPolyStrata Arch Capability Check"]
    end

    subgraph Worker["Isolated PolyStrata Worker Tree (Job Object)"]
        PY["serve/server.py (Python 3.12)\n:8080 Loopback + Internal Key\nTokenizer · Jinja · Tool Calls"]
        POLY["strata-poly.exe (CUDA 13)\nv0.2.20-poly.19 / engine 0.1.66\nDynamic Hot-Expert Pool + Exact KV Block Cache"]
    end

    OAI --> GW
    ANT --> GW
    UI <-->|"SSE JSON / REST"| GW
    GW --> TEL
    GW -->|"Worker alias + internal key"| PY
    TEL -->|"GET /metrics"| PY
    TEL -->|"NVML & Win32 Memory"| HW
    PLAN --> HW
    PLAN --> GGUF
    SUP --> PLAN
    SUP -->|"JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE"| PY
    PY <-->|"stdin/stdout --serve"| POLY
```

---

## 2. Workspace Crate Dependency Graph

```mermaid
flowchart TD
    HW["yttrium-hw"]
    GGUF["yttrium-gguf"]
    PLAN["yttrium-planner"]
    TEL["yttrium-telemetry"]
    SUP["yttrium-supervisor"]
    HUB["yttrium-hub"]
    GW["yttrium-gateway"]
    BENCH["yttrium-bench"]
    CLI["yttrium-cli"]
    DECK["app/src-tauri (yttrium-deck)"]

    PLAN --> HW
    PLAN --> GGUF
    TEL --> HW
    TEL --> PLAN
    SUP --> HW
    SUP --> GGUF
    SUP --> PLAN
    HUB --> HW
    HUB --> GGUF
    HUB --> PLAN
    GW --> HW
    GW --> TEL
    BENCH --> HW
    BENCH --> GGUF
    BENCH --> PLAN
    BENCH --> SUP
    BENCH --> TEL
    BENCH --> GW
    CLI --> HW
    CLI --> GGUF
    CLI --> PLAN
    CLI --> SUP
    CLI --> TEL
    CLI --> GW
    CLI --> HUB
    CLI --> BENCH
    DECK --> HW
    DECK --> GGUF
    DECK --> PLAN
    DECK --> SUP
    DECK --> TEL
    DECK --> GW
    DECK --> HUB
```

| Crate / Package | Role |
|---|---|
| `crates/yttrium-hw` | NVML GPU probe, PCIe link telemetry, CPU P/E-core topology, Win32 memory & commit charge, sequential RAM bandwidth microbenchmark |
| `crates/yttrium-gguf` | Pure-Rust GGUF v3 shard parser, 14-architecture `strata-poly` support filter, array-typed metadata support, bounded 4 MiB HTTP `Range` remote inspection |
| `crates/yttrium-planner` | Deterministic execution planner (`--vram-pool`, adaptive exact KV / `--kv-block-cache`, lossless MTP + `--draft-head-q4` + `--leviathan`, `--ram-experts-mib`, `--ple-mmap` / `--ple-direct`) |
| `crates/yttrium-supervisor` | Runtime discovery, 1-click PolyStrata/CUDA 13/Python 3.12 installer (`installer.rs`), GGUF tokenizer extraction, Windows Job Object lifecycle & WDDM VRAM reserve verification |
| `crates/yttrium-telemetry` | 5-panel snapshot schema, PolyStrata `/metrics` JSON parser, 5 Hz ring buffer & broadcast SSE hub |
| `crates/yttrium-gateway` | OpenAI (`:8787`), Anthropic (`:8788`), and Control/SSE (`:7860`) Axum servers, DPAPI keystore, constant-time auth, CORS, Origin `403` guard, live Model ID override JSON/SSE rewriter |
| `crates/yttrium-hub` | TOML profile persistence, strict PolyStrata-only Hugging Face search, pre-download fit check, resumable `.part` downloads with SHA-256 validation |
| `crates/yttrium-bench` | Native Rust A/B benchmark runner (`poly-rtx8gb` / `quick` matrices) with JSON & Markdown export |
| `crates/yttrium-cli` | Headless `yttrium` binary (`probe`, `inspect`, `plan`, `serve`, `setup`, `bench`, `download`) |
| `app/` | React 19 + TypeScript + Vite frontend embedded in Tauri v2 (`app/src-tauri`, `yttrium-deck.exe`) |

---

## 3. Gateway Model ID Override Flow

Custom Model ID overrides are strictly isolated at the gateway boundary so external harnesses see the user's chosen model ID end-to-end while PolyStrata keeps receiving the real loaded model alias (`worker_model_alias`) for model-family heuristics and `check_model` checks.

```mermaid
sequenceDiagram
    participant Client as "External Harness (Claude / OpenCode / Codex)"
    participant GW as "yttrium-gateway (:8787 / :8788)"
    participant Worker as "PolyStrata server.py (:8080)"

    Client->>GW: "GET /v1/models"
    GW-->>Client: "id = effective_model_id (override or loaded alias)"

    Client->>GW: "POST /v1/chat/completions or /v1/responses or /v1/messages"
    Note over GW: "Snapshot override once per request (Arc<RwLock<Option<String>>>)"
    GW->>Worker: "POST with model = worker_model_alias + internal key"
    Worker-->>GW: "JSON or SSE stream with worker_model_alias"
    Note over GW: "Rewrite model, message.model, response.model\n(chunk-boundary-safe SSE line buffer)"
    GW-->>Client: "JSON or SSE stream with effective_model_id"
```

- When no override is set, streaming SSE passes straight through with zero JSON re-serialization overhead.
- Overrides are stored per protocol (`openai`, `anthropic`) in DPAPI-encrypted `yttrium-endpoints.json` and updated live via `set_endpoint_model_override` without restarting the worker.

---

## 4. Tauri v2 Desktop App (`app/`)

The React frontend exposes five views via the floating `OrbitalRail`:

| View Component | Purpose |
|---|---|
| `TelemetryDeckView` | Live 5 Hz VRAM/RAM allocation map, token flow & ITL percentiles, MTP acceptance stats, NVML GPU/PCIe bus telemetry |
| `HubView` | PolyStrata-filtered Hugging Face search, remote 4 MiB GGUF fit check, resumable downloads, local model library |
| `EngineView` | Model/profile selector, KV/drafting/PLE/RAM/sampling controls, live execution plan breakdown, Launch/Stop/Cancel controls |
| `BenchmarksView` | Reference RTX 3070 8 GB exact-routing baseline comparisons and methodology view |
| `GatewayView` | OpenAI (`:8787`) & Anthropic (`:8788`) status, auth mode toggle, masked DPAPI key controls, live **Model ID Override** panels, copyable snippets, live endpoint tester |

`app/src-tauri/src/lib.rs` registers **29 IPC commands** grouped across:
- **Paths, Runtime Bootstrap & Updates (5):** `get_app_paths`, `check_runtime_status`, `install_runtime`, `check_app_update`, `install_app_update`
- **Dialogs & Local Hardware/Library (5):** `pick_model_file`, `pick_directory`, `probe_local_hardware`, `sample_local_hardware`, `list_local_models`
- **Profiles & Session Persistence (6):** `list_saved_profiles`, `save_user_profile`, `list_user_profiles`, `delete_user_profile`, `load_last_session`, `save_last_session`
- **Inspection & Planning (2):** `inspect_local_model`, `compute_execution_plan`
- **Hugging Face Model Hub (4):** `hf_search_models`, `hf_list_gguf`, `hf_check_fit`, `hf_download_files`
- **Engine Lifecycle (3):** `start_engine`, `stop_engine`, `engine_runtime_status`
- **API Gateway & Overrides (4):** `get_endpoint_keys`, `set_gateway_auth`, `set_endpoint_model_override`, `test_endpoint`

---

## 5. Key 8 GB VRAM Engineering Policies (Quality-First Exact Routing)

1. **Dynamic 2 MiB VRAM Pooling (`--vram-pool`) & 100% Native GGUF Weights:** Dense trunk weights remain untouched at native GGUF quantization. Load-time weight requantization (`--dense-requant`), expert skipping/pruning, expert deferral, 4-bit KV, and approximate sparse KV are permanently excluded.
2. **Adaptive Exact KV Cache & Long-Context RAM Block Cache (`--kv-block-cache`):** `Auto` selects `--kv q8_0 --kv-block-cache` on `qwen4exp` when VRAM <= 12 GB and context > 22.5K, `int8` on `gemma4`, `fp8` on `inkling2*` (SM80+), `q8_0` where supported, and `fp16` on all remaining architectures (`glm5next`, `deepseek4`, `clover_moe`, `qwen3next`).
3. **Lossless Speculative Drafting (`--draft-vocab-file` + `--draft-head-q4` + `--leviathan`):** Cuts MTP draft LM head VRAM from 220.6 MiB to 116.8 MiB with 0% quality loss (`output.weight` untouched), keeps byte-identical `F32` rollback snapshots, and unconditionally enables `--leviathan` lossless rejection sampling.
4. **32 GiB RAM Cold-Expert Mapping (`--ram-experts-mib -1`):** Keeps cold experts in OS page cache at ~40 GB/s RAM bandwidth instead of throttling to a 1024 MiB cap and paging from SSD.
5. **Process Tree Safety (`JobGuard`):** Binds `serve/server.py` and child `strata-poly.exe` / `strata-vision.exe` processes to a Windows Job Object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.

---

## 6. Runtime & Persistent Storage Layout

All per-user data defaults to `%LOCALAPPDATA%\Yttrium` (override via `YTTRIUM_HOME`; models directory override via `YTTRIUM_MODELS_DIR`):

```text
%LOCALAPPDATA%\Yttrium\
  engine\
    polystrata\terminal\       # Pinned PolyStrata server.py, tools, draft_vocab.bin
    polystrata-bin\            # strata-poly.exe, strata-vision.exe, CUDA 13 DLLs, profiles
    python\                    # Isolated portable Python 3.12 runtime
  models\                      # Downloaded GGUF models
  profiles\                    # User-saved TOML model profiles
  polystrata-cache\            # Extracted GGUF tokenizers, ephemeral run configs, logs
  last-session.toml            # Last launched session profile
  yttrium-endpoints.json       # DPAPI-encrypted API keys, auth flag, model ID overrides
```

---

## 7. Decoupled Telemetry Contract (`:7860`)

- `GET /api/v1/status` — Worker readiness and loaded model alias
- `GET /api/v1/hardware` — Static hardware probe snapshot
- `GET /api/v1/endpoints` — Public endpoint metadata with live `model`, `loaded_model`, and `model_override`
- `GET /api/v1/plan` — Active `ExecutionPlan` JSON
- `GET /api/v1/telemetry/latest` — Latest `TelemetrySnapshot`
- `GET /api/v1/telemetry/history` — Recent ring-buffer frames (up to 180)
- `GET /api/v1/telemetry/stream` — Server-Sent Events (`5 Hz`) emitting JSON `TelemetrySnapshot` frames (`allocation`, `token_flow`, `speculation`, `hardware`, `gateway`, `engine`: `PolyEngineTelemetry`)
- Foreign browser `Origin` headers are rejected with `HTTP 403`.

---

## 8. CI/CD & Release Automation

- **CI (`.github/workflows/ci.yml`):** Runs on every push/PR to `main`:
  - Rust workspace on `windows-latest` and `ubuntu-latest`: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`.
  - Frontend on `ubuntu-latest`: `npm ci && npm run build` (`tsc --noEmit && vite build`).
  - Tauri desktop check on `windows-latest`: frontend build + `cargo clippy --all-targets -- -D warnings` in `app/src-tauri`.
- **Releases (`.github/workflows/release.yml`):** Triggered by pushing tag `v*.*.*` (or manual `workflow_dispatch`): builds headless `yttrium.exe` (`yttrium-cli-windows-x64.zip`), Tauri NSIS (`.exe`) and MSI (`.msi`) installers, and publishes them to GitHub Releases.
