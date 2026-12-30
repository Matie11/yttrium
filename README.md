# Yttrium

[![CI](https://github.com/Matie11/yttrium/actions/workflows/ci.yml/badge.svg)](https://github.com/Matie11/yttrium/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Matie11/yttrium)](https://github.com/Matie11/yttrium/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust 1.85+](https://img.shields.io/badge/rust-1.85%2B-orange.svg)](https://www.rust-lang.org/)

Yttrium is a native Rust control plane, local API gateway, and Tauri v2 desktop frontend for running sparse Mixture-of-Experts (MoE) GGUF models via [PolyStrata](https://github.com/simplexai-labs/PolyStrata) (`strata-poly`) on 8–12 GB NVIDIA GPUs without dropping routed experts or switching to approximate sparse attention.

No model weights, inference binaries, or NVIDIA DLLs are bundled in this repository. Runtime binaries and models are downloaded on demand into `%LOCALAPPDATA%\Yttrium` (overridable via `YTTRIUM_HOME`).

---

## Why Yttrium

Running 35B+ MoE models on 8 GB VRAM GPUs usually forces either heavy quality tradeoffs (expert skipping, 4-bit KV caches, approximate sparse attention) or slow SSD-thrashing decode. Yttrium automates hardware-aware configuration, process supervision, telemetry, and local API exposure around PolyStrata's exact-routing engine:

- **Hardware-aware execution planner (`yttrium-planner`)**: Probes NVML VRAM, PCIe link generation, CPU P-core topology, and host RAM read bandwidth, then picks exact KV cache settings (`--kv q8_0 --kv-block-cache` on `qwen4exp` >22.5K context on ≤12 GB VRAM, `int8` on `gemma4`, `fp8` on `inkling2` SM80+, `q8_0` where supported, `fp16` elsewhere), `--vram-pool`, `--ram-experts-mib -1` on 32 GiB RAM hosts, native GGUF weights, and lossless embedded MTP drafting (`--draft-head-q4` + `--leviathan` + `F32` rollback snapshots).
- **Dual local API gateway (`yttrium-gateway`)**: Exposes OpenAI-compatible (`/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/responses` on `127.0.0.1:8787`) and Anthropic-compatible (`/v1/models`, `/v1/messages`, `/v1/messages/count_tokens` on `127.0.0.1:8788`) endpoints with Windows DPAPI-encrypted keys, constant-time token verification, toggleable localhost auth enforcement, CORS, and `Origin` `403` filtering on the `:7860` control API.
- **Live per-endpoint model ID override**: Independently or jointly override the advertised model ID on `:8787` and `:8788` without restarting the worker. Rewrites `/v1/models`, `/v1/models/{id}`, non-streaming JSON responses, and chunk-boundary-safe SSE streams while continuing to forward the real loaded model alias to PolyStrata internally.
- **Pre-download GGUF v3 verification (`yttrium-gguf`, `yttrium-hub`)**: Inspects remote GGUF headers via a bounded 4 MiB HTTP `Range` request before writing model files, rejects unsupported or dense architectures upfront, and supports resumable `.part` downloads with SHA-256 checks.
- **Process containment (`yttrium-supervisor`)**: Binds the worker process tree (`serve/server.py`, `strata-poly.exe`, `strata-vision.exe`) to a Windows Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) with mid-load cancellation and immediate VRAM release on Stop or exit.
- **5 Hz telemetry & A/B benchmarker (`yttrium-telemetry`, `yttrium-bench`)**: Streams VRAM/RAM breakdown, decode/prefill throughput, ITL percentiles, MTP acceptance, and NVML GPU/PCIe metrics over SSE (`:7860/api/v1/telemetry/stream`), and runs reproducible multi-variant CLI benchmarks (`yttrium bench`).

---

## Supported PolyStrata MoE Architectures

| Architecture Key | Model Families |
|---|---|
| `qwen4exp` | Qwen4 MoE (e.g. 35B-A3B, 122B-A10B) |
| `nemochonk` | Mistral 5 Nano / NemoChonk-Nano-95B-A7B MoE |
| `qwen35moe` | Qwen3.6 / Qwen3.5 MoE, Ornith, Tiel Coder, Occamy, Groot 19B-A3B, MiniCPM-V 4.7 |
| `qwen3next` | Qwen3-Next MoE (e.g. 80B-A3B) |
| `gemma4` | Gemma 4 MoE (`26B-A4B`) |
| `lfm2moe` | LiquidAI LFM2.5 MoE (`24B-A2B`) |
| `clover_moe` | Clover 35B-A3B MoE |
| `inkling2`, `inkling2_loop` | Inkling 2 Mini MoE |
| `flint` | Flint 40B-A2.5B MoE |
| `kolibri1` | Kolibri 1 MoE |
| `laguna` | Laguna S 2.1 MoE |
| `glm5next` / `glm5-next` | GLM-5.3 Flash MoE |
| `deepseek4` | DeepSeek V4 Flash MoE |

**Requirements:** Windows 10/11 x64, NVIDIA GPU with Compute Capability `sm_75+` (`sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_120`) and a recent NVIDIA driver supporting CUDA 13.0+.

---

## Installation

### Windows Installer

1. Download `Yttrium_<version>_x64-setup.exe` (or `.msi`) and `SHA256SUMS.txt` from [GitHub Releases](https://github.com/Matie11/yttrium/releases).
2. Verify the installer checksum before running (recommended, since open-source release binaries are unsigned and trigger Windows SmartScreen):
   ```powershell
   Get-FileHash .\Yttrium_<version>_x64-setup.exe -Algorithm SHA256
   ```
3. Run the per-user installer (no administrator rights required) and launch **Yttrium**. Later updates can be checked and applied from the **Check for Updates** button in the top bar (verified automatically against `SHA256SUMS.txt`).
4. Click **Install PolyStrata Runtime** once inside the app to download pinned PolyStrata `v0.2.20-poly.19`, portable Python 3.12 (PSF-2.0), and official NVIDIA CUDA 13 runtime wheels from PyPI (governed by the NVIDIA CUDA Toolkit EULA).
5. Download or browse to any PolyStrata-compatible `.gguf` model in **Model Hub** / **Engine Tuning** and launch.

### Headless CLI (`yttrium.exe`)

```powershell
# 1. Install pinned PolyStrata runtime, CUDA 13 DLLs, and isolated Python 3.12
yttrium.exe setup

# 2. Probe GPU, PCIe link, CPU P-cores, and RAM bandwidth
yttrium.exe probe --bench

# 3. Inspect GGUF architecture and compute an execution plan
yttrium.exe inspect "<path-to-model.gguf>"
yttrium.exe plan --model "<path-to-model.gguf>" --ctx 98304

# 4. Serve OpenAI (:8787), Anthropic (:8788), and Control/Telemetry SSE (:7860)
yttrium.exe serve --model "<path-to-model.gguf>" --ctx 98304 --print-keys
```

### Build from Source

Requires Rust 1.85+ (edition 2024), Node.js 22+, and MSVC v143 + Windows 11 SDK.

```powershell
cargo test --workspace
cargo build --release -p yttrium-cli

cd app
npm ci
npm run build
npx @tauri-apps/cli@2 build --bundles nsis
```

---

## Connecting External Clients

| Protocol | Base URL | Supported Routes |
|---|---|---|
| OpenAI-compatible (OpenCode, Codex CLI, Cursor, Cline) | `http://127.0.0.1:8787/v1` | `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/responses` |
| Anthropic-compatible (Claude Desktop, Claude Code) | `http://127.0.0.1:8788` | `/v1/models`, `/v1/messages`, `/v1/messages/count_tokens` |

- **Auth mode:** Defaults to open localhost (`127.0.0.1` only). Toggle **Require API Key on 127.0.0.1** in **API Gateway** to enforce per-protocol DPAPI-stored keys.
- **Model ID override:** Set a custom identifier (for example `claude-sonnet-4-5` or `local-coder`) per endpoint or apply it to both. The override takes effect immediately on `/v1/models`, non-streaming JSON, and SSE streams while the underlying worker stays on its loaded model alias.

---

## Benchmarks (RTX 3070 8 GB)

### Deterministic `yttrium bench --matrix poly-rtx8gb --ctx 96000`

Measured on NVIDIA GeForce RTX 3070 8 GB (`sm_86`, PCIe Gen 4 x16, Driver `621.47`), Intel Core i5-13400F (`6P/4E`), 32 GiB RAM (`63.8 GB/s` sequential read), 35B-A3B `qwen4exp` MoE GGUF (`UD-Q3_K_XL`, `28.76 GiB`, `96K` context, `temperature=0`, `seed=42`, `max_tokens=128`, thinking disabled, 100% native weights, 100% exact MoE routing, lossless MTP drafting):

| Variant | KV Mode | VRAM Experts | Hit Rate | Commit Peak | Prefill med | Decode agg | MTP Accept |
|---|---|---:|---:|---:|---:|---:|---:|
| `vram_q8_native` | `q8_0` | 1,925 / 10,496 | 55.0% | 39,250 MiB | 141.3 tok/s | **62.10 tok/s** | 80.9% |
| `kvblock_fp16_native` | `kv-block-cache/fp16` | 1,814 / 10,496 | 51.5% | 27,594 MiB | 119.8 tok/s | **58.26 tok/s** | 81.7% |
| `kvblock_q8_native` *(default `Auto`)* | `kv-block-cache/q8_0` | 1,817 / 10,496 | 52.9% | **26,611 MiB** | 131.3 tok/s | **56.55 tok/s** | 76.9% |

### Live 96K Agentic Session Observations

Observed live Telemetry Deck readings on the same RTX 3070 8 GB + PCIe 4.0 x16 host during multi-turn coding sessions (`96K` max context — live session telemetry, not deterministic `yttrium bench` runs):

- **Short-prompt prefill (small prompt / prefix-cache reuse):** up to ~8,000 tok/s
- **Full 30K system prompt prefill:** 1,500–1,800 tok/s
- **Sustained decode at 34K / 96K filled context:** ~64 tok/s median (~75 tok/s 3-second rolling average)

Full details and methodology: [`BENCHMARKS.md`](BENCHMARKS.md). Example profiles: [`profiles/examples/rtx-8gb-optimum.toml`](profiles/examples/rtx-8gb-optimum.toml), [`profiles/examples/rtx-8gb-96k-agent.toml`](profiles/examples/rtx-8gb-96k-agent.toml).

---

## Limitations & Non-Goals

- **Windows x64 + NVIDIA CUDA 13 only:** Linux, macOS, AMD ROCm, and Apple Silicon are not currently targeted by the runtime bootstrapper or WDDM/Job Object supervisor.
- **Single loaded model per worker:** The gateway routes requests to one active PolyStrata worker at a time; multi-model hot-swapping is outside current scope.
- **No quality-degrading shortcuts:** Expert skipping/deferral, runtime dense weight requantization, 4-bit KV caches, and approximate sparse KV eviction are intentionally excluded.
- **Unsigned Windows installers:** Release `.exe` / `.msi` packages are not Authenticode-signed and will show a Windows SmartScreen prompt. Always verify `SHA256SUMS.txt` or build from source.
- **Upstream architecture coupling:** Support for new MoE model families depends on upstream `strata-poly` releases.

---

## Workspace Layout

See [`ARCHITECTURE.md`](ARCHITECTURE.md) and [`engine/POLYSTRATA.md`](engine/POLYSTRATA.md) for diagrams and IPC contracts.

- `crates/yttrium-hw` — NVML GPU probe, PCIe link telemetry, CPU P-core topology, Win32 memory/commit snapshot, RAM bandwidth probe
- `crates/yttrium-gguf` — GGUF v3 shard parser, 13-architecture PolyStrata filter, bounded 4 MiB HTTP `Range` inspection
- `crates/yttrium-planner` — Hardware-adaptive PolyStrata execution planner
- `crates/yttrium-supervisor` — Runtime discovery, zero-admin PolyStrata installer, GGUF tokenizer extraction, Windows Job Object guard
- `crates/yttrium-telemetry` — PolyStrata `/metrics` parser, 5 Hz ring buffer, SSE telemetry hub
- `crates/yttrium-gateway` — Loopback OpenAI (`:8787`), Anthropic (`:8788`), and Control (`:7860`) servers, DPAPI keystore, live model ID override rewriter
- `crates/yttrium-hub` — TOML profile store, Hugging Face search, pre-download fit checks, resumable SHA-256 downloads
- `crates/yttrium-bench` — Deterministic A/B benchmark runner (`poly-rtx8gb`, `quick`)
- `crates/yttrium-cli` — Headless `yttrium` binary
- `app/` — Tauri v2 desktop frontend (`yttrium-deck.exe`)

---

## Documentation, Security & Legal

- **Architecture:** [`ARCHITECTURE.md`](ARCHITECTURE.md)
- **Benchmarks:** [`BENCHMARKS.md`](BENCHMARKS.md)
- **Changelog:** [`CHANGELOG.md`](CHANGELOG.md)
- **Contributing:** [`CONTRIBUTING.md`](CONTRIBUTING.md)
- **Code of Conduct:** [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md)
- **Security Policy:** [`SECURITY.md`](SECURITY.md)
- **License:** MIT — see [`LICENSE`](LICENSE)
- **Third-Party Notices & Trademarks:** [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)

Yttrium is an independent open-source project and is not affiliated with or endorsed by NVIDIA, OpenAI, Anthropic, Microsoft, Hugging Face, or simplexai-labs.
