# Changelog

All notable changes to **Yttrium** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.1] — PolyStrata v0.2.20-poly.19 Runtime Update

Maintenance update syncing Yttrium to upstream PolyStrata `v0.2.20-poly.19` (`strata-poly 0.1.66`), adding NemoChonk 95B (`nemochonk`) support and an in-app GitHub release update option.

### Changed
- **PolyStrata `v0.2.20-poly.19` Runtime (`yttrium-supervisor`, `scripts/setup-polystrata.ps1`):** Bumped the pinned PolyStrata runtime from `v0.2.20-poly.17` to `v0.2.20-poly.19` (`strata-poly-windows-x64-48f533fef5ea3daa.zip`, `commit 9a01822424c06dafb7811f2abb2f0eb14f4b8b4b`) and updated Python dependency markers to `.yttrium-deps-v0220-poly19`.

### Added
- **In-App GitHub Release Updater (`yttrium-deck`, `app/`):** Added **Update** check in the top bar that queries `Matie11/yttrium` `releases/latest`, downloads the Windows installer exclusively from GitHub Releases, verifies its SHA-256 against `SHA256SUMS.txt` (failing closed if missing or mismatched), cleanly stops any active worker, and launches the installer.
- **Version-Aware Runtime Upgrade Detection (`yttrium-supervisor`, `app/`):** Added `.yttrium-polystrata-version` markers and `installed_version` / `update_available` fields to `RuntimeStatus` so existing `poly.17` installations show a 1-click **Update PolyStrata Runtime** banner without blocking already-working launches.
- **NemoChonk 95B (`nemochonk`) Support:**
  - `yttrium-gguf`: Added `nemochonk` to `POLYSTRATA_SUPPORTED_ARCHES` and `supports_q8_kv`, plus integer-array metadata decoding (`attention.head_count_kv` arrays) and `kv_layer_count` tracking in both local and remote 4 MiB header parsers.
  - `yttrium-planner`: Accurately estimates hybrid MQA attention + DSA FP16 indexer KV cache VRAM using `kv_layer_count` and guards `--kv-resident` to supported architectures (`qwen35moe`, `clover_moe`, `qwen4exp`).
  - `yttrium-hub` & `HubView`: Added `NemoChonk-Nano-95B` browse seed and Hub filter chip, `MXFP4` / `MXFP4_MOE` quant badges, and proper display of subfolder-only quantization repositories.

## [0.2.0] — Initial Public Release

### Added
- **Zero-Admin PolyStrata Runtime Bootstrap (`yttrium-supervisor`, `yttrium setup`):** Downloads pinned PolyStrata `v0.2.20-poly.17` (`strata-poly 0.1.66`), NVIDIA CUDA 13 runtime wheels (`cublas`, `cudart`) from PyPI, and isolated portable Python 3.12 into `%LOCALAPPDATA%\Yttrium` with explicit third-party license/EULA notices.
- **Hardware-Adaptive Exact Planner (`yttrium-planner`):** Probes GPU/VRAM/PCIe/CPU/RAM and resolves exact KV cache settings (`--kv q8_0 --kv-block-cache` on `qwen4exp` >22.5K context on ≤12 GB VRAM, `int8` on `gemma4`, `fp8` on `inkling2` SM80+, `q8_0` where supported, `fp16` elsewhere), `--vram-pool`, 100% native GGUF weights, 100% exact MoE routing, lossless embedded MTP drafting (`--draft-head-q4` + `--leviathan` + `F32` rollback snapshots), and `--ram-experts-mib -1`.
- **PolyStrata-Filtered Model Hub (`yttrium-hub`, `yttrium-gguf`):** Hugging Face search filtered to supported MoE architectures, pre-download 4 MiB HTTP `Range` GGUF v3 header verification, and resumable `.part` downloads with SHA-256 verification.
- **Dual OpenAI & Anthropic Local Gateway (`yttrium-gateway`):** Loopback listeners on `:8787` (`/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/responses`) and `:8788` (`/v1/models`, `/v1/messages`, `/v1/messages/count_tokens`) with CORS, `/no-v1` and `/v1/v1` aliases, Windows DPAPI keystore, constant-time auth, toggleable localhost auth enforcement, and Origin `403` protection on `:7860`.
- **Live Per-Endpoint Model ID Override:** Independently or jointly override the advertised model ID on `:8787` and `:8788` directly from **API Gateway** (persisted in DPAPI keystore, applied live without worker restart). Rewrites `/v1/models`, `/v1/models/{id}`, non-streaming JSON, and chunk-boundary-safe SSE streams while keeping PolyStrata's internal model alias intact.
- **Tauri v2 Desktop UI (`app/`):** 5 Hz Telemetry Deck, Model Hub, Engine Tuning inspector, verified `poly-rtx8gb` Benchmarks view, and API Gateway panel.
- **Process Tree Supervision (`yttrium-supervisor`):** Automatic GGUF tokenizer extraction, ephemeral run-config synthesis, Windows Job Object containment (`KILL_ON_JOB_CLOSE`), mid-load cancellation, and post-load WDDM VRAM reserve verification.
- **Native Rust A/B Benchmarker (`yttrium-bench`) & Headless CLI (`yttrium-cli`):** `probe`, `inspect`, `plan`, `serve`, `setup`, `download`, and `bench` (`poly-rtx8gb`, `quick`) with JSON/Markdown export.
- **Example Profiles & Release Hardening:** Added [`profiles/examples/rtx-8gb-optimum.toml`](profiles/examples/rtx-8gb-optimum.toml) and [`profiles/examples/rtx-8gb-96k-agent.toml`](profiles/examples/rtx-8gb-96k-agent.toml), `SECURITY.md`, `THIRD_PARTY_NOTICES.md`, `CODE_OF_CONDUCT.md`, GitHub Issue/PR templates, `.gitattributes`, and automated CI + Windows installer releases with `SHA256SUMS.txt`.
