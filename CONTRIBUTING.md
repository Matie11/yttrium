# Contributing to Yttrium

Thank you for helping optimize local Mixture-of-Experts (MoE) inference on consumer NVIDIA GPUs (`sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_120`). All code, comments, commit messages, documentation, tests, and example profiles in this repository are maintained in **English**.

## Prerequisites

- **Rust** 1.85+ (edition 2024, `stable-x86_64-pc-windows-msvc` on Windows)
- **Node.js** 22+ (for the Tauri v2 React/TypeScript Telemetry Deck under `app/`)
- **Visual Studio 2022 Build Tools** with `VC.Tools.x86.x64` (Windows)
- **Target GPU**: NVIDIA Turing (`sm_75`), Ampere (`sm_80`/`sm_86`), Ada Lovelace (`sm_89`), or Blackwell (`sm_120`) with a CUDA 13.0+ compatible driver

## Building and Testing the Rust Workspace

```powershell
# Format, lint, and run all unit tests
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Build the release CLI
cargo build --release -p yttrium-cli
```

## Building the Tauri Desktop App & Windows Installer

```powershell
cd app
npm ci
npm run build

# Lint the Tauri Rust crate
cd src-tauri
cargo clippy --all-targets -- -D warnings

# Build NSIS/MSI installers
cd ..
npx @tauri-apps/cli@2 build --bundles nsis,msi
```

## Provisioning the PolyStrata Runtime for Local Development

The PolyStrata runtime binaries and portable Python 3.12 environment are **not** committed to Git. Provision them automatically into `%LOCALAPPDATA%\Yttrium` (or into the workspace root for local dev):

```powershell
# Install into %LOCALAPPDATA%\Yttrium (default for end users)
.\target\release\yttrium.exe setup

# Or via standalone PowerShell script
.\scripts\setup-polystrata.ps1
```

## Submitting a Community Hardware Profile

Community benchmark profiles for RTX 20xx, 30xx, 40xx, and 50xx cards are welcome under `profiles/examples/`:

1. Run the native Rust PolyStrata benchmark suite against any PolyStrata-compatible MoE GGUF:
   ```powershell
   .\target\release\yttrium.exe bench `
     --model <path-to-gguf> `
     --matrix poly-rtx8gb `
     --ctx 96000 `
     --out-json bench.json `
     --out-md bench.md
   ```
2. Keep submitted `.toml` profiles model-agnostic (`gguf_path = ""`) — never commit personal paths, weights, logs, or API keys.
3. Include in your PR description:
   - Exact output of `yttrium probe --bench`
   - PolyStrata release tag and NVIDIA driver version
   - Generated Markdown table and any observed WDDM VRAM or RAM commit-charge behavior

## Ground Rules

- Never commit model weights (`.gguf`, `.strata`), local folders (`local/`), runtime binaries (`engine/polystrata*/`), build outputs (`target/`, `app/dist/`), or keystores (`yttrium-endpoints.json`).
- Keep benchmark claims strictly measured — no estimated or projected throughput numbers.
- Respect Yttrium's quality-first policy: 100% exact MoE routing and exact full-history KV cache (do not add expert skipping/deferral or approximate sparse KV options).
