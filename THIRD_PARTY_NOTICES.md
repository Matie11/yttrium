# Third-Party Notices & Legal Attributions

Yttrium's own source code in this repository is licensed under the MIT License (see [`LICENSE`](LICENSE)). This document lists third-party components downloaded on demand at runtime setup, notable compile-time dependencies, model licensing terms, and trademark notices.

---

## 1. Runtime Components Downloaded on Demand (Not Bundled in This Repository)

Yttrium does **not** commit or bundle inference binaries, NVIDIA CUDA DLLs, Python runtimes, or model weights in this Git repository or in its installers. When the user initiates runtime setup (`Install PolyStrata Runtime`, `yttrium setup`, or `scripts/setup-polystrata.ps1`), the following third-party components are downloaded directly from their upstream distributions:

1. **PolyStrata (`simplexai-labs/PolyStrata`)**
   - Upstream: <https://github.com/simplexai-labs/PolyStrata>
   - Primary License: **MIT License**
   - Upstream sub-component notices (as documented by PolyStrata):
     - `engine/third_party/ggml` (*llama.cpp / ggml*): MIT License
     - Web app font assets: SIL Open Font License 1.1
     - `terminal/data/experimental-speed-projection`: Qwen Community License 1.0
2. **Python Build Standalone (CPython 3.12)**
   - Upstream: <https://github.com/astral-sh/python-build-standalone>
   - License: **Python Software Foundation License Version 2 (PSF-2.0)** (plus third-party C library licenses bundled in upstream CPython distributions such as OpenSSL and zlib).
3. **NVIDIA CUDA 13 Runtime Wheels (`nvidia-cublas`, `nvidia-cuda-runtime`)**
   - Upstream: Official PyPI packages (`files.pythonhosted.org`) published by NVIDIA Corporation.
   - License: **NVIDIA CUDA Toolkit End User License Agreement (`LicenseRef-NVIDIA-Proprietary`)** — <https://docs.nvidia.com/cuda/eula/index.html>.
   - These NVIDIA binaries are **not** covered by Yttrium's MIT License and are **not** redistributed inside Yttrium's source repository or binary installers. Users download them directly from NVIDIA's PyPI wheels when opting into runtime setup.

---

## 2. Notable Compile-Time Dependencies

All Rust (`Cargo.lock`, `app/src-tauri/Cargo.lock`) and JavaScript (`app/package-lock.json`) dependencies use permissive licenses (`MIT`, `Apache-2.0`, `BSD-3-Clause`, `ISC`, `Zlib`, `Unicode-3.0`, `0BSD`, `Unlicense`, `CC0-1.0`), with the following weak file-level copyleft (`MPL-2.0`) Rust crates pulled in transitively by Tauri:

- `cssparser` — MPL-2.0 (<https://crates.io/crates/cssparser>)
- `cssparser-macros` — MPL-2.0 (<https://crates.io/crates/cssparser-macros>)
- `dtoa-short` — MPL-2.0 (<https://crates.io/crates/dtoa-short>)
- `option-ext` — MPL-2.0 (<https://crates.io/crates/option-ext>)
- `selectors` — MPL-2.0 (<https://crates.io/crates/selectors>)

All five crates are used unmodified from crates.io; their full source code and exact pinned versions are recorded in `app/src-tauri/Cargo.lock`.

---

## 3. Model Weights (GGUF Files)

Yttrium does not bundle, mirror, or redistribute any AI model weights. Models downloaded through the Model Hub or loaded locally remain governed by their respective upstream model licenses (for example, Apache-2.0, Qwen License, Gemma Terms of Use, etc.). Users are solely responsible for reviewing and complying with the license terms of any model they download or run.

---

## 4. Trademarks & Independence Disclaimer

NVIDIA®, GeForce®, RTX™, CUDA®, OpenAI®, ChatGPT®, Codex®, Anthropic®, Claude®, Microsoft®, Windows®, GitHub®, and Hugging Face® are trademarks or registered trademarks of their respective owners. **Yttrium is an independent open-source project and is not affiliated with, sponsored by, or endorsed by NVIDIA, OpenAI, Anthropic, Microsoft, Hugging Face, or simplexai-labs.**
