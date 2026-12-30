# PolyStrata Engine Runtime

Yttrium uses **PolyStrata** (`https://github.com/simplexai-labs/PolyStrata`) as its sole inference backend, targeting `strata-poly` for multi-architecture consumer MoE execution on NVIDIA CUDA (`sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_120`).

## Pinned Baseline

- **Upstream Repository:** `https://github.com/simplexai-labs/PolyStrata`
- **Pinned Release Tag:** `v0.2.20-poly.19` (`commit 9a01822424c06dafb7811f2abb2f0eb14f4b8b4b`)
- **Engine Version:** `strata-poly 0.1.66` (CUDA 13.0, MSVC 14.44)
- **Windows x64 Archive:** `strata-poly-windows-x64-48f533fef5ea3daa.zip`

## Local Runtime Layout (gitignored)

```text
engine/
  polystrata/            # PolyStrata checkout (terminal/serve/server.py, terminal/tools/strata_tokenizer.py, terminal/data/draft_vocab.bin)
  polystrata-bin/        # strata-poly.exe, strata-vision.exe, profiles/qwen4exp-40x256.prof, CUDA 13 DLLs (cublas64_13.dll, cublasLt64_13.dll, cudart64_13.dll)
  polystrata-cache/      # Auto-extracted GGUF tokenizers, ephemeral run-config JSON files, worker logs
```

## Supported `strata-poly` MoE Architectures

`qwen4exp`, `nemochonk`, `qwen35moe`, `qwen3next`, `clover_moe`, `inkling2`, `inkling2_loop`, `kolibri1`, `flint`, `lfm2moe`, `laguna`, `gemma4`, `glm5next` / `glm5-next`, `deepseek4`.

## Automatic Runtime Provisioning

Users do not need to populate `engine/` manually. Clicking **Install PolyStrata Runtime** in the Yttrium UI, running `yttrium setup`, or executing `scripts/setup-polystrata.ps1` downloads and installs the pinned PolyStrata source, `strata-poly` CUDA 13 binaries, NVIDIA CUDA 13 runtime DLLs, and an isolated portable Python 3.12 runtime into `%LOCALAPPDATA%\Yttrium` (override with `YTTRIUM_HOME`).
