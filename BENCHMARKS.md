# Yttrium (PolyStrata Edition) — RTX 3070 8 GB Benchmarks

All deterministic matrix results below were measured directly on the reference RTX 3070 8 GB system via native `yttrium.exe bench --matrix poly-rtx8gb --ctx 96000` with **zero projected or estimated figures**.

- **GPU:** NVIDIA GeForce RTX 3070 8 GB (`sm_86`, PCIe Gen 4 x16, Driver `621.47`)
- **CPU:** 13th Gen Intel Core i5-13400F (`6P/4E`, 16 logical, AVX2=true, AVX-512=false)
- **RAM:** 32 GiB (`32581 MiB`, `63.8 GB/s` measured sequential read bandwidth)
- **Model:** 35B-A3B `qwen4exp` MoE GGUF (`UD-Q3_K_XL`, 2 shards, `28.76 GiB`)
- **Engine:** PolyStrata `v0.2.20-poly.17` (`strata-poly 0.1.66`, CUDA 13.0)
- **Settings:** `96K` context (`96000`), `temperature=0`, `seed=42`, thinking disabled, warmup + 3 deterministic tasks × 128 max tokens, 100% native GGUF weights, 100% exact MoE routing, lossless embedded MTP drafting (`--draft-head-q4` + `--leviathan`, `F32` rollback snapshots), `--ram-experts-mib -1`

---

## Section 1 — Verified Quality-First Exact Matrix (`poly-rtx8gb`, `96K` Context)

| Variant | KV Mode | Routing | VRAM Experts | Hit Rate | Min Free VRAM (MiB) | RAM Commit Peak (MiB) | Prefill med | Decode agg | Decode med | MTP Accept % | Status |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`vram_q8_native`** | `q8_0` | exact | 1925/10496 | 55.0% | 268 | 39250 | **141.3** | **62.10** | **61.77** | 80.9% | ok |
| **`kvblock_fp16_native`** | `kv-block-cache/fp16` | exact | 1814/10496 | 51.5% | **283** | 27594 | 119.8 | **58.26** | 58.92 | **81.7%** | ok |
| **`kvblock_q8_native`** *(default `Auto`)* | `kv-block-cache/q8_0` | exact | 1817/10496 | 52.9% | 206 | **26611** | 131.3 | **56.55** | 57.48 | 76.9% | ok |

Reproduce on your own hardware:

```powershell
yttrium.exe bench --model "<path-to-gguf>" --matrix poly-rtx8gb --ctx 96000 --out-json bench.json --out-md bench.md
```

---

## Section 2 — Live Agentic Workload Telemetry (`96K` Max Context, `30K–34K` Filled)

> **Note:** The readings below are **live Telemetry Deck observations** recorded during real multi-turn agentic coding sessions on the exact same RTX 3070 8 GB + PCIe 4.0 x16 host — **not** deterministic `yttrium bench` runs (`temperature=0`, fixed seed).

| Workload / Metric | Observed Live Reading |
|---|---:|
| **Short-prompt prefill** | ~8,000 tok/s |
| **Long system prompt prefill (`30K` context)** | 1,500–1,800 tok/s |
| **Decode median (`34K / 96K` filled context)** | ~64 tok/s |
| **Decode 3-second average (`34K / 96K` filled context)** | ~75 tok/s |

---

## Section 3 — Key Quality-First Engineering Conclusions

1. **100% Exact MoE Routing & Full-History Attention (`--kv-block-cache`):**
   - Expert pruning, expert deferral, 4-bit KV caches, and approximate sparse KV offload are permanently excluded from Yttrium to preserve reasoning, coding, and tool-calling fidelity.
   - Default `Auto` selects `--kv q8_0 --kv-block-cache` (`kvblock_q8_native`) on `qwen4exp` (≤12 GB VRAM, >22.5K context), holding RAM commit peak at **26,611 MiB** (~12.3 GiB lower than in-VRAM `vram_q8_native`) while sustaining **56.55 tok/s** deterministic decode and **~64 tok/s** median live decode at `34K/96K` filled context.
2. **Uncompressed FP16 Exact KV Block Cache (`kvblock_fp16_native`):**
   - Delivers **58.26 tok/s** aggregate decode with **81.7%** lossless MTP acceptance and **283 MiB** minimum free VRAM at `27,594 MiB` peak commit.
3. **100% Native GGUF Weights & Byte-Identical `F32` Speculative Rollback Snapshots:**
   - Runtime dense weight requantization (`--dense-requant`) and lossy 16-bit rollback snapshots (`--snap-dtype bf16`) are excluded so weights and recurrent state stay faithful to the user's chosen GGUF.
4. **`--ram-experts-mib -1` eliminates SSD cold-expert throttling on 32 GiB RAM:**
   - Keeps cold experts resident in OS page cache at full host RAM read bandwidth (`63.8 GB/s` on DDR5) with zero quality loss.
5. **Ready-to-use 8 GB profiles:** [`profiles/examples/rtx-8gb-optimum.toml`](profiles/examples/rtx-8gb-optimum.toml) (`32K` general template) and [`profiles/examples/rtx-8gb-96k-agent.toml`](profiles/examples/rtx-8gb-96k-agent.toml) (`96K` agentic template).
