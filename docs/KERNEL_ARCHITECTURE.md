# Kernel & Execution Graph Architecture (`228` SM70 Kernels)

`voltasm` executes **Qwen3.8-27B** (`64` transformer layers: `48` Gated DeltaNet linear-attention
layers + `16` full gated attention layers, `D = 5120`, `F = 17408`, `V = 248,320`, plus the
`27`-block Vision Transformer) across **Single (`--single-card`, `TP=1`) or Dual NVIDIA Tesla V100 (`TP=2`)** using
**`228` hand-assembled Volta `SM70` kernels** (`121,104` instruction slots = `1,937,664` bytes of
kernel `.rodata` across `47` kernel modules, `61.6%` of `3.00 MiB` `PROG_ARENA_BYTES` with
`1,208,064 B` [`1.152 MiB`] headroom) orchestrated by a pure x86-64 NASM `QMDv02_02` graph
runtime (`engine/qwen38/qwen38_engine.asm`).

---

## 1. High-Level Runtime Topology

```text
  x86-64 NASM Host (./voltasm — zero libc, zero libcuda.so)
   ├── Native Model & Tokenizer Loaders
   │     ├── safetensors_vfp6.asm + hf_tokenizer.inc: V100-FP6-Diamond multi-shard loader + RD32 tiler
   │     ├── df2_safetensors.inc: co-quantized V100-FP6 / FP8-E4M3 DFlash2 drafters
   │     ├── gguf_qwen38.asm + gguf_dflash2.asm: GGUF unified & --decode-compact RD32 loaders
   │     └── vision_runtime.inc: dual-source ViT loader (Diamond visual.* / mmproj-F16.gguf) in DDR4
   ├── Serving, Hybrid Prefix Cache, Sampling & Scale Runtime
   │     ├── http_openai.inc + serve_runtime.inc: pure-NASM OpenAI HTTP/1.1 + SSE server + async wire-TTFT
   │     ├── sampler_x86.inc + fast_divmod_x86.inc: temperature/top_p/top_k/presence_penalty + lossless DF2 rejection
   │     ├── prefix_cache_x86.inc + urc_df2_ring.inc + serve_async_ttft.inc + serve_scale_runtime.inc: Hybrid URC + DF2 ring + COPY4 async split
   │     ├── parallel_batch_runtime.inc: B=2..16 continuous batching, Sarathi, TETRIS & ReplaySSM
   │     ├── loop_engine.inc + engine/runtime/loop_runtime.inc: Project Diamond-Loop T=1..4 cooperative adapters & TreeWY
   │     └── hgca_avx2.inc: zero-libc SYS_clone+futex AVX2 HGCA-Exact host-RAM attention
   ├── Direct NVRM/UVM 580.x + NVLink 2.0 Driver (nvrm.asm, nvrm_consts.inc)
   │     ├── GPU 0 & GPU 1 VOLTA_COMPUTE_A (0xC3C0) QMDv02_02 DEPENDENT_QMD chains
   │     └── Dedicated 5-PCE Async Copy Engine COPY4 / NVC3B5 (async_ce_nvrm.inc)
   └── 228 Hand-Assembled SM70 SASS Kernels (engine/kernels/kernels_all_q38.asm, 47 modules)
```

---

## 2. `V100-FP6-Diamond` Fused Prefill & Decode Architecture (`18` Kernels)

Implemented in `engine/kernels/kernels_diamond_vfp6_sm70.asm` (`9` kernels),
`engine/kernels/kernels_diamond_fast_sm70.asm` (`9` kernels), and `engine/qwen38/safetensors_vfp6.asm`:

### 2.1 Distance-8 `{s, m0}` Zero-Gap `FP6-E2M3` & `INT8 g=64` Bitplane Tiles
- **`QT_VFP6_RD32` (`6,400 B/tile`, `288` projections):** Packs `FP6-E2M3` (`1s + 2e + 3m`, bias `1`)
  into `lo4` + `hi2` (`0x80808080` mask, `15 - 7 = 8` zero-gap layout) + pre-multiplied FP16 scales
  `S_eff = S * 2^14`. Unpacks in `18.5` instructions using **non-FTZ `HMUL2`** so all `14` `e=0`
  IEEE-754 FP16 subnormals reconstruct bit-identically (`0.0` error).
- **`QT_I8G64_RD32` (`8,448 B/tile`, `66` sensitive projections: `gdn_out`, `att_o`, `embed_tokens`,
  `lm_head`):** Unpacks in `12` instructions (`PRMT` + `HADD2` + `HMUL2`) with `g=64` symmetric FP16
  scales and nested `32K ⊂ 64K` `FR-Spec` row permutation on `lm_head`.

### 2.2 Zero-Scratch Fused Prefill (`pp512` = `3,566.18 tok/s`, `92.4%` `cuBLAS 12.9.2` FP16 Ceiling)
- `k_gemm_vfp6_rd32_h884_sm70`: `256×128` 8-warp double-buffered `HMMA.884.F16.F16` Stream-K GEMM
  unpacking `QT_VFP6_RD32` directly in registers inside the `HMMA` mainloop (`0 us` across all 8 DQ
  stages), supporting 1/2/3-way CTA fusion (`gdn_qkv+gate`, `att_qkv`).
- `k_gemm_vfp6_rd32_swiglu_h884_sm70`: `64/64` (`100%`) fused Dual-GEMM + FP32 SwiGLU → FP16
  eliminating `512×17408` intermediate HBM2 round-trips.
- `k_gemm_i8g64_rd32_h884_sm70`: Direct fused `INT8 g=64` `256×128` `HMMA.884` prefill for all
  `64×` `gdn_out` and `att_o` projections.

### 2.3 HBM2-Saturated Double-Buffered Decode & Verify (`B=1..8`)
- `k_gemv_bn8_ffn_swiglu_vfp6_sm70`: `64/64` (`100%`) fused FFN `gate+up+SwiGLU -> FP16` for both
  the `27B` target and the `5`-layer co-quantized `V100-FP6` `DFlash2` drafter.
- `k_gemv_bn8_vfp6_bm32_multi_sm70` & `k_gemv_bn8_hmma_vfp6_db_sm70`: 2-/3-way fused multi-projection
  decode and true double-buffered `X+W` 8-warp `V100-FP6` GEMVs.
- `k_gemv_bn8_i8g64_16w_v2_sm70` (PR `#79`, replacing `k_gemv_bn8_i8g64_16w_sm70` with 2-pair deep ping-pong `W` prefetch & zero-stall epilogue) & `k_lmhead_b8_hmma_i8g64_8w_sm70`: 16-warp `BM=32` `K_STEP=512`
  `INT8 g=64` decode for `gdn_out`/`att_o` and persistent zero-logits-HBM2 `248K`-vocab `lm_head`.

---

## 3. 4-Pillar Pure-SASS Multimodal Vision Engine (`9` Kernels, `0.00 MiB` Explicit VRAM)

Implemented in `engine/kernels/kernels_vision_sm70.asm` (`9` kernels),
`engine/qwen38/vision_runtime.inc`, and `engine/qwen38/vision_engine.inc`:

1. **Zero Permanent VRAM Weights & Dual-Source Loading:** Loads all `333` lossless FP16/FP32
   `model.visual.*` tensors directly from `V100-FP6-Diamond` (on demand only when `--image` is
   passed) or standalone `mmproj-F16.gguf` (`334` tensors) into `898 MiB` NUMA Node-0 pinned host
   DDR4 (`NV01_MEMORY_SYSTEM`), achieving **`cos_sim = 0.9999997839`** between both sources.
2. **Async `COPY4` Double-Buffered Block Streaming:** Overlaps `NVC3B5` (`NONE + FLUSH + REL_1W`)
   PCIe Gen3 DMA (`33.3 MiB/block`) behind `27`-block ViT Tensor Core compute, reusing `G_WF16_VA`
   (`176 MiB`) and `G_ACT_VA` (`64 MiB`) — processing up to `8,192` patches (full `1080p` in
   `463.62 ms`) in a single pass, automatically downscaling `4K` (`3840×2160` → `452.35 ms`).
3. **FP32-Accumulated Pure-SASS ViT Pipeline (`9` Kernels):**
   - Pillow-exact antialiased bicubic resize + patchify (`k_vit_resize_patchify_sm70`)
   - `48×48` bilinear `pos_embed` interpolation (`k_vit_pos_interp_add_sm70`)
   - Fused LayerNorm + `HMMA.884.F32.F32` ViT GEMMs (`128×128` / `256×128`)
   - 2D axial RoPE (`k_vit_rope2d_qkv_sm70`) + variable-length FlashAttention-2 (`k_vit_fa2_d72_varlen_sm70`)
   - `GELU(tanh)` / exact `erf` `2×2` spatial `PatchMerger`
   - Zero-branch `lane % 3` 3D `mRoPE` (`k_mrope_3d_interleaved_sm70`) with zero overhead on text-only runs
4. **`SHA-256` DDR4 Embedding Cache:** Caches merged `[N_merged, 5120]` FP16 visual embeddings in
   host DDR4 keyed by `SHA256(SHA256(RGB24) || le32(w_in) || le32(h_in))` (`0.00 ms` warm cache hit,
   immune to identical-byte different-geometry collisions).

---

## 4. OpenAI HTTP/SSE Serving, Hybrid DDR4 Prefix Cache, Continuous Batching & `HGCA-Exact`

- **Pure-NASM OpenAI HTTP/1.1 + SSE Server (`engine/qwen38/http_openai.inc`, `engine/qwen38/serve_runtime.inc`):**
  Zero-libc TCP server (`15.93 KiB < 16 KiB` `.text`) exposing `/v1/chat/completions`,
  `/v1/completions`, `/v1/models`, and `/health` with streaming `<think>` (`delta.reasoning_content`),
  Hermes/Cursor/Cline `<tool_call>` (`delta.tool_calls` up to `16 KiB` + multi-turn assistant
  `tool_calls` and `role: "tool"` rendering), multimodal `image_url` (`data:` URI, local PPM, and
  agentic `crop_zoom` ROI), `usage.prompt_tokens_details.cached_tokens`, CORS, Slowloris `408`,
  and clean `SIGTERM`/`SIGINT` shutdown.
- **Hybrid Unified Radix Cache + Warm-URC `DFlash2` Ring + Async Wire-TTFT (`prefix_cache_x86.inc`, `urc_df2_ring.inc`, `serve_async_ttft.inc`, `serve_scale_runtime.inc`):**
  NUMA Node-0 (`SYS_mbind`) DDR4 pool (up to `121 GiB`, `MAP_HUGETLB` with graceful fallback,
  `vmovntdq` non-temporal stores, AVX2 prefix verification, 3-way `namespace_salt`, signed
  `i32 rope_delta`, `PFX_SLF_PROMPT_END` exempt from `Δ=2048` spacing, and 4-path
  `PFX_SLF_DMA_INFLIGHT` eviction protection) backed by layer-wise overlapped concurrent Dual-GPU
  `NVC3B5` async DMA (`22.6–51.5 ms` restore). Appends the `20 MiB/GPU` 5-layer `DFlash2` KV ring
  snapshot (`PFX_SLF_HAS_DF2_RING`, `0.00 MiB` extra GPU VRAM) so warm multi-turn cache hits stay
  on `DFlash2` (`244–393 tok/s`) instead of falling back to `75 tok/s` `B=1` decode. Emits Token 1
  on the TCP/SSE wire *before* checkpointing, streams completed 64-token KV blocks asynchronously on
  `COPY4` behind live decode, and defers `q38_df2_flush` + `q38_pfx_async_fence` past `[DONE]`
  (`0.015–0.06 ms` last-token-to-`[DONE]` tail).
- **Real Stochastic Sampling & Lossless Probabilistic `DFlash2` Rejection (`sampler_x86.inc`, `k_pr7_top20_merge_sm70`, `k_top20_batch_sm70`):**
  Supports `temperature`, `top_p`, `top_k`, `presence_penalty` (`[-2.0, +2.0]`, 256K bitset), and
  deterministic `seed` (`SplitMix64` -> `xorshift128+`) in both `--serve` and CLI. When
  `temperature == 0.0` and `presence_penalty == 0.0`, the bit-exact greedy fast path runs untouched.
  In single-stream mode GPU 0 merges both TP shards via `k_pr7_top20_merge_sm70` (`regs=56`,
  `5120+5120 -> K=20` with lowest-ID tie-break and NaN guard); in multi-slot sampled serving
  (`g_pbt_want_t20 != 0`, PR `#81`), `k_top20_batch_sm70` (`regs=48`, `5 CTAs/SM`, `+0 B` VRAM via
  `ACT_SK_OFF` reuse) runs a 2-stage parallel register-resident Top-20 (`grid=(80, B_tot)` →
  `grid=(1, B_tot)`, `34.2×` faster: `4,155 -> 121 µs`) before exact speculative rejection sampling
  (`accept = min(1, p_target/q_draft)` + normalized residual `(p-q)_+`) with tentative presence-bit rollback.
- **Continuous Batching (`B=2..16`), `BN=16/32` `TETRIS`, Sarathi & `ReplaySSM` (`kernels_batched_decode_sm70.asm`, `kernels_bn16_fused_sm70.asm`, `kernels_bn32_v2_sm70.asm`, `parallel_batch_runtime.inc`, `serve_scale_runtime.inc`):**
  Pairs `BN=16` fused `V100-FP6` / `INT8 g=64` kernels (including PR `#72` 3-way ATT `Q/K/V`, PR `#77` batched `K8V4` full-attention, and PR `#78` `regs<=64` FFN SwiGLU + GDN multi-slot v2) with PR `#81`'s double-buffered pipelined `BN=32` `V100-FP6` suite (`k_gemv_bn32_hmma_vfp6_v2_sm70`, fused `k_ffn_swiglu_bn32_hmma_vfp6_f16_sm70`, and 3-way `k_gemv_bn32_vfp6_bm32_multi_sm70`), reaching **`918.47 tok/s` `Q8` / `918.29 tok/s` `K8V4` at `B=16`**, **`890.57 tok/s` `Q8` / `873.84 tok/s` `K8V4` Sarathi (`B=24`)**, `17.95 ms` uneven `TETRIS` draft verification, and `0.48 ms` `ReplaySSM` rollback.
- **72-Thread AVX2 `HGCA-Exact` (`engine/qwen38/hgca_avx2.inc`) & `--tp-asym auto`:**
  Zero-libc `SYS_clone` + `futex` worker pool computing exact FP32 online-softmax attention + LSE
  shard merge over `Q8_0_64` host-RAM KV cache (`< 1e-4` vs FP64 exact reference, `30.81 GB/s` at
  36 physical cores), plus live batched `COPY4` HBM2 bandwidth ratio probing (`r >= 1.030` guard).

---

## 5. `256K` / `512K` `FP4-NoPE` Long-Context, Diamond-Loop, GGUF `RD32` Decode, 1-QMD Fused GDN & Lossless `DFlash2`

- **`256K` / `512K` Long-Context & SM70 Microarch Kernels (`kernels_diamond_vfp6_sm70.asm`, `kernels_spec_decode_ext_sm70.asm`, `kernels_v100_ext_sm70.asm`):**
  Default `Q8_0_64` RoPE/NoPE-isolated KV cache (`17.0 KiB/tok/GPU` -> `4.25 GiB/GPU` @ `256K`) +
  cooperative `IDP4A` FlashDecoding, opt-in `--kv-fp16q` (`k_pr7_flash_decode_fp16q_q8kv_sm70`,
  `HMMA.884` FP16-Q + `V`-byte register prefetch eliminating `IDP4A` Q-quantization error by `42.7×`),
  and opt-in `--kv-fp4-nope` (`k_pr7_kv_pack_fp4_nope_sm70` + `k_pr7_flash_decode_q8rope_fp4nope_sm70`
  + `k_flash_decode_q8_0_64_red_sm70`, asymmetric `Q8` RoPE + `FP4` NoPE cutting KV VRAM by `41.18%` to
  `640 B/tok/layer` to fit native `512K` (`524,288`) context on `2× V100-16GB`, with `B=1..8` fused
  K-RMSNorm/RoPE64, native `FP4-NoPE` Hybrid URC save/restore salted by active `kv_v_center` FNV-1a
  hash, and optional per-channel `V`-mean centering via `kv_v_center.safetensors` [`64 KiB` `F32 [16,4,256]`,
  `32 KiB/GPU` stored in `g_kv_v_center_va: resq 2` outside `g_dev`]: subtracts `mu` in KV pack and adds
  `+mu` once in `k_flash_decode_q8_0_64_red_sm70` strictly after `1/l` normalization and before
  `sigmoid(gate)` — zero inner-loop FLOPs, zero extra KV bytes, auto-loaded when present or controlled
  via `--kv-v-center` / `--no-kv-v-center`), paired with GPU FP64 modular RoPE (`--rope-fp64`),
  pinned host embeddings (`--embed-host`), `FMNMX` `[-65504, 65504]` residual tap saturation guard
  (`k_pr7_tap_f32_to_f16_clamped_sm70`, `regs=40`), `FR-Spec` Qwen3.8 special-token pinning
  (`frspec_special_pin.inc`, `248044..248076`), `FastDivmod` (`k_pr7_fast_divmod_u32_sm70`), and opt-in
  `diamond-vfp6-v2` `0x4800` scale-shifted codec (`tools/vfp6_v2_codec.py`, `k_pr7_i8g64_v2_unpack_test_sm70`).
  *Active fail-closed guards:* `diamond-vfp6-v1`, `diamond-vfp6-v2`, and `diamond-vfp6-v3` all run
  natively on live inference (auto-detected via metadata since PR `#48`), while
  `--loop-adapter --kv-fp4-nope` and `--loop-adapter --kv-k8v4` are rejected cleanly at launch (see
  `K11` in [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md)).
- **Project Diamond-Loop (`loop_engine.inc`, `engine/runtime/loop_runtime.inc`, `kernels_loop_adapter_sm70.asm` [`11` kernels]):**
  80-SM/GPU (`160` SMs dual-GPU) persistent cooperative FP16 `v3.1`/`v4.1` loop adapters (`T=1..4`
  core passes, `.dloop` v3 / raw `.safetensors` / directory loading, dynamic per-request `--serve`
  `loop_t` graph rebuild, non-mutating `TreeWY` speculative GDN verification `K10`, `BallotCompact`
  `K11`, token-ID `<think>`-only `LoopCD-Hidden` `K4`, `CHASE` decay `K5`, and `EchoLock`/`Riccati`
  contraction damping `K6`), with salted `--prefix-cache` isolation and stochastic sampling /
  probabilistic `DFlash2` support (`T=1` control is `128/128` bit-exact; requires `--kv-q8` or `--kv-fp16`).
- **GGUF Unified & `RD32` Compact-Planar Decode (`kernels_gemm_256x128_soa16_sm70.asm`, `kernels_gemm_256x128_h884_sm70.asm`,
  `kernels_decode_rd32_sm70.asm`):** Retains full zero-regression
  support for `UD-Q5_K_M.gguf` (`SOA16` unified prefill + zero-W-SMEM `RD32` planar decode, 25-inst
  algebraic `IQ4_XS`/`IQ4_NL`, `61/64` fused SwiGLU FFN, `-3.80 GiB/GPU` VRAM).
- **1-QMD Fused 48-Layer Gated DeltaNet Decode (`kernels_gdn_decode_fused_sm70.asm`):** Collapses
  `alpha/beta`, `Conv4+SiLU+L2`, `Delta128` recurrence, and `RMSNorm * SiLU(z) -> FP16` into 1 QMD
  (`96` CTAs × `256` threads, `64` regs, `11 KiB` SMEM, `736/752` slots `< 12 KiB` `L0I$`, `0` differing
  bits across `156.9 MiB` GDN state).
- **Dedicated 5-PCE Async CE NVLink 2.0 (`async_ce_nvrm.inc`, `kernels_nvlink_overlap_sm70.asm`):**
  `COPY4` / `NVC3B5` P2P transfers overlap compute at `138.9 GB/s/dir` bidirectional with `0%` SM
  slowdown (`128×` `pp512` AllReduces in `3.93–4.06 ms`).
- **Lossless Speculative Stack (`dflash2_runtime.inc`, `df2_safetensors.inc`, `spec_ctrl_runtime.inc`,
  `sam_cpu_x86.inc`, `kernels_dflash2_sm70.asm`, `kernels_spec_decode_ext_sm70.asm`):** 5-layer `TP=2`
  `DFlash2` block-diffusion drafters (`V100-FP6`, `FP8-E4M3`, or `Q8_0.gguf`), nested `FR-Spec
  32K+512 / 64K` draft-head pruning, `M8-SAM` CPU suffix automaton, and `Top7LmsCtrl` adaptive
  NLMS + Beta-Binomial controller with 100% lossless Mechanism-D GDN state rollback.

---

## 6. Complete Module Inventory (`47` Kernel Modules, `228` Kernels)

| Module (`engine/kernels/`) | Kernels | Primary Role |
|---|---:|---|
| `kernels_decode_rd32_sm70.asm` | 22 | `RD32` register-direct planar GGUF decode GEMVs, algebraic `IQ4`, `61/64` fused SwiGLU FFN, XOR DQ (hosts hoisted `Q21_*` helper macros) |
| `kernels_dflash2_sm70.asm` | 16 | Lossless `DFlash2` 5-layer `TP=2` drafter, `Split-K=16` SWA, `CandidateSelector`, rollback |
| `kernels_decode_hmma_sm70.asm` | 14 | Decode GEMV & fused attention/norm micro-kernels |
| `kernels_loop_adapter_sm70.asm` | 11 | Project Diamond-Loop: 80-SM persistent cooperative FP16 `v3.1`/`v4.1` adapters (`K1_v2`/`K2_v2`/`K3_v2`), `TreeWY` (`K10`), `BallotCompact` (`K11`), `LoopCD`/`CHASE`/`EchoLock` |
| `kernels_diamond_fast_sm70.asm` | 9 | Fused `V100-FP6`/`INT8 g=64` `256×128` `HMMA.884` prefill, `64/64` SwiGLU, 16-warp & DB decode |
| `kernels_diamond_vfp6_sm70.asm` | 9 | `V100-FP6` / `INT8 g=64` prefill DQ, embed, remap, argmax & `Q8_0_64` KV + `IDP4A` FlashDecoding |
| `kernels_vision_sm70.asm` | 9 | 4-pillar Pure-SASS Vision: bicubic patchify, pos interp, FP32-accum ViT GEMM, 2D RoPE, FA2, PatchMerger, 3D `mRoPE` |
| `kernels_lmhead_1bit_sm70.asm` | 8 | Multilingual lossless `1-bit` FWHT `lm_head` shortlist (`--frspec 1bit`, Harley-Seal CSA + zero-atomic top-k) |
| `kernels_qwen38_sm70.asm` | 8 | Core Qwen3.8 norms, RoPE, DeltaNet prefill, argmax stage-2, embedding, SwiGLU ops |
| `kernels_tp1_fullwidth_sm70.asm` | 8 | Full-width `grid-Y=2` dual-pointer `TP=1` GEMVs (`I8G64`/`I3G128`/`VFP6`) & cooperative `GDN` (`-304` verify QMDs, `PR #82`) |
| `kernels_gemm_256x128_soa16_sm70.asm` | 7 | `256×128` 8-warp `HMMA.884` prefill GEMMs, fused `QKV+Gate`, Dual SwiGLU, Half-N helpers |
| `kernels_v100_ext_sm70.asm` | 7 | Serving/microarch: `top20_merge`, `FMNMX` clamped tap, FP16-Q FlashDecode, `0x4800` v2 unpack, `FastDivmod`, `Q8-RoPE+FP4-NoPE` KV pack & FlashDecode |
| `kernels_dequant_sm70.asm` | 6 | Standalone GGUF `Q4_K` / `Q5_K` / `Q6_K` / `IQ4` / `Q8_0` dequantizers |
| `kernels_df2_multislot_sm70.asm` | 5 | Batched multi-slot `DFlash2` draft kernels for joint speculative serving (`U=2..4`, `320 → 91` QMDs) |
| `kernels_df2_retrieve_sm70.asm` | 5 | Pre-RoPE `int8` Far-KV passage retrieval & parallel warp/SMEM bitonic top-32 compaction (`--df2-retrieve`) |
| `kernels_diamond_v3_sm70.asm` | 5 | Diamond v3 `QT_I3G128_RD32` (`INT3 g=128`) & `QT_I4G64_RD32` (`INT4 g=64`) fallback DQ, GEMVs & embed |
| `kernels_gdn_f16_sm70.asm` | 5 | Native FP16 chunkwise WY Gated DeltaNet prefill kernels |
| `kernels_gemm_256x128_h884_sm70.asm` | 5 | `256×128` `HMMA.884.F16.F16` (`h884`) TDP-optimal prefill GEMMs |
| `kernels_nongemm_fused_sm70.asm` | 5 | `Br=32` 2-CTA Volta `HMMA.884` FlashAttention-2 & fused non-GEMM prefill kernels |
| `kernels_batched_decode_sm70.asm` | 4 | `BN=16/32` `V100-FP6` & `INT8 g=64` continuous-batching, Sarathi & `TETRIS` Tensor Core kernels |
| `kernels_bn16_fused_sm70.asm` | 4 | Pipelined `BN=16` `VFP6` GEMM, fused 3-way ATT `Q/K/V` (`PR #72`), `r80` & `regs<=64` 4-CTA/SM SwiGLU → FP16 (`PR #78`) |
| `kernels_dlsa_sm70.asm` | 4 | Distilled latent sparse-attention (`--attn-dlsa`) router scoring & sparse gather FlashDecode |
| `kernels_kv_k8v4_sm70.asm` | 4 | Asymmetric `--kv-k8v4` (`Q8_0_64` K + V-centered `FP4-E2M1 g=32` V, `−23.5%` KV, `KL=0.000105`) |
| `kernels_spec_decode_ext_sm70.asm` | 4 | FP64 modular RoPE (`256K`), `FP8-E4M3` GEMV, `FR-Spec` draft-head scoring & warp bitonic top-16 merge |
| `kernels_attn_multislot_sm70.asm` | 3 | Batched multi-slot `Q8_0_64` full attention (`1,024 → 48` QMDs, `15.43×` FA speedup) |
| `kernels_bn32_v2_sm70.asm` | 3 | Double-buffered pipelined `BN=32` `VFP6` GEMM v2, fused `BN=32` FFN SwiGLU → FP16, and 3-way ATT `Q/K/V` multi-proj (`PR #81`) |
| `kernels_diamond_v3_decode_sm70.asm` | 3 | Legacy `QT_I3G128_RD32` `B≤8` decode & verify GEMVs (Split-Lane `BM=16` SwiGLU, `BM=32` multi, `16w` `K_STEP=512`) |
| `kernels_gdn_nvlink_sm70.asm` | 3 | GDN + NVLink overlap & state synchronization kernels |
| `kernels_hw_sdc_sm70.asm` | 3 | Zero-CUDA pure-ASM `--check-hw` / `--bench-sdc` HBM2 fill, NVLink verify & `HMMA.884` thermal soak (`PR #75`) |
| `kernels_i3g128_v2_sm70.asm` | 3 | Deep-pipelined 2-SB ping-pong shiftless-lo2 `QT_I3G128_RD32` `B≤8` SwiGLU, multi-proj & `16w` GEMVs (`PR #82`) |
| `kernels_nvlink_overlap_sm70.asm` | 3 | `SP-TP` & dedicated 5-PCE Async CE NVLink AllReduce kernels |
| `kernels_tp1_sm70.asm` | 3 | Local-only single-GPU (`--single-card`, `TP=1`) `res_rmsnorm` kernels (zero NVLink barriers, `0`-ULP vs `TP=2`) |
| `kernels_b1_fused_sm70.asm` | 2 | Fused `B≤8` decode micro-kernels (`−18` QMDs/step, `0`-ULP parity) |
| `kernels_df2_swa_hmma_sm70.asm` | 2 | GQA-4 cooperative `HMMA.884` `DFlash2` SWA ring attention (`sk=16`, `2.18×` cold `5L` SWA) |
| `kernels_diamond_v3_fast_sm70.asm` | 2 | Direct-unpack `QT_I3G128_RD32` `256×128` `HMMA.884.F16.F16` fused prefill GEMM & Dual-SwiGLU (`−272` DQ QMDs) |
| `kernels_gdn_decode_fused_sm70.asm` | 2 | 1-QMD fused 48-layer GDN decode & legacy batched multi-slot GDN decode micro-megakernels |
| `kernels_k8v4_attn_ms_sm70.asm` | 2 | Batched multi-slot `--kv-k8v4` fused QK-Norm/RoPE/KV-write & `HMMA.884` split-K FlashDecoding (`48` QMDs/GPU, `PR #77`) |
| `kernels_batch_top20_sm70.asm` | 1 | Parallel 2-stage register-resident batched Top-20 for sampled `lm_head` tail (`320` slots, `regs=48`, `34.2×`, `PR #81`) |
| `kernels_fa2_fp4_prefill_sm70.asm` | 1 | Native `512K` `FP4-NoPE` chunked `pp512` `HMMA.884` FlashAttention-2 prefill |
| `kernels_fa2_q8_prefill_sm70.asm` | 1 | Native `Q8_0_64` chunked `pp512` `HMMA.884` FlashAttention-2 prefill (`0..256K`) |
| `kernels_fa_verify_hmma_fp4_sm70.asm` | 1 | Single-pass `HMMA.884` `512K` `FP4-NoPE` verify FlashDecode (`90.4×` @ `65K` `B=8`) |
| `kernels_fa_verify_hmma_q8_sm70.asm` | 1 | Single-pass `HMMA.884` `Q8_0_64` verify FlashDecode (`0.0445 ms/K` flat) |
| `kernels_gdn_multislot_v2_sm70.asm` | 1 | Pipelined triple-overlapped `regs<=64` multi-slot GDN decode (`752` slots `< 768` L0I$, `PR #78`) |
| `kernels_gemm_f16_128x128_4w_sm70.asm` | 1 | `128×128` 4-warp FP16 Tensor Core GEMM |
| `kernels_gemm_f16_sm70.asm` | 1 | `64×64` FP16 Tensor Core GEMM |
| `kernels_i8g64_16w_v2_sm70.asm` | 1 | 2-pair deep ping-pong `16w` `I8G64` GEMV for `gdn_out`/`att_o` (`416` slots, `PR #79`) |
| `kernels_nvlink_q38_sm70.asm` | 1 | Dual-V100 NVLink 2.0 release/acquire barrier (`k_nvlink_barrier_only`) |
| **Total** | **228** | **`121,104` 128-bit SM70 slots (`1,937,664 B` `.rodata`, `61.6%` of `3.00 MiB` arena, `1.152 MiB` free)** |
