# Kernel & Execution Graph Architecture (`181` SM70 Kernels)

`voltasm` executes **Qwen3.8-27B** (`64` transformer layers: `48` Gated DeltaNet linear-attention
layers + `16` full gated attention layers, `D = 5120`, `F = 17408`, `V = 248,320`) across
**Dual NVIDIA Tesla V100-SXM2-16GB (`TP=2`)** using **`181` hand-assembled Volta `SM70` kernels**
(`141,808` instruction slots = `2,268,928` bytes of `.rodata`) orchestrated by a pure x86-64 NASM
`QMDv02_02` graph runtime (`engine/qwen38/qwen38_engine.asm`).

---

## 1. High-Level Runtime Topology

```text
  x86-64 NASM Host (zero libc, zero libcuda.so)
   ├── GGUF Model & Drafter Loaders (gguf_qwen38.asm, gguf_dflash2.asm)
   │     ├── Unified mode: repacks quantized projections into SOA16 / FP16 tiles
   │     └── --decode-compact: repacks weights in-place via G_ACT_VA into RD32 planar slabs (-3.80 GiB/GPU)
   ├── Direct NVRM/UVM 580.x + NVLink 2.0 Driver (nvrm.asm, nvrm_consts.inc)
   │     ├── GPU 0 & GPU 1 VOLTA_COMPUTE_A (0xC3C0) QMDv02_02 DEPENDENT_QMD chains
   │     └── Dedicated 5-PCE Async Copy Engine COPY4 / NVC3B5 (async_ce_nvrm.inc)
   └── 181 Hand-Assembled SM70 SASS Kernels (engine/kernels/kernels_all_q38.asm)
```

---

## 2. Prefill Stack (`pp512` = `90.2%` Dual-V100 `cuBLAS 12.9.2` FP16→FP32 Ceiling)

### 2.1 `256×128` 8-Warp `HMMA.884` Stream-K & `h884` GEMMs
- **Modules:** `kernels_p1_256x128_sm70.asm` (`18` kernels), `kernels_q20_h884_sm70.asm` (`5` kernels),
  `kernels_q6_streamk_sm70.asm` (`2`), `kernels_trackb_128x256_sm70.asm` (`5`),
  `kernels_tracka_fused_dq_sm70.asm` (`9`), `kernels_trackab_fused_128x256_sm70.asm` (`7`),
  `kernels_gemm_f16*_sm70.asm` (`3`).
- **`h884` native FP16 accumulation:** All `256/256` projection GEMMs use `256×128` double-buffered
  8-warp `HMMA.884.F16.F16` (`h884`) tiles (`5.05–6.39 KiB` loop footprint `< 12 KiB` L0I$,
  `+105 MHz` sustained GPC clock lift under the `300 W` TDP limit).
- **Zero runtime dequantization in unified mode:** Weights are staged in `SOA16` `2,048 B`
  sub-tiles with `L2-CG` (`.CONSTANT.GPU`) caching (`0/325` runtime DQ passes during `pp512`),
  using `ZeroDC-Lite` exact `Q6_K` zero-weight pre-rounding (`Mean KL = 2.368e-4` over `2,029`
  real tokens) and `CS2R SRZ` accumulator zeroing.
- **CTA-uniform projection & FFN fusion:**
  - `gdn_qkv_gate` (`N = 8192`) and `att_qkv` (`N = 7168`) fuse 2- and 3-way input projections
    into single GEMM dispatches.
  - `ffn_gu_dual` computes `256×(64+64)` gate+up SwiGLU in one pass, with Warp-Gated Half-N
    Helper loops handling non-256-aligned boundary tiles cleanly.

### 2.2 Native FP16 Chunkwise WY Gated DeltaNet & Volta FlashAttention-2
- **Gated DeltaNet prefill (`kernels_q20_gdn_f16_sm70.asm`, `kernels_q3_conv_ab_sm70.asm`, `kernels_q4_gdn_wy_sm70.asm`, `kernels_q9a_ab_hmma_sm70.asm`):**
  Chunkwise WY formulation (`BT = 64`) in native FP16 with Kahan-exact cumulative decay gates
  and Tensor Core `HMMA.884` inter-/intra-chunk products.
- **Full Attention prefill (`kernels_p3_nongemm_sm70.asm`, `kernels_q8_fa2_256_sm70.asm`):**
  `Br = 32` 2-CTA Volta `HMMA.884` FlashAttention-2 across the 16 full-attention layers,
  paired with fused `RMSNorm`, RoPE, and residual kernels.

### 2.3 Sequence-Parallel TP (`SP-TP`) & Dedicated 5-PCE Async CE NVLink 2.0
- **Modules:** `engine/driver/async_ce_nvrm.inc`, `kernels_p2_nvlink_sm70.asm` (`5`),
  `kernels_trackc_gdn_nvlink_sm70.asm` (`6`), `kernels_nvlink_q38_sm70.asm` (`4`).
- Opening `NV2080_ENGINE_TYPE_COPY4` (`!GRCE && NVLINK_P2P`, 5 dedicated PCEs) allows `NVC3B5`
  peer-to-peer NVLink transfers to overlap compute at **`138.9 GB/s/dir` bidirectional with `0%`
  SM slowdown**, driven directly by hardware QMD `RELEASE1` semaphores (`0x84000000`) and CE
  `IADD` releases (`0xD4000`). Combined with Sequence-Parallel TP (`SP-TP`), all `128` layer
  AllReduces during `pp512` complete in **`3.93–4.06 ms`**.

---

## 3. Lossless Register-Direct Planar (`RD32`) Decode & 61/64 Fused SwiGLU FFN

Enabled via `--decode-compact` (`kernels_q21_compact_decode_sm70.asm` [`9` kernels],
`kernels_q22_decode_bw_sm70.asm` [`22` kernels], `kernels_q19_decode_rocket_sm70.asm` [`14` kernels]):

### 3.1 Planar Superblock Formats (`+0 MiB` Peak Load Staging, `-3.80 GiB/GPU` Runtime VRAM)
Weights are repacked at load time using `G_ACT_VA` as temporary scratch (`+0 MiB` peak VRAM)
into coalesced, lane-permuted planar superblocks:

| Quant Format | Bytes / Superblock (256 weights) | Unpack Strategy |
|---|---:|---|
| `Q5K_CP` | `192 B` | Register-direct planar bit-plane unpack (`RD32`) |
| `Q6K_CP` | `224 B` | Register-direct planar unpack + 8-warp `RD32` LM-head |
| `Q4K_CP` | `160 B` | Register-direct planar nibble unpack |
| `IQ4_RD32` (`IQ4_XS` / `IQ4_NL`) | `144 B` | **25-instruction bit-exact algebraic unpack** (`U = (pos \| 0x80808080) - neg` via `IADD3 -C` + warp-register `SHFL.IDX` LUT; verified `262,144/262,144` nibbles, `-36%` ALU vs Dual-Zero `PRMT`, `+33%` faster `IQ4` GEMV) |
| `Q8_0_CP` | `272 B` | Planar `Q8_0` decode & `DFlash2` drafter |

### 3.2 Zero-W-SMEM Register-Direct `BN=8` `HMMA.884` GEMVs
- Exploits Volta's warp-lane bijection `w_row(l) = (l & 12)*2 + (l >> 4)*4 + (l & 3)` and
  zero-hole permutation `w_row_slot(s) = (s & 19) + (s & 4)*2 + ((s & 8) >> 1)` so weights load
  directly from HBM2 (`.EF.SYS`) into registers without touching shared memory (`0 B` W-SMEM).
- Uses `9 KiB` double-buffered activation (`X`) SMEM with true double-buffered prefetch
  (`ISETP.LT.U32.AND`), achieving `4 CTAs/SM` occupancy and balanced `split_k = (1, 1, 1, 1, 10)`.
- Compact-mode prefill feeds `256×128` GEMMs through XOR bank-conflict-free dequantization
  kernels (`k_dq_*_rd32_f16_sm70`) with `2`-way `LDS.128`/`STG.E.128` ping-pong and row-major
  `(grid_x = n_sb, grid_y = M_loc / 32)` dispatch.

### 3.3 Zero-Divergence Fused SwiGLU FFN (`61/64` = `95.3%` Layers)
- **`44` homogeneous-quant layers:** Split-Lane `BM = 16` fused gate+up+SiLU+mul (`544` CTAs =
  `97.1%` wave balance across 80 SMs).
- **`17` mixed-quant layers:** Split-Warp `BM = 32` fused gate+up+SiLU+mul (`10× (Q5K, Q6K)` +
  `7× (IQ4_XS, Q5K)`), keeping warp execution 100% uniform without branch divergence.
- **`3` remaining layers:** Mixed quant combinations outside the three fused pairs execute the
  standard unfused path (documented in [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md)).
- Cuts decode QMDs from `1,126 -> 747` before GDN fusion.

---

## 4. 1-QMD Fused 48-Layer Gated DeltaNet Decode Micro-Megakernel

Implemented in `engine/kernels/kernels_q23_m6lite_sm70.asm` (`k_gdn_decode_fused_b8_sm70`,
enabled by default via `Q23_FUSED_GDN = 1`; disable at compile time with
`EXTRA_NASMFLAGS=-DQ23_FUSED_GDN=0`):

- **4/5 stages collapsed into 1 QMD per GDN layer:**
  1. `alpha` / `beta` FP16 dot projections
  2. Depthwise `Conv4 + SiLU + L2` normalization
  3. `Delta128` recurrent state update (both standard `B<=8` decode and `DFlash2` Mechanism-D
     lazy-commit + verification paths)
  4. `RMSNorm * SiLU(z) -> FP16` output projection input
- **Resource envelope:** `grid = (96, 1, 1)` (`4 CTAs/V-head × 24 heads`), `block = 256`
  (`8` warps/CTA), `64` registers (`MaxR <= R61` -> `4 CTAs/SM` = `320` resident CTAs >> `96`),
  `11 KiB` SMEM (`0x2C00`), `736/752` instruction slots (`< 768` L0I$ cliff), `+0 MiB` VRAM.
- **QMD launch reduction:** Eliminates **`144`** launches in `B<=8` decode (`747 -> 603`) and
  **`192`** launches in `DFlash2` verification (`937 -> 745`).
- **Bitwise determinism:** Explicit per-warp `MEMBAR.ALL.GPU; ERRBAR` synchronization produces
  **`0` differing bits** across the full **`156.9 MiB`** binary GDN state (`Run1 == Run2`).

---

## 5. Lossless `DFlash2` Parallel Block-Diffusion Speculative Decoding

Implemented in `engine/qwen38/dflash2_runtime.inc`, `engine/qwen38/gguf_dflash2.asm`, and
`engine/kernels/kernels_trackd_dflash2_sm70.asm` (`28` kernels):

- **5-layer `TP=2` `Q8_0` parallel block-diffusion drafter:** Proposes 8 candidate tokens per
  step using `Split-K = 16` sliding-window attention (`W = 2048` context ring) and a parallel
  `CandidateSelector`.
- **100% lossless greedy verification:** Target `Qwen3.8-27B` verifies all 8 draft tokens in a
  single `B=8` pass; Mechanism-D GDN state history rolls back unaccepted positions with zero
  approximation error, preserving exact token-for-token greedy parity with pure `B=1` across
  single-turn and multi-turn (`--turn2`) sessions.

---

## 6. Complete Module Inventory (`25` Kernel Modules, `181` Kernels)

| Module (`engine/kernels/`) | Kernels | Primary Role |
|---|---:|---|
| `kernels_trackd_dflash2_sm70.asm` | 28 | Lossless `DFlash2` 5-layer `TP=2` `Q8_0` drafter, `Split-K=16` SWA, `CandidateSelector`, rollback |
| `kernels_q22_decode_bw_sm70.asm` | 22 | `RD32` register-direct planar decode GEMVs, 25-inst algebraic `IQ4`, 61/64 fused SwiGLU FFN, XOR-swizzled DQ |
| `kernels_p1_256x128_sm70.asm` | 18 | `256×128` 8-warp `HMMA.884` prefill GEMMs, fused `QKV+Gate`, Dual SwiGLU, Half-N helpers |
| `kernels_q19_decode_rocket_sm70.asm` | 14 | Decode GEMV & fused attention/norm micro-kernels |
| `kernels_qwen38_sm70.asm` | 14 | Core Qwen3.8 norms, RoPE, softmax, argmax, embedding, residual ops |
| `kernels_p3_nongemm_sm70.asm` | 10 | `Br=32` 2-CTA Volta `HMMA.884` FlashAttention-2 & fused non-GEMM prefill kernels |
| `kernels_q21_compact_decode_sm70.asm` | 9 | Compact-planar weight repacking & decode foundation kernels |
| `kernels_tracka_fused_dq_sm70.asm` | 9 | Fused dequantization + GEMM kernels |
| `kernels_trackab_fused_128x256_sm70.asm` | 7 | `128×256` fused dequant-GEMM kernels |
| `kernels_dequant_sm70.asm` | 6 | Standalone GGUF `Q4_K` / `Q5_K` / `Q6_K` / `IQ4` / `Q8_0` dequantizers |
| `kernels_trackc_gdn_nvlink_sm70.asm` | 6 | GDN + NVLink overlap & state synchronization kernels |
| `kernels_p2_nvlink_sm70.asm` | 5 | `SP-TP` & dedicated 5-PCE Async CE NVLink AllReduce kernels |
| `kernels_q20_gdn_f16_sm70.asm` | 5 | Native FP16 chunkwise WY Gated DeltaNet prefill kernels |
| `kernels_q20_h884_sm70.asm` | 5 | `256×128` `HMMA.884.F16.F16` (`h884`) TDP-optimal prefill GEMMs |
| `kernels_trackb_128x256_sm70.asm` | 5 | `128×256` FP16 Tensor Core GEMMs |
| `kernels_nvlink_q38_sm70.asm` | 4 | Dual-V100 NVLink 2.0 release/acquire AllReduce & P2P reductions |
| `kernels_q3_conv_ab_sm70.asm` | 3 | Depthwise Conv1d + `alpha`/`beta` GDN staging kernels |
| `kernels_q4_gdn_wy_sm70.asm` | 2 | Chunkwise WY GDN triangular solve & state update |
| `kernels_q6_streamk_sm70.asm` | 2 | Stream-K persistent GEMM & cross-CTA reduction |
| `kernels_q9a_ab_hmma_sm70.asm` | 2 | `HMMA.884` GDN intra-chunk attention products |
| `kernels_gemm_f16_sm70.asm` | 1 | `64×64` FP16 Tensor Core GEMM |
| `kernels_gemm_f16_128x128_sm70.asm` | 1 | `128×128` FP16 Tensor Core GEMM |
| `kernels_gemm_f16_128x128_4w_sm70.asm` | 1 | `128×128` 4-warp FP16 Tensor Core GEMM |
| `kernels_q8_fa2_256_sm70.asm` | 1 | `256`-wide FlashAttention-2 kernel |
| `kernels_q23_m6lite_sm70.asm` | 1 | 1-QMD fused 48-layer Gated DeltaNet decode micro-megakernel (`k_gdn_decode_fused_b8_sm70`) |
| **Total** | **181** | **`141,808` 128-bit SM70 slots (`2,268,928 B` `.rodata`)** |
