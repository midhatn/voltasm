# Changelog

All notable milestones in `voltasm` are documented here. Every release builds as a
zero-libc, zero-CUDA static ELF64 executable (`nasm` + `ld` only) and passes strict
128-bit SM70 instruction round-trip and static CFG hazard verification.

## v0.5.0 — Native `V100-FP6-Diamond`, Fused HMMA Speed Rocket, 4-Pillar Pure-SASS Vision & `./voltasm` CLI

Derived from source commit `f538b60`, expanding the Volta engine from `181` to **`216` SM70 kernels**
(`29` modules, `160,432` instruction slots, `2,566,912 B` `.rodata`), renaming the release binary
to **`./voltasm`** (`build/voltasm-prof` for QMD profiling), and adding full multimodal vision,
native Hugging Face `V100-FP6-Diamond` safetensors loading, co-quantized `DFlash2` drafters,
and `256K` context support.

### Added
- **Native `V100-FP6-Diamond` Multi-Shard Safetensors Loader & HF Tokenizer** (`engine/qwen38/safetensors_vfp6.asm`, `engine/qwen38/hf_tokenizer.inc`, `engine/kernels/kernels_diamond_vfp6_sm70.asm`):
  - Directly loads [`MidhatN/Qwen3.8-27B-V100-FP6-Diamond`](https://huggingface.co/MidhatN/Qwen3.8-27B-V100-FP6-Diamond) (`6` shards, `22.31 GiB`, `V100-FP6` E2M3 Distance-8 bitplanes + `INT8 g=64` sensitive layers + native `vocab.json`/`merges.txt`) with zero GGUF conversion and on-the-fly `RD32` tiling.
  - Targets pre-FP8 NVIDIA Tensor Core generations (`SM70` Volta, `SM75` Turing, `SM80`/`SM86` Ampere); validated cross-generation on live `A100-SXM4-40GB` (`SM80`) with **`1.94×` `B=1`** and **`1.59×` `B=8` Tensor Core** speedup vs `cuBLAS FP16`.
- **Fused `V100-FP6` / `INT8 g=64` Prefill & Decode Kernels** (`engine/kernels/kernels_diamond_fast_sm70.asm`, `9` kernels):
  - Zero-scratch `256×128` 8-warp `HMMA.884.F16.F16` Stream-K GEMMs unpacking Distance-8 non-FTZ `FP6-E2M3` and `INT8 g=64` directly in registers (`0 us` across all 8 DQ stages), `64/64` fused Dual-GEMM SwiGLU prefill & decode, 2-/3-way CTA projection fusion, true double-buffered `X+W` decode GEMVs, and 16-warp `INT8 g=64` decode.
  - Lifts Dual-V100 `pp512` prefill to **`3,566.18 tok/s`** (`92.4%` of `cuBLAS 12.9.2` FP16 ceiling at `11,812 MiB/GPU`, `-2.87 GiB/GPU` vs unified GGUF) and pure `B=1` decode to **`77.45 tok/s`** (`1.84×` `llama.cpp`).
- **Co-Quantized Safetensors `DFlash2` Drafters, `FR-Spec`, `M8-SAM` & `Top7LmsCtrl`** (`engine/qwen38/df2_safetensors.inc`, `engine/qwen38/top7_runtime.inc`, `engine/qwen38/sam_cpu_x86.inc`, `engine/kernels/kernels_top7_sm70.asm`):
  - Auto-detects `V100-FP6` (`dflash2/`), `FP8-E4M3` (`dflash2_fp8/`), and `Q8_0.gguf` drafters; adds nested `FR-Spec 32K+512 / 64K` draft-head pruning (`--frspec`), CPU suffix automaton (`--sam`), and adaptive NLMS + Beta-Binomial controller (`--spec auto`), reaching **`296.94 tok/s`** (`p0`) and **`461.24–489.31 tok/s`** (`p4`, up to **`11.6×`** `llama.cpp`) at `128/128` bit-exact parity.
- **`256K` (`262,144`) Context Stack & Full Non-Truncating BPE Tokenizer** (`engine/runtime/constants.inc`, `engine/runtime/tokenizer.asm`):
  - Adds `Q8_0_64` RoPE/NoPE-isolated KV cache (`--kv-q8`) + `IDP4A` FlashDecoding, GPU FP64 modular RoPE (`--rope-fp64`), and NUMA Node-0 pinned host embeddings (`--embed-host`), fitting `256K` context + `DFlash2` in `15,767 MiB/GPU` (`617 MiB/GPU` margin).
  - Bumps `MAX_PROMPT_TOKENS` to `262,144` and allocates temporary `mmap` BPE merge scratch in `tok_bpe_piece` when byte length exceeds output capacity (upstream `llm.asm` PR #111 fix), preventing premature `8,192`-byte truncation; verified with a dedicated NASM runtime test (`12,000 B -> 3,000` merged tokens) and a live `75 KB` needle + OCR prompt (`12,765` tokens).
- **4-Pillar Pure-SASS Multimodal Vision Engine** (`engine/kernels/kernels_vision_sm70.asm` [`9` kernels], `engine/qwen38/vision_runtime.inc`, `engine/qwen38/vision_engine.inc`):
  - Dual-source native loader for `V100-FP6-Diamond` (`333` intact FP16/FP32 `model.visual.*` tensors) and standalone `mmproj-F16.gguf` (`cos_sim = 0.9999997839` between sources).
  - **`0.00 MiB` explicit engine VRAM** (`+2 MiB/GPU` constant NVRM UVM PTE metadata): pins `898 MiB` ViT weights in NUMA Node-0 DDR4 and overlaps `COPY4` (`NVC3B5`) double-buffered block streaming behind `HMMA.884.F32.F32` ViT compute (`<= 1080p` in `463.62 ms` single pass, automatic `4K` downscale in `452.35 ms`, `0.00 ms` warm `SHA-256` DDR4 cache hit), paired with zero-branch `lane % 3` 3D `mRoPE` (`289.07–311.39 tok/s` lossless `DFlash2` on live `576p` OCR).
- **Volta FP64 & Top-7 ISA / Auditor Extensions** (`toolchain/isa.py`, `toolchain/hazards.py`, `toolchain/check_raw_sm70.py`):
  - Adds `9` verified Volta forms (`F2I.TRUNC.NTZ`, `CS2R SR_GLOBALTIMERLO`, `STG.E.128.STRONG.SYS`, `I2F.F64.U32`, `DMUL`, `FRND.F64`, `DADD`, `DFMA`, `F2F.F32.F64`; `167` SM70 / `197` total forms) plus FP64 `<9c` RAW and 2-register bundle checks.

### Changed
- **Release Binary Renamed to `./voltasm`** (`Makefile`, `engine/qwen38/main.asm`, `.github/workflows/ci.yml`, `tests/`, `docs/`):
  - `make all` now produces `./voltasm` at repository root and `make prof` produces `build/voltasm-prof`; added `-h` / `--help` handling exiting `0`.

---

## v0.4.0 — 1-QMD Fused 48-Layer GDN Micro-Megakernel & Standalone Release

Derived from upstream source commit `5fd0920` (with `.64.SYS`/`.128.SYS` hazard hardening
from `1674b40`), packaged as a standalone zero-CUDA repository.

### Added
- **1-QMD Fused 48-Layer Gated DeltaNet Decode Micro-Megakernel** (`engine/kernels/kernels_q23_m6lite_sm70.asm`, enabled by default; disable with `-DQ23_FUSED_GDN=0`):
  - Collapses `alpha/beta` dot product, `Conv4+SiLU+L2`, `Delta128` recurrence (including `DFlash2` lazy-commit and verify paths), and `RMSNorm * SiLU(z) -> FP16` into a single `96`-CTA × `256`-thread QMD per GDN layer (`736/752` slots `< 12 KiB` L0I$, `64` regs, `11 KiB` SMEM, `+0 MiB` VRAM).
  - Eliminates `144` QMD launches in `B<=8` decode (`747 -> 603`) and `192` launches in `DFlash2` verify (`937 -> 745`).
  - Lifts pure `B=1` decode to **`75.47 tok/s`** (`1.79×` `llama.cpp`) and lossless `DFlash2` decode to **`291.32–441.14 tok/s`** (`6.9×–10.5×` `llama.cpp`) with `0` differing bits across `156.9 MiB` binary GDN state (`Run1 == Run2`).
- **Zero-CUDA `--disasm {auto,nvdisasm,builtin}` support** in `toolchain/audit_sass_sm70.py` and `toolchain/check_raw_sm70.py`, allowing all 3 Volta static auditors to run on standard CPU CI runners while failing closed when `--disasm nvdisasm` is explicitly requested without CUDA `12.x` `nvdisasm`.
- **Volta `.64.SYS`/`.128.SYS` token-split register-bundle hazard hardening** in `toolchain/hazards.py` and `test_volta_sm70_wide_lsu_and_hmma_hazards` in `tests/test_toolchain.py` (`16` toolchain tests).
- **Synthetic negative ELF/blob test suite** (`tests/test_auditors_sm70.py`), machine-checked provenance pins (`toolchain/PROVENANCE.json` + `tests/check_provenance.py`), static ELF verification gate (`tests/verify_static_elf.sh`), repository hygiene checker (`tests/check_hygiene.py`), standalone Volta `.sass` examples (`examples/nvlink_add1_sm70.sass`, `examples/hmma_884_sm70.sass`), GitHub Actions zero-CUDA CI, and 7 deep technical references in `docs/`.

### Removed / Rejected (Negative Silicon Result)
- **Tiled NVLink AllReduce + Residual + RMSNorm (`-DQ23_TILE_AR`):** Measured `-2.80%` to `-3.12%` throughput regression in live 6-sample `ABBA` testing on Dual Tesla V100 (`Q21_SK_5K=1` already avoided extra QMDs while tiling doubled FP32 traffic) and was cleanly dropped before release.

---

## v0.3.0 — Register-Direct Planar (`RD32`) Decode & 61/64 Fused SwiGLU FFN

Derived from commit `40f8df0`.

### Added
- **Register-Direct Compact-Planar (`RD32`) decode kernels** (`engine/kernels/kernels_q22_decode_bw_sm70.asm`):
  - Zero-W-SMEM `BN=8` `HMMA.884` GEMVs exploiting the exact warp-lane bijection `w_row(l) = (l & 12)*2 + (l >> 4)*4 + (l & 3)` and zero-hole slot permutation `w_row_slot(s)`.
  - 25-instruction bit-exact algebraic `IQ4_XS`/`IQ4_NL` unpack (`U = (pos | 0x80808080) - neg` via `IADD3` with `-C` and warp-register `SHFL.IDX` LUT, `-36%` ALU vs Dual-Zero `PRMT`, `+33%` faster `IQ4` GEMV).
  - True double-buffered `X` prefetch (`ISETP.LT.U32.AND`), XOR bank-conflict-free compact-prefill dequantization kernels (`2`-way `LDS.128`/`STG.E.128` ping-pong), and 8-warp `RD32` `Q6K_CP` LM-head.
- **Zero-Divergence Fused SwiGLU FFN (`61/64` = `95.3%` layers):** `44` homogeneous Split-Lane `BM=16` layers (`544` CTAs = `97.1%` wave balance) plus `17` mixed-quant Split-Warp `BM=32` layers (`10× (Q5K, Q6K)` + `7× (IQ4_XS, Q5K)`), cutting decode QMDs from `1,126 -> 747` and boosting pure `B=1` decode from `57.28 -> 73.48 tok/s` (`+28.3%`).
- **Volta SM70 ISA extensions** in `toolchain/isa.py` for `SHFL.IDX` (register-indexed), `PRMT` (register-indexed), `IADD3` (`-C`), and `ISETP.LT.U32.AND` (3-predicate).

---

## v0.2.0 — Unified 256×128 HMMA + Async CE Qwen3.8-27B Engine & Lossless DFlash2

Derived from upstream PR `#140` (`0aa448e`).

### Added
- Full `64`-layer `Qwen3.8-27B` (`TP=2`) inference engine (`engine/qwen38/`) with `48` Gated DeltaNet layers and `16` full gated attention layers (`D=5120`, `F=17408`, `V=248,320`).
- **Prefill stack reaching `90.2%` of Dual-V100 `cuBLAS 12.9.2` FP16→FP32 ceiling (`3,483.6 tok/s` `pp512`):** `256×128` 8-warp `HMMA.884.F16.F16` (`h884`) and `F32.F32` Stream-K GEMMs (`engine/kernels/kernels_p1_256x128_sm70.asm`, `engine/kernels/kernels_q20_h884_sm70.asm`), `SOA16` `2,048 B` sub-tiles (`0/325` runtime DQ passes), `ZeroDC-Lite` exact `Q6_K` zero-weight pre-rounding, native FP16 chunked WY GDN (`engine/kernels/kernels_q20_gdn_f16_sm70.asm`), and `Br=32` 2-CTA FlashAttention-2 (`engine/kernels/kernels_p3_nongemm_sm70.asm`).
- **Dedicated 5-PCE Async Copy Engine NVLink 2.0 (`COPY4` / `NVC3B5`)** (`engine/driver/async_ce_nvrm.inc`, `engine/kernels/kernels_p2_nvlink_sm70.asm`) plus Sequence-Parallel TP (`SP-TP`), cutting `128×` AllReduces to `3.93–4.06 ms` at `0%` SM slowdown.
- **Compact-Planar decode foundation** (`--decode-compact`, `engine/kernels/kernels_q21_compact_decode_sm70.asm`) saving **`3.80 GiB/GPU`** peak VRAM (`14,753 -> 10,866 MiB/GPU`).
- **Lossless `DFlash2` block-diffusion speculative decoding** (`--dflash2`, `engine/qwen38/dflash2_runtime.inc`, `engine/qwen38/gguf_dflash2.asm`, `engine/kernels/kernels_trackd_dflash2_sm70.asm`), verifying 8 tokens/step with 100% greedy parity against pure `B=1`.

---

## v0.1.0 — Volta GV100 Direct NVRM/NVLink Backend & SM70 SASS Toolchain

Derived from upstream PR `#102` (`1674b40`).

### Added
- Direct Linux-static NVIDIA Volta `GV100` (`SM70`) NVRM/UVM `580.x` driver (`engine/driver/nvrm.asm`, `engine/driver/nvrm_consts.inc`), hardware `QMDv02_02` `DEPENDENT_QMD` dispatch, and Dual-V100 NVLink 2.0 P2P fabric.
- Pure-NASM Volta `SM70` SASS macro-assembler (`engine/kernels/sass_sm70.inc`) and initial Volta `SM70` ISA definitions + static hazard auditing (`toolchain/isa.py`, `toolchain/audit_sass_sm70.py`).
- Bare-metal single-GPU and Dual-V100 NVLink smoke harnesses (`examples/test_hello.asm`, `examples/test_nvlink.asm`).
