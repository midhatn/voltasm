# voltasm

**Pure x86-64 NASM + hand-assembled NVIDIA Volta (`SM70` / `GV100`) SASS multimodal inference engine for Qwen3.8-27B (`TP=2` dual-GPU & `--single-card` `TP=1` single-GPU) and fail-closed `SM70`/`SM86` SASS verifier — zero C/C++, zero `libc`, zero `libcuda.so`, zero `cuBLAS`, zero `NCCL`, zero `nvcc`/`ptxas`.**

**[`Diamond v1→v3 Manual →`](docs/DIAMOND_V1_TO_V3_MANUAL.md) · [`Recipes & Playbook →`](docs/RECIPES.md) · [`Volta SM70 Hardware Laws →`](docs/VOLTA_SM70_HARDWARE_LAWS.md) · [`Encoder & Hazard Guards →`](docs/ENCODER_AND_HAZARD_GUARDS.md) · [`Kernel Architecture →`](docs/KERNEL_ARCHITECTURE.md) · [`Benchmarks →`](docs/BENCHMARKS.md)**

---

### Which Checkpoint Should You Pick?

- **Dual `2× V100-16GB` NVLink (`TP=2`) or Single `1× V100-32GB` (`--single-card`) — RECOMMENDED:** **[`MidhatN/Qwen3.8-27B-V100-FP6-Diamond`](https://huggingface.co/MidhatN/Qwen3.8-27B-V100-FP6-Diamond)** (`Diamond v2` on `main`, `22.31 GiB`, multimodal with native `333`-tensor vision, flagship accuracy `89/102` no-think / `33/40` think; original `v1` pinned at `--revision f7586d0`).
- **Single `1× V100-16GB` (`--single-card`) — Compact Edition:** **[`MidhatN/Qwen3.8-27B-V100-Diamond-v3`](https://huggingface.co/MidhatN/Qwen3.8-27B-V100-Diamond-v3)** (`13.85 GB`, hybrid `INT3 g=128`, text-only — **`v3` is NOT a quality replacement for `v2`**; it is specifically the compact edition so `Qwen3.8-27B` fits standalone inside `16 GiB` VRAM with up to `32K` context).

### Recommended Recipes

```bash
# Dual V100-16GB NVLink (flagship Diamond v2 + DFlash2 + lossless multilingual 1-bit lm_head)
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond \
  --dflash2 ./Qwen3.8-27B-V100-FP6-Diamond/dflash2 --frspec 1bit \
  --max-seq 8192 --prefix-cache 4096 --serve 127.0.0.1:8080

# Single V100-16GB standalone (compact Diamond v3 + lossless DFlash2 — 242.88 tok/s [244.12 peak], 128/128 exact; 14,789 / 0 MiB w/ --embed-host, 15,435 / 0 MiB default)
./voltasm -m ./Qwen3.8-27B-V100-Diamond-v3 \
  --single-card --gpu 0 --kv-q8 --embed-host \
  --dflash2 ./Qwen3.8-27B-V100-Diamond-v3/dflash2 --frspec 1bit \
  --serve 127.0.0.1:8080
# (Omit --dflash2 --frspec 1bit for minimal 12,994 MiB B=1 footprint at ~55.8 tok/s)
```

*Includes OpenAI HTTP/SSE streaming, thinking/tool-call parsing, lossless `DFlash2`, DDR4 prefix caching, and zero-VRAM `333`-tensor Vision. See **[`docs/RECIPES.md`](docs/RECIPES.md)** for all use-case recipes (`512K` context with `kv_v_center.safetensors`, coding agents, ACE/GEPA reasoning, sampled generation, batching, GGUF, and diagnostics).*

---

## What voltasm Does

`voltasm` builds a **`2.31 MiB` (`2,421,280 B`)** statically linked Linux x86-64 ELF64 multimodal
inference engine and OpenAI-compatible HTTP/SSE server (`./voltasm`) directly from pure NASM
assembly using **only `nasm` and `ld`**.
It talks directly to `/dev/nvidiactl`, `/dev/nvidia0`, `/dev/nvidia1`, and `/dev/nvidia-uvm`
via raw Linux syscalls, drives Single (`--single-card`, `TP=1`) or Dual Tesla V100 GPUs over NVLink 2.0 + dedicated 5-PCE Async
Copy Engines (`COPY4` / `NVC3B5`), and dispatches **`228` hand-assembled Volta `SM70` SASS
kernels** (`121,104` instruction slots, `1.848 MiB` [`1,937,664 B`] kernel `.rodata`, `61.6%` of `3.00 MiB`
`PROG_ARENA_BYTES` leaving `1.152 MiB` free) via hardware `QMDv02_02`
`DEPENDENT_QMD` graphs — paired with a zero-dependency Python 3 stdlib SASS assembler, decoder,
and 3-layer static hazard auditor.

### Highlights

- **Native Diamond `v1` / `v2` / `v3` (`.safetensors`) & Single-Card `--single-card` (`TP=1`) Runtime:** Directly loads multi-shard
  Hugging Face [`MidhatN/Qwen3.8-27B-V100-FP6-Diamond`](https://huggingface.co/MidhatN/Qwen3.8-27B-V100-FP6-Diamond)
  (`v2` flagship `0x4800/-9.0h` `scale_shift=128` on `main`; `v1` at `f7586d0`) and compact `1× V100-16GB`
  [`MidhatN/Qwen3.8-27B-V100-Diamond-v3`](https://huggingface.co/MidhatN/Qwen3.8-27B-V100-Diamond-v3)
  (fused zero-XU `INT3 g=128` + `V100-FP6` + `INT8 g=64 v2` + `INT4 g=64` embed) with automatic metadata detection,
  full-width dual-pointer `grid-Y=2` `TP=1` dispatch & deep-pipelined `I3G128 v2` kernels (PR `#82`: **`242.88 tok/s`** `DFlash2` / **`55.75 tok/s`** `B=1`, `0`-ULP bit-exact vs `TP=2`), and zero GGUF conversion — designed for pre-FP8
  NVIDIA Tensor Core architectures: **Volta (`SM70`), Turing (`SM75`), and Ampere (`SM80` A100/A30,
  `SM86` RTX 3090/A40/A6000/A10/A5000)**.
- **4-Pillar Pure-SASS Multimodal Vision Engine (`0.00 MiB` Explicit ViT VRAM):** Loads all `333`
  lossless FP16/FP32 `model.visual.*` tensors natively from `V100-FP6-Diamond` (or standalone
  `mmproj-F16.gguf`) pinned in NUMA Node-0 host DDR4 (`+2 MiB/GPU` NVRM UVM PTE metadata), streams
  each ViT block over dedicated `COPY4` (`NVC3B5`) double-buffered DMA into existing scratch arenas,
  runs FP32-accumulated `HMMA.884.F32.F32` ViT + 2D axial RoPE + FlashAttention-2 (`<= 1080p` in
  1 pass, automatic `4K` downscale, `0.00 ms` warm `SHA-256` DDR4 cache hit), and injects zero-branch
  `lane % 3` 3D `mRoPE` with zero overhead on text-only runs.
- **`256K` (`262,144`) Context + Full Non-Truncating BPE Tokenizer:** `Q8_0_64` RoPE/NoPE-isolated
  KV cache + `IDP4A` FlashDecoding + FP64 modular RoPE (`--rope-fp64`) + pinned host embeddings
  (`--embed-host`), plus temporary `mmap` BPE merge scratch eliminating premature `8,192`-byte
  UTF-8 truncation (`75 KB` prompt needle + visual OCR verified at `12,765` tokens).
- **Lossless Speculative Decoding (`DFlash2` + `FR-Spec` + `M8-SAM` + `Top7LmsCtrl`):** Co-quantized
  `V100-FP6` (`dflash2/`), `FP8-E4M3` (`dflash2_fp8/`), and `Q8_0.gguf` 5-layer `TP=2` parallel
  block-diffusion drafters with nested `FR-Spec 32K+512 / 64K` draft-head pruning, CPU suffix
  automaton (`--sam`), and adaptive NLMS + Beta-Binomial controller (`--spec auto`), reaching up to
  **`489.31 tok/s` (`11.6×` `llama.cpp`)** at **100% bit-exact greedy parity**.
- **Pure-NASM OpenAI HTTP/1.1 + SSE Server (`--serve`) & `121 GiB` Hybrid Unified Radix Cache (`--prefix-cache`):**
  Zero-libc TCP server (`http_openai.inc`, `15.93 KiB < 16 KiB` `.text`) exposing
  `/v1/chat/completions`, `/v1/completions`, `/v1/models`, and `/health` for both `V100-FP6-Diamond`
  and GGUF (`UD-Q5_K_M` + `--mmproj` + `--dflash2`) with streaming `delta.reasoning_content`,
  Hermes/Cursor/Cline `delta.tool_calls` (up to `16 KiB` + multi-turn tool history), multimodal
  `image_url` (`data:` URI, local PPM, and agentic `crop_zoom` ROI), `usage.prompt_tokens_details.cached_tokens`,
  CORS, Slowloris `408` timeouts, and clean `SIGTERM`/`SIGINT` exit — backed by a `256K`-capable
  NUMA Node-0 DDR4 Hybrid Unified Radix Cache with **Layer-Wise Overlapped Dual-GPU `NVC3B5` Async DMA**
  plus **Warm-URC `DFlash2` 5-layer KV ring restore** (`244–393 tok/s` warm multi-turn speculative decode
  instead of `75 tok/s` `B=1` fallback, `4.1×–5.0×` lower TTFT), **Async Wire-TTFT** (Token 1 emitted
  before async `COPY4` KV checkpointing; `0.015 ms` last-token-to-`[DONE]` tail), and **real stochastic
  sampling (`temperature`, `top_p`, `top_k`, `presence_penalty`, `seed`) + lossless probabilistic `DFlash2`
  rejection sampling** (`temp=0` keeps 100% bit-exact greedy fast path).
- **Project Diamond-Loop (`--loop-adapter`, `--loop-t 1..4`, `--loop-cd hidden`, `--bench-loop`):**
  11 new Volta `SM70` kernels (`kernels_loop_adapter_sm70.asm`) run 80-SM/GPU (`160` SMs dual-GPU)
  persistent cooperative FP16 `v3.1`/`v4.1` loop adapters (`6.56×` faster than 1-SM FP32: `0.98 ms` vs
  `6.44 ms` at `B=1`, `10,000×` dual-GPU barrier stress PASS in `193.30 ms`) plus non-mutating `TreeWY`
  speculative GDN (`<= 2 ULP`), reaching **`99.45–103.86 tok/s`** at `T=2 + DFlash2` (`tau = 4.88–5.08`,
  `384/384` bit-exact across `</think>`), token-ID `<think>`-only `LoopCD-Hidden` immune to quoted
  `"</think>"`, salted `--prefix-cache` isolation, and sandboxed multi-agent tooling in `tools/diamond_loop/`.
- **Continuous Batching (`B=2..16`), `BN=16/32` `TETRIS`, Sarathi, `ReplaySSM`, 72T AVX2 `HGCA-Exact` & `--tp-asym auto`:**
  Volta `BN=16/32` Tensor Core kernels (`kernels_batched_decode_sm70.asm`, `kernels_bn16_fused_sm70.asm`, `kernels_bn32_v2_sm70.asm`, `kernels_batch_top20_sm70.asm`, `kernels_gdn_multislot_v2_sm70.asm`, `kernels_k8v4_attn_ms_sm70.asm`, including PR `#72`'s fused 3-way `V100-FP6` ATT `Q/K/V` `BN=16` kernel, PR `#77`'s batched multi-slot `K8V4` full-attention kernels, PR `#78`'s `regs<=64` 4-CTA/SM FFN SwiGLU + pipelined triple-overlapped GDN multi-slot v2, and PR `#81`'s pipelined double-buffered `BN=32` `V100-FP6` suite + fused `BN=32` FFN SwiGLU + 3-way multi-proj + parallel 2-stage batched Top-20) scale continuous
  batching at `1,147/1,120 MHz` from **`72.75 tok/s` (`B=1` `BN16`) to `918.47 tok/s` `Q8` / `918.29 tok/s` `K8V4` (`B=16`, `17.42–17.43 ms/step`, `16/16` bit-exact)**
  plus Sarathi chunked prefill + decode piggybacking (**`890.57 tok/s` `Q8` [`26.95 ms`, `+26.22%`] / `873.84 tok/s` `K8V4` [`27.47 ms`, `+24.55%`]**, `8/8` bit-exact), `TETRIS`
  uneven draft verification (`17.95 ms` `Q8`, `4/4` bit-exact), and `0.48 ms` `ReplaySSM` rollback, while PR `#81`'s `34×`-faster parallel Top-20 lifts mixed sampled `--serve-slots 4` (`16K`) to **`422.23 tok/s` (`Q8`, `+15.64%`) / `389.30 tok/s` (`K8V4`, `+15.67%`)** and PR `#79`'s 2-pair pipelined 16-warp `I8G64` GEMV (`kernels_i8g64_16w_v2_sm70.asm`) lifts pure `B=1` decode to **`78.52 tok/s`** (`+3.08%`) and `DFlash2` `p0` to **`299.90 tok/s`** (`+1.28%`), paired with
  zero-libc `SYS_clone`+`futex` AVX2 `HGCA-Exact` host-RAM attention (`30.81 GB/s` at 36 physical
  cores) and silicon-lottery asymmetric `TP=2` auto-detection (`r >= 1.030` guard).
- **Mind-Git Rollback Vault (`--nvlink-vault`) & Peer Speculative SASS (`--spec-sass`):**
  Pure-NASM `NVC3B5` Async CE (`0%` SM usage) rollback vaults work in **both** `TP=2` (rank-parallel local HBM2 D2D: `save=466 µs` [`349.7 GB/s`], `restore=474 µs` [`343.8 GB/s`], `16/16 EXACT`) and `--single-card` `TP=1` (peer GPU 1 NVLink vault at `144 GB/s` + optional `--spec-sass` peer shadow judge, legality verifier, and `SYS_clone` SM70 SASS evolver).
- **SM70 Serving & Microarchitecture Upgrades (`kernels_v100_ext_sm70.asm`, `tools/v100_ops_qa_gate.py`, `tools/vfp6_v2_codec.py`):**
  Adds `7` audited SM70 kernels (`k_pr7_top20_merge_sm70`, `FMNMX` `[-65504, 65504]` `DFlash2` tap clamp,
  opt-in `--kv-fp16q` `HMMA.884` FP16-Q FlashDecode reducing Layer-63 `Q8_0_64` error `42.7×` and
  resolving the `K9` `Q8_0_64` `Q`-quantization gap, opt-in `--kv-fp4-nope` asymmetric `Q8-RoPE + FP4-NoPE`
  KV unlocking native **`512K` (`524,288`) context on `2× V100-16GB`**, `--kv-k8v4` asymmetric `Q8 K + centered FP4 V`
  (`−23.5%` KV, `KL=0.000105`, supporting single-stream, `--serve-slots 2..4` [`−256 MiB/GPU` @ `16K`, `425.50` greedy / `389.30` mixed], `--batch-max 2..16` [`918.29 tok/s` @ `B=16` / `873.84` Sarathi], `--bench-joint-spec 4` [`533.06 tok/s`], and Hybrid URC `kv_mode=3` [`5.29×` TTFT], PRs `#74`/`#77`/`#81`), opt-in `--attn-dlsa` latent sparse attention (`128K +30% B=1 / +21.4% DF2`),
  multilingual lossless `--frspec 1bit` `lm_head` shortlist (`−61.1%` draft `lm_head`, `+22%` non-EN vs `64k`),
  bounded `SR_GLOBALTIMERLO` NVLink watchdogs, `FastDivmod`, and full native live inference for `diamond-vfp6-v1`,
  `diamond-vfp6-v2` (`0x4800/-9.0h`), and `diamond-vfp6-v3` (`INT3 g=128` hybrid); `--loop-adapter --kv-fp4-nope`
  rejects fail-closed),
  `FR-Spec` Qwen3.8 special-token pinning (`248044..248076`), live `--bench-v100` silicon self-test,
  standalone zero-CUDA pure-ASM **`--check-hw` / `--bench-sdc`** HBM2 + NVLink P2P + `HMMA.884` thermal-soak & bit-52 fault-injection SDC verifier (`kernels_hw_sdc_sm70.asm`, PR `#75`),
  and `tools/v100_ops_qa_gate.py` (preflight, KLD self-consistency, live SSE gap probe & HF release audit).
- **Zero-GPU Volta `SM70` Functional SASS Emulator, Ampere `SM80`/`SM86` QMD v3.00 & Linux Sandbox Guard:**
  - [`toolchain/emu_sm70.py`](toolchain/emu_sm70.py) independently decodes all **`121,104 / 121,104` SM70 instruction slots** across all `228` NASM ELF `.rodata` kernels (`0` diffs vs `codec.py`) and functionally executes 32-lane Volta warps (`HMMA.884` bit-accurate V100 `(2, 23, 0)` model with `0 / 19,200` mismatches across `F32.F32`/`F16.F16`/`F32.F16` + single-rounded `DFMA`/`FFMA`/`HFMA2` [PR `#68`], bit-exact Volta `MUFU` SFU ROMs across all `7` ops with `0 / 38,654,705,664` mismatches across `2^32 × 9` V100 paths + `FMUL` rounding modes [PR `#71`], `BAR.SYNC`, ITS `BSSY`/`BSYNC`/`WARPSYNC`, FP64, non-FTZ FP16x2, 32-bank SMEM conflict counter, dynamic scoreboard hazard traps, and per-lane uninit/OOB/alignment traps) directly on CPU — backed by an optional strictly offline portable C99 shared-library accelerator (`toolchain/_emu_sm70_fast.c`, `make emu-c`, `0` C in `engine/`, automatic pure-Python fallback via `VOLTASM_EMU_PURE_PY=1` [PR `#73`]).
  - [`toolchain/qmd_ampere.py`](toolchain/qmd_ampere.py) and [`docs/AMPERE_SM80_SM86_PORTING.md`](docs/AMPERE_SM80_SM86_PORTING.md) provide bit-exact Ampere `NVC7C0_QMDV03_00` (`SM80`/`SM86`/`SM87`) and Volta `NVC3C0_QMDV02_02` (`SM70`) pack/unpack builders, hardware `reg_count >= max_gpr + 3` validation, SMEM carveout encoding, zero-CPU-stall `release0`/`release1` PTIMER profiling rings, `warp_esr[15:0]` enum decoding, and minimal NVK `0xC7C0` pushbuffer helpers.
  - [`tools/sandbox_guard.py`](tools/sandbox_guard.py) provides generation-pinned `{pid, pidfd, boot_uuid}` worker ownership with PID-reuse immunity and orphan SHM reclamation, 72-thread-safe circuit-breaker health slots, and declarative Linux `PR_SET_NO_NEW_PRIVS` / `RLIMIT_*` / Landlock LSM / SHA-256 subprocess isolation.
- **`121,104 / 121,104` Strict 128-Bit SM70 Round-Trip (Gated on Every Push):** Every 128-bit
  instruction word across all **`228` kernels** (`1,937,664 B` kernel `.rodata`, `47` kernel modules)
  decodes, prints, re-parses, and re-encodes bit-identically on CPU CI (zero CUDA required),
  matches NVIDIA CUDA `12.9.2` `nvdisasm -b SM70 -hex` 1:1, and passes all three static auditors
  with **`0` illegal opcodes, `0` stall/yield errors, `0` XU barrier reuses, and `0` CFG RAW/WAR
  errors** (zero allowlist).

### Proven on Volta (`SM70`) & Ampere (`SM80`) Silicon

| Workload (`2× Tesla V100-SXM2-16GB`, `TP=2`) | `voltasm` (`V100-FP6-Diamond`) | Peak VRAM / GPU | vs `llama.cpp` (CUDA 12.9) | Quality / Parity |
|---|---:|---:|---:|---|
| **`pp512` Prefill (zero-scratch fused `HMMA.884`)** | **`3,566.18 tok/s`** | `11,812 MiB` (`-2.87 GiB` vs GGUF unified) | **`3.41×`** (`1,045 tok/s`) | **`92.4%`** Dual-V100 `cuBLAS 12.9.2` FP16 ceiling |
| **Pure `B=1` `tg128` (`p0` / `plen=4,061`)** | **`78.52 tok/s`** (`1,147/1,120 MHz`, PR `#79`; `73.53` @ `4,061`) | `11,812 MiB` | **`1.86×`** (`42.22 tok/s`) | `PPL = 4.9542` vs `BF16 4.9444` (`+0.199%`) |
| **Lossless `DFlash2` (`p0`, `--frspec 1bit` / `off`)** | **`299.90 tok/s`** (`1,147/1,120 MHz`, PR `#79`) / `296.94` (`off`) | `12,746` / `12,668 MiB` | **`7.10×`** | `128/128` bit-exact vs `B=1` |
| **Lossless `DFlash2` (`p4` code, `--frspec 64k`)** | **`461.24–489.31 tok/s`** | `12,668 MiB` | **up to `11.6×`** | `128/128` bit-exact vs `B=1` |
| **`256K` Context (`--max-seq 262144 --embed-host`)** | **`292.05 tok/s`** (`plen=4,231..4,277`) | `15,767 MiB` (`617 MiB` margin) | — | Exact needle recall (`63194`) |
| **Live Vision OCR `576×576` (`B=1` / `DFlash2`)** | **`157.91 ms` ViT · `76.80` / `289.07 tok/s`** | `11,814 MiB` (`B=1`) · `0.00 MiB` explicit ViT (`+2 MiB` UVM PTE) | — | `81/81` bit-exact, `0.9999998` cos vs `mmproj-F16` |
| **Live Vision `1080p` (`8,160→2,040`, 1 pass) / `4K`** | **`463.62 ms`** / **`452.35 ms`** (`0.00 ms` cached) | `11,814 MiB` (`+2 MiB` UVM PTE) | — | `96/96` bit-exact across `4K`/`8K`/`256K` |
| **Continuous Batching `B=16` (`BN16`) / Sarathi (`16+8`, `BN32`)** | **`918.47` (`Q8`) / `918.29 tok/s` (`K8V4`)** (`17.42–17.43 ms`) / **`890.57` `Q8` · `873.84` `K8V4`** Sarathi | `14,036` (`Q8`) / `13,780 MiB` (`K8V4`) | **`21.8×`** vs `llama.cpp` `B=1` (`+26.2%` Sarathi) | `16/16` (`B=16`) & `8/8` (Sarathi) bit-exact |
| **Native `Q8_0_64` Long Prefill (`16K` / `32K` FA2)** | **`2,720.8` / `2,214.3 tok/s`** | — | **`5.1×–5.7×`** vs prior `B=8` | `100%` exact (`FP4-NoPE 16K: 2,670 tok/s`) |
| **`128K` Sparse Decode (`--attn-dlsa`, `B=1` / `DF2`)** | **`69.4` / `209.6 tok/s`** | `+24–38 MiB/G` ON | **`+30.0% / +21.4%`** | `188/188` (`100%`) needles exact |
| **Live Concurrent Spec SSE (`--serve-slots 4` `16K`, Greedy / Mixed `T > 0`)** | **`424.51` / `422.23` (`Q8`)** · **`425.50` / `389.30` (`K8V4`)** | `14,145` (`Q8`) / `13,889 MiB` (`K8V4`, `-256 MiB`) | **`+15.6–15.7%`** mixed (PR `#81`) · **`533.06`** `T7_k8v4` | `4/4` greedy & Slot 0 `T=0` bit-exact (`512/512` `T7`) |
| **TP=2 Mind-Git Rollback Vault (`--nvlink-vault 8`, `GDN_ONLY`)** | **`save=466 µs` (`349.7 GB/s`) · `rst=474 µs` (`343.8 GB/s`)** | `12,436 MiB` (`78 MiB/slot`) | `0%` SM tax (`NVC3B5` Async CE) | `16/16 EXACT` (`0x840ac94376125a9e`) |
| **Standalone `1× V100-16GB` (`--single-card`, `Diamond v3` + `DFlash2`)** | **`242.88 tok/s`** (`244.12` peak; **`55.75 tok/s`** `B=1`, PR `#82`) | `15,435` (`14,789` `--embed-host`, `12,994` `B=1`) / `0 MiB` peer | **`4.76×`** vs `v0.1` `S1` (`+10.5%` vs `v0.3`) | `128/128` bit-exact vs `B=1` (`0`-ULP vs `TP=2`) |
| **Live `--serve` + `--prefix-cache` (Cold → Warm Multi-Turn)** | **`276.6 → 174.2 ms` TTFT** (`171.4 ms` turn-edit; `K8V4`: `5.29×`) | `12,670 MiB` (`+0 MiB` ViT) | **`11.74×`** edit hit | Valid SSE thinking + tool calls + OCR + `K8V4` `cold==warm` |
| **Zero-CUDA Hardware SDC Soak (`--check-hw 65`, no model)** | **`34.8 TiB` HBM2 · `1.45 TiB` NVLink · `1,448` HMMA waves** | `12.0 GiB/GPU` (auto-step) | Pure ASM, `0` CUDA | Bit-52 FI self-test PASS, `errors=0` (`TP=2` & `TP=1`) |

*Cross-generation `A100-SXM4-40GB` (`SM80`) real-weight validation:* `0.0` bit-exact E2M3 unpack,
`0` spills, `31.85 dB` SQNR, **`1.94×` `B=1`** (`24.51` vs `47.45 ms`, up to `2.12×` on `ffn_gate_up`)
and **`1.59×` `B=8` Tensor Core** (`30.72` vs `48.78 ms`) vs `cuBLAS FP16`, fitting Qwen3.8-27B on
a single `A100-40GB` (`22.3 GiB` vs `51.7 GiB` BF16 OOM). See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)
for full tables including Unsloth `UD-Q5_K_M.gguf` zero-regression `ABBA` results.

---

## Build & Quickstart

Requirements for CPU build and full static verification: **`nasm`**, **GNU `ld` / `binutils`**,
**`file`**, **`make`**, and **`python3`** (zero C compiler needed to build `./voltasm` or run pure-Python tests, zero `pip`, zero CUDA toolkit; if a C99 compiler is present, `make emu-c` auto-builds the strictly offline emulator accelerator cutting CI from `38m` to `~2m`, with automatic pure-Python fallback when absent).

```bash
# 1. Build static release ELF (./voltasm), QMDv02_02 profiler, and bare-metal examples (-Werror)
make all prof examples

# 2. Verify pure static ELF invariants (0 INTERP, 0 DYNAMIC, GNU_STACK RW, stripped) & ./voltasm --help
make verify-static

# 3. Run unit tests (647 disjoint tests: 167 test-core + 480 strict -W error emu-ci), examples, provenance & 121,104-slot audit
make test-core emu-ci audit-cpu hygiene

# 4. (Optional) Independent CUDA 12.x NVIDIA differential oracle (fails closed if absent)
NVDISASM=/usr/local/cuda-12.9/bin/nvdisasm make audit

# 5. Assemble, disassemble, and verify standalone Volta SM70 SASS on CPU
python3 toolchain/sass.py asm --arch SM70 examples/nvlink_add1_sm70.sass -o build/nvlink.bin
python3 toolchain/sass.py dis --arch SM70 build/nvlink.bin
python3 toolchain/sass.py verify --arch SM70 build/nvlink.bin
```

### Dual Tesla V100 (`TP=2`) Inference

```bash
# 1. Native Hugging Face V100-FP6-Diamond (auto-enables --kv-q8 & native HF BPE tokenizer, 11,812 MiB/GPU)
./voltasm -m Qwen3.8-27B-V100-FP6-Diamond -p "The capital of France is" -n 128

# 2. Diamond + Co-Quantized V100-FP6 DFlash2 Drafter + FR-Spec 64K (peak lossless decode, 12,668 MiB/GPU)
./voltasm -m Qwen3.8-27B-V100-FP6-Diamond \
  --dflash2 Qwen3.8-27B-V100-FP6-Diamond/dflash2 --frspec 64k -p "The capital of France is" -n 128

# 3. Native Zero-VRAM Vision (333 intact FP16/FP32 visual.* tensors + Lossless DFlash2)
./voltasm -m Qwen3.8-27B-V100-FP6-Diamond \
  --dflash2 Qwen3.8-27B-V100-FP6-Diamond/dflash2 \
  --image image.ppm -p "Read every line of text and code in this image verbatim." -n 256

# 4. 256K Long Context on Dual V100-16GB (15,767 MiB/GPU peak, 617 MiB/GPU margin)
./voltasm -m Qwen3.8-27B-V100-FP6-Diamond \
  --max-seq 262144 --kv-q8 --rope-fp64 --embed-host \
  --dflash2 Qwen3.8-27B-V100-FP6-Diamond/dflash2 --frspec 32k --spec auto -p "Summarize:" -n 128

# 5. GGUF Unified / RD32 Compact-Planar + DFlash2 + Standalone mmproj-F16.gguf Vision
./voltasm Qwen3.8-27B-UD-Q5_K_M.gguf --decode-compact \
  --dflash2 Qwen3.8-27B-DFlash2-Q8_0.gguf --mmproj mmproj-F16.gguf \
  --image image.ppm -p "Describe this image." -n 128

# 6. Pure-NASM OpenAI HTTP/SSE Server + DDR4 Hybrid Unified Radix Cache (Hermes/Cursor/Cline)
./voltasm -m Qwen3.8-27B-V100-FP6-Diamond \
  --dflash2 Qwen3.8-27B-V100-FP6-Diamond/dflash2 \
  --serve 127.0.0.1:8080 --prefix-cache 8192

# 7. Continuous Batching (B=1..16 + Sarathi + TETRIS + ReplaySSM) & 72T AVX2 HGCA-Exact Benchmarks
./voltasm -m Qwen3.8-27B-V100-FP6-Diamond \
  --dflash2 Qwen3.8-27B-V100-FP6-Diamond/dflash2 --batch-max 16 --bench-batch
./voltasm -m Qwen3.8-27B-V100-FP6-Diamond --hgca --hgca-threads 36 --bench-hgca

# 8. Project Diamond-Loop: 80-SM Cooperative FP16 Adapters (.dloop|dir|.safetensors) + TreeWY DFlash2
# Note: closed-gate v3.1 loop adapter weights are not uploaded inside MidhatN/Qwen3.8-27B-V100-FP6-Diamond on HF;
# convert upstream sliderforthewin/Looped-Qwen3.8-27B or supply your own .dloop/.safetensors adapter.
./voltasm -m Qwen3.8-27B-V100-FP6-Diamond --loop-adapter v3.1_ckpt_200_fp16.dloop --bench-loop
./voltasm -m Qwen3.8-27B-V100-FP6-Diamond --loop-adapter v3.1_ckpt_200_fp16.dloop \
  --loop-t 2 --loop-cd hidden --loop-omega 0.5 --dflash2 Qwen3.8-27B-V100-FP6-Diamond/dflash2 \
  -p "Solve step by step: 3x + 7 = 28." -n 256
```

---

## Make Targets & CLI Reference

### `Makefile` Targets

| Target | Action |
|---|---|
| `make all` | Builds stripped static ELF `./voltasm` (`-Werror`, `-static -nostdlib --gc-sections -s -z noexecstack`) |
| `make prof` | Builds hardware QMDv02_02 nanosecond profiler ELF `build/voltasm-prof` (`-DPROFILE_QMD`) |
| `make examples` | Builds bare-metal static NVRM/NVLink smoke ELFs `build/test_hello` & `build/test_nvlink` |
| `make verify-static` | Asserts `0 INTERP`, `0 DYNAMIC`, `GNU_STACK RW`, non-empty `.rodata`, stripped ELF & `./voltasm --help` |
| `make test-core` | Runs `167` core unit, runtime, loop, loader, Mind-Git, spec-SASS, auditor & `228`-kernel tests (`17` files), `examples/*.sass` round-trips, and `tests/check_provenance.py` |
| `make emu-c` | Builds optional strictly offline C99 accelerator `toolchain/_emu_sm70_fast.so` for `toolchain/emu_sm70.py` (gracefully falls back to pure Python if `$(CC)` is absent; `0` C in `engine/`) |
| `make emu-ci` | Runs the `480`-test (`47`-file) parallel (`EMU_CI_JOBS`, default up to `4`) strict `-W error` zero-GPU SM70 emulator & upgrade suite (`0` overlap with `test-core` → `647` total disjoint tests) |
| `make audit-cpu` | Zero-CUDA `121,104`-slot SM70 round-trip + all 3 CFG hazard auditors (`--disasm builtin`) |
| `make audit` | Independent CUDA `12.x` `nvdisasm` differential oracle across all 3 auditors (`--disasm nvdisasm`) |
| `make hygiene` | Verifies `LICENSE`/`NOTICE`, zero leaked paths/IPs/secrets, zero CRLF, valid relative doc links |
| `make clean` / `help` | Removes `build/`, `./voltasm`, and `toolchain/_emu_sm70_fast.so`, or prints target summary |

### `toolchain/sass.py` Subcommands

| Command | Description |
|---|---|
| `sass.py asm --arch SM70\|SM86 <in.sass> -o <out.bin>` | Assemble `.sass` source into raw 128-bit little-endian machine words |
| `sass.py dis --arch SM70\|SM86 <in.bin\|in.o> [-o out.sass]` | Losslessly disassemble raw binaries or NASM ELF `.o` `.rodata` into re-assemblable text |
| `sass.py verify --arch SM70\|SM86 <inputs...> [--nvdisasm EXEC] [--json]` | Run strict 128-bit round-trip, optional CUDA `12.x` differential check, and CFG hazard audit |

### `./voltasm` Runtime Flags & Compile-Time Defines

| Flag / Define | Purpose |
|---|---|
| `[-m] <model.gguf\|diamond_dir>` | Auto-detects multi-shard Diamond `v1`/`v2`/`v3` directory, single `.safetensors`, or GGUF model |
| `--single-card` / `--gpu N` | Single-GPU `TP=1` execution (`0`-ULP parity vs `TP=2`, full-width `grid-Y=2` dispatch & `I3G128 v2` kernels in PR `#82`, supports Diamond safetensors `--dflash2 --frspec 1bit` at **`242.88 tok/s`** [`55.75` `B=1`], peer GPUs untouched at `0 MiB`); fits `Diamond v3` on `1× V100-16GB` and `Diamond v2` on `1× V100-32GB` |
| `--nvlink-vault [1..64]` / `--nvlink-vault-full` / `--bench-nvlink-vault` | Pure-NASM `NVC3B5` Async CE Mind-Git rollback vault (`0%` SM usage): rank-parallel local HBM2 in `TP=2` (`466 / 474 µs`, `349.7 / 343.8 GB/s`) or peer GPU 1 NVLink vault in `--single-card` `TP=1`; `--nvlink-vault-full` also snapshots active KV |
| `--spec-swap` / `--bench-spec-swap` / `--spec-sass*` / `--bench-spec-sass` | Double-buffered SM70 arena atomic QMD hot-swap (`--spec-swap`) and `--single-card` `TP=1` + peer GPU 1 shadow judge, legality verifier & `SYS_clone` SM70 SASS evolver (`--spec-sass`, `--spec-sass-tune`, `--spec-sass-fault-step`, `--spec-sass-judge-rate`, `--spec-sass-min-gain`, `--spec-sass-duty`, `--spec-sass-strict-sse`) |
| `-p "prompt"` / `-n N` / `-h` / `--help` | Prompt string, max generated tokens, or print CLI usage and exit `0` |
| `--raw` / `--tokens` / `--prompt-ids <csv>` | Skip chat template wrapping / print raw token IDs / feed comma-separated token IDs |
| `--image <path.ppm>` | Binary PPM (`P6`) input image (repeatable up to 64; replaces `<image>` tags or auto-prepends) |
| `--mmproj <path.gguf>` / `--dump-vision-emb <path>` | Standalone `mmproj-F16.gguf` projector for GGUF / diagnostic dump of `[N_merged, 5120]` FP16 embeddings |
| `--kv-q8` / `--kv-k8v4` / `--kv-fp16` / `--kv-fp16q` / `--kv-fp4-nope` | `Q8_0_64` KV (default ON for Diamond), asymmetric `Q8 K + centered FP4 V` (`−23.5%` KV, `KL=0.000105`, supports `--serve-slots 2..4`, `--batch-max 2..16`, `--prefix-cache` URC `kv_mode=3`), FP16 KV, `HMMA.884` FP16-Q FlashDecode, or `Q8-RoPE + FP4-NoPE` KV (`−41.18%`, `512K` ctx) |
| `--attn-dlsa [path]` / `--attn-dlsa-min-seq N` | Opt-in latent sparse attention via `dlsa_router.safetensors` (default crossover `20K`; `−96%` KV read BW @ `128K`) |
| `--kv-v-center <path>` / `--no-kv-v-center` | Explicit `kv_v_center.safetensors` (`64 KiB` `F32 [16,4,256]`) per-channel `V`-mean centering for `--kv-fp4-nope` and `--kv-k8v4` (auto-loaded from `<model_dir>/kv_v_center.safetensors` when present; fail-closed if corrupt/NaN/Inf), or disable centering |
| `--max-seq N` | Context limit (`512..262144`; up to `524288` with `--kv-fp4-nope`) |
| `--temp F` / `--top-p F` / `--top-k N` / `--presence-penalty F` / `--seed N` | Stochastic sampling & lossless probabilistic `DFlash2` rejection sampling (`temp=0` = 100% bit-exact greedy fast path) |
| `--bench-v100` | Runs live Dual-V100 6-suite verification across all `7` SM70 serving/microarch kernels (deprecated hidden alias: `--bench-pr7`) |
| `--check-hw [sec]` / `--bench-sdc [sec]` / `--check-hw-gb 1..14` | Standalone zero-CUDA, zero-model pure-ASM hardware thermal-soak & SDC verifier (`sec in 1..86400`, default `60`; default `12 GiB/GPU` with auto-step-down): runs mandatory bit-52 FI self-test + sustained HBM2, bidirectional NVLink P2P (`TP=2`), and `HMMA.884` verification (`--single-card [--gpu N]` supported) |
| `--rope-fp64` / `--embed-host` | GPU FP64 modular RoPE (`< 3.1e-7 rad` @ `256K`) / NUMA Node-0 pinned host embeddings (`-1.25 GiB/GPU`) |
| `--dflash2 <df2>` / `--frspec 32k\|64k\|1bit\|1bit-512\|1bit-1k\|off` | Lossless `DFlash2` (`dflash2/` V100-FP6 or `Q8_0.gguf`) + frequency or lossless on-GPU multilingual `1-bit` FWHT `lm_head` shortlist (`1bit` defaults to `1k`) |
| `--df2-retrieve [32k\|16k\|off]` / `--ev-tau\|--no-ev-tau` | Pre-RoPE `int8` Far-KV passage retrieval for `DFlash2` / context-aware lossless dynamic draft truncation |
| `--sam` / `--sam-min-len N` / `--spec auto\|sam` | `M8-SAM` CPU suffix automaton and `Top7LmsCtrl` adaptive NLMS + Beta-Binomial speculative controller |
| `--decode-compact` / `--decode-raw` | GGUF Register-Direct Planar (`RD32`) decode (`-3.80 GiB/GPU`) or unfused reference decode path |
| `--df2-flush-at N` / `--repeat N` / `--turn2 "..."` | Flush speculative draft context at token `N` / multi-run determinism / multi-turn cache validation |
| `--serve [host:port]` / `--serve-slots 1..4` | Pure-NASM OpenAI HTTP/1.1 + SSE server (default `127.0.0.1:8080`) with concurrent greedy and mixed sampled (`T > 0`) joint speculative serving (`1..4` slots) |
| `--api-key <secret>` / `--model-id <name>` / `--max-body-mb N` | Optional Bearer auth (`401`), custom OpenAI model ID string, and max HTTP request body size (`1..256` MiB) |
| `--prefill-think` / `--no-prefill-think` / `--no-think-dfa` / `--no-tool-dfa` | Control `<think>` prefill and streaming `<think>` / `<tool_call>` SSE parsers |
| `--prefix-cache [MiB]` / `--pc-evict-only` | NUMA Node-0 DDR4 `256K` Hybrid Unified Radix Cache + overlapped `NVC3B5` async DMA (up to `121 GiB`); `--pc-evict-only` dumps only on eviction |
| `--batch-max N` / `--bench-batch` / `--bench-joint-spec [2..4]` | Continuous batching slots (`1..16`, `BN=16/32`) / run batching benchmark / run multi-slot joint speculative verify benchmark |
| `--hgca` / `--hgca-threads N` / `--bench-hgca` | Zero-libc AVX2 `HGCA-Exact` host-RAM attention (`1..72` threads, `SYS_clone+futex`) / parity & DDR4 bandwidth benchmark |
| `--tp-asym auto\|off` | Live Dual-V100 HBM2 bandwidth ratio probe (`r >= 1.030` MLP guard; stays symmetric below threshold) |
| `--loop-adapter <path.dloop\|dir>` / `--loop-t 1..4` | Load `.dloop` v3 FP16, raw `.safetensors`, or adapter directory for `T=1..4` looped core passes (`T=1` bit-exact control) |
| `--loop-cd off\|hidden\|logits` / `--loop-omega F` | Token-ID `<think>`-only `LoopCD-Hidden` contrastive decoding (immune to quoted `"</think>"`) |
| `--loop-echolock on\|off` / `--loop-riccati on\|off` / `--loop-chase on\|off` | Runtime stability guards (`EchoLock` metrics, live `K6` Riccati contraction damping at `p>=3`, `CHASE` salt/bench) |
| `--bench-loop` | Runs live Dual-V100 `10,000×` 80-SM barrier stress, 80-SM vs 1-SM A/B, `TreeWY`, `BallotCompact`, and `K4/K5/K6` parity suite |
| `--vision-max-pixels N` / `--vision-max-patches N` | Override smart-resize pixel budget or patch cap (`u32`-saturated, default `8192` patches) |
| `--bench-pp B` `--bench-warm W` `--bench-iters N` | Pure prefill benchmark harness printing per-iteration nanosecond timing and next token |
| `--dump-state <path>` / `--dump-taps <path>` | Binary GDN state (`-DDUMP_GDN_STATE`) or `DFlash2` tap (`-DDUMP_DF2_TAPS`) parity dumps |
| `EXTRA_NASMFLAGS=-DQ23_FUSED_GDN=0` / `-DPROFILE_QMD` | Disable 1-QMD fused 48L GDN ablation (`1` by default) / enable QMDv02_02 profiler (`make prof`) |

---

## Silicon-Verified Volta `SM70` Hardware Laws

Distilled from [`docs/VOLTA_SM70_HARDWARE_LAWS.md`](docs/VOLTA_SM70_HARDWARE_LAWS.md):

1. **Stall/Yield Control Word:** `stall in [12..15]` with `no_yield == 1` (`hi[45] == 1`) is illegal on Volta; stalls `12..15` must clear bit 45 (`CTRL_YLD` / `yield=1`). Barrier index `6` is reserved.
2. **Fixed-Latency Pipeline Floors:** `>= 4c` same-pipe ALU/FP32 & `IMAD.WIDE -> LDG/STG` hi32; `>= 5c` `IADD3 -> FP32`; `>= 6c` `INT <-> IMAD`, `INT -> FP16x2`, `ALU/IMAD/FP32 -> MIO addr`/`SHFL`, `pred -> SEL`; `>= 8c/9c` `HADD2.F32` & FP64 (`DMUL`/`DADD`/`DFMA`); `>= 12c` `ISETP/FSETP/R2P -> @P*/BRA`.
3. **XU/SFU/FP64 Barrier Non-Reuse:** `I2F`, `F2F`, `F2I`, `FRND.F64`, `DMUL`/`DADD`/`DFMA`, `POPC`, and `MUFU.*` run on variable-latency pipes; reassigning a live write barrier before waiting corrupts results across any CFG path.
4. **MIO Address & Source WAR:** Clobbering `LDG`/`LDS` address pairs or `STG`/`STS` address+data bundles (`.64.SYS`/`.128.SYS`) before waiting their scoreboard corrupts in-flight memory operations.
5. **12 KiB `L0I$` Cliff (`768` Slots):** Hot loops stay strictly under `12.00 KiB` (`256×128` `F32.F32`: `9.05–10.39 KiB`; `h884`: `5.05–6.39 KiB`; 1-QMD fused 48L GDN: `736/752` slots).
6. **`HMMA.884` & Non-FTZ `FP6-E2M3` Invariant:** No `IMMA`/`LDSM`/`URZ` on Volta. `HMMA.884.F16.F16` (`h884`) halves accumulators (`128 -> 64` regs, `+105 MHz` under `300 W` TDP); Distance-8 `FP6-E2M3` unpack uses non-FTZ `HMUL2` (`2^14` scale) to preserve all 14 `e=0` subnormals bit-exact.
7. **Unified `0x11` Carveout & Grid Co-Residency:** Uniform `64/64 KiB` SMEM/L1 carveout avoids QMD repartition stalls; `64` regs + `11 KiB` SMEM yields `320` resident CTAs (`>> 96` launched), guaranteeing deadlock-free grid-wide sync.
8. **Dedicated 5-PCE Async CE (`COPY4`):** Omitting `FERMI_CONTEXT_SHARE_A`, binding `GPU_HVASPACE` on TSG, and issuing `NON_PIPELINED` `NVC3B5` DMAs delivers **`138.9 GB/s/dir` bidirectional NVLink at `0%` SM slowdown** — powering both `SP-TP` AllReduces and zero-VRAM double-buffered ViT DDR4 streaming.

---

## Testing & CI

Every push and pull request runs `.github/workflows/ci.yml` on standard GitHub-hosted
**`ubuntu-24.04`** CPU runners (`~3–4 min`, `647` disjoint tests, zero CUDA toolkit, zero GPU):

```bash
make all prof examples verify-static test-core emu-ci audit-cpu hygiene
```

For independent differential verification against NVIDIA's binary decoder, supply a **CUDA
`12.x`** `nvdisasm` binary (`CUDA 13.x` removed `SM70` from `nvdisasm`):

```bash
NVDISASM=/usr/local/cuda-12.9/bin/nvdisasm make test audit
```

See [`docs/TESTS.md`](docs/TESTS.md) for the complete CPU, CUDA `12.x` oracle, Dual-V100 (`SM70`),
and `A100-40GB` (`SM80`) verification matrix.

---

## Repository Layout & Documentation Index

```text
voltasm/
├── .github/workflows/ci.yml   # Zero-CUDA ubuntu-24.04 build, static ELF, 647 tests & 121,104-slot audit
├── Makefile                   # all (./voltasm), prof, examples, verify-static, test-core, emu-c, emu-ci, audit-cpu, audit, hygiene
├── engine/
│   ├── driver/                # Direct Volta GV100 NVRM/UVM 580.x + 5-PCE Async CE (COPY4 / NVC3B5)
│   ├── runtime/               # Minimal zero-libc x86-64 runtime, 256K BPE tokenizer & loop_runtime.inc
│   ├── qwen38/                # Qwen3.8-27B TP=2 & TP=1 (--single-card) engine, Diamond v1/v2/v3, OpenAI server, Vision, CLI
│   └── kernels/               # sass_sm70.inc + 47 kernel modules (228 SM70 kernels, 121,104 slots)
├── tools/                     # pack_diamond_v3_gsq.py, parity_gate.py, v100_ops_qa_gate.py, vfp6_v2_codec.py, sandbox_guard.py & diamond_loop/
├── toolchain/                 # Standalone Python 3 stdlib SM70/SM86 assembler, decoder, SM70 emulator (+ optional C99 offline accelerator), Ampere QMD v3.0 & 3 auditors
├── tests/                     # Toolchain, SM70 emulator, KV V-centering, Ampere QMD, sandbox, Diamond-Loop, server/URC/HGCA/batch/Vision & hygiene gates
├── examples/                  # Standalone .sass kernels + bare-metal Dual-V100 NVRM/NVLink smoke binaries
└── docs/                      # Deep engineering references & CLI recipes (11 focused documents)
```

### Documentation Index

- [`docs/DIAMOND_V1_TO_V3_MANUAL.md`](docs/DIAMOND_V1_TO_V3_MANUAL.md) — Complete, self-contained engineering manual covering Diamond quantization (`v1 → v2 → v3`) and native Volta `SM70` SASS co-design (bit layouts, zero-XU unpacking, `RD32` bijection, selective splicing, 3-stage kernel fusion, `TP=1` single-card mode, hazard laws, 5-layer verification & `NO-GO` archive)
- [`docs/RECIPES.md`](docs/RECIPES.md) — Quick-pick decision table, recommended main `--serve` recipe, and verified CLI playbooks for coding agents, `256K–512K` context (`kv_v_center.safetensors`), ACE/GEPA reasoning, sampled generation, vision, `B=16` batching, GGUF, looping, and diagnostics
- [`docs/ROADMAP_V2.md`](docs/ROADMAP_V2.md) — Historical Diamond v2 / `Qwen4-27B` checkpoint roadmap (`V100-FP6` v2, opt-in D-LSA sparse-attention sidecar, optional open-gate loop adapter, KV compression notes)
- [`docs/VOLTA_SM70_HARDWARE_LAWS.md`](docs/VOLTA_SM70_HARDWARE_LAWS.md) — Silicon-measured GV100 microarchitecture, non-FTZ FP6-E2M3, FP64, NVLink 2.0, and Async CE laws
- [`docs/AMPERE_SM80_SM86_PORTING.md`](docs/AMPERE_SM80_SM86_PORTING.md) — Ampere `SM80`/`SM86`/`SM87` QMD v3.00 (`NVC7C0`), `max_gpr + 3` law, zero-stall PTIMER profiling, `warp_esr[15:0]` enum table & NVK pushbuffer guide
- [`docs/ENCODER_AND_HAZARD_GUARDS.md`](docs/ENCODER_AND_HAZARD_GUARDS.md) — Complete fail-closed error/warning specification for all 3 static auditors
- [`docs/SM70_CONTROL_WORD.md`](docs/SM70_CONTROL_WORD.md) — 128-bit instruction layout, 23-bit scheduling control word, and NASM/`sass.py` polarity map
- [`docs/KERNEL_ARCHITECTURE.md`](docs/KERNEL_ARCHITECTURE.md) — Diamond fused `V100-FP6`/`INT8 g=64`/`INT3 g=128` prefill & decode, OpenAI server, Warm-URC `DFlash2`, async wire-TTFT, sampling, `BN=16/32` batching, `HGCA-Exact`, Vision, and 47-module (`228`-kernel) inventory
- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — Dual-V100 (`SM70`) Text + Vision + `256K` benchmarks, `A100-40GB` (`SM80`) real-weight proof, Held-Out Quality Eval, and reproduction commands
- [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md) — Driver ABI scope, CUDA 13 `SM70` note, ECC-off disclosure, Vision UVM PTE metadata, and rejected negative results
- [`docs/TESTS.md`](docs/TESTS.md) — CPU CI, CUDA `12.x` oracle, and Dual-V100 silicon verification suites
- [`toolchain/README.md`](toolchain/README.md) · [`examples/README.md`](examples/README.md) · [`CHANGELOG.md`](CHANGELOG.md)

---

## License & Upstream Attribution

`voltasm` is released under the [MIT License](LICENSE) (`Copyright (c) 2026 Midhat Nashar`).

Portions of the zero-libc x86-64 host runtime, initial NVRM skeleton, and multi-architecture
SASS toolchain originate from [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm)
(base commit `cb3d23c`, MIT License). See [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)
for the preserved upstream MIT license text and [`NOTICE`](NOTICE) for exact file-by-file provenance.
