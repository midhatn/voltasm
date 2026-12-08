# voltasm

**Pure x86-64 NASM + hand-assembled NVIDIA Volta (`SM70` / `GV100`) SASS multimodal inference engine for Qwen3.8-27B (`TP=2`) and fail-closed `SM70`/`SM86` SASS verifier — zero C/C++, zero `libc`, zero `libcuda.so`, zero `cuBLAS`, zero `NCCL`, zero `nvcc`/`ptxas`.**

**[`Recipes & Playbook →`](docs/RECIPES.md) · [`Volta SM70 Hardware Laws →`](docs/VOLTA_SM70_HARDWARE_LAWS.md) · [`Encoder & Hazard Guards →`](docs/ENCODER_AND_HAZARD_GUARDS.md) · [`Kernel Architecture →`](docs/KERNEL_ARCHITECTURE.md) · [`Benchmarks →`](docs/BENCHMARKS.md)**

---

### Recommended Main Recipe (`~306–489 tok/s`, `43–52 ms` Warm TTFT, `12.7 GiB/GPU`, Lossless)

```bash
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond \
  --dflash2 ./Qwen3.8-27B-V100-FP6-Diamond/dflash2 --frspec 64k \
  --max-seq 8192 --prefix-cache 4096 --serve 127.0.0.1:8080
```

*Includes OpenAI HTTP/SSE streaming, thinking/tool-call parsing, lossless `DFlash2`, DDR4 prefix caching, and zero-VRAM `333`-tensor Vision. See **[`docs/RECIPES.md`](docs/RECIPES.md)** for all use-case recipes (`512K` context with `kv_v_center.safetensors`, coding agents, ACE/GEPA reasoning, sampled generation, batching, GGUF, and diagnostics).*

---

## What voltasm Does

`voltasm` builds a **`2.26 MiB` (`2,372,536 B`)** statically linked Linux x86-64 ELF64 multimodal
inference engine and OpenAI-compatible HTTP/SSE server (`./voltasm`) directly from pure NASM
assembly using **only `nasm` and `ld`**.
It talks directly to `/dev/nvidiactl`, `/dev/nvidia0`, `/dev/nvidia1`, and `/dev/nvidia-uvm`
via raw Linux syscalls, drives Dual Tesla V100 GPUs over NVLink 2.0 + dedicated 5-PCE Async
Copy Engines (`COPY4` / `NVC3B5`), and dispatches **`183` hand-assembled Volta `SM70` SASS
kernels** (`129,328` instruction slots, `1.973 MiB` kernel `.rodata`, `65.8%` of `3.00 MiB`
`PROG_ARENA_BYTES` leaving `1.027 MiB` free) via hardware `QMDv02_02`
`DEPENDENT_QMD` graphs — paired with a zero-dependency Python 3 stdlib SASS assembler, decoder,
and 3-layer static hazard auditor.

### Highlights

- **Native `V100-FP6-Diamond` (`.safetensors`) & `INT8 g=64` Runtime:** Directly loads multi-shard
  Hugging Face [`MidhatN/Qwen3.8-27B-V100-FP6-Diamond`](https://huggingface.co/MidhatN/Qwen3.8-27B-V100-FP6-Diamond)
  checkpoints (Distance-8 `{s, m0}` non-FTZ `FP6-E2M3` bitplanes + `INT8 g=64` sensitive projections
  + native `vocab.json`/`merges.txt` BPE tokenizer) with zero GGUF conversion — designed for pre-FP8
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
  Four new Volta `BN=16/32` Tensor Core kernels (`kernels_batched_decode_sm70.asm`) scale continuous
  batching from **`68.58 tok/s` (`B=1`) to `543.19 tok/s` (`B=16`, `7.92×`, `16/16` bit-exact)**
  plus Sarathi chunked prefill + decode piggybacking (`543.11 tok/s`, `8/8` bit-exact), `TETRIS`
  uneven draft verification (`4/4` bit-exact), and `0.49 ms` `ReplaySSM` rollback, paired with
  zero-libc `SYS_clone`+`futex` AVX2 `HGCA-Exact` host-RAM attention (`30.81 GB/s` at 36 physical
  cores) and silicon-lottery asymmetric `TP=2` auto-detection (`r >= 1.030` guard).
- **SM70 Serving & Microarchitecture Upgrades (`kernels_v100_ext_sm70.asm`, `tools/v100_ops_qa_gate.py`, `tools/vfp6_v2_codec.py`):**
  Adds `7` audited SM70 kernels (`k_pr7_top20_merge_sm70`, `FMNMX` `[-65504, 65504]` `DFlash2` tap clamp,
  opt-in `--kv-fp16q` `HMMA.884` FP16-Q FlashDecode reducing Layer-63 `Q8_0_64` error `42.7×` and
  resolving the `K9` `Q8_0_64` `Q`-quantization gap, opt-in `--kv-fp4-nope` asymmetric `Q8-RoPE + FP4-NoPE`
  KV unlocking native **`512K` (`524,288`) context on `2× V100-16GB`**, `FastDivmod`, and opt-in
  `diamond-vfp6-v2` `0x4800` scale-shifted codec; `v0.8.1` rejects `diamond-vfp6-v2` on normal inference
  launch (`--bench-v100` unpack self-test only) and rejects `--loop-adapter --kv-fp4-nope` fail-closed),
  `FR-Spec` Qwen3.8 special-token pinning (`248044..248076`), live `--bench-v100` silicon self-test,
  and `tools/v100_ops_qa_gate.py` (preflight, KLD self-consistency, live SSE gap probe & HF release audit).
- **Zero-GPU Volta `SM70` Functional SASS Emulator, Ampere `SM80`/`SM86` QMD v3.00 & Linux Sandbox Guard:**
  - [`toolchain/emu_sm70.py`](toolchain/emu_sm70.py) independently decodes all **`129,328 / 129,328` SM70 instruction slots** across all `183` NASM ELF `.rodata` kernels (`0` diffs vs `codec.py`) and functionally executes 32-lane Volta warps (`HMMA.884`, `BAR.SYNC`, ITS `BSSY`/`BSYNC`/`WARPSYNC`, FP64, non-FTZ FP16x2, 32-bank SMEM conflict counter, dynamic scoreboard hazard traps, and per-lane uninit/OOB/alignment traps) directly on CPU.
  - [`toolchain/qmd_ampere.py`](toolchain/qmd_ampere.py) and [`docs/AMPERE_SM80_SM86_PORTING.md`](docs/AMPERE_SM80_SM86_PORTING.md) provide bit-exact Ampere `NVC7C0_QMDV03_00` (`SM80`/`SM86`/`SM87`) and Volta `NVC3C0_QMDV02_02` (`SM70`) pack/unpack builders, hardware `reg_count >= max_gpr + 3` validation, SMEM carveout encoding, zero-CPU-stall `release0`/`release1` PTIMER profiling rings, `warp_esr[15:0]` enum decoding, and minimal NVK `0xC7C0` pushbuffer helpers.
  - [`tools/sandbox_guard.py`](tools/sandbox_guard.py) provides generation-pinned `{pid, pidfd, boot_uuid}` worker ownership with PID-reuse immunity and orphan SHM reclamation, 72-thread-safe circuit-breaker health slots, and declarative Linux `PR_SET_NO_NEW_PRIVS` / `RLIMIT_*` / Landlock LSM / SHA-256 subprocess isolation.
- **`129,328 / 129,328` Strict 128-Bit SM70 Round-Trip (Gated on Every Push):** Every 128-bit
  instruction word across all **`183` kernels** (`2,069,248 B` kernel `.rodata`, `29` kernel modules)
  decodes, prints, re-parses, and re-encodes bit-identically on CPU CI (zero CUDA required),
  matches NVIDIA CUDA `12.9.2` `nvdisasm -b SM70 -hex` 1:1, and passes all three static auditors
  with **`0` illegal opcodes, `0` stall/yield errors, `0` XU barrier reuses, and `0` CFG RAW/WAR
  errors**.

### Proven on Volta (`SM70`) & Ampere (`SM80`) Silicon

| Workload (`2× Tesla V100-SXM2-16GB`, `TP=2`) | `voltasm` (`V100-FP6-Diamond`) | Peak VRAM / GPU | vs `llama.cpp` (CUDA 12.9) | Quality / Parity |
|---|---:|---:|---:|---|
| **`pp512` Prefill (zero-scratch fused `HMMA.884`)** | **`3,566.18 tok/s`** | `11,812 MiB` (`-2.87 GiB` vs GGUF unified) | **`3.41×`** (`1,045 tok/s`) | **`92.4%`** Dual-V100 `cuBLAS 12.9.2` FP16 ceiling |
| **Pure `B=1` `tg128` (`p0` / `plen=4,061`)** | **`77.45 tok/s`** (`73.53` @ `4,061`) | `11,812 MiB` | **`1.83×`** (`42.22 tok/s`) | `PPL = 4.9542` vs `BF16 4.9444` (`+0.199%`) |
| **Lossless `DFlash2` (`p0`, `--frspec off`)** | **`296.94 tok/s`** | `12,668 MiB` | **`7.03×`** | `128/128` bit-exact vs `B=1` |
| **Lossless `DFlash2` (`p4` code, `--frspec 64k`)** | **`461.24–489.31 tok/s`** | `12,668 MiB` | **up to `11.6×`** | `128/128` bit-exact vs `B=1` |
| **`256K` Context (`--max-seq 262144 --embed-host`)** | **`292.05 tok/s`** (`plen=4,231..4,277`) | `15,767 MiB` (`617 MiB` margin) | — | Exact needle recall (`63194`) |
| **Live Vision OCR `576×576` (`B=1` / `DFlash2`)** | **`157.91 ms` ViT · `76.80` / `289.07 tok/s`** | `11,814 MiB` (`B=1`) · `0.00 MiB` explicit ViT (`+2 MiB` UVM PTE) | — | `81/81` bit-exact, `0.9999998` cos vs `mmproj-F16` |
| **Live Vision `1080p` (`8,160→2,040`, 1 pass) / `4K`** | **`463.62 ms`** / **`452.35 ms`** (`0.00 ms` cached) | `11,814 MiB` (`+2 MiB` UVM PTE) | — | `96/96` bit-exact across `4K`/`8K`/`256K` |
| **Continuous Batching `B=16` (`BN16`) / Sarathi (`16+8`, `BN32`)** | **`543.19 tok/s`** / **`543.11 tok/s`** | `14,892 MiB` (`+2,224 MiB` for `B_max=16`) | **`7.92×`** vs `B=1` | `16/16` (`B=16`) & `8/8` (Sarathi) bit-exact |
| **Live `--serve` + `--prefix-cache` (Cold → Warm Multi-Turn)** | **`276.6 → 174.2 ms` TTFT** (`27.21 ms` `NVC3B5` restore) | `12,670 MiB` (`+0 MiB` ViT) | — | `89.8%` cached (`473/527`), valid SSE thinking + tool calls + OCR |

*Cross-generation `A100-SXM4-40GB` (`SM80`) real-weight validation:* `0.0` bit-exact E2M3 unpack,
`0` spills, `31.85 dB` SQNR, **`1.94×` `B=1`** (`24.51` vs `47.45 ms`, up to `2.12×` on `ffn_gate_up`)
and **`1.59×` `B=8` Tensor Core** (`30.72` vs `48.78 ms`) vs `cuBLAS FP16`, fitting Qwen3.8-27B on
a single `A100-40GB` (`22.3 GiB` vs `51.7 GiB` BF16 OOM). See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)
for full tables including Unsloth `UD-Q5_K_M.gguf` zero-regression `ABBA` results.

---

## Build & Quickstart

Requirements for CPU build and full static verification: **`nasm`**, **GNU `ld` / `binutils`**,
**`file`**, **`make`**, and **`python3`** (zero C compiler, zero `pip`, zero CUDA toolkit).

```bash
# 1. Build static release ELF (./voltasm), QMDv02_02 profiler, and bare-metal examples (-Werror)
make all prof examples

# 2. Verify pure static ELF invariants (0 INTERP, 0 DYNAMIC, GNU_STACK RW, stripped) & ./voltasm --help
make verify-static

# 3. Run unit tests (160 tests incl. SM70 emulator, KV V-centering, Ampere QMD v3.0, sandbox guard, sampler, Warm-URC DF2, Diamond-Loop, server, URC, Vision, HGCA & batching), examples, provenance & 129,328-slot audit
make test emu-ci audit-cpu hygiene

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
| `make test` | Runs `160` unit/emulator/V-centering/QMD/sandbox/sampler/upgrades/loop/server/URC/HGCA/batch/tokenizer/auditor/183-kernel tests, `examples/*.sass` round-trips, and `tests/check_provenance.py` |
| `make emu-ci` | Runs the `86`-test strict `-W error` suite (`test_emu_sm70`, `test_qmd_ampere`, `test_sandbox_guard`, `test_sampler_x86`, `test_v100_ext_upgrades`, `test_kv_value_centering`; `0` skipped) |
| `make audit-cpu` | Zero-CUDA `129,328`-slot SM70 round-trip + all 3 CFG hazard auditors (`--disasm builtin`) |
| `make audit` | Independent CUDA `12.x` `nvdisasm` differential oracle across all 3 auditors (`--disasm nvdisasm`) |
| `make hygiene` | Verifies `LICENSE`/`NOTICE`, zero leaked paths/IPs/secrets, zero CRLF, valid relative doc links |
| `make clean` / `help` | Removes `build/` and `./voltasm`, or prints target summary |

### `toolchain/sass.py` Subcommands

| Command | Description |
|---|---|
| `sass.py asm --arch SM70\|SM86 <in.sass> -o <out.bin>` | Assemble `.sass` source into raw 128-bit little-endian machine words |
| `sass.py dis --arch SM70\|SM86 <in.bin\|in.o> [-o out.sass]` | Losslessly disassemble raw binaries or NASM ELF `.o` `.rodata` into re-assemblable text |
| `sass.py verify --arch SM70\|SM86 <inputs...> [--nvdisasm EXEC] [--json]` | Run strict 128-bit round-trip, optional CUDA `12.x` differential check, and CFG hazard audit |

### `./voltasm` Runtime Flags & Compile-Time Defines

| Flag / Define | Purpose |
|---|---|
| `[-m] <model.gguf\|diamond_dir>` | Auto-detects multi-shard `V100-FP6-Diamond` directory, single `.safetensors`, or GGUF model |
| `-p "prompt"` / `-n N` / `-h` / `--help` | Prompt string, max generated tokens, or print CLI usage and exit `0` |
| `--raw` / `--tokens` / `--prompt-ids <csv>` | Skip chat template wrapping / print raw token IDs / feed comma-separated token IDs |
| `--image <path.ppm>` | Binary PPM (`P6`) input image (repeatable up to 64; replaces `<image>` tags or auto-prepends) |
| `--mmproj <path.gguf>` / `--dump-vision-emb <path>` | Standalone `mmproj-F16.gguf` projector for GGUF / diagnostic dump of `[N_merged, 5120]` FP16 embeddings |
| `--kv-q8` / `--kv-fp16` / `--kv-fp16q` / `--kv-fp4-nope` | `Q8_0_64` KV + `IDP4A` (default ON for Diamond), FP16 KV, `HMMA.884` FP16-Q FlashDecode (`42.7×` lower `K9` error), or asymmetric `Q8-RoPE + FP4-NoPE` KV (`-41.18%` KV VRAM) |
| `--kv-v-center <path>` / `--no-kv-v-center` | Explicit `kv_v_center.safetensors` (`64 KiB` `F32 [16,4,256]`) per-channel `V`-mean centering for `--kv-fp4-nope` (auto-loaded from `<model_dir>/kv_v_center.safetensors` when present; fail-closed if corrupt/NaN/Inf), or disable centering |
| `--max-seq N` | Context limit (`512..262144`; up to `524288` with `--kv-fp4-nope`) |
| `--temp F` / `--top-p F` / `--top-k N` / `--presence-penalty F` / `--seed N` | Stochastic sampling & lossless probabilistic `DFlash2` rejection sampling (`temp=0` = 100% bit-exact greedy fast path) |
| `--bench-v100` | Runs live Dual-V100 6-suite verification across all `7` SM70 serving/microarch kernels (deprecated hidden alias: `--bench-pr7`) |
| `--rope-fp64` / `--embed-host` | GPU FP64 modular RoPE (`< 3.1e-7 rad` @ `256K`) / NUMA Node-0 pinned host embeddings (`-1.25 GiB/GPU`) |
| `--dflash2 <df2>` / `--frspec 32k\|64k\|off` | Lossless `DFlash2` (`dflash2/` V100-FP6, `dflash2_fp8/` FP8-E4M3, or `Q8_0.gguf`) + nested FR-Spec cutoff |
| `--sam` / `--sam-min-len N` / `--spec auto\|sam` | `M8-SAM` CPU suffix automaton and `Top7LmsCtrl` adaptive NLMS + Beta-Binomial speculative controller |
| `--decode-compact` / `--decode-raw` | GGUF Register-Direct Planar (`RD32`) decode (`-3.80 GiB/GPU`) or unfused reference decode path |
| `--df2-flush-at N` / `--repeat N` / `--turn2 "..."` | Flush speculative draft context at token `N` / multi-run determinism / multi-turn cache validation |
| `--serve [host:port]` | Pure-NASM OpenAI HTTP/1.1 + SSE server (default `127.0.0.1:8080`): `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health` |
| `--api-key <secret>` / `--model-id <name>` / `--max-body-mb N` | Optional Bearer auth (`401`), custom OpenAI model ID string, and max HTTP request body size (`1..256` MiB) |
| `--prefill-think` / `--no-prefill-think` / `--no-think-dfa` / `--no-tool-dfa` | Control `<think>` prefill and streaming `<think>` / `<tool_call>` SSE parsers |
| `--prefix-cache [MiB]` | NUMA Node-0 DDR4 `256K` Hybrid Unified Radix Cache + layer-wise overlapped `NVC3B5` async DMA (up to `121 GiB`) |
| `--batch-max N` / `--bench-batch` | Continuous batching slots (`1..16`, `BN=16/32` `TETRIS` + Sarathi + `ReplaySSM`) / run full batching benchmark suite |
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
**`ubuntu-24.04`** CPU runners (`~2–3 min`, zero CUDA toolkit, zero GPU):

```bash
make all prof examples verify-static test emu-ci audit-cpu hygiene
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
├── .github/workflows/ci.yml   # Zero-CUDA ubuntu-24.04 build, static ELF, test & 129,328-slot audit
├── Makefile                   # all (./voltasm), prof, examples, verify-static, test, emu-ci, audit-cpu, audit, hygiene
├── engine/
│   ├── driver/                # Direct Volta GV100 NVRM/UVM 580.x + 5-PCE Async CE (COPY4 / NVC3B5)
│   ├── runtime/               # Minimal zero-libc x86-64 runtime, 256K BPE tokenizer & loop_runtime.inc
│   ├── qwen38/                # Qwen3.8-27B TP=2 engine, Diamond-Loop, OpenAI server, sampler, Warm-URC DF2, async TTFT, Vision, CLI
│   └── kernels/               # sass_sm70.inc + 29 kernel modules (183 SM70 kernels, 129,328 slots)
├── tools/                     # v100_ops_qa_gate.py, vfp6_v2_codec.py, sandbox_guard.py & diamond_loop/
├── toolchain/                 # Standalone Python 3 stdlib SM70/SM86 assembler, decoder, SM70 emulator, Ampere QMD v3.0 & 3 auditors
├── tests/                     # Toolchain, SM70 emulator, KV V-centering, Ampere QMD, sandbox, Diamond-Loop, server/URC/HGCA/batch/Vision & hygiene gates
├── examples/                  # Standalone .sass kernels + bare-metal Dual-V100 NVRM/NVLink smoke binaries
└── docs/                      # Deep engineering references & CLI recipes (11 focused documents)
```

### Documentation Index

- [`docs/DIAMOND_V1_TO_V3_MANUAL.md`](docs/DIAMOND_V1_TO_V3_MANUAL.md) — Complete, self-contained engineering manual covering Diamond quantization (`v1 → v2 → v3`) and native Volta `SM70` SASS co-design (bit layouts, zero-XU unpacking, `RD32` bijection, selective splicing, 3-stage kernel fusion, `TP=1` single-card mode, hazard laws, 5-layer verification & `NO-GO` archive)
- [`docs/RECIPES.md`](docs/RECIPES.md) — Quick-pick decision table, recommended main `--serve` recipe, and verified CLI playbooks for coding agents, `256K–512K` context (`kv_v_center.safetensors`), ACE/GEPA reasoning, sampled generation, vision, `B=16` batching, GGUF, looping, and diagnostics
- [`docs/ROADMAP_V2.md`](docs/ROADMAP_V2.md) — Future Hugging Face Diamond v2 / `Qwen4-27B` model checkpoint roadmap (`V100-FP6` v2 re-quant, opt-in D-LSA sparse-attention sidecar, optional open-gate loop adapter, optional in-attention KV/token compression upgrade)

- [`docs/VOLTA_SM70_HARDWARE_LAWS.md`](docs/VOLTA_SM70_HARDWARE_LAWS.md) — Silicon-measured GV100 microarchitecture, non-FTZ FP6-E2M3, FP64, NVLink 2.0, and Async CE laws
- [`docs/AMPERE_SM80_SM86_PORTING.md`](docs/AMPERE_SM80_SM86_PORTING.md) — Ampere `SM80`/`SM86`/`SM87` QMD v3.00 (`NVC7C0`), `max_gpr + 3` law, zero-stall PTIMER profiling, `warp_esr[15:0]` enum table & NVK pushbuffer guide
- [`docs/ENCODER_AND_HAZARD_GUARDS.md`](docs/ENCODER_AND_HAZARD_GUARDS.md) — Complete fail-closed error/warning specification for all 3 static auditors
- [`docs/SM70_CONTROL_WORD.md`](docs/SM70_CONTROL_WORD.md) — 128-bit instruction layout, 23-bit scheduling control word, and NASM/`sass.py` polarity map
- [`docs/KERNEL_ARCHITECTURE.md`](docs/KERNEL_ARCHITECTURE.md) — Diamond fused `V100-FP6`/`INT8 g=64` prefill & decode, OpenAI server, Warm-URC `DFlash2`, async wire-TTFT, sampling, `BN=16/32` batching, `HGCA-Exact`, Vision, and 29-module inventory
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
