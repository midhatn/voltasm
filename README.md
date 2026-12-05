# voltasm

**Pure x86-64 NASM + hand-assembled NVIDIA Volta (`SM70` / `GV100`) SASS inference engine for Qwen3.8-27B (`TP=2`) and fail-closed SM70/SM86/SM89 SASS verifier — zero C/C++, zero `libc`, zero `libcuda.so`, zero `cuBLAS`, zero `NCCL`, zero `nvcc`/`ptxas`.**

**[`Volta SM70 Hardware Laws →`](docs/VOLTA_SM70_HARDWARE_LAWS.md) · [`Encoder & Hazard Guards →`](docs/ENCODER_AND_HAZARD_GUARDS.md) · [`Kernel Architecture →`](docs/KERNEL_ARCHITECTURE.md) · [`Benchmarks →`](docs/BENCHMARKS.md)**

---

## What voltasm Does

`voltasm` builds a **`2.3 MiB` (`2,351,120 B`)** statically linked Linux x86-64 ELF64 inference
engine (`build/asm-llm-qwen38`) directly from pure NASM assembly using **only `nasm` and `ld`**.
It talks directly to `/dev/nvidiactl`, `/dev/nvidia0`, `/dev/nvidia1`, and `/dev/nvidia-uvm`
via raw Linux syscalls, drives Dual Tesla V100 GPUs over NVLink 2.0 + dedicated 5-PCE Async
Copy Engines (`COPY4` / `NVC3B5`), and dispatches **`181` hand-assembled Volta `SM70` SASS
kernels** via hardware `QMDv02_02` `DEPENDENT_QMD` graphs — paired with a zero-dependency
Python 3 stdlib SM70/SM86/SM89 SASS assembler, decoder, and 3-layer static hazard auditor.

### Proven on Volta Silicon

- **`141,808 / 141,808` strict 128-bit SM70 round-trip (gated on every push):** Every 128-bit
  instruction word across all **`181` kernels** (`2,268,928 B` `.rodata`, `25` kernel modules)
  decodes, prints, re-parses, and re-encodes bit-identically on CPU CI (zero CUDA required),
  matches NVIDIA CUDA `12.9.2` `nvdisasm -b SM70 -hex` 1:1, and passes all three static
  auditors with **`0` illegal opcodes, `0` stall/yield errors, `0` XU barrier reuses, and `0`
  CFG RAW/WAR errors**.
- **Up to `10.45×` `llama.cpp` decode & `90.2%` of Dual-V100 `cuBLAS 12.9.2` FP16→FP32 Pure-GEMM
  ceiling** on `2× Tesla V100-SXM2-16GB` (`Qwen3.8-27B-UD-Q5_K_M.gguf`, 6-sample thermally-balanced
  `ABBA`, `100%` lossless greedy parity across `9/9` prompts, `14/14` `B=1..9` boundaries, and
  `0` differing bits across `156.9 MiB` binary GDN state):

| Workload (`2× Tesla V100-SXM2-16GB`, `TP=2`) | `voltasm` | Peak VRAM / GPU | vs `llama.cpp` (CUDA 12.9) | vs `cuBLAS 12.9.2` / `ik_llama.cpp` |
|---|---:|---:|---:|---:|
| **`pp512` prefill (default unified)** | **`3,483.6 tok/s`** (`146.98 ms`) | `14,753 MiB` | **`3.33×`** (`1,045 tok/s`) | **`90.2%`** cuBLAS ceil / **`7.15×`** `ik_llama.cpp` |
| **`pp512` prefill (`--decode-compact`)** | **`2,885.2 tok/s`** (`177.46 ms`) | `10,866 MiB` (`-3.80 GiB`) | **`2.76×`** | **`74.7%`** cuBLAS ceil |
| **Pure `B=1` `tg128` (`--decode-compact`)** | **`75.47 tok/s`** (`71.60` @ `4061`) | `10,866 MiB` | **`1.79×`** (`42.22 tok/s`) | **`1.90×`** `ik_llama.cpp` (`39.7 tok/s`) |
| **Lossless `--dflash2 --decode-compact` (`p0`, `τ=4.88`)** | **`291.32 tok/s`** | `11,972 MiB` | **`6.90×`** | `100%` exact greedy parity |
| **Lossless `--dflash2 --decode-compact` (`p4` code, `τ=7.53`)** | **`441.14 tok/s`** | `11,972 MiB` | **`10.45×`** | `100%` exact greedy parity (`421.95` @ `3361`, `398.38` @ `4061`) |

- **Fail-closed safety:** Three independent static auditors (`toolchain/sass.py`,
  `toolchain/audit_sass_sm70.py`, `toolchain/check_raw_sm70.py`) hard-fail on illegal Volta
  stall/yield (`stall>=12 && no_yield==1`), reserved barrier index `6`, misaligned
  `.64.SYS`/`.128.SYS` register bundles, XU/SFU write-barrier reuse, cross-pipe fixed-latency
  RAW floors (`4c/5c/6c/8–9c/12c`), and full-CFG MIO address/source WAR clobbers.

---

## Build & Quickstart

Requirements for CPU build and full static verification: **`nasm`**, **GNU `ld` / `binutils`**,
**`file`**, **`make`**, and **`python3`** (zero C compiler, zero `pip`, zero CUDA toolkit).

```bash
# 1. Build static release ELF, QMDv02_02 profiler, and bare-metal NVRM/NVLink examples (-Werror)
make all prof examples

# 2. Verify pure static ELF invariants (0 INTERP, 0 DYNAMIC, GNU_STACK RW, stripped)
make verify-static

# 3. Run unit tests (41 tests), .sass example round-trips, provenance pins, and 141,808-slot SM70 audit
make test audit-cpu hygiene

# 4. (Optional) Independent CUDA 12.x NVIDIA differential oracle (fails closed if absent)
NVDISASM=/usr/local/cuda-12.9/bin/nvdisasm make audit

# 5. Assemble, disassemble, and verify standalone Volta SM70 SASS on CPU
python3 toolchain/sass.py asm --arch SM70 examples/nvlink_add1_sm70.sass -o build/nvlink.bin
python3 toolchain/sass.py dis --arch SM70 build/nvlink.bin
python3 toolchain/sass.py verify --arch SM70 build/nvlink.bin
```

### Dual Tesla V100 (`TP=2`) Inference

```bash
# Peak prefill (default unified mode, 14,753 MiB/GPU)
./build/asm-llm-qwen38 Qwen3.8-27B-UD-Q5_K_M.gguf -p "The capital of France is" -n 128

# Register-Direct Planar (RD32) + 61/64 Fused FFN + 1-QMD Fused 48L GDN (-3.80 GiB/GPU -> 10,866 MiB/GPU)
./build/asm-llm-qwen38 Qwen3.8-27B-UD-Q5_K_M.gguf --decode-compact -p "The capital of France is" -n 128

# Lossless DFlash2 parallel block-diffusion speculative decoding (11,972 MiB/GPU)
./build/asm-llm-qwen38 Qwen3.8-27B-UD-Q5_K_M.gguf --decode-compact --dflash2 Qwen3.8-27B-DFlash2-Q8_0.gguf -p "The capital of France is" -n 128
```

---

## Make Targets & CLI Reference

### `Makefile` Targets

| Target | Action |
|---|---|
| `make all` | Builds stripped static ELF `build/asm-llm-qwen38` (`-Werror`, `-static -nostdlib --gc-sections -s -z noexecstack`) |
| `make prof` | Builds hardware QMDv02_02 nanosecond profiler ELF `build/asm-llm-qwen38-prof` (`-DPROFILE_QMD`) |
| `make examples` | Builds bare-metal static NVRM/NVLink smoke ELFs `build/test_hello` & `build/test_nvlink` |
| `make verify-static` | Asserts `0 INTERP`, `0 DYNAMIC`, `GNU_STACK RW`, non-empty `.rodata`, stripped x86-64 ELF |
| `make test` | Runs `41` unit/negative auditor tests, `examples/*.sass` round-trips, and `tests/check_provenance.py` |
| `make audit-cpu` | Zero-CUDA `141,808`-slot SM70 round-trip + all 3 CFG hazard auditors (`--disasm builtin`) |
| `make audit` | Independent CUDA `12.x` `nvdisasm` differential oracle across all 3 auditors (`--disasm nvdisasm`) |
| `make hygiene` | Verifies `LICENSE`/`NOTICE`, zero leaked paths/IPs/secrets, zero CRLF, valid relative doc links |
| `make clean` / `help` | Removes `build/` or prints target summary |

### `toolchain/sass.py` Subcommands

| Command | Description |
|---|---|
| `sass.py asm --arch SM70\|SM86\|SM89 <in.sass> -o <out.bin>` | Assemble `.sass` source into raw 128-bit little-endian machine words |
| `sass.py dis --arch SM70\|SM86\|SM89 <in.bin\|in.o> [-o out.sass]` | Losslessly disassemble raw binaries or NASM ELF `.o` `.rodata` into re-assemblable text |
| `sass.py verify --arch SM70\|SM86\|SM89 <inputs...> [--nvdisasm EXEC] [--json]` | Run strict 128-bit round-trip, optional CUDA `12.x` differential check, and CFG hazard audit |

### `asm-llm-qwen38` Runtime Flags & Compile-Time Defines

| Flag / Define | Purpose |
|---|---|
| `-p "prompt"` / `-n N` | Prompt string and max generated tokens |
| `--raw` / `--tokens` | Skip chat template wrapping / print raw token IDs |
| `--decode-compact` | Enable Register-Direct Planar (`RD32`) decode & `61/64` fused SwiGLU FFN (`-3.80 GiB/GPU` VRAM) |
| `--decode-raw` | Force unfused reference decode path for parity validation |
| `--dflash2 <df2.gguf>` | Enable lossless 5-layer `TP=2` `DFlash2` block-diffusion speculative decoding (8 tokens/step) |
| `--df2-flush-at N` | Flush speculative draft context at token `N` and continue seamlessly in pure `B=1` |
| `--bench-pp B` `--bench-warm W` `--bench-iters N` | Pure prefill benchmark harness printing per-iteration nanosecond timing and next token |
| `--repeat N` / `--turn2 "prompt2"` | Multi-run determinism loop / second-turn prompt for multi-turn cache-flush validation |
| `--dump-state <path>` *(requires `-DDUMP_GDN_STATE`)* | Dump full `156.9 MiB` binary GDN state for bit-exact diffs (`EXTRA_NASMFLAGS=-DDUMP_GDN_STATE`) |
| `--dump-taps <path>` *(requires `-DDUMP_DF2_TAPS`)* | Dump intermediate layer taps for `DFlash2` parity (`EXTRA_NASMFLAGS=-DDUMP_DF2_TAPS`) |
| `EXTRA_NASMFLAGS=-DQ23_FUSED_GDN=0` | Compile-time ablation disabling the 1-QMD fused 48-layer GDN micro-megakernel (`1` by default) |
| `-DPROFILE_QMD` (`make prof`) | Compile-time flag enabling QMDv02_02 4W nanosecond stage profiling |

---

## Silicon-Verified Volta `SM70` Hardware Laws

Distilled from [`docs/VOLTA_SM70_HARDWARE_LAWS.md`](docs/VOLTA_SM70_HARDWARE_LAWS.md):

1. **Stall/Yield Control Word:** `stall in [12..15]` with `no_yield == 1` (`hi[45] == 1`) is illegal on Volta; stalls `12..15` must clear bit 45 (`CTRL_YLD` / `yield=1`). Barrier index `6` is reserved.
2. **Fixed-Latency Pipeline Floors:** `>= 4c` same-pipe ALU/FP32 & `IMAD.WIDE -> LDG/STG` hi32; `>= 5c` `IADD3 -> FP32`; `>= 6c` `INT <-> IMAD`, `INT -> FP16x2`, `ALU/IMAD/FP32 -> MIO addr`/`SHFL`, `pred -> SEL`; `>= 8c/9c` `HADD2.F32` (vs `6c` on `SM86`); `>= 12c` `ISETP/FSETP/R2P -> @P*/BRA`.
3. **XU/SFU Barrier Non-Reuse:** `I2F`, `F2F.F16.F32`, `F2I.NTZ`, `POPC`, and `MUFU.*` run on variable-latency pipes; reassigning a live write barrier before waiting corrupts results across any CFG path.
4. **MIO Address & Source WAR:** Clobbering `LDG`/`LDS` address pairs or `STG`/`STS` address+data bundles (`.64.SYS`/`.128.SYS`) before waiting their scoreboard corrupts in-flight memory operations.
5. **12 KiB L0I$ Cliff (`768` Slots):** Hot loops stay strictly under `12.00 KiB` (`256×128` `F32.F32`: `9.05–10.39 KiB`; `h884`: `5.05–6.39 KiB`; 1-QMD fused 48L GDN: `736/752` slots).
6. **`HMMA.884` & `h884` TDP Lift:** No `IMMA`/`LDSM`/`URZ` on Volta. `HMMA.884.F16.F16` (`h884`) halves accumulators (`128 -> 64` regs), lifting sustained GPC clock **`+105 MHz`** under `300 W` TDP; warp-lane bijection `w_row(l)` enables zero-W-SMEM `RD32` decode.
7. **Unified `0x11` Carveout & Grid Co-Residency:** Uniform `64/64 KiB` SMEM/L1 carveout avoids QMD repartition stalls; `64` regs + `11 KiB` SMEM yields `320` resident CTAs (`>> 96` launched), guaranteeing deadlock-free grid-wide sync.
8. **Dedicated 5-PCE Async CE (`COPY4`):** Omitting `FERMI_CONTEXT_SHARE_A`, binding `GPU_HVASPACE` on TSG, and issuing `NON_PIPELINED` `NVC3B5` DMAs delivers **`138.9 GB/s/dir` bidirectional NVLink at `0%` SM slowdown**.

---

## Testing & CI

Every push and pull request runs `.github/workflows/ci.yml` on standard GitHub-hosted
**`ubuntu-24.04`** CPU runners (`< 45 s`, zero CUDA toolkit, zero GPU):

```bash
make all prof examples verify-static test audit-cpu hygiene
```

For independent differential verification against NVIDIA's binary decoder, supply a **CUDA
`12.x`** `nvdisasm` binary (`CUDA 13.x` removed `SM70` from `nvdisasm`):

```bash
NVDISASM=/usr/local/cuda-12.9/bin/nvdisasm make test audit
```

See [`docs/TESTS.md`](docs/TESTS.md) for the complete CPU, CUDA `12.x` oracle, and Dual-V100
silicon verification matrix.

---

## Repository Layout & Documentation Index

```text
voltasm/
├── .github/workflows/ci.yml   # Zero-CUDA ubuntu-24.04 build, static ELF, test & 141,808-slot audit
├── Makefile                   # all, prof, examples, verify-static, test, audit-cpu, audit, hygiene
├── engine/
│   ├── driver/                # Direct Volta GV100 NVRM/UVM 580.x + 5-PCE Async CE (COPY4 / NVC3B5)
│   ├── runtime/               # Minimal zero-libc x86-64 host runtime + GGUF/BPE tokenizer
│   ├── qwen38/                # Qwen3.8-27B TP=2 QMDv02_02 graph engine, GGUF loaders, DFlash2, CLI
│   └── kernels/               # sass_sm70.inc + 25 kernel modules (181 SM70 kernels, 141,808 slots)
├── toolchain/                 # Standalone Python 3 stdlib SM70/SM86/SM89 assembler, decoder & 3 auditors
├── tests/                     # Toolchain tests, negative SM70 auditor tests, provenance, ELF & hygiene gates
├── examples/                  # Standalone .sass kernels + bare-metal Dual-V100 NVRM/NVLink smoke binaries
└── docs/                      # Deep engineering references (7 focused documents)
```

### Documentation Index

- [`docs/VOLTA_SM70_HARDWARE_LAWS.md`](docs/VOLTA_SM70_HARDWARE_LAWS.md) — All 9 silicon-measured GV100 microarchitecture, NVLink 2.0, and Async CE laws
- [`docs/ENCODER_AND_HAZARD_GUARDS.md`](docs/ENCODER_AND_HAZARD_GUARDS.md) — Complete fail-closed error/warning specification for all 3 static auditors
- [`docs/SM70_CONTROL_WORD.md`](docs/SM70_CONTROL_WORD.md) — 128-bit instruction layout, 23-bit scheduling control word, and NASM/`sass.py` polarity map
- [`docs/KERNEL_ARCHITECTURE.md`](docs/KERNEL_ARCHITECTURE.md) — Prefill `h884`, `RD32` decode, `61/64` fused FFN, 1-QMD fused 48L GDN, `DFlash2`, and 25-module inventory
- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — Hardware disclosure, 6-sample `ABBA` methodology, release progression, and `llama.cpp`/`cuBLAS` tables
- [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md) — Driver ABI scope, CUDA 13 `SM70` note, ECC-off disclosure, open diagnostics, and rejected negative results
- [`docs/TESTS.md`](docs/TESTS.md) — CPU CI, CUDA `12.x` oracle, and Dual-V100 silicon verification suites
- [`toolchain/README.md`](toolchain/README.md) · [`examples/README.md`](examples/README.md) · [`CHANGELOG.md`](CHANGELOG.md)

---

## License & Upstream Attribution

`voltasm` is released under the [MIT License](LICENSE) (`Copyright (c) 2026 Midhat Nashar`).

Portions of the zero-libc x86-64 host runtime, initial NVRM skeleton, and `SM86`/`SM89`
SASS toolchain originate from [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm)
(base commit `cb3d23c`, MIT License). See [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)
for the preserved upstream MIT license text and [`NOTICE`](NOTICE) for exact file-by-file provenance.
