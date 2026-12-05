# Silicon Benchmarks & Reproduction Methodology

All performance figures below were measured on real **Dual NVIDIA Tesla V100-SXM2-16GB**
hardware (`GV100` / `SM70`, `TP=2`) running **`Qwen3.8-27B-UD-Q5_K_M.gguf`** (and
`Qwen3.8-27B-DFlash2-Q8_0.gguf` for lossless speculative decoding).

---

## Hardware & Measurement Disclosure

- **GPUs:** `2× NVIDIA Tesla V100-SXM2-16GB` (`GV100` / `SM70`, 80 SMs each, 6-link NVLink 2.0 `NV6`)
- **Driver:** Proprietary NVIDIA Linux driver `580.196.07` (offline CUDA `12.9.2` `nvdisasm` used strictly for static verification and `cuBLAS 12.9.2` ceiling measurement — never linked into `voltasm`)
- **Power & Memory Clocks:** `300 W` VBIOS TDP cap per GPU; ECC disabled; HBM2 clocks `1,147 / 1,174 MHz` (`2,322.2 GB/s` measured read-only aggregate across both GPUs; stock-ECC V100s scale proportionally with HBM2 bandwidth — see [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md))
- **Dual-V100 `cuBLAS 12.9.2` FP16→FP32 Pure-GEMM `pp512` Ceiling:** **`132.60 ms` (`3,861.3 tok/s`)** (pure projection GEMMs only, excluding attention, GDN recurrence, norms, and NVLink AllReduces)
- **Methodology:** **6-sample thermally-balanced `ABBA`** interleaved trials after an explicit idle-hardware preflight (`0%` GPU util, `0 MiB` VRAM used, `0` competing compute processes, `0` thermal or power throttle flags, `0` new kernel Xids).

---

## Release Progression (`v0.2.0` → `v0.3.0` → `v0.4.0`)

| Workload (`Qwen3.8-27B-UD-Q5_K_M.gguf`) | `v0.2.0` Unified + Compact Base (`#140`) | `v0.3.0` `RD32` + `61/64` Fused FFN (`40f8df0`) | **`v0.4.0` + 1-QMD Fused 48L GDN (`5fd0920`)** | Gain vs `v0.2.0` | Peak VRAM / GPU |
|---|---:|---:|---:|---:|---:|
| **`pp512` prefill (default unified)** | `3,484.3 tok/s` (`146.95 ms`) | `3,481.6 tok/s` (`147.06 ms`) | **`3,483.6 tok/s` (`146.98 ms`)** | `-0.02%` (parity; `90.2%` cuBLAS ceil) | `14,753 MiB` |
| **`pp512` prefill (`--decode-compact`)** | `2,868.2 tok/s` (`178.51 ms`) | `2,874.9 tok/s` (`178.09 ms`) | **`2,885.2 tok/s` (`177.46 ms`)** | **`+0.59%` (`-1.05 ms`)** | `10,866 MiB` |
| **Pure `B=1` `tg128` (`--decode-compact`, `p0_france_raw`)** | `57.28 tok/s` | `73.48 tok/s` | **`75.47 tok/s`** | **`+31.76%` (`1.32×`)** | `10,866 MiB` |
| **Pure `B=1` `plen=4061` (`--decode-compact`)** | `54.27 tok/s` | `69.81 tok/s` | **`71.60 tok/s`** | **`+31.93%` (`1.32×`)** | `10,866 MiB` |
| **Lossless `--dflash2` `tg128` (`p0_france_raw`, `τ=4.88`)** | `224.11 tok/s` | `285.81 tok/s` | **`291.32 tok/s`** | **`+29.99%` (`1.30×`)** | `11,972 MiB` |
| **Lossless `--dflash2` `tg128` (`p4_code_raw`, `τ=7.53`)** | `~340 tok/s` | `434.80 tok/s` | **`441.14 tok/s`** | **`+29.7%` (`1.30×`)** | `11,972 MiB` |
| **Lossless `--dflash2` (`plen=3361`, `τ=8.00`)** | — | — | **`421.95 tok/s`** | — | `11,972 MiB` |
| **Lossless `--dflash2` (`plen=4061`, `τ=7.75`)** | — | — | **`398.38 tok/s`** | — | `11,972 MiB` |

*Note:* Independent thermally-balanced runs on `5fd0920` fall within `±0.5%` variance (for example `291.32–292.32 tok/s` on `p0_france_raw` with `draft = 2.26 ms/step, verify = 14.55 ms/step`, and `441.14–442.57 tok/s` on `p4_code_raw` with `draft = 2.28 ms/step, verify = 14.68 ms/step`).

---

## Cross-Engine Comparison (Same Dual-V100 Box, Same GGUF)

| Engine | `pp512` Prefill | Pure `B=1` `tg128` | Lossless Speculative `tg128` | Runtime Dependencies |
|---|---:|---:|---:|---|
| **`voltasm` (default unified)** | **`3,483.6 tok/s`** (`90.2%` cuBLAS) | — | — | **Zero** (`2.3 MiB` static ELF) |
| **`voltasm --decode-compact`** | **`2,885.2 tok/s`** (`74.7%` cuBLAS) | **`75.47 tok/s`** | **`291.32–441.14 tok/s`** (`--dflash2`) | **Zero** (`2.3 MiB` static ELF) |
| `llama.cpp` (CUDA 12.9) | `1,045 tok/s` | `42.22 tok/s` | — | CUDA runtime + `cuBLAS` + `libc` |
| `ik_llama.cpp` | `487 tok/s` | `39.7 tok/s` | — | CUDA runtime + `cuBLAS` + `libc` |
| **`voltasm` Speedup vs `llama.cpp`** | **`3.33×`** *(unified)* / **`2.76×`** *(compact)* | **`1.79×`** | **`6.90× – 10.45×`** | — |
| **`voltasm` Speedup vs `ik_llama.cpp`** | **`7.15×`** *(unified)* | **`1.90×`** | **`7.34× – 11.11×`** | — |

---

## Exact Lossless Correctness & Determinism

- **Exact greedy token-for-token parity:** `9/9` prompts (`B=1 == DFlash2 == unfused baseline`),
  `14/14` prompt-length boundaries (`B=1..9`), `--decode-raw`, default unified mode
  (`--decode-compact` OFF), `-DQ23_FUSED_GDN=0` ablation build, and `--turn2` multi-turn runs.
- **Binary GDN state determinism:** `--dump-state` (enabled with `EXTRA_NASMFLAGS=-DDUMP_GDN_STATE`) produces **`0` differing bits** across the
  entire **`156.9 MiB`** binary GDN recurrent state between repeated runs (`Run1 == Run2`).

---

## Reproduction Commands

```bash
# Build release binary and hardware QMDv02_02 nanosecond profiler
make clean && make all prof

# 1. Peak prefill benchmark (default unified mode, 14,753 MiB/GPU)
./build/asm-llm-qwen38 Qwen3.8-27B-UD-Q5_K_M.gguf --bench-pp 512 --bench-warm 2 --bench-iters 6

# 2. Compact-planar prefill + pure B=1 decode (-3.80 GiB/GPU -> 10,866 MiB/GPU)
./build/asm-llm-qwen38 Qwen3.8-27B-UD-Q5_K_M.gguf --decode-compact --bench-pp 512 --bench-warm 2 --bench-iters 6
./build/asm-llm-qwen38 Qwen3.8-27B-UD-Q5_K_M.gguf --decode-compact --raw -p "The capital of France is" -n 128

# 3. Lossless DFlash2 speculative decoding (11,972 MiB/GPU)
./build/asm-llm-qwen38 Qwen3.8-27B-UD-Q5_K_M.gguf --decode-compact --dflash2 Qwen3.8-27B-DFlash2-Q8_0.gguf --raw -p "The capital of France is" -n 128

# 4. Hardware QMDv02_02 per-stage timing breakdown
./build/asm-llm-qwen38-prof Qwen3.8-27B-UD-Q5_K_M.gguf --decode-compact --raw -p "The capital of France is" -n 128

# 5. Deterministic binary GDN state dump (156.9 MiB bit-for-bit verification; requires -DDUMP_GDN_STATE)
make clean && make all EXTRA_NASMFLAGS=-DDUMP_GDN_STATE
./build/asm-llm-qwen38 Qwen3.8-27B-UD-Q5_K_M.gguf --decode-compact --dump-state run1.bin -p "The capital of France is" -n 16
./build/asm-llm-qwen38 Qwen3.8-27B-UD-Q5_K_M.gguf --decode-compact --dump-state run2.bin -p "The capital of France is" -n 16
cmp run1.bin run2.bin
```
