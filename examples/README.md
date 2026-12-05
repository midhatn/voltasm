# Examples

`examples/` is organized into two tiers:

1. **Standalone `.sass` kernels** — assembled, disassembled, and verified strictly on CPU via `toolchain/sass.py` (zero CUDA toolkit and zero GPU required).
2. **Bare-metal Volta `GV100` NVRM/NVLink hardware smoke tests** — pure-NASM Linux-static ELF64 binaries (`build/test_hello`, `build/test_nvlink`) that open `/dev/nvidiactl`, `/dev/nvidia0`, `/dev/nvidia1`, and `/dev/nvidia-uvm` directly with zero `libc` and zero `libcuda.so`.

## Tier 1 — Standalone `.sass` Kernels (CPU-Runnable)

| File | Arch | What It Demonstrates | Slots |
|---|---|---|---:|
| [`hello.sass`](hello.sass) | `SM86` / `SM89` | Baseline Ampere/Ada thread-indexed `3 * tid.x + addend` store using `S2R`, `IMAD`, and 64-bit `STG.E` | 8 |
| [`nvlink_add1_sm70.sass`](nvlink_add1_sm70.sass) | `SM70` | Volta `LDG.E.128.SYS` + 4-lane FP32 `+1.0` + `STG.E.128.SYS` + CTA-wide `MEMBAR.ALL.SYS; BAR.SYNC` + thread-0 NVLink release (`ERRBAR; STG.E.STRONG.SYS`) | 20 |
| [`hmma_884_sm70.sass`](hmma_884_sm70.sass) | `SM70` | Volta aligned 64-bit `CS2R R(2k), SRZ` zeroing, `LDS.64` fragment loads, 4-step `HMMA.884.F32.F32` and 2-step `HMMA.884.F16.F16`, and non-overlapping per-lane `STS.64` writeback | 20 |

Assemble, disassemble, and audit any `.sass` example on CPU:

```bash
python3 toolchain/sass.py asm --arch SM70 examples/nvlink_add1_sm70.sass -o build/nvlink_add1_sm70.bin
python3 toolchain/sass.py dis --arch SM70 build/nvlink_add1_sm70.bin
python3 toolchain/sass.py verify --arch SM70 build/nvlink_add1_sm70.bin

python3 toolchain/sass.py asm --arch SM70 examples/hmma_884_sm70.sass -o build/hmma_884_sm70.bin
python3 toolchain/sass.py dis --arch SM70 build/hmma_884_sm70.bin
python3 toolchain/sass.py verify --arch SM70 build/hmma_884_sm70.bin
```

Both SM70 examples pass all three static auditors (`sass.py verify`, `audit_sass_sm70.py`, and `check_raw_sm70.py`) with `0` errors and `0` warnings.

## Tier 2 — Bare-Metal Volta NVRM & NVLink Smoke Tests (Dual Tesla V100)

| File | Binary | Size | What It Verifies on Real GV100 Silicon |
|---|---|---:|---|
| [`test_hello.asm`](test_hello.asm) | `build/test_hello` | `15 KiB` | Direct NVRM/UVM `580.x` init, HBM2 + host allocation, `VOLTA_DMA_COPY_A` H2D/D2H copy, and `QMDv02_02` `DEPENDENT_QMD` compute launch on GPU 0 |
| [`test_nvlink.asm`](test_nvlink.asm) | `build/test_nvlink` | `15 KiB` | Dual-V100 NVLink 2.0 P2P fabric setup (`NV503B_ALLOC_PARAMETERS`), cross-GPU peer mapping, and `MEMBAR.ALL.SYS; ERRBAR; STG.E.STRONG.SYS` / `LDG.E.STRONG.SYS; CCTL.IVALL` coherent AllReduce |

Build both static binaries anywhere (no GPU or CUDA needed) and run on a Volta host with proprietary NVIDIA `580.x` driver:

```bash
make examples verify-static
./build/test_hello
./build/test_nvlink
```
