# Testing & Verification Matrix

`voltasm` separates verification into three explicit tiers:
1. **Tier 1 — Zero-CUDA CPU CI** (runs on every push in GitHub Actions `ubuntu-24.04` in `< 45s`)
2. **Tier 2 — Optional CUDA `12.x` Independent Differential Oracle** (CPU-only, requires CUDA `12.x` `nvdisasm`)
3. **Tier 3 — Dual Tesla V100 (`GV100`) Silicon Verification** (real hardware parity, determinism, and `ABBA` timing)

---

## Tier 1 — Zero-CUDA CPU CI (`make all prof examples verify-static test audit-cpu hygiene`)

| Suite / Command | Scope | Pass Criterion |
|---|---|---|
| `make all prof examples` | Assembles all `47` engine NASM files + `2` bare-metal examples (`-Werror`) and links `build/asm-llm-qwen38` (`2,351,120 B`), `build/asm-llm-qwen38-prof` (`2,356,664 B`), `build/test_hello` (`14,688 B`), `build/test_nvlink` (`14,752 B`) | `0` warnings, `0` link errors |
| `make verify-static` (`tests/verify_static_elf.sh`) | Inspects all `4` ELFs with `file` and `readelf` | `ELF64 x86-64`, statically linked, stripped, `0` `PT_INTERP`, `0` `PT_DYNAMIC`, `GNU_STACK RW` (never `RWE`), non-empty `.rodata` |
| `tests/test_toolchain.py` (`16` tests) | 128-bit golden words, labels, FP32 hex bit-patterns, memory offsets, `SM70`/`SM86`/`SM89` arch gates, control round-trip, malformed input rejection, CLI round-trip, XU barrier reuse, CFG merge/back-edge, LSU RAW/WAR, Volta `.64.SYS`/`.128.SYS`/`.128.STRONG.SYS` bundle alignment & `HMMA.884` latency (`test_volta_sm70_wide_lsu_and_hmma_hazards`), tensor latency & bank notes | `15` passed + `1` skipped (`test_nvidia_every_form` when `NVDISASM` unset) |
| `tests/test_auditors_sm70.py` (`25` tests) | **Synthetic negative & boundary tests** proving `--disasm builtin` genuinely catches every fault in `audit_sass_sm70.py` (illegal opcode, `stall>=12 && yield=0`, `HADD2.F32 <8c`, `IADD3->FP32 <5c`, `IMAD.WIDE->LDG/STG <4c`, straight-line & loop XU barrier reuse, linked `.rodata` mismatch) and `check_raw_sm70.py` (`<4c` ALU, `<6c` INT<->IMAD / IMAD->INT / INT->FP16x2 / MIO addr / ALU->SHFL, `<9c` `HADD2.F32`, `<12c` ISETP & R2P pred->BRA, `<6c` pred->SEL, back-edge RAW, `LDG` hi32 & `LDS` addr WAR, `STG.E.128.SYS` & `STS.64` upper-bundle WAR), `--disasm auto` & mock-`nvdisasm` backend tests, non-executable `NVDISASM` fail-closed tests, unstripped ELF rejection test (`verify_static_elf.sh`), and SM70 example 3-auditor check | `25 / 25` passed (`0` warnings under `python3 -W error`) |
| `examples/*.sass` CLI round-trips | `sass.py asm` + `dis` + `verify` on `examples/hello.sass` (`SM89`, `8` slots), `examples/nvlink_add1_sm70.sass` (`SM70`, `20` slots), and `examples/hmma_884_sm70.sass` (`SM70`, `20` slots) | `0` errors, `0` warnings, `0` notes |
| `tests/check_provenance.py` | Validates `toolchain/PROVENANCE.json` against `toolchain/isa.py` (SHA-256 + `158` SM70 / `188` total forms), all `25` kernel `.asm` modules (`181` `global k_*`), and built `build/kernels_all_q38.o` (`141,808` slots, `2,268,928 B` `.rodata`, exact `.rodata` SHA-256) | Exact match across all hashes and counts |
| `make audit-cpu` | Runs `sass.py verify --arch SM70`, `audit_sass_sm70.py --disasm builtin`, and `check_raw_sm70.py --disasm builtin` over all `181` kernels / `141,808` slots | **`141,808 / 141,808`** bit-exact round-trip, **`0` errors** across all 3 auditors |
| `make hygiene` (`tests/check_hygiene.py`) | Checks `LICENSE` (both copyright holders), `NOTICE` (`alesha-pro/llm.asm @ cb3d23c`), zero private IPs / local paths / secrets, zero CRLF, zero opaque roadmap labels in prose, and validates every relative doc link | `0` hygiene violations |

---

## Tier 2 — Optional CUDA `12.x` Independent Differential Oracle

When a CUDA `12.x` `nvdisasm` binary (for example CUDA `12.9.2`) is available:

```bash
# Exercises test_nvidia_every_form across all 188 forms (SM70, SM86, SM89) -> 16/16 toolchain tests
NVDISASM=/usr/local/cuda-12.9/bin/nvdisasm make test

# Byte-exact nvdisasm -b SM70 -hex differential check + independent nvdisasm audit across all 141,808 slots
NVDISASM=/usr/local/cuda-12.9/bin/nvdisasm make audit
```

Both `audit_sass_sm70.py --disasm nvdisasm` and `check_raw_sm70.py --disasm nvdisasm` fail
closed if `NVDISASM` / `nvdisasm` is missing.

---

## Tier 3 — Dual Tesla V100 (`GV100`) Silicon Verification

On a Dual Tesla V100-SXM2-16GB host with proprietary NVIDIA `580.x` drivers:

1. **Bare-metal NVRM & NVLink smoke tests:** `./build/test_hello` (1-GPU DMA + `DEPENDENT_QMD`)
   and `./build/test_nvlink` (Dual-V100 NVLink 2.0 P2P & coherent AllReduce).
2. **Exact greedy lossless parity:** `9/9` prompts (`B=1 == DFlash2 == unfused baseline`),
   `14/14` prompt-length boundaries (`B=1..9`), `--decode-raw`, default unified mode
   (`--decode-compact` OFF), `--turn2 "prompt2"` multi-turn sessions, `--repeat 3`, and ablation build
   `EXTRA_NASMFLAGS=-DQ23_FUSED_GDN=0`.
3. **Bitwise state determinism:** `--dump-state` (built with `EXTRA_NASMFLAGS=-DDUMP_GDN_STATE`) produces `0` differing bits across the
   `156.9 MiB` binary GDN recurrent state between consecutive runs (`Run1 == Run2`).
4. **Idle-GPU `ABBA` benchmark gate:** 6-sample thermally-balanced `ABBA` timing with `0%`
   pre-run util, `0 MiB` pre-run VRAM, `0` thermal/power slowdowns, and `0` new Xids.
