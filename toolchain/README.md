# Standalone Volta `SM70` / Ampere `SM86` SASS Toolchain

Zero-dependency Python 3 standard-library assembler, lossless 128-bit disassembler,
and three-layer static hazard auditor targeting NVIDIA Volta (`SM70` / `GV100`) alongside
Ampere (`SM86`).

- **Zero external packages:** pure Python 3 stdlib (`nasm` and GNU `binutils` only when auditing `.o` ELF images).
- **Zero CUDA required for CI:** `toolchain/sass.py`, `toolchain/audit_sass_sm70.py --disasm builtin`, and `toolchain/check_raw_sm70.py --disasm builtin` verify all **`204` kernels / `110,176` instruction slots / `1,762,816` bytes** directly on CPU.
- **Optional independent NVIDIA oracle:** pass `--nvdisasm /path/to/cuda-12.x/bin/nvdisasm` (or `--disasm nvdisasm`) to require byte-exact agreement against NVIDIA's CUDA `12.x` `nvdisasm -b SM70 -hex` (note: CUDA `13.x` dropped `SM70` support from `nvdisasm`).

## ISA Coverage (Pinned in [`PROVENANCE.json`](PROVENANCE.json))

| Architecture | Forms | Notes |
|---|---:|---|
| **Volta `SM70`** | **168** | `91` shared + `77` SM70-only (`HMMA.884.F32.F32`, `HMMA.884.F16.F16`, `.SYS`/`.GPU`/`.EF`/`.CONSTANT`/`.STRONG` LSU, `MEMBAR.ALL.{SYS,GPU}`, `ERRBAR`, `CCTL.IVALL`, `WARPSYNC`, `BAR.SYNC.DEFER_BLOCKING`, `CS2R SRZ`/`SR_GLOBALTIMERLO`, `P2R`/`R2P`, `IADD3` carry/neg, `ATOMG.E.ADD.STRONG.GPU`, `SHFL.IDX`/`PRMT`, `F2I.TRUNC.NTZ`, FP64 `I2F.F64.U32`/`DMUL`/`FRND.F64`/`DADD`/`DFMA`/`F2F.F32.F64`) |
| Ampere `SM86` | 117 | `91` shared + `26` Ampere (`IMMA.16832`, `HMMA.16816`, `LDSM`, `I2FP`, `I2IP`, `F2FP`, `IMNMX`, `.64` global addressing) |
| **Total unique forms** | **198** | Enforced by `tests/check_provenance.py` (`isa.py` SHA-256 pinned) |

## Files

| File | Role |
|---|---|
| [`isa.py`](isa.py) | Declarative 128-bit instruction forms, bitfields, architecture gates |
| [`codec.py`](codec.py) | Two-pass `.sass` text assembler and lossless 128-bit binary decoder (`Control` + `Instruction`) |
| [`hazards.py`](hazards.py) | CFG fixpoint scoreboard/barrier analyzer, `.64.SYS`/`.128.SYS` & FP64 bundle validator, XU barrier reuse checker, tensor latency & bank advisory diagnostics |
| [`images.py`](images.py) | Raw `.bin` and NASM ELF `.o` `.rodata` kernel-table reader |
| [`sass.py`](sass.py) | CLI entrypoint (`asm`, `dis`, `verify`, `--arch SM70|SM86`, `--nvdisasm`, `--json`) |
| [`audit_sass_sm70.py`](audit_sass_sm70.py) | Volta `.rodata` linked-ELF completeness, opcode/stall legality, XU barrier reuse, `HADD2.F32 <8c`, `IADD3->FP32 <5c`, `IMAD.WIDE->LDG/STG <4c`, and adjacent `LDG/LDS(wr<6,stall<2)->HADD2.F32/HFMA2/HMUL2` wait auditor (`--disasm {auto,nvdisasm,builtin}`) |
| [`check_raw_sm70.py`](check_raw_sm70.py) | Volta full-CFG fixed-latency RAW auditor (`4c/6c/9c/12c` incl. FP64 `DMUL`/`DADD`/`DFMA`) and full-CFG fixpoint MIO `LDG`/`LDS`/`STG`/`STS` address & source WAR auditor (`--disasm {auto,nvdisasm,builtin}`) |
| [`emu_sm70.py`](emu_sm70.py) | Zero-GPU 32-lane Volta `SM70` functional SASS warp emulator, independent decoder & ELF64 `.rodata` loader |
| [`qmd_ampere.py`](qmd_ampere.py) | Bit-exact Ampere `NVC7C0_QMDV03_00` (`SM80`/`SM86`/`SM87`) & Volta `NVC3C0_QMDV02_02` builder, PTIMER ring, `warp_esr` enum & NVK pushbuffer helpers |
| [`PROVENANCE.json`](PROVENANCE.json) | Machine-verified counts and SHA-256 hashes for `isa.py` and the 204-kernel `.rodata` image |

## CLI Usage

```bash
# Assemble and disassemble a Volta SM70 kernel
python3 toolchain/sass.py asm --arch SM70 examples/nvlink_add1_sm70.sass -o build/nvlink.bin
python3 toolchain/sass.py dis --arch SM70 build/nvlink.bin

# Strict 128-bit round-trip + CFG scoreboard audit on CPU (zero CUDA)
python3 toolchain/sass.py verify --arch SM70 build/kernels_all_q38.o
python3 toolchain/audit_sass_sm70.py --disasm builtin build/kernels_all_q38.o voltasm
python3 toolchain/check_raw_sm70.py --disasm builtin build/kernels_all_q38.o

# Optional CUDA 12.x independent differential oracle (fails closed if missing)
NVDISASM=/usr/local/cuda-12.9/bin/nvdisasm make audit
```

See [`docs/ENCODER_AND_HAZARD_GUARDS.md`](../docs/ENCODER_AND_HAZARD_GUARDS.md) for the complete error/warning specification and [`docs/SM70_CONTROL_WORD.md`](../docs/SM70_CONTROL_WORD.md) for the 128-bit instruction and 23-bit scheduling control-word bit layout.
