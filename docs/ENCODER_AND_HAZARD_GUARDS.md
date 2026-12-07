# Encoder & Static Hazard Guards

`voltasm` follows a **fail-closed** verification posture across three independent static layers.
No malformed instruction encoding, illegal Volta control word, off-grid register bundle,
unwaited XU/SFU barrier collision, fixed-latency RAW violation, or MIO address/source WAR
clobber can pass CI silently.

---

## Three-Layer Verification Architecture

| Layer | Tool | Scope | Exit on Error |
|---|---|---|---|
| **Layer 1** | `toolchain/sass.py verify --arch SM70` | Lossless 128-bit textual round-trip, architecture gate (`SM70` vs `SM86`), optional byte-exact CUDA `12.x` `nvdisasm -b SM70 -hex` differential check, CFG scoreboard & register-bundle audit | Exit `1` (findings) / Exit `2` (malformed input or oracle failure) |
| **Layer 2** | `toolchain/audit_sass_sm70.py` | Linked-ELF `.rodata` completeness check (proves the final stripped executable contains the exact audited `.rodata` image), illegal opcode scan, Volta stall/yield check, XU/SFU write-barrier reuse, `HADD2.F32 <8c`, `IADD3->FP32 <5c`, `IMAD.WIDE->LDG/STG <4c`, and adjacent `LDG/LDS(wr<6,stall<2)->HADD2.F32/HFMA2/HMUL2` wait hazard | Exit `1` (fail closed on any violation or missing `nvdisasm` when requested) |
| **Layer 3** | `toolchain/check_raw_sm70.py` | Full-CFG multi-pipe fixed-latency RAW check (`<4c` ALU/FP32, `<5c` `IADD3 -> FP32/FALU`, `<6c` cross-pipe non-`IADD` `INT -> FP32/FALU`, `INT<->IMAD`, `FALU` (`FSEL`/`FMNMX`) `<->` `FP32` FMA / `IMAD`, `FALU -> F2F/F2I/MUFU/SHFL/LD*/ST*/FP16x2/FALU`, `INT->FP16x2`, `MIO` addr / store data / `SHFL`, `<9c` `FP16x2` (`HADD2`/`HMUL2`/`HFMA2`) & FP64 (`DMUL`/`DADD`/`DFMA`) `->` any consumer, `<12c` predicates / `<6c` `SEL`), zero-allowlist CFG scoreboard `rd_bar`/`wr_bar` arm-window check (`<2c` stall immediately before `wait` on `1 << bar`), and full-CFG fixpoint MIO `LDG`/`LDS`/`STG`/`STS` address & source-bundle WAR check | Exit `1` (hazard findings) / Exit `2` (malformed input or missing `nvdisasm`) |

---

## Complete Guard Table (Errors, Warnings, and Notes)

### Build-Blocking Errors (Exit Non-Zero)

| Guard / Code | Tool(s) | Exact Condition | Volta Silicon Fault Prevented |
|---|---|---|---|
| **128-bit round-trip mismatch** | `sass.py` | `assemble(dis(data)) != data` | Silent bit loss or ambiguous encoding in ISA table |
| **CUDA `12.x` differential mismatch** | `sass.py --nvdisasm` | Any slot address, 128-bit word, or re-encoded operand text differs from `nvdisasm -b SM70 -hex` | Encoder divergence from NVIDIA's hardware decoder |
| **Architecture gate** | `codec.py`, `isa.py` | Encoding/decoding an instruction outside its allowed `arches` (e.g. `HMMA.884` on `SM86`, or `IMMA.16832`/`LDSM` on `SM70`) | Illegal instruction trap on target silicon |
| **Linked `.rodata` integrity** | `audit_sass_sm70.py` | Linked executable `.rodata` does not contain `kernels_all_q38.o`'s `.rodata` exactly once | Auditing a stale object while shipping a different binary |
| **Illegal opcode** | `codec.py`, `audit_sass_sm70.py` | Unknown 128-bit encoding or `?` / `INVALID` in disassembly | Xid 13 illegal instruction fault |
| `stall-yield` | `hazards.py`, `audit_sass_sm70.py` | `stall >= 12` with `no_yield == 1` (`yield=0` in text syntax) | Illegal Volta warp-scheduler control word |
| `barrier-index` | `hazards.py` | `wr == 6` or `rd == 6` | Reserved Volta scoreboard barrier slot |
| `register-bundle` | `hazards.py` | Unaligned or out-of-range multi-register operand (e.g. odd `R` on `.64`/`.64.SYS`, `HMMA.884`, `IMAD.WIDE`, `CS2R`, or FP64 `DMUL`/`DADD`/`DFMA`/`I2F.F64`/`FRND.F64`/`F2F.F32.F64`; `R%4 != 0` on `.128`/`.128.SYS`/`.128.STRONG.SYS`; `R + width > 255`) | Misaligned vector/tensor register-file access |
| `branch-target` | `hazards.py` | `BRA` target misaligned (`% 16 != 0`) or outside kernel bounds | Control-flow escape into adjacent kernel `.rodata` |
| `xu-barrier-reuse` | `hazards.py`, `audit_sass_sm70.py` | Reassigning a write barrier `B0..B5` before draining a live `F2I`/`I2F`/`F2F`/`FRND.F64`/`DMUL`/`DADD`/`DFMA`/`POPC`/`MUFU` operation across any CFG path | Clobbered XU/SFU/FP64 completion tracking & silent data corruption |
| `HADD2.F32 <8c` | `audit_sass_sm70.py` | Reading `HADD2.F32` destination with `< 8` cumulative stall cycles | Volta `HADD2.F32` 8c fixed-latency read hazard |
| `IADD3->FP32 <5c` | `audit_sass_sm70.py` | Reading `IADD3` destination in `FADD`/`FMUL`/`FFMA`/`FSEL`/`FMNMX`/`FSETP` with `< 5` stall cycles | GV100 `IADD3 -> FP32` 4-cycle writeback bubble |
| `IMAD.WIDE->LDG/STG <4c` | `audit_sass_sm70.py` | Using `IMAD.WIDE.{U,S}32` output as `[Ra]` in `LDG`/`STG` with `< 4` stall cycles | Stale hi32 address register in 64-bit global access |
| `adj LDG/LDS->half2 wait` | `audit_sass_sm70.py` | Adjacent (`dist == 1`) `LDG`/`LDS` with `wr < 6, stall < 2` immediately followed by `HADD2.F32`/`HFMA2`/`HMUL2` waiting on `1 << wr` | Volta GV100 back-to-back load-to-packed-half2 scoreboard wait hazard |
| **QMDv02_02 `shmem` 256B align** | `nvrm.asm` (`gpu_fill_qmd_base`) | Runtime clamp `>= 0x400` + round-up `(smem + 255) & ~255` | Unaligned QMDv02_02 shared-memory size truncation causing GPU launch timeouts |
| **CFG fixed-latency RAW** | `check_raw_sm70.py` (Pass 1) | Straight-line, branch, or back-edge RAW `< 4c` (same pipe), `< 5c` (`IADD3 -> FP32/FALU`), `< 6c` (non-`IADD` `INT -> FP32/FALU`, `INT<->IMAD`, `FSEL`/`FMNMX <-> FP32` FMA / `IMAD`, `FSEL`/`FMNMX -> F2F/F2I/MUFU/SHFL/LD*/ST*/FP16x2/FALU`, `INT->FP16x2`, `MIO` addr, `INT`/`FALU`/`IMAD`/`FP32 -> STG/STS` data, `SHFL`, `pred->SEL`), `< 9c` (`FP16x2` `HADD2`/`HMUL2`/`HFMA2` & FP64 `DMUL`/`DADD`/`DFMA` `->` any consumer), `< 12c` (`ISETP`/`FSETP`/`R2P -> @P*/BRA/FSEL`) | Stale register/predicate read across pipe, MIO store payload, or loop back-edge (`FSEL`/`FMNMX` run on ALU/FCMP, not FP32 FMA; `0` allowlisted exceptions) |
| **CFG barrier arm-window** | `check_raw_sm70.py` (Pass 1b) | Any instruction with `rd_bar < 6` or `wr_bar < 6` and `stall < 2` whose direct CFG successor immediately waits on `1 << bar` (`wait_mask & (1 << bar) != 0`) | GV100 scoreboard barrier arm-window race (`0` allowlisted exceptions) |
| **CFG MIO addr/src WAR** | `check_raw_sm70.py` (Pass 2) | Overwriting any `LDG`/`LDS` address register (`Ra`, `Ra+1`) or `STG`/`STS` address/data bundle register (`Rd..Rd+3`) before waiting its scoreboard barrier along any CFG path | Silent corruption of in-flight load address or store payload |

### Advisory Diagnostics (Non-Blocking Warnings & Notes in `sass.py`)

| Severity | Code | Meaning |
|---|---|---|
| `warning` | `scoreboard-RAW`, `scoreboard-WAW`, `scoreboard-WAR` | Static conservative scoreboard overlap; can arise on intentionally unrolled cross-iteration double-buffered barriers where loop-entry invariants prevent runtime collision |
| `warning` | `untracked-result` | Variable-latency pipe (`XU`/`SFU`/`LSU`/`OTHER_VARIABLE`) writing a register with `wr == 7` |
| `warning` | `barrier-alias` | Same barrier index assigned to both `wr` and `rd` on one instruction |
| `warning` | `tensor-latency` | Conservative 24-cycle issue-window check on non-accumulator reads of `HMMA`/`IMMA`/`QMMA` outputs |
| `note` | `register-bank` | Three distinct scalar ALU sources sharing the same register parity (potential 2-read-port bank conflict) |

Across all `183` kernels (`129,328` slots, `2,069,248 B` `.rodata`) in `build/kernels_all_q38.o`:
- **Errors:** **`0`** across all three layers (`sass.py`, `audit_sass_sm70.py`, `check_raw_sm70.py`).
- **Advisory diagnostics (`sass.py`):** `53` warnings, `1,113` register-bank notes (see [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md)).

---

## Volta `.64.SYS` / `.128.SYS` Token-Split Bundle Guard

Volta `SM70` global memory mnemonics place scope modifiers *after* the width token (for example
`LDG.E.128.SYS`, `LDG.E.128.STRONG.SYS`, `STG.E.64.SYS`). Both `toolchain/hazards.py` and
`toolchain/check_raw_sm70.py` split mnemonics on `"."` (`parts = name.split(".")`) and match
exact width tokens (`"128" in parts`, `"64" in parts`) so upper bundle registers (`Rd+1..Rd+3`)
and 2-/4-register alignment are enforced across every scope and cache-hint variant.

---

## Disassembly Backend Modes (`--disasm {auto,nvdisasm,builtin}`)

Both `toolchain/audit_sass_sm70.py` and `toolchain/check_raw_sm70.py` support explicit
disassembler backend selection:

| Mode | Behavior | Use Case |
|---|---|---|
| `--disasm builtin` | Decodes `.rodata` directly via `toolchain/codec.py` (`arch="SM70"`) and prints `[disasm=builtin-codec; pass --disasm nvdisasm for independent CUDA 12.x oracle]`. Unknown opcodes fail closed. | Zero-CUDA CPU CI (`make audit-cpu`, GitHub Actions `ubuntu-24.04`) |
| `--disasm nvdisasm` | Strictly invokes CUDA `12.x` `nvdisasm -b SM70` (via `--nvdisasm`, `$NVDISASM`, `PATH`, or `/usr/local/cuda-12*/bin/nvdisasm`). **Fails closed** with non-zero exit if missing — never silently falls back to `builtin`. | Independent NVIDIA differential oracle (`make audit`) |
| `--disasm auto` *(default)* | Uses `nvdisasm` when installed; otherwise selects `builtin` with an explicit banner. | Local developer convenience |

To prove that `--disasm builtin` is **not** a vacuous pass, `tests/test_auditors_sm70.py`
exercises every single error rule of both `audit_sass_sm70.py` and `check_raw_sm70.py` with
synthetic negative SM70 binaries and ELF64 `.o` objects, asserting that each fault fails and
each exact boundary (e.g. `stall=8` vs `7` for `HADD2.F32`, `stall=5` vs `4` for `IADD3->FP32`)
passes.
