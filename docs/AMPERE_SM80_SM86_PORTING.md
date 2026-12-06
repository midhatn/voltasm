# Ampere (`SM80` / `SM86`) Porting Guide & Hardware Laws

This guide documents the exact architectural deltas, silicon-verified hardware
laws, QMD v3.0 (`NVC7C0_QMDV03_00`) descriptor layout, and zero-CPU-stall
PTIMER profiling contract required to extend `voltasm` from Volta `SM70`
(`GV100`, `0xC3C0`) to pre-FP8 Ampere GPUs (`SM80` A100 / `SM86` GA102–GA106 /
`SM87` GA10B, `0xC6C0`/`0xC7C0`).

All binary field positions and pushbuffer helpers are implemented and unit-tested
in [`toolchain/qmd_ampere.py`](../toolchain/qmd_ampere.py) and
[`tests/test_qmd_ampere.py`](../tests/test_qmd_ampere.py). For the baseline
Volta invariants, see [`VOLTA_SM70_HARDWARE_LAWS.md`](VOLTA_SM70_HARDWARE_LAWS.md)
and [`SM70_CONTROL_WORD.md`](SM70_CONTROL_WORD.md).

---

## 1. Compute Class & QMD Version Delta (`QMDv02_02` vs `QMDv03_00`)

Both Volta (`NVC3C0_QMDV02_02`) and Ampere (`NVC7C0_QMDV03_00`) use 256-byte
(64-dword), 256-byte-aligned Queue Meta Data blocks, but key control, SMEM
carveout, dependency-chaining, and semaphore-release fields move in QMD v3.0:

| Logical Field | Volta `NVC3C0_QMDV02_02` (`SM70`) | Ampere `NVC7C0_QMDV03_00` (`SM80`/`SM86`/`SM87`) | Notes |
|---|---|---|---|
| Version (`MAJOR`, `MINOR`) | `MW(583:580)=2`, `MW(579:576)=2` | `MW(583:580)=3`, `MW(579:576)=0` | DW18 `[7:0]` = `0x22` vs `0x30` |
| `PROGRAM_ADDRESS` (49b) | `LO MW(1567:1536)`, `HI MW(1584:1568)` | `LO MW(1567:1536)`, `HI MW(1584:1568)` | Identical DW48..49 |
| `CONSTANT_BUFFER_0..7` | `VALID MW(640+i)`, `DESC MW(1024+64i..)` | `VALID MW(640+i)`, `DESC MW(1024+64i..)` | Identical layout; size shifted by 4 |
| `REGISTER_COUNT_V` | `MW(656:648)` + legacy `MW(991:984)` | `MW(656:648)` only | Must satisfy `>= max_gpr + 3` |
| `SMEM_CONFIG` (`MIN`/`TGT`/`MAX`) | **7-bit** (`568:562`, `663:657`, `575:569`) | **6-bit** (`567:562`, `662:657`, `574:569`) | Encoded via `(kb // 4) + 1` |
| `BARRIER_COUNT` | `MW(959:955)` (DW29) | `MW(767:763)` (DW23) | Moved with `SHADER_LOCAL_MEMORY_LOW_SIZE` |
| `SHADER_LOCAL_MEMORY_LOW` | `MW(951:928)` (DW29) | `MW(759:736)` (DW23) | 16-byte aligned per-lane local size |
| `SHADER_LOCAL_MEMORY_HIGH` | `MW(983:960)` (DW30) | `MW(1623:1600)` (DW50) | Zero unless spilling > 16 MiB |
| `SASS_VERSION` | `MW(1023:1016)` (`0x70`) | `MW(1663:1656)` (`0x80`/`0x86`/`0x87`) | Moved from DW31 to DW51 |
| `DEPENDENT_QMD0` control | DW4 `MW(141)` enable + `MW(142)` GRID | DW16 `MW(512)` enable + `MW(515:513)` `ACTION` | `ACTION=3` (`INV_COPY_SCHED`), `4` (`DEC_DEP`) |
| `DEPENDENCE_COUNTER` | N/A | `MW(157:142)` (DW4) | Fan-in join counter for `ACTION=4` |
| `RELEASE0` | DW4 `MW(138)` en; DW23..25 (32b payload) | DW24..27 (`MW(823)` en, `MW(819)` membar, 64b payload) | `STRUCT_SIZE` is 2-bit `MW(831:830)` |
| `RELEASE1` | DW4 `MW(139)` en; DW26..28 (32b payload) | DW28..31 (`MW(951)` en, `MW(947)` membar, 64b payload) | Enables dual PTIMER + sem release |

---

## 2. Ampere Hardware Top-2 GPR Reservation (`reg_count >= max_gpr + 3`)

On Ampere silicon (`SM80`/`SM86`/`SM87`), the hardware reserves the top **2**
GPR slots per thread (limiting software-addressable GPRs to `R0..R252`, maximum
declared `REGISTER_COUNT_V = 255`):

- **Hardware Law:** If a kernel's highest written/read GPR is `R{max_gpr}`, the
  QMD `REGISTER_COUNT_V` (and cubin `.nv.info` `EIATTR_REGCOUNT`) **MUST**
  declare at least:
  ```text
  REGISTER_COUNT_V >= max_gpr + 1 + 2 = max_gpr + 3
  ```
- Declaring `max_gpr + 1` faults deterministically on silicon with
  `warp_esr[15:0] = 0x000d (OOR_REG)`.
- [`toolchain/qmd_ampere.py`](../toolchain/qmd_ampere.py) enforces this rule
  inside `required_reg_count(max_gpr)` and `QmdV03_00.validate()`.

---

## 3. Ampere `.E` Global Memory Hidden Zero-UR Operand Rule

On Volta `SM70`, global loads/stores use `LDG.E.*.SYS` (`0x0381`) /
`STG.E.*.SYS` (`0x0386`) and have no uniform-register file (`UR`).

On Turing `SM75` and Ampere `SM80`/`SM86`/`SM87`, global `LDG.E` (`0x0981`) and
`STG.E` (`0x0986`) encode an **implicit Uniform Register pair operand** (at bits
`[37:32]` for `LDG.E` and `[69:64]` for `STG.E`) that `nvdisasm` omits from
default disassembly:

1. **Zero-base convention (`URZ` or `c[0x0][0x118]`):** Either encode `URZ`
   (`0x3f`) or initialize a uniform register pair once at kernel entry from the
   driver-zeroed constant slot `c[0x0][0x118]`:
   ```text
   ULDC.64 UR4, c[0x0][0x118]   // driver guarantees c[0x0][0x118..0x11f] == 0
   ```
2. **Do NOT place a buffer base VA in the hidden `.E` UR pair** while passing a
   relative offset in GPRs — Ampere hardware validates generic address-space
   apertures on the GPR pair and raises `warp_esr[15:0] = 0x0010`
   (`INVALID_ADDR_SPACE`).

---

## 4. `warp_esr[15:0]` Hardware Exception Enum Table

A frequent bring-up error is interpreting SM `HWW_WARP_ESR` (`0x504730 +
tpc*stride`) bits `[15:0]` as a bitmask. **`warp_esr[15:0]` is strictly an
integer ENUM error code** (verified against NVIDIA `hw_gr` headers and
`MisaZhu/ewokos` `ga10b_gr.c`). Use `decode_warp_esr(raw_u32)` in
[`toolchain/qmd_ampere.py`](../toolchain/qmd_ampere.py) during postmortem triage:

| `warp_esr[15:0]` | Enum Name | Root Cause & Immediate Fix |
|---:|---|---|
| `0x0000` | `NONE` | No exception recorded on this SM |
| `0x0002` | `API_STACK_ERROR` | Set `API_VISIBLE_CALL_LIMIT_NO_CHECK=1` in QMD |
| `0x0005` | `MISALIGNED_PC` | Branch/convergence target not 16-byte aligned |
| `0x0006` | `PC_OVERFLOW` | Missing `EXIT` or corrupted `BRA` displacement |
| `0x0008` | `MISALIGNED_REG` | Odd GPR on `.64` or non-4-aligned GPR on `.128` bundle |
| `0x0009` | `ILLEGAL_INSTR_ENCODING` | Illegal opcode or `stall in 12..15` with `no_yield=1` |
| `0x000b` | `ILLEGAL_INSTR_PARAM` | Illegal modifier, special reg, or reserved scoreboard bar `6` |
| `0x000d` | `OOR_REG` | `REGISTER_COUNT_V < max_gpr + 3` (forgot top-2 HW GPRs) |
| `0x000e` | `OOR_ADDR` | Out-of-bounds SMEM or SLM offset |
| `0x000f` | `MISALIGNED_ADDR` | Unaligned memory address or violated fixed-latency ALU->LSU stall |
| `0x0010` | `INVALID_ADDR_SPACE` | Non-zero hidden UR operand on `.E` load/store (`c[0x0][0x118]`) |
| `0x0012` | `INVALID_CONST_ADDR_LDC` | `LDC` offset outside QMD `CONSTANT_BUFFER_SIZE_SHIFTED4` |
| `0x0014` | `DIVERGENT_REC_PC` | Divergent `BSSY`/`BSYNC` reconvergence PC under Volta/Ampere ITS |
| `0x0015` | `WARP_EXIT` | Unexpected warp exit inside divergent barrier region |
| `0x0016` | `STACK_OVERFLOW` | Hardware call/local stack overflow; increase `SHADER_LOCAL_MEMORY_LOW_SIZE` |
| `0x0017` | `MMU_FAULT` | Unmapped GPU VA or missing UVM peer mapping |
| `0x0020` | `MMU_NACK` | Page-table translation NACK on GMMU walk |
| `0x0021` | `ARRIVE` | Barrier ID exceeds QMD `BARRIER_COUNT` |

---

## 5. Silicon-Verified Ampere Fixed-Latency Stall & SFU Realities

Scoreboard barriers (`wr`/`rd`/`wait`) **only** protect variable-latency pipes
(`LDG`/`LDS`/`MUFU`/`F2I`/`I2F`/`FRND`/`S2R`/`SHFL`). Fixed-latency ALU
hazards are enforced exclusively by the 4-bit control-word `stall` count:

| Dependency Path | Minimum Stall Cycles (`SM80`/`SM86`/`SM87`) | Notes |
|---|---:|---|
| Fixed-latency GPR write -> standard ALU read | `4` | Same-pipe forwarding floor |
| Fixed-latency GPR write -> `FSETP` / `MOV` / `LDG` / `STG` addr | `5` | Violating this triggers `warp_esr=0xf (MISALIGNED_ADDR)` |
| Fixed-latency GPR write -> `I2F` | `6` | Conversion pipe issue floor |
| Predicate write (`ISETP`/`FSETP`) -> operand (`SEL`/`FSEL`) | `4` | Predicate-to-data path |
| Predicate write -> guard (`@P*`) | `13` (`14` `MUFU`, `15` `BRA`) | Must set `yield=1` whenever `stall >= 12` |
| Variable-latency write (`LDG`/`MUFU`/`I2F`/`F2I`/`S2R`) -> waiter | `wr_bar` + `>= 2` cycles | Wait on assigned barrier bitmask before reading |

**SFU / `FRND` throughput note:** On `SM86`/`SM87` silicon (1 SFU/sub-core),
`MUFU` and `FRND` execute at ~1/16th the throughput of `FADD`/`FMUL`/`FFMA`.
Where FP32 floor/round is hot and inputs satisfy `|x| < 2^22`, replacing
`FRND.FLOOR` with directed-rounding `FADD.RM t, x, 1.5*2^23; FADD t, t, -1.5*2^23`
avoids the SFU bottleneck completely.

---

## 6. SMEM Carveout Encoding (`gv100_get_hw_smem_sizes`)

Both Volta and Ampere encode `MIN`, `TARGET`, and `MAX` SMEM carveouts via:

```text
hw_code = (carveout_kb // 4) + 1
```

Legal discrete hardware carveout tables (implemented in
`gv100_get_hw_smem_sizes` in [`toolchain/qmd_ampere.py`](../toolchain/qmd_ampere.py)):

| Target Arch | Total L1/SMEM | Max Warps/SM | Legal Carveouts (KiB) | Encoded `hw_code` Values |
|---|---:|---:|---|---|
| `SM70` (`GV100`) | 128 KiB | 64 | `0, 8, 16, 32, 64, 96` | `1, 3, 5, 9, 17 (0x11), 25 (0x19)` |
| `SM80` (`GA100`) | 192 KiB | 64 | `0, 8, 16, 32, 64, 100, 132, 164` | `1, 3, 5, 9, 17, 26, 34, 42` |
| `SM86` (`GA102/104/106`) | 128 KiB | 48 | `0, 8, 16, 32, 64, 100` | `1, 3, 5, 9, 17, 26` |
| `SM87` (`GA10B`) | 192 KiB | 48 | `0, 8, 16, 32, 64, 100, 132, 164` | `1, 3, 5, 9, 17, 26, 34, 42` |

To avoid inter-QMD SMEM/L1 repartitioning stalls across chained graphs, pass
`uniform_carveout_kb=64` (code `0x11`) consistently across adjacent QMDs unless
a kernel requires `> 64 KiB` dynamic shared memory.

---

## 7. Minimal NVK Ampere Compute Pushbuffer (`0xC7C0`)

Dispatching a `QMDv03_00` on `NVC7C0` requires **subchannel 1** (subchannel 0
is GPFIFO and rejects `0xC7C0` with `fe_hww_esr = 0x80000002`) and an explicit
per-TPC non-throttled local-memory reservation before `SEND_PCAS_A`:

```text
per_warp = align(local_per_lane * 32, 0x200)
per_tpc  = align(per_warp * warps_per_sm * sms_per_tpc, 0x8000)
```

Method order emitted by `build_ampere_compute_pushbuffer()` in
[`toolchain/qmd_ampere.py`](../toolchain/qmd_ampere.py):

1. `SET_OBJECT` (`0x0000`, `subc=1`): `0xC7C0` (`AMPERE_COMPUTE_B`)
2. `SET_SHADER_LOCAL_MEMORY_A/B` (`0x0790`): backing pool GPU VA (`hi[16:0]`, `lo`)
3. `SET_SHADER_SHARED_MEMORY_WINDOW_A/B` (`0x02a0`): `0xfe`, `0`
4. `SET_SHADER_LOCAL_MEMORY_WINDOW_A/B` (`0x07b0`): `0xff`, `0`
5. `SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A/B/C` (`0x02e4`): `per_tpc_hi`, `per_tpc_lo`, `0xff`
6. `SEND_PCAS_A` (`0x02b4`): `qmd_gpu_va >> 8`
7. `SEND_SIGNALING_PCAS2_B` (`0x02c0`): `3` (`INVALIDATE_COPY_SCHEDULE`)

---

## 8. Zero-CPU-Stall Per-QMD Hardware PTIMER Profiling

Instead of breaking `DEPENDENT_QMD` graphs with host waits to time individual
kernels, both Volta (`QMDv02_02`) and Ampere (`QMDv03_00`) support dual hardware
releases inside every QMD:

- **`release0` (`STRUCTURE_SIZE = FOUR_WORDS`, `MEMBAR = FE_SYSMEMBAR`):**
  Writes a 16-byte record `{u32 payload, u32 0, u32 ptimer_lo, u32 ptimer_hi}`
  into a pre-zeroed sysmem ring slot (`16 * slot_idx`) immediately upon CTA grid
  retirement, capturing the hardware nanosecond PTIMER counter with zero CPU
  synchronization.
- **`release1` (`STRUCTURE_SIZE = ONE_WORD`, `MEMBAR = FE_SYSMEMBAR`):**
  Updates the channel completion semaphore on the final QMD (or every queued
  QMD in a ring), allowing the host to drain the entire batch with a single
  wait and then decode nanosecond per-kernel deltas offline via
  `parse_ptimer_ring()` in [`toolchain/qmd_ampere.py`](../toolchain/qmd_ampere.py).
