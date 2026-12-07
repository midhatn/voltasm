# Silicon-Verified Volta `SM70` (`GV100`) Hardware Laws

Every invariant documented below was measured directly on **Dual NVIDIA Tesla V100-SXM2-16GB**
(`GV100`, `SM70`, 80 SMs, 6-link NVLink 2.0 `NV6`) and is enforced either by the NASM kernel
macros (`engine/kernels/sass_sm70.inc`), the host NVRM/Async-CE driver (`engine/driver/`),
or the three static auditors (`toolchain/sass.py`, `toolchain/audit_sass_sm70.py`,
`toolchain/check_raw_sm70.py`).

Unlike PTX/CUDA C++ workflows where `ptxas` silently inserts stalls, barriers, and register
reassignments, hand-assembled native SASS executes directly on the GV100 warp scheduler.
Violating any law below causes either an illegal-instruction fault (Xid 13 / 43), a subtle
cross-pipe read-after-write bubble, or silent numerical corruption.

---

## Law 1 — Control-Word Stall/Yield Legality

In Volta's 23-bit scheduling control word (`hi[63:41]`, bits `105..127` of the 128-bit
instruction):

- `stall` occupies `hi[44:41]` (`0..15`).
- `no_yield` occupies `hi[45]` (`1 = no-yield / CTRL_ALU`, `0 = yield hint / CTRL_YLD`).
- **Hardware rule:** **`stall in [12..15]` with `no_yield == 1` is illegal on Volta.**
  Any instruction encoding a stall count of `12..15` MUST clear bit `45` (`CTRL_YLD(12..15)` in
  NASM; `stall=12 yield=1` in `toolchain/sass.py`).
- **Reserved barrier index:** scoreboard barrier index `6` (`wr=6` or `rd=6`) is reserved and
  rejected (`0..5` are valid barriers; `7` means unused).

Enforced by: `toolchain/hazards.py` (`stall-yield`, `barrier-index`) and
`toolchain/audit_sass_sm70.py`. See [`SM70_CONTROL_WORD.md`](SM70_CONTROL_WORD.md) for the full
bit-field specification.

---

## Law 2 — Fixed-Latency Pipeline Floors (Measured on GV100)

GV100 exposes distinct execution pipelines (`INT`, `FALU`, `IMAD`, `FP32`, `FP16x2`, `MIO`, `PRED`)
whose register-file writeback stages do not bypass uniformly across pipes. Issuing a consumer
before the producer's pipeline floor reads stale register contents without hardware interlocks.

In particular, **silicon-proven on GV100**: `FSEL` (`0x0208`) and `FMNMX` (`0x0209`) execute on
the **ALU/FCMP (`FALU`) pipe**, **not** the FP32 FMA pipe (`FADD`/`FSUB`/`FMUL`/`FFMA`). Issuing
`FSEL -> FSUB` (`FADD Rd, Ra, -Rb`) or `FMUL -> FMNMX` at `4c` reads stale register contents
without hardware interlock (observed live on GV100: stale `-inf` after `FSEL`, unscaled delta
before `FMNMX`).

| Producer Pipe / Op | Consumer Pipe / Op | Minimum Stall Cycles | Notes |
|---|---|---:|---|
| Same-pipe `ALU` / `FP32` | Same-pipe `ALU` / `FP32` | `>= 4c` | Standard GV100 forwarding floor |
| `IMAD.WIDE.{U32,S32}` | `LDG` / `STG` hi32 address reg | `>= 4c` (`>= 6c` MIO addr) | Hi32 writeback lags lo32; audited at both `4c` and `6c` MIO floor |
| `IADD3` | `FP32` (`FADD`/`FSUB`/`FMUL`/`FFMA`/`FSEL`/`FMNMX`/`FSETP`) | `>= 5c` | `stall=4` hits a GV100 writeback bubble |
| Non-`IADD` `INT` (`LOP3`/`SHF`/`MOV`/`SEL`/`PRMT`/`LEA`) | `FP32` FMA (`FADD`/`FSUB`/`FMUL`/`FFMA`) or `FALU` (`FSEL`/`FMNMX`) | `>= 6c` | Cross-pipe register-file writeback into FP32/FALU pipes |
| `INT` (`IADD3`/`LOP3`/`SHF`/`MOV`/`SEL`/`PRMT`/`LEA`) | `IMAD` (incl. `IMAD.MOV`) & reverse `IMAD -> INT` | `>= 6c` | Cross-pipe register-file writeback |
| `FALU` (`FSEL` `0x0208` / `FMNMX` `0x0209`) | `FP32` FMA (`FADD`/`FSUB`/`FMUL`/`FFMA`) & reverse `FMA -> FALU` | `>= 6c` | Silicon-proven cross-pipe law: `FSEL`/`FMNMX` run on ALU/FCMP, not FP32 FMA (`4c` reads stale `-inf` / unscaled values) |
| `FALU` (`FSEL` / `FMNMX`) | `F2F` / `F2I` / `MUFU` / `SHFL` / `LD*` / `ST*` / `IMAD` / `FP16x2` / `FALU` | `>= 6c` | Cross-pipe ALU/FCMP writeback (`IMAD -> FALU` and `FALU -> FALU` also `>= 6c`) |
| `INT` | `FP16x2` (`HFMA2`/`HMUL2`/`HADD2`/`HSET2`/`HMNMX2`) | `>= 6c` | Cross-pipe INT-to-half2 path |
| `ALU` / `FALU` / `IMAD` / `FP32` | `MIO` address `[Ra]` (`LDG`/`LDS`/`STG`/`STS`) or `SHFL` source | `>= 6c` | MIO issue queue samples addresses before late writeback |
| `INT` (incl. `PRMT`) / `FALU` / `IMAD` / `FP32` | `MIO` store data (`STG`/`STS`) | `>= 6c` | Store payload registers (all bundle lanes for `.64`/`.128`) sampled early by MIO |
| `FP16x2` (`HADD2` / `HADD2.F32` / `HMUL2` / `HFMA2`) | Any consumer (incl. `HMUL2`/`HFMA2`/`HADD2`/`HMMA`/`STG`/`STS`/scalar) | `>= 9c` | Unified GV100 packed FP16x2 CFG floor (`check_raw_sm70.py`); `HADD2.F32` also checked at `>= 8c` in `audit_sass_sm70.py` (vs `6c` on Ampere `SM86`) |
| FP64 (`DMUL` / `DADD` / `DFMA`) | Any consumer | `>= 9c` | 2-register aligned FP64 bundles (`R%2 == 0`); audited by `hazards.py` & `check_raw_sm70.py` |
| `ISETP` / `FSETP` / `R2P` | `SEL` | `>= 6c` | Predicate-to-select path |
| `ISETP` / `FSETP` / `R2P` | Predicated instruction (`@P*`), `@P* BRA`, or `FSEL` | `>= 12c` | Requires `CTRL_YLD(12)` if placed on a single stall slot |

Enforced by: `toolchain/audit_sass_sm70.py` (`HADD2.F32 <8c`, `IADD3->FP32 <5c`,
`IMAD.WIDE->LDG/STG <4c`) and `toolchain/check_raw_sm70.py` Pass 1 (full-CFG multi-pipe RAW).
All `174` shipped SM70 kernels satisfy every rule above fail-closed with `0` errors, `0` warnings,
and no legacy allowlist.

---

## Law 3 — Variable-Latency XU / SFU Scoreboard Non-Reuse

On Volta `SM70`, conversion, FP64, and transcendental instructions execute on variable-latency
**XU** (`I2F` `0x0306`/`0x0312`, `F2F.F16.F32` `0x0304`, `F2F.F32.F64` `0x0310`, `FRND.F64` `0x0313`, `F2I.{NTZ,TRUNC.NTZ}` `0x0305`, `DMUL`/`DADD`/`DFMA`, `POPC` `0x0309`) and **SFU**
(`MUFU.{COS,SIN,EX2,LG2,RCP,RSQ}` `0x0308`) pipes:

- Every XU/SFU result MUST carry a write scoreboard barrier `wr in 0..5` and be waited on via
  `wait` before consumption (for `F2F.F16.F32`, also maintain `stall >= 4`).
- **Barrier non-reuse law:** Reassigning a write barrier `Bi` to another instruction along ANY
  control-flow path (straight-line, branch merge, or loop back-edge) while an XU/SFU operation
  on `Bi` has not yet been drained by `wait & (1 << i)` corrupts pending results.
- **Barrier arm-window law (zero allowlist):** Any instruction setting a scoreboard read or write
  barrier (`rd_bar in 0..5` or `wr_bar in 0..5`) MUST encode **`stall >= 2`** if any direct CFG
  successor immediately waits on `1 << bar` (`wait_mask & (1 << bar) != 0`). Issuing `stall = 1`
  directly before `wait` on the same barrier races the GV100 scoreboard arm window.

Enforced by: `toolchain/hazards.py` (`xu-barrier-reuse`), `toolchain/audit_sass_sm70.py`
(`check_scoreboards`), and `toolchain/check_raw_sm70.py` (Pass 1b barrier arm-window guard).

---

## Law 4 — MIO Address & Store-Source WAR Law

`LDG`/`LDS` address register pairs (`Ra:Ra+1` for 64-bit global, `Ra` for 32-bit shared) and
`STG`/`STS` address + source data bundles (`Rd..Rd+3` for `.128`, `Rd..Rd+1` for `.64`) are
read asynchronously by the MIO queue after instruction issue:

- Clobbering an address register of an in-flight `LDG`/`LDS` before its `rd_bar` (or `wr_bar`
  when `rd_bar == 7`) is waited corrupts the load address.
- Clobbering any address or data-bundle register of an in-flight `STG`/`STS` before its
  `rd_bar` is waited corrupts stored memory.
- Global `.64.SYS` and `.128.SYS` operations require 2-register and 4-register aligned bundles
  (`R%2 == 0` / `R%4 == 0`, respectively); upper registers in the bundle remain live until wait.

Enforced by: `toolchain/hazards.py` (token-split `.64.SYS`/`.128.SYS` bundle check +
`scoreboard-WAR`) and `toolchain/check_raw_sm70.py` Pass 2 (full-CFG fixpoint MIO addr/src WAR).

---

## Law 5 — 12 KiB L0 Instruction Cache Cliff (`768` Slots)

Each GV100 sub-core (quadrant) has a **12 KiB L0 instruction cache (`768` × 16-byte slots)**.
Inner loops exceeding `12.00 KiB` thrash L0I$ on every K-tile iteration, visibly dropping
sustained Tensor Core and HBM2 utilization.

All hot inner loops in `voltasm` are budgeted strictly below the `12 KiB` cliff:

| Kernel Family | Source Module | Hot Loop Footprint | Budget Margin |
|---|---|---:|---|
| `256×128` 8-warp `HMMA.884.F32.F32` GEMM | `engine/kernels/kernels_gemm_256x128_soa16_sm70.asm` | `9.05–10.39 KiB` | `1.61–2.95 KiB` headroom |
| `256×128` 8-warp `HMMA.884.F16.F16` (`h884`) GEMM | `engine/kernels/kernels_gemm_256x128_h884_sm70.asm` | `5.05–6.39 KiB` | `5.61–6.95 KiB` headroom |
| 1-QMD Fused 48-layer GDN Decode Micro-Megakernel | `engine/kernels/kernels_gdn_decode_fused_sm70.asm` | `736 / 752` slots (`11.50–11.75 KiB`) | `< 768` slots (0 L0I$ thrash) |

---

## Law 6 — `HMMA.884` Tensor Core Laws (`F32.F32` vs `F16.F16` `h884`)

Volta `SM70` predates Turing/Ampere Tensor Core extensions:
- **No `IMMA`**, **no `LDSM`**, **no `URZ` (uniform registers)**, and **no `IMNMX`** exist on
  `SM70`. Tensor operations execute exclusively via `HMMA.884` (`opcode 0x0236`).
- **AUX interleaving discipline:**
  - `HMMA.884.F32.F32` (`STEP0..STEP3`) accepts auxiliary ALU/LDS/STS interleaving cleanly on
    `STEP0` and `STEP2` boundaries.
  - `HMMA.884.F16.F16` (`STEP0..STEP1`, `lo=0x0236, hi=0x0400/0x8400`) uses `STEP0`-only AUX
    scheduling.
- **Deferred barrier overlap:** `BAR.SYNC.DEFER_BLOCKING` (`0x7b1d`, `hi=0x00010000`) provides
  a `~100`-cycle deferred sync window before `Slice 7 LDS` reads, hiding CTA barrier latency
  behind trailing MMA steps.
- **`h884` TDP clock lift:** Switching prefill GEMM accumulators from `HMMA.884.F32.F32` to
  `HMMA.884.F16.F16` halves accumulator register footprint (`128 -> 64` registers, `MaxR = R181`),
  reducing register-file dynamic power and lifting sustained GV100 GPC clock by **`+105 MHz`
  (`+8.14%`)** under the `300 W` VBIOS TDP ceiling. Real-model activation profiling confirms
  `max |partial_dot| <= 53.93` — `1,200×` below FP16 max (`65,504`).
- **Warp-lane bijection (powering zero-W-SMEM `RD32` decode):**
  Within a 32-lane Volta warp, `HMMA.884` distributes the 32 output rows across lane `l in 0..31`
  via the exact bijection:
  ```text
  w_row(l)      = (l & 12) * 2 + (l >> 4) * 4 + (l & 3)
  w_row_slot(s) = (s & 19) + (s & 4) * 2 + ((s & 8) >> 1)
  ```
  Pre-permuting compact-planar weights at load time into `w_row_slot(s)` eliminates shared-memory
  weight staging completely during decode (`0 B` W-SMEM).
- **Non-FTZ `HMUL2` invariant for `V100-FP6 (E2M3)` Distance-8 unpack:**
  Distance-8 `{s, m0}` bitplane unpacking places sign at bit 15, `(e1, e0, m2, m1)` at `[11:8]`,
  and `m0` at bit 7, then multiplies by pre-scaled `S_eff = S * 2^14` using **non-FTZ `HMUL2`**
  so all `14` `e=0` IEEE-754 FP16 subnormals and `+/-0.0` reconstruct with `0.000e+00` error.

---

## Law 7 — Unified 128 KiB SMEM/L1 Carveout (`0x11`) & Co-Residency Law

GV100's per-SM 128 KiB L1/SMEM SRAM is partitioned via QMD `SHARED_MEMORY_CARVEOUT`:

- **Uniform `0x11` carveout (`64 KiB` SMEM / `64 KiB` L1):** Keeping a uniform `0x11` setting
  (`or eax, (0x11 << 18)` in `engine/qwen38/qwen38_engine.asm`) across consecutive QMDs avoids
  inter-QMD SMEM/L1 repartitioning stalls.
- **Deadlock-free grid-wide co-residency:** Any kernel performing intra-GPU cross-CTA barrier
  synchronization MUST guarantee that all launched CTAs fit simultaneously across the 80 SMs.
  For the 1-QMD fused 48-layer GDN decode kernel (`k_gdn_decode_fused_b8_sm70`), `64` registers
  (`MaxR <= R61`) and `11 KiB` SMEM (`0x2C00`) allow `4 CTAs/SM` = **`320` resident CTAs**
  across 80 SMs (`>> 96` launched CTAs), guaranteeing 100% co-residency and zero deadlock risk.

---

## Law 8 — Volta ITS (`WARPSYNC`), Cache Hints & NVLink 2.0 Coherency

Volta introduced Independent Thread Scheduling (ITS), where lanes within a warp can diverge
independently and no longer execute in implicit lockstep:

- **Explicit warp reconvergence:** Use `WARPSYNC 0xffffffff` (`lo=0xffffffff00007948, hi=0x03800000`)
  before warp-wide `SHFL` reductions after divergent control flow.
- **Cross-GPU NVLink 2.0 release/acquire protocol:**
  - **Producer GPU:** `MEMBAR.ALL.SYS; ERRBAR; STG.E.STRONG.SYS [peer_flag], epoch`
  - **Consumer GPU:** spin on `LDG.E.STRONG.SYS reg, [local_flag]`; once observed, execute
    `CCTL.IVALL` to invalidate stale L1 lines before reading NVLink payload buffers.
- **Intra-GPU cross-CTA synchronization** (Stream-K reduction & fused GDN decode):
  `MEMBAR.ALL.GPU; ERRBAR; STG.E.STRONG.GPU` / `ATOMG.E.ADD.STRONG.GPU` paired with
  `LDG.E.128.STRONG.GPU` and strictly monotonic epoch counters.
- **Cache hint discipline:**
  - `.EF.SYS` (evict-first) on single-pass decode weights to prevent L2 thrashing.
  - `.CONSTANT.GPU` (`L2-CG`) on multi-tile prefill weights reused across CTAs.
  - Normal write-back `STG.E.64.SYS` (never `.EF`) on FP16 AllReduce partial buffers read
    immediately by the peer GPU or reduction pass.

---

## Law 9 — Direct NVRM/UVM `580.x` & Dedicated 5-PCE Async Copy Engine Laws

`voltasm` communicates directly with `/dev/nvidiactl`, `/dev/nvidia0`, `/dev/nvidia1`, and
`/dev/nvidia-uvm` using raw Linux `ioctl` syscalls (`engine/driver/nvrm.asm`,
`engine/driver/nvrm_consts.inc`, `engine/driver/async_ce_nvrm.inc`):

- **580.x driver ABI:** `NV_CHANNEL_ALLOC_PARAMS` is **`368` bytes** (`NVCHAN_SIZE = 368`) on
  NVIDIA `580.x` proprietary drivers, allocating Volta classes `VOLTA_USERMODE_A (0xC361)`,
  `VOLTA_CHANNEL_GPFIFO_A (0xC36F)`, `VOLTA_COMPUTE_A (0xC3C0)`, and `VOLTA_DMA_COPY_A (0xC3B5)`.
- **Hardware QMDv02_02 graphs:** Compute dispatches chain via hardware `DEPENDENT_QMD` pointers
  with HBM2-resident QMD/cbuf0 slabs and dynamic state mirrors, minimizing host CPU involvement.
- **Dedicated `COPY4` 5-PCE Async Copy Engine rules** (`138.9 GB/s/dir` bidirectional NVLink
  with `0%` concurrent SM slowdown):
  1. Select `NV2080_ENGINE_TYPE_COPY4` (`!GRCE && NVLINK_P2P`, 5 dedicated PCEs, independent of
     the compute graphics engine).
  2. **Omit `FERMI_CONTEXT_SHARE_A`** on the CE channel (`NVCHAN_HCTXSHARE = 0`,
     `NVCHAN_HVASPACE = 0`); bind `GPU_HVASPACE` directly on the TSG (`NVCHGRP_HVASPACE = +8`).
  3. Pass `base = 0, length = 0` to `IOCTL_UVM_REGISTER_CHANNEL`.
  4. Place the CE pushbuffer in `SYSMEM | CPU | LOW_VA | WC` memory.
  5. Issue `NON_PIPELINED` (`0x38E` / `0xD438E`) on all 2D/1D DMAs followed by a separate `NONE`
     flush + atomic semaphore release (`NVC3B5` `IADD` `0xD4000` paired with QMD `RELEASE1`
     `RED_ADD` `0x84000000`).
