# Known Issues, Limitations & Honest Negative Results

Following a strict *"nothing knowingly imperfect stays unlisted"* engineering policy, every
known driver constraint, architectural trade-off, open diagnostic, and rejected optimization
is recorded below with an explicit status tag (`documented`, `open`, `needs silicon`, `closed`).

---

## `K1` `[documented]` — NVIDIA `580.x` Proprietary Driver ABI Specificity

`engine/driver/nvrm.asm`, `engine/driver/nvrm_consts.inc`, and `engine/driver/async_ce_nvrm.inc`
target the proprietary Linux NVIDIA **`580.x`** NVRM/UVM `ioctl` ABI (specifically the
`368`-byte `NV_CHANNEL_ALLOC_PARAMS` layout, `NVCHAN_SIZE = 368`).

- **Impact:** Running the compiled ELF directly against `nvidia-open` or a `610+` driver whose
  `NV_CHANNEL_ALLOC_PARAMS` or UVM channel registration struct size differs will fail during
  channel initialization rather than silently mis-indexing kernel structs.
- **Scope:** CPU builds (`make all prof examples`), static ELF verification, unit tests, and
  all three SM70 SASS auditors (`make audit-cpu`) have zero driver dependency and run on any
  Linux x86-64 host.

---

## `K2` `[documented]` — Linux-Static Only (No Bare-Metal UEFI / GSP-RM Target)

`voltasm` builds Linux x86-64 static ELF64 binaries using raw Linux syscalls (`engine/runtime/syscalls.asm`)
and `/dev/nvidia*` `ioctl`s. There is no bare-metal UEFI (`BOOTX64.EFI`) target: NVIDIA Volta
(`GV100`) predates the GSP-RM firmware architecture introduced in Turing/Ampere.

---

## `K3` `[documented]` — CUDA `13.x` Dropped `SM70` from `nvdisasm`

NVIDIA CUDA `13.x` removed Volta (`SM70`) support from `nvdisasm`.

- **Impact:** Running `make audit` (the optional independent NVIDIA differential oracle)
  requires a **CUDA `12.x`** `nvdisasm` binary (verified with CUDA `12.9.2` `nvdisasm -b SM70 -hex`).
- **Mitigation:** `make audit-cpu` (and GitHub Actions CI) executes all three static auditors
  (`toolchain/sass.py`, `toolchain/audit_sass_sm70.py --disasm builtin`,
  `toolchain/check_raw_sm70.py --disasm builtin`) using `toolchain/codec.py` with zero CUDA
  dependency, while `--disasm nvdisasm` fails closed if CUDA `12.x` `nvdisasm` is absent.

---

## `K4` `[documented]` — Benchmark Hardware Disclosure (ECC-Off HBM2 Clocks)

All Dual Tesla V100-SXM2-16GB throughput numbers in [`BENCHMARKS.md`](BENCHMARKS.md) were
recorded with ECC disabled and HBM2 clocks at `1,147 / 1,174 MHz` (`2,322.2 GB/s` measured
aggregate read-only bandwidth) under the standard `300 W` VBIOS TDP cap.

- **Impact:** Stock V100-SXM2 systems with ECC enabled and `877 MHz` HBM2 clocks will see
  memory-bandwidth-bound decode throughput (`B=1` and `DFlash2`) scale proportionally with
  effective HBM2 bandwidth, while compute-bound `pp512` prefill remains primarily limited by
  the `300 W` TDP clock ceiling. Relative speedups vs `llama.cpp` and `ik_llama.cpp` were
  measured on the exact same machine under identical clocks.

---

## `K5` `[documented]` — `3/64` FFN Layers Remain Unfused in `Qwen3.8-27B-UD-Q5_K_M`

Zero-divergence Fused SwiGLU FFN fusion (`engine/kernels/kernels_q22_decode_bw_sm70.asm`)
covers **`61/64` (`95.3%`)** of layers: `44` homogeneous-quant Split-Lane `BM=16` layers plus
`17` mixed-quant Split-Warp `BM=32` layers (`10× (Q5K, Q6K)` + `7× (IQ4_XS, Q5K)`).

- **Impact:** The remaining `3/64` layers have mixed `(gate, up)` quantization pairs outside
  those three fused combinations and fall back cleanly to the standard unfused two-QMD path.
  Correctness is unaffected (100% greedy parity).

---

## `K6` `[closed / negative result]` — Tiled NVLink AllReduce + Residual + RMSNorm Dropped

An experimental tiled NVLink AllReduce + Residual + RMSNorm fusion (`-DQ23_TILE_AR`) was
implemented, isolated, and evaluated via thermally-balanced 6-sample `ABBA` on Dual Tesla V100.

- **Measured result:** **`-2.80%` to `-3.12%` regression** in live throughput. Because
  `Q21_SK_5K = 1` already avoided additional reduction QMDs, tiling saved `0` QMDs while
  doubling FP32 memory traffic across the fused boundary.
- **Resolution:** Cleanly removed before release rather than kept behind dead flags.

---

## `K7` `[open]` — Advisory Scoreboard Warnings & Notes in `toolchain/sass.py`

Running `toolchain/sass.py verify --arch SM70 build/kernels_all_q38.o` reports **`0` errors**,
**`97` advisory warnings**, and **`1,319` register-bank notes** across `181` kernels / `141,808`
instruction slots.

- **Cause:** `toolchain/hazards.py` performs conservative static fixpoint analysis without
  tracking predicate correlations or cross-iteration loop-entry barrier invariants in deeply
  double-buffered unrolled K-loops, and uses a conservative `24`-cycle tensor issue-window
  estimate (`TENSOR_LATENCY = 24`).
- **Verification:** All `181` kernels pass `audit_sass_sm70.py` (`0` errors),
  `check_raw_sm70.py` (`0` CFG fixed-latency RAW errors, `0` CFG MIO addr/src WAR errors),
  and real Dual-V100 lossless parity + `156.9 MiB` bitwise-deterministic GDN state checks.
  Refining predicate-correlated double-buffer tracking in `toolchain/hazards.py` to separate
  loop-carried barriers cleanly remains open.
