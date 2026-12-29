# Changelog

All notable milestones in `voltasm` are documented here. Every release builds as a
zero-libc, zero-CUDA static ELF64 executable (`nasm` + `ld` only) and passes strict
128-bit SM70 instruction round-trip and static CFG hazard verification.

## Unreleased — Post-`v0.3` Wave-3 Silicon Upgrades (Pipelined/Fused `BN=32` `V100-FP6` Suite, Parallel 2-Stage Batched Top-20, Deep-Pipelined `I3G128 v2` GEMV Suite & Full-Width `grid-Y=2` `TP=1` Dispatch)

Builds on `v0.3` (`b00590e`) with `+15` tail-appended audited SM70 SASS kernels (`228` kernels, `47`
modules, `121,104` instruction slots, `1,937,664 B` kernel `.rodata` SHA-256
`4bea53f09320632b0788d5f4da1c8000854cbb8c5c441a9cf38beaa69d95df56`, `2,421,280 B` stripped static
ELF `./voltasm`, `647` disjoint tests = `167` `test-core` + `480` strict `-W error` `emu-ci` across
`47` files, `+0 MiB/GPU` VRAM Δ across all suites):

### Added & Improved
- **Deep-Pipelined `I3G128 v2` Decode GEMV Suite + Full-Width Dual-Pointer `grid-Y=2` `TP=1` Dispatch (`ee7018e`, PR `#82`):**
  - Tail-appends `11` audited `regs=64` (`MaxR=R61 <= 61`, `< 768` L0I$, `0` spills/hazards/warnings/notes/bank conflicts) SM70 kernels across `2` modules (`+5,168` slots / `+82,688 B` `.rodata`, byte-identical `213`/`217`/`220`-kernel prefixes, `+0 B` VRAM Δ):
    1. `engine/kernels/kernels_i3g128_v2_sm70.asm` (`3` kernels, `+1,440` slots: `k_gemv_bn8_ffn_swiglu_i3g128_v2_sm70`, `k_gemv_bn8_i3g128_bm32_multi_v2_sm70`, `k_gemv_bn8_i3g128_16w_v2_sm70`): 2-SB/2-pair deep ping-pong `W` prefetch, 4-base shiftless lo2 FP16 magic-bias unpack (`-12 SHF/SB`, non-FTZ), tucked `LOP3+LDS`, wired into `qwen38_engine.asm`, `tp1_engine.inc`, and `loop_engine.inc` (`-DI3G128_V2_LEGACY` fallback).
    2. `engine/kernels/kernels_tp1_fullwidth_sm70.asm` (`8` `grid-Y=2` dual-pointer kernels, `+3,728` slots: `i8g64_16w_dual`, `i3g128_16w_dual`, `i3g128_bm32_multi_dual`, `ffn_swiglu_i3g128_dual`, `vfp6_db_dual`, `vfp6_bm32_multi_dual`, `ffn_swiglu_vfp6_dual`, `gdn_decode_fused_b8_dual`): wired into `tp1_engine.inc` (`-304` `S1`/verify QMDs `B8: 838->534`, `-22` `DFlash2` draft QMDs `DF2: 1070->742`, `-DTP1_FULLWIDTH_LEGACY` fallback, zero checkpoint repack, `0`-ULP `TP=1 == TP=2` parity), plus `tests/test_i3g128_v2_sm70.py` (`+5`) and `tests/test_tp1_fullwidth_sm70.py` (`+9`).
  - Verified via CUDA `12.9.2` `nvdisasm` (`228/228`, `0` errors), 8-leg palindrome ablation, interleaved `ABBA`, and stacked sanity over PR `#81` (`1,147/1,120 MHz`, `1× V100-16GB` `GPU 1 = 0 MiB`): `S1` `B=1` jumped **`51.19 -> 55.82 tok/s` (`+9.06%`)**, `S2` `DFlash2` **`219.51 -> 241.25 tok/s` (`+9.90%`; `243.29` / peak `244.12` in ablation, `ver 22.44 -> 19.95 ms`)**, `S2_coding` **`123.62 -> 137.12 tok/s` (`+10.92%`)**, `TP2_v3_b1` **`97.04 -> 97.83` (`+0.81%`)**, `TP2_v3_df2` **`412.76 -> 416.35` (`+0.87%`)**, `100%` bit-exact (`TP=1 == TP=2`: `2d6e7181ce6d6841`).
- **Pipelined Double-Buffered `BN=32` `V100-FP6` Suite + Parallel 2-Stage Batched Top-20 (`fa9235a`, PR `#81`):**
  - Tail-appends `4` audited SM70 kernels across `2` modules (`+1,984` slots / `+31,744 B` `.rodata`, byte-identical `213`-kernel prefix `4d04a850...`, `+0 B` VRAM Δ, `0` spills/hazards/warnings/notes/bank conflicts):
    1. `engine/kernels/kernels_bn32_v2_sm70.asm` (`3` kernels, `+1,664` slots, `regs=96`, `MaxR=R93`, `smem=0x8000`: `k_gemv_bn32_hmma_vfp6_v2_sm70`, `k_ffn_swiglu_bn32_hmma_vfp6_f16_sm70`, `k_gemv_bn32_vfp6_bm32_multi_sm70`): true 32 KiB double-buffered X SMEM (`1 BAR.SYNC/SB` vs `2`), `P5=(B>24)` Group-3 skip, 1-BAR XOR-swizzled epilogue, fused `gate+up+SwiGLU->FP16` (`-128` QMDs / `-142.6 MB` FP32 R+W in `Sarathi B=24`; `-10` QMDs in `U=4` draft), and 3-way `att_q+att_k+att_v` multi-proj (`-32` QMDs), wired into `serve_scale_runtime.inc` & `joint_spec_runtime.inc` (`-DBN32_V2_LEGACY`, `-DBN32_NO_MULTI`, `-DBN32_NO_FUSED_SWIGLU`).
    2. `engine/kernels/kernels_batch_top20_sm70.asm` (`1` kernel, `+320` slots, `regs=48`, `MaxR=R43`, `5 CTAs/SM`, `smem=0x100`: `k_top20_batch_sm70`): single-pass coalesced register-resident 2-stage parallel Top-20 (`grid=(80, B_tot)` -> `ACT_SK_OFF` -> `grid=(1, B_tot)`, `+0 B` VRAM, `-DLMHEAD_T20_LEGACY` fallback), cutting sampled `lm_head` tail from `4,154.59 µs` (`k_pr7_top20_merge_sm70`) to **`121.34 µs` (`34.24×`)**, plus `tests/test_bn32_v2_sm70.py` (`+6`) and `tests/test_batch_top20_sm70.py` (`+4`).
  - Verified via CUDA `12.9.2` `nvdisasm` (`217/217`, `0` errors), 8-leg palindrome ablation (both parts and all 3 `BN=32` sub-kernels independently positive), and interleaved `ABBA` (`1,147/1,120 MHz`, `+0 MiB` VRAM Δ): `T9_q8 Sarathi B=24` **`34.12 -> 27.31 ms` (`+24.97%`, `878.99 tok/s`)**, `T9_k8v4 Sarathi B=24` **`34.12 -> 27.17 ms` (`+25.55%`, `883.25 tok/s`)**, `T8b_q8` mixed **`371.81 -> 427.13 tok/s` (`+14.88%`)**, `T8b_k8v4` mixed **`337.22 -> 388.39 tok/s` (`+15.17%`)**, `T7_q8`/`T7_k8v4` draft **`-10.44%`/`-11.83%`** (`512/512 PASS`), `100%` bit-exact.
- **Final Cumulative Wave-3 Sweep (`v0.3 b00590e` → `main ee7018e` @ `1,147/1,120 MHz`, `0 MiB` VRAM Δ) & Docs Sync:**
  - `T9_q8 Sarathi B=24` **`34.02 -> 26.95 ms` (`705.56 -> 890.57 tok/s`, `+26.22%`)**, `T9_k8v4 Sarathi B=24` **`34.20 -> 27.47 ms` (`701.62 -> 873.84 tok/s`, `+24.55%`)**, `T8b_q8` **`365.13 -> 422.23 tok/s` (`+15.64%`)**, `T8b_k8v4` **`336.57 -> 389.30 tok/s` (`+15.67%`)**, `T8a_q8`/`T8a_k8v4` **`+1.76%`/`+1.10%`**, `T7_q8`/`T7_k8v4` **`455.45`/`533.06 tok/s`** (`draft -9.41%`/`-11.13%`), `S1` **`51.03 -> 55.75 tok/s` (`+9.25%`)**, `S2` **`219.86 -> 242.88 tok/s` (`+10.47%`, `ver -10.48%`)**, `S2_coding` **`124.07 -> 137.08 tok/s` (`+10.49%`)**, `TP2_v3_b1`/`df2` **`+0.92%`/`+0.62%`**, untouched `T1`–`T5` zero-regression, `100%` bit-exact across all `16` suites. Synced `README.md`, `CHANGELOG.md`, `docs/BENCHMARKS.md` (`§5.10f`), `docs/KERNEL_ARCHITECTURE.md`, `docs/KNOWN_ISSUES.md`, `docs/RECIPES.md`, and `docs/TESTS.md`.

---

## `v0.3` (`b00590e`) — Post-`v0.2` Wave-2 Silicon Upgrades (Batched Multi-Slot `K8V4` Full-Attention, `regs<=64` 4-CTA/SM FFN SwiGLU + Pipelined GDN Multi-Slot v2, 2-Pair Pipelined 16w `I8G64` GEMV & Docs Sync)

Builds on `v0.2` (`4f070fa`) with `+5` tail-appended audited SM70 SASS kernels (`213` kernels, `43`
modules, `113,952` instruction slots, `1,823,232 B` kernel `.rodata` SHA-256
`4d04a850fc88fec7cb0557f7b3d82894667bdf5fed30c054afddf23501e0dfbf`, `2,302,752 B` stripped static
ELF `./voltasm`, `623` disjoint tests = `167` `test-core` + `456` strict `-W error` `emu-ci` across
`43` files, `+0 MiB/GPU` VRAM Δ across all suites):

### Added & Improved
- **2-Pair Pipelined 16-Warp `I8G64` GEMV Kernel (`0d6cf03`, PR `#79`):**
  - Tail-appends `k_gemv_bn8_i8g64_16w_v2_sm70` (`engine/kernels/kernels_i8g64_16w_v2_sm70.asm`,
    `+416` slots / `+6,656 B` `.rodata`, `QMD regs=64`, `MaxR=R61 <= 61`, `smem=0x4800`, `0` spills,
    `0` hazards/warnings/notes, `0` SMEM bank conflicts, `+0 B` VRAM, byte-identical `212`-kernel
    prefix `f80551d2...`) wired into `emit_bn8_gemm` (`qwen38_engine.asm`) for `M=5120, K%512==0`
    `I8G64` projections (`48x gdn_out` + `16x att_o` across `TP=2` & `TP=1`, `-DI8G64_16W_LEGACY`
    fallback), plus `tests/test_i8g64_16w_v2_sm70.py` (`+5` `emu-ci` 0-ULP parity tests including
    `SMEM[0x47F0]` regression guard).
  - Verified via CUDA `12.9.2` `nvdisasm` (`213/213` kernels, `0` errors) and symmetric 8-leg
    palindrome Dual-V100 silicon ablation (`1,147/1,120 MHz`, `0 MiB` VRAM Δ): `T2` `B=1` jumped
    **`76.19 -> 78.46 tok/s` (`-0.380 ms/tok`, `+2.98%`)**, `T3` `DFlash2` `296.25 -> 298.73 tok/s`
    (`ver -0.160 ms`, `+0.84%`), `T4` `+0.91%`, `T5` `+0.98%`, `S1`/`S2` zero-regression, `100%`
    bit-exact. A companion single-wave `grid=(48,1)` `k_gdn_decode_fused_b8_v2_sm70` candidate was
    **pruned** after regressing `T3` (`-0.31%`) and `S2` (`-0.26%`) (see `K13` in
    [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md)).
- **`regs<=64` 4-CTA/SM FFN SwiGLU (`BN=16`) + Pipelined Triple-Overlapped GDN Multi-Slot v2 (`0563d49`, PR `#78`):**
  - Tail-appends two audited SM70 kernels (`+1,152` slots / `+18,432 B` `.rodata`, byte-identical
    `210`-kernel prefix `abcbe673...`, `+0 B` VRAM, `0` spills/hazards/bank conflicts):
    1. `k_ffn_swiglu_bn16_r64_hmma_vfp6_f16_sm70` (`BN16F_PART3_ONLY` in `kernels_bn16_fused_sm70.asm`,
       `400` slots, `181`-slot inner loop, `regs=64`, `MaxR=R61`, `smem=0x4000`, `4 CTAs/SM = 320/wave`
       → `2` waves `320+224` vs `3` waves `240+240+64`, `-DBN16_SWIGLU_R80` fallback).
    2. `k_gdn_decode_fused_multislot_v2_sm70` (`engine/kernels/kernels_gdn_multislot_v2_sm70.asm`,
       `752` slots `< 768` L0I$, `regs=64`, `MaxR=R61`, `smem=0x5100`, early Stage-0 `half=0` S prefetch,
       fused `16/16`-warp Stage 1A+1B at `B=1`, 2x ping-pong `W_ab`, `-28.6%` to `-37.0%` `BAR.SYNC`s,
       triple-overlapped `half=0 STG` + `half=1 LDG` + `z`/`SiLU(z)` pre-stage, zero-`LDG` Stage 3,
       `-DGDN_MS_V1` fallback).
  - Verified via CUDA `12.9.2` `nvdisasm` (`212/212`, `0` errors) and 8-leg palindrome Dual-V100
    ablation (both independently positive, `98.5%` additive): `T9_q8 B=16` **`885.22 -> 919.22 tok/s`**
    (`-0.670 ms`, **`+3.84%`**; `9a` `+2.89%`, `9b` `+0.97%`), `B=8/4/2/1` `+4.31%/+5.05%/+4.94%/+4.29%`,
    `TETRIS` `+2.46%`, `T7_q8` **`437.18 -> 450.67 tok/s`** (`+3.09%`, `512/512 PASS`), `T8a_q8`
    `+1.43%`, `T8b_q8` `+2.89%`, `100%` bit-exact.
- **Batched Multi-Slot `--kv-k8v4` Full-Attention & Dynamic `active_sk` Trim (`39dc8fe`, PR `#77`):**
  - Tail-appends two audited SM70 kernels (`engine/kernels/kernels_k8v4_attn_ms_sm70.asm`, `+1,296`
    slots / `+20,736 B` `.rodata`, byte-identical `208`-kernel prefix `90ebb11f...`, `+0 B` VRAM,
    `0` spills/hazards/bank conflicts): `k_qk_norm_rope_kv_write_k8v4_ms_sm70` (`336` slots, `regs=48`,
    `MaxR=R43`) and `k_fa_verify_hmma_k8v4_ms_sm70` (`960` slots, `588`-slot inner loop `< 768` L0I$,
    `regs=96`, `MaxR=R91`, `smem=0xFB00`), wired with existing `k_flash_decode_q8_0_64_red_ms_sm70` into
    `pbt_build_graph` (`serve_scale_runtime.inc`, `-DATTN_MULTISLOT_LEGACY` fallback), collapsing
    `1,024` (`B=16`) / `256` (`U=4`) serial QMDs into `48` batched QMDs/GPU with dynamic `active_sk`
    `grid_y` trimming, plus `tests/test_k8v4_attn_ms.py` (`+6` `emu-ci` 0-ULP parity tests).
  - Verified via CUDA `12.9.2` `nvdisasm` (`210/210`, `0` errors) and interleaved Dual-V100 `ABBA`:
    `T9_k8v4 B=16` **`723.90 -> 884.03 tok/s` (`-4.01 ms`, `+22.12%`)**, `Sarathi` **`+13.41%`**,
    `TETRIS` **`+9.73%`**, `T7_k8v4 4K/16K` **`+3.93%` / `+3.91%`** (`513.58` / `512.09 tok/s`,
    `512/512 PASS`), `T8a_k8v4` **`395.71 -> 415.02 tok/s` (`+4.88%`)**, `T8b_k8v4` **`+2.71%`**,
    untouched `Q8`/`T2`/`T3`/`S2`/`URC` bit-exact zero-regression.
- **Final Cumulative Wave-2 Sweep (`v0.2 4f070fa` → `main 0d6cf03` @ `1,147/1,120 MHz`, `0 MiB` VRAM Δ) & Docs Sync:**
  - `T9_k8v4 B=16` **`723.23 -> 918.15 tok/s` (`+26.95%`, matching `Q8` `918.47 tok/s` at `-256 MiB/GPU`)**,
    `T9_k8v4 Sarathi` **`+15.88%`** (`705.69`), `T9_k8v4 TETRIS` **`+15.15%`** (`18.09 ms`),
    `T9_q8 B=16` **`+4.00%`** (`918.47`), `T7_k8v4` **`494.65 -> 526.44 tok/s` (`+6.43%`)**,
    `T7_q8` **`438.44 -> 451.04 tok/s` (`+2.87%`)**, `T8a/T8b_k8v4` **`+5.40%` / `+7.74%`** (`419.09` /
    `339.55`), `T8a/T8b_q8` **`+3.59%` / `+1.56%`** (`422.23` / `370.37`), `T2` **`76.17 -> 78.52 tok/s`
    (`+3.08%`)**, `T3` **`296.12 -> 299.90 tok/s` (`+1.28%`)**, `T4` **`+1.11%`** (`245.66`),
    `T5` **`+1.58%`** (`218.21`), all `100%` bit-exact. Synced `README.md`, `CHANGELOG.md`,
    `docs/BENCHMARKS.md`, `docs/KNOWN_ISSUES.md` (adding `K13` negative result),
    `docs/KERNEL_ARCHITECTURE.md`, `docs/RECIPES.md`, and `docs/TESTS.md`.

---

## `v0.2` (`4f070fa`) — Post-`v0.1` Upgrades (`TP=1` `DFlash2`, Mixed Sampled `--serve-slots 2..4`, Bit-Accurate V100 `HMMA.884` & `MUFU` ROMs, `DFlash2` Host-DMA Overlap, `BN=16` 3-Way ATT Fusion, Offline Emulator C99 Accelerator, Multi-Slot `--kv-k8v4` + URC `kv_mode=3`, Pure-ASM `--check-hw` & Docs Audit)

Builds on locked `v0.1` (`11b6756`) with `+4` audited SM70 SASS kernels (`208` kernels, `40` modules,
`111,088` instruction slots, `1,777,408 B` kernel `.rodata` SHA-256
`90ebb11f67796d2b10c239c3b9f2113d67ac05b9bc238aea3bf73711dcbb2755`, `2,257,408 B` stripped static
ELF `./voltasm`, `609` disjoint tests = `167` `test-core` + `442` strict `-W error` `emu-ci`):

### Added
- **Zero-CUDA Pure-ASM `--check-hw` / `--bench-sdc` Hardware Thermal-Soak & SDC Diagnostic (`ee3ed4e`, PR `#75`):**
  - Tail-appends `3` audited SM70 SASS kernels (`engine/kernels/kernels_hw_sdc_sm70.asm`, `+480` slots,
    `+7,680 B` `.rodata`, `0` errors/warnings/notes/SMEM bank conflicts, preserving byte-identical
    `205`-kernel prefix `795337d6...`): `k_sdc_hbm_fill_sm70` (64-bit `IMAD.WIDE.U32` + `STG.E.128`),
    `k_sdc_hbm_verify_sm70` (`LDG.E.EF.128.SYS` local/NVLink + `ATOMG.E.ADD` first-writer latch
    `{off, exp, got, xor}`), and `k_sdc_hmma_soak_sm70` (`HMMA.884.F32.F32` thermal & golden-digest
    stress).
  - Adds pure x86-64 NASM standalone runtime (`engine/qwen38/hw_sdc_runtime.inc`) requiring zero
    `-m <model>` and zero CUDA (`--check-hw [sec]` / `--bench-sdc [sec]` in `1..86400`, default `60`;
    `--check-hw-gb 1..14`, default `12` with auto-step-down), enforcing a mandatory fail-closed bit-52
    (`0x0010000000000000`) HBM2 fault-injection self-test and `HMMA.884` golden digest
    (`0x2d59a676acac99a8`) check across Dual-V100 (`TP=2` HBM2 + bidirectional NVLink P2P + `HMMA.884`)
    and `--single-card [--gpu N]` (`TP=1`), plus `tests/test_hw_sdc_sm70.py` (`+11` `emu-ci` tests
    including GV100 reserved-register headroom enforcement).
  - Verified via CUDA `12.9.2` `nvdisasm` (`208/208` kernels, `0` errors) and live Dual-V100
    (`1,147/1,120 MHz`, `rc=0`): `--check-hw 65` (`12.0 GiB/GPU`) verified **`GPU0=17,376.0 GiB`**,
    **`GPU1=17,376.0 GiB`**, **`NVLink=1,448.0 GiB`**, **`HMMA=1,448 waves`**, **`errors=0`**;
    single-card `5 s` GPU 0 (`1,632.0 GiB`, `136` waves) and GPU 1 `4 GiB` (`752.0 GiB`, `188` waves)
    passed with `errors=0`.
- **Stage-1 Multi-Slot `--kv-k8v4` Serving & DDR4 Hybrid URC `kv_mode=3` (`17febf9`, PR `#74`):**
  - Unblocks `--kv-k8v4` (`832 B/tok/layer/GPU`, `-23.53%` KV VRAM vs `Q8_0_64`) across
    `--serve-slots 2..4`, `--batch-max >= 2`, `--bench-batch`, `--bench-joint-spec`, and
    `--prefix-cache` (URC `kv_mode=3`, `53,248 B/blk/layer`, `851,968 B/blk/rank`, `64` DMAs =
    `2,336 B <= 12 KiB` PB, isolated namespace salt via `pfx_mix_kv_salt`) with `0` new SM70 SASS
    kernels (byte-identical `.rodata`), keeping `--loop-adapter`, `--hgca`, `--df2-retrieve`, and
    conflicting KV flags rejected fail-closed (`+4` tests across `test-core` & `emu-ci`).
  - Verified live on Dual-V100 (`1,147/1,120 MHz`, **`9/9` suites PASS**): `T7` K8V4 `4K/16K/novc`
    hit **`496.17` / `493.91` / `520.24 tok/s`** (all **`512/512 flush=4/4 PASS`**), `T8` `16K` saved
    exact **`-256 MiB/GPU`** (`13,889/13,887` vs `14,145/14,143 MiB`; Stage-1 per-slot K8V4 attention
    at `398.54` greedy / `321.53` mixed, Slot 0 bit-exact), `T9` K8V4 hit `724.54 tok/s` (`B=16`) /
    `618.05` (Sarathi) / `20.62 ms` (`TETRIS`, `100%` bit-exact), and URC `kv_mode=3` hit **`5.29×`
    TTFT** (`764.94 -> 144.73 ms`, `2,225/2,259` cached, `cold == warm` bit-exact `fb204d8f4245a417`,
    User B `0` cached).
- **Optional Portable C99 Offline `SM70` Emulator Accelerator & Parallel `make emu-ci` (`1ebfb73`, PR `#73`):**
  - Adds strictly offline ISO C99 accelerator `toolchain/_emu_sm70_fast.c` (`make emu-c`,
    `-std=c99 -O3 -shared -fPIC -Wall -Wextra -Werror -lm`, `0` C in `engine/`, `0 B` ELF/`.rodata`
    delta) wired into `toolchain/emu_sm70.py` via `ctypes` with automatic pure-Python fallback
    (`VOLTASM_EMU_PURE_PY=1`, missing `$(CC)`, or `Sm70Emulator`/`GlobalMemory` subclasses), plus
    parallel `EMU_CI_JOBS` execution in `Makefile` (`-W error` per file) and `tests/test_emu_c_accel.py`
    (`+9` differential bit-exact tests covering `HMMA.884`, all `7` `MUFU` ops, `DFMA`/`FFMA`/`HFMA2`,
    traps, cooperative `_step_warp`, subclass hooks, and real ELF kernels; UBSan `0` UB).
  - Cuts live GitHub Actions `ubuntu-24.04` CI wall time **`18.2×`** (`38m18s` on PR `#71` / `30m34s`
    on PR `#72` → **`2m6s`** on PR `#73`) while achieving up to **`137.3×`** single-CTA kernel
    emulation speedup (`216.20 ms -> 1.57 ms` on `k_gemm_f16_64x64_sm70`) and `26.5×–38.5×` on heavy
    unit test suites with `100%` bit-exact parity.
- **Fused 3-Way `V100-FP6` ATT `Q/K/V` `BN=16` Multi-Projection Kernel (`5eb213a`, PR `#72`):**
  - Adds `k_gemv_bn16_vfp6_bm32_multi_sm70` (`+1` kernel, `+432` SM70 slots, `+6,912 B` `.rodata`,
    `MaxR=R77`, `regs=80`, `smem=0x4000`, `0` hazards/notes/bank conflicts) and wires it into
    `pbt_build_graph` across all `16` full-attention layers for `B_tot <= 16`, fusing `att_q (6144)` +
    `att_k (512)` + `att_v (512)` into one `224`-CTA launch (`<= 240` CTAs/wave on `80` V100 SMs,
    `-32` QMDs/step, `0 MiB/GPU` VRAM Δ, byte-identical `204`-kernel prefix `977916ef...`), plus
    expanded `tests/test_bn16_fused.py` coverage (`+1` test) and `-DBN16_NO_MULTI` / `-DBN16_LEGACY`
    fallbacks.
  - Verified live via CUDA `12.9.2` `nvdisasm` (`205` kernels, `110,608` slots, `0` errors) and
    interleaved Dual-V100 `ABBA` (`6c700ce` vs `c0029ac`, `0 MiB/GPU` VRAM Δ): `T7` verify
    **`16.135 ms`** (`-2.36%`, `B1` `512/512 PASS` **`442.72 tok/s`** `+2.09%`; `B2` encountered
    pre-existing shared-engine `Q8_0_64` `slot=2 idx=12` non-determinism tracked separately),
    `T8a` greedy **`428.31 tok/s`** (`+0.66%`, `4/4` bit-exact), `T8b` mixed `351.80 tok/s` (`-0.02%`
    vs matched `A1`, `4/4` bit-exact), `T9 B=8` **`502.05 tok/s`** (`+2.24%`), `T9 B=16` **`892.71 tok/s`**
    (`17.925 ms`, `+2.00%`), `TETRIS` **`18.570 ms`** (`-2.34%`), and `T2`/`T3`/`S2` bit-exact
    zero-regression.
- **Bit-Exact Volta `SM70` `MUFU` SFU ROM Models & `FMUL` Rounding Modes (`b43b10e`, PR `#71`):**
  - Replaces idealized `math.*` approximations for all `7` Volta `SM70` FP32 `MUFU` instructions
    (`RCP`, `RSQ`, `SQRT`, `EX2`, `LG2`, `SIN`, `COS`) in `toolchain/emu_sm70.py` with hardware-extracted
    piecewise-quadratic SFU ROM models sharing Volta's 15-bit truncated squarer `S15(v)` (`128` segments
    for `RCP`; `64` segments for `RSQ`/`SQRT` `r0`/`r1`, `EX2`, `LG2`, `SIN`/`COS`), exact FTZ and
    special-value semantics, turns-domain 25-bit `SIN`/`COS` phase reduction with quadrant mirroring,
    and IEEE-754 rounding modes on `FMUL` (`FMUL.RZ` PTX prescaling), plus `tests/test_emu_mufu_sm70.py`
    (`+9` tests in `EMU_CI_TESTS`, `0 B` ELF/SASS/VRAM Δ).
  - Verified exhaustively against live Tesla V100-SXM2-16GB (`SM 7.0`) silicon: **`0 / 38,654,705,664`**
    mismatches across all `2^32` FP32 inputs × `9` paths (`0 / 4,294,967,296` each for `RCP`, `EX2`,
    `LG2`, `SIN_RAW`, `COS_RAW`, `SIN_PTX`, `COS_PTX`, `RSQ`, `SQRT`, `4.065 s` total), **`0 / 921,600`**
    direct Python stratified cross-check (`102,400`/op), and **`65,536`** 1-bit fault-injection
    mismatches detected (closing `K12`).
- **`DFlash2` Host-DMA Overlap, Zero-D2H Top-16 Mirror, CPU `t20` Remap & Odd-`B` `ev_tau` (`c0029ac`, PR `#70`):**
  - Overlaps dual-GPU Async CE H2D DMAs (and Far-KV RoPE piggyback) + BAR1 WC readbacks, mirrors GPU 0
    Top-16 draft outputs directly to `G_CTRL_VA[0]` (eliminating serial `448 B` D2H copies), delta-caches
    speculative QMD patches, moves `t20` `perm_lut` remap onto CPU (`-1` QMD/step on sampled decode),
    and unlocks odd + even verify widths `B in {2..8}` in `ev_tau_select_b` with `0 B` SASS/VRAM Δ.
  - Verified live via interleaved `ABBA` on Dual-V100 (`100%` bit-exact across `7/7` suites): `T8a`
    greedy SSE **`426.98 tok/s`** (`+1.05%` vs `422.55`, mean TTFT `398.81 -> 390.12 ms`), `T8b` mixed
    **`362.59 tok/s`** (`+0.25%`, TTFT `403.12 ms`), `T5` sampled **`218.62 tok/s`** (`+0.45%`,
    `avg_B 6.62 -> 6.41`), `T6` `9.8K` **`215.39 tok/s`** (`+0.25%`, `DF2` QMDs `623 -> 622`), `T3`
    **`301.20 tok/s`**, `T4` **`247.45 tok/s`**, `S2` **`220.36 tok/s`**.
- **Zero-SASS Single-Card `TP=1` `DFlash2` Speculative Decoding (`6f29453`, PR `#69`):**
  - Wires co-quantized Diamond safetensors 5-layer `DFlash2` + `--frspec 1bit` into `--single-card`
    `TP=1` (`engine/qwen38/tp1_engine.inc`, `dflash2_runtime.inc`, `df2_safetensors.inc`, `main.asm`)
    with `0` new SASS kernels and `0 MiB` peer-GPU footprint.
  - Verified live on `1× Tesla V100-SXM2-16GB` (`Qwen3.8-27B-V100-Diamond-v3` + `dflash2/`):
    **`220.59 tok/s`** mean (`221.20` peak, `tau=5.52`, `14,789 / 0 MiB`, **`4.33×`** over `50.91 tok/s`
    `B=1`, **`128/128` bit-exact**); `TP=2` control suites (`T2` `77.66`, `T3` `301.03`, `T4` `247.44`)
    show `0.00%` regression.
- **Zero-SASS Sampled Decoding (`T > 0`) in `--serve-slots 2..4` (`406b058`, PR `#67`):**
  - Unblocks concurrent text-only `temperature > 0`, `top_p`, `top_k`, `presence_penalty`, and `seed`
    requests alongside greedy (`T = 0`) slots in `--serve-slots 2..4` using per-slot `Pr7RngState` +
    seen-token bitsets (`~126.5 KiB` host `.bss`, `0 B` GPU VRAM, `0` new SASS) and existing
    `k_pr7_top20_merge_sm70` while keeping the all-greedy fast path untouched.
  - Verified live on Dual-V100 (`4 × 128` tok SSE, `13,599 / 13,597 MiB` VRAM): mixed `1× T=0 + 3× T=0.7, pp=0.5`
    aggregate jumps **`194.58 -> 361.70 tok/s` (`+85.89%` / `1.86×`)**, mean TTFT drops **`1,175.31 -> 405.00 ms`
    (`-65.54%`)**, tail TTFT drops **`2,210.61 -> 405.47 ms` (`-81.66%`)**, all-greedy holds `422.55 tok/s`
    (`+0.72%`), and Slot 0 (`T=0`) matches all-greedy bit-exact (`5a7bdcf010353e89`).
- **Bit-Accurate Volta `V100` `(2, 23, 0)` `HMMA.884` & Exact Single-Rounded `DFMA`/`FFMA`/`HFMA2` (`58e3b9f`, PR `#68`):**
  - Upgrades `toolchain/emu_sm70.py` `HMMA.884` (`F32.F32`, `F16.F16`, and unlocked mixed `F32.F16`)
    from idealized FP64 late-`c` RNE to the exact V100 `N_FMA=4` denormalized `(2, 23, 0)` accumulator
    model (plus single-rounded IEEE-754 RNE `DFMA`/`FFMA`/`HFMA2` with `.SAT` and illegal `F16.F32`
    rejection).
  - Verified live on Tesla V100-SXM2-16GB: **`0 / 19,200`** mismatches (`0/6,400` each across `F32.F32`,
    `F16.F16`, `F32.F16` vs `3,381/6,400` and `3,288/6,400` previously), `0/64` layout, `0/16` `-0.0`,
    `0/10` 2-subnormal, and `0` `DFMA`/`FFMA`/`HFMA2` mismatches.
- **Docs & Hygiene Audit (`docs/v0.1-upgrade-audit`):**
  - Fixed stale `129,280-slot` help string in `Makefile` → `111,088-slot`, updated `K4` (ECC-off clock
    & thermal SDC disclosure), `K7` (`208` kernels / `111,088` slots), `K9`/`K11` (`diamond-vfp6-v2`
    resolved in PR `#48`, `--kv-k8v4` multi-slot + URC `kv_mode=3` in PR `#74`, `--single-card`
    guards), and `K12` (`MUFU` closed in PR `#71`) in `docs/KNOWN_ISSUES.md`, added verified
    `--single-card --dflash2 --frspec 1bit`, `--serve-slots 4` mixed sampled, `TP=2`
    `--nvlink-vault 8`, `--kv-k8v4` multi-slot + URC `kv_mode=3`, and standalone `--check-hw` /
    `--bench-sdc` recipes in `docs/RECIPES.md`, added locked `v0.1` → upgraded benchmark tables
    covering all merged post-`v0.1` PRs (`#67`–`#75`) plus the final clock-normalized `1,147/1,120 MHz`
    cumulative verification sweep (`ee3ed4e` vs `v0.1`: `T7` `+1.65%`, `T9 B=16` `+2.18%`, `TETRIS`
    `-4.03%`, `S2` `220.74 tok/s` [`4.34×`], `T8b` `362.94 tok/s`, `K8V4` `-256 MiB/GPU` & `5.25×`
    URC TTFT, `--check-hw 15` `0` errors) in `docs/BENCHMARKS.md`, and synced `README.md` ELF size
    (`2,257,408 B`), kernel/module/slot counts (`208` / `40` / `111,088`), test counts (`609`),
    `make emu-c`, and CLI flags.

---

## `v0.1` (`11b6756`) — Diamond `v2`/`v3`, Native FA2/`K8V4`/`D-LSA`/`FR-Spec 1-Bit`, Single-Card `TP=1`, Concurrent Serving & Mind-Git Vault

Milestone locking `voltasm v0.1` (`11b6756`, `2,220,664 B` ELF, `39` kernel modules, `204` SM70
kernels, `110,176` slots, `1,762,816 B` kernel `.rodata`, zero allowlist across all 3 static auditors):

### Added & Improved (PRs `#16`–`#66`)
- **Native Diamond `v2` (`0x4800/-9.0h`, PR `#48`) & Compact `v3` (`INT3 g=128` hybrid, PRs `#52`, `#55`, `#56`, `#57`):**
  Zero-overhead auto-detected live inference across `v1`, flagship `v2`, and single-card `16 GiB` `v3`
  with `--single-card [--gpu N]` (`TP=1`, `0`-ULP bit-exact vs `TP=2`, `50.91 tok/s` `B=1` in `12,994 / 0 MiB`).
- **Native Long-Context FA2, `HMMA.884` Verify, `--kv-k8v4`, `--attn-dlsa` & `--frspec 1bit` (PRs `#26`, `#28`, `#30`, `#31`, `#34`, `#35`, `#47`, `#51`, `#53`, `#54`):**
  Native chunked `Q8_0_64`/`FP4-NoPE` FA2 prefill (`2,720.8` / `2,214.3 tok/s` at `16K`/`32K`),
  single-pass `HMMA.884` verify & GQA-4 SWA `DFlash2` attention, `--kv-k8v4` (`-23.53%` KV VRAM,
  `-1,024 MiB/GPU` @ `256K` alloc), `--attn-dlsa` (`128K` `+30.0%` `B=1` / `+21.4%` `DF2`, `188/188` needles),
  and lossless multilingual `--frspec 1bit` `lm_head` shortlist (`default 1k`, `+78 MiB/GPU`).
- **Concurrent Multi-Slot `--serve-slots 2..4`, Batched Multi-Slot Kernels & `BN=16` Scaling (PRs `#17`–`#23`, `#27`, `#38`–`#45`, `#50`):**
  Live concurrent `--serve-slots 2..4` HTTP/SSE (`419.55 tok/s` greedy, `433.88 tok/s` `--bench-joint-spec 4`),
  batched multi-slot GDN/attention/draft kernels, pipelined `BN=16` GEMM lifting `B=16` continuous batching to
  **`875.33 tok/s`** (`18.28 ms/step`, `+61.15%` vs `v0.6.0`) and Sarathi to **`704.60 tok/s`**,
  in-flight prefill coalescing, `--df2-retrieve` Far-KV retrieval, `--ev-tau` dynamic draft width,
  lossless `T > 0` `M8-SAM`, and async ping-pong `NVC3B5` safetensors loading.
- **Mind-Git Rollback Vault (`--nvlink-vault`, PRs `#61`, `#66`) & Peer Speculative SASS (`--spec-sass`, PRs `#62`–`#65`):**
  Zero-SM-tax `NVC3B5` rollback vault in both `TP=1` (peer GPU 1 NVLink `144 GB/s`) and `TP=2`
  (rank-parallel local HBM2 `save=466 µs` [`349.7 GB/s`], `restore=474 µs` [`343.8 GB/s`], `16/16 EXACT`),
  plus double-buffered SM70 arena hot-swap, pure-NASM SM70 legality verifier, M1–M5 mutator, peer shadow judge
  (strict `0`-ULP + `NaN`/`±Inf` rejection on every ABBA pair), and `SYS_clone` evolver.
- **Hardened Static Auditors & Kernel Pruning (PRs `#29`, `#32`, `#33`, `#37`, `#46`, `#49`, `#58`–`#60`):**
  Pruned `32` unreachable kernels (`-53,872` slots), removed the legacy auditor allowlist completely,
  enforced `FSEL`/`FMNMX`, `FP16x2 >= 9c`, MIO store-data, and barrier arm-window laws, added bounded
  `SR_GLOBALTIMERLO` NVLink watchdogs, and added `docs/DIAMOND_V1_TO_V3_MANUAL.md` and `32K` agent compaction recipes.

---

## Pre-`v0.1` — `--kv-fp4-nope` Value Centering, GV100 Guards, Recipes Playbook & Descriptive Filenames

### Added (`--kv-fp4-nope` Per-Channel `V`-Mean Centering, GV100 Guards & `docs/RECIPES.md`)
- **Zero-inner-loop-overhead per-channel `V`-mean centering for `--kv-fp4-nope` (`engine/kernels/kernels_v100_ext_sm70.asm`, `engine/kernels/kernels_diamond_vfp6_sm70.asm`, `engine/qwen38/safetensors_vfp6.asm`, `engine/qwen38/qwen38_engine.asm`, `engine/qwen38/main.asm`, `engine/qwen38/spec_ctrl_runtime.inc`, `engine/qwen38/serve_scale_runtime.inc`, `engine/qwen38/loop_engine.inc`):**
  - Exploits softmax sum-to-one (`sum_t p_t = 1`): subtracts `mu[fa, kv_h, d]` before OCP `FP4-E2M1 g=32` quantization in `k_pr7_kv_pack_fp4_nope_sm70` (`c0[0x1c8]`) and adds `+mu` **once** in `k_flash_decode_q8_0_64_red_sm70` (`c0[0x190]`) strictly after `1 / l_sum` online LSE split-K normalization and strictly **before** the `sigmoid(gate)` output gate (`0` inner-loop FLOPs, `0` extra KV bytes, `0` change when `v_center_va == 0`).
  - Added strict fail-closed pure-NASM safetensors loader `st_parse_kv_v_center_file` (bounded header, regular-file check, single required tensor `"kv_v_center"`, `F32`, exact `[16, 4, 256]`, exact `65,536 B` payload, rejects NaN/Inf/extra keys/duplicates/wraparound atomically without partial output writes), TP=2 slicing (`kv_h [0,1]` -> GPU 0, `kv_h [2,3]` -> GPU 1, `32 KiB/GPU` stored in `g_kv_v_center_va: resq 2` outside `g_dev` to preserve `G_STRIDE = 256`), `gpu_dma_copy` / `g_gpu_poisoned` error checks, and 64-bit FNV-1a payload hash mixed into the Hybrid URC prefix-cache namespace salt (`g_kv_v_center_hash`).
  - Added `--kv-v-center <path>` and `--no-kv-v-center` CLI flags (auto-loads `<model_dir>/kv_v_center.safetensors` when present under `--kv-fp4-nope`; skips silently on `ENOENT`, fails closed if corrupt or if an explicit path is missing/invalid).
  - Live Dual-V100 verification (`2,197`-tok held-out offline FP4-E2M1: **`+3.518 dB`** pooled / **`-55.51%` MSE**, `L59` `+2.310 dB`, `L63` `+6.996 dB` / `-80.03%` MSE): across `5` disjoint `593–2,439`-tok prompts, mean greedy first-divergence improves `69.60 -> 90.00` tok (`prose`: `24 -> 126`), greedy agreement `54.46% -> 69.84%`, and teacher-forced top-1 across `40` prefix cuts **`38/40 (95.0%) -> 40/40 (100.0%, +2W/-0L)`** at `75.89` vs `75.96 tok/s` (`-0.09%`), with `64/64` `--dflash2` parity (`262.51 tok/s`, `tau = 4.50`), `512K` boot pass (`76.31 tok/s`), `6/6` `--bench-v100` pass, and `0.0%`-class symmetric `ABBA` parity vs `83db43f` across `UD-Q5_K_M`, Diamond `B=1`/`DFlash2`, and unified/GGUF Vision.
- **Two defensive Volta GV100 hardware guards:**
  - `engine/driver/nvrm.asm` (`gpu_fill_qmd_base`): rounds `shared_memory_size` up to a 256-byte boundary `(smem + 255) & ~255` after the `>= 0x400` clamp so unaligned `QMDv02_02` shared memory cannot truncate into a GPU timeout.
  - `toolchain/audit_sass_sm70.py`: added static error guard `check_adj_load_half2_wait` rejecting adjacent (`dist == 1`) `LDG`/`LDS` (`wr < 6, stall < 2`) immediately followed by `HADD2.F32`/`HFMA2`/`HMUL2` waiting on `1 << wr` (`0` hits across all `183` shipped kernels).
- **Tests, Provenance & Practical Playbook:**
  - Added `tests/test_kv_value_centering.py` (`4` tests covering `emu_sm70` `split_k=3` gated/ungated pipeline, native ELF `st_parse_kv_v_center_file` valid + `20` atomic negative cases, and native ELF `gpu_fill_qmd_base` 256B rounding; wired into `make emu-ci` -> `86` tests `-W error`, `160` total) and `test_rejects_adjacent_load_half2_wait` in `tests/test_auditors_sm70.py`.
  - Re-pinned `toolchain/PROVENANCE.json` (`183` kernels, `129,328` SM70 slots, `2,069,248 B` `.rodata`, SHA-256 `16388994d99e244ce1736942e93c228ef45e08b15516073ca261f0ade86ae893`; CUDA `12.9.2` `nvdisasm` audit: `0` errors, `53` warnings, `1,113` notes; `./voltasm` `2,372,536 B`).
  - Added [`docs/RECIPES.md`](docs/RECIPES.md) (quick-pick decision table, main OpenAI `--serve` recipe with `curl`/Python SDK snippets, and verified CLI playbooks for coding agents, `256K–512K` context, ACE/GEPA reasoning, sampled generation, vision, `B=16` batching, GGUF, looping, and diagnostics), registered in `NOTICE` and linked from `README.md`.

### Refactored / Renamed (Descriptive Filenames & `--bench-v100`)
- **Promoted `--bench-v100` (`[V100-BENCH]`) as the primary CLI microbenchmark self-test flag** in `engine/qwen38/main.asm` (`--help` banner & `diamond-vfp6-v2` fail-closed error hint) and `engine/qwen38/qwen38_engine.asm` (`[V100-BENCH]` log prefix). Retained `--bench-pr7` as a hidden backward-compatible CLI alias dispatching the identical `6`-suite verifier (`7` SM70 extension kernels).
- **Renamed all `28` remaining sprint/PR/track-tagged filenames via `git mv`** across `engine/kernels/` (`21`), `engine/qwen38/` (`2`), `tools/` (`1`), and `tests/` (`4`), preserving the exact `engine/kernels/kernels_all_q38.asm` `%include` order and leaving **`build/kernels_all_q38.o` `.rodata` 100% byte-identical** (`29` modules, `183` kernels, `129,280` slots, `2,068,480 B`, SHA-256 `f907e5ca72d6558fb36116ec6753516db3d0893143bff03f2d6c71abbc691ad8`). Updated `Makefile`, `toolchain/PROVENANCE.json`, `NOTICE`, `README.md`, `docs/*.md`, and tests; added an opaque-filename regression guard in `tests/check_hygiene.py`.

| Previous Filename | New Descriptive Filename |
|---|---|
| `engine/kernels/kernels_p1_256x128_sm70.asm` | `engine/kernels/kernels_gemm_256x128_soa16_sm70.asm` |
| `engine/kernels/kernels_p2_nvlink_sm70.asm` | `engine/kernels/kernels_nvlink_overlap_sm70.asm` |
| `engine/kernels/kernels_p3_nongemm_sm70.asm` | `engine/kernels/kernels_nongemm_fused_sm70.asm` |
| `engine/kernels/kernels_pr7_v100_sm70.asm` | `engine/kernels/kernels_v100_ext_sm70.asm` |
| `engine/kernels/kernels_q4_gdn_wy_sm70.asm` | `engine/kernels/kernels_gdn_wy_sm70.asm` |
| `engine/kernels/kernels_q6_streamk_sm70.asm` | `engine/kernels/kernels_gemm_streamk_sm70.asm` |
| `engine/kernels/kernels_q8_fa2_256_sm70.asm` | `engine/kernels/kernels_fa2_256_sm70.asm` |
| `engine/kernels/kernels_q9a_ab_hmma_sm70.asm` | `engine/kernels/kernels_gdn_ab_hmma_sm70.asm` |
| `engine/kernels/kernels_q19_decode_rocket_sm70.asm` | `engine/kernels/kernels_decode_hmma_sm70.asm` |
| `engine/kernels/kernels_q20_gdn_f16_sm70.asm` | `engine/kernels/kernels_gdn_f16_sm70.asm` |
| `engine/kernels/kernels_q20_h884_sm70.asm` | `engine/kernels/kernels_gemm_256x128_h884_sm70.asm` |
| `engine/kernels/kernels_q22_decode_bw_sm70.asm` | `engine/kernels/kernels_decode_rd32_sm70.asm` |
| `engine/kernels/kernels_q23_m6lite_sm70.asm` | `engine/kernels/kernels_gdn_decode_fused_sm70.asm` |
| `engine/kernels/kernels_q26_bn16_bn32_sm70.asm` | `engine/kernels/kernels_batched_decode_sm70.asm` |
| `engine/kernels/kernels_q28_loop_adapter_sm70.asm` | `engine/kernels/kernels_loop_adapter_sm70.asm` |
| `engine/kernels/kernels_top7_sm70.asm` | `engine/kernels/kernels_spec_decode_ext_sm70.asm` |
| `engine/kernels/kernels_tracka_fused_dq_sm70.asm` | `engine/kernels/kernels_gemm_fused_dq_sm70.asm` |
| `engine/kernels/kernels_trackab_fused_128x256_sm70.asm` | `engine/kernels/kernels_gemm_fused_128x256_sm70.asm` |
| `engine/kernels/kernels_trackb_128x256_sm70.asm` | `engine/kernels/kernels_gemm_f16_128x256_sm70.asm` |
| `engine/kernels/kernels_trackc_gdn_nvlink_sm70.asm` | `engine/kernels/kernels_gdn_nvlink_sm70.asm` |
| `engine/kernels/kernels_trackd_dflash2_sm70.asm` | `engine/kernels/kernels_dflash2_sm70.asm` |
| `engine/qwen38/pr4_scale_runtime.inc` | `engine/qwen38/serve_scale_runtime.inc` |
| `engine/qwen38/top7_runtime.inc` | `engine/qwen38/spec_ctrl_runtime.inc` |
| `tools/pr7_v2_codec.py` | `tools/vfp6_v2_codec.py` |
| `tests/test_pr4_runtime.py` | `tests/test_serve_scale_runtime.py` |
| `tests/test_pr5_loop_runtime.py` | `tests/test_loop_runtime.py` |
| `tests/test_pr7_sampler.py` | `tests/test_sampler_x86.py` |
| `tests/test_pr7_v100_upgrades.py` | `tests/test_v100_ext_upgrades.py` |

### Removed / Refactored (Dead SM70 Kernel Pruning)
- **Pruned `55` unconditionally dead `k_*` Volta `SM70` kernels (`-41,648` instruction slots = `-666,368 B` / `-650.75 KiB`, `24.37%` of kernel `.rodata`):**
  - Removed `3` fully unused kernel modules (`kernels_gemm_f16_128x128_sm70.asm` [`1`], `kernels_q3_conv_ab_sm70.asm` [`3`], `kernels_q21_compact_decode_sm70.asm` [`9`]) after hoisting the `9` reused `Q21_*` helper constants/macros (`Q21_F32_{8,16,32,64}`, `Q21_F16X2_{ONE,NEG_1P5}`, `Q21_HMMA_RC4`, `Q21_BN8_8W_KRED_EPILOGUE`, `Q21_REPACK_Q45K_HDR_TO_R24`) verbatim into `engine/kernels/kernels_q22_decode_bw_sm70.asm`.
  - Pruned `42` additional unconditionally dead `k_*` kernels (and their strictly dead local helper macros) across `13` mixed modules plus all `46` orphaned `extern` declarations in `engine/qwen38/qwen38_engine.asm` (and corrected its stale `1 MiB` program-buffer comment to `3 MiB`).
  - Reclaimed `650.75 KiB` inside `PROG_ARENA_BYTES` (`3,145,728 B` = `3.00 MiB`), reducing arena occupancy from **`86.94%` (`410,880 B` free)** to **`65.76%` (`1,077,248 B` / `1.027 MiB` free)** across **`29` modules / `183` kernels / `129,280` slots / `2,068,480 B` `.rodata`** (`rodata_sha256`: `f907e5ca72d6558fb36116ec6753516db3d0893143bff03f2d6c71abbc691ad8`).
  - Shrunk stripped static ELFs: `./voltasm` **`3,039,704 B -> 2,372,056 B` (`-667,648 B` / `-652.00 KiB`)**, `build/voltasm-prof` **`3,043,800 B -> 2,376,792 B` (`-667,008 B`)**.
  - **Zero functional change & full fallback preservation:** Proved **`183 / 183`** surviving `k_*` kernels **100% full-span SHA-256 bit-identical** against `cf537d9` (`171` default active + `12` compile-time `-D`-gated fallbacks under `-DQ20_H884=0`, `-DQ20_GDN_F16=0`, `-DQ23_FUSED_GDN=0`, `-DB8_ATTN_HMMA=1`, `-DB8_AB_HMMA=1`, `-DB8_NORM_4W=1`, all link-verified). Re-pinned `toolchain/PROVENANCE.json` (`toolchain/isa.py` untouched) and reduced `sass.py` advisory diagnostics (`0` errors, warnings `97 -> 53`, register-bank notes `1,453 -> 1,113`).

### Added / Hardened (Maintainer-Review Parity — `da5bd4c`)
- **NVLink P2P Verification & GPU-Timeout Poison Fail-Closed (`engine/driver/nvrm.asm`, `async_ce_nvrm.inc`, `http_openai.inc`, `serve_runtime.inc`, `pr4_scale_runtime.inc`, `main.asm`):**
  - Propagated GPU wait timeouts across init and dual-GPU rank waits, verified NVLink P2P peer mappings (`0 MiB` leaked over `1,000 MiB` churn probe; `test_nvlink` `76,196 MB/s` 1 GiB P2P DMA), and added a sticky GPU-timeout poison flag failing closed with HTTP `503` in `--serve` (`.text = 16,308 B` / `15.93 KiB < 16 KiB`) and non-zero CLI exit.
- **Vision Metadata, Shape, Per-Slot Completeness & Chunked DMA Guards (`engine/qwen38/vision_runtime.inc`, `vision_engine.inc`):**
  - Validated `clip.vision.*` GGUF metadata and exact tensor shapes/byte lengths across both GGUF (`334` tensors) and safetensors (`333` tensors), tracked completeness per tensor slot (rejecting duplicates), and checked every chunked `gpu_dma_copy` return value so failed readbacks never poison the DDR4 embedding cache.
- **Toolchain & Test Coverage (`toolchain/codec.py`, `toolchain/images.py`, `tests/test_toolchain.py`, `tests/test_pr4_runtime.py`):**
  - Added targeted arch-mismatch error message in `codec.py`, documented aliased `k_*` symbol deduplication in `images.py`, and expanded CPU CI coverage to **`155` unit tests** (`152` passed + `3` optional skipped in zero-CUDA stdlib CI; `82/82` strict `-W error` `emu-ci`; `./voltasm` = `3,039,704 B`, `build/voltasm-prof` = `3,043,800 B`, byte-identical `2,734,848 B` kernel `.rodata`).

### Changed / Removed (Docs, Hygiene & Dead-Tool Cleanup)
- **Removed superseded `tools/diamond_loop/tree_search_verifier.py` (`-1,936` lines):** Replaced by the hardened, CI-tested `tools/diamond_loop/tree_verifier.py`; dropped its export from `tools/diamond_loop/__init__.py`.
- **Documentation, `NOTICE` & Hygiene Alignment:** Synced post-`da5bd4c` ELF sizes, test counts, kernel/slot counts (`32` modules, `238` kernels, `170,928` slots, `2,734,848 B` `.rodata`), `xorshift128+` PRNG name, `272.0 MiB` (`285.2 MB`) HGCA KV size, `1.83×` / `+0.199%` rounding, `v0.8.1` fail-closed guards, and `11` missing `NOTICE` entries; removed a post-Ampere contrast note from `docs/SM70_CONTROL_WORD.md`; tightened `tests/check_hygiene.py`; deduplicated 4 silently shadowed `def test_*` methods in `tests/test_diamond_loop.py` (`-66` lines, same `8` unique tests); renamed stale `231`-kernel test identifier in `tests/test_engine_runtime.py`; fixed 2 stale comments in `engine/` (`hgca_avx2.inc`, `qwen38_engine.asm`) and dropped unused `constants.inc` prerequisite on `safetensors_vfp6.o` in `Makefile`.

---

## v0.8.1 — Silicon Hardening (`--kv-fp4-nope` `B=1..8` + URC Isolation, Looped `T>0` Sampling, `diamond-vfp6-v2` Guard & Python 3.14 `-W error`)

Hardens `v0.8.0` across **`238` SM70 kernels** (`32` modules, `170,928` instruction slots [`+64`], `2,734,848 B` [`2.608 MiB <= 3.000 MiB`] kernel `.rodata`, `3,032,872 B` stripped static ELF, **`0` errors / `97` warnings (`+0`) / `1,453` notes (`+0`)** across all 3 CUDA `12.9.2` `nvdisasm` auditors) after live Dual-V100 post-release review:

### Fixed
- **Full `B=1..8` `--kv-fp4-nope` + Fused K-RMSNorm/RoPE64 (`engine/kernels/kernels_pr7_v100_sm70.asm`, `qwen38_engine.asm`, `main.asm`, `serve_runtime.inc`):**
  - Added optional fused K-RMSNorm(`256`, `eps=1e-6`) + split-half RoPE64(`0..63`) gated on uniform `c0[0x1b0] k_norm_va != 0` (`smem=0x400`; `0` keeps exact `smem=0x100` raw mode) to `k_pr7_kv_pack_fp4_nope_sm70` with disjoint SMEM regions (`0x0080`/`0x0100`).
  - Replaced the broken `B=1`-hardcoded K-norm Q-branch hack in `.b8_attn_kvfp4` with `PT_GRID_Y_B`-patched `B=1..8` graphs, eliminating `--kv-fp4-nope --dflash2` output corruption (`24/24` and `11/11` bit-exact vs plain `--kv-fp4-nope`, `153.68 tok/s` `DFlash2` on short decode) and lifting `1054`-token prefill `6.36×` (`74.69 -> 475.07 tok/s` plain / `471.03 tok/s` `DFlash2`, exact needle recall `849271`).
  - Capped `--kv-fp4-nope` prefill chunks to `B <= 8` in both `main.asm` and `serve_runtime.inc` so `q38_df2_ingest_tap_slice` receives exact per-chunk taps.
- **`--kv-fp4-nope` Hybrid DDR4 Prefix-Cache (`URC`) Save/Restore (`engine/qwen38/pr4_scale_runtime.inc`):**
  - Added native `FP4-NoPE` (`40,960 B/blk/layer`, 16 layers × 6 sub-planes = 96 bare 1D `NVC3B5` DMAs = `3,488 B <= 12 KiB` pushbuffer) support to `q38_pfx_init_engine`, `pr4_pfx_ce_submit_kv_blk`, and `q38_pfx_lookup_and_restore` (`g_kv_fp16_valid_end = 0`), eliminating cross-user KV cache leakage on warm prefix-cache hits under `--serve --kv-fp4-nope --prefix-cache` (`10.4×–11.9×` warm TTFT reduction with isolated `User A` / `User B` recall and warm `DFlash2` sampling).
- **Project Diamond-Loop (`T >= 2`) Stochastic Sampling & Probabilistic `DFlash2` (`engine/qwen38/loop_engine.inc`, `qwen38_engine.asm`):**
  - Recorded `g_loop_main_lmh_qmd` and `g_loop_spec_lmh_qmd` in `lp_build_graph` (invalidating `g_lmh_t20_patched = -1` on dynamic `T` graph rebuild), synced via `q38_sync_lmh_t20_mode` in `q38_loop_forward_batch` and `q38_loop_spec_verify`, and dispatched `q38_sample_target_row` when `g_sampling_active != 0` — fixing silently-ignored `T > 0` sampling in plain looped mode and `<|endoftext|>` (`248044`) corruption under looped `--dflash2` (both CLI and `--serve` warm URC hits).
  - Suppressed `g_sampling_active` on intermediate `B > 8` chunks in `.fb_loop_chunk` and `.fb_do_lc_chunk`, and restored `QMD_DW11 = 0` in `q38_sync_lmh_t20_mode` when toggling back to greedy (`T == 0`).
- **Fail-Closed `diamond-vfp6-v2` & `--loop-adapter --kv-fp4-nope` Guards (`engine/qwen38/main.asm`):**
  - Rejects `diamond-vfp6-v2` (`0x4800` scale-shifted) checkpoints on normal inference launch (preventing silent `128×` scale mis-decode by `v1` kernels) unless `--bench-pr7` is specified, and cleanly rejects unsupported `--loop-adapter` + `--kv-fp4-nope` combinations.
- **Python 3.14 `-W error` `ctypes` Struct Layout (`tools/sandbox_guard.py`):**
  - Added `_layout_ = "ms"` alongside `_pack_ = 1` on `_LandlockPathBeneathAttr` so `make emu-ci` passes with `0` warnings under Python 3.14 as well as Python 3.12.
- **PRNG Documentation Accuracy (`CHANGELOG.md`, `docs/KERNEL_ARCHITECTURE.md`):**
  - Corrected PRNG reference from `xoshiro256**` to `xorshift128+` matching `engine/qwen38/sampler_x86.inc`.

---

## v0.8.0 — Warm-URC `DFlash2`, Async Wire-TTFT, Lossless Probabilistic Sampling, SM70 Microarch Kernels & Silicon-Ops QA Gate

Expands `./voltasm` to **`238` SM70 kernels** (`32` modules, `170,864` instruction slots, `2,733,824 B`
[`2.607 MiB <= 3.000 MiB`] kernel `.rodata`, `3,031,576 B` stripped static ELF, **`+0` new warnings /
`+0` new notes** across all 3 Volta auditors, `150` total tests / `82` strict `-W error` `emu-ci` tests)
while maintaining `100%` backward compatibility with `diamond-vfp6-v1` and `UD-Q5_K_M.gguf` (`7/7`
symmetric `ABBA` suites bit-exact within `<= 0.20%` noise band).

### Added
- **Warm-URC `DFlash2` 5-Layer KV Ring Snapshot (`engine/qwen38/urc_df2_ring.inc`, `prefix_cache_x86.inc`, `pr4_scale_runtime.inc`, `serve_runtime.inc`):**
  - Appends the `20 MiB/GPU` 5-layer `DFlash2` KV ring (`PFX_SLF_HAS_DF2_RING`, `0.00 MiB` extra GPU VRAM) to DDR4 Hybrid URC slots so warm multi-turn prefix-cache hits stay on `DFlash2` (**`244.1–393.1 tok/s`**, `3.3×–5.2×` faster than `74.5 tok/s` `B=1` fallback) while cutting TTFT `4.1×–5.0×` (`694.6–975.5 ms -> 167.8–210.9 ms`, `96/96` bit-exact on `512`-aligned `cached=1536`).
- **Async Wire-TTFT & `COPY4` KV Checkpoint Split (`engine/qwen38/serve_async_ttft.inc`, `engine/driver/nvrm.asm`, `serve_runtime.inc`):**
  - Emits Token 1 on the wire *before* `q38_pfx_save_checkpoint_async`, saves mutable GDN+conv+DF2 ring+tail block synchronously, streams immutable completed 64-token KV blocks asynchronously on `COPY4` behind live decode (`PFX_SLF_DMA_INFLIGHT` eviction-safe, polled inside `gpu_wait_u64`), and defers `q38_df2_flush` + `q38_pfx_async_fence` past `[DONE]` (`sse-gap-probe` PASS: `0.015 ms` `[DONE]` tail, `0` violations, `388.6` SSE events/s).
- **Real Stochastic Sampling & Lossless Probabilistic `DFlash2` Rejection (`engine/qwen38/sampler_x86.inc`, `http_openai.inc`, `serve_runtime.inc`, `dflash2_runtime.inc`, `main.asm`, `k_pr7_top20_merge_sm70`):**
  - Wires `temperature`, `top_p`, `top_k`, `presence_penalty` (`[-2.0, +2.0]`), and `seed` (`SplitMix64` -> `xorshift128+`) in both `--serve` and CLI (`--temp`, `--top-p`, `--top-k`, `--presence-penalty`, `--seed`), preserving `100%` bit-exact greedy fast path at `temperature == 0.0` (`80/80` exact vs plain).
  - Live probabilistic `DFlash2` runs at `156.2–232.1 tok/s` (`T=0.7, top_p=0.95`), `163.3–188.2 tok/s` (`top_k=20, presence_penalty=1.0`), and `162.8–169.0 tok/s` (`T=1.0`) with `100%` identical repeatability for fixed `seed` and genuinely diverse coherent completions across distinct seeds.
- **`FMNMX` `[-65504, 65504]` Residual Tap Guard & `FR-Spec` Qwen3.8 Special-Token Pinning (`k_pr7_tap_f32_to_f16_clamped_sm70`, `engine/qwen38/frspec_special_pin.inc`, `top7_runtime.inc`):**
  - Prevents FP16 `±Inf`/NaN corruption in `DFlash2` residual taps (`regs=40`, Volta `+2` reserve verified) and pins all `33` Qwen3.8 special tokens (`248044..248076`) into the `FR-Spec` supplement (`43/43` bit-exact crossing `<think>`, `</think>`, `<|im_end|>` at `382.45 tok/s`, `tau=6.14`).
- **7 Audited Volta `SM70` Microarchitecture Kernels & Opt-In Modes (`engine/kernels/kernels_pr7_v100_sm70.asm`, `fast_divmod_x86.inc`, `safetensors_vfp6.asm`, `tools/pr7_v2_codec.py`, `--bench-pr7`):**
  - **`--kv-fp16q` (`k_pr7_flash_decode_fp16q_q8kv_sm70`):** `HMMA.884` FP16-Q + `V`-byte register prefetch FlashDecode cutting Layer-63 `Q8_0_64` `max_abs_err` **`42.7×`** (`0.125774 -> 0.002944`, resolving the `K9` `Q8_0_64` `Q`-quantization gap), matching `--kv-fp16` `128/128` bit-exact, and beating `--kv-q8` on `L=4015` `DFlash2` (`+3.7%`) and `L=16012` prefill (`+1.4%`), while keeping `--kv-q8` (`IDP4A`) default for zero `B=1` long-context regression.
  - **`--kv-fp4-nope` (`k_pr7_kv_pack_fp4_nope_sm70` + `k_pr7_flash_decode_q8rope_fp4nope_sm70`):** Asymmetric `Q8-RoPE + FP4-NoPE` KV (`-41.18%` KV VRAM, `640 B/tok/layer`) unlocking native **`512K` (`--max-seq 524288 --embed-host --rope-fp64`)** on `2× V100-16GB` (`75.87 tok/s` live).
  - **`k_pr7_fast_divmod_u32_sm70`**, opt-in `diamond-vfp6-v2` `0x4800` scale-shifted codec (`tools/pr7_v2_codec.py`, `k_pr7_i8g64_v2_unpack_test_sm70`), and live `--bench-pr7` 6-suite Dual-V100 self-test (`6/6` PASS).
- **Silicon-Ops QA Gate & 29 Pure-NASM/Python CI Tests (`tools/v100_ops_qa_gate.py`, `tests/test_pr7_sampler.py`, `tests/test_pr7_v100_upgrades.py`):**
  - Adds hardware preflight, forced-decode KLD self-consistency, live SSE wire-TTFT/gap probe, and HF release audit tooling plus `29` strict `-W error` zero-`gcc` tests wired into `make test`, `make emu-ci`, and GitHub Actions CI.

---

## v0.7.2 — Zero-GPU Volta `SM70` Functional SASS Emulator, Ampere `SM80`/`SM86` QMD v3.00 & Linux Sandbox Guard

Adds a zero-dependency CPU functional Volta `SM70` SASS warp emulator, a bit-exact
Ampere `SM80`/`SM86`/`SM87` QMD v3.00 + PTIMER profiling toolkit, and a native Linux
worker sandbox guard (`53` new tests with `0` skipped on `make emu-ci` -> `121` total CI tests,
`118` run / `3` optional skipped on zero-CUDA stdlib `make test`, `168,960 / 168,960` SM70 slots
cross-decoded across all fields against `toolchain/codec.py` with `0` diffs), preserving
`voltasm`'s sole MIT license.

### Added
- **Zero-GPU Functional Volta `SM70` 32-Lane SASS Warp Emulator (`toolchain/emu_sm70.py`, `tests/test_emu_sm70.py`, `21` tests):**
  - Independent 128-bit Volta `SM70` binary decoder and ELF64 `.rodata` kernel loader decoding all `231` production kernels (`168,960 / 168,960` instruction slots) plus all `168` `SM70` ISA forms with `0` control-word, guard-predicate, opcode, operand, or modifier diffs against `toolchain/codec.py`.
  - Executes 32-lane Volta warps (`HMMA.884.F32.F32` & `HMMA.884.F16.F16` across all four `ROW`/`COL` layouts, `BAR.SYNC`, ITS `BSSY`/`BSYNC`/`WARPSYNC`, FP64 pipeline, non-FTZ FP16x2 subnormals, `IDP4A`, `ATOMG`, `SHFL`, 32-bank SMEM conflict counter) with dynamic scoreboard RAW/WAR/bar-6 checking and adversarial uninit/OOB/alignment/deadlock safety traps.
  - Verified end-to-end on CPU against all `3` `.sass` examples (`hello.sass`, `hmma_884_sm70.sass`, `nvlink_add1_sm70.sass`) and `5` real NASM-assembled production kernels (`k_mrope_3d_interleaved_sm70`, `k_rmsnorm_swiglu_heads_f16_q38`, `k_vit_bias_gelu_tanh_sm70`, `k_gemm_f16_64x64_sm70`, `k_dq_q4_k_f16`).
- **Ampere `SM80`/`SM86`/`SM87` QMD v3.00, Zero-Stall PTIMER Profiling & Porting Guide (`toolchain/qmd_ampere.py`, `tests/test_qmd_ampere.py` [`19` tests], `docs/AMPERE_SM80_SM86_PORTING.md`):**
  - Bit-exact `NVC7C0_QMDV03_00` (`SM80`/`SM86`/`SM87`) and `NVC3C0_QMDV02_02` (`SM70`, cross-checked against `engine/driver/nvrm_consts.inc`) pack/unpack builders with zero-bit-overlap verification and 100-case randomized round-trip fuzzing.
  - Enforces the Ampere hardware top-2 GPR reservation (`reg_count >= max_gpr + 3`), implements `gv100_get_hw_smem_sizes` `(kb // 4) + 1` SMEM carveout encoding, dual `release0` (16B PTIMER) + `release1` (semaphore) profiling ring decoding, `warp_esr[15:0]` integer enum triage, and minimal NVK `0xC7C0` compute pushbuffer construction.
- **Native Linux Worker Isolation & Circuit-Breaker Guard (`tools/sandbox_guard.py`, `tests/test_sandbox_guard.py`, `13` tests):**
  - Generation-pinned `{pid, pidfd, boot_uuid, starttime}` worker ownership registry with hijack rejection, crash hot-swap, orphan SHM reclamation, PID-reuse immunity, and hard DoS caps.
  - Contention-tested (`72` threads) `CLOSED`/`OPEN`/`HALF_OPEN` circuit-breaker health pool and declarative `cap_policy.json` subprocess enforcer (`PR_SET_NO_NEW_PRIVS`, `RLIMIT_*`, environment allowlist scrubbing, SHA-256 binary pinning, and live Linux Landlock LSM path confinement).
- **CI & Attribution Wiring (`Makefile`, `.github/workflows/ci.yml`, `NOTICE`, `THIRD_PARTY_LICENSES.md`):**
  - Added `make emu-ci` (running all `53` new tests under `python3 -B -W error` in zero-CUDA GitHub Actions CI) and extended `make test` `PYTHONPATH` to `toolchain:tools` (`121` discovered tests).
  - Documented clean-room architectural provenance (`MisaZhu/ewokos`, `NVIDIA/open-gpu-doc`, `OE4T/linux-nvgpu`) in `NOTICE` and `THIRD_PARTY_LICENSES.md` with zero vendored Apache-2.0 code.

---

## v0.7.1 — Project Diamond-Loop Post-Release Hardening (Vision Splice, Dynamic `loop_t`, Causal `LoopCD`, Live `K6` Riccati & Zero-Leakage Eval)

Hardens Project Diamond-Loop across `231` SM70 kernels (`31` modules, `168,960` instruction slots,
`2,703,360 B` kernel `.rodata`, `2,983,152 B` stripped static ELF) after full Dual-V100 audit:

### Fixed
- **Non-Overlapping Pushbuffers + Full Multimodal Vision Layer-0 Splice in Looped Mode (`engine/qwen38/loop_engine.inc`):** Relocated `CTRL_PB_LOOP_*` out of `0x0480..0x0580` (which collided with Vision `CTRL_PB_VIS_TMP_OFF`, HGCA `CTRL_PB_ONE_OFF`, and Batch `CTRL_PB_PBT_OFF`) to `0x0600..0x0800` and added `CTRL_PB_LOOP_VIS_OFF` + `vis_splice_chunk_both`, fixing `--image --loop-adapter` GPU timeout crashes and enabling live multimodal looped inference + `DFlash2`.
- **Looped `DFlash2` Prefill Tap Ingest Cap (`engine/qwen38/main.asm`, `serve_runtime.inc`):** Capped looped prefill chunks to `<= 8` tokens so `q38_df2_ingest_tap_slice` ingests every fresh tap row on prompts `L > 8` (lifting long-prompt `T=2 + DFlash2` `tau` `4.20 -> 4.85` and throughput `87.00 -> 98.83 tok/s`).
- **Dynamic Per-Request `--serve` `loop_t` Depth Rebuild (`engine/qwen38/loop_engine.inc`, `serve_runtime.inc`):** Added `q38_loop_ensure_compiled_t` so `--serve --loop-t 3` dynamically serves `loop_t = 1, 2, 3` with exact matching graph depth and zero cross-request pass-2 KV/GDN prefix-cache corruption.
- **Causal `<think>`/`</think>` Prefill Splitting, Multimodal & `--turn2` Reset, and `K4` CBUF0 Invalidation:** Prevents premature `LoopCD` application on pre-`<think>` prompt tokens and `<|im_end|>` prefix-cache contamination, fixes multimodal `--serve` & `--turn2` skipping `q38_loop_reset_seq`, adds `QMD_DW5_INV_CONST | QMD_DW33_CBUF0_INV` to dynamic `K4` `omega` patches, and adds `248068`/`248069` fallback to `DFlash2` `<think>` break guards.
- **`--loop-adapter <dir>` Directory Resolution & Raw `.safetensors` `"__metadata__":null` Fix:** Added `SYS_openat(O_DIRECTORY)` + `SYS_getdents64` directory scanning (preferring `*.dloop` then `*.safetensors`), fixed `.pm_st_vo` skipping `"__metadata__":null` (which previously dropped `coda.0.linear_attn.in_proj_a.lora_a` on real upstream `v3.1/ckpt_200.safetensors`), and fixed latent `bl_abs_mask64` 16-byte alignment.
- **Live `K6` Riccati Contraction Damping (`engine/kernels/kernels_q28_loop_adapter_sm70.asm`, `loop_engine.inc`):** Added `flags & 4` (`m_{p-2}` mode) to `k_loop_echolock_riccati_sm70`, wired `LP_SCR_PREVD_OFF` across `p >= 2` passes, added live Riccati damping parity checks (`1.58f < 1e-5`, `damped=1.0f`) to `--bench-loop`, and mixed `g_loop_chase` into `q38_loop_mix_ns_salt`.
- **Zero Ground-Truth Leakage & Dual Imports in `tools/diamond_loop/`:** Removed `expected={task.expected!r}` from `ACEGEPARunner._verify_candidate` math retry feedback (plus fixed `res.stderr or res.stdout` typo), fixed dual package/standalone imports in `fp_solve_vfp6.py` & `opsd_gspo_colab.py`, updated stale CI/doc counts, and added regression unit tests.

---

## v0.7.0 — Project Diamond-Loop: 80-SM/160-SM Cooperative FP16 Looped Inference, `TreeWY` Speculative GDN & Multi-Agent Verifier Stack

Expands `./voltasm` to **`231` SM70 kernels** (`31` modules, `168,944` instruction slots, `2,703,104 B`
[`2.578 MiB <= 3.000 MiB`] kernel `.rodata`, `2,978,768 B` stripped static ELF) with persistent 80-SM/GPU
(`160` SMs dual-GPU) cooperative FP16 loop adapters (`v3.1`/`v4.1`), non-mutating `TreeWY` speculative GDN
verified live with `DFlash2` at **`99.45–103.86 tok/s`** (`384/384` bit-exact crossing `</think>`),
token-ID `<think>`-only `LoopCD-Hidden` immune to quoted `"</think>"`, salted `--prefix-cache` isolation,
and sandboxed multi-agent verification tooling in `tools/diamond_loop/`.

### Added
- **11 New Volta `SM70` Loop-Adapter & Speculative `TreeWY` Kernels (`engine/kernels/kernels_q28_loop_adapter_sm70.asm`, `6,528` slots):**
  - **80-SM/GPU (`160` SMs Dual-V100) Persistent Cooperative FP16 Adapters (`K1_v2`, `K2_v2`, `K3_v2`):** Persistent grid-barrier `WorkspaceEntry`, `LayerMixer` (with fused downstream `input_layernorm` & optional `ResidualTapBridge`), and 3-target shared-A `LoRA` using `STG.E.STRONG.GPU` / `LDG.E.STRONG.GPU` L2 coherence and Volta `SM70` ITS `WARPSYNC` reconvergence across all `52` `BAR.SYNC` sites. Passes **10,000 consecutive back-to-back 80-SM launches on BOTH GPUs** (`193.30 ms`, `39,800` L2 grid barriers, `0` hangs) and delivers **`6.56×` speedup** over legacy 1-SM FP32 kernels at `B=1` (`6.44 ms -> 0.98 ms`, max parity error `< 1.8e-5`).
  - **Non-Mutating Speculative `TreeWY` GDN (`K10`, `k_loop_treewy_gdn_verify_sm70`):** Cody-Waite + Knuth `TwoSum` compensated log-decay (`<= 2 ULP`, `0.00e-6` linear & binary-tree parity vs FP64 reference, `0` mutated `S_0` bits on `win_node=-1`), enabling lossless `T=2 + DFlash2` speculative decoding at **`99.45–103.86 tok/s` (`tau = 4.88–5.08`, `384/384` bit-exact across `</think>`)**.
  - **1-Warp Zero-Divergence `BallotCompact` (`K11`), Token-ID `LoopCD-Hidden` (`K4`), `CHASE` Decay (`K5`), and `EchoLock`/`Riccati` (`K6`):** Complete runtime guards (`engine/runtime/loop_runtime.inc`, `engine/qwen38/loop_engine.inc`) supporting `v3.1` (`delta_rms_match=0`) and `v4.1` (`delta_rms_match=1`) `.dloop` v3 FP16 adapters (`682` keys).
- **CLI, `--serve` & Hybrid Prefix-Cache Integration (`engine/qwen38/main.asm`, `serve_runtime.inc`, `pr4_scale_runtime.inc`, `dflash2_runtime.inc`):**
  - Adds `--loop-adapter <path.dloop>`, `--loop-t <1..4>`, `--loop-cd <off|hidden|logits>`, `--loop-omega <float>`, `--loop-echolock <on|off>`, `--loop-riccati <on|off>`, `--loop-chase <on|off>`, and `--bench-loop`.
  - Mixes active adapter hash, `T`, `LoopCD` mode/omega, and guard flags into `pfx_set_namespace_salt` and saves/restores extra-pass GDN + KV states cleanly (`T=1` and `T=2` cold==warm bit-exact with zero cross-contamination in `--serve --prefix-cache 4096`).
  - Token-ID-only `<think>`/`</think>` tracker (`gg_tok_think_open` / `gg_tok_think_close`) proven immune to literal quoted `"</think>"` text tokens inside reasoning blocks.
- **Python Tooling & Unit Tests (`tools/diamond_loop/`, `tests/test_pr5_loop_runtime.py`, `tests/test_diamond_loop.py`):**
  - Packages `loop_adapter_vfp6.py`, `fp_solve_vfp6.py`, `sass_evo_sm70.py`, `tree_verifier.py` (process-isolated parallel sandbox verifier), `tree_search_verifier.py` *(later removed post-`v0.8.1`; superseded by `tree_verifier.py`)*, `ace_gepa_runner.py`, and `opsd_gspo_colab.py` (all MIT).
  - Adds `11` new unit tests (`5` pure-NASM x86-64 ABI + CLI tests and `6` Python tooling/PyTorch parity tests), bringing total CI coverage to `66` tests.
- **`toolchain/isa.py` (`198` total / `168` SM70 forms):** Adds Volta `LDG.E.STRONG.GPU` (`0x0381`, `0x001f4900`), independently verified 1:1 against CUDA `12.9.2` `nvdisasm`.

### Verified (Live Dual-V100 Silicon)
- **`T=1` Control Parity:** `--loop-adapter v3.1_ckpt_200_fp16.dloop --loop-t 1` matches stock unlooped Diamond **128/128 bit-exact** (`77.31` vs `77.38 tok/s`, `0.00 MiB/GPU` delta).
- **Real `v3` & `v3.1` Live Throughput (`Qwen3.8-27B-V100-FP6-Diamond`, `TP=2`):**
  - `T=2`: `54.66 tok/s`; `T=2 + DFlash2`: **`99.45–99.61 tok/s` (`tau = 4.88`, `128/128` bit-exact)**.
  - `T=2 + LoopCD-Hidden (omega=0.5)`: `54.63–54.64 tok/s`; `T=2 + LoopCD-Hidden + DFlash2`: **`101.88–103.86 tok/s` (`tau = 5.04–5.08`, `384/384` bit-exact crossing `</think>`)**.
  - `T=3`: `44.13 tok/s`; `T=2 + EchoLock + Riccati + CHASE`: `54.58 tok/s`.
- **Idle-GPU Symmetric `ABBA` Text-Only Zero-Regression (`v0.7.0` vs `v0.6.0`):** `7/7` suites across Diamond (`pp512` `+0.50%`, `B=1 tg128` `+0.01%`, `DFlash2` `-0.03%`, `Vision` `+0.01%`) and Unsloth `UD-Q5_K_M.gguf` (`pp512` `+0.08%`, `tg128` `-0.00%`, `DFlash2` `+0.08%`) — **100% bit-exact parity**.

---

## v0.6.0 — Pure-NASM OpenAI HTTP/SSE Server, `121 GiB` Hybrid Unified Radix Cache, `B=16` Continuous Batching, `HGCA-Exact` & Vision Hardening

Expands `./voltasm` to **`220` SM70 kernels** (`30` modules, `162,416` instruction slots, `2,598,656 B`
kernel `.rodata`, `2,825,424 B` stripped static ELF) with a complete zero-libc OpenAI serving stack,
layer-wise overlapped Dual-GPU `NVC3B5` DDR4 prefix caching, `BN=16/32` continuous batching, 72-thread
AVX2 `HGCA-Exact` host-RAM attention, asymmetric `TP=2` silicon probing, and all 7 upstream Vision
hardening fixes.

### Added
- **Pure-NASM OpenAI HTTP/1.1 + SSE Server (`--serve [host:port]`, `engine/qwen38/http_openai.inc` [`15.87 KiB < 16 KiB` `.text`], `engine/qwen38/serve_runtime.inc`):**
  - Exposes `/v1/chat/completions`, `/v1/completions`, `/v1/models`, and `/health` for both native `V100-FP6-Diamond` and GGUF (`UD-Q5_K_M` + `--mmproj` + `--dflash2`) models with zero libc / zero third-party HTTP dependencies.
  - Supports streaming SSE `delta.reasoning_content` (prefilled `<think>` with zero leak into `delta.content`), Hermes/Cursor/Cline `delta.tool_calls` (up to `16 KiB` tool payloads + multi-turn assistant `tool_calls` and `role: "tool"` history), multimodal `image_url` (`data:` base64 URIs, local `P6` PPM paths, and agentic `crop_zoom` ROI cropping), `usage.prompt_tokens_details.cached_tokens`, CORS preflight, optional `--api-key` Bearer auth (`401`), Slowloris `408` timeouts, `SHUT_WR` half-close, and clean `SIGTERM`/`SIGINT` exit (`rc=0`).
- **`121 GiB`-Capable `256K` Hybrid Unified Radix Cache (`--prefix-cache [MiB]`, `engine/qwen38/prefix_cache_x86.inc`, `engine/qwen38/pr4_scale_runtime.inc`):**
  - NUMA Node-0 (`SYS_mbind`) DDR4 cache (`MAP_HUGETLB` with graceful fallback, non-temporal `vmovntdq` stores, AVX2 `0.309 us` 4K verify, 3-way `namespace_salt`, signed `i32 rope_delta`, `<|im_end|>` and `PFX_SLF_PROMPT_END` exempt from `Δ=2048` eviction spacing, and 4-path `PFX_SLF_DMA_INFLIGHT` eviction guard).
  - **Layer-Wise Overlapped Dual-GPU `NVC3B5` Async DMA:** Streams GDN + KV cache snapshots across both GPUs concurrently (`26.7–27.2 ms` restore, `16.4–19.5 ms` save), cutting live multi-turn TTFT from `276.6 -> 174.2 ms` (`89.8%` hit, `473/527` cached tokens on Diamond) and `189.4 -> 129.6 ms` (`91.4%` hit, `234/256` on `UD-Q5_K_M.gguf`).
- **`BN=16/32` `TETRIS` Kernels, `B=2..16` Continuous Batching, Sarathi & `ReplaySSM` (`engine/kernels/kernels_q26_bn16_bn32_sm70.asm` [`4` kernels], `engine/qwen38/parallel_batch_runtime.inc`, `--batch-max N`, `--bench-batch`):**
  - Adds `k_gemv_bn16_hmma_vfp6_sm70`, `k_gemv_bn32_hmma_vfp6_sm70`, `k_gemv_bn16_hmma_i8g64_sm70`, and `k_gemv_bn32_hmma_i8g64_sm70` (`1,984` SM70 slots, `0` errors / `0` new warnings / `0` new register-bank notes).
  - Scales live Dual-V100 throughput from `68.60 tok/s` (`B=1`) -> `127.31` (`B=2`) -> `228.04` (`B=4`) -> `370.19` (`B=8`) -> **`543.26 tok/s` (`B=16`, `7.92×`, `16/16` all-slot bit-exact)**; Sarathi chunked prefill (`C=16`) + decode piggybacking (`B=8`) reaches **`543.04 tok/s`** (`8/8` decode + `1/1` prefill bit-exact), uneven `TETRIS` verify (`K={4,3,2,1}`) passes `4/4` bit-exact, and `ReplaySSM` rollback completes in **`0.49 ms`** (`1/1` bit-exact).
- **72-Thread AVX2 `HGCA-Exact` Host-RAM Attention (`--hgca`, `--hgca-threads N`, `--bench-hgca`, `engine/qwen38/hgca_avx2.inc`):**
  - Zero-libc `SYS_clone` + `futex` thread pool performing exact FP32 online-softmax attention + log-sum-exp shard merge over `Q8_0_64` host-RAM KV cache (`< 1e-4` vs FP64 exact reference even with `1000.0` RoPE outlier scales; `30.81 GB/s` / `9.26 ms` at `L=16,384` on 36 physical cores).
- **Asymmetric `TP=2` Silicon-Lottery Auto Probe (`--tp-asym auto|off`):**
  - Measures sustained batched `COPY4` HBM2 bandwidth across GPU 0 and GPU 1 (`16 × 32 MiB` D2D after warmup) and enforces an `r >= 1.030` guard, staying symmetric (`8704/8704`) on matched V100 pairs (`ratio = 1.00`).
- **Engine Hardening & Dynamic Vocab Resolution:**
  - Applies `g_dec_inv_all = 1` constant-cache invalidation on QMD rebake (`llm.asm 1948c13a`) and resolves special token IDs (`CTX_EOS_1`, `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, `<tool_call>`, `</tool_call>`) dynamically from the active tokenizer vocabulary.
- **Executable PR #4 Unit Test Suite (`tests/test_pr4_runtime.py`, `7` tests -> `55` total tests):**
  - Live loopback TCP tests for `http_openai.inc` (`.text < 16 KiB`, auth/401/400/404/405/CORS/SSE thinking/tool_calls/cached_tokens/multimodal), `prefix_cache_x86.inc` COW/salt/`rope_delta`/`PFX_SLF_DMA_INFLIGHT` 4-path guard, Vision geometry hash & smart-resize bounds, `hgca_avx2.inc` FP64 parity, `parallel_batch_runtime.inc` scheduling, and CLI flag bounds.

### Fixed (Backport of 7 Vision Hardening Fixes from `alesha-pro/llm.asm#151`, `40eb00d`)
- **`FIX1`:** Enforce `VW_TENSORS_LOADED >= 333 && VW_BLOCKS_MASK == 0x07ffffff` in `q38_vision_init` so wrong/non-vision GGUF files fail cleanly (`rc=1`) with an explicit error.
- **`FIX2`:** Mix `(w_in, h_in)` into `VI_SHA256` (`SHA256(SHA256(RGB24) || le32(w_in) || le32(h_in))`), eliminating false DDR4 cache collisions between same-byte different-geometry images (`250x260` vs `260x250`).
- **`FIX3`:** Clamp `beta >= 1.0` and cap the larger dimension in `vis_smart_resize` `.sr_shrink` so extreme aspect ratios (`3200x16`) remain strictly `<= max_pixels`.
- **`FIX4`:** Saturate `u64 -> u32` (`0xffffffff`) on `--vision-max-pixels` and `--vision-max-patches`.
- **`FIX5`:** Print explicit `[ERR]` diagnostics on multimodal prompt overflow and unwritable `--dump-vision-emb` paths.
- **`FIX6`:** Remove dead `--vision-resident` CLI flag and `g_vis_resident` state.
- **`FIX7`:** Fix `PROFILE_QMD` `get_prof_ts` fallback to `mark 1` when visually spliced (`-n 0`), eliminating timestamp underflow.

---

## v0.5.0 — Native `V100-FP6-Diamond`, Fused HMMA Prefill & Decode, 4-Pillar Pure-SASS Vision & `./voltasm` CLI

Derived from source commit `f538b60`, expanding the Volta engine from `181` to **`216` SM70 kernels**
(`29` modules, `160,432` instruction slots, `2,566,912 B` `.rodata`), renaming the release binary
to **`./voltasm`** (`build/voltasm-prof` for QMD profiling), and adding full multimodal vision,
native Hugging Face `V100-FP6-Diamond` safetensors loading, co-quantized `DFlash2` drafters,
and `256K` context support.

### Added
- **Native `V100-FP6-Diamond` Multi-Shard Safetensors Loader & HF Tokenizer** (`engine/qwen38/safetensors_vfp6.asm`, `engine/qwen38/hf_tokenizer.inc`, `engine/kernels/kernels_diamond_vfp6_sm70.asm`):
  - Directly loads [`MidhatN/Qwen3.8-27B-V100-FP6-Diamond`](https://huggingface.co/MidhatN/Qwen3.8-27B-V100-FP6-Diamond) (`6` shards, `22.31 GiB`, `V100-FP6` E2M3 Distance-8 bitplanes + `INT8 g=64` sensitive layers + native `vocab.json`/`merges.txt`) with zero GGUF conversion and on-the-fly `RD32` tiling.
  - Targets pre-FP8 NVIDIA Tensor Core generations (`SM70` Volta, `SM75` Turing, `SM80`/`SM86` Ampere); validated cross-generation on live `A100-SXM4-40GB` (`SM80`) with **`1.94×` `B=1`** and **`1.59×` `B=8` Tensor Core** speedup vs `cuBLAS FP16`.
- **Fused `V100-FP6` / `INT8 g=64` Prefill & Decode Kernels** (`engine/kernels/kernels_diamond_fast_sm70.asm`, `9` kernels):
  - Zero-scratch `256×128` 8-warp `HMMA.884.F16.F16` Stream-K GEMMs unpacking Distance-8 non-FTZ `FP6-E2M3` and `INT8 g=64` directly in registers (`0 us` across all 8 DQ stages), `64/64` fused Dual-GEMM SwiGLU prefill & decode, 2-/3-way CTA projection fusion, true double-buffered `X+W` decode GEMVs, and 16-warp `INT8 g=64` decode.
  - Lifts Dual-V100 `pp512` prefill to **`3,566.18 tok/s`** (`92.4%` of `cuBLAS 12.9.2` FP16 ceiling at `11,812 MiB/GPU`, `-2.87 GiB/GPU` vs unified GGUF) and pure `B=1` decode to **`77.45 tok/s`** (`1.83×` `llama.cpp`).
- **Co-Quantized Safetensors `DFlash2` Drafters, `FR-Spec`, `M8-SAM` & `Top7LmsCtrl`** (`engine/qwen38/df2_safetensors.inc`, `engine/qwen38/top7_runtime.inc`, `engine/qwen38/sam_cpu_x86.inc`, `engine/kernels/kernels_top7_sm70.asm`):
  - Auto-detects `V100-FP6` (`dflash2/`), `FP8-E4M3` (`dflash2_fp8/`), and `Q8_0.gguf` drafters; adds nested `FR-Spec 32K+512 / 64K` draft-head pruning (`--frspec`), CPU suffix automaton (`--sam`), and adaptive NLMS + Beta-Binomial controller (`--spec auto`), reaching **`296.94 tok/s`** (`p0`) and **`461.24–489.31 tok/s`** (`p4`, up to **`11.6×`** `llama.cpp`) at `128/128` bit-exact parity.
- **`256K` (`262,144`) Context Stack & Full Non-Truncating BPE Tokenizer** (`engine/runtime/constants.inc`, `engine/runtime/tokenizer.asm`):
  - Adds `Q8_0_64` RoPE/NoPE-isolated KV cache (`--kv-q8`) + `IDP4A` FlashDecoding, GPU FP64 modular RoPE (`--rope-fp64`), and NUMA Node-0 pinned host embeddings (`--embed-host`), fitting `256K` context + `DFlash2` in `15,767 MiB/GPU` (`617 MiB/GPU` margin).
  - Bumps `MAX_PROMPT_TOKENS` to `262,144` and allocates temporary `mmap` BPE merge scratch in `tok_bpe_piece` when byte length exceeds output capacity (upstream `llm.asm` PR #111 fix), preventing premature `8,192`-byte truncation; verified with a dedicated NASM runtime test (`12,000 B -> 3,000` merged tokens) and a live `75 KB` needle + OCR prompt (`12,765` tokens).
- **4-Pillar Pure-SASS Multimodal Vision Engine** (`engine/kernels/kernels_vision_sm70.asm` [`9` kernels], `engine/qwen38/vision_runtime.inc`, `engine/qwen38/vision_engine.inc`):
  - Dual-source native loader for `V100-FP6-Diamond` (`333` intact FP16/FP32 `model.visual.*` tensors) and standalone `mmproj-F16.gguf` (`cos_sim = 0.9999997839` between sources).
  - **`0.00 MiB` explicit engine VRAM** (`+2 MiB/GPU` constant NVRM UVM PTE metadata): pins `898 MiB` ViT weights in NUMA Node-0 DDR4 and overlaps `COPY4` (`NVC3B5`) double-buffered block streaming behind `HMMA.884.F32.F32` ViT compute (`<= 1080p` in `463.62 ms` single pass, automatic `4K` downscale in `452.35 ms`, `0.00 ms` warm `SHA-256` DDR4 cache hit), paired with zero-branch `lane % 3` 3D `mRoPE` (`289.07–311.39 tok/s` lossless `DFlash2` on live `576p` OCR).
- **Volta FP64 & Top-7 ISA / Auditor Extensions** (`toolchain/isa.py`, `toolchain/hazards.py`, `toolchain/check_raw_sm70.py`):
  - Adds `9` verified Volta forms (`F2I.TRUNC.NTZ`, `CS2R SR_GLOBALTIMERLO`, `STG.E.128.STRONG.SYS`, `I2F.F64.U32`, `DMUL`, `FRND.F64`, `DADD`, `DFMA`, `F2F.F32.F64`; `167` SM70 / `197` total forms) plus FP64 `<9c` RAW and 2-register bundle checks.

### Changed
- **Release Binary Renamed to `./voltasm`** (`Makefile`, `engine/qwen38/main.asm`, `.github/workflows/ci.yml`, `tests/`, `docs/`):
  - `make all` now produces `./voltasm` at repository root and `make prof` produces `build/voltasm-prof`; added `-h` / `--help` handling exiting `0`.

---

## v0.4.0 — 1-QMD Fused 48-Layer GDN Micro-Megakernel & Standalone Release

Derived from upstream source commit `5fd0920` (with `.64.SYS`/`.128.SYS` hazard hardening
from `1674b40`), packaged as a standalone zero-CUDA repository.

### Added
- **1-QMD Fused 48-Layer Gated DeltaNet Decode Micro-Megakernel** (`engine/kernels/kernels_q23_m6lite_sm70.asm`, enabled by default; disable with `-DQ23_FUSED_GDN=0`):
  - Collapses `alpha/beta` dot product, `Conv4+SiLU+L2`, `Delta128` recurrence (including `DFlash2` lazy-commit and verify paths), and `RMSNorm * SiLU(z) -> FP16` into a single `96`-CTA × `256`-thread QMD per GDN layer (`736/752` slots `< 12 KiB` `L0I$`, `64` regs, `11 KiB` SMEM, `+0 MiB` VRAM).
  - Eliminates `144` QMD launches in `B<=8` decode (`747 -> 603`) and `192` launches in `DFlash2` verify (`937 -> 745`).
  - Lifts pure `B=1` decode to **`75.47 tok/s`** (`1.79×` `llama.cpp`) and lossless `DFlash2` decode to **`291.32–441.14 tok/s`** (`6.9×–10.5×` `llama.cpp`) with `0` differing bits across `156.9 MiB` binary GDN state (`Run1 == Run2`).
- **Zero-CUDA `--disasm {auto,nvdisasm,builtin}` support** in `toolchain/audit_sass_sm70.py` and `toolchain/check_raw_sm70.py`, allowing all 3 Volta static auditors to run on standard CPU CI runners while failing closed when `--disasm nvdisasm` is explicitly requested without CUDA `12.x` `nvdisasm`.
- **Volta `.64.SYS`/`.128.SYS` token-split register-bundle hazard hardening** in `toolchain/hazards.py` and `test_volta_sm70_wide_lsu_and_hmma_hazards` in `tests/test_toolchain.py` (`16` toolchain tests).
- **Synthetic negative ELF/blob test suite** (`tests/test_auditors_sm70.py`), machine-checked provenance pins (`toolchain/PROVENANCE.json` + `tests/check_provenance.py`), static ELF verification gate (`tests/verify_static_elf.sh`), repository hygiene checker (`tests/check_hygiene.py`), standalone Volta `.sass` examples (`examples/nvlink_add1_sm70.sass`, `examples/hmma_884_sm70.sass`), GitHub Actions zero-CUDA CI, and 7 deep technical references in `docs/`.

### Removed / Rejected (Negative Silicon Result)
- **Tiled NVLink AllReduce + Residual + RMSNorm (`-DQ23_TILE_AR`):** Measured `-2.80%` to `-3.12%` throughput regression in live 6-sample `ABBA` testing on Dual Tesla V100 (`Q21_SK_5K=1` already avoided extra QMDs while tiling doubled FP32 traffic) and was cleanly dropped before release.

---

## v0.3.0 — Register-Direct Planar (`RD32`) Decode & 61/64 Fused SwiGLU FFN

Derived from commit `40f8df0`.

### Added
- **Register-Direct Compact-Planar (`RD32`) decode kernels** (`engine/kernels/kernels_q22_decode_bw_sm70.asm`):
  - Zero-W-SMEM `BN=8` `HMMA.884` GEMVs exploiting the exact warp-lane bijection `w_row(l) = (l & 12)*2 + (l >> 4)*4 + (l & 3)` and zero-hole slot permutation `w_row_slot(s)`.
  - 25-instruction bit-exact algebraic `IQ4_XS`/`IQ4_NL` unpack (`U = (pos | 0x80808080) - neg` via `IADD3` with `-C` and warp-register `SHFL.IDX` LUT, `-36%` ALU vs Dual-Zero `PRMT`, `+33%` faster `IQ4` GEMV).
  - True double-buffered `X` prefetch (`ISETP.LT.U32.AND`), XOR bank-conflict-free compact-prefill dequantization kernels (`2`-way `LDS.128`/`STG.E.128` ping-pong), and 8-warp `RD32` `Q6K_CP` LM-head.
- **Zero-Divergence Fused SwiGLU FFN (`61/64` = `95.3%` layers):** `44` homogeneous Split-Lane `BM=16` layers (`544` CTAs = `97.1%` wave balance) plus `17` mixed-quant Split-Warp `BM=32` layers (`10× (Q5K, Q6K)` + `7× (IQ4_XS, Q5K)`), cutting decode QMDs from `1,126 -> 747` and boosting pure `B=1` decode from `57.28 -> 73.48 tok/s` (`+28.3%`).
- **Volta SM70 ISA extensions** in `toolchain/isa.py` for `SHFL.IDX` (register-indexed), `PRMT` (register-indexed), `IADD3` (`-C`), and `ISETP.LT.U32.AND` (3-predicate).

---

## v0.2.0 — Unified 256×128 HMMA + Async CE Qwen3.8-27B Engine & Lossless DFlash2

Derived from upstream PR `#140` (`0aa448e`).

### Added
- Full `64`-layer `Qwen3.8-27B` (`TP=2`) inference engine (`engine/qwen38/`) with `48` Gated DeltaNet layers and `16` full gated attention layers (`D=5120`, `F=17408`, `V=248,320`).
- **Prefill stack reaching `90.2%` of Dual-V100 `cuBLAS 12.9.2` FP16→FP32 ceiling (`3,483.6 tok/s` `pp512`):** `256×128` 8-warp `HMMA.884.F16.F16` (`h884`) and `F32.F32` Stream-K GEMMs (`engine/kernels/kernels_p1_256x128_sm70.asm`, `engine/kernels/kernels_q20_h884_sm70.asm`), `SOA16` `2,048 B` sub-tiles (`0/325` runtime DQ passes), `ZeroDC-Lite` exact `Q6_K` zero-weight pre-rounding, native FP16 chunked WY GDN (`engine/kernels/kernels_q20_gdn_f16_sm70.asm`), and `Br=32` 2-CTA FlashAttention-2 (`engine/kernels/kernels_p3_nongemm_sm70.asm`).
- **Dedicated 5-PCE Async Copy Engine NVLink 2.0 (`COPY4` / `NVC3B5`)** (`engine/driver/async_ce_nvrm.inc`, `engine/kernels/kernels_p2_nvlink_sm70.asm`) plus Sequence-Parallel TP (`SP-TP`), cutting `128×` AllReduces to `3.93–4.06 ms` at `0%` SM slowdown.
- **Compact-Planar decode foundation** (`--decode-compact`, `engine/kernels/kernels_q21_compact_decode_sm70.asm`) saving **`3.80 GiB/GPU`** peak VRAM (`14,753 -> 10,866 MiB/GPU`).
- **Lossless `DFlash2` block-diffusion speculative decoding** (`--dflash2`, `engine/qwen38/dflash2_runtime.inc`, `engine/qwen38/gguf_dflash2.asm`, `engine/kernels/kernels_trackd_dflash2_sm70.asm`), verifying 8 tokens/step with 100% greedy parity against pure `B=1`.

---

## v0.1.0 — Volta GV100 Direct NVRM/NVLink Backend & SM70 SASS Toolchain

Derived from upstream PR `#102` (`1674b40`).

### Added
- Direct Linux-static NVIDIA Volta `GV100` (`SM70`) NVRM/UVM `580.x` driver (`engine/driver/nvrm.asm`, `engine/driver/nvrm_consts.inc`), hardware `QMDv02_02` `DEPENDENT_QMD` dispatch, and Dual-V100 NVLink 2.0 P2P fabric.
- Pure-NASM Volta `SM70` SASS macro-assembler (`engine/kernels/sass_sm70.inc`) and initial Volta `SM70` ISA definitions + static hazard auditing (`toolchain/isa.py`, `toolchain/audit_sass_sm70.py`).
- Bare-metal single-GPU and Dual-V100 NVLink smoke harnesses (`examples/test_hello.asm`, `examples/test_nvlink.asm`).
