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

## `K4` `[documented]` — Benchmark Hardware Disclosure (ECC-Off HBM2 Clocks & Thermal SDC Guard)

Dual Tesla V100-SXM2-16GB throughput numbers in [`BENCHMARKS.md`](BENCHMARKS.md) were
recorded with ECC disabled under the standard `300 W` VBIOS TDP cap: `v0.1` (`11b6756`) and
PRs `#67`–`#72` used `1,147 / 1,174 MHz` HBM2 (`2,322.2 GB/s` aggregate read-only bandwidth), while
sustained `65 s` thermal-soak testing later exposed a marginal single-pin (bit-52 `0->1`) HBM2
overclock SDC on GPU 1 at `1,174 MHz` (`Mem Temp >= 59 °C`), which dropped to **`0 / 61,968 GiB`**
at `1,120 MHz` (`GPU 0 @ 1,147 MHz`: `0 / 178,080 GiB` across 3 consecutive soaks). PRs `#74`,
`#75`, and the final cumulative sweep were recorded at error-free **`1,147 / 1,120 MHz`**.

- **Impact:** Stock V100-SXM2 systems with ECC enabled and `877 MHz` HBM2 clocks will see
  memory-bandwidth-bound decode throughput (`B=1` and `DFlash2`) scale proportionally with
  effective HBM2 bandwidth, while compute-bound `pp512` prefill remains primarily limited by
  the `300 W` TDP clock ceiling. Relative speedups vs `llama.cpp` and `ik_llama.cpp` were
  measured on the exact same machine under identical clocks. Any V100 system can verify HBM2,
  NVLink P2P, and `HMMA.884` stability under sustained thermal load directly with zero-CUDA
  `./voltasm --check-hw 65` (PR `#75`).

---

## `K5` `[documented]` — `3/64` FFN Layers Remain Unfused in GGUF `UD-Q5_K_M` (`64/64` Fused in `V100-FP6-Diamond`)

In GGUF `--decode-compact` mode (`engine/kernels/kernels_decode_rd32_sm70.asm`),
zero-divergence Fused SwiGLU FFN covers **`61/64` (`95.3%`)** of layers (`44` homogeneous-quant
Split-Lane `BM=16` + `17` mixed-quant Split-Warp `BM=32`), with the remaining `3/64` mixed-quant
layers falling back cleanly to the standard unfused two-QMD path. In native **`V100-FP6-Diamond`**
mode (`engine/kernels/kernels_diamond_fast_sm70.asm`), **`64/64` (`100%`)** of FFN layers execute
fused Dual-GEMM SwiGLU in both prefill and decode.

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
**`23` advisory warnings** (down from `97` after dead-kernel pruning passes), and
**`721` register-bank notes** (down from `1,453`) across `228` kernels / `121,104`
instruction slots (`+0` warnings/notes added by PRs `#72`, `#75`, `#77`, `#78`, `#79`, `#81`, and `#82`).

- **Cause:** `toolchain/hazards.py` performs conservative static fixpoint analysis without
  tracking predicate correlations or cross-iteration loop-entry barrier invariants in deeply
  double-buffered unrolled K-loops, and uses a conservative `24`-cycle tensor issue-window
  estimate (`TENSOR_LATENCY = 24`).
- **Verification:** All `228` kernels pass `audit_sass_sm70.py` (`0` errors),
  `check_raw_sm70.py` (`0` CFG fixed-latency RAW errors, `0` CFG MIO addr/src WAR errors),
  and real Dual-V100 lossless text + vision + continuous-batching parity + `156.9 MiB` bitwise-deterministic GDN state checks.
  Refining predicate-correlated double-buffer tracking in `toolchain/hazards.py` to separate
  loop-carried barriers cleanly remains open.

---

## `K8` `[documented]` — Vision Input Format (`P6` PPM) & `+2 MiB/GPU` NVRM UVM PTE Metadata

- **Image Format:** Because `./voltasm` has zero C/libc/libpng/libjpeg dependencies, `--image`
  and `--serve` `image_url` (`data:` base64 URIs or local file paths) ingest raw binary PPM (`P6`)
  images directly via Linux syscalls (convert PNG/JPEG with `ffmpeg`, ImageMagick, or Pillow first).
- **VRAM Accounting:** The vision engine allocates `0.00 MiB` of explicit `NV01_MEMORY_LOCAL_USER`
  VRAM (`898 MiB` weights live in NUMA Node-0 DDR4 and stream over `COPY4` DMA into existing
  scratch buffers). `nvidia-smi` reports a constant `+2 MiB/GPU` delta (`11,812 -> 11,814 MiB`)
  independent of resolution (`256p`–`4K`) from NVIDIA UVM 4 KiB page-table (PTE) metadata for the
  pinned sysmem mapping, and `0 MiB` delta when `--image` is omitted.

---

## `K9` `[documented]` — Continuous Batching VRAM Delta, `HGCA-Exact` Thread Scaling & OpenAI Serving Scope

- **Continuous Batching VRAM (`--batch-max 16`):** Enabling `B_max = 16` allocates per-slot GDN
  states, per-slot `Q8_0_64` KV slices, and a `4 MiB` batch QMD arena (**`+2,224 MiB/GPU`** over
  `B=1` + `DFlash2`, totaling `14,892 MiB/GPU` on `V100-16GB`). When `--batch-max` is unset (`1`),
  extra batch VRAM allocation is **`0 MiB`**.
- **`HGCA-Exact` DDR4 Thread Scaling & `Q8_0_64` `Q`-Quantization Fix (`--kv-fp16q`):** On
  dual-socket Xeon E5-2695 v4 (`36C/72T`), host DDR4 bandwidth peaks at **`36` physical cores
  (`30.81 GB/s`, `9.26 ms` @ `L=16,384`)** rather than `72` SMT threads (`22.09 GB/s`, `12.91 ms`)
  due to hyperthread/cross-NUMA contention. The prior `IDP4A` INT8-query discrepancy against
  `HGCA-Exact` (`max_abs_err = 0.125774`, `mean_abs_err = 0.003138`) is now **resolved via opt-in
  `--kv-fp16q`** (`k_pr7_flash_decode_fp16q_q8kv_sm70`, `HMMA.884` FP16-Q + `V`-byte register
  prefetch), which cuts live Layer-63 `max_abs_err` **`42.7×` (`0.125774 -> 0.002944`)** and
  `mean_abs_err` **`15.8×` (`0.003138 -> 0.000199`)**, matches `--kv-fp16` `128/128` bit-exact,
  and beats `--kv-q8` on `L=4015` `DFlash2` (`201.01` vs `193.76 tok/s`, `+3.7%`) and `L=16012`
  prefill (`542.51` vs `535.27 tok/s`, `+1.4%`). Default `--kv-q8` remains `IDP4A` so pure `B=1`
  long-context decode incurs zero regression (`66.57` vs `73.62 tok/s` `-9.6%` at `L=4015`,
  `48.19` vs `65.69 tok/s` `-26.6%` at `L=16012` under `--kv-fp16q`).
- **Concurrent Multi-Slot `--serve` (`--serve-slots 2..4`) vs Default Single-Slot (`1`):** By
  default (`--serve-slots 1`), the pure-NASM HTTP/1.1 server processes requests sequentially on a
  single worker loop (`0 B` extra VRAM, non-blocking `epoll`, Slowloris `408` timeouts, early GPU
  abort on `stop` / client disconnect, in-flight prefill coalescing, and multi-turn DDR4 Hybrid
  URC reuse). Opt-in **`--serve-slots <2..4>`** (`engine/qwen38/serve_concurrent.inc`) wires
  Phase-1 multi-slot joint speculative verify (`U in {2, 3, 4}`, `R in {8, 5, 4}`, `k_act * R <= 16`)
  into the live concurrent non-blocking HTTP/SSE loop with proportional-fair quantum scheduling,
  `CopyEngineGate` (`MAX_PEER_STREAK = 4`) offload DMA arbitration, bounded 16-entry pending and
  isolated FIFO queues (HTTP `503` on overflow), immediate typed HTTP `400 context_over_budget`
  responses reporting live `active_slots`, and isolated mid-stream disconnect cleanup. Remaining
  scope boundaries: (1) concurrent joint verify supports both greedy (`"temperature": 0`,
  `presence_penalty == 0`, keeping the untouched greedy fast path when all active slots in a wave
  are greedy) and sampled (`temperature > 0`, `top_p`, `top_k`, `presence_penalty != 0`, `seed`)
  text-only requests concurrently across up to `U` slots via per-slot RNG + presence bitsets and
  2-stage parallel `k_top20_batch_sm70` (PR `#81`, `0 B` extra VRAM via `ACT_SK_OFF` reuse, `34.2×`
  faster than legacy 1-CTA/row `k_pr7_top20_merge_sm70`); multimodal `image_url`
  requests drain active slots and execute on the exact lossless single-slot handler with
  starvation-free alternation; (2) `--serve-slots 2..4` requires `V100-FP6-Diamond` +
  `--dflash2` + `Q8_0_64` or `K8V4` (`--kv-k8v4`, PR `#74`) KV and fails closed at startup if
  combined with `--df2-retrieve`, `--loop-adapter`, `--kv-fp16`, `--kv-fp4-nope`, `--attn-dlsa`,
  `--single-card`, or `--bench-joint-spec`; (3) `GET /health`
  remains `{"status":"ok"}` so `engine/qwen38/http_openai.inc` stays untouched (`< 16 KiB`
  `.text`); (4) `--bench-batch` remains the benchmark harness for plain `B=2..16` batching,
  Sarathi, `TETRIS`, and `ReplaySSM` (`U > 4` HTTP dispatch is not wired).
- **Standalone / Probe Scope of `--hgca` & `--tp-asym auto`:** `q38_hgca_attention_mt` (`--hgca` /
  `--bench-hgca`) is verified via live Layer-63 GPU parity and DDR4 roofline sweeps, and is not yet
  auto-wired as an automatic GPU-to-CPU KV eviction fallback during `--serve`. Similarly,
  `--tp-asym auto` measures the startup Dual-V100 `COPY4` HBM2 bandwidth ratio and enforces the
  `r >= 1.030` crossover guard, while the weight loader itself remains symmetric (`8704/8704`).

---

## `K10` `[documented / honest negative results]` — Project Diamond-Loop Upstream Adapter Scope, VRAM Delta & `CuAsmRL` Ceiling

- **Upstream `sliderforthewin/Looped-Qwen3.8-27B` Checkpoint Scope:** As of `v0.7.0`, the upstream
  MIT repository publishes `v3` (`ckpt_final.safetensors`) and `v3.1` (`v3.1/ckpt_200.safetensors`)
  for Qwen3.8-27B (`delta_rms_match=0`); no upstream `v4.1` Qwen3.8-27B checkpoint has been released
  yet. Both `v3.1` (`delta_rms_match=0`) and `v4.1` (`delta_rms_match=1`) wide-open-channel paths
  are fully implemented and silicon-verified in `K1_v2`/`K2_v2`/`K3_v2`, `loop_runtime.inc`, unit
  tests, and `--bench-loop` (`max_abs_err < 1.8e-5`). Additionally, direct inspection of upstream
  `v3.1/ckpt_200.safetensors` shows small trained gate RMS (`g_state_base rms = 0.00693`,
  `gamma rms = 0.00616–0.00695`, ~99.3% identity pass-through), so large-N quality claims are
  deliberately withheld until stronger adapters are evaluated.
- **Adapter VRAM Delta (`--loop-adapter`):** Loading a `.dloop` v3 FP16 adapter at `T=2` allocates
  `102.75 MiB/GPU` for weights plus `44.50 MiB/GPU` (`--kv-q8`), `59.50 MiB/GPU` (`--kv-fp16`), or
  `65.36 MiB/GPU` (`--kv-q8 --dflash2` with `TreeWY` spec buffers) for extra-pass state & QMDs.
  When `--loop-adapter` is omitted or `--loop-t 1` is selected, runtime overhead and extra VRAM
  delta are `0.00 MiB/GPU`.
- **`CuAsmRL` (`sass_evo_sm70.py`) Schedule Ceiling (Negative Result):** Running 30 generations of
  DAG-preserving evolutionary instruction scheduling against `k_loop_workspace_entry_v2_sm70` and
  `k_gemv_bn8_hmma_vfp6_sm70` yielded `0.0` cycle improvement (`42.0 -> 42.0` cyc and
  `20.0 -> 20.0` cyc) because both kernels are HBM2/L2-barrier-latency bound rather than ALU
  schedule bound on GV100. Baseline hand-audited schedules were kept unchanged.
- **Runtime Scope of `--loop-cd logits` and `--loop-chase`:** In the single-pass GPU runtime,
  `--loop-cd logits` aliases the `<think>`-only `LoopCD-Hidden` (`K4`) path (zero extra `248K`
  LM-head pass). `--loop-chase` is verified live on Dual-V100 in `--bench-loop` (`K5` SSM decay
  + `4`-tap conv1d mirror, `0.00e-6` error) and mixed into `pfx_set_namespace_salt`; fixed-`T`
  inference graphs execute all `T` passes directly rather than dynamically skipping deeper passes.

---

## `K11` `[documented]` — Non-512-Aligned Warm-URC Chunk Boundaries, Active KV/Loop Guards & `TP=1` Scope

- **Chunk-Boundary FP16 Accumulation on Warm Prefix-Cache Hits:** When a cached `<|im_end|>`
  checkpoint lands on an exact `512`-token prefill boundary (e.g., `cached_tokens = 1536`),
  warm-URC `DFlash2` matches cold `DFlash2` and cold `B=1` `96/96` bit-exact across `--kv-fp16`,
  `--kv-fp16q`, and `--kv-q8`. When a warm hit splits a `512`-token GDN chunk mid-block (e.g.,
  `cached_tokens = 2762`), FP16 chunkwise WY accumulation order differs by `~1e-5` (1 ULP) vs
  unsplit cold prefill, which can occasionally flip a near-tie greedy logit deep in a generation
  while remaining `100%` bit-exact deterministic across repeated runs (`run1 == run2`).
- **Diamond Format Support & Active Fail-Closed Guards (`engine/qwen38/main.asm`):**
  - **`diamond-vfp6-v2` live inference (`[closed]` in PR `#48`, `7eea961`):** The earlier `v0.8.1`
    fail-closed guard rejecting `diamond-vfp6-v2` (`0x4800/-9.0h`, `scale_shift=128`) on normal
    inference is **resolved**. `./voltasm` auto-detects and runs native live inference across
    `diamond-vfp6-v1`, flagship `diamond-vfp6-v2` (`MidhatN/Qwen3.8-27B-V100-FP6-Diamond` `main`),
    and compact `diamond-vfp6-v3` (`INT3 g=128` hybrid, `MidhatN/Qwen3.8-27B-V100-Diamond-v3`)
    with zero overhead on existing `v1` checkpoints.
  - **`--loop-adapter --kv-fp4-nope` rejected fail-closed:** Asymmetric `Q8-RoPE + FP4-NoPE` KV
    (`--kv-fp4-nope`, unlocking `--max-seq 524288` on `2× V100-16GB`) is supported across `B=1..8`,
    `DFlash2`, and Hybrid URC, but combining `--loop-adapter` with `--kv-fp4-nope` is **rejected
    fail-closed at launch**; looped inference requires `Q8_0_64` (`--kv-q8`) or FP16 (`--kv-fp16`) KV.
  - **`--kv-k8v4` multi-slot & Hybrid URC `kv_mode=3` scope (post-PRs `#74`, `#77`):** Asymmetric
    `Q8_0_64 K + centered FP4-E2M1 V` (`-23.53%` KV VRAM, `832 B/tok/layer/GPU`) supports
    single-stream `B=1..8`, `DFlash2`, `--single-card`, multi-slot `--serve-slots 2..4`,
    `--batch-max >= 2`, `--bench-batch`, `--bench-joint-spec` (`-256 MiB/GPU` at `U=4, 16K`), and
    `--prefix-cache` (DDR4 Hybrid URC `kv_mode=3`, `53,248 B/blk/layer`, `851,968 B/blk/rank`, `64`
    DMAs, isolated namespace salt). PR `#77` (`39dc8fe`) replaced Stage-1 serial per-slot K8V4
    full-attention (`1,024`/`256` QMDs) with `48` batched multi-slot QMDs/GPU and dynamic
    `active_sk` `grid_y` trimming, eliminating the prior throughput gap (`T9_k8v4 B=16` `723.23 ->
    918.15 tok/s` [`+26.95%`] stacked with PR `#78`, matching `Q8` `918.47 tok/s` at `-256 MiB/GPU`;
    `T7_k8v4` `526.44 tok/s`, `T8a_k8v4 16K` `419.09 tok/s`); fails closed at startup if combined
    with `--loop-adapter`, `--hgca`/`--bench-hgca`, `--df2-retrieve`, or conflicting KV flags
    (`--kv-q8`, `--kv-fp16q`, `--kv-fp4-nope`, `--kv-fp16`).
  - **`--single-card` (`TP=1`) scope (post-PR `#69` & PR `#82`, `ee7018e`):** Supports Diamond safetensors
    checkpoints and Diamond safetensors `--dflash2` drafters (**`242.88 tok/s`** mean [`244.12` peak] on `Diamond v3` +
    `dflash2/` via PR `#82` full-width `grid-Y=2` dispatch & `I3G128 v2` kernels, `55.75 tok/s` `B=1`, `128/128` bit-exact `0`-ULP vs `TP=2`), all KV modes, solo `--serve`,
    `--nvlink-vault`, and `--spec-sass`; fails closed on GGUF checkpoints/drafters, `--df2-retrieve`,
    `--serve-slots 2..4`, `--batch-max >= 2`, `--bench-batch`, `--bench-joint-spec`, `--loop-adapter`,
    `--hgca`, `--tp-asym`, `--image`/`--mmproj`, `--attn-dlsa`, `--prefix-cache`, and combining
    `--dflash2` with `--spec-sass`.

---

## `K12` `[closed]` — `SM70` Emulator `MUFU` Transcendental Approximation (Resolved in PR `#71`, `b43b10e`)

Prior to PR `#71`, `toolchain/emu_sm70.py` implemented the bit-accurate V100 `(2, 23, 0)` `HMMA.884`
numerical model (`F32.F32`, `F16.F16`, and `F32.F16`) and single-rounded IEEE-754 `DFMA`/`FFMA`/`HFMA2`
(`0 / 19,200` mismatches on live Tesla V100-SXM2-16GB, PR `#68`), while the seven `MUFU` SFU
transcendentals still used idealized Python `math.*` approximations (including a radians-vs-cycles
discrepancy on `SIN`/`COS`), producing the following mismatch rates vs live Tesla V100 silicon across
`8,192` inputs per op:

- `RCP`: `15.26%` · `RSQ`: `17.99%` · `EX2`: `30.51%` · `LG2`: `33.97%` · `SQRT`: `16.10%` ·
  `COS`: `82.54%` · `SIN`: `99.82%`.

**Resolution (PR `#71`, `b43b10e`):** Replaced idealized `math.*` for all seven Volta `SM70` FP32
`MUFU` instructions (`RCP`, `RSQ`, `SQRT`, `EX2`, `LG2`, `SIN`, `COS`) with hardware-extracted
piecewise-quadratic SFU ROM models sharing Volta's 15-bit truncated partial-product squarer `S15(v)`
(`128` segments for `RCP`; `64` segments for `RSQ`/`SQRT` `r0`/`r1`, `EX2`, `LG2`, `SIN`/`COS`),
exact FTZ and special-value semantics, turns-domain 25-bit `SIN`/`COS` phase reduction with quadrant
mirroring, and exact IEEE-754 rounding modes on `FMUL` (covering `FMUL.RZ` PTX `sin`/`cos`
prescaling). Verified exhaustively against live Tesla V100-SXM2-16GB (`SM 7.0`) silicon:
**`0 / 38,654,705,664`** mismatches across all `2^32` FP32 inputs × `9` paths (`0 / 4,294,967,296`
each for `RCP`, `EX2`, `LG2`, `SIN_RAW`, `COS_RAW`, `SIN_PTX`, `COS_PTX`, `RSQ`, `SQRT`, `4.065 s`
total), **`0 / 921,600`** direct Python `emu_sm70` stratified cross-check (`102,400`/op), and
**`65,536`** 1-bit fault-injection mismatches detected (`tests/test_emu_mufu_sm70.py`).

---

## `K13` `[closed / negative result]` — Single-Wave `grid=(48,1)` `k_gdn_decode_fused_b8_v2_sm70` Pruned After Silicon Ablation

A candidate single-wave `grid=(48,1,1)` (`512` threads/CTA, `64` V-cols/CTA in one pass, `+720`
SM70 slots / `+11,520 B` `.rodata`) replacement for `k_gdn_decode_fused_b8_sm70` (`grid=(96,1)`
2-wave + global spinlocks) was evaluated on live Dual Tesla V100 (`1,147/1,120 MHz`) via symmetric
8-leg palindrome ablation alongside `k_gemv_bn8_i8g64_16w_v2_sm70`.

- **Measured result:** Regressed `T3` `DFlash2` **`-0.31%`** (`296.25 -> 295.33 tok/s`, every
  candidate leg slower than every control leg) and `S2` single-card `DFlash2` **`-0.26%`**
  (`219.10 -> 218.55 tok/s`, verify `+0.075 ms`), with negligible gains on `T2` (`+0.36%`, `-47 µs`)
  and `S1` (`+0.08%`, `-16 µs`). Hardware GPU 0 QMD timestamps confirmed `48x gdn_ab_b8` was
  flat-to-slower (`T2` `619 -> 619 µs`, `S1` `619 -> 629 µs`, `S2` `1,416 -> 1,419 µs`): launching
  only `48` CTAs on an `80`-SM GV100 leaves **`32/80` SMs (`40%`) idle**, reducing HBM2 MSHR
  parallelism across the `1.50 MiB` `ssm_state` read/write and cancelling the eliminated Wave-2
  tail and spinlock savings.
- **Resolution:** Cleanly pruned before PR `#79` (`0d6cf03`) rather than spending `+720` SASS
  slots on a regressive kernel; only the silicon-verified `k_gemv_bn8_i8g64_16w_v2_sm70` (`+3.08%`
  `T2`, `+1.28%` `T3`, `+416` slots) shipped.

