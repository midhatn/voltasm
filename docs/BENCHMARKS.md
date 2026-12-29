# Silicon Benchmarks & Reproduction Methodology

All performance figures below were measured on real **Dual NVIDIA Tesla V100-SXM2-16GB**
(`GV100` / `SM70`, `TP=2`) and **NVIDIA A100-SXM4-40GB** (`SM80`) hardware running
**[`MidhatN/Qwen3.8-27B-V100-FP6-Diamond`](https://huggingface.co/MidhatN/Qwen3.8-27B-V100-FP6-Diamond)**
(with its bundled co-quantized `dflash2/` drafter and intact `model.visual.*` vision tower)
and **`Qwen3.8-27B-UD-Q5_K_M.gguf`** (with `Qwen3.8-27B-DFlash2-Q8_0.gguf` and `mmproj-F16.gguf`).

---

## 1. Hardware & Measurement Disclosure

- **Dual-V100 (`SM70`) Host:** `2× NVIDIA Tesla V100-SXM2-16GB` (`GV100` / `SM70`, 80 SMs each, 6-link NVLink 2.0 `NV6`), proprietary NVIDIA Linux driver `580.196.07` (offline CUDA `12.9.2` `nvdisasm` used strictly for static verification and `cuBLAS 12.9.2` ceiling measurement — never linked into `./voltasm`).
- **Dual-V100 Power & Memory Clocks:** `300 W` VBIOS TDP cap per GPU; ECC disabled; HBM2 clocks `1,147 / 1,174 MHz` (`2,322.2 GB/s` measured read-only aggregate across both GPUs; stock-ECC V100s scale proportionally with HBM2 bandwidth — see [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md)).
- **Dual-V100 `cuBLAS 12.9.2` FP16→FP32 Pure-GEMM `pp512` Ceiling:** **`132.60 ms` (`3,861.3 tok/s`)** (pure projection GEMMs only, excluding attention, GDN recurrence, norms, and NVLink AllReduces).
- **Single-A100 (`SM80`) Host:** `NVIDIA A100-SXM4-40GB` (`CC 8.0`, `108 SMs`, `39.49 GiB` HBM2e, `1,378.91 GB/s` measured STREAM ceiling), Driver `580.82.07`, CUDA `13.0`, cold-L2 (`48 MiB` L2 flush before every iteration), real `Qwen/Qwen3.8-27B` BF16 weights (`model-00001-of-00018.safetensors`).
- **Methodology:** Idle-hardware preflight (`0%` GPU util, `0 MiB` VRAM used, `0` competing compute processes, `0` thermal/power throttle flags) before every `ABBA` and cold-L2 series.

---

## 2. Dual-V100 (`SM70`, `TP=2`) — `V100-FP6-Diamond` Text & `256K` Context (`v0.5.0`)

| Workload (`MidhatN/Qwen3.8-27B-V100-FP6-Diamond` + native `dflash2/`) | `./voltasm` | Peak VRAM / GPU | Notes & Parity |
|---|---:|---:|---|
| **Direct HF Load + On-the-Fly `RD32` Repack** | **`12.54 s`** (`12.44–12.71 s`) | `11,812 MiB` | `6` LM shards (`22.31 GiB`) + native HF BPE tokenizer |
| **`pp512` Prefill (zero-scratch fused `HMMA.884` Stream-K)** | **`3,566.18 tok/s`** | `11,812 MiB` | **`92.4%`** Dual-V100 `cuBLAS 12.9.2` FP16 ceiling; `-2.87 GiB/GPU` vs unified GGUF; `0 us` DQ |
| **Pure `B=1` `tg128` (`p0`, `--kv-q8`)** | **`77.45 tok/s`** | `11,812 MiB` | **`1.83×`** `llama.cpp` (`42.22 tok/s`); `128/128` exact vs `DFlash2` |
| **Pure `B=1` `tg128` (`plen=4,061`, `--kv-q8 --rope-fp64`)** | **`73.53 tok/s`** | `11,812 MiB` | Multi-chunk prefill + FP64 modular RoPE |
| **Lossless `DFlash2` (`p0`, `--frspec off`)** | **`296.94 tok/s`** | `12,668 MiB` | **`7.03×`** `llama.cpp`; `128/128` bit-exact |
| **Lossless `DFlash2` (`p4` code, `--frspec 64k`)** | **`461.24–489.31 tok/s`** | `12,668 MiB` | **up to `11.6×`** `llama.cpp`; `128/128` bit-exact |
| **Lossless `DFlash2` (`code_edit`, `--frspec 32k --spec auto`)** | **`381.69 tok/s`** | `12,668 MiB` | `M8-SAM` + `Top7LmsCtrl`, `256/256` bit-exact |
| **Lossless `DFlash2` (`plen=4,061`, `--frspec 64k`)** | **`383.05 tok/s`** | `12,668 MiB` | `128/128` bit-exact |
| **`256K` Needle Recall (`--max-seq 262144 --embed-host --dflash2 dflash2/`)** | **PASS (`63194`)** | `15,767 MiB` | `plen=4,231..4,277` (`292.05 tok/s`), `617 MiB/GPU` margin |

*Note on cross-table `DFlash2` variance:* Speculative acceptance (`tau`) depends strongly on prompt text, `--raw` vs chat-template wrapping, and `--frspec` draft-head cutoff (`32k`/`64k`/`off`). Each `ABBA` table below (`§5.4`, `§5.6`, `§5.7`, `§5.8`) holds prompt, flags, and token count strictly identical between its baseline (`A`) and candidate (`B`) columns, so absolute `p0`/`p4` `DFlash2` rates naturally differ across separate suites (e.g. `§2` `296.94` / `461.24–489.31 tok/s` vs `§5.4` `211.25` / `282.70 tok/s` vs `§5.6`/`§5.7` `274.12–274.36 tok/s`).

---

## 3. Dual-V100 (`SM70`, `TP=2`) — Live 4-Pillar Pure-SASS Vision (`0.00 MiB` Explicit ViT VRAM)

Zero bytes of explicit `NV01_MEMORY_LOCAL_USER` VRAM are allocated for ViT weights, activations,
or embeddings (`898 MiB` weights + `4 MiB` staging live in NUMA Node-0 DDR4; compute reuses
`G_WF16_VA` `176 MiB` + `G_ACT_VA` `64 MiB`). `nvidia-smi` shows a constant `+2 MiB/GPU` delta
(`11,812 -> 11,814 MiB`) across `256p`–`4K` from NVRM UVM 4 KiB PTE metadata, and `0 MiB` delta
on text-only runs.

| Workload | Cold ViT Latency | Warm `SHA-256` Cache | Decode Throughput | Verification & Parity |
|---|---:|---:|---:|---|
| **Golden `256×256` (`256→64` tok, `rope_delta=-56`)** | **`154.88 ms`** | **`0.00 ms`** | `77.44 tok/s` (`B=1`) | `0` NaN/Inf; `l2=472.68` vs FP32 ref `472.54` (`0.0306%`); `first8 cos=0.99999851`; Diamond vs `mmproj-F16` **`cos=0.9999997839`** |
| **Live OCR `576×576` — Diamond native `visual.*`** | **`157.91 ms`** | **`0.00 ms`** | **`76.80`** (`B=1`) / **`289.07 tok/s`** (`DFlash2`) | Verbatim OCR (`847291`, `def fib(n)`, `1379`), **`81/81` bit-exact** |
| **Live OCR `576×576` — `UD-Q5_K_M` + `mmproj-F16.gguf`** | **`157.82 ms`** | **`0.00 ms`** | **`75.07`** (`B=1`) / **`311.39 tok/s`** (`DFlash2`) | Verbatim OCR (`847291`, `def fib(n)`, `1379`), **`81/81` bit-exact** |
| **Full `1080p` (`1920×1080`, `8,160→2,040` tok, 1 pass)** | **`463.62 ms`** | **`0.00 ms`** | `75.13 tok/s` (`B=1`) | `96/96` bit-exact across `4K`, `--rope-fp64`, `8K`, `DFlash2 8K`, `DFlash2 256K (--embed-host)` |
| **`4K` (`3840×2160` automatic downscale)** | **`452.35 ms`** | **`0.00 ms`** | — | Zero OOM; fits single-pass `176 MiB` scratch arena |
| **Simultaneous `75 KB` Prompt Needle + Visual OCR** | — | — | PASS | Recalls needle `998877` (byte `69,600`) + visual OCR `847291` in one `12,765`-token prompt (zero truncation) |

---

## 4. Dual-V100 (`SM70`) — Unsloth `UD-Q5_K_M.gguf` Zero-Regression & Engine Comparison

| Workload (`Qwen3.8-27B-UD-Q5_K_M.gguf`) | `./voltasm` (`v0.5.0`) | Delta vs Pre-Vision `ABBA` | vs `llama.cpp` / `ik_llama.cpp` | Peak VRAM / GPU |
|---|---:|---:|---:|---:|
| **`pp512` prefill (default unified)** | **`3,482.89 tok/s`** | `-0.04%` (parity) | **`3.33×`** `llama.cpp` / **`7.15×`** `ik_llama.cpp` | `14,753 MiB` |
| **Pure `B=1` `tg128` (`--decode-compact`)** | **`75.33 tok/s`** | `+0.01%` (parity) | **`1.78×`** `llama.cpp` (`42.22`) / **`1.90×`** `ik_llama.cpp` (`39.7`) | `10,866 MiB` |
| **Lossless `--dflash2 --decode-compact` (`p4` code)** | **`438.61 tok/s`** | `+0.05%` (parity) | **`10.39×`** `llama.cpp` (`128/128` bit-exact) | `11,972 MiB` |

---

## 5. Dual-V100 (`SM70`, `TP=2`) — OpenAI `--serve`, Hybrid URC, Continuous Batching & `HGCA-Exact` (`v0.6.0`)

### 5.1 Live OpenAI HTTP/SSE Server (`--serve`) & Layer-Wise Overlapped `NVC3B5` Prefix Cache (`--prefix-cache`)

Measured end-to-end over live HTTP/1.1 + SSE on idle Dual Tesla V100 (`0% / 0 MiB` preflight, clean `SIGTERM` shutdown returning `rc=0` and `0% / 0 MiB`):

| Model & Serving Scenario | Cold TTFT | Warm URC TTFT | `NVC3B5` Restore / Save | Cached Tokens | Peak VRAM / GPU | Verification |
|---|---:|---:|---:|---:|---:|---|
| **Diamond + `dflash2/`** — SSE Thinking (`enable_thinking: true`) | **`114.0 ms`** | — | — | — | `12,670 MiB` | `62/62` valid SSE JSON chunks, clean `reasoning_content` + `content`, `0` `<think>` leak |
| **Diamond + `dflash2/`** — Multi-turn Hermes `<tool_call>` + `role: "tool"` | **`276.6 ms`** | **`174.2 ms`** (`-37.0%`) | **`27.21 ms` / `19.53 ms`** | **`473 / 527` (`89.8%`)** | `12,670 MiB` | Valid `delta.tool_calls` (`finish_reason="tool_calls"`) + warm URC restore |
| **Diamond + `dflash2/`** — Multimodal `image_url` (`ocr_code_576.ppm` `data:` URI) | **`436.8 ms`** (`160.08 ms` ViT) | **`273.1 ms`** (`0.00 ms` ViT cache) | — | — | `12,670 MiB` (`+0.00 MiB` ViT) | Verbatim `847291`, `def fib(n)`, `1379`; repeat turn `0.00 ms` SHA-256 cache hit |
| **Unsloth `UD-Q5_K_M` + `mmproj-F16` + `DFlash2-Q8_0`** — Multi-turn URC (`kv=FP16`) | **`189.4 ms`** | **`129.6 ms`** (`-31.6%`) | **`26.66 ms` / `16.40 ms`** | **`234 / 256` (`91.4%`)** | — | Recalled `ZEBRA42`, `reasoning_content` + `content` clean |
| **Unsloth `UD-Q5_K_M` + `mmproj-F16`** — `image_url` OCR & Agentic `crop_zoom` ROI | `160.07 ms` ViT | — | — | — | — | Full OCR (`350` tok): verbatim `847291`/`def fib(n)`/`1379`; `crop_zoom [0,0,576,256]`: `166` tok top-half only |

### 5.2 Continuous Batching (`B=1..16`), Sarathi, `TETRIS` & `ReplaySSM` (`--batch-max 16 --bench-batch`)

Measured on `V100-FP6-Diamond` + `dflash2/` (`+2,224 MiB/GPU` VRAM for `B_max=16` per-slot GDN + `Q8_0_64` KV + 4 MiB QMD arena):

| Batching Workload | Kernel Tile | Step Latency | Aggregate Throughput | Speedup vs `B=1` | Parity |
|---|---|---:|---:|---:|---|
| **`B=1` decode** | `BN=16` | `14.58 ms` | **`68.58 tok/s`** | `1.00×` | `16/16` bit-exact |
| **`B=2` continuous batch** | `BN=16` | `15.71 ms` | **`127.27 tok/s`** | `1.86×` | `16/16` bit-exact |
| **`B=4` continuous batch** | `BN=16` | `17.54 ms` | **`227.99 tok/s`** | `3.32×` | `16/16` bit-exact |
| **`B=8` continuous batch** | `BN=16` | `21.60 ms` | **`370.32 tok/s`** | `5.40×` | `16/16` bit-exact |
| **`B=16` continuous batch** | `BN=16` | `29.46 ms` | **`543.19 tok/s`** | **`7.92×`** | `16/16` bit-exact |
| **Sarathi (`C_prefill=16` + `B_decode=8`, `B_tot=24`)** | `BN=32` | `44.19 ms` | **`543.11 tok/s`** | **`7.92×`** | `8/8` decode bit-exact |
| **`TETRIS` uneven verify (`K={4,3,2,1}`, `B_tot=10`)** | `BN=16` | `24.42 ms` | — | — | `4/4` bit-exact |
| **`ReplaySSM` rollback (`K=8`, `acc=3`, `rej=5`)** | — | **`0.49 ms`** | — | — | `1/1` bit-exact (`next_tok=220`) |

### 5.3 Zero-Libc AVX2 `HGCA-Exact` Host-RAM Attention (`--bench-hgca`) & `--tp-asym auto`

- **Live Layer-63 `Q8_0_64` Parity (`L=257`, `12` Q-heads, real GPU tensors, `||Q||_2 = 55.43`):**
  `mean_abs_err = 0.003138`, `max_abs_err = 0.125774` vs GPU `INT8 IDP4A` FlashDecoding (which quantizes `Q` to INT8; against an exact FP64 reference, `hgca_attn_q8_0_64_avx2` achieves `< 1e-4` max error even under `1000.0` RoPE outlier scales).
- **Real-KV-Tiled DDR4 Bandwidth (`L=16,384`, 16 layers × 2 KV heads = `272.0 MiB` [`285.2 MB`], Dual Xeon E5-2695 v4 36C/72T):**
  - `T=1`: `146.92 ms` (`1.94 GB/s`) · `T=18`: `16.34 ms` (`17.45 GB/s`) · **`T=36` (36 physical cores, optimal)**: **`9.26 ms` (`30.81 GB/s`)** · `T=72` (SMT): `12.91 ms` (`22.09 GB/s`, cross-NUMA/HT contention).
- **`--tp-asym auto` Bandwidth Probe:** `GPU0 = 353.42 GB/s`, `GPU1 = 353.24 GB/s`, `ratio = 1.00 (< 1.030 guard)` → stays symmetric (`8704/8704`).

### 5.4 Idle-GPU Symmetric `ABBA` Text-Only Zero-Regression (`v0.6.0` vs `v0.5.0`)

| Workload (Idle-GPU Symmetric `ABBA`) | `v0.5.0` Baseline | `v0.6.0` | Delta | Token Parity |
|---|---:|---:|---:|---|
| **Diamond `pp512`** | `3,556.61 tok/s` | **`3,558.73 tok/s`** | `+0.06%` | `next_tok = 314` (exact) |
| **Diamond `B=1` `tg128`** | `77.56 tok/s` | **`77.56 tok/s`** | `+0.00%` | `128/128` bit-exact |
| **Diamond `DFlash2` `p0`** | `211.19 tok/s` | **`211.25 tok/s`** | `+0.03%` | `128/128` bit-exact |
| **Diamond `DFlash2` `p4`** | `282.65 tok/s` | **`282.70 tok/s`** | `+0.02%` | `128/128` bit-exact |
| **Unsloth `UD-Q5_K_M` `pp512`** | `3,480.66 tok/s` | **`3,480.76 tok/s`** | `+0.00%` | `next_tok = 314` (exact) |
| **Unsloth `UD-Q5_K_M` `B=1` `tg128` (unified)** | `50.98 tok/s` | **`50.99 tok/s`** | `+0.03%` | `128/128` bit-exact |
| **Unsloth `UD-Q5_K_M` `DFlash2` (unified)** | `153.62 tok/s` | **`153.67 tok/s`** | `+0.03%` | `128/128` bit-exact |

### 5.5 Project Diamond-Loop — 80-SM Cooperative FP16 Adapters, `TreeWY` + `DFlash2` & Held-Out Eval (`v0.7.0`)

Measured live on idle Dual Tesla V100-SXM2-16GB (`0% / 0 MiB` preflight) with real upstream
`sliderforthewin/Looped-Qwen3.8-27B` `v3` (`ckpt_final.safetensors`) and `v3.1`
(`v3.1/ckpt_200.safetensors`) weights converted to `.dloop` v3 FP16 (`682` keys, `125.22 MiB` on disk,
`102.75 MiB/GPU` weights + `44.50–65.36 MiB/GPU` state/QMD in VRAM):

- **Silicon Barrier Stress & 80-SM Cooperative A/B (`--bench-loop`):**
  - `10,000` consecutive 80-SM persistent launches on GPU 0 + `10,000` on GPU 1 (`160` SMs, `39,800`
    L2 grid barriers via `STG.E.STRONG.GPU` / `LDG.E.STRONG.GPU` + `WARPSYNC` ITS reconvergence):
    **`193.30 ms`**, `0` hangs, `0` errors.
  - `B=1` adapter overhead (`D=5120`, `rank=128`): Legacy 1-SM FP32 **`6.44 ms`** vs 80-SM FP16
    **`0.98 ms`** (**`6.56×` speedup**, max parity error `< 1.8e-5` across `v3.1` & `v4.1` modes).
  - `B=8` adapter overhead: Legacy 1-SM FP32 `6.35 ms` vs 80-SM FP16 **`3.66 ms`** (`1.74×` speedup).
  - `TreeWY` (`K10`) linear (`N=8, win=-1`) & binary-tree (`N=15, win=11`): **`0.00e-6`** error vs
    FP64 reference (`0` mutated `S_0` bits on non-mutating verify); `BallotCompact` (`K11`) bit-exact
    including `NaN` pruning.

| Live Dual-V100 Configuration (`V100-FP6-Diamond`, `TP=2`) | Decode `tok/s` | `DFlash2 tau` | Parity / Verification |
|---|---:|---:|---|
| Stock unlooped `T=1` baseline | `77.38` | — | Reference (`0.00 MiB/GPU` adapter delta) |
| `v3.1` `--loop-t 1` control | `77.31` | — | **`128/128` BIT-EXACT** vs unlooped |
| Real `v3` `T=2` (`80` eff. layers) | `54.66` | — | Coherent multi-step reasoning |
| Real `v3` `T=2 + DFlash2` (`TreeWY` `K10`) | **`99.45`** | `4.88` | **`128/128` BIT-EXACT** vs `v3` `T=2` |
| Real `v3` `T=2 + LoopCD-Hidden` (`omega=0.5`) | `54.63` | — | `<think>`-only token-ID gating |
| Real `v3` `T=2 + LoopCD-Hidden + DFlash2` | **`103.86`** | `5.08` | **`128/128` BIT-EXACT** vs `v3` `T=2+CD` |
| Real `v3.1` `T=2` (`80` eff. layers) | `54.66` | — | `5/5` bit-exact deterministic runs |
| Real `v3.1` `T=2 + DFlash2` (`TreeWY` `K10`) | **`99.61`** | `4.88` | **`128/128` BIT-EXACT** vs `v3.1` `T=2` |
| Real `v3.1` `T=2 + LoopCD-Hidden` (`omega=0.5`) | `54.49–54.64` | — | Quoted `"</think>"` immunity verified (`cd_think_steps=109`, flips strictly at token `248069`) |
| Real `v3.1` `T=2 + LoopCD-Hidden + DFlash2` | **`101.88–103.31`** | `5.04–5.08` | **`384/384` BIT-EXACT** crossing `</think>` boundary |
| Real `v3.1` `T=3` (`96` eff. layers) | `44.13` | — | Coherent multi-step reasoning |
| Real `v3.1` `T=2 + EchoLock + Riccati + CHASE` | `54.58` | — | All runtime stability guards active |

- **Hardened Looped Prefill, Dynamic `--serve` `loop_t`, Multimodal Vision & Live `K6` Riccati (`v0.7.1`):**
  - Long-prompt `T=2 + DFlash2` (`L~300 > 8`, after fixing prefill tap chunk cap `<= 8`): `tau` rose
    `4.20 -> 4.85` (**`+15.5%`**) and decode rose `87.00 -> 98.83 tok/s` (**`+13.6%`**, `64/64` bit-exact).
  - Direct `--loop-adapter <dir>` & raw upstream FP32 `v3.1/ckpt_200.safetensors` (`"__metadata__":null`)
    match `.dloop` v3 FP16 bit-exact; multimodal `--image` + `--loop-adapter` + `--dflash2` executes
    cleanly with Layer-0 visual embedding splice in both CLI and `--serve`.
  - Dynamic per-request `loop_t` (`1`, `2`, `3`) on a `--serve --loop-t 3 --prefix-cache` server rebuilds
    compiled QMD depth on demand (`r1 != r2 != r3`, `cold == warm` 100% bit-exact after intervening
    requests) with causally split `<think>` prefill preventing `<|im_end|>` prefix-cache contamination.
  - Live `K6` Riccati contraction damping (`flags |= 4`, `m_{p-2}` mode) verified in `--bench-loop`
    (`m1=0, m2=1, m3=3 -> 1.58f < 1e-5`, `damped=1.0f`) and live `T=4` inference (`64/64` `plain == df2`).
- **Clean Zero-Leakage 12-Problem Held-Out Math + Python Coding Bring-Up Eval (`--serve --dflash2`,
  `max_tokens=768`, sandboxed `ParallelTreeVerifier`, zero ground-truth leakage on retries):**
  - `T=1` Base (control): `9/12` (`5/6` math, `4/6` code, `7,124` tok, `328.69 tok/s` eff.).
  - `T=2` Looped (`v3.1`): `8/12` (`6/6` math, `2/6` code, `6,223` tok, `106.28 tok/s` eff.).
  - `T=2 + LoopCD-Hidden (omega=0.5)`: `7/12` (`6/6` math, `1/6` code, `5,998` tok, `107.40 tok/s` eff.).
  - `T=2 + LoopCD-Hidden + ACE/GEPA + tree_verifier.py` (`<= 2` attempts, zero expected-answer leakage):
    **`12/12`** (`6/6` math, `6/6` code, `6,529` tok, `104.16 tok/s` eff.).
  - *Honest small-N disclosure:* `N=12` is a live end-to-end bring-up smoke check (see `K10` in
    [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md)); 1-shot `T=2` code misses truncated inside `<think>` at `768`
    tokens, while playbook formatting + sandboxed traceback feedback recovered all `6/6` code tasks.
- **CPU `FP-Solve` & `CuAsmRL` Real-Silicon Ceiling Checks:**
  - `FP-Solve` (`tools/diamond_loop/fp_solve_vfp6.py`) reduced unseen E2M3 quantization-drift MSE by
    **`8.92%`** (`0.012173 -> 0.011087`, cosine `0.994537 -> 0.995027`, NLL `4.9679 -> 4.9650`, `46`
    adapter tensors updated, base weights frozen, `T=1` diff `0.0`).
  - `CuAsmRL` (`tools/diamond_loop/sass_evo_sm70.py`, 30 generations) confirmed **`0.0` cycle delta**
    on both `k_loop_workspace_entry_v2_sm70` (`42.0 -> 42.0` cyc) and `k_gemv_bn8_hmma_vfp6_sm70`
    (`20.0 -> 20.0` cyc) because both kernels are memory/barrier-bound on GV100; baseline hand-audited
    schedules are preserved unchanged.

### 5.6 Idle-GPU Symmetric `ABBA` Text-Only Zero-Regression (`v0.7.1` vs `v0.6.0`)

Measured unlooped (no `--loop-adapter`) on idle Dual-V100 (`0% / 0 MiB` preflight) against clean
`main @ 749867f`:

| Suite | `v0.6.0` (`main @ 749867f`) | `v0.7.1` (Hardened) | Delta | Token Parity |
|---|---:|---:|---:|---|
| Diamond `pp512` | `3,562.24 tok/s` | `3,564.07 tok/s` | `+0.05%` | BIT-EXACT (`next_tok=314`) |
| Diamond `B=1 tg128` | `77.48 tok/s` | `77.49 tok/s` | `+0.01%` | **`128/128` BIT-EXACT** |
| Diamond `DFlash2 tg128` | `274.31 tok/s` | `274.36 tok/s` | `+0.02%` | **`128/128` BIT-EXACT** |
| Diamond `Vision` (`112×112`) | `77.44 tok/s` | `77.44 tok/s` | `-0.01%` | **`32/32` BIT-EXACT** |
| Unsloth `UD-Q5_K_M pp512` | `3,481.39 tok/s` | `3,485.64 tok/s` | `+0.12%` | BIT-EXACT (`4/4` iters) |
| Unsloth `UD-Q5_K_M` (`--decode-compact` `tg128`) | `75.39 tok/s` | `75.45 tok/s` | `+0.07%` | **`128/128` BIT-EXACT** |
| Unsloth `UD-Q5_K_M` (`--decode-compact` `DFlash2`) | `289.72 tok/s` | `289.56 tok/s` | `-0.05%` | **`128/128` BIT-EXACT** |

### 5.7 Warm-URC `DFlash2`, Async Wire-TTFT, Probabilistic Sampling & SM70 Microarch Upgrades (`v0.8.0`)

Measured live on idle Dual Tesla V100-SXM2-16GB (`0%` util, `0 MiB` VRAM, `performance` CPU governor,
`0` ECC errors via `tools/v100_ops_qa_gate.py preflight --expected-sm-clock 1530`):

- **Live Dual-V100 6-Suite Kernel Self-Test (`--bench-v100`):** **`6/6` PASS** across all `7/7` new
  SM70 kernels in `engine/kernels/kernels_v100_ext_sm70.asm` (`k_pr7_tap_f32_to_f16_clamped_sm70`,
  `k_pr7_fast_divmod_u32_sm70` [`96/96` exact], `k_pr7_i8g64_v2_unpack_test_sm70` [`0x4800` v2 + v1
  compat], `k_pr7_top20_merge_sm70` [`5120+5120 -> K=20` tie-break + NaN guard],
  `k_pr7_flash_decode_fp16q_q8kv_sm70`, `k_pr7_kv_pack_fp4_nope_sm70`, and
  `k_pr7_flash_decode_q8rope_fp4nope_sm70`).

| Feature / Live Dual-V100 Measurement (`V100-FP6-Diamond`, `TP=2`) | Baseline / Control | Upgraded (`v0.8.0`) | Gain / Parity |
|---|---:|---:|---|
| **Warm-URC `DFlash2` (`1.8K–2.9K` multi-turn `--serve --prefix-cache 4096`)** | Cold TTFT `694.6–975.5 ms` · Warm `B=1` fallback `74.5 tok/s` | **Warm TTFT `167.8–210.9 ms`** · **Warm `DFlash2` `244.1–393.1 tok/s`** | **`4.1×–5.0×` lower TTFT**\*, **`3.3×–5.2×` faster warm decode**; `96/96` bit-exact on `512`-aligned `cached=1536` |
| **Async Wire-TTFT (`sse-gap-probe` live `/v1/chat/completions`, `n=64`)** | Sync save stalled TTFT / `[DONE]` | **Wire-TTFT `119.10 ms`**, `tok1->tok2 = 14.88 ms`, **`[DONE]` gap `0.015 ms`** | **`passed: true` (`0` violations)**, `388.6` SSE events/s (`max_gap = 16.18 ms`) |
| **Probabilistic `DFlash2` Sampling (`T=0.7, top_p=0.95, seed=42/43/44`)** | Plain `B=1` `75.8 tok/s` | **`156.2–232.1 tok/s`** (`T=1.0`: `162.8–169.0 tok/s`; `top_k=20, pp=1.0`: `163.3–188.2 tok/s`) | `T=0` `80/80` bit-exact vs plain; `seed=42` `100%` repeatable; `42/43/44` genuinely distinct |
| **`FR-Spec 32K` Special-Token Pinning (`248044..248076`)** | Plain `B=1` `77.54 tok/s` | **`382.45 tok/s` (`tau = 6.14`)** | **`43/43` bit-exact** crossing `<think>`, `</think>` (`248069`) & `<|im_end|>` (`248046`) |
| **`--kv-fp16q` `HMMA.884` FP16-Q FlashDecode (`K9` Layer-63 `L=257`)** | `IDP4A` `max_abs = 0.125774` (`mean = 0.003138`) | **`max_abs = 0.002944` (`mean = 0.000199`)** | **`42.7×` lower `max_abs_err`**, `128/128` bit-exact vs `--kv-fp16`; `L=4015` `DFlash2` **`201.01` vs `193.76 tok/s` (`+3.7%`)**; `L=16012` prefill `542.51` vs `535.27` (`+1.4%`); `B=1` `L=4015` `66.57` vs `73.62` (`-9.6%`) |
| **Asymmetric `--kv-fp4-nope` (`512K` Native Context on `2× V100-16GB`)** | `256K` (`Q8_0_64`, `1088 B/tok/layer`) | **`--max-seq 524288 --embed-host --rope-fp64`: `75.87 tok/s`** (`640 B/tok/layer`) | **`-41.18%` KV VRAM**, zero OOM on `2× V100-16GB`, coherent generation (`28/28` initial tokens bit-exact vs FP16 ref) |

#### Idle-GPU Symmetric `ABBA` Zero-Regression (`v0.8.0` vs `v0.7.2` `main @ fabdc11`)

Measured on idle Dual Tesla V100 (`0% / 0 MiB` preflight, symmetric `A -> B -> B -> A` order):

| Suite | `v0.7.2` (`fabdc11`) | `v0.8.0` | Delta | Token Parity |
|---|---:|---:|---:|---|
| Diamond `pp512` | `3,569.44 tok/s` | **`3,562.41 tok/s`** | `-0.20%` | **BIT-EXACT (`4/4` iters)** |
| Diamond `B=1 tg128` | `77.48 tok/s` | **`77.44 tok/s`** | `-0.05%` | **`128/128` BIT-EXACT** |
| Diamond `DFlash2 tg128` | `274.42 tok/s` | **`274.12 tok/s`** | `-0.11%` | **`128/128` BIT-EXACT** |
| Diamond `Vision` (`224×224`) | `77.38 tok/s` | **`77.38 tok/s`** | `+0.00%` | **`64/64` BIT-EXACT** |
| Unsloth `UD-Q5_K_M pp512` | `3,488.83 tok/s` | **`3,487.46 tok/s`** | `-0.04%` | **BIT-EXACT (`4/4` iters)** |
| Unsloth `UD-Q5_K_M` (`--decode-compact` `tg128`) | `75.31 tok/s` | **`75.44 tok/s`** | `+0.17%` | **`128/128` BIT-EXACT** |
| Unsloth `UD-Q5_K_M` (`--decode-compact` `DFlash2`) | `289.78 tok/s` | **`289.24 tok/s`** | `-0.19%` | **`128/128` BIT-EXACT** |

*\*`4.1×–5.0×` TTFT span includes intermediate multi-turn prompts in addition to the min/max endpoint ratios (`694.6 / 167.8 = 4.14×`, `975.5 / 210.9 = 4.63×`).*

### 5.8 Live Verification Highlights — `v0.8.1` & Maintainer-Review Parity (`da5bd4c`)

- **`v0.8.1` `--kv-fp4-nope` `B=1..8`, URC Isolation & Looped Sampling (`719f77c`):**
  - Replaced `B=1`-only K-norm path with `PT_GRID_Y_B`-patched `B=1..8` fused K-RMSNorm/RoPE64 graphs: `1,054`-token `--kv-fp4-nope` prefill jumped **`6.36×`** (`74.69 -> 475.07 tok/s` plain / `471.03 tok/s` `DFlash2`, exact needle recall `849271`), and short `--kv-fp4-nope --dflash2` decode reached **`153.68 tok/s`** (`24/24` and `11/11` bit-exact vs plain).
  - Native `FP4-NoPE` Hybrid URC save/restore (`96` 1D `NVC3B5` DMAs, `3,488 B <= 12 KiB` pushbuffer) delivered **`10.4×–11.9×`** warm TTFT reduction with isolated `User A` / `User B` recall and warm `DFlash2` sampling.
  - Added fail-closed launch guards rejecting `diamond-vfp6-v2` on normal inference (`--bench-v100` unpack test only; *historical `v0.8.1` guard subsequently superseded by native `v1`/`v2` live inference in PR `#48`*) and rejecting `--loop-adapter --kv-fp4-nope` (see `K11` in [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md)).
- **Maintainer-Review Parity (`da5bd4c`, P2P Probe, Sticky GPU Poison `503` & Vision Validation):**
  - `test_hello` (`256/256`), `test_nvlink` (`4096/4096` SM70 NVLink read, **`76,196 MB/s`** 1 GiB P2P DMA, **`7,061 ns/round`** AllReduce), and a **`1,000 MiB` churn probe** (`500 × 1 MiB` `GPU_ALLOC_PEER` alloc+free on both GPUs): **`0 MiB` leaked** (`24 -> 24 MiB` per GPU).
  - Vision embedding SHA-256 and `16/16` greedy tokens bit-exact vs `v0.8.1` on both `333`-tensor `V100-FP6-Diamond` (`77.44 tok/s`) and `334`-tensor `UD-Q5_K_M` + `mmproj-F16.gguf` (`50.86` vs `50.80 tok/s`).
  - Idle-GPU symmetric `ABBA` (`64` greedy tokens, `--raw`): `UD-Q5_K_M` `B=1` `50.94` vs `50.92 tok/s` (`+0.02%`), Diamond `B=1` `77.50` vs `77.42 tok/s` (`+0.10%`), Diamond `DFlash2` (`tau=2.74`) `173.37` vs `173.41 tok/s` (`-0.03%`) — all **`64/64` BIT-EXACT**.

### 5.9 Live Verification — `--kv-fp4-nope` Per-Channel `V`-Mean Centering & GV100 Guards

Measured on idle Dual Tesla V100-SXM2-16GB (`0% / 0 MiB` preflight, zero competing compute processes) with multi-domain calibrated `kv_v_center.safetensors` (`65,936 B` file, `65,536 B` `F32 [16, 4, 256]` payload = `32 KiB/GPU` VRAM):

- **Offline held-out FP4-E2M1 `g=32` quantization SQNR (`2,197` disjoint multi-domain tokens, `16/16` full-attention layers improved, `0` regressions):**
  - Pooled: `19.613 -> 23.131 dB` (**`+3.518 dB`**, **`-55.51%` MSE**)
  - `FA14 (L59)` (`35.88%` fixed-mean energy, `R^2 = 35.27%`): **`+2.310 dB`** (**`-41.24%` MSE**)
  - `FA15 (L63)` (`79.92%` fixed-mean energy, `R^2 = 79.49%`, `cos = 0.9973`): **`+6.996 dB`** (**`-80.03%` MSE = `5.0×` lower MSE**)
- **Live Dual-V100 end-to-end `--kv-fp4-nope` quality A/B vs default `Q8_0_64` KV (`--serve`, `T=0.0`, `max_tokens=128`):**
  - `5` disjoint held-out multi-domain prompts (`science` `861` tok, `math` `1,106` tok, `prose` `593` tok, `code_rust` `1,334` tok, `long_multi` `2,439` tok w/ needle `KVC-73914-DELTA`):
    - Mean first-divergence step vs `Q8_0_64`: **`69.60 -> 90.00`** (`+20.40` tok; `prose`: `24 -> 126` tok, `math` & `long_multi`: `100%` exact `130/130` incl. wrapper tokens, needle recalled in both).
    - Mean position-wise greedy agreement vs `Q8_0_64`: **`54.46% -> 69.84%`** (`+15.38 pp`; `prose`: `20.0% -> 97.7%`).
  - `40` teacher-forced next-token top-1 prefix cuts (`20%..90%` across all `5` documents, up to `~2,200` tokens): **`38/40 (95.0%) -> 40/40 (100.0%, +5.0 pp, +2 wins / 0 losses)`**.
- **Live `--kv-fp4-nope` throughput, `DFlash2` `B=1..8` parity & `512K` boot check:**
  - Decode `tok/s` symmetric `ABBA` (`127` tok): uncentered `75.955 tok/s` (`75.96`, `75.95`) vs centered **`75.890 tok/s`** (`75.87`, `75.91`, **`-0.09%`** — noise floor).
  - Auto-detect (`<model_dir>/kv_v_center.safetensors`) == explicit `--kv-v-center` == `--dflash2` (`262.51 tok/s`, `tau = 4.50`): **`64/64` BIT-EXACT**; `--no-kv-v-center` == uncentered: **`64/64` BIT-EXACT**; missing/NaN sidecars fail closed (`rc = 1`).
  - `512K` smoke (`--max-seq 524288 --kv-fp4-nope --kv-v-center --embed-host --rope-fp64`): `rc = 0`, `76.31 tok/s`, coherent output.
- **Idle-GPU symmetric `ABBA` zero-regression vs `83db43f` (`64` greedy tokens; Vision `128×128` P6 PPM `32` tokens):**

| Suite | `83db43f` | PR #15 | Delta | Token Parity |
|---|---:|---:|---:|---|
| Unsloth `UD-Q5_K_M` (`--decode-compact`, `B=1`) | `75.27 tok/s` | **`75.31 tok/s`** | `+0.05%` | **`64/64` BIT-EXACT** |
| `V100-FP6-Diamond` (`B=1`, `Q8_0_64`) | `77.51 tok/s` | **`77.49 tok/s`** | `-0.03%` | **`64/64` BIT-EXACT** |
| `V100-FP6-Diamond` (`DFlash2`, `--frspec 64k`, `tau=3.94`) | `247.88 tok/s` | **`247.77 tok/s`** | `-0.05%` | **`64/64` BIT-EXACT** |
| Unified Diamond Vision (`333` tensors, `154.85 ms` ViT) | `77.40 tok/s` | **`77.40 tok/s`** | `+0.00%` | **`32/32` BIT-EXACT** |
| `UD-Q5_K_M` + `mmproj-F16.gguf` Vision (`334` tensors, `154.86 ms` ViT) | `50.87 tok/s` | **`50.79 tok/s`** | `-0.16%` | **`32/32` BIT-EXACT** |

### 5.10 Locked `voltasm v0.1` Baseline (`11b6756`) & Cumulative Post-`v0.1` Upgrade Benchmarks

Measured on idle `2× NVIDIA Tesla V100-SXM2-16GB` (`GV100` / `SM70`, NV6 NVLink 2.0, `1530 MHz` SM,
`1,147 / 1,174 MHz` HBM2, `ECC Disabled`, `performance` CPU governor, `0%` util / `0 MiB` VRAM / `0`
compute apps preflight before every run) using **`Qwen3.8-27B-V100-FP6-Diamond`** (`Diamond v2`,
`i8g64 0x4800/-9.0h`, `scale_shift=128` + co-quantized 5L `V100-FP6` `dflash2/`) for `TP=2` and
**`Qwen3.8-27B-V100-Diamond-v3`** (`INT3 g=128` hybrid + `dflash2/`) for `TP=1` (`--single-card`):

#### 5.10a Locked `voltasm v0.1` Baseline (`11b6756`, `2,220,664 B` ELF, `204` SM70 Kernels / `110,176` Slots)

| ID | Benchmark Suite | `v0.1` (`11b6756`) Measured | Peak VRAM (GPU0 / GPU1) | Parity / Status |
|---|---|---|---:|---|
| **`T1_pp512`** | `--bench-pp 512` (`6` iters, `Diamond v2`) | **`144.49 ms` median → `3,543.4 tok/s`** (`142.06–144.78 ms`) | `11,812 / 11,812 MiB` | `next_tok=314` (`6/6` exact) |
| **`T2_b1_short`** | Pure `B=1`, `p0`, `-n 128`, `--kv-q8 --raw` | **`77.71 tok/s`** (`1,634.39 ms`; runs `77.70`, `77.71`) | `11,812 / 11,812 MiB` | `128/128` self-consistent |
| **`T3_df2_p0_1bit`** | `DFlash2 --frspec 1bit`, `p0`, `-n 128` | **`301.00 tok/s`** (`421.93 ms`, `tau=4.70`, `draft=1.515 ms`, `verify=14.08 ms`) | `12,746 / 12,744 MiB` | **`128/128` bit-exact vs `T2`** |
| **`T4_df2_p4_code_1bit`** | `DFlash2 --frspec 1bit --spec auto`, Rust SPSC | **`247.38 tok/s`** (`513.39 ms`, `tau=3.85`, `draft=1.47 ms`, `verify=14.065 ms`) | `12,746 / 12,744 MiB` | `128/128` self-consistent |
| **`T5_df2_sampled_t07`** | `DFlash2 --frspec 1bit --temp 0.7 --top-p 0.95 --top-k 20 --presence-penalty 0.5 --seed 42` | **`217.79 tok/s`** (`583.16 ms`, `tau=3.43`, `draft=1.52 ms`, `verify=13.925 ms`, `EV-tau avg_B=6.62`) | `12,746 / 12,744 MiB` | `100%` repeatable (`seed=42`) |
| **`T6_df2_8k_evtau`** | `DFlash2 --frspec 1bit --kv-q8` (`9,806`-tok prompt, `EV-tau`, `-n 64`) | **`214.99 tok/s`** (`293.04 ms`, `tau=3.50`, `draft=1.575 ms`, `verify=14.675 ms`, `EV-tau avg_B=7.41`, `pp=2,925.4 tok/s`) | `12,885 / 12,883 MiB` | `100%` self-consistent (`6f02a52c455e3fff`) |
| **`T7_bench_joint_spec4`** | `--dflash2 --frspec 1bit --bench-joint-spec 4 -n 128` (`U=4, R=4`) | **`433.88 tok/s` agg** (`108.47/slot`, `1,170.84 ms`, `draft=2.36 ms`, `verify=16.52 ms`, `mean_tau=2.79`) | `13,322 / 13,320 MiB` | `parity=512/512`, `flush=4/4 PASS` |
| **`T8a_serve_slots4_greedy`** | Live `--serve-slots 4` SSE, `4× T=0`, `512` tok | **`419.55 tok/s` agg** (`1.2204 s`, mean TTFT `400.94 ms`) | `13,599 / 13,597 MiB` | Slot 0 SHA `5a7bdcf010353e89` |
| **`T8b_serve_slots4_mixed`** | Live `--serve-slots 4` SSE, `1× T=0 + 3× T=0.7, pp=0.5`, `512` tok | **`194.58 tok/s` agg** (`2.6313 s`, mean TTFT **`1,175.31 ms`**, tail `2,210.61 ms`) | `13,599 / 13,597 MiB` | Slot 0 `T=0` matches `T8a` (`5a7bdcf010353e89`) |
| **`T9_b16_batch`** | `--batch-max 16 --bench-batch` (`B=16`, `Sarathi`, `TETRIS`) | **`B=16`: `875.33 tok/s` (`18.28 ms/step`)** · `B=8`: `490.94` · `Sarathi`: `704.60` · `TETRIS`: `19.22 ms` · `ReplaySSM`: `0.49 ms` | `14,892 / 14,890 MiB` | `16/16` / `8/8` / `4/4` / `1/1` bit-exact |
| **`M1_mindgit_tp2`** | `--nvlink-vault 8 --bench-nvlink-vault` (`GDN_ONLY`) | **`save=466 µs` (`349.7 GB/s`), `restore=474 µs` (`343.8 GB/s`)** | `12,436 / 12,436 MiB` | `16/16 EXACT` (`0x840ac94376125a9e`) |
| **`S1_tp1_b1`** | `--single-card --gpu 0 --kv-q8 --embed-host` (`Diamond v3`, `127` tok) | **`50.91 tok/s`** (`2,494.80 ms`; runs `50.92`, `50.90`) | **`12,994 / 0 MiB`** | `0 MiB` peer GPU, `100%` self-consistent |
| **`S2_tp1_df2`** | `--single-card --gpu 0 --dflash2 --frspec 1bit` (`Diamond v3`) | **UNSUPPORTED (`rc=1`, fail-closed)** | `0 / 0 MiB` | Baseline single-card decode ceiling = `50.91 tok/s` (`S1`) |
| **`E1_emu_hmma`** | `toolchain/emu_sm70.py` `HMMA.884` vs live V100 (`6,400` vecs/mode) | `F32.F32`: **`3,381/6,400` (`52.83%`)** · `F32.F16`: **`3,288/6,400` (`51.38%`)** · `F16.F16`: `0/6,400` | CPU | Idealized FP64 late-`c` RNE before PR `#68` |
| **`E2_emu_mufu`** | `toolchain/emu_sm70.py` `MUFU` vs live V100 (`8,192` inputs/op) | `RCP 15.26%`, `RSQ 17.99%`, `EX2 30.51%`, `LG2 33.97%`, `SQRT 16.10%`, `COS 82.54%`, `SIN 99.82%` mismatches | CPU | Idealized `math.*` + radians-vs-cycles on `SIN`/`COS` |

#### 5.10b Cumulative `v0.1` → Upgraded Progression Table

| Step | Upgrade | Target Suite(s) | `v0.1` Baseline | Step Result (Verified on Live V100) | Delta vs `v0.1` | Status |
|---|---|---|---|---|---|---|
| **0** | **`voltasm v0.1` (`11b6756`)** | All suites | Reference | Reference (`2,220,664 B` ELF, `204` kernels / `110,176` slots) | `0.00%` | Baseline locked |
| **1** | **PR `#69` (`6f29453`, `TP=1` Zero-SASS `DFlash2`)** | `S2_tp1_df2` (+ `TP=2` zero-reg) | `50.91 tok/s` (`S1`; `S2` fail-closed) | **`220.59 tok/s`** mean (`221.20` peak, `tau=5.52`, `14,789 / 0 MiB`, `128/128` bit-exact vs `S1`); `TP=2`: `T2` `77.66` (`-0.06%`), `T3` `301.03` (`+0.01%`), `T4` `247.44` (`+0.02%`) | **`+333.3%` (`4.33×` single-card)** · `0.00%` `TP=2` Δ | Merged (`6f29453`) |
| **2** | **PR `#67` (`406b058`, `--serve-slots 2..4` Sampled `T > 0`)** | `T8b_serve_slots4_mixed` (+ `T8a` parity) | `194.58 tok/s` · `1,175.31 ms` mean TTFT (`2,210.61 ms` tail) | **`361.70 tok/s` agg** · **`405.00 ms` mean TTFT** (`405.47 ms` tail), `0 MiB` VRAM Δ (`13,599 / 13,597 MiB`); `T8a` greedy `422.55` (`+0.72%`, `4/4` bit-exact); Slot 0 `T=0` bit-exact (`5a7bdcf010353e89`); `S2` `220.49 tok/s` | **`+85.89%` (`1.86×`) agg** · **`-65.54%` mean TTFT** · **`-81.66%` tail TTFT** | Merged (`406b058`) |
| **3** | **PR `#68` (`58e3b9f`, Bit-Accurate `HMMA.884` + `DFMA`/`FFMA`/`HFMA2`)** | `E1_emu_hmma` (`F32.F32`/`F16.F16`/`F32.F16`), `DFMA`/`FFMA`/`HFMA2` | `3,381/6,400` `F32.F32`, `3,288/6,400` `F32.F16`, unfused FMA | **`0/6,400` `F32.F32`**, **`0/6,400` `F16.F16`**, **`0/6,400` `F32.F16`**, **`0/64`** layout, **`0/16`** `-0.0`, **`0/10`** 2-subnormal, **`0`** `DFMA`/`FFMA`/`HFMA2` (`.SAT`) mismatches on live V100 | **`-100%` error (`0 / 19,200` mismatches)** | Merged (`58e3b9f`) |
| **4** | **PR `#70` (`c0029ac`, `DFlash2` Host-DMA Overlap + Zero-D2H Mirror + CPU `t20` + Odd-`B` `ev_tau`)** | `T3`–`T6`, `T8a`/`T8b`, `S2` | `301.00` / `247.38` / `217.79` / `214.99` / `419.55` / `194.58` tok/s | Interleaved `ABBA` (`83b80b7` vs `406b058`): `T3` **`301.20`** (`+0.12%` vs `A_ctrl`), `T4` **`247.45`** (`+0.06%`), `T5` **`218.62`** (`+0.45%`, `avg_B 6.62->6.41`), `T6` **`215.39`** (`+0.25%`, `DF2 623->622`), `T8a` **`426.98`** (`+1.05%`, TTFT `398.81->390.12 ms`), `T8b` **`362.59`** (`+0.25%`, TTFT `403.12 ms`), `S2` **`220.36`** (`+0.05%`); `0 B` SASS/VRAM Δ, **`100%` BIT-EXACT (`7/7` suites)** | **`+1.77%` `T8a`**, **`+86.34%` `T8b`**, **`+0.38%` `T5`**, **`+0.19%` `T6`**, **`+0.07%` `T3`** | Merged (`c0029ac`) |
| **5** | **PR `#72` (`5eb213a`, `BN=16` 3-Way `V100-FP6` ATT `Q/K/V` Multi-Projection Kernel)** | `T7_bench_joint_spec4`, `T8a`/`T8b`, `T9` | `433.88` / `419.55` / `875.33` tok/s | Interleaved `ABBA` (`6c700ce` vs `c0029ac`, `0 MiB` VRAM Δ, CUDA `12.9.2` `nvdisasm` `0` err, `+1` kernel / `+432` slots → `205` / `110,608`): `T7` verify **`16.135 ms`** (`-2.36%`, `B1` `512/512 PASS` **`442.72 tok/s`** `+2.09%`; `B2` hit pre-existing `Q8_0_64` `slot=2 idx=12` non-determinism tracked separately), `T8a` **`428.31`** (`+0.66%`, `4/4` bit-exact), `T8b` `351.80` (`-0.02%` vs matched `A1`, `4/4` bit-exact), `T9 B=8` **`502.05`** (`+2.24%`), `T9 B=16` **`892.71`** (`17.925 ms`, `+2.00%`), `TETRIS` **`18.570 ms`** (`-2.34%`), `T2`/`T3`/`S2` bit-exact zero-reg | **`+2.04%` `T7`**, **`+2.09%` `T8a`**, **`+2.26%` `B=8`**, **`+1.99%` `B=16`**, **`-3.38%` `TETRIS`** | Merged (`5eb213a`) |
| **6** | **PR `#74` (`17febf9`, `--kv-k8v4` Stage-1 Multi-Slot Serving + Hybrid URC `kv_mode=3`)** | `T7`/`T8`/`T9` K8V4 (`-23.5%` KV) & URC `kv_mode=3` | Blocked (`14,145 MiB` Q8 @ `U=4, 16K`) | Live Dual-V100 **`9/9` PASS** (`1,147/1,120 MHz`, `0` new SASS): `T7` K8V4 `4K/16K/novc` **`496.17` / `493.91` / `520.24 tok/s`** (all `512/512 flush=4/4 PASS`); `T8` `16K` **`13,889/13,887` vs `14,145/14,143 MiB` (`-256 MiB/GPU`)** (greedy `398.54` [`-3.0%`], mixed `321.53` [`-11.3%`], Slot 0 exact); `T9` K8V4 `B=16` `724.54`, Sarathi `618.05`, `TETRIS` `20.62 ms` (`100%` bit-exact); URC `kv_mode=3` **`2,225/2,259` cached, TTFT `764.94 -> 144.73 ms` (`5.29×`)**, `cold==warm` bit-exact (`fb204d8f4245a417`), User B `0` bleed | **`-256 MiB/GPU` @ `U=4, 16K`** · **`5.29×` URC TTFT** | Merged (`17febf9`) |
| **7** | **PR `#71` (`b43b10e`, Volta `MUFU` Bit-Exact SFU ROMs + `FMUL` Rounding Modes)** | `E2_emu_mufu` (all 7 ops / 9 paths vs live V100) | `15.26%–99.82%` mismatches (`8,192`/op) | **`0 / 38,654,705,664`** exhaustive `2^32 × 9` GPU check (`0 / 4,294,967,296` each for `RCP`, `EX2`, `LG2`, `SIN_RAW`, `COS_RAW`, `SIN_PTX`, `COS_PTX`, `RSQ`, `SQRT`), **`0 / 921,600`** Python stratified (`102,400`/op), `65,536` 1-bit fault-injection caught; `0 B` ELF/SASS/VRAM Δ | **`-100%` error (`0 / 38.65B` mismatches)** | Merged (`b43b10e`) |
| **8** | **PR `#73` (`1ebfb73`, Optional C99 Offline `SM70` Emulator Accelerator + Parallel `emu-ci`)** | Offline `make emu-ci` & GitHub Actions CI | `38m18s` CI (`412.1 s` WSL serial) | Strictly offline `toolchain/_emu_sm70_fast.c` (`0` C in `engine/`, `0 B` ELF/`.rodata` Δ, UBSan `0` UB, `100%` bit-exact vs `VOLTASM_EMU_PURE_PY=1`): `k_gemm_f16_64x64_sm70` `216.20 -> 1.57 ms` (**`137.3×`**), live GitHub Actions `ubuntu-24.04` CI **`2m6s`** (`594` tests) | **`18.2×` faster CI** (up to **`137.3×`** kernel emu) | Merged (`1ebfb73`) |
| **9** | **PR `#75` (`ee3ed4e`, Zero-CUDA Pure-ASM `--check-hw` / `--bench-sdc` Thermal Soak & SDC Check)** | Standalone Dual-V100 & Single-Card HBM2/NVLink/`HMMA.884` | *Not built in* | `+3` tail-appended SM70 kernels (`208` / `111,088` slots, `0` err/warn/notes, CUDA `12.9.2` `nvdisasm` PASS, `0` model/CUDA required): Dual-V100 `--check-hw 65` (`12 GiB/GPU`) bit-52 FI self-test PASS, **`GPU0=17,376.0 GiB`, `GPU1=17,376.0 GiB`, `NVLink=1,448.0 GiB`, `HMMA=1,448 waves`, `errors=0`**; Single-Card GPU 0/1 `5 s` PASS (`errors=0`) | **New zero-CUDA hardware SDC verifier** | Merged (`ee3ed4e`) |
| **10** | **PR `#76` (`4f070fa`, `v0.2` Docs, Recipes, Benchmarks & Hygiene Audit)** | `docs/*`, `README.md`, `CHANGELOG.md`, `Makefile` | Stale `K11`/`K12` & counts | Closed `K11`/`K12`, synced `208` kernels / `111,088` slots / `609` disjoint tests, added `§5.10a`–`§5.10d`, `make hygiene` PASS (`205` files, `17` docs / `78` links), published `v0.2` | **100% docs/hygiene sync (`v0.2`)** | Merged (`4f070fa`) |
| **11** | **PR `#77` (`39dc8fe`, Batched Multi-Slot `--kv-k8v4` Full-Attention + Dynamic `active_sk` Trim)** | `T9_k8v4`, `T7_k8v4`, `T8a/T8b_k8v4` | Serial K8V4 (`4f070fa`): `T9 B=16` `723.90`, `Sarathi` `617.40`, `T7 4K` `494.14`, `T8a` `395.71`, `T8b` `323.19` | Interleaved `ABBA` (`1,147/1,120 MHz`, `48` batched QMDs/GPU vs `1,024`/`256`, `+2` tail kernels → `210` / `112,384` slots, `+0 MiB` VRAM Δ, CUDA `12.9.2` `nvdisasm` `0` err): `T9_k8v4 B=16` **`884.03 tok/s`** (`22.11 -> 18.10 ms`, **`+22.12%`**), `Sarathi` **`700.21`** (`+13.41%`), `TETRIS` **`18.81 ms`** (`+9.73%`), `B=8/4/2` `+11.79%/+5.46%/+2.15%`; `T7_k8v4 4K/16K` **`513.58`/`512.09`** (`+3.93%/+3.91%`, `512/512 PASS`); `T8a_k8v4` **`415.02`** (`+4.88%`, beats Q8 at `-256 MiB/GPU`), `T8b_k8v4` **`331.96`** (`+2.71%`); untouched `Q8`/`T2`/`T3`/`S2` bit-exact zero-reg | **`+22.12%` `T9_k8v4 B=16`**, **`+4.88%` `T8a_k8v4`**, **`+3.93%` `T7_k8v4`** (vs `v0.2`) | Merged (`39dc8fe`) |
| **12** | **PR `#78` (`0563d49`, `regs<=64` 4-CTA/SM FFN SwiGLU `BN=16` + Pipelined GDN Multi-Slot v2)** | `T9_q8`/`T9_k8v4`, `T7_q8`/`T7_k8v4`, `T8a/T8b` | `v0.2` (`4f070fa`): `T9_q8 B=16` `885.22`, `T7_q8` `437.18`, `T8a/T8b` `413.56`/`362.57` | Symmetric 8-leg palindrome ablation (both commits independently positive, `98.5%` additive, `+2` tail kernels → `212` / `113,536` slots, `+0 MiB` VRAM Δ, CUDA `12.9.2` `nvdisasm` `0` err): `T9_q8 B=16` **`919.22 tok/s`** (`-0.670 ms`, **`+3.84%`**; FFN `+2.89%`, GDN `+0.97%`), `B=8/4/2/1` `+4.31%/+5.05%/+4.94%/+4.29%`, `TETRIS` `+2.46%`; `T7_q8` **`450.67`** (`+3.09%`, `512/512 PASS`); `T8a/T8b_q8` **`419.48`/`373.06`** (`+1.43%/+2.89%`); stacked on PR `#77`: `T9_k8v4 B=16` **`917.79`**, `T7_k8v4` **`527.40`** | **`+3.84%` `T9_q8 B=16`**, **`+3.09%` `T7_q8`**, **`+26.8%` stacked `T9_k8v4`** (vs `v0.2`) | Merged (`0563d49`) |
| **13** | **PR `#79` (`0d6cf03`, 2-Pair Pipelined 16w `k_gemv_bn8_i8g64_16w_v2_sm70`; `gdn_b8_v2` pruned)** | `T2_b1_short`, `T3`–`T5` (`DF2`), `S1`/`S2` | `v0.2` (`4f070fa`): `T2` `76.19`, `T3` `296.25`, `S1` `50.90`, `S2` `219.10` | Symmetric 8-leg palindrome ablation (`16w_v2` kept, `gdn_b8_v2` `grid=(48,1)` pruned after regressing `T3 -0.31%` & `S2 -0.26%`, `+1` tail kernel → `213` / `113,952` slots, `+0 MiB` VRAM Δ, CUDA `12.9.2` `nvdisasm` `0` err): `T2` **`78.46 tok/s`** (`-0.380 ms/tok`, **`+2.98%`**), `T3` **`298.73`** (`ver -0.160 ms`, **`+0.84%`**), `T4` `+0.91%`, `T5` `+0.98%`, `S1`/`S2` zero-reg, `100%` bit-exact | **`+2.98%` `T2`**, **`+0.84%` `T3`** (vs `v0.2`) | Merged (`0d6cf03`) |
| **14** | **PR `#80` (`b00590e`, `v0.3` Wave-2 Docs, Benchmarks, `K13` & Inventory Sync)** | `docs/*`, `README.md`, `CHANGELOG.md` | Stale `v0.2` counts & benchmarks | Added `§5.10e` & `K13`, synced `213` kernels / `43` modules / `113,952` slots / `623` tests, `make hygiene` PASS, published `v0.3` | **100% docs/hygiene sync (`v0.3`)** | Merged (`b00590e`) |
| **15** | **PR `#81` (`fa9235a`, Pipelined/Fused `BN=32` `VFP6` Suite + Parallel 2-Stage Batched Top-20)** | `T9` `Sarathi B=24`, `T7` `U=4` draft, `T8b` mixed SSE (`Q8` & `K8V4`) | `v0.3` (`b00590e`): `Sarathi` `34.12 ms` (`703.4`), `T7` draft `2.40`/`2.54 ms`, `T8b` `371.8`/`337.2` | 8-leg palindrome ablation (both parts & all 3 `BN=32` kernels independently positive) + interleaved `ABBA` (`+4` tail kernels → `217` / `115,936` slots, `+0 MiB` VRAM Δ, CUDA `12.9.2` `nvdisasm` `0` err): `T9_q8 Sarathi` **`27.31 ms` (`878.99 tok/s`, `+24.97%`)**, `T9_k8v4 Sarathi` **`27.17 ms` (`883.25 tok/s`, `+25.55%`)**, `T8b_q8` **`427.13` (`+14.88%`)**, `T8b_k8v4` **`388.39` (`+15.17%`)**, `T7` draft `-10.44%`/`-11.83%` (`512/512 PASS`), untouched `T2`/`T3`/`S1`/`S2` bit-exact zero-reg | **`+25.0%`/`+25.6%` `Sarathi`**, **`+14.9%`/`+15.2%` `T8b`**, **`-10.4%`/`-11.8%` `T7` draft** (vs `v0.3`) | Merged (`fa9235a`) |
| **16** | **PR `#82` (`ee7018e`, Deep-Pipelined `I3G128 v2` GEMV Suite + Full-Width `grid-Y=2` `TP=1` Dispatch)** | `S1`, `S2`, `S2_coding` (`1× V100` `v3-s2b`), `TP2_v3_b1`/`df2` | `v0.3` (`b00590e`): `S1` `51.19`, `S2` `219.51` (`ver 22.44`), `S2_coding` `123.62`, `TP2_v3` `97.04`/`412.76` | 8-leg palindrome ablation (`-304` `S1`/verify QMDs `B8: 838->534`, `-22` draft QMDs) + `ABBA` + stacked sanity (`+11` tail kernels → `228` / `121,104` slots, `+0 MiB` VRAM Δ, CUDA `12.9.2` `nvdisasm` `0` err): `S1` **`55.82`** (`+9.06%`), `S2` **`241.25`** (`+9.90%`, `ver 19.95 ms`; `243.29`/peak `244.12` in abl.), `S2_coding` **`137.12`** (`+10.92%`), `TP2_v3_b1`/`df2` **`97.83`/`416.35`** (`+0.81%`/`+0.87%`), `0`-ULP `TP=1 == TP=2` (`2d6e7181ce6d6841`) | **`+9.06%` `S1`**, **`+9.90%` (`+10.34%` abl.) `S2`**, **`+10.92%` `S2_coding`** (vs `v0.3`) | Merged (`ee7018e`) |

#### 5.10c Key Workload Progression vs Historical `§2`–`§5.9` (`v0.5.0`–`v0.8.1`, Diamond v1)

*(Per-PR `ABBA` figures at `1,147 / 1,174 MHz` matching `v0.1` and `§2`–`§5.9`; see `§5.10d` below for the full clock-normalized `ee3ed4e` vs `v0.1` sweep at error-free `1,147 / 1,120 MHz`.)*

| Workload / Capability | Historical `§2`–`§5.9` (`v0.5.0`–`v0.8.1`) | `v0.1` (`11b6756`, Diamond v2) | Upgraded `main` (`ee3ed4e`) | Delta (`main` vs Historical) |
|---|---|---|---|---|
| **Continuous Batch `B=16`** (`--batch-max 16 --bench-batch`) | `543.19 tok/s` (`29.46 ms/step`, `§5.2`) | `875.33 tok/s` (`18.28 ms/step`) | **`892.71 tok/s`** (`17.925 ms/step`, `14,892 MiB`) | **`+64.35%` (`1.64×`)** · **`-39.15%` latency** |
| **Continuous Batch `B=8`** (`--bench-batch`) | `370.32 tok/s` (`21.60 ms/step`, `§5.2`) | `490.94 tok/s` | **`502.05 tok/s`** (`15.935 ms/step`) | **`+35.57%` (`1.36×`)** |
| **Sarathi (`C_prefill=16 + B_decode=8`)** | `543.11 tok/s` (`44.19 ms`, `§5.2`) | `704.60 tok/s` | **`706.87 tok/s`** (`BN32` untouched ctrl) | **`+30.15%` (`1.30×`)** |
| **`TETRIS` Uneven Verify (`K={4,3,2,1}`)** | `24.42 ms` (`§5.2`) | `19.22 ms` | **`18.570 ms`** | **`-23.96%` latency (`1.32×` faster)** |
| **Multi-Slot Speculative Serving (`--serve-slots 4`, Greedy)** | *Not supported* | `419.55 tok/s` live SSE | **`428.31 tok/s`** (`395.55 ms` mean TTFT; `426.98` / `390.12 ms` on PR `#70`) | **New capability (`5.51×` `B=1`)** |
| **Multi-Slot Speculative Serving (`--serve-slots 4`, Mixed `T=0 + T=0.7`)** | *Not supported* | `194.58 tok/s` (`1,175.31 ms` mean TTFT) | **`362.59 tok/s`** (**`403.12 ms` mean TTFT**) | **New capability** (`+86.34%` agg, `-65.70%` TTFT vs `v0.1`) |
| **TP=2 Mind-Git Rollback (`--nvlink-vault 8`)** | *Not supported* | `save=466 µs` (`349.7 GB/s`), `restore=474 µs` (`343.8 GB/s`) | **`466 / 474 µs`** (`16/16 EXACT`) | **New capability** |
| **Single-Card `1× V100-16GB` (`--single-card --dflash2`, `Diamond v3`)** | *Not supported* | `50.91 tok/s` (`B=1`; `--dflash2` fail-closed) | **`220.59 tok/s`** (`221.20` peak, `14,789 / 0 MiB`, `128/128` exact) | **New capability (`4.33×` over `v0.1` `S1`)** |
| **Multi-Slot `K8V4` KV & Hybrid URC `kv_mode=3`** (`--kv-k8v4`) | *Not supported* | Single-stream only (multi-slot/URC blocked) | **`-256 MiB/GPU` @ `U=4, 16K`** (`398.5` greedy) · **`5.29×` URC TTFT** (`cold==warm` exact) | **New capability** (`-23.53%` KV VRAM, PR `#74`) |
| **Zero-CUDA Hardware SDC Soak (`--check-hw 65`)** | *Not supported* | *Not supported* | **`34.8 TiB` HBM2 + `1.45 TiB` NVLink + `1,448` HMMA waves** (`0` err, bit-52 FI PASS) | **New capability** (PR `#75`) |
| **Bit-Accurate `SM70` Emulator (`HMMA.884` & `MUFU`)** | *Not benchmarked vs silicon* | `HMMA`: `52.83%` `F32.F32`, `51.38%` `F32.F16`; `MUFU`: `15.26%–99.82%` | **`0 / 19,200`** `HMMA` (PR `#68`) · **`0 / 38,654,705,664`** `MUFU` (PR `#71`) · **`2m6s` CI (`18.2×`)** (PR `#73`) | **`-100%` error** + **`18.2×` faster CI** |

#### 5.10d Final Cumulative Verification Sweep on Merged `main` (`ee3ed4e`, Error-Free `1,147 / 1,120 MHz`)

Following the thermal-soak clock correction on GPU 1 (`1,174 -> 1,120 MHz`, `0 / 61,968 GiB` HBM2
and `0 / 20,656` `HMMA.884` errors on each GPU; see `K4`), merged `main` (`ee3ed4e`, `2,257,408 B`
stripped static ELF, `208` kernels / `111,088` slots / `1,777,408 B` `.rodata`, independent CUDA
`12.9.2` `nvdisasm` `0` errors / `23` warnings / `721` notes / `0` CFG RAW/WAR errors) passed a
complete end-to-end idle-GPU sweep (`0% / 0 MiB / 0` compute apps preflight & postflight) paired
with a clock-normalized `v0.1` (`11b6756`, `2,220,664 B`) control at identical `1,147 / 1,120 MHz`:

**Clock-Normalized `ee3ed4e` vs `v0.1` (`11b6756`) at `1,147 / 1,120 MHz` (`0 MiB` VRAM Δ):**

| Suite | `v0.1` (`11b6756`) @ `1,147/1,120 MHz` | `main` (`ee3ed4e`) @ `1,147/1,120 MHz` | Clock-Normalized Delta | Parity / VRAM |
|---|---:|---:|---:|---|
| **`T2_b1_short`** (median / mean) | `76.22` / `76.16 tok/s` | **`76.22` / `76.19 tok/s`** | **`+0.04%` mean** (`0.00%` med) | `05331def611137af` bit-exact (`11,812 / 11,812 MiB`) |
| **`T3_df2_p0_1bit`** (median / mean) | `296.14` / `295.90 tok/s` | **`296.49` / `295.91 tok/s`** | **`+0.12%` med** (`+0.00%` mean) | `05331def611137af` bit-exact (`12,746 / 12,744 MiB`) |
| **`T7_bench_joint_spec4`** (`Q8 4K`) | `431.22 tok/s` (`verify=16.63 ms`) | **`438.33 tok/s`** (`verify=16.31 ms`) | **`+1.65%` tok/s** (`-1.92%` verify) | `512/512 flush=4/4 PASS` (`13,322 / 13,320 MiB`) |
| **`T9_b16_batch` `B=1` / `B=2` / `B=4`** | `68.22` / `132.32` / `258.86 tok/s` | **`69.88` / `135.74` / `265.62 tok/s`** | **`+2.43%` / `+2.58%` / `+2.61%`** | `16/16 BIT-EXACT` (`14,892 / 14,890 MiB`) |
| **`T9_b16_batch` `B=8` / `B=16`** (`BN16`) | `480.22` / `867.55 tok/s` (`18.44 ms`) | **`491.05` / `886.49 tok/s`** (`18.05 ms`) | **`+2.26%` / `+2.18%`** | `16/16 BIT-EXACT` (`14,892 / 14,890 MiB`) |
| **`T9_b16_batch` `TETRIS`** (`BN16`) / **`Sarathi`** (`BN32`) | `19.35 ms` / `713.17 tok/s` | **`18.57 ms`** / `709.92 tok/s` | **`-4.03%` `TETRIS`** / `-0.46%` ctrl | `4/4` + `8/8` + `1/1 BIT-EXACT`, `ReplaySSM 0.48 ms` |

**Complete `ee3ed4e` Suite Summary (`1,147 / 1,120 MHz`, `100%` PASS, `0` errors):**
- Core `TP=2` (`Q8_0_64`): `T1_pp512` **`3,541.16 tok/s`** (`144.585 ms` med, `next_tok=314`, `11,812 MiB`); `T4` **`242.84 tok/s`** med (`242.59` mean, `tau=3.85`, `67decbcfb74bebc4`); `T5` **`215.28 tok/s`** med (`214.69` mean, `tau=3.43`, `EV-tau avg_B=6.41`, `6c2f81409a427b0e`); `T6` `9.8K` **`212.27 tok/s`** med (`212.11` mean, `tau=3.50`, `EV-tau avg_B=7.29`, `6f02a52c455e3fff`); `T8` `4K` `U=4` greedy **`417.73 tok/s`** (`386.18 ms` TTFT) / mixed **`362.94 tok/s`** (`409.18 ms` TTFT, Slot 0 `5a7bdcf010353e89` bit-exact, `13,599 / 13,597 MiB`); `M1` Mind-Git **`save=465 µs` (`350.7 GB/s`), `restore=473 µs` (`344.7 GB/s`)**, `16/16 EXACT` (`12,436 MiB`).
- Single-Card `TP=1` (`Diamond v3`, GPU 0 `@ 1,147 MHz`): `S1` `B=1` **`50.88 tok/s`** (`12,994 / 0 MiB`) → `S2` `DFlash2` **`220.74 tok/s`** med (`220.06` mean, **`4.34×`** vs `S1`, `tau=5.52`, `2d6e7181ce6d6841` bit-exact, `14,789 / 0 MiB`).
- Multi-Slot `K8V4` + URC `kv_mode=3` (PR `#74`): `T7` `4K` **`494.70 tok/s`** (`13,258 / 13,256 MiB`, `-64 MiB/GPU`) / `16K` **`492.23 tok/s`** (`13,887 / 13,885 MiB`, `-256 MiB/GPU`, both `512/512 flush=4/4 PASS`); `T8` `16K` greedy **`400.22 tok/s`** (`236.37 ms` TTFT) / mixed **`321.70 tok/s`** (`13,889 / 13,887 MiB`, `-256 MiB/GPU`, Slot 0 exact); `T8c` URC `kv_mode=3` `2,225/2,259` cached (`765.03 -> 145.85 ms`, **`5.25×`** TTFT, `cold==warm` bit-exact `fb204d8f4245a417`, User B `0` bleed); `T9` `B=16` **`723.15 tok/s`**, Sarathi `609.80`, `TETRIS` `20.93 ms` (`100%` bit-exact, `13,780 MiB`).
- Standalone Zero-CUDA Hardware SDC (`--check-hw 15`, PR `#75`): `rc=0`, bit-52 FI (`off=1610611712`) & `HMMA.884` golden (`0x2d59a676acac99a8`) PASS on 2 GPUs, **`GPU0=4,176.0 GiB`, `GPU1=4,176.0 GiB`, `NVLink=348.0 GiB`, `HMMA=348 waves`, `errors=0`** (`12,312 / 12,312 MiB`).

#### 5.10e Final Cumulative Wave-2 Verification Sweep (`v0.2 4f070fa` → `main 0d6cf03`, Error-Free `1,147 / 1,120 MHz`)

Measured on idle Dual Tesla V100-SXM2-16GB (`1,147 / 1,120 MHz` HBM2, preflight `0% / 0 MiB / 0` compute apps `38/33 °C`, postflight `0% / 0 MiB / 0` compute apps `44/34 °C`), comparing `v0.2` (`4f070fa`, `208` kernels / `111,088` slots) against merged Wave-2 `main` (`0d6cf03` = PR `#77` + PR `#78` + PR `#79`, `2,302,752 B` stripped static ELF SHA-256 `e2276fbc0e3a0c343f11f8e9b190632bc2627365d260f8a63865b50d5cca8cfb`, `213` kernels / `43` modules / `113,952` slots / `1,823,232 B` `.rodata`, independent CUDA `12.9.2` `nvdisasm` `0` errors / `23` warnings / `721` notes / `0` CFG RAW/WAR errors):

| Suite (Mode) | `v0.2` (`4f070fa`) @ `1,147/1,120 MHz` | `main` (`0d6cf03`) @ `1,147/1,120 MHz` | Clock-Normalized Delta | Parity & VRAM Δ (`+0 MiB`) |
|---|---:|---:|---:|---|
| **`T9_k8v4` `B=16`** *(ABBA)* | `22.12 ms` (`723.23 tok/s`) | **`17.43 ms` (`918.15 tok/s`)** | **`-4.70 ms` (`+26.95%`)** | `16/16 BIT-EXACT`, `+0 MiB` (`13,780 / 13,780`) |
| **`T9_k8v4` `Sarathi B=24`** *(ABBA)* | `39.42 ms` (`609.00 tok/s`) | **`34.01 ms` (`705.69 tok/s`)** | **`-5.41 ms` (`+15.88%`)** | `8/8 + 1/1 BIT-EXACT`, `+0 MiB` |
| **`T9_k8v4` `TETRIS B=10`** *(ABBA)* | `20.83 ms` | **`18.09 ms`** | **`-2.74 ms` (`+15.15%`)** | `4/4 BIT-EXACT`, `+0 MiB` |
| **`T9_k8v4` `B=8` / `B=4` / `B=1`** *(ABBA)* | `18.09` / `15.91` / `14.43 ms` | **`15.54` / `14.45` / `13.76 ms`** | **`+16.45%` / `+10.14%` / `+4.93%`** | `16/16 BIT-EXACT`, `+0 MiB` |
| **`T9_q8` `B=16`** *(ABBA)* | `18.12 ms` (`883.13 tok/s`) | **`17.42 ms` (`918.47 tok/s`)** | **`-0.70 ms` (`+4.00%`)** | `16/16 BIT-EXACT`, `+0 MiB` (`14,036 / 14,036`) |
| **`T9_q8` `TETRIS B=10`** *(ABBA)* | `18.59 ms` | **`17.94 ms`** | **`-0.65 ms` (`+3.65%`)** | `4/4 BIT-EXACT`, `+0 MiB` |
| **`T9_q8` `B=8` / `B=4` / `B=1`** *(ABBA)* | `16.17` / `15.05` / `14.39 ms` | **`15.52` / `14.45` / `13.74 ms`** | **`+4.17%` / `+4.20%` / `+4.74%`** | `16/16 BIT-EXACT`, `+0 MiB` |
| **`T9_q8` `Sarathi B=24`** *(ABBA)* | `33.70 ms` (`712.15 tok/s`) | `33.79 ms` (`710.25 tok/s`) | `-0.27%` (noise; BN32 FFN untouched) | `8/8 + 1/1 BIT-EXACT`, `+0 MiB` |
| **`T7_k8v4` (`U=4` JointSpec `4K`)** *(ABBA)* | `494.65 tok/s` (`ver 17.275 ms`) | **`526.44 tok/s` (`ver 16.040 ms`)** | **`-1.235 ms` ver (`+6.43%` E2E)** | `512/512 flush=4/4 PASS`, `+0 MiB` (`13,258 / 13,256`) |
| **`T7_q8` (`U=4` JointSpec `4K`)** *(ABBA)* | `438.44 tok/s` (`ver 16.295 ms`) | **`451.04 tok/s` (`ver 15.785 ms`)** | **`-0.510 ms` ver (`+2.87%` E2E)** | `512/512 flush=4/4 PASS`, `+0 MiB` (`13,322 / 13,320`) |
| **`T8a_k8v4` / `T8b_k8v4`** *(SSE `16K`)* | `397.61` / `315.15 tok/s` | **`419.09` / `339.55 tok/s`** | **`+5.40%` / `+7.74%`** | `slot0_eq=True`, `+0 MiB` (`13,889 / 13,887`) |
| **`T8a_q8` / `T8b_q8`** *(SSE `16K`)* | `407.59` / `364.69 tok/s` | **`422.23` / `370.37 tok/s`** | **`+3.59%` / `+1.56%`** | `slot0_eq=True`, `+0 MiB` (`14,145 / 14,143`) |
| **`T2` (`B=1` Q8)** *(ABBA)* | `76.17 tok/s` (`76.18` / `76.16`) | **`78.52 tok/s` (`78.50` / `78.53`)** | **`+3.08%`** | `100% EXACT` (`05331def611137af`), `+0 MiB` (`11,812`) |
| **`T3` (`DF2 1bit`)** *(ABBA)* | `296.12 tok/s` (`ver 14.310 ms`) | **`299.90 tok/s` (`ver 14.140 ms`)** | **`-0.170 ms` ver (`+1.28%` E2E)** | `100% EXACT` (`05331def611137af`), `+0 MiB` (`12,746 / 12,744`) |
| **`T4_coding` (`p4 1bit`)** *(AB)* | `242.96 tok/s` (`ver 14.32 ms`) | **`245.66 tok/s` (`ver 14.15 ms`)** | **`+1.11%`** | `100% EXACT` (`67decbcfb74bebc4`), `+0 MiB` |
| **`T5_sampled` (`T=0.7`)** *(AB)* | `214.81 tok/s` (`ver 14.13 ms`) | **`218.21 tok/s` (`ver 13.90 ms`)** | **`+1.58%`** | `100% EXACT` (`6c2f81409a427b0e`), `+0 MiB` |
| **`T1_pp512`** *(AB)* | `145.039 ms` (`3,530.09 tok/s`) | `145.154 ms` (`3,527.30 tok/s`) | `-0.08%` (untouched) | `next_tok=314` EXACT, `+0 MiB` (`11,812`) |
| **`S1` / `S2` (`TP=1`, `Diamond v3`)** *(AB)* | `50.86` / `219.16 tok/s` | `51.07` / `218.55 tok/s` (`ver 22.52->22.49`) | `+0.41%` / `-0.28%` | `100% EXACT` (`2d6e7181ce6d6841`), `+0 MiB` (`12,994` / `14,789`) |

#### 5.10f Final Cumulative Wave-3 Verification Sweep (`v0.3 b00590e` → `main ee7018e`, Error-Free `1,147 / 1,120 MHz`)

Measured on idle Dual Tesla V100-SXM2-16GB (`1,147 / 1,120 MHz` HBM2, preflight `0% / 0 MiB / 0` compute apps `38/32 °C`, postflight `0% / 0 MiB / 0` compute apps `46/36 °C`), comparing `v0.3` (`b00590e`, `213` kernels / `113,952` slots) against merged Wave-3 `main` (`ee7018e` = PR `#81` + PR `#82`, `2,421,280 B` stripped static ELF SHA-256 `ed9d14b74d2d4fced975b5905039994ae799ce094d107bd5051986faf85a8cee`, `228` kernels / `47` modules / `121,104` slots / `1,937,664 B` `.rodata`, independent CUDA `12.9.2` `nvdisasm` `0` errors / `23` warnings / `721` notes / `0` CFG RAW/WAR errors):

| Suite (Mode) | `v0.3` (`b00590e`) @ `1,147/1,120 MHz` | `main` (`ee7018e`) @ `1,147/1,120 MHz` | Clock-Normalized Delta | Parity & VRAM Δ (`+0 MiB`) |
|---|---:|---:|---:|---|
| **`T9_q8` `Sarathi B=24`** *(ABBA)* | `34.02 ms` (`705.56 tok/s`) | **`26.95 ms` (`890.57 tok/s`)** | **`-7.07 ms` (`-20.77%`), `+26.22%`** | `8/8 + 1/1 BIT-EXACT`, `+0 MiB` (`14,036 / 14,036`) |
| **`T9_q8` `B=16` / `TETRIS B=10`** *(ABBA)* | `17.38 ms` (`920.10`) / `18.12 ms` | `17.43 ms` (`917.86`) / `17.95 ms` | `-0.24%` / `-0.94%` (zero-reg) | `16/16` & `4/4 BIT-EXACT`, `+0 MiB` |
| **`T9_k8v4` `Sarathi B=24`** *(clean ABBA)* | `34.20 ms` (`701.62 tok/s`) | **`27.47 ms` (`873.84 tok/s`)** | **`-6.73 ms` (`-19.69%`), `+24.55%`** | `8/8 + 1/1 BIT-EXACT`, `+0 MiB` (`13,780 / 13,780`) |
| **`T9_k8v4` `B=16`** *(clean ABBA)* | `17.42 ms` (`918.43 tok/s`) | `17.42 ms` (`918.29 tok/s`) | `-0.02%` (zero-reg) | `16/16 BIT-EXACT`, `+0 MiB` |
| **`T8b_q8` (`SSE U=4 16K` Mixed)** *(ABBA)* | `365.13 tok/s` (`TTFT 240.78 ms`) | **`422.23 tok/s` (`TTFT 237.80 ms`)** | **`+15.64%`** (`top20` `4,155 -> 121 µs`, `34.2×`) | `slot0_eq=True` (4/4), `+0 MiB` (`14,145 / 14,143`) |
| **`T8a_q8` (`SSE U=4 16K` Greedy)** *(ABBA)* | `417.16 tok/s` (`TTFT 237.91 ms`) | **`424.51 tok/s` (`TTFT 235.02 ms`)** | **`+1.76%`** | `4/4` bit-exact, `+0 MiB` |
| **`T8b_k8v4` (`SSE U=4 16K` Mixed)** *(ABBA)* | `336.57 tok/s` (`TTFT 233.93 ms`) | **`389.30 tok/s` (`TTFT 236.17 ms`)** | **`+15.67%`** (`top20` `4,157 -> 121 µs`, `34.4×`) | `slot0_eq=True` (4/4), `+0 MiB` (`13,889 / 13,887`) |
| **`T8a_k8v4` (`SSE U=4 16K` Greedy)** *(ABBA)* | `420.86 tok/s` (`TTFT 238.81 ms`) | **`425.50 tok/s` (`TTFT 235.74 ms`)** | **`+1.10%`** | `4/4` bit-exact, `+0 MiB` |
| **`T7_q8` (`U=4` JointSpec `4K`)** *(ABBA)* | `450.64 tok/s` (`draft 2.390 ms`) | **`455.45 tok/s` (`draft 2.165 ms`)** | **`+1.07%` E2E (`draft -9.41%`)** | `512/512 flush=4/4 PASS`, `+0 MiB` (`13,322 / 13,320`) |
| **`T7_k8v4` (`U=4` JointSpec `4K`)** *(ABBA)* | `526.77 tok/s` (`draft 2.515 ms`) | **`533.06 tok/s` (`draft 2.235 ms`)** | **`+1.19%` E2E (`draft -11.13%`)** | `512/512 flush=4/4 PASS`, `+0 MiB` (`13,258 / 13,256`) |
| **`S1` (`TP=1` `B=1`, `Diamond v3-s2b`)** *(ABBA)* | `51.03 tok/s` (`B8=838`) | **`55.75 tok/s` (`B8=534`, `-304` QMDs)** | **`+9.25%`** | `128/128 BIT-EXACT` (`2d6e7181ce6d6841`), `+0 MiB` (`12,994 / 0`) |
| **`S2` (`TP=1` `DF2 1bit`, `v3-s2b`)** *(ABBA)* | `219.86 tok/s` (`ver 22.385 ms`, `tau=5.52`) | **`242.88 tok/s` (`ver 20.040 ms`, `tau=5.52`)** | **`+10.47%` (`ver -10.48%`)** | `128/128 BIT-EXACT` (`2d6e7181ce6d6841`), `+0 MiB` (`15,435 / 0`) |
| **`S2_coding` (`TP=1` `DF2 1bit` Rust)** *(ABBA)* | `124.07 tok/s` (`ver 22.310 ms`, `tau=3.10`) | **`137.08 tok/s` (`ver 19.955 ms`, `tau=3.10`)** | **`+10.49%` (`ver -10.56%`)** | `128/128 BIT-EXACT` (`a606f8410334c964`), `+0 MiB` (`15,435 / 0`) |
| **`TP2_v3_b1` / `TP2_v3_df2`** *(ABBA)* | `97.01` / `410.41 tok/s` | **`97.91` / `412.96 tok/s`** | **`+0.92%` / `+0.62%`** | `0`-ULP `TP=1 == TP=2` (`2d6e7181ce6d6841`), `+0 MiB` (`7,530` / `8,464`) |
| **`T2` (`B=1`) / `T3` (`DF2 1bit`)** *(ABBA)* | `78.42` / `299.33 tok/s` | `78.46` / `299.23 tok/s` | `+0.04%` / `-0.04%` (untouched) | `100% EXACT` (`05331def611137af`), `+0 MiB` |
| **`T1_pp512` / `T4` / `T5`** *(AB)* | `144.901 ms` / `219.42` / `222.72` | `144.896 ms` / `218.48` / `223.94` | `+0.00%` / `-0.43%` / `+0.55%` | `100% EXACT` (`next_tok=314`), `+0 MiB` |

*Hardware GPU 0 `--prof` verification (`ee7018e` vs `b00590e`):* `Sarathi B=24` (`Q8`) GPU 0 time dropped `29,041.89 µs` (`791` QMDs) → **`23,119.20 µs` (`631` QMDs, `-5,922.69 µs` / `-20.4%`)**; sampled `B=16` Top-20 kernel dropped `4,154.59 µs` → **`121.34 µs` (`34.24×`)**; single-card `S1` dropped `19,215.65 µs` → **`17,415.49 µs` (`-1,800.16 µs`)** and `S2` verify dropped `22,107.58 µs` → **`19,522.69 µs` (`-2,584.89 µs`, `-304` QMDs)** — all at `+0 B` VRAM Δ.

---

## 6. Cross-Generation Proof — `A100-SXM4-40GB` (`SM80`) Real-Weight Cold-L2 Benchmarks

`V100-FP6 (E2M3)` Distance-8 bitplanes rely exclusively on FP16 Tensor Cores and integer bit-ops,
generalizing across pre-FP8 NVIDIA Tensor Core generations (**`SM70` Volta, `SM75` Turing, `SM80`
Ampere A100/A30, `SM86` Ampere RTX 3090/A40/A6000/A10/A5000**). Measured on live `A100-SXM4-40GB`
with real `Qwen/Qwen3.8-27B` BF16 weights (`0.0` bit-exact E2M3 unpack, `0` spills, `31.83–31.85 dB`
SQNR, `< 2.5e-4` unit-norm parity vs `F.linear(x, W_deq)`):

| Projection | Shape `[N, K]` | Count (64L) | `B=1` FP16 (ms) | `B=1` `V100-FP6` (ms) | `B=1` Speedup | `B=8` FP16 (ms) | `B=8` `V100-FP6` TC (ms) | `B=8` Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ffn_gate_up` | `[17408, 5120]` | 128 | 0.1649 | 0.0778 | **2.12×** | 0.1649 | 0.1014 | **1.63×** |
| `ffn_down` | `[5120, 17408]` | 64 | 0.1526 | 0.0809 | **1.89×** | 0.1587 | 0.0963 | **1.65×** |
| `att_q` | `[12288, 5120]` | 16 | 0.1239 | 0.0625 | **1.98×** | 0.1260 | 0.0789 | **1.60×** |
| `gdn_in_qkv` | `[10240, 5120]` | 48 | 0.1004 | 0.0543 | **1.85×** | 0.1116 | 0.0645 | **1.73×** |
| `gdn_in_z` | `[6144, 5120]` | 48 | 0.0707 | 0.0369 | **1.92×** | 0.0707 | 0.0481 | **1.47×** |
| `gdn_out` / `att_o` | `[5120, 6144]` | 64 | 0.0717 | 0.0369 | **1.94×** | 0.0717 | 0.0440 | **1.63×** |
| `att_k` / `att_v` | `[1024, 5120]` | 32 | 0.0195 | 0.0143 | **1.36×** | 0.0246 | 0.0225 | **1.09×** |
| `gdn_in_a` / `in_b` (FP16) | `[48, 5120]` | 96 | 0.0123 | 0.0123 | 1.00× | 0.0143 | 0.0143 | 1.00× |
| **Full 64-Layer Total** | — | — | **`47.45 ms`** | **`24.51 ms`** | **`1.94×`** | **`48.78 ms`** | **`30.72 ms`** | **`1.59×`** |

- **Memory Fit:** Published `MidhatN/Qwen3.8-27B-V100-FP6-Diamond` checkpoint is **`22.3 GiB`** vs
  **`51.7 GiB`** BF16 (**`2.32×`** smaller) — fitting a **single `A100-40GB`** (where BF16 OOMs),
  **single `V100-32GB`**, **single `RTX 3090 24GB`**, or **`2× V100-16GB`**.

---

## 7. Held-Out Quality Evaluation (`BF16` Teacher vs `V100-FP6-Diamond`)

Evaluated on Colab `A100-80GB` across **`4,096` strictly disjoint unseen 4-domain tokens** (`8 × 512`:
GSM8K math, Python code, WikiText-103, UltraChat SFT) using bit-exact SM70 non-FTZ unpacking
(`0.000e+00` unpack diff, `0` non-finite tokens):

| Metric | `BF16` Teacher | `V100-FP6-Diamond` | Delta / Result |
|---|---:|---:|---|
| **Held-Out Perplexity (PPL)** | `4.9444` | **`4.9542`** | **`+0.0098` (`+0.199%`)** |
| **Median / Mean KLD vs BF16** | `0.000000` | **`0.000686` / `0.011237`** | Top-20% high-entropy KLD = `0.004654` |
| **Top-1 Argmax Agreement / Top-5 Overlap** | `100.00%` | **`97.44%` / `96.56%`** | `entropy_ratio = 1.0013` |
| **Greedy Divergence-300 (`@32` Exact Match)** | `100%` | **`100% (2/2)`** | Coding **`186/300`**, Math **`165/300`** (mean `175.5/300`) |
| **Zero-Shot `Looped-Qwen3.8-27B v3.1` (`T=3`)** | Banach `0.9094` | **Banach `0.8892`** | Tighter fixed-point contraction (`0.8892 < 0.9094`) |

---

## 8. Reproduction Commands

```bash
# Build release binary (./voltasm) and hardware QMDv02_02 nanosecond profiler (build/voltasm-prof)
make clean && make all prof

# 1. Diamond prefill & pure B=1 decode (11,812 MiB/GPU)
./voltasm -m Qwen3.8-27B-V100-FP6-Diamond --bench-pp 512 --bench-warm 2 --bench-iters 6
./voltasm -m Qwen3.8-27B-V100-FP6-Diamond --raw -p "The capital of France is" -n 128

# 2. Diamond + Co-Quantized V100-FP6 DFlash2 + FR-Spec 64K (12,668 MiB/GPU)
./voltasm -m Qwen3.8-27B-V100-FP6-Diamond \
  --dflash2 Qwen3.8-27B-V100-FP6-Diamond/dflash2 --frspec 64k --raw -p "The capital of France is" -n 128

# 3. Native Zero-VRAM Vision + Lossless DFlash2 (0.00 MiB explicit ViT VRAM; +2 MiB/GPU UVM PTE over text baseline)
./voltasm -m Qwen3.8-27B-V100-FP6-Diamond \
  --dflash2 Qwen3.8-27B-V100-FP6-Diamond/dflash2 \
  --image ocr_code_576.ppm -p "Read every line of text and code in this image verbatim." -n 128

# 4. 256K Long-Context Needle Recall (15,767 MiB/GPU)
./voltasm -m Qwen3.8-27B-V100-FP6-Diamond \
  --max-seq 262144 --kv-q8 --rope-fp64 --embed-host \
  --dflash2 Qwen3.8-27B-V100-FP6-Diamond/dflash2 --frspec 32k --spec auto -p "..." -n 128

# 5. GGUF Zero-Regression & Hardware QMDv02_02 Per-Stage Profiling
./voltasm Qwen3.8-27B-UD-Q5_K_M.gguf --bench-pp 512 --bench-warm 2 --bench-iters 6
./voltasm Qwen3.8-27B-UD-Q5_K_M.gguf --decode-compact --dflash2 Qwen3.8-27B-DFlash2-Q8_0.gguf --raw -p "The capital of France is" -n 128
./build/voltasm-prof -m Qwen3.8-27B-V100-FP6-Diamond --raw -p "The capital of France is" -n 128

# 6. OpenAI HTTP/SSE Server + Hybrid DDR4 Prefix Cache, Continuous Batching & HGCA-Exact
./voltasm -m Qwen3.8-27B-V100-FP6-Diamond \
  --dflash2 Qwen3.8-27B-V100-FP6-Diamond/dflash2 \
  --serve 127.0.0.1:8088 --prefix-cache 8192
./voltasm -m Qwen3.8-27B-V100-FP6-Diamond \
  --dflash2 Qwen3.8-27B-V100-FP6-Diamond/dflash2 --batch-max 16 --bench-batch
./voltasm -m Qwen3.8-27B-V100-FP6-Diamond --hgca --hgca-threads 36 --bench-hgca
./voltasm -m Qwen3.8-27B-V100-FP6-Diamond --tp-asym auto -n 1 -p "Hi"

# 7. Project Diamond-Loop: 80-SM Cooperative Barrier Stress & Live T=2 + LoopCD + DFlash2
./voltasm -m Qwen3.8-27B-V100-FP6-Diamond --loop-adapter v3.1_ckpt_200_fp16.dloop --bench-loop
./voltasm -m Qwen3.8-27B-V100-FP6-Diamond --loop-adapter v3.1_ckpt_200_fp16.dloop \
  --loop-t 2 --loop-cd hidden --loop-omega 0.5 \
  --dflash2 Qwen3.8-27B-V100-FP6-Diamond/dflash2 -p "Solve step by step: ..." -n 256

# 8. Serving/Sampling/Microarch Self-Test, Preflight, SSE Gap Probe, FP16-Q & 512K FP4-NoPE
python3 tools/v100_ops_qa_gate.py preflight --expected-sm-clock 1530
./voltasm -m Qwen3.8-27B-V100-FP6-Diamond --bench-v100
./voltasm -m Qwen3.8-27B-V100-FP6-Diamond --kv-q8 --kv-fp16q --hgca --hgca-threads 36 --bench-hgca
./voltasm -m Qwen3.8-27B-V100-FP6-Diamond --max-seq 524288 --kv-fp4-nope --embed-host --rope-fp64 --raw -p "The capital of France is" -n 32
./voltasm -m Qwen3.8-27B-V100-FP6-Diamond --dflash2 Qwen3.8-27B-V100-FP6-Diamond/dflash2 --temp 0.7 --top-p 0.95 --top-k 20 --presence-penalty 0.5 --seed 42 --raw -p "The capital of France is" -n 64
python3 tools/v100_ops_qa_gate.py sse-gap-probe --url http://127.0.0.1:8088/v1/chat/completions --model qwen3.8-27b --max-tokens 64

# 9. Post-v0.1 Suites: TP=1 DFlash2, Concurrent Mixed --serve-slots 4, TP=2 Mind-Git Vault & K8V4 KV
./voltasm -m Qwen3.8-27B-V100-Diamond-v3 --single-card --gpu 0 --kv-q8 --embed-host \
  --dflash2 Qwen3.8-27B-V100-Diamond-v3/dflash2 --frspec 1bit --raw -p "The capital of France is" -n 128
./voltasm -m Qwen3.8-27B-V100-FP6-Diamond --dflash2 Qwen3.8-27B-V100-FP6-Diamond/dflash2 \
  --frspec 1bit --serve 127.0.0.1:8080 --serve-slots 4
./voltasm -m Qwen3.8-27B-V100-FP6-Diamond --nvlink-vault 8 --bench-nvlink-vault
./voltasm -m Qwen3.8-27B-V100-FP6-Diamond --kv-k8v4 --max-seq 262144 --rope-fp64 --attn-dlsa \
  --dflash2 Qwen3.8-27B-V100-FP6-Diamond/dflash2 --frspec 1bit -p "Summarize:" -n 128
```
