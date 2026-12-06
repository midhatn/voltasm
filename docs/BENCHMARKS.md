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
  - Added fail-closed launch guards rejecting `diamond-vfp6-v2` on normal inference (`--bench-v100` unpack test only) and rejecting `--loop-adapter --kv-fp4-nope` (see `K11` in [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md)).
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
```
