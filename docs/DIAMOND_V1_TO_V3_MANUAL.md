# The Diamond Quantization & Assembly Co-Design Manual (`v1 → v2 → v3`)

> **Audience:** Systems, quantization, and GPU kernel engineers targeting **pre-FP8 Tensor Core GPUs** — primarily **NVIDIA Volta (`SM70` / `GV100`, Tesla V100 16 GB & 32 GB)**, with principles directly portable to Turing (`SM75`) and Ampere (`SM80`/`SM86`).  
> **Reference Engine:** [`midhatn/voltasm`](https://github.com/midhatn/voltasm) (MIT — zero-`libc`, zero-`libcuda`, zero-`cuBLAS`, pure x86-64 NASM + native `SM70` SASS static ELF).  
> **Reference Checkpoints:** [`MidhatN/Qwen3.8-27B-V100-FP6-Diamond`](https://huggingface.co/MidhatN/Qwen3.8-27B-V100-FP6-Diamond) (`v2` on `main @ dac20b8`; `v1` pinned at `--revision f7586d0`), [`MidhatN/Qwen3.8-27B-V100-Diamond-v3`](https://huggingface.co/MidhatN/Qwen3.8-27B-V100-Diamond-v3) (`v3-s2b`).  
> **Reference Model Family:** `Qwen3.8-27B` (64 layers: 48 Gated DeltaNet `GDN` + 16 Full Attention `GQA`, `H=5120`, `I=17408`, `V=248,320`, `head_dim=256` with `64` RoPE + `192` NoPE).

---

## Executive Summary

Most low-bit LLM quantization pipelines treat the **quantizer** and the **inference engine** as separate worlds: a researcher invents a clever bit-packed format in Python, and a kernel author fights the GPU hardware afterward trying to unpack it with lookups, integer-to-float converters, and shared-memory staging buffers.

**Diamond (`v1 → v2 → v3`) does the opposite.** Every bitplane offset, scale shift, group size, tile alignment, and layer promotion rule is co-designed directly around the **hardware pipes, warp-lane distribution, and cache-line geometry of `GV100` `HMMA.884` Tensor Cores**. When you respect the silicon as a single contract from checkpoint packer to final SASS instruction:

- A `27B` model moves from **`42.22 tok/s`** (`llama.cpp` baseline on `2× V100-16GB`) to **`97.10 tok/s`** plain `B=1`, **`259.39 tok/s`** 9-domain `--serve` mean (`446.7 tok/s` code, `419.3–553.5 tok/s` math) with speculative decoding, and **`900.34 tok/s`** batched `B=16`.
- On a **single `1× V100-16GB`** (no NVLink required), **`Diamond v3-s2b` (`13.85 GB`)** runs standalone with **`32K` context** in **`13,955 MiB`** at **`49.4–52.0 tok/s`**, bit-exact (`0`-ULP) to dual-GPU `TP=2`.
- Every generation stays **strictly backward-compatible** inside one `~2.06 MiB` static binary via header metadata version tags and strictly tail-appended `.rodata` kernel modules.

```mermaid
flowchart LR
    BF16["Base BF16\n(~54 GB, 27B)"] --> V1["Diamond v1\nVFP6 E2M3 + I8G64 (0x6400)\n22.3 GiB · +0.199% PPL"]
    V1 --> V2["Diamond v2 (Flagship Quality)\nI8G64 Scale-Shift 2^7 (0x4800/-9.0h)\n+ D-LSA Router + V-Center\n22.31 GiB · 89/102 No-Think"]
    GSQ["3-Bit GSQ Backbone\n(INT3 g=128, Apache-2.0)"] --> V3["Diamond v3 (Compact / 1x16GB)\nZero-Training Hybrid Splice\nI3G128 + VFP6 + I8G64 + I4G64\n13.85 GB (s2b) / 11.55 GB (s0)"]
    V2 -. "Promote 128 sensitive\ntensors + lm_head + sidecars" .-> V3
    V1 & V2 & V3 --> ENG["Native SM70 SASS Engine (voltasm)\nUniversal [32x256] RD32 Tile\nZero-XU Unpack · 0 B W-SMEM · Unified cbuf0 ABI"]
```

### Hardware & Release Positioning

> [!IMPORTANT]
> **Naming note — `v3` is NOT a quality replacement for `v2`:** Despite the higher version number, **`Diamond v2` (`FP6-E2M3` + `INT8 g=64`, `22.31 GiB`, multimodal) is the recommended flagship** whenever you have **`2× V100-16GB` NVLink** or **`1× V100-32GB`** (`89/102` vs `85/102` no-think, `33/40` vs `31/40` raw / `32/40` adj. think, `DF2 τ = 4.54` vs `4.33`, plus native 333-tensor vision). **`Diamond v3` (`13.85 GB`, hybrid `INT3 g=128`, text-only) is specifically the compact edition for a single `1× V100-16GB`**, where `v1`/`v2` exceed `16 GiB` and cannot fit. Dual-`V100-16GB` users should default to `Diamond v2` unless explicitly trading accuracy for speed or `+8.36 GiB` extra KV headroom.

| Target Hardware | Recommended Checkpoint | Disk Size | Peak VRAM (short / `32K` Q8) | Plain `B=1` Decode | Speculative `--serve` | Role |
|---|---|---:|---:|---:|---:|---|
| **`1× V100-16GB`** | **`Diamond v3-s2b`** *(only tier that fits)* | `13.85 GB` | `12.7 GiB` (`--embed-host`) / `13.6 GiB` | **`51.1–52.0 tok/s`** | — *(solo `TP=1`)* | **Primary purpose of `v3`:** standalone `16 GB` |
| **`1× V100-32GB`** | **`Diamond v2` ★ (Recommended)** | `22.31 GiB` | `~23–25 GiB` | *via `--single-card`* | — | **Recommended** single `32 GB` flagship |
| **`2× V100-16GB NVLink`** | **`Diamond v2` ★ (Recommended)** | `22.31 GiB` | `11.5 GiB/GPU` (base) / `12.4 GiB/GPU` (`DF2`) | `77.7 tok/s` | **`222.3 tok/s`** 9-dom mean (`389` peak) | **Recommended** dual-V100 flagship (`89/102` + vision) |
| **`2× V100-16GB NVLink`** *(optional)* | `Diamond v3-s2b` *(trades accuracy for speed/KV)* | `13.85 GB` | `7.35 GiB/GPU` (base) / `8.27 GiB/GPU` (`DF2`) | `97.1 tok/s` | `259.4 tok/s` 9-dom mean (`447` peak) | Optional only if prioritizing `+8.36 GiB` KV / `tok/s` over quality |
| **`2× V100-16GB NVLink`** *(optional)* | `Diamond v3-s0` *(extreme compact)* | `11.55 GB` | `6.28 GiB/GPU` (`5.65 GiB/GPU` host-emb) | `97.0+ tok/s` | `553.5 tok/s` peak math | Compact ceiling profile (`0` promoted backbone layers) |

> [!NOTE]
> `Diamond v1` (`26 GB` with vision + drafter) and `Diamond v2` (`22.31 GiB`) exceed `16 GiB` on a single card and fail closed cleanly on `1× V100-16GB`. **`Diamond v3` is the first and only tier that runs standalone on `1× V100-16GB`.**

---

## Chapter 1 — The Five Golden Rules of Quantization–Assembly Harmony

Before looking at individual bit widths, internalize the five architectural invariants that govern every Diamond generation. Breaking any one of these is what turns a good paper quantization format into a slow or fragile GPU kernel.

### Rule 1: Measure the Real-Data Ceiling Before Writing a Single Kernel
Never author custom SASS/CUDA kernels or open a quantization run based on synthetic random tensors.
- Inspect real checkpoint weights and activations first: scale min/max, subnormal counts, outlier ratios, `max |partial_dot|`, and byte-level entropy.
- Compute the hard roofline: HBM2 read time (`bytes / peak_HBM2_BW`) **and** unpack instruction issue time (`unpack_insts_per_tile / warp_issue_rate`). At `≤ 3 bpw`, **ALU issue rate can eclipse HBM2 bandwidth** (see Chapter 3.3).
- Gate every format candidate on a **true unquantized `BF16` baseline** (perplexity, KL divergence, needle-in-a-haystack, and speculative acceptance `τ`) before writing fused kernels. Stop immediately on negative results.

### Rule 2: Zero `XU` / `SFU` Conversions and Zero `LDS` LUTs in Hot Unpack Loops
On Volta `SM70` (`GV100`), integer-to-float (`I2F`) and float-format conversions (`F2F`) execute on the **variable-latency `XU` pipe**, which has far lower throughput than `INT32`/`FP16x2` pipelines and forces explicit scoreboard write barriers (`wr`/`wait`). Shared-memory lookup tables (`LDS` LUTs, e.g. for non-uniform vector-quantized `IQ3_S` codebooks) suffer bank conflicts and compete with `X` activation traffic on the `MIO` queue.

**Best practice:** Every Diamond weight code unpacks strictly via:
1. Fast fixed-latency `INT32` bit manipulation (`SHF`, `LOP3`, `PRMT`) — constructing IEEE-754 `FP16x2` pairs **directly in registers**.
2. Optional `HADD2` magic-bias subtraction (for uniform offset-binary integers).
3. **Non-FTZ `HMUL2`** by the pre-broadcast `{scale, scale}` `FP16x2` register.

Zero `I2F`. Zero `F2F`. Zero `MUFU`. Zero shared-memory LUTs. Zero scoreboard waits during dequantization.

### Rule 3: One Universal `[32 × 256]` `RD32` Tile With Zero Weight Shared Memory
During decode (`B ≤ 8`), staging unpacked weights through shared memory wastes `STS`, `BAR.SYNC`, and `LDS` bandwidth. Within a 32-lane Volta warp, `HMMA.884` assigns the 32 output rows across lane `l ∈ 0..31` by the exact hardware bijection:

```text
w_row(l)      = (l & 12) * 2 + (l >> 4) * 4 + (l & 3)
w_row_slot(s) = (s & 19) + (s & 4) * 2 + ((s & 8) >> 1)   // self-inverse!
slot(l)       = ((l & 8) << 1) | ((l & 16) >> 1) | (l & 7) // self-inverse!
```

Invariant: `w_row_slot(slot(l)) == w_row(l)` for all `l ∈ 0..31`, and both `0..15` and `16..31` map onto themselves (crucial for split-lane `BM=16` fused SwiGLU!).

**Best practice:** Pre-permute rows into `w_row_slot(s)` **offline in the packer** (or once at load time), and partition every linear weight into `[M/32, K/256]` **superblocks (`RD32` tiles)**, where each tile contains `8` warp sub-tiles (`sub = warp_id ∈ 0..7`, `32` K-elements per warp):
- Every tile byte size is a clean multiple of **128 B** (DRAM sector / L1 cache line) or **256 B**:
  - `QT_I8G64_RD32` (`8.250 bpw`): **`8,448 B`** (`33 × 256 B`)
  - `QT_VFP6_RD32` (`6.250 bpw`): **`6,400 B`** (`25 × 256 B`)
  - `QT_I4G64_RD32` (`4.250 bpw`): **`4,352 B`** (`17 × 256 B`)
  - `QT_I3G128_RD32` (`3.125 bpw`): **`3,200 B`** (`25 × 128 B` — **exact half** of `V100-FP6`!)
- Every warp's `LDG.E` across `32` lanes hits **100% coalesced contiguous bytes** — `0` holes, `0` wasted sectors, `0 B` weight shared memory in decode!
- **Watch the `K` divisibility trap on new architectures:** Whenever `K` is not divisible by `256` (for example, an MoE expert projection with `K=640`), naive padding to `768` wastes **`+20%`** VRAM and HBM2 bandwidth. Always design a native `K=128` half-tile tail before finalizing a packer for non-multiple-of-256 dimensions.

### Rule 4: Canonicalize Head Order Offline (`TFLAG_HF_VPERM == 0`)
Hybrid linear-attention architectures like `GDN` (`48` V-heads × `128` dims) differ in head interleaving between Hugging Face and tensor-parallel sharded execution. Under `TP=2`, GPU 0 holds blocks `{0, 2, 4}` and GPU 1 holds `{1, 3, 5}` (`6 × 1,024` dims) via:

```python
GGUF_VHEAD_ORDER = tuple(k * 3 + g for g in range(3) for k in range(16))
```

Permuting rows (`attn_qkv` V-slice, `attn_gate`) and columns (`ssm_out`) **once during checkpoint packing** lets the fast multi-threaded loader stream tiles directly from NVMe into HBM2 with `0` runtime scatter overhead and keeps `TP=2` and `TP=1` head-half math 100% identical.

### Rule 5: Drop-In `cbuf0` ABIs & Strictly Tail-Appended Kernel Modules
Whenever you introduce a new quantization format:
1. Give the new kernel the **exact same constant-buffer parameter layout (`c0[0x160..]`)** as the existing `VFP6`/`I8G64` kernel it mirrors. Host graph emission becomes a clean 1-branch qtype dispatch instead of a forked graph builder.
2. **Append** the new `.asm` kernel module **strictly at the tail** of `kernels_all_q38.asm` without touching existing kernel files. Verify that the **SHA-256 of the entire preceding `.rodata` prefix is byte-identical**. This proves mathematically that adding `Diamond v3` could not introduce a register regression, stall bug, or offset shift in `Diamond v1` or `v2`.

---

## Chapter 2 — Evolution of the Formats: `Diamond v1 → v2 → v3`

### 2.1 Side-by-Side Codec Reference

| Codec (`qtype`) | Gen | Bits / wt | Group `g` | Tile `[32×256]` | Align | Unpack Formula (`q → FP16`) | Magic Constants | Scale Storage | Non-FTZ `HMUL2`? | `XU` Ops |
|---|---|---:|---:|---:|---:|---|---|---|---|---:|
| **`QT_VFP6_RD32`** (`120`) | v1 / v2 / v3* | `6.250` | `64` | `6,400 B` | `256 B` | Distance-8 bitplane splice × `S_eff` | `0x0f000f00`, `0x80808080` | `FP16(S × 2^14)` | **YES (exact `14` `e=0` subnormals)** | `0` |
| **`QT_I8G64_RD32`** (`121`, v1) | v1 | `8.250` | `64` | `8,448 B` | `256 B` | `((0x6400 \| q_u8) + (-1152.0h)) × S` | `0x6400`, `0xe480` | `FP16(S)` | Recommended | `0` |
| **`QT_I8G64_RD32`** (`121`, v2) | v2 / v3* | `8.250` | `64` | `8,448 B` | `256 B` | `((0x4800 \| q_u8) + (-9.0h)) × S_v2` | `0x4800`, `0xc880` (`-9.0h`) | `FP16(S × 2^7)` | Recommended | `0` |
| **`QT_I4G64_RD32`** (`125`) | v3 (`embed`) | `4.250` | `64` | `4,352 B` | `256 B` | `((0x6400 \| q_u4) + (-1032.0h)) × S` | `0x6400`, `0xe408` | `FP16(S)` | **YES** | `0` |
| **`QT_I3G128_RD32`** (`124`) | v3 backbone | `3.125` | `128` | `3,200 B` | `128 B` | `((0x6400 \| q_u3) + (-1028.0h)) × S` | `0x6400`, `0xe404` | `FP16(S)` | **YES (exact `973` real subnormals)** | `0` |

*\*In `Diamond v3`, promoted backbone tensors use `QT_VFP6_RD32` and `lm_head` uses `QT_I8G64_RD32` inheriting v1 or v2 scale semantics directly from the donor checkpoint header.*

---

### 2.2 Diamond v1 (`diamond-vfp6-v1`): The Distance-8 Zero-Gap `FP6-E2M3` Foundation

**Goal:** Near-lossless `27B` inference inside `2× V100-16GB` (`32 GiB` aggregate VRAM) with enough headroom for long KV cache and a resident speculative drafter, matching `cuBLAS` FP16 prefill.

**Why `FP6-E2M3` (`1s + 2e + 3m`, bias `1`) instead of `INT6` or `Q5_K`/`Q6_K`:**
- Gaussian-like neural weights have high density near zero and smooth tails — a 2-bit exponent + 3-bit mantissa beats uniform integers at equal bit width.
- Crucially, `E2M3` maps **directly into the IEEE-754 `FP16` (`1s + 5e + 10m`, bias `15`) bit layout** without any `I2F` or `HADD2`! Notice the exponent bias difference: `15 - 1 = 14`.
- **The Distance-8 `{s, m0}` bitplane insight:** In a 16-bit half-float, place:
  - sign `s` at **bit 15**
  - middle 4 bits `(e1, e0, m2, m1)` at **bits `[11:8]`** (`lo4` plane)
  - mantissa LSB `m0` at **bit 7**
  - Because `15 - 7 = 8` (exact byte distance!), packing `{s, m0}` into a separate `hi2` plane lets a **single `SHF` + single `LOP3` with mask `0x80808080`** splice BOTH `s` and `m0` for **two FP16 weights simultaneously** (`FP16x2`)!
- Then pre-multiply each `g=64` group scale offline by `2^14 = 16,384.0`: `S_eff = FP16(S * 16384.0)`.
- One **non-FTZ `HMUL2`** restores the exponent bias from `1` to `15` **and** multiplies by `S` in a single cycle-pipelined instruction — and because `HMUL2` does **not** flush subnormals to zero, **all 14 `e=0` subnormal `E2M3` codes and `±0.0` reconstruct with `0.000000e+00` error!**

```text
Unpack cost for 8 FP6-E2M3 weights (DIA_VFP6_E2M3_UNPACK_TO_R32):
  6.5× SHF  +  4× LOP3(AND, 0x0f000f00)  +  4× LOP3(AB|C, 0x80808080)  +  4× non-FTZ HMUL2
  = 18.5 instructions / 8 weights (2.31 insts/wt) · 0 HADD2 · 0 I2F · 0 F2F · 0 LUT!
```

**Mixed-precision assignment in `v1`:**
- `288` backbone projections → `QT_VFP6_RD32` (`6.250 bpw`).
- `66` sensitive projections (`48× gdn_out`, `16× att_o`, `token_embd`, `lm_head`) → `QT_I8G64_RD32` (`8.250 bpw`, `12` insts / `8` weights via `PRMT(0x6400)` + `HADD2(-1152.0h)` + `HMUL2(S)`).
- Result: **`+0.199%` PPL** vs BF16 (`4.9542` vs `4.9444`, `97.4%` top-1 agreement), `3,566 tok/s` `pp512` (`92.4%` cuBLAS FP16).

**What `v1` taught us (the bug we did not leave behind):**
In `v1`'s `INT8 g=64` unpack, `0x6400` represents `+1024.0h` (ULP = `1.0`), so `q_s8` lands in `[-128, +127]` and `S = max(|w|) / 127`. For quiet weight groups where `max(|w|) < 0.0077`, `S` drops below `FP16_MIN_NORMAL = 2^-14` (`6.1035e-5`), losing mantissa bits inside FP16's subnormal range!

---

### 2.3 Diamond v2 (`diamond-vfp6-v2`): Free Dynamic Range (`0x4800 / -9.0h`) & Sidecars

**Goal:** Improve real-world intelligence and long-context capability at **identical VRAM (`22.31 GiB`) and zero runtime speed penalty**.

#### Breakthrough A — The `scale_shift = 128` (`0x4800 / -9.0h`) Magic-Bias Shift
Instead of biasing `q_u8 = q_s8 + 128` into `[1024, 2047]` (`step = 1.0`):
- Bias into **`0x4800` (`+8.0h`)**, whose IEEE-754 FP16 mantissa ULP is **`2^-7 = 1/128`**, spanning `[8.0, 15.9921875]`.
- Subtract **`-9.0h`** (`-(8.0 + 1.0)`) via `HADD2` → exact `q_s8 / 128.0 ∈ [-1.0, +127/128]`.
- Store **`S_v2 = FP16(S × 128.0)`** (`≈ max(|w|) × 128 / 127`, safely inside normal FP16 `~128×` deeper!).

```text
v1: ((0x6400 | q_u8) - 1152.0h) * FP16(S)         // underflows normal FP16 when S < 6.10e-5
v2: ((0x4800 | q_u8) -    9.0h) * FP16(S * 128.0) // preserves full 10-bit FP16 128x deeper!
```

- **Cost in VRAM:** `0 B`.
- **Cost in runtime instructions:** **`0` extra instructions** in the inner loop (only two constant registers change, switched by a single `cbuf0` flag `DIA_I8G64_V2_C0 = 0x2e8`!).
- **Cost in `.rodata`:** **`+16` aligned slots (`+256 B`)** across all 9 `i8g64` kernels.
- **Backward compatibility rule:** Always tag safetensors `__metadata__` explicitly:
  ```json
  {
    "format_version": "diamond-vfp6-v2",
    "i8g64_scale_shift": "128.0",
    "i8g64_v2_offset_binary": "1"
  }
  ```
  The loader checks this **per directory**, so a `v2` main model safely pairs with an existing `v1` `dflash2/` speculative drafter in the same process with zero re-quantization of the drafter!

#### Breakthrough B — Compact Intelligence Sidecars
Rather than bloating base weights, `v2` proved the pattern of **tiny, opt-in sidecar `.safetensors` files** copied forward verbatim into `v3`:
1. **`kv_v_center.safetensors` (`32 KiB/GPU`):** Per-layer, per-head `V` mean vectors (`16 × 4 × 256` F32). Subtracting the channel DC bias before quantizing `V` to 4-bit FP4-E2M1 cuts quantization error dramatically at `0.0%` prefill overhead.
2. **`dlsa_router.safetensors` (`10.55 MiB`):** Distilled latent sparse-attention router exploiting `Qwen3.8-27B`'s `192/256` (`75%`) NoPE dims. Keeps `1,024` local + `4,096` far tokens past the `20K` crossover: cuts KV read bandwidth by **`96%` @ `128K`** (`+30.0%` `B=1`, `+21.4%` `DF2`, `188/188` exact needles, `ΔPPL +0.018% / +0.130% / +0.348%` at `32K/64K/128K`).

**Result (`v2` vs `v1`):** Holdout PPL `4.7414 → 4.7339` (`−40%` quant gap vs BF16), `Div-300 @32` `40% → 70%`, live paired 142-task showdown **`89/102` (`+2W/-0L` vs `v1` `87/102`)** no-think, `33/40` think-ON, and `DFlash2` acceptance **`τ = 4.28 → 4.54 (+6.0%)`**.

---

### 2.4 Diamond v3 (`diamond-vfp6-v3`): Zero-Training Hybrid 3-Bit Splicing

**Goal:** Shrink `27B` from `22.31 GiB` to **`< 14 GB`** so it fits **standalone on `1× V100-16GB`** (with `32K` KV cache!) *and* lifts `2× V100` throughput near `100 tok/s` plain `B=1` — **without** burning `600–880` GPU-hours re-running quantization-aware optimization from scratch.

#### Best Practice 1: Splice an Existing High-Quality 3-Bit Backbone With Donor FP6/INT8 Layers
Full-model global sensitivity / QAT optimization (`GSQ` from scratch) is wildly expensive (`620–880` GPU-hours). Instead, `Diamond v3` starts from an **Apache-2.0 3-bit GSQ backbone** (`ISTA-DASLab/Qwen3.8-27B-3Bit-GSQ`, `compressed-tensors` `pack-quantized`, uniform symmetric `INT3 g=128`, LSB bitstream `3 B → 8 × 3-bit`, offset-binary `q - 4 ∈ [-4..+3]`) and **selectively replaces the most sensitive projections with pre-packed `V100-FP6` (`E2M3 g=64`) and `I8G64` tensors directly from the `Diamond v2` donor checkpoint** using `tools/pack_diamond_v3_gsq.py` (**zero GPU training required!**).

#### Best Practice 2: Promote Layers in Monotonic Sensitivity Order (`s0 ⊂ s1a ⊂ s1 ⊂ s2a ⊂ s2b`)
Not all linear layers suffer equally at 3 bits. Across `Qwen3.8-27B`'s `400` canonical backbone linear projections (plus `token_embd` and `lm_head`), sensitivity follows a strict hierarchy:

1. **`lm_head` (ALWAYS `I8G64`):** Final logits drive token calibration, multilingual accuracy, and speculative draft agreement — never crush `lm_head` to 3 bits.
2. **KV projections (`attn_k`, `attn_v`):** Tiny parameter count, huge impact because errors persist across *every* future token in the KV cache.
3. **Residual-stream writers (`attn_output`, `ssm_out`):** Inject errors directly into the residual highway shared by all downstream layers (especially late layers `L48..63`).
4. **Late-layer `ffn_down` (`L48..63`):** Large dynamic-range spikes right before `lm_head`.
5. **Attention queries (`attn_q`):** Sharpens long-context retrieval scores (`s2b` sweet spot).
6. **`token_embd` → `QT_I4G64_RD32` (`4.250 bpw`):** Cuts embedding from **`1,311.1 MB` (`I8G64`) → `675.4 MB` (`−635.7 MB`!)** with negligible quality loss — and can additionally live in pinned host RAM via `--embed-host` (`0 B` VRAM!).

| Profile | Promoted Backbone Tensors | Promoted Params | Promoted from Donor (`V100-FP6` / `I8G64`*) + `I8G64` `lm_head` | Approx. Disk Size | Best Use |
|---|---:|---:|---|---:|---|
| **`s0`** | `0 / 400` | `0.00 M` | None (all `400` backbone projections `INT3 g=128`) | **`11.55 GB`** | Maximum speed / minimum VRAM ceiling |
| **`s1a`** | `48 / 400` | `671.09 M` | `16× attn_k`, `16× attn_v` (`VFP6`), `L48..63` `attn_output` (4) + `ssm_out` (12) (`I8G64`) | `~11.8 GB` | Ultra-tight VRAM |
| **`s1`** | `96 / 400` | `2,181.04 M` | All `16× attn_k/v` (`VFP6`) + all `16× attn_output` & `48× ssm_out` (`I8G64`) | `~12.4 GB` | Balanced compact |
| **`s2a`** | `112 / 400` | `3,607.10 M` | `s1` + `L48..63` `16× ffn_down` (`VFP6`) | `~13.1 GB` | Strong reasoning |
| **`s2b` ★** | **`128 / 400`** | **`4,613.73 M`** | **`s2a` + all `16× attn_q` (`VFP6`) → `272` `INT3` + `64` `VFP6` + `64` `I8G64`** | **`13.85 GB`** | **Default production sweet spot** (fits `1× V100-16GB` + `32K` ctx!) |

*\*Each promoted slot preserves its native donor precision (`I8G64` for residual writers `ssm_out` / `attn_output`, `V100-FP6 E2M3` for `attn_q/k/v` and late `ffn_down`). Note on fused `QKVZ`:* When splicing from a `v1/v2` donor where `linear_attn.in_proj_qkvz` is fused, replace it cleanly with separate canonical `attn_qkv` (`10240×5120`) + `attn_gate` (`6144×5120`) INT3 slots, applying GDN V-head permutation during pack.

#### Best Practice 3: Exact `QT_I3G128_RD32` (`3,200 B`) Bitplane Layout
Never store naive 3-byte LSB bitstreams (`3 B → 8 weights`) in GPU memory! Cross-byte straddling wrecks warp unpacking and breaks `FP16x2` lane symmetry. Instead, split each 3-bit offset-binary code `q ∈ 0..7` into a **`2-bit` plane (`lo2 = q & 3`)** and a **`1-bit` MSB plane (`hi1 = (q >> 2) & 1`)**, pre-interleaved into **even (`low 16b`) / odd (`high 16b`)** halves inside every 32-bit word:

```text
QT_I3G128_RD32 (qtype = 124) — 3,200 B per [32 rows × 256 K] = 3.125 bpw (25 × 128 B sectors):
┌──────────────────────────────────────────────────────────────────────────────────────┐
│ 8 warp sub-tiles (sub = warp_id in 0..7, 384 B each = 3 × 128 B sectors, 0..3071):  │
│   [sub*384 +   0 .. +255]  lo2[32 slots][8 B]   (2 × u32, LDG.E.64 = 256 B/warp)    │
│     • lo2_lo (w0..w15), lo2_hi (w16..w31):                                          │
│       bits [15: 0] = 8 even 2-bit codes (q & 3) at [2*k+1 : 2*k]                    │
│       bits [31:16] = 8 odd  2-bit codes (q & 3) at [16+2*k+1 : 16+2*k]              │
│   [sub*384 + 256 .. +383]  hi1[32 slots][4 B]   (1 × u32, LDG.E    = 128 B/warp)    │
│     • bits [15: 0] = 16 even MSB bits ((q >> 2) & 1) at bit p (0..15)               │
│     • bits [31:16] = 16 odd  MSB bits ((q >> 2) & 1) at bit 16+p (0..15)            │
├──────────────────────────────────────────────────────────────────────────────────────┤
│ Scales (128 B = 1 × 128 B sector, bytes 3072..3199):                                │
│   [3072 .. 3135]  group 0 (K =   0..127): 32 × IEEE-754 FP16 (u16)                  │
│   [3136 .. 3199]  group 1 (K = 128..255): 32 × IEEE-754 FP16 (u16)                  │
│   Index: grp = sub >> 2                                                             │
└──────────────────────────────────────────────────────────────────────────────────────┘
```

And the exact `QT_I4G64_RD32` layout for `token_embd` (`4,352 B` = `17 × 256 B`):
- `8` sub-tiles × `512 B` (`4 × u32` per slot; `low 16b` = 4 even nibbles, `high 16b` = 4 odd nibbles).
- `256 B` scales (`4` groups × `32` slots × `2 B` FP16, `g=64`).
- Unpack: `((0x6400 | q) + (-1032.0h = 0xE408)) * sc` (`q - 8 ∈ [-8..+7]`).

**Why even/odd half-word packing matters:** A single `SHF.R.U32` + `LOP3(AB | C, 0x00030003, 0x64006400)` immediately positions `w_{2k}` in `bits[15:0]` and `w_{2k+1}` in `bits[31:16]` — an **exact `FP16x2` register pair** ready for `HADD2(-1028.0h)` → `HMUL2(S_h2)` → `HMMA.884` with zero extra shuffles!

#### Best Practice 4: Audit Every Scale & Never Enable `FTZ` on `HMUL2`!
When converting `BF16` or `FP32` GSQ group scales to `IEEE-754 FP16`, **973 real weight groups** in `Qwen3.8-27B-3Bit-GSQ` fall below `FP16_MIN_NORMAL = 2^-14` (`6.1035e-5`) into the IEEE-754 FP16 subnormal range (`2^-24 .. 2^-14`).
- **In the packer:** Always track and report `ScaleAuditStats` (`total_scales`, `nonzero_min`, `nonzero_max`, `below_fp16_min_normal`, `zero_count`) and **fail closed** on any `NaN`, `Inf`, or `|s| >= 65520.0` (RN-even overflow threshold to `Inf`).
- **In the GPU kernel:** Always encode **non-FTZ `HMUL2`** (never `.FTZ`). Flushing subnormals silently zeroes out real trained groups!
- **In `v3` metadata:** Inherit `i8g64_scale_shift` and `i8g64_v2_offset_binary` verbatim from the donor checkpoint (`"128.0"` / `"1"` for a `v2` donor; `"1.0"` / `"0"` for `v1`), while setting `"format_version": "diamond-vfp6-v3"`.

---

## Chapter 3 — The 3-Stage Assembly Kernel Playbook (How to Bring `v3` to Peak Speed)

Never try to write every fused kernel on Day 1. Following a disciplined **staged rollout** gave us **100% first-try CI green** across all three `Diamond v3` PRs with `0` debugging spirals:

### Stage 1 — Correctness First (Unfused DQ Fallback + Basic GEMVs)
Start with the smallest kernel set needed to execute real models end-to-end:
- `k_dq_i3g128_f16_sm70` (Stage-1 fallback dequant `[M, K]` FP16 feeding existing `HMMA.884` prefill GEMMs)
- `k_gemv_bn8_hmma_i3g128_sm70`, `k_gemv_bn16_hmma_i3g128_sm70`, `k_gemv_bn32_hmma_i3g128_sm70`
- `k_embed_i4g64_batch_q38`

Run your **full 142-task intelligence suite** here *before* spending effort on fusion! If the quantization fails quality gates, you wasted minimal kernel work. Once intelligence passed (`8/8` gates: `85/102` no-think, `31/40` raw / `32/40` adj. think, `2/2` needles, `DF2 τ = 4.33`), profiling immediately exposed the two remaining bottlenecks:
- **Prefill:** `272` runtime `I3G128 → FP16` DQ QMDs (`1,031` total QMDs/GPU) wasting **`25.6–26.3 ms`** and **`33.9 GiB`/step** of HBM2 traffic!
- **Decode:** `176` extra unfused QMDs (`64× ffn_up + 64× ffn_swiglu + 48× gdn_gate`; `B≤8: 660` QMDs vs `484` on `v2`).

### Stage 2 — Direct-Unpack Fused Prefill (`HMMA.884.F16.F16` + Dual-SwiGLU)
Add two tail-appended `256(N) × 128(M)` 8-warp Stream-K kernels (`regs=192`, `smem=0xC400`):
- `k_gemm_i3g128_rd32_h884_sm70` (drop-in ABI to `k_gemm_vfp6_rd32_h884_sm70`: 1/2/3-way CTA fusion, `SP-TP` L2 lockstep, warp-gated half-N helper for `B ≤ 128`)
- `k_gemm_i3g128_rd32_swiglu_h884_sm70` (fused `64 gate + 64 up` + exact FP32 `SiLU(gate) * up → FP16`)

**Key SASS tricks that hid 100% of unpack latency:**
- **Branchless half selection on `hi1`:** Each thread reads `10 B` per `K=32` tile (`4 B lo2`, `4 B hi1`, `2 B sc`). Preload `R148 = 0x7270` (`half=0`: `w0..w15`) or `0x7371` (`half=1`: `w16..w31`), then `PRMT R82, R82, R148, RZ` extracts `{0, odd_hi8, 0, even_hi8}` in **1 cycle** with zero branches.
- **Interleave all `48` unpack instructions inside `HMMA.884.F16.F16` `STEP0` `AUX` slots:** Zero extra mainloop cycles; `MaxR = R183 ≤ 190` under `regs=192`.
- **Walking-pointer arithmetic (`k_idx → k_idx + 1`):**
  - `lo2_ptr` & `hi1_ptr`: `+384 B` (`sub < 7`), `+512 B` (`sub == 7`) → `7×384 + 512 = 3,200 B`.
  - `sc_ptr` (`g=128`): `+0 B` (`sub ∈ {0,1,2,4,5,6}`), `+64 B` (`sub == 3`), `+3,136 B` (`sub == 7`).

**Measured live `2× V100-16GB` Prefill Win (`16/16` bit-exact, `dq 26 ms → 0.00 ms`, `1,031 → 759` QMDs/GPU):**

| Width | Stage-1 Unfused `v3-s2b` | Stage-2 Fused `v3-s2b` | Speedup | Reference `v2` (`VFP6`) |
|---|---:|---:|---:|---:|
| `pp16` | `86.13 ms` | **`41.75 ms`** | **`2.063×`** | slower than fused `v3` |
| `pp32` | `88.32 ms` | **`44.23 ms`** | **`1.997×`** | `44.91 ms` |
| `pp64` | `90.38 ms` | **`45.93 ms`** | **`1.968×`** | slower than fused `v3` |
| `pp128` | `96.13 ms` | **`49.96 ms`** | **`1.924×`** | slower than fused `v3` |
| `pp256` | `115.12 ms` | **`78.83 ms`** | **`1.460×`** | slower than fused `v3` |
| `pp512` | `170.03 ms` | **`143.61 ms`** | **`1.184×`** | `144.30 ms` |
| `pt=6,488` | `2,429.7 ms` | **`2,066.6 ms`** | **`−363.1 ms`** | — |

Fused `v3-s2b` eliminated `33.9 GiB`/step of scratch writes/reads **and** beat `Diamond v2` at **all 6 prefill widths**.

### Stage 3 — Fused Decode GEMVs & The GV100 ALU Saturation Lesson
Add three tail-appended `B ≤ 8` decode & speculative verify kernels (`MaxR = R59`, `regs=64`, `+0 B` VRAM, true 1-SB-ahead `X + W` double-buffering):
1. **`k_gemv_bn8_ffn_swiglu_i3g128_sm70` (`4 CTAs/SM`):** Zero-hole Split-Lane `BM=16` (`544` CTAs = **`97.1%` wave efficiency** on 80 SMs!), `100%` sector-coalesced (`128 B lo2`, `64 B hi1`, `32 B scale` per weight half), exact FP32 `SiLU(gate) * up → FP16`.
2. **`k_gemv_bn8_i3g128_bm32_multi_sm70` (`4 CTAs/SM`):** 1/2/3-way CTA-fused `BM=32` decode GEMV (`GDN QKV+gate` and `Full-Attn Q+K+V`).
3. **`k_gemv_bn8_i3g128_16w_sm70` (`2 CTAs/SM`, `blk=512`, `K_STEP=512`):** Doubles active warps per SM (`16 → 32`) on low-CTA-count `160`-CTA `M=5120` `ffn_down` projections (guarded by `M == 5120` and `K % 512 == 0`).

**Measured live `2× V100-16GB` Decode Win (`B≤8: 660 → 484` QMDs, `DF2: 798 → 622` QMDs):**
- Plain `B=1` `tg128`: **`89.75 → 97.10 tok/s (+8.19%, +25.0% vs v2!)`**, `64L = 10,534 → 9,748 µs` (`gdn_qkv+gate`: `827+758=1,585 → 1,353 µs`; `ffn_gate+up+swiglu`: `1,736+1,732+153=3,621 → 2,955 µs`).
- `K8V4` `B=1`: **`89.37 → 96.71 tok/s (+8.21%)`**.
- `6.5K` `Q8` `B=1`: **`85.91 → 93.12 tok/s (+8.39%)`**.
- 6-domain `DFlash2` (`--frspec 1bit`, `kg=512/GPU`): **`281.30 → 298.71 tok/s (+6.19%`, `en_math 451.09`, verify `12.61 → 11.73 ms`, `64L = 9,813 µs` — under `10 ms`!)**.

> [!IMPORTANT]
> **Critical Microarchitectural Lesson — The `≤ 3 bpw` ALU Issue Ceiling on Volta:**  
> Fused FFN `gate+up+SwiGLU` dropped from `3,621 µs` to **`2,955 µs`** (`754 GB/s` effective = **`3.02 TB/s` equivalent FP16**), rather than hitting the `1,919 µs` raw HBM2 bandwidth floor. **Why?** `DV3_I3G128_UNPACK_TO_R32` requires **`~94` instructions per superblock** (`~2.94` insts/weight across `SHF`, `LOP3`, `HADD2`, `HMUL2`), which hits GV100's dual-pipe issue saturation at `3.125 bpw`!  
> - **Rule of thumb for future formats:** Going from `3.125 bpw` to `2.25 bpw` (`Q2_0`) saves HBM2 bytes *and* **simplifies unpacking** (dropping `hi1` entirely cuts unpack instructions nearly in half!). By contrast, complex irregular 2.5-bit or 3.5-bit formats often run **slower** than 3-bit or 4-bit on Volta because unpack instructions saturate before DRAM saturates.  
> - **Also watch `K_STEP` associativity:** `k_gemv_bn8_i3g128_16w_sm70` was neutral on `B=1` (`1,597 → 1,601 µs`) and won **`−107 µs`** on `B=8` verify (`1,708 → 1,601 µs`). Because even/odd superblocks accumulate in parallel warps before FP32 reduction, a near-tie greedy logit can diverge occasionally (`13/14` prompts SHA-exact; `1` Arabic prompt shifted `32 → 33` steps). Always document non-associative reduction changes explicitly.

### Stage 4 — Making `Diamond v3` Fit Cleanly on `1× V100-16GB` (`TP=1`)
Rewriting 15 complex `GDN` / `FlashAttention` kernels for full head counts (`n_vh=48`, `n_qh=24`, `n_kvh=4`) is unnecessary and error-prone. Instead:
1. **Execute logical head-halves `hg=0` then `hg=1` sequentially on physical GPU `N`**, reusing all **201 existing half-head `SM70` kernels unchanged**.
2. Append just **3 tiny local `res_rmsnorm` kernels** (`656` slots = `10.25 KiB` `.rodata`, zero NVLink `.STRONG`/`.EF`/`ERRBAR`) — guaranteeing **`0`-ULP bit-exact parity vs dual-GPU `TP=2`**!
3. Reclaim every dead scratch buffer when `TP=1` + fused weights are active:
   - Shrink `G_WF16_VA` from **`176 MiB → 1 MiB`** (since fused prefill eliminates Stage-1 DQ!).
   - Skip allocating the unused **`256 MiB`** FP16 `G_KV_VA` when using `--kv-q8`, `--kv-k8v4`, or `--kv-fp4-nope`.
   - Replace the `33 MiB` NVLink peer slab with `14 MiB` local scratch.
   - Alias replicated `SH_FULL` tensors once (`0 B` duplication) and auto-chunk prefill `B > 256`.
   - Offer `--embed-host` to keep `I4G64` `token_embd` in pinned host RAM (**`−646 MiB` VRAM**, only **`0.13 tok/s`** difference: `51.23 → 51.10 tok/s`!).
   - **Fail closed before opening `/dev/nvidia*`** on unsupported flag combinations and on checkpoints that exceed single-GPU VRAM (leaving peer GPUs strictly at `0 MiB`).

---

## Chapter 4 — Companion Systems & Hardware Safety Laws

### 4.1 KV Cache Design: Respect the RoPE / NoPE Split
Hybrid attention heads (`D=256`: `64` RoPE + `192` NoPE) should **never** share a quantization scale across the RoPE/NoPE boundary. Use `g=64` so block 0 isolates `RoPE[0..63]` cleanly:

| Mode | Layout (`K` / `V`) | Bytes / tok / KV-head | Δ vs `Q8_0_64` | Attention KL vs FP16 | Max Ctx (`2× V100-16GB`) |
|---|---|---:|---:|---:|---|
| **`--kv-q8`** (`Q8_0_64`) | `INT8 g=64` + **FP32** scales (avoids FP16 overflow!) | `544 B` | baseline | near-0 | `256K` |
| **`--kv-k8v4`** ★ | Byte-identical `Q8_0_64` `K` + **V-centered `FP4-E2M1 g=32` `V`** | **`416 B`** | **`−23.53%`** | **`0.000105`** (`178.5×` better than FP4-NoPE!) | `256K` (`4.45×` free headroom!) |
| **`--kv-fp4-nope`** | `RoPE[0..63]` `Q8` + `NoPE[64..255]` `FP4` `K`, all `FP4` `V` | **`320 B`** | **`−41.18%`** | `~0.0187` | **`512K`** |

> [!TIP]
> Quantize **`V` more aggressively than `K`**, and pair any 4-bit `V` with `kv_v_center.safetensors` (`32 KiB/GPU`). `K` errors distort softmax exponentials (`exp(q·k)`), whereas `V` errors average linearly across attended tokens.

### 4.2 Speculative Decoding & Lossless Multilingual 1-Bit `lm_head`
- **Draft model `V100-FP6` co-quantization:** Keep the `5`-layer `DFlash2` drafter in `V100-FP6` (~`1.5 ms` draft wall-clock). Always gate replacement drafters via **paired live A/B on the exact target GPU**: wider `block_size=16` drafters may add `+6–9% τ`, yet `B=16` verify on Volta costs **`+34–42%`**, producing a net throughput **loss**.
- **Lossless multilingual 1-bit `lm_head` shortlist (`--frspec 1bit`, default `kg=512/GPU` = `1,024` total):** Frequency-pruned `FR-Spec 64K` vocabulary tables hurt non-English languages (`zh`, `ar`, `ja`, `ru`, `ko`). Instead, build an **on-GPU 1-bit FWHT binary index in `~11.7 ms` at startup (`0 B` disk change, `+78 MiB/GPU` VRAM)**:
  - Register-only `20 × 256` block-FWHT + `q2` signed bit-planes + merged Harley-Seal CSA `POPC` + **zero-atomic** `ord15` binary-search top-`k` + 4-row overlapped `QT_I8G64_RD32` exact rerank.
  - Cuts draft `lm_head_B7` from **`609 → 237 µs` (`−61.1%` vs off, `−19.9%` vs `64k`)**, keeps **exact acceptance `τ`**, and boosts non-English `--serve` throughput by **`+21.7%`–`+22.8%`** vs `FR-Spec 64K` (`ru +38.9%`, `zh +42.1%` CLI!).

### 4.3 Essential Silicon-Verified Volta `SM70` Hardware Laws
When writing native `SM70` SASS (where no `ptxas` rescues you from missing stalls or barrier races), enforce **every** law below via automated static CFG checkers with **zero allowlists**:

| Law | Rule on `GV100` (`SM70`) | Failure Mode If Violated |
|---|---|---|
| **Stall / Yield** | `stall ∈ [12..15]` **MUST** set `yield=1` (`no_yield=0`, `CTRL_YLD`); barrier `6` is reserved (`0..5` valid, `7` unused). | Illegal instruction fault (Xid 13 / 43) |
| **Cross-Pipe RAW** | Same-pipe `ALU`/`FP32` `≥ 4c`; `IADD3 → FP32` `≥ 5c`; `INT → {FP32, FALU, IMAD, FP16x2}` `≥ 6c`; **`FSEL`/`FMNMX` live on `FALU`, NOT `FP32` FMA (`≥ 6c` both ways!)**; **`FP16x2 → ANY ≥ 9c`** (vs `6c` on `SM86`!); `ISETP/FSETP → @P* / BRA / FSEL ≥ 12c`. | Silent stale register reads (e.g., stale `-inf` after `FSEL`) |
| **MIO RAW / WAR** | `MIO` addr & store-data payload `≥ 6c` RAW; never overwrite `LDG`/`LDS`/`STG`/`STS` addr or `.64`/`.128` data bundles until `rd_bar` (or `wr_bar`) is waited. | Corrupted addresses / silent bad stores |
| **XU/SFU Barriers** | Every `I2F`/`F2F`/`F2I`/`MUFU`/`POPC`/FP64 op needs `wr ∈ 0..5`; **never reuse a live `Bi`** on any CFG path before draining with `wait`. | Silent conversion corruption |
| **Barrier Arm Window** | Any op setting `rd_bar` or `wr_bar ∈ 0..5` **MUST** encode **`stall ≥ 2`** if any direct CFG successor immediately waits on that barrier. | Races GV100 scoreboard arm window |
| **`12 KiB` `L0I$` Cliff** | Keep every hot inner loop strictly **`< 768` slots (`12.00 KiB`)** per quadrant. | Thrashing `L0I$` every K-tile iteration |
| **`HMMA.884` `F16.F16`** | Halving accumulators (`128 → 64` regs) cuts RF power and yields **`+105 MHz` (`+8.14%`)** sustained clock under the `300 W` TDP ceiling (`max |partial_dot| ≤ 53.93`, `1,200×` below FP16 max!). Interleave `AUX` on `STEP0` only. | Lower prefill clock / register pressure |
| **SMEM/L1 Carveout** | Keep uniform **`0x11` (`64 KiB` SMEM / `64 KiB` L1)** across consecutive QMDs; for grid-wide intra-GPU sync, prove all launched CTAs fit across `80` SMs simultaneously. | Repartition stalls / GPU deadlock |
| **Cache Hints** | `.EF.SYS` (evict-first) on single-pass decode weights; `.CONSTANT.GPU` on reused prefill weights; **normal write-back** (never `.EF`) on NVLink AllReduce buffers. | L2 thrashing or extra DRAM traffic |
| **Bounded Watchdog** | Every `STRONG.SYS` NVLink spin-wait polls `SR_GLOBALTIMERLO` masked by **`0xfff`** (every `4,096` polls = **`−0.02%` overhead** vs `−3.73%` with `0xff`!) + host abort flag. | Permanent GPU hang on `Ctrl-C` / fault |
| **Zero-Copy Async CE** | Select `COPY4` (`!GRCE && NVLINK_P2P`, 5 PCEs), omit `FERMI_CONTEXT_SHARE_A`, `SYSMEM \| WC` pushbuffer → `138.9 GB/s/dir` at `0%` SM cycle cost. | Contends with live compute SMs |

---

## Chapter 5 — The 5-Layer Verification Pyramid

Never trust a single benchmark or a single cosine similarity score. Across `47` merged PRs, every kernel and codec change passed five escalating gates:

```mermaid
flowchart TD
    L1["1. Pure-Stdlib Bit-Exact Codec Reference\n(f16_add_bits, f16_mul_bits incl. subnormals, scale audit)"]
    L2["2. Static SASS + Independent Disassembler Audit\n(CUDA 12.9.2 nvdisasm -b SM70 -hex · 0 RAW/WAR · 0 arm-window)"]
    L3["3. CPU Software SM70 Emulator\n(0-ULP parity on normal, edge, negative-zero & subnormal vectors)"]
    L4["4. Live Silicon stall>=11 Perturbation Gate\n(Bump every new slot's stall to >=11 in-memory; assert SHA-256 identical)"]
    L5["5. Idle-GPU Paired Real-Model A/B + 142-Task Intel Suite\n(0%/0 MiB preflight · ABBA · thermal cap · No-Think + Think-ON + Needles)"]
    L1 --> L2 --> L3 --> L4 --> L5
```

### Three Practical Pitfalls Caught Only by Doing This Right
1. **CUDA `13.x` removed `SM70` from `nvdisasm`:** Pin **`CUDA 12.9.2` `nvdisasm -b SM70 -hex`** as your independent silicon oracle alongside your built-in codec round-trip checker.
2. **The `stall >= 11` silicon test is worth its weight in gold:** Static auditors only catch laws you *already know*. Perturbing every newly added instruction's stall field to `≥ 11` (clearing `no_yield` for `12..15`) and comparing the full output SHA-256 on live hardware against the production binary exposes any undocumented bypass hazard in seconds.
3. **Evaluation harness bugs masquerade as quantization bugs:**
   - On reasoning models (`Qwen3.8`), `enable_thinking: false` **must** prefill an empty closed `<think>\n\n</think>\n\n` block in the prompt template — otherwise the model spontaneously enters `<think>` and burns token budget (`37/66 → 0/66` spontaneous `<think>` once fixed!).
   - Always inspect "failed" math grading items manually: models legitimately emit braced LaTeX thousands separators such as `\boxed{$118{,}000}`. Strip `(?<=\d)\{\s*,\s*\}(?=\d{3}(?:\D|$))` **before** converting `{`/`}` to `(`/`)`!
   - When evaluating untuned/empty adapters or sidecars, guard against `±0.0` (while **preserving** `0x0001` subnormals and `NaN`) so a zero-initialized sidecar skips cleanly with `0` extra memory.

---

## Chapter 6 — The `NO-GO` Graveyard (Hard-Won Anti-Patterns to Skip)

Knowing what **fails on real silicon** saves weeks of wasted engineering. Every item below was gated on real model weights and explicitly rejected:

| Rejected Idea | Measured Reality on Volta | What to Do Instead |
|---|---|---|
| **`INT4 g=32` on KV `K` (`K8V4` → `K4V4`)** | Severe attention distortion vs `Q8` `K` | Keep `K` at `Q8_0_64`; quantize **`V`** only (`--kv-k8v4`, `KL=0.000105`). |
| **`IQ3_S` `LDS` LUT kernels on `SM70`** | Shared-memory LUT bank conflicts & `MIO` contention hurt decode vs register bitplanes | Use zero-LUT `lo2 + hi1` bitplanes (`QT_I3G128_RD32`). |
| **Full-paper `GSQ` / stock `RCO` from scratch** | `620–880` GPU-hours on `27B` (worse on `180B` MoE!) | Zero-training hybrid splice of an existing 3-bit backbone + donor FP6/INT8 sensitive tensors. |
| **Wider `block_size=16` drafters on dense `27B`** | `+6–9% τ` cannot pay for `+34–42%` `B=16` verify cost on V100 (`DSpine-b16` `1.03×` vs `1.258×` bar) | Keep `B=8` `DFlash2` (`V100-FP6`) + lossless `1-bit` `lm_head` shortlist. |
| **Unverified drop-in third-party drafter swaps** | Paired live `Q8_0` A/B on `DFlash2-Kapitsa` lost `−4.31%` (`v2`) and `−2.59%` (`v3-s2b`, Non-EN `−0.257 τ`, `ja −11.9%`) | Always run multilingual paired live A/B before swapping drafters. |
| **Uncalibrated MoE `EV-tau` constant (`δ_v = 1.05`)** | **`−14.8%` regression** on dense `27B` | Calibrate `δ_v` to the actual hardware & model (`0.214 ms/row` on dense `27B`). |
| **Streaming `.EF` hints on `GDN` `ssm_state`** | `0.000 ms` delta (`36/36` bit-exact) — `>100 MiB/layer` dense weights already flush V100's `6 MiB` L2 | Use `.EF.SYS` on single-pass decode *weights*, not tiny recurrent state. |
| **Trimming `129× L1_SYSMEMBAR` in `B=1` AllReduce** | Saved `−143 µs` in AR, pushed **`+209 µs`** onto downstream GEMMs (net loss!) | Always measure **end-to-end 64-layer step time**, never isolated kernel time. |
| **Single-CTA atomic histogram top-k** | Atomic contention kills draft `lm_head` shortlist latency | Use zero-atomic `ord15` binary-search threshold selection. |
| **Naive `1-bit` query routing for sparse attn** | `Rec@256 = 0.439` vs `0.975` for `chunk16_int8` | Use distilled `dlsa_router` (`10.55 MiB`) + `chunk16_int8` (`188/188` needles). |
| **Post-hoc KV token merging without retraining** | `0%` exact reading recall on compressed-only KV | Use exact/lossless low-bit KV (`Q8_0_64`, `K8V4`, `FP4-NoPE`) or opt-in `D-LSA`. |
| **Naive `64-tok` DDR4 cold-page offload** | `2.76–4.14×` PCIe read amplification | Keep dense `27B` 100% resident; use coarse pinned slabs (`cudaHostRegister`, `−43.7%` RAM vs PyTorch pow2 pinning) for host offload. |
| **Archived `AutoGPTQ` / `AutoAWQ` pipelines** | Deprecated / unmaintained tooling | Prefer modern `compressed-tensors` / `GPTAQ` / `GSQ` / `SINQ` / `H_128` Hadamard + clean-room packers. |

> [!WARNING]
> **License & Attribution Discipline:** Keep your engine and offline packer strictly clean-room under a permissive license (`MIT` / `Apache-2.0`). Never paste code from `GPL-3.0` (`QTIP`/`QuIP#`) or non-commercial `CC-BY-NC-4.0` (`SpinQuant`) repos into permissive engines, and always audit the **base model's** weight license separately before releasing quantized checkpoints.

---

## Chapter 7 — Full Measured Scorecard & 10-Step Recipe

### 7.1 Complete Verified Comparison (`Qwen3.8-27B` on `Tesla V100-SXM2-16GB`)

#### Intelligence (`142`-Task Paired HF Showdown, `T=0.0`, `Q8 + DF2`)
| Checkpoint | Disk Size | Live VRAM (`TP=2`, `36K+DF2`) | No-Think (`102` tasks) | Think-ON (`40` tasks) | Needles (`8K/16K`) | CLI `DF2 τ` |
|---|---:|---:|---:|---:|---:|---:|
| **`Diamond v1`** | `26 GB` | `13,223 MiB/G` | `87/102` (`85.29%`) | `33/40` (`82.50%`) | `2/2` | `4.28` |
| **`Diamond v2` ★** | `22.31 GiB` | `13,223 MiB/G` | **`89/102` (`87.25%`, `+2W/-0L`)** | **`33/40` (`82.50%`)** | `2/2` | **`4.54`** (`+6.0%`) |
| **`Diamond v3-s2b`** | **`13.85 GB`** | **`8,941 MiB/G` (`−8.36 GiB` total)** | `85/102` (`83.33%`, `p=0.219` vs `v2`) | `31/40` raw / **`32/40` (`80.0%`) adj.*** | `2/2` | `4.33` *(beats `v1`!)* |

*\*Adjusted score accounts for `1` exact `\boxed{$118{,}000}` braced-comma formatting nit (`McNemar p=1.000`). Across all `142` tasks, only `2` genuine wrong `stop` answers separate `v3-s2b` from `v2`.*

#### Live Serving Speed (`2× V100-16GB NV6`, 9-Domain `--serve --dflash2 --frspec 1bit`, `192` tok, `enable_thinking=False`)
| Metric | `Diamond v2` (`VFP6`) | `Diamond v3-s2b` (Fused PRs #55+#56) | Delta |
|---|---:|---:|---:|
| **Mean TTFT (9 domains)** | `85.43 ms` | **`84.34 ms`** | **`−1.09 ms`** |
| **Mean Decode (9 domains)** | `222.34 tok/s` | **`259.39 tok/s`** | **`+16.66%`** |
| **`en_code` / `en_math`** | `388.84` / `388.96 tok/s` | **`446.73` / `419.26 tok/s`** | **`+14.9%` / `+7.8%`** |
| **5 Non-EN Mean (`zh/ar/ja/ru/ko`)** | `169.09 tok/s` | **`203.66 tok/s`** | **`+20.44%`** (`ko +40.83%`!) |
| **Serve VRAM (`GPU0 / GPU1`)** | `12,748 / 12,746 MiB` | **`8,466 / 8,464 MiB`** | **`−4,282 MiB/G`** |

#### Standalone Single-Card `1× V100-16GB` (`--single-card`, `Diamond v3-s2b`, Bit-Exact vs `TP=2`)
| Configuration | `pt` | Prefill `ms` | Decode `tok/s` | Peak VRAM `[Active, Peer]` | Parity vs `TP=2` |
|---|---:|---:|---:|---:|:---:|
| `fp16` resident (`--gpu 0`) | `26` | `83.00 ms` | **`51.23 tok/s`** | `[13,640, 0] MiB` | **0-ULP Exact** |
| `fp16` + `--embed-host` | `26` | `83.06 ms` | **`51.10 tok/s`** | **`[12,994, 0] MiB`** | **0-ULP Exact** |
| `Q8` + `--embed-host` (`4K` prompt, **`32K` ctx**) | `4,068` | `2,630.12 ms` | **`49.41 tok/s`** | **`[13,955, 0] MiB`** | **0-ULP Exact** |
| `K8V4` + `--embed-host` (**`32K` ctx**) | `26` | `83.06 ms` | **`50.61 tok/s`** | `[13,699, 0] MiB` | **0-ULP Exact** |
| `FP4-NoPE` + `--embed-host` | `26` | `83.11 ms` | **`50.59 tok/s`** | **`[12,938, 0] MiB`** | **0-ULP Exact** |
| `Q8` + `--embed-host` (`--gpu 1` isolation) | `26` | `82.77 ms` | **`52.04 tok/s`** | **`[0, 12,994] MiB`** | **Peer `0 MiB` verified** |

---

### 7.2 The 10-Step Recipe for Applying Diamond v3 to Any New Model

1. **Audit architecture & licenses first.** Dump exact tensor shapes (`M`, `K`), check divisibility by `32` and `256` (design a `K=128` half-tile tail if needed!), check the RoPE/NoPE split, and verify the base model + source quant + tool licenses.
2. **Run a scale & activation range audit on real weights.** Count `NaN`/`Inf`, FP16 overflows (`>= 65520.0`), and subnormals (`< 2^-14`). Choose your magic bias (`0x4800/-9.0h` with `2^7` scale shift for 8-bit; `0x6400/-1028.0h` + non-FTZ `HMUL2` for 3-bit; Distance-8 `{s,m0}` + `S * 2^14` + non-FTZ `HMUL2` for `FP6-E2M3`).
3. **Check BOTH ceilings before coding kernels:** DRAM read time **and** unpack instruction count per weight (`SHF`/`LOP3`/`HADD2`/`HMUL2`). Reject any format that requires `I2F`/`F2F` or `LDS` LUTs inside the inner loop.
4. **Lock a universal `[32 × 256]` `RD32` bitplane tile.** Pre-permute rows with `w_row_slot(s)`, separate bitplanes (`lo2`/`hi1` or `lo4`/`hi2`), interleave even/odd lanes into `[15:0]` / `[31:16]` for native `FP16x2`, align tiles to `128 B` / `256 B`, and canonicalize attention/GDN head order offline.
5. **Write a pure-stdlib bit-exact scalar reference packer** with `--self-test` and `--dry-run`, embedding explicit `__metadata__.format_version` and scale-shift keys so one engine runs every generation side-by-side.
6. **Build a nested sensitivity ladder (`s0 ⊂ s1a ⊂ s1 ⊂ s2a ⊂ s2b`).** Keep `lm_head` lossless (`I8G64`), promote `attn_k/v` → `attn_output`/`ssm_out` → late `ffn_down` → `attn_q`, shrink `token_embd` to `I4G64`, and gate each rung on **true `BF16` PPL + KLD** before packing the full release.
7. **Implement Stage-1 correctness kernels first** (tail-appended `.asm`, drop-in `cbuf0` ABI, byte-identical prior `.rodata` SHA-256), and pass static CFG audit + `CUDA 12.9.2` `nvdisasm` + `0`-ULP CPU emulator tests (including subnormal scales!).
8. **Run your full multi-domain intelligence gate + needles BEFORE fusing.** Verify `enable_thinking: false` prompt prefill and clean math grader normalization.
9. **Fuse in two clean PRs:** (a) Direct-unpack `HMMA.884.F16.F16` prefill + Dual-SwiGLU (hide unpack in `STEP0` `AUX` slots; eliminate all DQ QMDs and shrink scratch `G_WF16_VA`), then (b) Split-Lane `BM=16` fused decode SwiGLU + multi-proj + `16w` `K_STEP=512` where occupancy helps. Re-run **`stall >= 11` silicon perturbation** after *every* kernel PR!
10. **Ship companion memory/speed multipliers & clean single-card support:** `kv_v_center` + `--kv-k8v4`, on-GPU `1-bit` `lm_head` shortlist for multilingual spec decode, sequential dual-head-half `TP=1` for standalone `16 GB` / `32 GB` cards, and fail-closed VRAM/flag validation.
