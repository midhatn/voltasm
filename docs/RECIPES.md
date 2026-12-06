# Practical Recipes & CLI Playbook

Production-ready command-line recipes for running [`MidhatN/Qwen3.8-27B-V100-FP6-Diamond`](https://huggingface.co/MidhatN/Qwen3.8-27B-V100-FP6-Diamond) and Unsloth `UD-Q5_K_M.gguf` on Dual Tesla V100 (`SM70` / `GV100`, `TP=2` NVLink) with `./voltasm`.

Every CLI flag below matches `./voltasm --help` (`engine/qwen38/main.asm`) verbatim. Download and verify weights once:

```bash
git clone https://github.com/midhatn/voltasm.git && cd voltasm && make
huggingface-cli download MidhatN/Qwen3.8-27B-V100-FP6-Diamond --local-dir ./Qwen3.8-27B-V100-FP6-Diamond
(cd ./Qwen3.8-27B-V100-FP6-Diamond && sha256sum -c SHA256SUMS)
```

---

## Quick-Pick Decision Table

| Use Case | Flags / Mode | Model | VRAM / GPU | Decode `tok/s` | TTFT | Max Ctx |
|---|---|---|---:|---:|---:|---:|
| **Best Overall (Main Recipe)** | `--serve` + `--dflash2` + `--prefix-cache 4096` + `--frspec 64k` | `V100-FP6-Diamond` | `12.7 GiB` (`12,741 MiB`) | `306–489 tok/s` | `43–52 ms` warm | `8K–256K` |
| **Coding Agents & Tool Calling** | `--serve` + `--dflash2` + `--frspec 64k` (or `32k`) + `--prefix-cache 4096` | `V100-FP6-Diamond` | `12.7 GiB` (`12,741 MiB`) | `257–489 tok/s` | `43–273 ms` | `8K–256K` |
| **Ultra-Long Context (`256K`)** | `--max-seq 262144 --kv-q8 --rope-fp64 --embed-host --dflash2 --frspec 32k --spec auto` | `V100-FP6-Diamond` | `15.4 GiB` (`15,767 MiB`) | `~292 tok/s` | ctx-dependent | `256K` |
| **Ultra-Long Context (`512K`)** | `--max-seq 524288 --kv-fp4-nope --rope-fp64 --embed-host` (auto-loads `kv_v_center.safetensors`) | `V100-FP6-Diamond` | `~15.5 GiB` (`-41.2%` KV) | `~75.9 tok/s` (`~263` w/ `DFlash2`) | ctx-dependent | `512K` |
| **Max Accuracy (Reasoning / Math)** | Main `--serve` + [`ace_gepa_runner.py`](../tools/diamond_loop/ace_gepa_runner.py) (`R3_base_rsi`) | `V100-FP6-Diamond` | `12.7 GiB` (`12,741 MiB`) | `298.4 tok/s` (`14.89 s/prob`) | `43–52 ms` warm | `8K+` |
| **Creative / Sampled (`T=0.6` / `1.0`)** | `--dflash2 --temp 0.6 --top-p 0.95 --top-k 20 --seed 2026` | `V100-FP6-Diamond` | `12.4 GiB` (`12,668 MiB`) | `201–226 tok/s` | `<120 ms` | `4K–256K` |
| **Multimodal Vision (`0 MiB` ViT)** | `--image input.ppm` (or `--serve` `image_url`) + `--dflash2` | Diamond (`333` tensors) or GGUF + `mmproj-F16` | `11.5–12.4 GiB` (`+2 MiB` PTE) | `76.8` / `289.1 tok/s` | `155–464 ms` cold ViT (`0 ms` warm) | `4K–256K` |
| **Multi-User Batching (`B=16`)** | `--batch-max 16` (`BN16`/`BN32` Sarathi) + `v100_ops_qa_gate.py` | `V100-FP6-Diamond` | `14.5 GiB` (`14,892 MiB`) | `543.2 tok/s` agg. | batch-dependent | `4K+` |
| **Zero-Conversion Unsloth GGUF** | `--decode-compact` (+ optional `--dflash2`) | `UD-Q5_K_M.gguf` | `~14.7 GiB` (`-3.8 GiB` vs raw) | `75.3` / `328.7 tok/s` | `<120 ms` | `4K–256K` |
| **Experimental Latent Looping** | `--loop-adapter <path.dloop> --loop-t 2 --loop-cd hidden --loop-omega 0.25` | Diamond + external `.dloop` | `12.7 GiB` (`12,969 MiB`) | `99–110 tok/s` | `~2.5×` verify step | `4K–256K` |
| **Low-Memory Deterministic `B=1`** | `-m ./Qwen3.8-27B-V100-FP6-Diamond` (auto `--kv-q8`, greedy `T=0`) | `V100-FP6-Diamond` | **`11.5 GiB` (`11,812 MiB`)** | `77.45 tok/s` | `<100 ms` | `4K` default |

---

## Main Recipe — Best Overall Results

**Recommended default for almost every workload:** `V100-FP6-Diamond` + lossless co-quantized `DFlash2` speculative decoding + `4096 MiB` NUMA Node-0 DDR4 Hybrid Unified Radix Cache (`--prefix-cache 4096`). Delivers **`~306–489 tok/s`**, **`43–52 ms` warm TTFT**, **`12.7 GiB/GPU`** peak VRAM, **zero accuracy loss** (100% bit-exact greedy parity vs `B=1`), and built-in **lossless `333`-tensor multimodal Vision** (`0 MiB` static ViT VRAM).

### 1. Start the Pure-NASM OpenAI HTTP/SSE Server

```bash
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond \
  --dflash2 ./Qwen3.8-27B-V100-FP6-Diamond/dflash2 \
  --frspec 64k \
  --max-seq 8192 \
  --prefix-cache 4096 \
  --serve 127.0.0.1:8080
```

*(Increase `--max-seq` up to `262144` or `--prefix-cache` up to available DDR4, e.g. `8192` or `32768` MiB; add `--api-key <secret>` if binding beyond localhost.)*

### 2. Quick `curl` Verification

```bash
curl -sS http://127.0.0.1:8080/health

curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [{"role": "user", "content": "Write a lock-free SPSC ring buffer in Rust."}],
    "max_tokens": 512,
    "temperature": 0.0,
    "stream": true
  }'
```

### 3. Python OpenAI SDK Snippet

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="not-needed")

stream = client.chat.completions.create(
    model="qwen3.8-27b",
    messages=[{"role": "user", "content": "Explain Volta HMMA.884 Tensor Cores concisely."}],
    max_tokens=512,
    temperature=0.0,
    stream=True,
)
for chunk in stream:
    delta = chunk.choices[0].delta
    reasoning = getattr(delta, "reasoning_content", None)
    if reasoning:
        print(reasoning, end="", flush=True)
    if delta.content:
        print(delta.content, end="", flush=True)
print()
```

---

## Use-Case Recipes

### 1. Coding Agents & Tool Calling (Hermes / Cursor / Cline)

The built-in pure-NASM HTTP/SSE server parses `<think>` into `delta.reasoning_content` and `<tool_call>` XML payloads (up to `16 KiB`, plus multi-turn tool history) into strict RFC-8259 OpenAI `delta.tool_calls`, while reporting `usage.prompt_tokens_details.cached_tokens`.

```bash
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond \
  --dflash2 ./Qwen3.8-27B-V100-FP6-Diamond/dflash2 \
  --frspec 64k \
  --max-seq 32768 \
  --prefix-cache 4096 \
  --model-id qwen3.8-27b-diamond \
  --serve 127.0.0.1:8080
```

- **Throughput:** `294–489 tok/s` across coding & multi-domain benchmarks (`256.8 tok/s` end-to-end on a `4,051`-token `cube.py` Braille 3D renderer).
- Use `--frspec 32k` (pins all `33` Qwen3.8 special tokens `248044..248076`) to trim draft-head compute further on tight-latency loops, or pass `--no-think-dfa` / `--no-tool-dfa` if your client parses raw XML tags directly.

---

### 2. Ultra-Long Context (`256K–512K`)

#### `256K` (`262,144` tokens) with Default `Q8_0_64` KV (`15,767 MiB/GPU`, `617 MiB` margin)

```bash
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond \
  --max-seq 262144 --kv-q8 --rope-fp64 --embed-host \
  --dflash2 ./Qwen3.8-27B-V100-FP6-Diamond/dflash2 \
  --frspec 32k --spec auto \
  -p "Summarize the key findings:" -n 256
```

#### `512K` (`524,288` tokens) with Asymmetric `--kv-fp4-nope` + Auto-Loaded `kv_v_center.safetensors` (`64 KiB`)

`--kv-fp4-nope` compresses KV cache by **`-41.18%`** (`640 B/tok/layer` vs `1,088 B` for `Q8_0_64`: `Q8_0_64` on RoPE `K[0..63]` + OCP `FP4-E2M1 g=32` on NoPE `K[64..255]` and all `V[0..255]`). When `<model_dir>/kv_v_center.safetensors` (`64 KiB` `F32 [16, 4, 256]`, `32 KiB/GPU`) is present, `./voltasm` **auto-loads** it to subtract per-channel `V` mean `mu` before packing and add `+mu` **once** after softmax normalization (`1 / l_sum`, strictly before `sigmoid(gate)` — zero inner-loop FLOPs, zero extra KV bytes):

- **Calibrated FP4-E2M1 `g=32` quality (`16/16` full-attention layers improved, `0` regressions on `2,197` held-out tokens):** **`+3.518 dB`** pooled SQNR (`19.613 -> 23.131 dB`, **`-55.51%` MSE**); Layer 59 (`FA14`): **`+2.310 dB` (`-41.24%` MSE)**; Layer 63 (`FA15`): **`+6.996 dB` (`-80.03%` MSE, `5.0×` reduction)**.
- **Live Dual-V100 end-to-end A/B vs `Q8_0_64` (`5` disjoint multi-domain prompts `593–2,439` tok + `40` teacher-forced prefix cuts):** mean greedy first-divergence improves **`69.6 -> 90.0` tok** (`prose`: `24 -> 126` tok), position-wise greedy agreement rises **`54.46% -> 69.84%`**, and teacher-forced top-1 agreement jumps **`38/40 (95.0%) -> 40/40 (100.0%, +2W/-0L)`** at **`75.89` vs `75.96 tok/s`** (`-0.09%`, noise floor; `262.61 tok/s`, `tau = 4.50` with `--dflash2`, `64/64` bit-exact vs plain).

```bash
# 512K native context (auto-loads ./Qwen3.8-27B-V100-FP6-Diamond/kv_v_center.safetensors)
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond \
  --max-seq 524288 --kv-fp4-nope --rope-fp64 --embed-host \
  -p "Summarize the key findings:" -n 256

# Explicit sidecar path override (fails closed on missing/corrupt/NaN/Inf/wrong shape)
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond \
  --max-seq 524288 --kv-fp4-nope --kv-v-center /path/to/kv_v_center.safetensors \
  --rope-fp64 --embed-host \
  -p "Summarize the key findings:" -n 256

# Opt out of V-centering (identical to uncentered FP4-NoPE)
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond \
  --max-seq 524288 --kv-fp4-nope --no-kv-v-center --rope-fp64 --embed-host \
  -p "Summarize the key findings:" -n 256
```

*VRAM tip:* `--embed-host` pins `embed_tokens` in NUMA Node-0 host RAM, freeing **`1.25 GiB/GPU`** of HBM2 for KV cache. For precision-sensitive `<= 256K` workloads, add `--kv-fp16q` (`Q8_0_64` KV + `HMMA.884` FP16-Q FlashDecode, `42.7×` lower Layer-63 error).

---

### 3. Reasoning, Math & Maximum Accuracy (`R3_base_rsi` ACE/GEPA)

On the locked zero-leakage `strat60` 4-domain blind test (`N_test = 60`: Coding, Natural Science, Math, Hard Reasoning), staying on fast `T=1` + lossless `DFlash2` and spending inference budget on verifier-gated ACE/GEPA playbook evolution outperforms closed-gate `T=2` looping in **both** accuracy and latency:

| Arm | 4-Domain Macro Avg | Dual-V100 Wall (`s/prob`) | Eff. Decode |
|---|---:|---:|---:|
| **`R0`** (`T=1` base + `DFlash2`) | `48.89%` | `5.57 s` | `305.9 tok/s` |
| **`R0_cm`** (`T=1` `2×` compute-matched + `DFlash2`) | `53.89%` | `11.34 s` | `294.3 tok/s` |
| **`R3_base_rsi`** (`T=1` + verifiable ACE/GEPA RSI) | **`58.33%`** (`+9.44 pp`, `p_boot = 0.0034`) | **`14.89 s`** | **`298.4 tok/s`** |

Launch the Main Recipe `--serve` endpoint and drive iterative candidate synthesis and playbook refinement via [`tools/diamond_loop/ace_gepa_runner.py`](../tools/diamond_loop/ace_gepa_runner.py) (paired with `tools/diamond_loop/tree_verifier.py` and `tools/sandbox_guard.py`):

```bash
# Terminal 1: start server with warm DDR4 prefix caching
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond \
  --dflash2 ./Qwen3.8-27B-V100-FP6-Diamond/dflash2 \
  --frspec 64k --max-seq 8192 --prefix-cache 4096 \
  --serve 127.0.0.1:8080

# Terminal 2: import ACEGEPARunner against http://127.0.0.1:8080/v1/chat/completions
python3 -c "from tools.diamond_loop import ace_gepa_runner; print(ace_gepa_runner.__doc__)"
```

---

### 4. Creative Writing & Sampled Generation (`T=0.6` / `T=1.0`)

`voltasm` implements native stochastic sampling (`--temp`, `--top-p`, `--top-k`, `--presence-penalty`, `--seed`) with **lossless probabilistic `DFlash2` rejection sampling** (exact target distribution; `--temp 0` uses the deterministic greedy fast path). `--spec auto` (and `--sam`) also run losslessly at `T > 0` (and with `--presence-penalty`) via exact point-mass `M8-SAM` proposals (`q_j(x_j) = 1.0`, `0 B` extra VRAM) — useful on `> 2K` prompts with verbatim recall or edits beyond `DFlash2`'s `W=2048` sliding window (`+23.7%` to `+53.9%` mean decode at `T=0.6` and `+50.7%` at `T=1.0` on `~8.5K–8.9K` prompts; neutral on fresh code/math).

```bash
# Multi-sample voting / balanced reasoning (T=0.6, up to ~226.4 tok/s with DFlash2)
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond \
  --dflash2 ./Qwen3.8-27B-V100-FP6-Diamond/dflash2 --frspec 64k \
  --temp 0.6 --top-p 0.95 --top-k 20 --seed 2026 \
  -p "Write a concise short story about a nineteenth-century hydrographer." -n 512

# Official upstream Qwen3.8 thinking default (T=1.0, up to ~201.0 tok/s with DFlash2)
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond \
  --dflash2 ./Qwen3.8-27B-V100-FP6-Diamond/dflash2 --frspec 64k \
  --temp 1.0 --top-p 0.95 --top-k 20 --seed 42 \
  -p "Draft three contrasting opening scenes for a hard sci-fi novel." -n 512
```

*(Re-running with the same `--seed` is `100%` repeatable; changing `--seed` explores genuinely distinct samples.)*

---

### 5. Multimodal Vision (`0 MiB` Static ViT VRAM, `HMMA.884` GPU ViT)

ViT weights stay pinned in NUMA Node-0 host DDR4 and double-buffer over dedicated `COPY4` (`NVC3B5`) DMA into existing scratch arenas (`0.00 MiB` explicit static ViT VRAM, `+2 MiB/GPU` NVRM UVM PTE metadata, `0.00 ms` warm `SHA-256` cache hits). Convert PNG/JPEG inputs to binary `P6` PPM via `ffmpeg -i input.png input.ppm` (or `convert input.png ppm:input.ppm`).

```bash
# Unified V100-FP6-Diamond (333 lossless FP16/FP32 visual.* tensors built in)
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond \
  --dflash2 ./Qwen3.8-27B-V100-FP6-Diamond/dflash2 \
  --image /path/to/input.ppm \
  -p "Read every line of text and code in this image verbatim." -n 256

# Unsloth GGUF + standalone mmproj-F16.gguf (334 tensors)
./voltasm -m /path/to/Qwen3.8-27B-UD-Q5_K_M.gguf \
  --mmproj /path/to/mmproj-F16.gguf \
  --decode-compact \
  --image /path/to/input.ppm \
  -p "Describe this diagram in detail." -n 256
```

In `--serve` mode, send OpenAI multimodal `messages[].content[]` blocks with `{"type": "image_url", "image_url": {"url": "file:///path/to/input.ppm"}}` or a `data:image/x-portable-pixmap;base64,...` URI (supports multi-image prompts, repeatable `--image`, and optional `--vision-max-pixels` / `--vision-max-patches` overrides).

---

### 6. High-Throughput Multi-User Batching (`B=16` / Sarathi) & Ops QA Gate

Four Volta `BN=16/32` Tensor Core kernels scale continuous batching and Sarathi chunked prefill + decode piggybacking to **`543.19 tok/s`** aggregate at `B=16` (`7.92×` vs `B=1`, `16/16` bit-exact; requires `V100-FP6-Diamond` with default `--kv-q8`):

```bash
# Benchmark continuous batching (B=1..16 + Sarathi + TETRIS + ReplaySSM)
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond \
  --dflash2 ./Qwen3.8-27B-V100-FP6-Diamond/dflash2 \
  --batch-max 16 --bench-batch

# Run operational preflight & live SSE wire-TTFT / gap probe
python3 tools/v100_ops_qa_gate.py preflight --expected-sm-clock 1530
python3 tools/v100_ops_qa_gate.py sse-gap-probe \
  --url http://127.0.0.1:8080/v1/chat/completions \
  --model qwen3.8-27b --max-tokens 64
```

*(See [`tools/v100_ops_qa_gate.py`](../tools/v100_ops_qa_gate.py) for `kld-gate` and `hf-audit` subcommands.)*

---

### 7. Zero-Conversion Unsloth GGUF (`UD-Q5_K_M.gguf`)

Run upstream GGUF directly with Register-Direct Planar (`--decode-compact`, saving `3.80 GiB/GPU` vs unfused decode) — **`75.3 tok/s`** pure `B=1` and **`328.7 tok/s`** with `DFlash2`:

```bash
# Pure B=1
./voltasm -m /path/to/Qwen3.8-27B-UD-Q5_K_M.gguf --decode-compact \
  -p "Explain NVLink 2.0 peer-to-peer memory semantics." -n 128

# Lossless DFlash2 (accepts Q8_0 GGUF or co-quantized safetensors drafter)
./voltasm -m /path/to/Qwen3.8-27B-UD-Q5_K_M.gguf --decode-compact \
  --dflash2 /path/to/Qwen3.8-27B-DFlash2-Q8_0.gguf \
  -p "Write a C99 radix sort for uint32_t arrays." -n 256
```

---

### 8. Experimental: Opt-In Latent Looping (`--loop-adapter`)

> **Release transparency note:** Audited `sliderforthewin/Looped-Qwen3.8-27B` `v3.1` (`ckpt_200.safetensors`) weights exhibited closed-gate near-identity collapse (`g_state_base` RMS `0.006996`, `mean |tanh(g_state)| = 1.54%`, `98.46%` identity pass-through) and are **intentionally withheld** from `MidhatN/Qwen3.8-27B-V100-FP6-Diamond` (`0` files under `loop_adapter/`). Supply your own or an externally converted `.dloop` v3 / `.safetensors` adapter.

- `--loop-echolock`, `--loop-riccati`, and `--loop-chase` **require an explicit `on` or `off` argument** (`--loop-echolock on`).
- Combining `--loop-adapter` with `--kv-fp4-nope` is **rejected fail-closed at launch** (loop extra-pass KV uses default `--kv-q8` or `--kv-fp16`).

```bash
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond \
  --loop-adapter /path/to/adapter.dloop \
  --loop-t 2 --loop-cd hidden --loop-omega 0.25 \
  --loop-echolock on --loop-riccati off \
  --dflash2 ./Qwen3.8-27B-V100-FP6-Diamond/dflash2 \
  -p "Prove that there are infinitely many primes congruent to 3 mod 4." -n 256
```

---

### 9. Low-Memory Deterministic Baseline & Silicon Diagnostics

```bash
# Minimal VRAM deterministic baseline (11,812 MiB/GPU, 77.45 tok/s B=1, auto --kv-q8)
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond --tokens \
  -p "The capital of France is" -n 64

# Live 6-suite Dual-V100 SM70 silicon self-test (all 7 extension kernels)
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond --bench-v100

# Verify checkpoint SHA-256 integrity inside a clean subshell
(cd ./Qwen3.8-27B-V100-FP6-Diamond && sha256sum -c SHA256SUMS)
```

See [`BENCHMARKS.md`](BENCHMARKS.md) for full throughput & quality tables, [`TESTS.md`](TESTS.md) for CPU/oracle/silicon verification tiers, and [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md) for hardware caveats and rejected negative results.
