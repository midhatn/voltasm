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
| **Best Overall (Main Recipe)** | `--serve` + `--dflash2` + `--prefix-cache 4096` + `--frspec 1bit` (or `64k`) | `V100-FP6-Diamond` (`v2`) | `12.4 GiB` (`12,746 MiB`) | `247–301` (`v2` `1bit`) / up to `489` (`v1` `64k`) | `43–52 ms` warm | `8K–256K` |
| **Concurrent Multi-User (`--serve-slots 4`)** | `--serve 127.0.0.1:8080 --serve-slots 4 --dflash2 ... --frspec 1bit` (greedy & mixed `T > 0`) | `V100-FP6-Diamond` (`v2`) | `13.8 GiB` (`14,145` Q8 / `13,889` K8V4 `16K`) | **`424.5` greedy / `422.2` mixed** Q8 (`425.5`/`389.3` K8V4) | `235–238 ms` mean (`16K`) | `4K–64K` |
| **Single-Card `1× V100-16GB` (`TP=1`)** | `--single-card --gpu 0 --kv-q8 --embed-host --dflash2 ... --frspec 1bit` | `Diamond v3` (`1×16G`) | `14.4 GiB` (`14,789` `--embed-host` / `15,435` def., `0 MiB` peer) | **`242.9 tok/s`** (`244.1` peak; `55.8` `B=1`) | ctx-dependent | `4K` (`DF2`) / `32K` (`B=1`) |
| **Coding Agents & Tool Calling** | `--serve` + `--dflash2` + `--frspec 1bit\|64k` + `--prefix-cache 4096` (+ `--pc-evict-only`) | `V100-FP6-Diamond` | `12.4 GiB` (`12,746 MiB`) | `247–489 tok/s` | `43–273 ms` (`3.70×` burst) | `8K–256K` |
| **Long-Horizon Agents (`32K` Compact)** | Dual: `--max-seq 65536\|98304 --dflash2 --df2-retrieve 32k --prefix-cache 4096`<br>Single `16GB`: `--single-card --embed-host --kv-k8v4 --max-seq 32768` | `Diamond v2` (`2×16G`) / `Diamond v3` (`1×16G`) | `~13.5–14.1 GiB` (`TP=2`, est.) / `13.4 GiB` (`13,699 MiB`, `TP=1`) | `223–339` (`TP=2`) / `50.6 tok/s` (`TP=1` `B=1`) | `<120 ms` warm | `32K` active (unbounded turns) |
| **Memory-Efficient `K8V4` KV (`-23.5%`)** | `--kv-k8v4` (+ `--serve-slots 4` / `--prefix-cache 4096` / `--single-card`, auto `kv_v_center.safetensors`) | `V100-FP6-Diamond` | `-256 MiB/GPU` @ `U=4, 16K` (`-1,024 MiB` @ `256K`) | **`918.3` (`B=16`) / `873.8` (Sarathi) / `533.1` (`T7`) / `425.5` (`U=4` `16K`)** | `5.29×` URC `kv_mode=3` | `4K–256K` |
| **Long-Ctx Retrieval Spec (`>2K`)** | `--dflash2` + `--df2-retrieve 16k\|32k` (+ `--spec auto`, auto `--ev-tau`) | `V100-FP6-Diamond` | `~12.7 GiB` (`+88/+174 MiB`) | `223–339 tok/s` (`320.2` w/ SAM) | `+1.04–1.17%` pp | `8K–256K` |
| **Ultra-Long Context (`256K`)** | `--max-seq 262144 --kv-q8 --rope-fp64 --dflash2 --frspec 32k --spec auto` (auto `--embed-host`) | `V100-FP6-Diamond` | `15.4 GiB` (`15,767 MiB`) | `~292 tok/s` | ctx-dependent | `256K` |
| **Ultra-Long Context (`512K`)** | `--max-seq 524288 --kv-fp4-nope --rope-fp64 --embed-host` (auto-loads `kv_v_center.safetensors`) | `V100-FP6-Diamond` | `~15.5 GiB` (`-41.2%` KV) | `~75.9 tok/s` (`~263` w/ `DFlash2`) | ctx-dependent | `512K` |
| **Max Accuracy (Reasoning / Math)** | Main `--serve` + [`ace_gepa_runner.py`](../tools/diamond_loop/ace_gepa_runner.py) (`R3_base_rsi`) | `V100-FP6-Diamond` | `12.7 GiB` (`12,741 MiB`) | `298.4 tok/s` (`14.89 s/prob`) | `43–52 ms` warm | `8K+` |
| **Creative / Sampled (`T=0.6` / `1.0`)** | `--dflash2 --frspec 1bit --temp 0.7 --top-p 0.95 --top-k 20 --presence-penalty 0.5 --seed 42` (auto `--ev-tau`) | `V100-FP6-Diamond` | `12.4 GiB` (`12,746 MiB`) | `152–226 tok/s` (`217.8–218.6` `T=0.7`) | `<120 ms` | `4K–256K` |
| **Multimodal Vision (`0 MiB` ViT)** | `--image input.ppm` (or `--serve` `image_url`) + `--dflash2` | Diamond (`333` tensors) or GGUF + `mmproj-F16` | `11.5–12.4 GiB` (`+2 MiB` PTE) | `76.8` / `289.1 tok/s` | `155–464 ms` cold ViT (`0 ms` warm) | `4K–256K` |
| **Multi-User Batching (`B=16`)** | `--batch-max 16 --bench-batch` (`BN16`/`BN32` Sarathi) + `v100_ops_qa_gate.py` | `V100-FP6-Diamond` (`v2`) | `13.7–14.5 GiB` (`14,036` Q8 / `13,780` K8V4) | **`918.5` Q8 / `918.3` K8V4** (**`890.6` Q8 / `873.8` K8V4** Sarathi) | batch-dependent | `4K+` |
| **Joint Spec Bench (`U=2..4`)** | `--dflash2 --frspec 1bit --bench-joint-spec 4 -n 128` (+ optional `--kv-k8v4`) | `V100-FP6-Diamond` (`v2`) | `13.0 GiB` (`13,322` Q8 / `13,258` K8V4) | **`455.5` Q8 / `533.1` K8V4** agg. | bench (`--serve-slots 4` live) | `4K–64K` |
| **Mind-Git Rollback Vault (`TP=2` / `TP=1`)** | `--nvlink-vault 8` (+ optional `--nvlink-vault-full`, `--bench-nvlink-vault`) | `Diamond v2` (`TP=2`) / `v3` (`TP=1`) | `12.1 GiB` (`12,436 MiB`, `TP=2`) | `save=466 µs` / `rst=474 µs` (`TP=2` `349.7 GB/s`) | `0%` SM tax | `4K–256K` |
| **Zero-Conversion Unsloth GGUF** | `--decode-compact` (+ optional `--dflash2`) | `UD-Q5_K_M.gguf` | `~14.7 GiB` (`-3.8 GiB` vs raw) | `75.3` / `328.7 tok/s` | `<120 ms` | `4K–256K` |
| **Experimental Latent Looping** | `--loop-adapter <path.dloop> --loop-t 2 --loop-cd hidden --loop-omega 0.25` | Diamond + external `.dloop` | `12.7 GiB` (`12,969 MiB`) | `99–110 tok/s` | `~2.5×` verify step | `4K–256K` |
| **Low-Memory Deterministic `B=1`** | `-m ./Qwen3.8-27B-V100-FP6-Diamond` (auto `--kv-q8`, greedy `T=0`) | `V100-FP6-Diamond` | **`11.5 GiB` (`11,812 MiB`)** | **`78.52 tok/s`** (`1,147/1,120 MHz`, PR `#79`) | `<100 ms` | `4K` default |
| **Hardware Thermal-Soak / SDC Check** | `--check-hw 65` (or `--single-card [--gpu N] --bench-sdc 5 --check-hw-gb 4`) | *Zero model / Zero CUDA* | `12.0 GiB/GPU` (auto-step-down) | `34.8 TiB` HBM2 + `1.45 TiB` NVLink + `1,448` HMMA | Bit-52 FI self-test | Standalone |

---

## Main Recipe — Best Overall Results

**Recommended default for almost every workload:** `V100-FP6-Diamond` + lossless co-quantized `DFlash2` speculative decoding + `4096 MiB` NUMA Node-0 DDR4 Hybrid Unified Radix Cache (`--prefix-cache 4096`). Delivers **`~306–489 tok/s`**, **`43–52 ms` warm TTFT**, **`12.7 GiB/GPU`** peak VRAM, **zero accuracy loss** (100% bit-exact greedy parity vs `B=1`), and built-in **lossless `333`-tensor multimodal Vision** (`0 MiB` static ViT VRAM).

### 1. Start the Pure-NASM OpenAI HTTP/SSE Server

```bash
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond \
  --dflash2 ./Qwen3.8-27B-V100-FP6-Diamond/dflash2 \
  --frspec 1bit \
  --max-seq 8192 \
  --prefix-cache 4096 \
  --serve 127.0.0.1:8080
```

*(`--frspec 1bit` builds the lossless multilingual 1-bit FWHT `lm_head` shortlist in `~11.8 ms` at `+78 MiB/GPU`; substitute `--frspec 64k` or `--frspec 32k` if you prefer frequency shortlists. Increase `--max-seq` up to `262144` or `--prefix-cache` up to available DDR4, e.g. `8192` or `32768` MiB; add `--api-key <secret>` if binding beyond localhost.)*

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

#### Multi-Agent Prefix Policy, Host-RAM Admission & Prefill Coalescing

When serving concurrent agent bursts with `--serve` + `--prefix-cache`:

```bash
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond \
  --dflash2 ./Qwen3.8-27B-V100-FP6-Diamond/dflash2 \
  --frspec 64k --max-seq 32768 \
  --prefix-cache 4096 --pc-evict-only --pc-min-tokens 1024 \
  --host-reserve-mib 1536 \
  --serve 127.0.0.1:8080
```

- **`--pc-evict-only` & `--pc-min-tokens <N>`** (defaults: off, `1024`, valid `0..524288`): skips idle-slot release snapshots (`0 ms` save on sequential extending turns) and snapshots to DDR4 only when a diverging request evicts a slot holding `>= N` tokens, preserving bit-exact in-place extension and evicted-restore parity.
- **`--host-reserve-mib <MiB>`** (default `1536`, valid `0..65536`): reads `/proc/meminfo` at startup and rejects over-budget explicit `--prefix-cache` / `--embed-host` requests fail-closed before touching GPU VRAM (`0 MiB` allocated).
- **Smart auto `--embed-host` (override: `--no-embed-host`):** stays `100%` GPU-resident on default short-context runs (`11,812 MiB/GPU` plain / `12,668 MiB/GPU` with `DFlash2` at `4K`), auto-enabling NUMA host embeddings only when estimated VRAM exceeds `vram_total - 512 MiB` (`15,872 MiB` on `16,384 MiB` V100) and host RAM admission passes (e.g., `256K` `Q8` triggers at `est_vram=16,147 MiB` and lands at `14,911 MiB/GPU`).
- **Typed HTTP `400 context_over_budget`:** prompts exceeding `--max-seq` return OpenAI-formatted JSON `400` (`type: "context_over_budget"`, `code: "context_length_exceeded"`, plus integer `prompt_tokens`, `max_context_tokens`, `excess_tokens`, `active_slots`) without clobbering resident GPU slots.
- **Automatic in-flight prefill coalescing:** active whenever `--serve` + `--prefix-cache` are combined (bounded `16`-slot hold queue, disconnect pruning, `0` FD leak). On a Dual-V100 `N=4` `13K` (`13,075`-tok) shared-prefix burst, total wall time drops **`90.74 -> 24.53 s` (`3.70×` speedup; `TTFT p50` `56.30 -> 23.49 s` = `2.40×`, `p95` `86.96 -> 24.30 s` = `3.58×`, `12,968 / 13,075` cached tokens on followers, `4/4` exact parity)**, identical `N=2` prompts clamp cleanly to `len - 1` (`3,767 / 3,768` cached tokens), and interleaved ABBA solo non-overlapping requests (`3,743` tok) measure **`1,273.28 -> 1,272.79 ms` (`-0.039%`)**.

#### Proactive `32K` Context Compaction (Long-Horizon Terminal Agents)

Instead of letting multi-step shell/debugging transcripts grow linearly until they overflow `--max-seq` (or saturate prefill time on large build logs), trigger **proactive client-side summarization** once accumulated tokens cross a working threshold (for example, `32,000` tokens on Dual-V100 or `22,000–24,000` tokens on Single-V100 `16GB`), folding old turns into a concise structured handoff note while preserving the verbatim `system` prompt and the most recent turns. This mirrors long-horizon terminal-agent harness practice (e.g., Terminus-2 / [Terminal-RSI](https://arxiv.org/abs/2610.22192): proactive summarization at `32,000` tokens inside a `96,000`-token call cap, `8,192` max output tokens/turn, `T=0.60`, `top_p=0.95`, `enable_thinking=False`) and plays directly to `voltasm`'s fast `<= 32K` prefill, KV, and `--df2-retrieve 32k` sweet spot.

| Hardware Profile | Model | `--max-seq` | Proactive Compact At | Headroom Reserved (compaction + tool spike) | Notes |
|---|---|---:|---:|---:|---|
| **Dual `V100-16GB` (`TP=2`, recommended)** | `Diamond v2` | `65536` (`64K`) or `98304` (`96K`) | **`32,000` tok** | `33K–66K` tok | Pairs with `--dflash2 --df2-retrieve 32k --spec auto --sam-min-len 6` (covers the entire pre-compaction window) + `--prefix-cache 4096` |
| **Single `V100-16GB` (`TP=1`, compact)** | [`Diamond v3`](https://huggingface.co/MidhatN/Qwen3.8-27B-V100-Diamond-v3) | `32768` (`32K`) | **`22,000–24,000` tok** | `8K–10K` tok | `13,699 MiB` (`50.61 tok/s` pre-PR `#82`) with `--kv-k8v4` (`13,955 MiB` with default Q8 KV); solo `--serve` (supports Diamond safetensors `--dflash2 --frspec 1bit` in `TP=1` at **`242.88 tok/s`** [`55.75` `B=1`] on `4K` after PR `#82`; `--prefix-cache` remains `TP=2`-only) |
| **Dual `V100-16GB` (max burst window)** | `Diamond v2` | `262144` (`256K`) | **`229,376` tok** | `32,768` tok | Leaves the last `32K` tokens strictly for the compaction pass (`--kv-q8 --rope-fp64`, auto `--embed-host`) |

```bash
# Dual V100-16GB (TP=2, Diamond v2): 96K safety ceiling, steady-state <= 32K via compaction
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond \
  --dflash2 ./Qwen3.8-27B-V100-FP6-Diamond/dflash2 \
  --df2-retrieve 32k --spec auto --sam-min-len 6 \
  --frspec 64k --max-seq 98304 \
  --prefix-cache 4096 --pc-evict-only --pc-min-tokens 1024 \
  --model-id qwen3.8-27b-diamond \
  --serve 127.0.0.1:8080

# Single V100-16GB (TP=1, Diamond v3 compact text-only edition): 32K ceiling, compact at ~22K–24K
./voltasm -m ./Qwen3.8-27B-V100-Diamond-v3 \
  --single-card --embed-host --kv-k8v4 \
  --max-seq 32768 \
  --model-id qwen3.8-27b-diamond-v3 \
  --serve 127.0.0.1:8080
```

*(Note: `--kv-k8v4` auto-loads `kv_v_center.safetensors` when present in the model directory, and `--frspec 1bit` can substitute for `--frspec 64k` on Dual-V100 for lossless multilingual draft-head shortlists. Pass `--no-prefill-think` to default new chat calls out of `<think>`, or toggle per request via `chat_template_kwargs` below.)*

Minimal Python harness loop using `voltasm`'s exact `usage` counters (`prompt_tokens` + `completion_tokens`) for proactive compaction and typed HTTP `400 context_over_budget` (`error.excess_tokens`) as a fail-closed safety net:

```python
import openai

client = openai.OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="not-needed")
MODEL = "qwen3.8-27b-diamond"
COMPACT_AT = 32_000   # Use 22_000–24_000 on 1x V100-16GB (--max-seq 32768)
KEEP_RECENT = 4       # Recent user/assistant/tool messages kept verbatim
NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}  # Omit to allow <think>

COMPACT_PROMPT = (
    "Summarize the completed session state for continuation. Include only verified facts: "
    "(1) goal & constraints, (2) files inspected/edited with exact paths, "
    "(3) commands run and pass/fail outputs, (4) unresolved errors, (5) exact next action."
)

def compact_history(messages: list[dict]) -> list[dict]:
    """Keep messages[0] (system) byte-identical so Dual-V100 --prefix-cache reuses it."""
    system_msg = messages[0]
    body = messages[1:]
    if len(body) <= KEEP_RECENT:
        return messages
    older, recent = body[:-KEEP_RECENT], body[-KEEP_RECENT:]
    summary = client.chat.completions.create(
        model=MODEL,
        messages=[system_msg, *older, {"role": "user", "content": COMPACT_PROMPT}],
        max_tokens=2048,
        temperature=0.0,
        extra_body=NO_THINK,
    ).choices[0].message.content
    handoff = {"role": "user", "content": f"[Compacted session state]\n{summary}"}
    return [system_msg, handoff, *recent]

def agent_step(messages: list[dict], max_tokens: int = 8192) -> tuple[str, list[dict]]:
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            max_tokens=max_tokens,
            temperature=0.6,
            top_p=0.95,
            extra_body=NO_THINK,
        )
    except openai.BadRequestError as exc:
        err = exc.response.json().get("error", {})
        if err.get("type") != "context_over_budget":
            raise
        # Reactive fallback when a single oversized tool output exceeds --max-seq
        # (resident GPU slots remain intact). Truncate tail output using excess_tokens, then compact.
        excess_chars = max(1, int(err.get("excess_tokens", 2048))) * 4
        if len(messages) > 1 and isinstance(messages[-1].get("content"), str):
            tail = messages[-1]["content"]
            messages[-1]["content"] = tail[: max(512, len(tail) - excess_chars)] + "\n[...truncated]"
        messages = compact_history(messages)
        resp = client.chat.completions.create(
            model=MODEL, messages=messages, max_tokens=max_tokens,
            temperature=0.6, top_p=0.95, extra_body=NO_THINK,
        )

    reply = resp.choices[0].message.content or ""
    messages.append({"role": "assistant", "content": reply})
    # For stream=True, pass stream_options={"include_usage": True} and read chunk.usage on the final event.
    used = (resp.usage.prompt_tokens or 0) + (resp.usage.completion_tokens or 0)
    if used >= COMPACT_AT:
        messages = compact_history(messages)
    return reply, messages
```

- **Prefix-cache preservation (Dual-V100):** Keeping `messages[0]` (`system`) byte-identical before and after compaction preserves the shared system prefix in `--prefix-cache` so only the compacted handoff and recent turns prefill cold.
- **Avoid low hard turn caps:** In long-horizon terminal tasks, capping agents at `~60` turns routinely terminates solvable hard tasks mid-fix; bound execution by wall-clock timeout and proactive compaction instead (keeping `max_turns` generous, e.g. `200–500+`).
- **Low-latency action loops vs. deep planning:** Passing `chat_template_kwargs: {"enable_thinking": false}` instructs `voltasm`'s HTTP server to prefill an empty closed `<think>\n\n</think>\n\n` block for fast structured JSON/tool-call steps; omit it (or set `true`) on complex planning or root-cause analysis turns where `delta.reasoning_content` helps.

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

*VRAM tip:* `--embed-host` pins `embed_tokens` in NUMA Node-0 host RAM, freeing **`1.25 GiB/GPU`** of HBM2 for KV cache (also auto-enabled when estimated VRAM exceeds `vram_total - 512 MiB` unless `--no-embed-host` is passed). For precision-sensitive `<= 256K` workloads, add `--kv-fp16q` (`Q8_0_64` KV + `HMMA.884` FP16-Q FlashDecode, `42.7×` lower Layer-63 error).

#### Asymmetric `K8V4` KV Cache (`--kv-k8v4`, `-23.53%` KV VRAM vs `Q8_0_64`, Multi-Slot + URC `kv_mode=3`)

When you want higher key fidelity than `--kv-fp4-nope` while saving **`-23.53%`** KV cache VRAM (`832 B/tok/layer/GPU` vs `1,088 B` for `Q8_0_64`), pass **`--kv-k8v4`** (`Q8_0_64` on all `256` `K` channels + centered OCP `FP4-E2M1 g=32` on `V`, auto-loading `<model_dir>/kv_v_center.safetensors` [`32 KiB/GPU`]):

```bash
# Dual V100-16GB (TP=2) multi-slot concurrent server + K8V4 (-256 MiB/GPU @ U=4, 16K)
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond \
  --kv-k8v4 --max-seq 16384 \
  --dflash2 ./Qwen3.8-27B-V100-FP6-Diamond/dflash2 --frspec 1bit \
  --serve 127.0.0.1:8080 --serve-slots 4

# Dual V100-16GB (TP=2) K8V4 + DDR4 Hybrid URC kv_mode=3 (5.29x warm TTFT, cold==warm bit-exact)
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond \
  --kv-k8v4 --max-seq 16384 --prefix-cache 4096 \
  --dflash2 ./Qwen3.8-27B-V100-FP6-Diamond/dflash2 --frspec 1bit \
  --serve 127.0.0.1:8080

# Dual V100-16GB (TP=2): -1,024 MiB/GPU savings at 256K KV allocation (with optional --dflash2 & --attn-dlsa)
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond \
  --kv-k8v4 --max-seq 262144 --rope-fp64 --attn-dlsa \
  --dflash2 ./Qwen3.8-27B-V100-FP6-Diamond/dflash2 --frspec 1bit \
  --serve 127.0.0.1:8080

# Single V100-16GB (TP=1, Diamond v3): 32K context in 13,699 MiB (50.61 tok/s B=1)
./voltasm -m ./Qwen3.8-27B-V100-Diamond-v3 \
  --single-card --gpu 0 --embed-host --kv-k8v4 --max-seq 32768 \
  --serve 127.0.0.1:8080
```

- **Verified Dual-V100 measurements:**
  - Single-stream: `-32 MiB/GPU` at `4K` (`11,851` vs `11,883 MiB`, `75.14` vs `75.53 tok/s`), `-80 MiB/GPU` at `16K` (`12,009` vs `12,089 MiB`, `72.23` vs `72.80 tok/s`), and **`-1,024 MiB/GPU`** at `256K` allocation (`15,063` vs `16,087 MiB/GPU` with `DFlash2` + `D-LSA`; `4/4` needles recalled verbatim at `89,671` tokens).
  - Multi-slot & URC `kv_mode=3` (PRs `#74`, `#77`, `#78`, `#81`, `1,147/1,120 MHz`): `--serve-slots 4` `16K` saves exact **`-256 MiB/GPU`** (`13,889/13,887` vs `14,145/14,143 MiB`; greedy **`425.50 tok/s`**, mixed **`389.30 tok/s`** [`+15.67%` via PR `#81` parallel Top-20], Slot 0 bit-exact), `--bench-joint-spec 4 --kv-k8v4` hits **`533.06 tok/s`** (`4K`, `draft 2.235 ms`, `512/512 flush=4/4 PASS`), `--batch-max 16 --bench-batch --kv-k8v4` hits **`918.29 tok/s`** (`B=16`) / **`873.84`** (`Sarathi B=24`, `+24.55%` via PR `#81`) / **`18.09 ms`** (`TETRIS`, `100%` bit-exact), and `--prefix-cache 4096` (`kv_mode=K8V4`) hits **`5.29×` TTFT** (`764.94 -> 144.73 ms`, `2,225/2,259` cached, `cold == warm` bit-exact, `0` cross-user bleed).
- **Active scope (`engine/qwen38/main.asm`):** Supported across single-stream `B=1..8`, `--dflash2`, `--serve-slots 1..4`, `--batch-max 2..16`, `--bench-batch`, `--bench-joint-spec`, `--prefix-cache` (URC `kv_mode=3`), `--attn-dlsa`, and `--single-card`; fails closed at startup if combined with `--loop-adapter`, `--hgca`/`--bench-hgca`, `--df2-retrieve`, or conflicting KV flags (see `K11` in [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md)).

#### Far-Context `DFlash2` Retrieval (`--df2-retrieve [32k|16k|off]`) & Dynamic `EV-tau` Draft Width (`--ev-tau` / `--no-ev-tau`)

Standard `DFlash2` attends only to a `W=2048` sliding window. Add opt-in **`--df2-retrieve`** (default `off`; bare flag defaults to `32k`) to keep a Pre-RoPE symmetric `int8` Far-KV archive (`CHUNK=16`, `K=32`: `512` far + `1,536` recent = `2,048` draft attention tokens, **`0 B` extra pinned host RAM**, **`+88 MiB/GPU`** at `16k` / **`+174 MiB/GPU`** at `32k`):

```bash
# Far-KV passage retrieval (16k = +88 MiB/GPU, 32k = +174 MiB/GPU) + M8-SAM + default EV-tau
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond \
  --dflash2 ./Qwen3.8-27B-V100-FP6-Diamond/dflash2 \
  --df2-retrieve 32k --spec auto --sam-min-len 6 \
  --max-seq 32768 -p "Edit the target routine from FILE A:" -n 384

# Opt out of EV-tau dynamic draft width on --kv-q8 (default is ON)
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond \
  --dflash2 ./Qwen3.8-27B-V100-FP6-Diamond/dflash2 \
  --no-ev-tau --max-seq 16384 -p "Summarize the document:" -n 384
```

- **`--df2-retrieve` measured Dual-V100 `T=0` (`n=384`, `7.2K–11.0K` prompts vs `off`):**
  - `far_code_edit` (`8,465` tok): **`+35.6%`** (`223.78 -> 303.42` at `16k` / `303.53 tok/s` at `32k`); **`320.15 tok/s` (`+43.1%` vs stock `DFlash2`, `+5.8%` vs SAM-only `302.56`)** when combined with `--spec auto --sam-min-len 6`.
  - `far_doc_exact` (`8,914` tok): **`+42.2%`** (`238.27 -> 338.88` at `16k` / `338.73 tok/s` at `32k`).
  - `far_qa_11k` (`11,005` tok): **`+12.3%`** at `16k` (`198.70 -> 223.18 tok/s`; `+12.1%` at `32k`).
  - `far_doc_edit` (`8,941` tok): `+4.2%` at `16k` / `+1.8%` at `32k`.
  - **Overhead & unfavorable regime:** **`+1.04–1.17%`** prefill overhead (`+89–181 ms` on `7.2K–11.0K` prompts), and **`-2.6%`** decode (`164.39 -> 160.11` / `160.07 tok/s`) on unrelated novel generation (`far_novel`). Incompatible with `--bench-joint-spec` (rejected fail-closed at launch).
- **`--ev-tau` / `--no-ev-tau` (default ON for `--kv-q8`, `0 B` extra VRAM):** picks optimal verify width `B in {2..8}` (odd and even widths unlocked atop single-pass `HMMA.884` verify in PR `#70`) using distribution-only expectations (strictly lossless at `T > 0`; bit-exact greedy gated to `pos >= 2048` at `T = 0`). Automatically bypassed on `--kv-fp16q`, `--kv-fp4-nope`, `--kv-fp16`, `--loop-adapter`, `M8-SAM` steps, and plain `B=1` steps; active in both CLI and `--serve`.
  - **Measured Dual-V100 (`n=384`):** `11K` `T=0` **`+1.9–11.0%`** (`far_qa_11k` `+1.87%`, `11k_quote` `+3.07%`, `11k_code` `+4.65%`, `11k_story` `+10.99%`; short-context `T=0` `0.00%` / `-0.01%`); pooled `11K` stochastic (`6` runs / `2,298` tok per arm) `T=0.6` **`+8.64%`** (`145.80 -> 158.39 tok/s`) and `T=1.0` **`+12.69%`** (`134.80 -> 151.91 tok/s`); short-context `T=0.6` `+3.67%` and `T=1.0` `+4.98%`.
  - **Full stack on `far_qa_11k` (`T=0`):** `--spec auto --sam-min-len 6 --df2-retrieve 32k --ev-tau` reaches **`248.57 tok/s` (`+14.22%` vs `217.63` stock `DFlash2`, `384/384` token-ID exact across all 4 arms)** (`--no-ev-tau` stays `246.16 tok/s`, `+13.11%`).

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

`voltasm` implements native stochastic sampling (`--temp`, `--top-p`, `--top-k`, `--presence-penalty`, `--seed`) with **lossless probabilistic `DFlash2` rejection sampling** (exact target distribution; `--temp 0` uses the deterministic greedy fast path). On default `--kv-q8`, lossless **`--ev-tau`** runs automatically at `T > 0` (`+8.64%` at `T=0.6` and `+12.69%` at `T=1.0` pooled across `11K` prompts; disable with `--no-ev-tau`). `--spec auto` (and `--sam`) also run losslessly at `T > 0` (and with `--presence-penalty`) via exact point-mass `M8-SAM` proposals (`q_j(x_j) = 1.0`, `0 B` extra VRAM) — useful on `> 2K` prompts with verbatim recall or edits beyond `DFlash2`'s `W=2048` sliding window (`+23.7%` to `+53.9%` mean decode at `T=0.6` and `+50.7%` at `T=1.0` on `~8.5K–8.9K` prompts; neutral on fresh math).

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

### 6. Concurrent Multi-Slot Serving (`--serve-slots 4`), Multi-User Batching (`B=16`) & Ops QA Gate

#### Live Concurrent Multi-Slot OpenAI Server (`--serve-slots 2..4`, Greedy & Mixed Sampled `T > 0`)

Opt-in **`--serve-slots <2..4>`** packs up to `U = 4` concurrent HTTP/SSE requests (`R = 4` tokens/slot, `B_tot = 16`) into the live non-blocking `epoll` server (`0 B` extra VRAM for mixed sampling via per-slot `Pr7RngState` + presence bitsets and PR `#81`'s `34.2×`-faster 2-stage parallel `k_top20_batch_sm70`; multimodal `image_url` requests drain cleanly to the lossless single-slot handler):

```bash
# Live concurrent 4-slot OpenAI SSE server (handles greedy T=0 and sampled T>0 concurrently)
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond \
  --dflash2 ./Qwen3.8-27B-V100-FP6-Diamond/dflash2 \
  --frspec 1bit --max-seq 8192 \
  --serve 127.0.0.1:8080 --serve-slots 4
```

- **Verified Dual-V100 live SSE (`Diamond v2`, `1,147/1,120 MHz`, `16K` ctx, `4 × 128 = 512` completion tokens, `14,145 / 14,143 MiB` `Q8`, `13,889 / 13,887 MiB` `K8V4`):**
  - **All-greedy (`4× T=0`):** **`424.51 tok/s`** `Q8` (`235.02 ms` mean TTFT) / **`425.50 tok/s`** `K8V4` (`235.74 ms` mean TTFT) on `ee7018e` (`4/4` bit-exact; `428.31 tok/s` at `1,147/1,174 MHz` `4K` on `5eb213a`).
  - **Mixed greedy + sampled (`1× T=0 + 3× T=0.7, top_p=0.95, top_k=20, presence_penalty=0.5`):** **`422.23 tok/s`** `Q8` (**`+15.64%`** over `v0.3` `365.13 tok/s`, `237.80 ms` mean TTFT) and **`389.30 tok/s`** `K8V4` (**`+15.67%`** over `v0.3` `336.57 tok/s`), with Slot 0 (`T=0`) matching all-greedy bit-exact (`4/4`).

#### Continuous Batching (`B=16` / Sarathi), `--bench-joint-spec` & Ops QA Gate

Volta `BN=16/32` Tensor Core kernels (including PR `#72`'s fused 3-way `V100-FP6` ATT `Q/K/V` `BN=16` kernel, PR `#77`'s batched multi-slot `K8V4` full-attention kernels, PR `#78`'s `regs<=64` 4-CTA/SM FFN SwiGLU + pipelined GDN multi-slot v2, and PR `#81`'s pipelined double-buffered `BN=32` `V100-FP6` suite + fused `BN=32` FFN SwiGLU + 3-way multi-proj) scale continuous batching and Sarathi chunked prefill + decode piggybacking at `1,147/1,120 MHz` to **`918.47 tok/s`** (`Q8`) / **`918.29 tok/s`** (`K8V4`) aggregate at `B=16` (`17.42–17.43 ms/step`, `16/16` bit-exact; `B=8` `514.3` / `515.3 tok/s`, **Sarathi `B=24` `890.57` `Q8` [`26.95 ms`, `+26.22%`] / `873.84 tok/s` `K8V4` [`27.47 ms`, `+24.55%`]**, `TETRIS` `17.95 ms`, `ReplaySSM` `0.48 ms`):

```bash
# Benchmark continuous batching (B=1..16 + Sarathi + TETRIS + ReplaySSM)
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond \
  --dflash2 ./Qwen3.8-27B-V100-FP6-Diamond/dflash2 \
  --batch-max 16 --bench-batch

# Multi-slot joint speculative verify benchmark (U in 2..4, R=8/5/4, 455.45 Q8 / 533.06 K8V4 tok/s @ U=4)
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond \
  --dflash2 ./Qwen3.8-27B-V100-FP6-Diamond/dflash2 --frspec 1bit \
  --bench-joint-spec 4 -n 128

# Run operational preflight, live SSE probe & joint multi-metric regression gate
python3 tools/v100_ops_qa_gate.py preflight --expected-sm-clock 1530
python3 tools/v100_ops_qa_gate.py sse-gap-probe \
  --url http://127.0.0.1:8080/v1/chat/completions \
  --model qwen3.8-27b --max-tokens 64
python3 tools/v100_ops_qa_gate.py multi-gate \
  --baseline base_metrics.json --candidate cand_metrics.json \
  --noise-floor-pct 1.5 --max-regression-pct 2.0 \
  --require-greedy-exact --out gate_report.json
```

- **`--bench-joint-spec [2..4]`:** Packs `U=2 / 3 / 4` active speculative slots (`R=8 / 5 / 4`, extra slab `44 / 86 / 128 MiB/GPU`, includes batched `--rope-fp64` fix for `L > 4096`) into the `BN=16` `HMMA.884` tile (and `BN=32` v2 draft kernels in PR `#81`). Measured Dual-V100 (`Diamond v2`, `1,147/1,120 MHz`, `U=4, R=4, n=128`, `--frspec 1bit`): **`455.45 tok/s`** (`Q8`, `draft=2.165 ms` `-9.41%`, `verify=15.825 ms`, `13,322 / 13,320 MiB`) and **`533.06 tok/s`** (`--kv-k8v4`, `draft=2.235 ms` `-11.13%`, `verify=16.090 ms`, `13,258 / 13,256 MiB`, both `parity=512/512, flush=4/4 PASS` on `ee7018e`). Fails closed on VRAM admission overflow or `--df2-retrieve`.
- **`multi-gate`** exits `0` (`KEEP`), `1` (`REJECT_REGRESSION`, including `greedy_exact=false` or `vram_delta_mib` cap violations), `2` (`NOISE_REJECT`, max gain `< --noise-floor-pct`), or `3` (`INVALID_INPUT` on malformed/NaN/zero-baseline JSON).

*(See [`tools/v100_ops_qa_gate.py`](../tools/v100_ops_qa_gate.py) for `kld-selfconsistency`, `hf-audit`, and the offline `quantum-sim` proportional-fair scheduler simulator.)*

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

# Zero-CUDA, zero-model pure-ASM hardware thermal soak & SDC check (PR #75)
# Dual-V100 (TP=2): 12 GiB/GPU HBM2 + bidirectional NVLink P2P + HMMA.884 + bit-52 FI self-test
./voltasm --check-hw 65

# Single-card standalone hardware SDC check (GPU 0 default, or pick --gpu N & --check-hw-gb 1..14)
./voltasm --single-card --check-hw 5
./voltasm --single-card --gpu 1 --bench-sdc 5 --check-hw-gb 4

# Live 6-suite Dual-V100 SM70 silicon self-test (all 7 extension kernels)
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond --bench-v100

# Verify checkpoint SHA-256 integrity inside a clean subshell
(cd ./Qwen3.8-27B-V100-FP6-Diamond && sha256sum -c SHA256SUMS)
```

- **`--check-hw [sec]` / `--bench-sdc [sec]` (PR `#75`, `ee3ed4e`):** Runs standalone with zero `-m <model>` and zero CUDA toolkit (`sec in 1..86400`, default `60`; `--check-hw-gb 1..14`, default `12` with automatic step-down). Runs a mandatory fail-closed bit-52 (`0x0010000000000000`) HBM2 fault-injection self-test and `HMMA.884` golden digest (`0x2d59a676acac99a8`) check before sustained thermal soaking. Verified live on Dual-V100 (`65 s`, `12.0 GiB/GPU`): **`GPU0=17,376.0 GiB`**, **`GPU1=17,376.0 GiB`**, **`NVLink=1,448.0 GiB`**, **`HMMA=1,448 waves`**, **`errors=0` (`rc=0`)**; single-card `5 s` GPU 0 (`1,632.0 GiB`, `136` waves, `errors=0`) and GPU 1 `4 GiB` (`752.0 GiB`, `188` waves, `errors=0`).

---

### 10. Single-Card `TP=1` `DFlash2`, Mind-Git Rollback Vault (`TP=2` & `TP=1`) & Peer Speculative SASS

#### Single-Card `1× V100-16GB` Lossless `DFlash2` (`--single-card --dflash2 --frspec 1bit`, PRs `#69` & `#82`)

Run `Qwen3.8-27B` + co-quantized 5-layer `V100-FP6` `DFlash2` completely on **one** `16 GiB` Tesla V100 (`0 MiB` touched on peer GPUs) at **`242.88 tok/s`** mean (`244.12 tok/s` peak, `tau = 5.52`, `draft = 2.625 ms/step`, `verify = 20.040 ms/step`, `14,789 / 0 MiB` w/ `--embed-host` or `15,435 / 0 MiB` default, **`4.36×`** over `55.75 tok/s` single-card `B=1` / **`4.76×`** over `v0.1` `S1`, **`128/128` bit-exact** `0`-ULP vs `TP=2`; coding prompt `137.08 tok/s` at `tau = 3.10`):

```bash
# Single V100-16GB (TP=1): Diamond v3 + lossless DFlash2 + 1-bit FWHT lm_head (14,789 / 0 MiB)
./voltasm -m ./Qwen3.8-27B-V100-Diamond-v3 \
  --single-card --gpu 0 --kv-q8 --embed-host \
  --dflash2 ./Qwen3.8-27B-V100-Diamond-v3/dflash2 --frspec 1bit \
  -p "The capital of France is" -n 128

# Solo OpenAI HTTP/SSE server on a single V100-16GB with DFlash2
./voltasm -m ./Qwen3.8-27B-V100-Diamond-v3 \
  --single-card --gpu 0 --kv-q8 --embed-host \
  --dflash2 ./Qwen3.8-27B-V100-Diamond-v3/dflash2 --frspec 1bit \
  --serve 127.0.0.1:8080
```

*(Single-card `DFlash2` requires a Diamond safetensors drafter directory/file and is incompatible with `--spec-sass`, `--df2-retrieve`, or GGUF drafters; omit `--dflash2` for minimal `12,994 MiB` `B=1` footprint.)*

#### Mind-Git Rollback Vault (`--nvlink-vault 8`) in Both `TP=2` & `TP=1`

`--nvlink-vault [1..64]` (`0%` SM usage via dedicated `NVC3B5` Async Copy Engines) supports **both** hardware topologies:

- **Dual `2× V100` `TP=2` (default, PR `#66`):** Rank-parallel local HBM2 D2D vault across both GPUs (`78 MiB/GPU/slot` `GDN_ONLY`, `512 MiB/GPU` fail-closed reserve, flushes pending `DFlash2` Mechanism-D deltas before save, dual-rank L1D invalidation on restore). Verified live on `Diamond v2` (`8` slots, `12,436 / 12,436 MiB` peak VRAM): **`save=466 µs` (`349.7 GB/s`), `restore=474 µs` (`343.8 GB/s`)**, **`16/16 EXACT`** (`0x840ac94376125a9e`). Add `--nvlink-vault-full` to also snapshot active `[0..pos)` KV via 2D pitch DMA.
- **Single-Card `TP=1` + Peer GPU 1 (`--single-card`):** Borrows idle peer `GPU 1` HBM2 over NVLink 2.0 at `144 GB/s` (`1.14 ms` rollback snapshots), while `--spec-sass` uses `GPU 1`'s SMs for shadow judging and SM70 SASS autotuning (`0 MiB` duplicate weights via `GPU_ALLOC_PEER`; plain `--single-card` without `--nvlink-vault`/`--spec-sass` leaves GPU 1 at `0 MiB`).

```bash
# TP=2 Dual-V100 rank-parallel local HBM2 Mind-Git rollback self-test (8 slots, 466/474 us, 16/16 EXACT)
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond --nvlink-vault 8 --bench-nvlink-vault

# TP=2 Dual-V100 full GDN + active KV rollback vault self-test
./voltasm -m ./Qwen3.8-27B-V100-FP6-Diamond --nvlink-vault 8 --nvlink-vault-full --bench-nvlink-vault
```

#### NVLink Peer Speculative SASS (`--single-card` `TP=1` + Peer GPU 1)

- **Thermal guard:** Pauses background GPU 1 search in `250 ms` quanta when hwmon reports GPU 0 >= `58 C` or GPU 1 >= `68 C` (always monitor external `nvidia-smi` telemetry when hwmon is unavailable, and keep sustained GPU 0 temps well under safe blower limits). Use `--spec-sass-duty 10..100` (default `50%`) to bound peer duty cycle.
- **Safety gates:** Every candidate passes the pure-NASM SM70 legality verifier (`ssv_verify_pair`), first-time M3/M4 `SYS_fork` isolation check, 6-round interleaved ABBA 4-word hardware-timestamp gate (`gain_bps >= --spec-sass-min-gain` AND `>= 3x` measured paired A/A noise floor), and strict `0`-ULP + IEEE-754 nonfinite (`NaN`/`±Inf`) bitwise comparison (`ssj_k_cmp_u32_sm70`) executed after every `(A1, B1)` and `(B2, A2)` ABBA pair (12 fail-fast checks per evaluation). Before any live GPU 0 QMD hot-swap, a Mind-Git snapshot is saved; any asynchronous shadow mismatch or nonfinite output bans the candidate SHA-256 (256-entry ring), reverts `dw48..dw49` to immutable `G_PROG_VA`, restores the vault slot over NVLink, and replays deterministically.

```bash
# Live speculative SASS evolution with automatic Mind-Git rollback snapshots (defaults to 8 slots)
./voltasm -m ./Qwen3.8-27B-V100-Diamond-v3 --single-card --nvlink-vault 8 \
  --spec-sass --spec-sass-min-gain 50 --spec-sass-duty 50 \
  --spec-sass-judge-rate 1 --spec-sass-strict-sse \
  -p "Explain Volta scoreboard barriers and L0 instruction cache tiling." -n 256

# Deterministic M5 strip_lds_wait fault-injection rollback drill at decode step 4
./voltasm -m ./Qwen3.8-27B-V100-Diamond-v3 --single-card --nvlink-vault 8 \
  --spec-sass --spec-sass-fault-step 4 \
  -p "The capital of France is" -n 32

# Deterministic silicon self-test (Golden ref + clean shadow judge + M5 fault/rollback + ABBA bench)
./voltasm -m ./Qwen3.8-27B-V100-Diamond-v3 --single-card --bench-spec-sass

# Offline .spatch binary autotuner (writes 128 B "SPAT" v1 header + SM70 payload on verified win)
./voltasm -m ./Qwen3.8-27B-V100-Diamond-v3 --single-card \
  --spec-sass-tune ./best_sm70.spatch --spec-sass-min-gain 50 --spec-sass-duty 50
```

See [`BENCHMARKS.md`](BENCHMARKS.md) for full throughput & quality tables, [`TESTS.md`](TESTS.md) for CPU/oracle/silicon verification tiers, and [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md) for hardware caveats and rejected negative results.
