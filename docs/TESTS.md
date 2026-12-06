# Testing & Verification Matrix

`voltasm` separates verification into three explicit tiers:
1. **Tier 1 — Zero-CUDA CPU CI** (runs on every push in GitHub Actions `ubuntu-24.04` in `~2–3 min`)
2. **Tier 2 — Optional CUDA `12.x` Independent Differential Oracle** (CPU-only, requires CUDA `12.x` `nvdisasm`)
3. **Tier 3 — Dual Tesla V100 (`GV100` / `SM70`) & `A100-40GB` (`SM80`) Silicon Verification**

---

## Tier 1 — Zero-CUDA CPU CI (`make all prof examples verify-static test emu-ci audit-cpu hygiene`)

| Suite / Command | Scope | Pass Criterion |
|---|---|---|
| `make all prof examples` | Assembles all engine NASM files + `2` bare-metal examples (`-Werror`) and links `./voltasm` (`2,372,536 B`), `build/voltasm-prof` (`2,380,248 B`), `build/test_hello` (`18,784 B`), `build/test_nvlink` (`18,848 B`) | `0` warnings, `0` link errors |
| `make verify-static` (`tests/verify_static_elf.sh`) | Inspects all `4` ELFs with `file` and `readelf` + invokes `./voltasm --help` | `ELF64 x86-64`, statically linked, stripped, `0` `PT_INTERP`, `0` `PT_DYNAMIC`, `GNU_STACK RW`, non-empty `.rodata`, `./voltasm --help` exits `0` |
| `tests/test_toolchain.py` (`18` tests) | 128-bit golden words, labels, FP32 hex bit-patterns, memory offsets, `SM70`/`SM86` arch gates & targeted arch-mismatch error message, aliased `k_*` symbol deduplication in `images.py`, Volta FP64 + `F2I.TRUNC.NTZ` + `CS2R` + `STG.E.128.STRONG.SYS` round-trip, control round-trip, malformed input rejection, CLI round-trip, XU barrier reuse, CFG merge/back-edge, LSU RAW/WAR, Volta `.64.SYS`/`.128.SYS` bundle alignment & `HMMA.884` latency, tensor latency & bank notes | `17` passed + `1` skipped (`test_nvidia_every_form` when `NVDISASM` unset) |
| `tests/test_auditors_sm70.py` (`29` tests) | **Synthetic negative & boundary tests** proving `--disasm builtin` catches every fault in `audit_sass_sm70.py` (illegal opcode, `stall>=12 && yield=0`, `HADD2.F32 <8c`, `IADD3->FP32 <5c`, `IMAD.WIDE->LDG/STG <4c`, adjacent `LDG/LDS(wr<6,stall<2)->HADD2.F32/HFMA2/HMUL2` wait hazard, straight-line, loop & `FRND.F64`/`DMUL`/`DADD`/`DFMA`/`POPC` XU barrier reuse, linked `.rodata` mismatch) and `check_raw_sm70.py` (`<4c` ALU, `<6c` cross-pipe/MIO/SHFL, `<9c` `HADD2.F32` & FP64 `DMUL`/`DADD` incl. upper reg, `<12c` pred->BRA, `<6c` pred->SEL, back-edge RAW, `LDG`/`LDS`/`STG`/`STS`/`STG.E.128.STRONG.SYS` WAR), `--disasm auto` & mock-`nvdisasm` backend tests, non-executable `NVDISASM` fail-closed tests, unstripped ELF rejection, and SM70 example checks | `29 / 29` passed |
| `tests/test_engine_runtime.py` (`4` tests) | **Non-truncating BPE tokenizer test** (assembles & executes real `engine/runtime/tokenizer.asm` on `12,000 B -> 3,000` merged tokens, overflow-clamping with `0xDEADBEEF` canary, zero-len/zero-cap edge cases, `MAX_PROMPT_TOKENS == 262144`), `./voltasm` static-ELF & `-h`/`--help`/no-args CLI test, and full **`183`-kernel (`129,328`-slot) round-trip + 3-auditor `.rodata` integrity test** | `4 / 4` passed |
| `tests/test_loop_runtime.py` (`5` tests) | Pure-NASM x86-64 static ELF harnesses (`nasm` + `ld -static`, zero `gcc`) testing `loop_runtime.inc`: token-ID `<think>`-only tracker immune to quoted `"</think>"` & `LoopCD` `omega`, `.dloop` v3 96B header parser & bad-magic/truncation rejection, virtual GDN/KV slot routing & `CHASE`, `EchoLock` & `Riccati` damping, `TreeWY` topological/cyclic checks, `DeepConf` & self-certainty, plus `./voltasm --help` & CLI bounds | `5 / 5` passed |
| `tests/test_diamond_loop.py` (`8` tests) | Python tooling suite for `tools/diamond_loop/`: sandboxed `ParallelTreeVerifier` (pass/fail/timeout/AST-reject/math/batch), `InMemoryACEPlaybook` & `ACEGEPARunner` feedback retry + zero ground-truth leakage guard, `OPSDGSPORecipeConfig` validation + dual package/script imports, plus `sass_evo_sm70` DAG checks (`numpy`) & `LoopAdapterBundle` `.dloop` v3 PyTorch parity (`numpy` + `torch`, auto-enabled when installed) | `6/6` stdlib CI (`7/8` with `numpy`, `8/8` with `numpy` + PyTorch) |
| `tests/test_serve_scale_runtime.py` (`10` tests) | **Executable CPU runtime tests:** live loopback TCP server test for `http_openai.inc` (`.text = 16,308 B < 16 KiB`, `/health`, `/v1/models`, auth `401`, `400`/`404`/`405`, CORS, streaming SSE `<think>` + `<tool_call>` + `cached_tokens` + multimodal `<image>` + `stop` usage preservation), sticky GPU-timeout poison flag failing closed with HTTP `503`, `serve_runtime.inc` strict RFC-8259 XML->JSON tool translation, truncated PPM crop bounds safety (`0` `SIGBUS`/`SIGSEGV`) + negative bbox clamp, strict `messages[].content[]` `image_url` JSON walk, `prefix_cache_x86.inc` COW/salt/`rope_delta`/`PFX_SLF_DMA_INFLIGHT` 4-path eviction guard, Vision SHA-256 geometry mix + smart-resize cap (`vis_smart_resize(3200, 16) <= 65536`), Vision GGUF/safetensors metadata & tensor-shape + per-slot completeness validation, chunked Vision DMA error propagation without cache poisoning, `hgca_avx2.inc` single-pass & 2-shard LSE merge `< 1e-4` vs FP64 on `L=131` with `1000.0` RoPE scales, `parallel_batch_runtime.inc` `B=16` & `BN1/16/32` scheduling, and strict CLI validation (`Usage:` + `rc=1`) incl. removed `--vision-resident` rejection | `10 / 10` passed |
| `tests/test_emu_sm70.py` (`21` tests) | **Zero-GPU Volta `SM70` functional 32-lane warp emulator oracle:** executes all `3` `.sass` examples (`hello.sass`, `hmma_884_sm70.sass`, `nvlink_add1_sm70.sass`) and `5` real NASM-assembled ELF `.rodata` production kernels (`k_mrope_3d_interleaved_sm70`, `k_rmsnorm_swiglu_heads_f16_q38`, `k_vit_bias_gelu_tanh_sm70`, `k_gemm_f16_64x64_sm70`, `k_dq_q4_k_f16`) with `check_scoreboard=True`, independently decodes and cross-verifies control words, guards, opcodes, operands, and `-`/`|` modifiers across all **`183` kernels / `129,328` instruction slots** + all `168` `SM70` ISA forms against `toolchain/codec.py` with `0` diffs, and exercises FP64/FP16x2/directed `F2F.F16.F32`/HMMA/ITS/32-bank SMEM conflict, `RZ` wide stores, bundle bounds, and uninit/OOB/alignment/deadlock/scoreboard safety traps | `21 / 21` passed (`0` skipped) |
| `tests/test_qmd_ampere.py` (`19` tests) | **Ampere `SM80`/`SM86`/`SM87` QMD v3.00 & Volta `SM70` QMD v2.02 validator:** zero-bit-overlap verification across `V03_FIELDS` and `V02_FIELDS`, bit-exact `NVC7C0_QMDV03_00` and `NVC3C0_QMDV02_02` pack/unpack parity against `engine/driver/nvrm_consts.inc`, hardware `reg_count >= max_gpr + 3` guard, `gv100_get_hw_smem_sizes` `(kb//4)+1` carveout encoder & `min<=target<=max` validation, zero-stall `release0` 16B PTIMER + `release1` semaphore ring parser, `warp_esr[15:0]` integer enum decoder, minimal NVK `0xC7C0` pushbuffer emitter/decoder, negative-VA/range traps, and 100-case randomized round-trip fuzzing | `19 / 19` passed (`0` skipped) |
| `tests/test_sandbox_guard.py` (`13` tests) | **Live Linux worker isolation & fault containment suite:** generation-pinned `{pid, pidfd, boot_uuid, starttime}` ownership registry, hijack rejection, crash hot-swap & orphan SHM reclamation (with registry counter tracking), PID-reuse immunity, registry DoS caps, 72-thread contention-tested circuit-breaker health pool, strict `cap_policy.json` schema validation, live `PR_SET_NO_NEW_PRIVS`, `RLIMIT_*`, environment scrubbing, executable SHA-256 pinning, live Linux Landlock LSM denial (including symlink escape), and zero-leak timeout termination | `13 / 13` passed (`0` skipped) |
| `tests/test_sampler_x86.py` (`11` tests) | Pure-NASM x86-64 shared-object (`nasm` + `ld -shared`, zero `gcc`) tests for `sampler_x86.inc`: `SplitMix64`->`xorshift128+` determinism & uniformity, `temp==0` greedy tie-break, `top_k` / `top_p` truncation, `presence_penalty` 256K bitset, NaN/Inf/subnormal safety, and Monte Carlo unbiasedness of lossless probabilistic `DFlash2` rejection sampling (`p == q` 100% accept, `p != q` exact target distribution) | `11 / 11` passed (`0` skipped) |
| `tests/test_v100_ext_upgrades.py` (`18` tests) | Pure-NASM x86-64 (`nasm` + `ld -shared`) & SM70 SASS triple-auditor tests covering `urc_df2_ring.inc` (snapshot/restore/wrap/corrupt-magic/inflight guards), `serve_async_ttft.inc` (64-tok split, non-blocking poll, fence & eviction safety), `frspec_special_pin.inc` (`248044..248076` rank>=32K pinning), `fast_divmod_x86.inc`, `tools/vfp6_v2_codec.py` (`0x4800` scale-shifted codec), `tools/v100_ops_qa_gate.py` (preflight, KLD, SSE gap probe, HF audit), and all `7` SM70 kernels in `kernels_v100_ext_sm70.asm` | `18 / 18` passed (`0` skipped) |
| `tests/test_kv_value_centering.py` (`4` tests) | Full `emu_sm70` `split_k=3` (`B=2`, gated & ungated) `k_pr7_kv_pack_fp4_nope_sm70` + `k_pr7_flash_decode_q8rope_fp4nope_sm70` + `k_flash_decode_q8_0_64_red_sm70` proof (`v - mu` pack, single `+mu` strictly after `1/l` and before `sigmoid(gate)`, `> +15 dB` large-mean SQNR gain, bit-exact `mu_ptr == 0` identity), pure-NASM static ELF tests for `st_parse_kv_v_center_file` (TP=2 slice, FNV-1a salt hash, `20` atomic negative cases incl. `ENOENT`, dir, truncation, overflow, wrong key/dtype/shape/offsets, NaN/Inf), and `gpu_fill_qmd_base` 256B `shmem` rounding test | `4 / 4` passed (`0` skipped) |
| `make emu-ci` (`86` tests) | Runs `test_emu_sm70.py`, `test_qmd_ampere.py`, `test_sandbox_guard.py`, `test_sampler_x86.py`, `test_v100_ext_upgrades.py`, and `test_kv_value_centering.py` under `python3 -B -W error` on CPU-only Linux CI | `86 / 86` passed, `0` skipped, `0` warnings |
| `examples/*.sass` CLI round-trips | `sass.py asm` + `dis` + `verify` on `examples/hello.sass` (`SM86`, `8` slots), `examples/nvlink_add1_sm70.sass` (`SM70`, `20` slots), and `examples/hmma_884_sm70.sass` (`SM70`, `20` slots) | `0` errors, `0` warnings, `0` notes |
| `tests/check_provenance.py` | Validates `toolchain/PROVENANCE.json` against `toolchain/isa.py` (SHA-256 + `168` SM70 / `198` total forms), all `29` kernel `.asm` modules (`183` `global k_*`), and built `build/kernels_all_q38.o` (`129,328` slots, `2,069,248 B` `.rodata`, exact `.rodata` SHA-256) | Exact match across all hashes and counts |
| `make audit-cpu` | Runs `sass.py verify --arch SM70`, `audit_sass_sm70.py --disasm builtin`, and `check_raw_sm70.py --disasm builtin` over all `183` kernels / `129,328` slots | **`129,328 / 129,328`** bit-exact round-trip, **`0` errors** across all 3 auditors |
| `make hygiene` (`tests/check_hygiene.py`) | Checks sole MIT `LICENSE` (`Midhat Nashar`), `THIRD_PARTY_LICENSES.md`, `NOTICE` (`alesha-pro/llm.asm @ cb3d23c`), zero private IPs / local paths / secrets, zero CRLF, zero opaque roadmap labels or banned strings in docs, and validates every relative doc link | `0` hygiene violations |

---

## Tier 2 — Optional CUDA `12.x` Independent Differential Oracle

When a CUDA `12.x` `nvdisasm` binary (for example CUDA `12.9.2`) is available:

```bash
# Exercises test_nvidia_every_form across all 198 ISA forms -> 18/18 toolchain tests (160/160 total w/ numpy + PyTorch, 158/160 stdlib w/ nvdisasm; 157/160 zero-CUDA stdlib CI)
NVDISASM=/usr/local/cuda-12.9/bin/nvdisasm make test

# Byte-exact nvdisasm -b SM70 -hex differential check + independent nvdisasm audit across all 129,328 slots
NVDISASM=/usr/local/cuda-12.9/bin/nvdisasm make audit
```

Both `audit_sass_sm70.py --disasm nvdisasm` and `check_raw_sm70.py --disasm nvdisasm` fail
closed if `NVDISASM` / `nvdisasm` is missing.

---

## Tier 3 — Dual Tesla V100 (`SM70`) & `A100-40GB` (`SM80`) Silicon Verification

On a Dual Tesla V100-SXM2-16GB host with proprietary NVIDIA `580.x` drivers:

1. **Bare-metal NVRM & NVLink smoke tests:** `./build/test_hello` (1-GPU DMA + `DEPENDENT_QMD`)
   and `./build/test_nvlink` (Dual-V100 NVLink 2.0 P2P & coherent AllReduce).
2. **Exact greedy lossless text parity:** `128/128` bit-exact parity (`B=1 == DFlash2 == --frspec
   32k|64k|off == --spec auto`) on both `V100-FP6-Diamond` and `UD-Q5_K_M.gguf`, `256K` needle
   recall (`63194`), and `0` differing bits across `156.9 MiB` binary GDN state (`--dump-state`).
3. **Live 4-pillar Pure-SASS Vision verification:** Golden `256×256` (`0` NaN/Inf, `0.0306%` rel L2
   vs FP32 reference, `0.9999997839` cosine similarity between Diamond native `visual.*` and
   `mmproj-F16.gguf`), verbatim `576×576` OCR (`81/81` bit-exact `B=1 == DFlash2`), `1080p`
   (`96/96` bit-exact across `4K`, `--rope-fp64`, `8K`, `DFlash2 8K`, `DFlash2 256K`), `4K`
   automatic downscale, `0.00 ms` warm `SHA-256` cache hit, and simultaneous `75 KB` prompt needle
   + visual OCR (`12,765` tokens).
4. **Live OpenAI `--serve`, Hybrid URC, Continuous Batching, `HGCA-Exact` & Vision Hardening:**
   - End-to-end live HTTP/1.1 + SSE serving on BOTH `V100-FP6-Diamond + dflash2/` and Unsloth `UD-Q5_K_M.gguf + mmproj-F16.gguf + DFlash2-Q8_0.gguf`: `/health`, `/v1/models`, streaming `delta.reasoning_content` (0 `<think>` leak), Hermes multi-turn `delta.tool_calls` + warm DDR4 URC hit (`89.8%` / `91.4%` cached tokens, `26.7–27.2 ms` overlapped `NVC3B5` restore), `image_url` OCR (`847291`, `def fib(n)`, `1379`) + repeat `0.00 ms` SHA-256 hit + agentic `crop_zoom` ROI (`350 -> 166` tokens), and clean `SIGTERM` (`rc=0`, GPUs back to `0% / 0 MiB`).
   - Continuous batching `--bench-batch` (`B=1,2,4,8,16` up to `543.19 tok/s`, `16/16` bit-exact; Sarathi `543.11 tok/s`, `8/8` bit-exact; uneven `TETRIS` `4/4` bit-exact; `ReplaySSM` `0.49 ms`, `1/1` bit-exact), `--bench-hgca` (live Layer-63 `Q8_0_64` parity + `30.81 GB/s` 36C DDR4 bandwidth), `--tp-asym auto` (`ratio = 1.00 < 1.030`), non-vision GGUF rejection (`rc=1`), SHA-256 geometry mix (`250x260` vs `260x250` `hits=0/2`), unwritable `--dump-vision-emb` rejection (`rc=1`), `voltasm-prof --image ... -n 0` clean profile, and idle-GPU symmetric `ABBA` zero-regression (`0.0%` delta, `128/128` bit-exact across Diamond & Unsloth).
5. **Live Serving, Sampling & SM70 Microarch Verification (`--bench-v100`, `tools/v100_ops_qa_gate.py`):**
   - `tools/v100_ops_qa_gate.py preflight --expected-sm-clock 1530` idle-hardware gate (`0%` util, `0 MiB`, `performance` governor, `0` ECC errors).
   - `--bench-v100`: live Dual-V100 self-test passing all `6/6` suites across all `7/7` new SM70 kernels (`FMNMX` tap clamp, `FastDivmod`, `0x4800` v2 unpack, `top20_merge`, `FP16-Q` FlashDecode, `FP4-NoPE` KV pack & FlashDecode).
   - Live `--serve --dflash2 --prefix-cache 4096`: warm URC multi-turn hits stay on `DFlash2` (`244–393 tok/s`, `3.3×–5.2×` over `75 tok/s` `B=1` fallback, `96/96` bit-exact on `512`-aligned checkpoints), `sse-gap-probe` passes (`0.015 ms` `[DONE]` tail, `0` violations), probabilistic `DFlash2` (`temp=0.7/1.0`, `top_p=0.95`, `top_k=20`, `presence_penalty=1.0`, `seed=42/43/44`) is 100% seed-deterministic & genuinely diverse, `--frspec 32k` special-token pinning crosses `<think>`/`</think>`/`<|im_end|>` bit-exact (`382.45 tok/s`, `tau=6.14`), `--kv-fp16q` resolves the `K9` `Q8_0_64` `Q`-quantization gap (`42.7×` lower Layer-63 `max_abs_err`), and `--kv-fp4-nope --max-seq 524288 --embed-host --rope-fp64` runs native `512K` context on `2× V100-16GB` (`75.87 tok/s`).
6. **Cross-generation `A100-SXM4-40GB` (`SM80`) real-weight validation:** Exhaustive `4,096`-pair
   `0.0` bit-exact E2M3 unpack, `0` spills, `31.83–31.85 dB` SQNR, cold-L2 `B=1` (`1.94×`) and
   `B=8` Tensor Core (`1.59×`) vs `cuBLAS FP16`.
