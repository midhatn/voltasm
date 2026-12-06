# Diamond Model v2 Roadmap

> **Scope note:** "v2" refers strictly to the next **Hugging Face model checkpoint** — either a v2 refresh of [`MidhatN/Qwen3.8-27B-V100-FP6-Diamond`](https://huggingface.co/MidhatN/Qwen3.8-27B-V100-FP6-Diamond) or a future **`Qwen4-27B`** Diamond release. It is **not** a v2 rewrite of the `voltasm` engine itself, which continues to evolve incrementally on `main`.

Every candidate below targets pre-FP8 Tensor Core GPUs (`SM70` Volta, `SM75` Turing, `SM80`/`SM86` Ampere) and must pass an idle-GPU real-data ceiling gate on actual model activations before full quantization, kernel authoring, or Hugging Face publication.

---

## Planned Future Model v2 Items

| # | Item | Target Release | Expected Benefit | Mandatory Pre-Flight Gate |
|---:|---|---|---|---|
| 1 | **`V100-FP6` v2 full re-quantization** | Diamond v2 / `Qwen4-27B` | Improved perplexity and held-out accuracy retention at equal or smaller footprint via updated mixed-precision / group-scale calibration once larger-VRAM quantization hardware (`A100`-class) is available | Held-out calibration PPL and KL divergence vs the shipped v1 checkpoint before uploading full shards |
| 2 | **Opt-in D-LSA latent sparse-attention sidecar (`dlsa_router.safetensors`, `~8–16 MB`)** | Diamond v2 / `Qwen4-27B` | Sub-quadratic ultra-long-context attention for `64K–512K` filled context with **zero base-model retraining** (inspired by [`Prefrontal-AI/latent-sparse-attention`](https://github.com/Prefrontal-AI/latent-sparse-attention), `arXiv:2610.42147`, and [`injaneity/inkling-dlsa`](https://github.com/injaneity/inkling-dlsa)). Fits `Qwen3.8-27B`'s 16 full-attention layers well because `192` of `256` head dims (`75%`) are already NoPE. Capping attended KV at `1,024` local + `4,096` far cuts KV read bandwidth by `96%` at `128K`, `98%` at `256K`, and `99%` at `512K` | Compare zero-shot `192`-dim NoPE 16-token chunk-mean top-256 block selection vs an offline distilled `~8–16 MB` router on `32K–128K` PPL, KL, and multi-needle recall before writing opt-in sparse `SM70` kernels |
| 3 | **Re-trained open-gate `loop_adapter/` *(optional)*** | Diamond v2 / `Qwen4-27B` | Stronger multi-pass recursive reasoning using the existing opt-in looping runtime in `voltasm` | Gate RMS stays clearly open and multi-pass accuracy beats compute-matched multi-sample baselines per wall-clock second |

### Sidecar Design Constraints (Item 2 — D-LSA)
- **VRAM remains `O(T)`:** D-LSA cuts attention compute and KV **read bandwidth**, not KV storage size. Pair with `--kv-q8` (`256K`) or `--kv-fp4-nope --kv-v-center` (`512K`) on `2× V100-16GB`.
- **Opt-in flag (`--attn-dlsa`):** Because block-sparse routing approximates exact full attention, dense attention remains the lossless default while `--attn-dlsa` ships as a lightweight optional `.safetensors` sidecar alongside `kv_v_center.safetensors`.
- **Context crossover:** Sparse routing targets heavily populated long contexts (`~32K–64K+` decode and `~90K+` prefill), leaving short- and medium-context paths untouched.
