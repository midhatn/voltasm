# Diamond Model v3 Roadmap (PHOTON Token Compression)

> **Scope note:** "v3" refers strictly to future **Hugging Face model checkpoints** and opt-in sidecar adapters — a v3 refresh of [`MidhatN/Qwen3.8-27B-V100-FP6-Diamond`](https://huggingface.co/MidhatN/Qwen3.8-27B-V100-FP6-Diamond), future **`Qwen4-27B`**, and future MoE **`Qwen4-35B-A3B`** Diamond releases. It is **not** a v3 rewrite of the `voltasm` engine, which continues to evolve incrementally on `main`.

Every candidate targets pre-FP8 Tensor Core GPUs (`SM70` Volta, `SM75` Turing, `SM80`/`SM86` Ampere) and must pass an idle-GPU real-data ceiling gate (`G1`–`G4` below) on actual checkpoint activations before kernel authoring or Hugging Face publication. External distillation runs target `A100` (`SM80`) 80 GB-class datacenter GPU hardware.

Design concepts build on **PHOTON** (*Parallel Hierarchical Operation for Top-down Networks*, Yuma Ichikawa et al., ACL 2026 Oral, `2026.acl-long.1778`, [`arXiv:2512.20687`](https://arxiv.org/abs/2512.20687)). As of `2026-12-07`, there is **zero official Fujitsu weight release** and **zero upstream engine PR** in `sglang`, `vllm`, `llama.cpp`, or `transformers`. Whereas full PHOTON trains a hierarchical hourglass from scratch (`L=2`, `C=[4,4]`, recursive `RecGen` decoder), independent Dec-2026 conversions confirm that rewiring frozen pretrained transformers into layer-split `enc/dec` chunk architectures inflates perplexity (`5×–7×` teacher PPL) at small distillation budgets (`3M–500M` tokens). Accordingly, Items 1 and 2 preserve an **intact residual stream** using opt-in late-layer or in-attention KV/prefix compression sidecars; Item 3 tracks native upstream releases.

---

## Planned Future Model v3 Items

| # | Item | Target Release | Expected Benefit | Mandatory Pre-Flight Gate |
|---:|---|---|---|---|
| 1 | **Opt-in distilled `photon_adapter.safetensors` sidecar (`~25–50 MiB` FP16, `0` base-shard changes)** | Diamond v3 / `Qwen4-27B` | Late-layer `r=4` chunk compression across `L48..63` (`K=16` of `64` layers) and/or head-isolated in-attention KV retrofit, orthogonal to v2 [`dlsa_router.safetensors`](ROADMAP_V2.md): cuts `O(T)` FFN/projection FLOPs and **`-18.75%`** KV storage (`-14.06%` if `L63` stays exact `1:1`; `256K → 315K`, `512K → 630K`). Combined with `D-LSA`, cuts dense `27B` prefill FLOPs **`1.34× @ 32K`** to **`2.43× @ 256K`** (`1.27×`–`2.32×` in `ffn_fa`) | `G1` zero-shot baseline (`k_norm` calibrated), `G2` single-`A100` distillation, and `G3` `DFlash2` `L61` tap parity |
| 2 | **Late-layer MoE token & KV compression** | `Qwen4-35B-A3B` | `K=8..12` of `40` layers (`20–30%` depth) FFN/MoE-only compression with protective prefix/tail guards (`local4` / `guard8` / `window8`) plus boundary-exact full-attention KV compression (keeping first & last of `10` FA layers exact `1:1` and all `GDN` layers untouched); zero base-weight edits or lightweight adapter; target **`~1.15–1.20×`** VRAM-resident prefill speedup | `G4` MoE activation, needle recall & expert-uniqueness eval on real `Qwen4-35B-A3B` checkpoints |
| 3 | **Native upstream PHOTON loader readiness** | Future open-weight release | Direct checkpoint conversion and inference support if an open-weight native hierarchical PHOTON checkpoint (`RecGen` / `C=[4,4]`) is released upstream (**`-92%`** KV footprint ceiling; currently unshipped as of `2026-12-07`) without multi-thousand-GPU retraining | Upstream weights released under permissive license + single-node parity check |

---

## Sidecar Architecture & Contract (Item 1 — Dense `27B`)

- **Split Depth & `DFlash2` Preservation:** Split at **`L48`** (`K=16` late layers `L48..63`: 12 `GDN` + 4 full-attention layers `L51, L55, L59, L63`, `r=4`). Preserves **`4/5`** `DFlash2` target tap layers (`L5, L19, L33, L47` untouched); only **`L61`** sits inside `L48..63`.
- **Boundary Global Full-Attention Layers Exact `1:1`:** Keep the **first and last** full-attention layers uncompressed (`L3` and `L63` on `Qwen3.8-27B`'s `16` FA layers; first & last of `10` FA layers on `Qwen4-35B-A3B`) to anchor verbatim copy-in/copy-out. Inside `L48..63`, keeping `L63` exact compresses `3/16` FA layers (`-14.06%` KV: `256K → 298K`, `512K → 596K`; `-18.75%` when all `4` compress); an interior-only in-attention KV retrofit across `14/16` FA layers reaches `-65.63%` KV (`-60.0%` on `8/10` MoE FA layers).
- **Factorized Residual & Head-Isolated Diagonal Adapters:** Zero-initialized residual `ContextChunker` (`r·D → rank → D`) + `ContextConverter` (`D → rank → r·D`) over mean-pool baseline (`D=5120, r=4`): **`rank=256`** = `13.11M` params (`25.0 MiB` FP16); **`rank=512`** = `26.21M` params (`50.0 MiB` FP16); optional late-layer LoRA adds `43.25M` params (`82.5 MiB` FP16) if `GDN` `log(α)·r` scaling is enabled. For pure in-attention KV compression, prefer **hard head-isolated block-diagonal temporal masks `[I_d, …, I_d]`** (compact `FP16[B][H_kv·D]`, avoiding cross-head GQA smearing observed with dense `(H_kv·D)×(B·H_kv·D)` projections: `5/5 → 1/5` NIAH at `64K`, and cutting `pos % B == B-1` compression latency spikes by `12.8×`) or lightweight low-rank zero-init KV adapters (`~6.45–12.7 MB`, cf. `kmizu/photon-plugin`, MIT).
- **RoPE, Key Norm Restoration (`k_norm`), Multiplicity Bias & `GDN` Policy:** Pool **before** `RoPE64` (post-RoPE mean-pooling attenuates `θ₀ = 1.0` by `sin(rθ/2)/(r·sin(θ/2)) = 0.474` at `r=4` and sign-flips to `-0.197` at `r=8`), apply per-channel **`k_norm` norm restoration** (mean-pooling `B=4` post-RMSNorm keys damps `||k_c||` to `~0.38×` raw norm, starving far softmax logits; restoring `||k_c|| / ||k_raw|| ≈ 0.95` via `k_norm ≈ 2.0–2.5` flips zero-shot mean-pool NIAH `0/5 → 5/5` at `+0.084` PPL), anchor chunk-end **`RoPE64(gr + r - 1)`**, and add **`+ln(r)`** softmax multiplicity bias for exact partition-function invariance. Keep `GDN` layers at `r=1` (`ffn_fa` mode) unless `G2` distillation clears quality bars with `log(α_g) = r · log(α)`.
- **Protective Head/Tail Windows & Hybrid Retrieval Extensions:** Keep sensitive boundary tokens exact (`local4` / `guard8` / `window8`), with **`tail >= 2048`** during speculative serving so the `DFlash2` `W=2048` local KV ring remains exact. For hybrid GDN+FA checkpoints requiring verbatim recall beyond pure pooling, evaluate clean-room **NoPE `192D` phase-invariant routing**, a **Hard-Anchor outlier token** (`1` raw outlier per block), and **selective Leaf expansion** (`0/4 → 4/4` needle recall reported conceptually vs compression-only).
- **Orthogonality to v2 `D-LSA`:** `D-LSA` reduces `O(T²)` attention FLOPs and KV **read bandwidth** while keeping `O(T)` storage; `PHOTON` reduces `O(T)` FFN/projection FLOPs and KV **storage** (`-18.75%` across `4` late FA layers: `256K → 315K`, `512K → 630K`).
- **Distillation Recipes (`A100` `SM80`, FP32 Master Weights Required):** Always maintain **FP32 AdamW master weights** (at `w ≈ 1.0`, `lr = 1.2e-4 < 0.5 · ULP_BF16(1.0) = 3.91e-3`, causing pure BF16 AdamW updates to underflow to zero). Evaluate both:
  1. *Fast targeted KV retrofit (`75`-step `v3b` recipe, cf. `Azcar15/Arcan` `v0.35`, MIT):* pure KL + late-layer hidden cosine on `50%` prose / `50%` hard multi-needle chat with **`160×`** loss weight on the first `2` answer tokens and **`40×`** on remaining answer & EOM tokens (`39.47 MB` safetensors, reported `+0.48%` PPL, `35/35` strict 5-NIAH `4K → 512K`, `+25%` decode at `256K`).
  2. *Full late-layer sidecar distillation:* single 80 GB-class datacenter GPU, **`50M–100M` tokens (`~6–15 h`)**, minimizing joint output KL divergence, cosine hidden-state alignment, and exact tail cross-entropy.
- **Fail-Closed Sidecar Metadata Contract:** Opt-in **`--photon`** flag (default **`off`**, **`0 B`** VRAM when unused). Every `photon_adapter.safetensors` header must supply and validate:
  - `format = "diamond-photon-v1"`, `base_model_sha256` (exact checkpoint digest match), `split_layer`, `compression_r`, `mode` (`ffn` | `ffn_fa` | `full_layer`), `rope_anchor` (`chunk_end`), `logit_bias` (`ln_r`), `rank`, and `gdn_alpha_scale` (`1.0` for `ffn`/`ffn_fa`; `r` for `full_layer`).
  - Any missing, mismatched, NaN/Inf, or unsupported field fails closed before execution; `--prefix-cache` salts radix keys with the sidecar `SHA-256` digest to isolate compressed and exact caches.
- **Clean-Room & Licensing Boundary:** Reference implementations and adapter formats are restricted strictly to permissive **MIT / Apache-2.0** ecosystems (`Azcar15/Arcan` `v0.35` [MIT], `kmizu/photon-plugin` [MIT]) and clean-room derivations. Hybrid GDN+FA algorithmic concepts (e.g., `Nao-png/Qwen-4-35B-A3B-PHOTON`, unlicensed) are noted strictly at the algorithm level with **zero copied code**; `voltasm` takes no dependency on unlicensed or noncommercial repositories.

### Theoretical Dense `27B` Prefill FLOP & KV Scaling (`L48..63`, `r=4`)

| Prompt Length (`T`) | `ffn` | `ffn_fa` | `full_layer` | `D-LSA` (`v2`) | `ffn_fa` + `D-LSA` | `full_layer` + `D-LSA` |
|---:|---:|---:|---:|---:|---:|---:|
| `32K` (`32,768`) | `1.13×` | `1.18×` | `1.24×` | `1.09×` | `1.27×` | **`1.34×`** |
| `64K` (`65,536`) | `1.12×` | `1.20×` | `1.25×` | `1.21×` | `1.42×` | **`1.49×`** |
| `128K` (`131,072`) | `1.09×` | `1.21×` | `1.26×` | `1.47×` | `1.72×` | **`1.81×`** |
| `256K` (`262,144`) | `1.07×` | `1.24×` | `1.27×` | `1.98×` | `2.32×` | **`2.43×`** |

*Analytical FLOP ceilings assuming `D-LSA` cap `1,024` local + `4,096` far KV (`5,120` keys) and `4/16` full-attention layers (`L51, L55, L59, L63`) compressed at `r=4` (`-18.75%` KV storage: `256K → 315K`, `512K → 630K`; `-14.06%` / `298K` / `596K` if `L63` stays exact `1:1`). Adapter projection FLOPs (`rank=256..512`) add `< 0.03%` overhead.*

---

## Late-Layer MoE Note (Item 2 — `Qwen4-35B-A3B`)

Compressing `K=8..12` late layers (`20–30%` of `40` layers) on FFN/MoE sub-blocks leaves early routing, all `GDN` layers, boundary full-attention layers (first & last of `10`), and prefix/tail guards (`local4` / `guard8` / `window8`) unmodified. Because `256`-expert top-`8` routing follows `E[uniq] = 256 · (1 - (248/256)^m)` (`m=512 → 256.0`, `m=128 → 251.6`, `m=32 → 163.3`, `m=8 → 57.4`), gains come primarily from shrinking active token-expert GEMM FLOPs during large VRAM-resident prefill chunks rather than reducing distinct expert weight reads at small batch sizes.

---

## Release Gate Criteria (`G1`–`G4`)

No `v3` sidecar or engine kernel ships unless **every** applicable gate passes on real checkpoint activations and idle target hardware:

| Gate | Scope | Quality (`ΔPPL` / `KLD`) | Long-Context Recall | `DFlash2` `L61` Tap (`τ`) | Real Wall-Clock Bar |
|---|---|---|---|---|---|
| **`G1`** | Zero-shot `r=4` @ `L48` (pre-RoPE + `k_norm` `≈0.95` + `+ln(r)`, boundary FA exact, `ffn_fa` vs `full_layer`) | `ΔPPL <= +1.0%` (`<= +5.0%` diagnostic floor to justify `G2`) · `KLD <= 0.05` nats | Passkey / 5-NIAH recall `>= 98%` (exact tail `>= 2048`) | Measure baseline `L61` cosine `>= 0.90` | Characterize prefill memory & FLOP ceiling |
| **`G2`** | Distilled `photon_adapter.safetensors` (`75`-step `160×/40×` or `50M–100M` tok, single `A100`, FP32 master) | `ΔPPL <= +0.5%` held-out · `KLD <= 0.015` nats | Passkey / multi-needle recall `>= 99%` @ `32K–256K` | `L61` cosine `>= 0.98` vs exact base | `>= 1.15×` prefill (`ffn_fa`) or `>= 1.20×` (`full_layer`) @ `>= 32K` |
| **`G3`** | End-to-end `DFlash2` serving parity (`tail >= 2048`, `W=2048` ring) | Lossless greedy parity vs target-with-sidecar (`100%` bit-exact) | Zero recall drop across warm `--prefix-cache` restore | `Δτ >= -0.25` (`<= 5%` drop in mean accepted length) | Net TTFT win after adapter overhead + `0 B` VRAM when `off` |
| **`G4`** | Future `Qwen4-35B-A3B` MoE FFN/KV compression (`K=8..12/40`, first/last FA exact) | `ΔPPL <= +0.5%` held-out · `KLD <= 0.015` nats | Passkey recall `>= 99%` with protective prefix/tail guards | N/A (or `Δτ >= -0.25` if paired with drafter) | `>= 1.15×` VRAM-resident prefill speedup |
