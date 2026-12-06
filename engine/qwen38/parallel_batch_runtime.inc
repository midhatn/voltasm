; SPDX-License-Identifier: Apache-2.0
; ============================================================================
; parallel_batch_runtime.inc - PR #4 (Q27b) Pure x86-64 NASM Continuous
;   Parallel Trajectory Batching Runtime (B = 1..16) for Qwen3.8-27B TP=2.
;
;   Zero libc. Zero libm. Zero writable .data/.bss globals.
;   Safe to %include directly into qwen38_engine.asm or assemble standalone.
;   Calling Convention: Linux x86-64 System V AMD64 ABI (16B stack-aligned).
;
; Key Subsystems:
;   1. Shared-Prefix Multi-Trajectory Scheduler (`B_max = 16`, 64B-aligned
;      caller/mmap-allocated `ParBatchCtx` = 1,728 B):
;      - Slot lifecycle: SLOT_FREE(0), SLOT_ACTIVE(1), SLOT_FINISHED(2),
;        SLOT_PRUNED(3), with O(1) bitmask GDN & KV slot allocators.
;      - Shared-prefix fan-out & parent-slot forking (`par_batch_spawn_slot`)
;        emitting `ParCopyOp` for <0.5 ms GPU/DMA GDN clone + COW KV refcounts.
;      - Immediate verifier pruning (`par_batch_kill_slot`) freeing GDN/KV
;        bitmaps & decrementing shared KV refcounts without ABA hazards.
;      - Dense compaction (`par_batch_build_step_plan`) + optimal SM70 GEMV/
;        HMMA `tile_bn` selection (1, 16 for Q26 BN16, 32 for B_eff*K > 16)
;        + direct `BSlotState[16]` export for `G_ACT_VA + ACT_BSLOT_OFF`.
;      - Atomic step commit (`par_batch_commit_tokens`) advancing `seq_pos`,
;        `gen_count`, `logprob_sum` (f64), `entropy_ema` (f32), and detecting
;        EOS / max_tokens / max_seq_len termination.
;   2. Deterministic Fast x86-64 Sampler (`par_batch_sample_row_f32`):
;      - Greedy argmax when `temp <= 0` (exact FP64 log-softmax when requested).
;      - Temperature + top-k + top-p nucleus sampling with exact pure-SSE2
;        FP64 `exp`/`ln` log-softmax, SplitMix64 PRNG, NaN/+Inf/-Inf safety,
;        and ZERO heap/syscall allocation for `top_k <= 64` or full-vocab!
; ============================================================================
%ifndef PARALLEL_BATCH_RUNTIME_INC
%define PARALLEL_BATCH_RUNTIME_INC

; --- Return / Error Codes ---
%define PAR_OK                          0
%define PAR_ERR_INVALID                 -1
%define PAR_ERR_FULL                    -2
%define PAR_ERR_NOTFOUND                -3
%define PAR_ERR_STATE                   -4
%define PAR_ERR_BOUNDS                  -5
%define PAR_ERR_MMAP                    -6

; --- Architectural & Batch Limits ---
%define PAR_CTX_MAGIC                   0x50424154  ; "TBAP" LE
%define PAR_MAX_BATCH                   16
%define PAR_INVALID_SLOT                0xFFFFFFFF
%define PAR_MAX_LOOP_PASSES             4
%define PAR_MAX_SPEC_K                  32
%define PAR_MAX_TOPK_STACK              64

; --- Slot Lifecycle States ---
%define SLOT_FREE                       0
%define SLOT_ACTIVE                     1
%define SLOT_FINISHED                   2
%define SLOT_PRUNED                     3

; --- Kill / Termination Reason Codes ---
%define PAR_REASON_NONE                 0
%define PAR_REASON_EOS                  1
%define PAR_REASON_MAX_TOKENS           2
%define PAR_REASON_MAX_SEQ              3
%define PAR_REASON_VERIFIER_PRUNE       4
%define PAR_REASON_USER_KILL            5
%define PAR_REASON_TIMEOUT              6

; --- ParCopyOp Flags ---
%define PCOPY_FLG_CLONE_GDN             (1 << 0)
%define PCOPY_FLG_COW_KV_PREFIX         (1 << 1)
%define PCOPY_FLG_FROM_ROOT             (1 << 2)

; --- ParSlot Flags ---
%define PSLOT_FLG_ACTIVE                (1 << 0)
%define PSLOT_FLG_SHARED_PFX_REF        (1 << 1)
%define PSLOT_FLG_PREFILL_DONE          (1 << 2)
%define PSLOT_FLG_HGCA_OVERFLOW         (1 << 3)

; --- Engine / VRAM Alignment Constants (guarded for qwen38_engine.asm co-include) ---
%ifndef ACT_BSLOT_OFF
%define ACT_BSLOT_OFF                   0x41F1000   ; 1,024 B BSlotTable[16] in G_ACT_VA
%endif
%ifndef BSLOT_POS
%define BSLOT_POS                       0           ; u32
%define BSLOT_SEQ_ID                    4           ; u32
%define BSLOT_GDN_SLOT                  8           ; u32
%define BSLOT_KV_SLOT                   12          ; u32
%define BSLOT_TOKEN_IN                  16          ; u32
%define BSLOT_TOKEN_OUT                 20          ; u32
%define BSLOT_FLAGS                     24          ; u32
%define BSLOT_CPU_KV_LEN                28          ; u32
%define BSLOT_PFX_HANDLE                32          ; u64
%define BSLOT_KV_PAGE_VA                40          ; u64
%define BSLOT_RESERVED                  48          ; u8[16]
%define BSLOT_SIZE                      64
%endif
%ifndef ST_CONV_OFF
%define ST_CONV_OFF                     0x0000000
%endif
%ifndef ST_CONV_LAYER
%define ST_CONV_LAYER                   61440       ; 3 * 5120 * 4 B/GDN-layer
%endif
%ifndef ST_SSM_OFF
%define ST_SSM_OFF                      0x0300000
%endif
%ifndef ST_SSM_LAYER
%define ST_SSM_LAYER                    1572864     ; 24 * 128 * 128 * 4 B/GDN-layer (TP=2)
%endif
%ifndef ST_TOTAL_BYTES
%define ST_TOTAL_BYTES                  0x5000000   ; 80 MiB full G_ST_VA slab/GPU
%endif
%define PAR_GDN_SLOT_STRIDE_GPU         0x4B00000   ; 75.00 MiB aligned conv+ssm/GPU
%define PAR_KV_Q8_BYTES_PER_TOK_GPU     17408       ; 16 FA * 2 KVh * 2 (K+V) * 272 B
%define PAR_KV_BLK_TOKS_DEFAULT         16          ; matches prefix_cache_x86.inc
%define PAR_KV_Q8_BLK_BYTES_GPU         278528      ; 16 * 17,408 B/blk/GPU

; --- SplitMix64 Constants (1:1 with prefix_cache_x86.inc) ---
%define PAR_SM64_GOLD                   0x9e3779b97f4a7c15
%define PAR_SM64_M1                     0xbf58476d1ce4e5b9
%define PAR_SM64_M2                     0x94d049bb133111eb

; --- Linux x86-64 Raw Syscall Constants (only used if 64 < top_k < vocab_n) ---
%ifndef SYS_mmap
%define SYS_mmap                        9
%endif
%ifndef SYS_munmap
%define SYS_munmap                      11
%endif
%ifndef PROT_RW
%define PROT_RW                         3
%endif
%ifndef MAP_PRIV_ANON
%define MAP_PRIV_ANON                   0x22
%endif

; ============================================================================
; Exact Struct Byte Layouts (64B-aligned, documented byte offsets)
; ============================================================================

; --- Struct: ParCopyOp (32 bytes) ---
%define PCOPY_SRC_GDN_SLOT              0           ; u32 (0xFFFFFFFF if root/fresh)
%define PCOPY_DST_GDN_SLOT              4           ; u32 (0..15)
%define PCOPY_KV_PREFIX_LEN             8           ; u32 inherited KV prefix tokens
%define PCOPY_SRC_KV_SLOT               12          ; u32 (0xFFFFFFFF if root prefix)
%define PCOPY_DST_KV_SLOT               16          ; u32 (0..15)
%define PCOPY_FLAGS                     20          ; u32 PCOPY_FLG_*
%define PCOPY_SRC_SLOT_ID               24          ; u32 (0xFFFFFFFF if root)
%define PCOPY_DST_SLOT_ID               28          ; u32 (0..15)
%define PCOPY_SIZE                      32

; --- Struct: ParSlot (96 bytes; 16 slots = 1,536 B) ---
%define PSLOT_STATE                     0           ; u32 SLOT_FREE..SLOT_PRUNED
%define PSLOT_SLOT_ID                   4           ; u32 0..15
%define PSLOT_SEQ_POS                   8           ; u32 current token position
%define PSLOT_GEN_COUNT                 12          ; u32 tokens generated in slot
%define PSLOT_MAX_TOKENS                16          ; u32 max generated tokens (0=unlimited)
%define PSLOT_LAST_TOKEN                20          ; i32 last input/sampled token ID
%define PSLOT_EOS_TOKEN_ID              24          ; i32 EOS token ID (<0 disables)
%define PSLOT_KV_BLOCK_ID               28          ; u32 KV page-table slot (0..15 or -1)
%define PSLOT_GDN_SLOT_ID               32          ; u32 GDN state slot (0..15 or -1)
%define PSLOT_LOOP_PASSES               36          ; u32 1..4 (Q28 adaptive depth)
%define PSLOT_FORK_PARENT               40          ; i32 -1 if root, else 0..15
%define PSLOT_REASON_CODE               44          ; u32 PAR_REASON_*
%define PSLOT_LOGPROB_SUM               48          ; f64 cumulative log-probability
%define PSLOT_PRNG_STATE                56          ; u64 SplitMix64 PRNG state
%define PSLOT_ENTROPY_EMA               64          ; f32 running surprise/entropy EMA
%define PSLOT_TEMPERATURE               68          ; f32 sampling temperature
%define PSLOT_TOP_P                     72          ; f32 nucleus threshold (0..1]
%define PSLOT_TOP_K                     76          ; u32 top-k cutoff (0=full vocab)
%define PSLOT_PFX_HANDLE                80          ; u64 Q27a/Q29 prefix_cache_x86 handle (-1=none)
%define PSLOT_SHARED_PREFIX_LEN         88          ; u32 inherited shared prefix length
%define PSLOT_FLAGS                     92          ; u32 PSLOT_FLG_*
%define PSLOT_SIZE                      96

; --- Struct: ParBatchCtx (1,728 bytes = 27 * 64 B, align 64) ---
%define PCTX_MAGIC                      0           ; u32 PAR_CTX_MAGIC
%define PCTX_B_CAP                      4           ; u32 1..16
%define PCTX_B_ACTIVE                   8           ; u32 active slot count 0..b_cap
%define PCTX_SHARED_PREFIX_LEN          12          ; u32 root shared prefix length
%define PCTX_MAX_SEQ_LEN                16          ; u32 hard sequence cap
%define PCTX_EOS_TOKEN_ID               20          ; i32 default EOS token ID
%define PCTX_SPEC_K                     24          ; u32 speculative lookahead K (1..32, def 1)
%define PCTX_FREE_GDN_MASK              28          ; u32 bitmask of free GDN slots
%define PCTX_FREE_KV_MASK               32          ; u32 bitmask of free KV slots
%define PCTX_SHARED_PFX_REFCNT          36          ; u32 live slots sharing root prefix KV
%define PCTX_TOTAL_SPAWNED              40          ; u32 telemetry
%define PCTX_TOTAL_FINISHED             44          ; u32 telemetry
%define PCTX_TOTAL_PRUNED               48          ; u32 telemetry
%define PCTX_TOTAL_STEPS                52          ; u32 telemetry
%define PCTX_ROOT_GDN_SLOT              56          ; u32 optional root GDN slot (def -1)
%define PCTX_ROOT_KV_SLOT               60          ; u32 optional root KV slot (def -1)
%define PCTX_KV_REFCNT                  64          ; u32[16] per-KV-slot refcount (+64..+127)
%define PCTX_LAST_COPY_OP               128         ; ParCopyOp (32 B: +128..+159)
%define PCTX_TOTAL_TOKENS_COMMIT        160         ; u64 cumulative committed tokens
%define PCTX_ACTIVE_MASK                168         ; u32 bitmask of SLOT_ACTIVE slots
%define PCTX_FINISHED_MASK              172         ; u32 bitmask of SLOT_FINISHED slots
%define PCTX_PRUNED_MASK                176         ; u32 bitmask of SLOT_PRUNED slots
%define PCTX_RESERVED                   180         ; u32[3] pad to +192 (64B-aligned)
%define PCTX_SLOTS_OFF                  192         ; ParSlot[16] (1,536 B: +192..+1727)
%define PCTX_SIZE                       (PCTX_SLOTS_OFF + PAR_MAX_BATCH * PSLOT_SIZE)

; --- Struct: ParStepPlan (448 bytes = 7 * 64 B, align 64) ---
%define PPLAN_B_EFF                     0           ; u32 dense active batch count 0..16
%define PPLAN_TILE_BN                   4           ; u32 optimal SM70 tile: 0, 1, 16, or 32
%define PPLAN_SPEC_K                    8           ; u32 speculative lookahead K
%define PPLAN_MAX_LOOP_PASSES           12          ; u32 max loop_passes across active slots
%define PPLAN_ACTIVE_MASK               16          ; u32 bitmask of active slot_ids
%define PPLAN_RESERVED                  20          ; u32[11] pad header to 64 B
%define PPLAN_ACTIVE_SLOT_IDS           64          ; u32[16] (+64..+127)
%define PPLAN_INPUT_TOKENS              128         ; i32[16] (+128..+191)
%define PPLAN_SEQ_POSITIONS             192         ; u32[16] (+192..+255)
%define PPLAN_GDN_SLOT_IDS              256         ; u32[16] (+256..+319)
%define PPLAN_KV_SLOT_IDS               320         ; u32[16] (+320..+383)
%define PPLAN_LOOP_PASSES               384         ; u32[16] (+384..+447)
%define PPLAN_SIZE                      448

section .rodata
align 16
_pb_f32_zero:           dd 0x00000000
_pb_f32_one:            dd 0x3f800000
_pb_f32_ema_keep:       dd 0x3f4ccccd               ; 0.8f
_pb_f32_ema_new:        dd 0x3e4ccccd               ; 0.2f

align 8
_pb_f64_zero:           dq 0.0
_pb_f64_half:           dq 0.5
_pb_f64_one:            dq 1.0
_pb_f64_neg708:         dq -708.0
_pb_f64_log2e:          dq 1.44269504088896340736
_pb_f64_ln2:            dq 0.69314718055994530942
_pb_f64_sqrt2:          dq 1.41421356237309504880
_pb_f64_c2:             dq 0.5
_pb_f64_c3:             dq 0.16666666666666666667
_pb_f64_c4:             dq 0.04166666666666666667
_pb_f64_c5:             dq 0.00833333333333333333
_pb_f64_c6:             dq 0.00138888888888888889
_pb_f64_c7:             dq 0.00019841269841269841
_pb_f64_l3:             dq 0.33333333333333333333
_pb_f64_l5:             dq 0.2
_pb_f64_l7:             dq 0.14285714285714285714
_pb_f64_l9:             dq 0.11111111111111111111
_pb_f64_inv2p53:        dq 0x3ca0000000000000       ; 2^-53

section .text

global par_batch_init
global par_batch_spawn_slot
global par_batch_spawn_slot_ex
global par_batch_kill_slot
global par_batch_build_step_plan
global par_batch_commit_tokens
global par_batch_sample_row_f32
global par_batch_set_spec_k
global par_batch_set_slot_loop_passes
global par_batch_set_slot_pfx_handle
global par_batch_set_slot_last_token
global par_batch_export_bslot_table
global par_batch_get_last_copy_op

; ============================================================================
; Internal Helpers (Zero Writable Globals, Pure SSE2 FP64 Math, SplitMix64)
; ============================================================================

; INTERNAL: _pb_slot_ptr(ctx [rdi], slot_id [esi]) -> rax = &ctx->slots[slot_id]
; Clobbers: rax
_pb_slot_ptr:
    mov     eax, esi
    imul    rax, rax, PSLOT_SIZE
    lea     rax, [rdi + rax + PCTX_SLOTS_OFF]
    ret

; INTERNAL: _pb_splitmix64_f64(uint64_t *state [rdi]) -> xmm0 in [0.0, 1.0)
; If state == NULL, returns 0.0 deterministically.
; Clobbers: rax, rcx, rdx, xmm0
_pb_splitmix64_f64:
    test    rdi, rdi
    jz      .sm_null
    mov     rax, [rdi]
    mov     rcx, PAR_SM64_GOLD
    add     rax, rcx
    mov     [rdi], rax
    mov     rcx, rax
    shr     rcx, 30
    xor     rax, rcx
    mov     rdx, PAR_SM64_M1
    imul    rax, rdx
    mov     rcx, rax
    shr     rcx, 27
    xor     rax, rcx
    mov     rdx, PAR_SM64_M2
    imul    rax, rdx
    mov     rcx, rax
    shr     rcx, 31
    xor     rax, rcx
    shr     rax, 11                             ; unsigned 53-bit integer in [0, 2^53 - 1]
    cvtsi2sd xmm0, rax
    mulsd   xmm0, [rel _pb_f64_inv2p53]
    ret
.sm_null:
    xorpd   xmm0, xmm0
    ret

; INTERNAL: _pb_exp_neg_f64(xmm0 = x) -> xmm0 = exp(x) for x <= 0.0
; NaN / -Inf / < -708.0 -> +0.0; >= 0.0 -> 1.0.
; Clobbers: rax, xmm0..xmm3
_pb_exp_neg_f64:
    ucomisd xmm0, [rel _pb_f64_neg708]
    jb      .en_zero                            ; also catches NaN (CF=1, PF=1) and -Inf!
    jp      .en_zero
    ucomisd xmm0, [rel _pb_f64_zero]
    jae     .en_one
    movsd   xmm1, xmm0
    mulsd   xmm1, [rel _pb_f64_log2e]
    cvtsd2si rax, xmm1                          ; k in [-1022, 0]
    cvtsi2sd xmm2, rax
    mulsd   xmm2, [rel _pb_f64_ln2]
    subsd   xmm0, xmm2                          ; r = x - k*ln2, |r| <= 0.3466
    movsd   xmm1, [rel _pb_f64_c7]
    mulsd   xmm1, xmm0
    addsd   xmm1, [rel _pb_f64_c6]
    mulsd   xmm1, xmm0
    addsd   xmm1, [rel _pb_f64_c5]
    mulsd   xmm1, xmm0
    addsd   xmm1, [rel _pb_f64_c4]
    mulsd   xmm1, xmm0
    addsd   xmm1, [rel _pb_f64_c3]
    mulsd   xmm1, xmm0
    addsd   xmm1, [rel _pb_f64_c2]
    mulsd   xmm1, xmm0
    addsd   xmm1, [rel _pb_f64_one]
    mulsd   xmm1, xmm0
    addsd   xmm1, [rel _pb_f64_one]
    add     rax, 1023
    cmp     rax, 1
    jl      .en_zero
    shl     rax, 52
    movq    xmm3, rax
    mulsd   xmm1, xmm3
    movsd   xmm0, xmm1
    ret
.en_one:
    movsd   xmm0, [rel _pb_f64_one]
    ret
.en_zero:
    xorpd   xmm0, xmm0
    ret

; INTERNAL: _pb_ln_pos_f64(xmm0 = x > 0.0 normal FP64) -> xmm0 = ln(x)
; Clobbers: rax, rcx, rdx, xmm0..xmm4
_pb_ln_pos_f64:
    movq    rax, xmm0
    mov     rdx, rax
    shr     rdx, 52
    and     edx, 0x7ff
    sub     rdx, 1023
    mov     rcx, 0x000fffffffffffff
    and     rax, rcx
    mov     rcx, 0x3ff0000000000000
    or      rax, rcx
    movq    xmm0, rax
    ucomisd xmm0, [rel _pb_f64_sqrt2]
    jb      .ln_ok
    mulsd   xmm0, [rel _pb_f64_half]
    inc     rdx
.ln_ok:
    movsd   xmm1, xmm0
    subsd   xmm1, [rel _pb_f64_one]
    addsd   xmm0, [rel _pb_f64_one]
    divsd   xmm1, xmm0
    movsd   xmm2, xmm1
    mulsd   xmm2, xmm2
    movsd   xmm3, [rel _pb_f64_l9]
    mulsd   xmm3, xmm2
    addsd   xmm3, [rel _pb_f64_l7]
    mulsd   xmm3, xmm2
    addsd   xmm3, [rel _pb_f64_l5]
    mulsd   xmm3, xmm2
    addsd   xmm3, [rel _pb_f64_l3]
    mulsd   xmm3, xmm2
    addsd   xmm3, [rel _pb_f64_one]
    mulsd   xmm1, xmm3
    addsd   xmm1, xmm1
    cvtsi2sd xmm4, rdx
    mulsd   xmm4, [rel _pb_f64_ln2]
    addsd   xmm1, xmm4
    movsd   xmm0, xmm1
    ret

; ============================================================================
; 1. par_batch_init
; int32_t par_batch_init(ParBatchCtx *ctx [rdi], uint32_t B_cap [esi],
;                        uint32_t shared_prefix_len [edx],
;                        uint32_t max_seq_len [ecx], int32_t eos_id [r8d])
; ============================================================================
par_batch_init:
    test    rdi, rdi
    jz      .bi_inv
    cmp     esi, 1
    jb      .bi_inv
    cmp     esi, PAR_MAX_BATCH
    ja      .bi_inv
    test    ecx, ecx
    jz      .bi_inv
    cmp     edx, ecx
    ja      .bi_inv

    ; Zero entire ParBatchCtx (1,728 B = 216 qwords)
    push    rdi
    push    rcx
    xor     eax, eax
    mov     ecx, (PCTX_SIZE / 8)
    cld
    rep     stosq
    pop     rcx
    pop     rdi

    ; Populate header
    mov     dword [rdi + PCTX_MAGIC], PAR_CTX_MAGIC
    mov     [rdi + PCTX_B_CAP], esi
    mov     [rdi + PCTX_SHARED_PREFIX_LEN], edx
    mov     [rdi + PCTX_MAX_SEQ_LEN], ecx
    mov     [rdi + PCTX_EOS_TOKEN_ID], r8d
    mov     dword [rdi + PCTX_SPEC_K], 1

    ; Free bitmasks = (1 << B_cap) - 1
    mov     eax, 1
    mov     ecx, esi
    shl     eax, cl
    dec     eax
    mov     [rdi + PCTX_FREE_GDN_MASK], eax
    mov     [rdi + PCTX_FREE_KV_MASK], eax

    mov     dword [rdi + PCTX_ROOT_GDN_SLOT], PAR_INVALID_SLOT
    mov     dword [rdi + PCTX_ROOT_KV_SLOT], PAR_INVALID_SLOT
    mov     dword [rdi + PCTX_LAST_COPY_OP + PCOPY_SRC_GDN_SLOT], PAR_INVALID_SLOT
    mov     dword [rdi + PCTX_LAST_COPY_OP + PCOPY_DST_GDN_SLOT], PAR_INVALID_SLOT
    mov     dword [rdi + PCTX_LAST_COPY_OP + PCOPY_SRC_KV_SLOT], PAR_INVALID_SLOT
    mov     dword [rdi + PCTX_LAST_COPY_OP + PCOPY_DST_KV_SLOT], PAR_INVALID_SLOT
    mov     dword [rdi + PCTX_LAST_COPY_OP + PCOPY_SRC_SLOT_ID], PAR_INVALID_SLOT
    mov     dword [rdi + PCTX_LAST_COPY_OP + PCOPY_DST_SLOT_ID], PAR_INVALID_SLOT

    ; Initialize all 16 ParSlot descriptors
    xor     r10d, r10d
    lea     r11, [rdi + PCTX_SLOTS_OFF]
    mov     rax, -1
.bi_sl_lp:
    cmp     r10d, PAR_MAX_BATCH
    jae     .bi_ok
    mov     dword [r11 + PSLOT_STATE], SLOT_FREE
    mov     [r11 + PSLOT_SLOT_ID], r10d
    mov     dword [r11 + PSLOT_LAST_TOKEN], -1
    mov     [r11 + PSLOT_EOS_TOKEN_ID], r8d
    mov     dword [r11 + PSLOT_KV_BLOCK_ID], PAR_INVALID_SLOT
    mov     dword [r11 + PSLOT_GDN_SLOT_ID], PAR_INVALID_SLOT
    mov     dword [r11 + PSLOT_LOOP_PASSES], 1
    mov     dword [r11 + PSLOT_FORK_PARENT], -1
    mov     [r11 + PSLOT_PFX_HANDLE], rax
    add     r11, PSLOT_SIZE
    inc     r10d
    jmp     .bi_sl_lp
.bi_ok:
    xor     eax, eax
    ret
.bi_inv:
    mov     eax, PAR_ERR_INVALID
    ret

; ============================================================================
; 2. par_batch_spawn_slot & par_batch_spawn_slot_ex
; int32_t par_batch_spawn_slot(ParBatchCtx *ctx [rdi],
;                              int32_t parent_slot_or_neg1 [esi],
;                              uint32_t max_tokens [edx],
;                              uint64_t seed [rcx],
;                              float temp [xmm0], float top_p [xmm1],
;                              uint32_t top_k [r8d],
;                              int32_t *out_slot_id [r9])
; Strictly 8-argument System V ABI (all args in registers; never reads [rsp+8]!).
; Always populates ctx->last_copy_op (retrievable via par_batch_get_last_copy_op).
;
; int32_t par_batch_spawn_slot_ex(..., int32_t *out_slot_id [r9],
;                                 ParCopyOp *out_copy_op [[rsp+8]])
; 9-argument convenience entry point that also copies ParCopyOp to *out_copy_op
; when non-NULL.
; ============================================================================
par_batch_spawn_slot:
    xor     r10d, r10d                          ; 8-arg ABI: out_copy_op = NULL
    jmp     _pb_spawn_slot_common

par_batch_spawn_slot_ex:
    mov     r10, [rsp + 8]                      ; 9-arg ABI: capture out_copy_op (nullable)

_pb_spawn_slot_common:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                             ; rsp % 16 == 0 (8+48+40=96)

    ; Local stack frame:
    ;   [rsp+0]  = ParCopyOp *out_copy_op
    ;   [rsp+8]  = int32_t *out_slot_id
    ;   [rsp+16] = uint64_t seed
    ;   [rsp+24] = u32 max_tokens
    ;   [rsp+28] = u32 top_k
    ;   [rsp+32] = f32 temp
    ;   [rsp+36] = f32 top_p
    mov     [rsp + 0], r10
    mov     [rsp + 8], r9
    mov     [rsp + 16], rcx
    mov     [rsp + 24], edx
    mov     [rsp + 28], r8d
    movss   [rsp + 32], xmm0
    movss   [rsp + 36], xmm1

    test    rdi, rdi
    jz      .sp_inv
    cmp     dword [rdi + PCTX_MAGIC], PAR_CTX_MAGIC
    jne     .sp_inv
    test    r9, r9
    jz      .sp_inv

    ; Validate temp is finite (allow <= 0.0f for greedy; reject NaN / +-Inf)
    mov     eax, [rsp + 32]
    and     eax, 0x7f800000
    cmp     eax, 0x7f800000
    je      .sp_inv

    ; Validate top_p is finite and in [0.0f, 1.0f]
    mov     eax, [rsp + 36]
    mov     ecx, eax
    and     ecx, 0x7f800000
    cmp     ecx, 0x7f800000
    je      .sp_inv
    movss   xmm2, [rsp + 36]
    ucomiss xmm2, [rel _pb_f32_zero]
    jb      .sp_inv
    ucomiss xmm2, [rel _pb_f32_one]
    ja      .sp_inv

    mov     r12, rdi                            ; r12 = ctx
    mov     r13d, esi                           ; r13d = parent_slot_or_neg1

    ; Validate parent & check sequence bounds before allocating anything
    cmp     r13d, -1
    je      .sp_from_root
    test    r13d, r13d
    js      .sp_inv
    cmp     r13d, [r12 + PCTX_B_CAP]
    jae     .sp_inv

    mov     rdi, r12
    mov     esi, r13d
    call    _pb_slot_ptr                        ; rax = parent slot*
    mov     r14, rax                            ; r14 = parent*
    mov     eax, [r14 + PSLOT_STATE]
    cmp     eax, SLOT_ACTIVE
    je      .sp_par_ok
    cmp     eax, SLOT_FINISHED
    jne     .sp_err_state
.sp_par_ok:
    mov     ebx, [r14 + PSLOT_SEQ_POS]
    cmp     ebx, [r12 + PCTX_MAX_SEQ_LEN]
    jae     .sp_err_bounds
    jmp     .sp_find_slot

.sp_from_root:
    xor     r14d, r14d                          ; r14 = NULL (root spawn)
    mov     ebx, [r12 + PCTX_SHARED_PREFIX_LEN]
    cmp     ebx, [r12 + PCTX_MAX_SEQ_LEN]
    jae     .sp_err_bounds

.sp_find_slot:
    ; Pass 1: find lowest SLOT_FREE in 0..b_cap-1
    mov     ecx, [r12 + PCTX_B_CAP]
    xor     ebp, ebp
    lea     rax, [r12 + PCTX_SLOTS_OFF]
.sp_f1:
    cmp     ebp, ecx
    jae     .sp_f2_init
    cmp     dword [rax + PSLOT_STATE], SLOT_FREE
    je      .sp_slot_found
    add     rax, PSLOT_SIZE
    inc     ebp
    jmp     .sp_f1

.sp_f2_init:
    ; Pass 2: recycle lowest SLOT_PRUNED in 0..b_cap-1
    xor     ebp, ebp
    lea     rax, [r12 + PCTX_SLOTS_OFF]
.sp_f2:
    cmp     ebp, ecx
    jae     .sp_err_full
    cmp     dword [rax + PSLOT_STATE], SLOT_PRUNED
    je      .sp_slot_found
    add     rax, PSLOT_SIZE
    inc     ebp
    jmp     .sp_f2

.sp_slot_found:
    ; r15 = dst slot*, ebp = dst slot_id
    mov     r15, rax

    ; Verify free GDN and KV bitmap slots exist BEFORE mutating anything
    mov     eax, [r12 + PCTX_FREE_GDN_MASK]
    test    eax, eax
    jz      .sp_err_full
    mov     ecx, [r12 + PCTX_FREE_KV_MASK]
    test    ecx, ecx
    jz      .sp_err_full

    ; Allocate lowest free GDN slot (edx) and KV slot (r8d)
    bsf     edx, eax
    btr     eax, edx
    mov     [r12 + PCTX_FREE_GDN_MASK], eax

    bsf     r8d, ecx
    btr     ecx, r8d
    mov     [r12 + PCTX_FREE_KV_MASK], ecx

    ; Clear PRUNED/FINISHED mask bits if recycling, set ACTIVE mask bit
    mov     eax, 1
    mov     ecx, ebp
    shl     eax, cl
    not     eax
    and     [r12 + PCTX_PRUNED_MASK], eax
    and     [r12 + PCTX_FINISHED_MASK], eax
    not     eax
    or      [r12 + PCTX_ACTIVE_MASK], eax

    ; Populate dst ParSlot
    mov     dword [r15 + PSLOT_STATE], SLOT_ACTIVE
    mov     [r15 + PSLOT_SLOT_ID], ebp
    mov     [r15 + PSLOT_SEQ_POS], ebx
    mov     dword [r15 + PSLOT_GEN_COUNT], 0
    mov     eax, [rsp + 24]
    mov     [r15 + PSLOT_MAX_TOKENS], eax
    mov     eax, [r12 + PCTX_EOS_TOKEN_ID]
    mov     [r15 + PSLOT_EOS_TOKEN_ID], eax
    mov     [r15 + PSLOT_KV_BLOCK_ID], r8d
    mov     [r15 + PSLOT_GDN_SLOT_ID], edx
    mov     [r15 + PSLOT_FORK_PARENT], r13d
    mov     dword [r15 + PSLOT_REASON_CODE], PAR_REASON_NONE
    mov     rax, [rsp + 16]
    mov     [r15 + PSLOT_PRNG_STATE], rax
    mov     eax, [rsp + 32]
    mov     [r15 + PSLOT_TEMPERATURE], eax
    mov     eax, [rsp + 36]
    mov     [r15 + PSLOT_TOP_P], eax
    mov     eax, [rsp + 28]
    mov     [r15 + PSLOT_TOP_K], eax
    mov     [r15 + PSLOT_SHARED_PREFIX_LEN], ebx
    mov     eax, PSLOT_FLG_ACTIVE
    test    ebx, ebx
    jz      .sp_set_slot_flgs
    or      eax, PSLOT_FLG_SHARED_PFX_REF
.sp_set_slot_flgs:
    mov     [r15 + PSLOT_FLAGS], eax

    test    r14, r14
    jz      .sp_init_root_fields

    ; Inherit dynamic trajectory state from parent slot (r14)
    mov     eax, [r14 + PSLOT_LAST_TOKEN]
    mov     [r15 + PSLOT_LAST_TOKEN], eax
    mov     eax, [r14 + PSLOT_LOOP_PASSES]
    mov     [r15 + PSLOT_LOOP_PASSES], eax
    mov     rax, [r14 + PSLOT_LOGPROB_SUM]
    mov     [r15 + PSLOT_LOGPROB_SUM], rax
    mov     eax, [r14 + PSLOT_ENTROPY_EMA]
    mov     [r15 + PSLOT_ENTROPY_EMA], eax
    mov     rax, [r14 + PSLOT_PFX_HANDLE]
    mov     [r15 + PSLOT_PFX_HANDLE], rax
    mov     r9d, [r14 + PSLOT_GDN_SLOT_ID]      ; src_gdn_slot
    mov     r10d, [r14 + PSLOT_KV_BLOCK_ID]     ; src_kv_slot
    xor     r11d, r11d                          ; copy_flags
    cmp     r9d, PAR_INVALID_SLOT
    je      .sp_chk_par_kv
    or      r11d, PCOPY_FLG_CLONE_GDN
.sp_chk_par_kv:
    test    ebx, ebx
    jz      .sp_update_refs
    or      r11d, PCOPY_FLG_COW_KV_PREFIX
    jmp     .sp_update_refs

.sp_init_root_fields:
    mov     dword [r15 + PSLOT_LAST_TOKEN], -1
    mov     dword [r15 + PSLOT_LOOP_PASSES], 1
    xor     eax, eax
    mov     [r15 + PSLOT_LOGPROB_SUM], rax
    mov     [r15 + PSLOT_ENTROPY_EMA], eax
    mov     rax, -1
    mov     [r15 + PSLOT_PFX_HANDLE], rax
    mov     r9d, [r12 + PCTX_ROOT_GDN_SLOT]
    mov     r10d, [r12 + PCTX_ROOT_KV_SLOT]
    mov     r11d, PCOPY_FLG_FROM_ROOT
    cmp     r9d, PAR_INVALID_SLOT
    je      .sp_chk_root_kv
    or      r11d, PCOPY_FLG_CLONE_GDN
.sp_chk_root_kv:
    test    ebx, ebx
    jz      .sp_update_refs
    or      r11d, PCOPY_FLG_COW_KV_PREFIX

.sp_update_refs:
    inc     dword [r12 + PCTX_B_ACTIVE]
    inc     dword [r12 + PCTX_TOTAL_SPAWNED]
    test    ebx, ebx
    jz      .sp_skip_pfx_ref
    inc     dword [r12 + PCTX_SHARED_PFX_REFCNT]
.sp_skip_pfx_ref:
    mov     eax, r8d
    mov     dword [r12 + PCTX_KV_REFCNT + rax*4], 1

    ; Populate ctx->last_copy_op
    lea     rcx, [r12 + PCTX_LAST_COPY_OP]
    mov     [rcx + PCOPY_SRC_GDN_SLOT], r9d
    mov     [rcx + PCOPY_DST_GDN_SLOT], edx
    mov     [rcx + PCOPY_KV_PREFIX_LEN], ebx
    mov     [rcx + PCOPY_SRC_KV_SLOT], r10d
    mov     [rcx + PCOPY_DST_KV_SLOT], r8d
    mov     [rcx + PCOPY_FLAGS], r11d
    mov     [rcx + PCOPY_SRC_SLOT_ID], r13d
    mov     [rcx + PCOPY_DST_SLOT_ID], ebp

    ; If caller provided out_copy_op != NULL, copy 32 B out
    mov     rsi, [rsp + 0]
    test    rsi, rsi
    jz      .sp_write_id
    mov     rax, [rcx + 0]
    mov     [rsi + 0], rax
    mov     rax, [rcx + 8]
    mov     [rsi + 8], rax
    mov     rax, [rcx + 16]
    mov     [rsi + 16], rax
    mov     rax, [rcx + 24]
    mov     [rsi + 24], rax

.sp_write_id:
    mov     rax, [rsp + 8]
    mov     [rax], ebp
    xor     eax, eax
    jmp     .sp_ret

.sp_inv:
    mov     eax, PAR_ERR_INVALID
    jmp     .sp_ret
.sp_err_state:
    mov     eax, PAR_ERR_STATE
    jmp     .sp_ret
.sp_err_bounds:
    mov     eax, PAR_ERR_BOUNDS
    jmp     .sp_ret
.sp_err_full:
    mov     eax, PAR_ERR_FULL
.sp_ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; 3. par_batch_kill_slot
; int32_t par_batch_kill_slot(ParBatchCtx *ctx [rdi], int32_t slot_id [esi],
;                             uint32_t reason_code [edx])
; Immediately marks SLOT_PRUNED, decrements shared KV refcounts, and releases
; GDN/KV slot bits back to free bitmaps for instant batch-width reclamation.
; ============================================================================
par_batch_kill_slot:
    test    rdi, rdi
    jz      .ks_inv
    cmp     dword [rdi + PCTX_MAGIC], PAR_CTX_MAGIC
    jne     .ks_inv
    test    esi, esi
    js      .ks_inv
    cmp     esi, [rdi + PCTX_B_CAP]
    jae     .ks_inv

    call    _pb_slot_ptr                        ; rax = slot*
    mov     r8d, [rax + PSLOT_STATE]
    cmp     r8d, SLOT_ACTIVE
    je      .ks_was_active
    cmp     r8d, SLOT_FINISHED
    jne     .ks_err_state
    ; Clear FINISHED bit
    mov     r9d, 1
    mov     ecx, esi
    shl     r9d, cl
    not     r9d
    and     [rdi + PCTX_FINISHED_MASK], r9d
    jmp     .ks_release

.ks_was_active:
    cmp     dword [rdi + PCTX_B_ACTIVE], 0
    je      .ks_clr_act
    dec     dword [rdi + PCTX_B_ACTIVE]
.ks_clr_act:
    mov     r9d, 1
    mov     ecx, esi
    shl     r9d, cl
    not     r9d
    and     [rdi + PCTX_ACTIVE_MASK], r9d

.ks_release:
    ; Mark SLOT_PRUNED and set PRUNED mask bit
    mov     dword [rax + PSLOT_STATE], SLOT_PRUNED
    mov     [rax + PSLOT_REASON_CODE], edx
    mov     r9d, 1
    mov     ecx, esi
    shl     r9d, cl
    or      [rdi + PCTX_PRUNED_MASK], r9d

    ; Release GDN slot back to free_gdn_mask immediately
    mov     ecx, [rax + PSLOT_GDN_SLOT_ID]
    cmp     ecx, PAR_MAX_BATCH
    jae     .ks_rel_kv
    bts     dword [rdi + PCTX_FREE_GDN_MASK], ecx
    mov     dword [rax + PSLOT_GDN_SLOT_ID], PAR_INVALID_SLOT

.ks_rel_kv:
    ; Decrement KV slot refcount & release KV slot back to free_kv_mask immediately
    mov     ecx, [rax + PSLOT_KV_BLOCK_ID]
    cmp     ecx, PAR_MAX_BATCH
    jae     .ks_rel_pfx
    mov     r9d, [rdi + PCTX_KV_REFCNT + rcx*4]
    test    r9d, r9d
    jz      .ks_kv_bit
    dec     r9d
    mov     [rdi + PCTX_KV_REFCNT + rcx*4], r9d
.ks_kv_bit:
    bts     dword [rdi + PCTX_FREE_KV_MASK], ecx
    mov     dword [rax + PSLOT_KV_BLOCK_ID], PAR_INVALID_SLOT

.ks_rel_pfx:
    ; Decrement shared prefix refcount if held by this slot
    mov     r9d, [rax + PSLOT_FLAGS]
    test    r9d, PSLOT_FLG_SHARED_PFX_REF
    jz      .ks_clr_flgs
    cmp     dword [rdi + PCTX_SHARED_PFX_REFCNT], 0
    je      .ks_clr_flgs
    dec     dword [rdi + PCTX_SHARED_PFX_REFCNT]
.ks_clr_flgs:
    and     dword [rax + PSLOT_FLAGS], ~(PSLOT_FLG_ACTIVE | PSLOT_FLG_SHARED_PFX_REF)
    inc     dword [rdi + PCTX_TOTAL_PRUNED]
    xor     eax, eax
    ret

.ks_err_state:
    mov     eax, PAR_ERR_STATE
    ret
.ks_inv:
    mov     eax, PAR_ERR_INVALID
    ret

; ============================================================================
; 4. par_batch_build_step_plan
; int32_t par_batch_build_step_plan(const ParBatchCtx *ctx [rdi],
;                                   ParStepPlan *out [rsi]) -> B_eff or <0
; Compacts SLOT_ACTIVE trajectories into dense 0..B_eff-1 arrays and selects
; optimal SM70 GEMV/HMMA tile width (`tile_bn`: 0, 1, 16, or 32).
; ============================================================================
par_batch_build_step_plan:
    push    rbx
    push    r12
    push    r13

    test    rdi, rdi
    jz      .bp_inv
    cmp     dword [rdi + PCTX_MAGIC], PAR_CTX_MAGIC
    jne     .bp_inv
    test    rsi, rsi
    jz      .bp_inv

    mov     r12, rdi                            ; ctx
    mov     r13, rsi                            ; out

    ; Zero ParStepPlan (448 B = 56 qwords)
    mov     rdi, r13
    xor     eax, eax
    mov     ecx, (PPLAN_SIZE / 8)
    cld
    rep     stosq

    mov     ecx, [r12 + PCTX_B_CAP]
    xor     edx, edx                            ; s = 0..b_cap-1
    xor     ebx, ebx                            ; b_eff = 0
    xor     r8d, r8d                            ; active_mask = 0
    xor     r9d, r9d                            ; max_loop_passes = 0
    lea     r10, [r12 + PCTX_SLOTS_OFF]

.bp_lp:
    cmp     edx, ecx
    jae     .bp_done
    cmp     dword [r10 + PSLOT_STATE], SLOT_ACTIVE
    jne     .bp_next

    mov     [r13 + PPLAN_ACTIVE_SLOT_IDS + rbx*4], edx
    mov     eax, [r10 + PSLOT_LAST_TOKEN]
    mov     [r13 + PPLAN_INPUT_TOKENS + rbx*4], eax
    mov     eax, [r10 + PSLOT_SEQ_POS]
    mov     [r13 + PPLAN_SEQ_POSITIONS + rbx*4], eax
    mov     eax, [r10 + PSLOT_GDN_SLOT_ID]
    mov     [r13 + PPLAN_GDN_SLOT_IDS + rbx*4], eax
    mov     eax, [r10 + PSLOT_KV_BLOCK_ID]
    mov     [r13 + PPLAN_KV_SLOT_IDS + rbx*4], eax
    mov     eax, [r10 + PSLOT_LOOP_PASSES]
    mov     [r13 + PPLAN_LOOP_PASSES + rbx*4], eax
    cmp     eax, r9d
    cmova   r9d, eax
    bts     r8d, edx
    inc     ebx
.bp_next:
    add     r10, PSLOT_SIZE
    inc     edx
    jmp     .bp_lp

.bp_done:
    mov     [r13 + PPLAN_B_EFF], ebx
    mov     eax, [r12 + PCTX_SPEC_K]
    test    eax, eax
    jnz     .bp_sk_ok
    mov     eax, 1
.bp_sk_ok:
    mov     [r13 + PPLAN_SPEC_K], eax
    mov     [r13 + PPLAN_MAX_LOOP_PASSES], r9d
    mov     [r13 + PPLAN_ACTIVE_MASK], r8d

    ; Select optimal SM70 GEMV/HMMA tile_bn:
    ;   B_eff == 0               -> 0
    ;   B_eff * spec_k > 16      -> 32 (k_gemv_bn32_hmma_*_sm70)
    ;   B_eff == 1 && spec_k==1  -> 1  (single-token decode GEMV)
    ;   otherwise (2..16 tokens) -> 16 (k_gemv_bn16_hmma_*_sm70)
    xor     edx, edx
    test    ebx, ebx
    jz      .bp_set_tile
    imul    eax, ebx                            ; eff_tokens = B_eff * spec_k
    cmp     eax, 16
    ja      .bp_tile32
    cmp     eax, 1
    je      .bp_tile1
    mov     edx, 16
    jmp     .bp_set_tile
.bp_tile1:
    mov     edx, 1
    jmp     .bp_set_tile
.bp_tile32:
    mov     edx, 32
.bp_set_tile:
    mov     [r13 + PPLAN_TILE_BN], edx
    mov     eax, ebx                            ; return B_eff
    pop     r13
    pop     r12
    pop     rbx
    ret

.bp_inv:
    mov     eax, PAR_ERR_INVALID
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; 5. par_batch_commit_tokens
; int32_t par_batch_commit_tokens(ParBatchCtx *ctx [rdi],
;                                 const ParStepPlan *plan [rsi],
;                                 const int32_t *sampled_tokens [rdx],
;                                 const float *token_logprobs [rcx],
;                                 int32_t *out_finished_mask [r8]) -> b_active or <0
; Atomically pre-validates plan before mutating state; advances seq_pos,
; gen_count, logprob_sum (f64), entropy_ema (f32), and detects EOS / max_tokens
; / max_seq_len termination.
; ============================================================================
par_batch_commit_tokens:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    test    rdi, rdi
    jz      .ct_inv
    cmp     dword [rdi + PCTX_MAGIC], PAR_CTX_MAGIC
    jne     .ct_inv
    test    rsi, rsi
    jz      .ct_inv

    mov     r12, rdi                            ; ctx
    mov     r13, rsi                            ; plan
    mov     r14, rdx                            ; sampled_tokens
    mov     r15, rcx                            ; token_logprobs (nullable)
    mov     rbx, r8                             ; out_finished_mask (nullable)

    mov     ebp, [r13 + PPLAN_B_EFF]
    cmp     ebp, [r12 + PCTX_B_CAP]
    ja      .ct_inv
    test    ebp, ebp
    jz      .ct_empty
    test    r14, r14
    jz      .ct_inv

    ; Pass 1: atomic validation of every slot_id in plan (bounds, uniqueness, SLOT_ACTIVE)
    xor     r9d, r9d                            ; seen_mask
    xor     r10d, r10d                          ; k = 0..b_eff-1
.ct_val_lp:
    cmp     r10d, ebp
    jae     .ct_apply
    mov     esi, [r13 + PPLAN_ACTIVE_SLOT_IDS + r10*4]
    cmp     esi, [r12 + PCTX_B_CAP]
    jae     .ct_inv
    bt      r9d, esi
    jc      .ct_inv                             ; duplicate slot_id in plan!
    bts     r9d, esi
    mov     rdi, r12
    call    _pb_slot_ptr
    cmp     dword [rax + PSLOT_STATE], SLOT_ACTIVE
    jne     .ct_err_state
    inc     r10d
    jmp     .ct_val_lp

.ct_apply:
    xor     r9d, r9d                            ; fin_mask = 0
    xor     r10d, r10d                          ; k = 0..b_eff-1
.ct_lp:
    cmp     r10d, ebp
    jae     .ct_done
    mov     esi, [r13 + PPLAN_ACTIVE_SLOT_IDS + r10*4]
    mov     rdi, r12
    call    _pb_slot_ptr                        ; rax = slot*

    ; Advance last_token, seq_pos, gen_count
    mov     edx, [r14 + r10*4]                  ; tok
    mov     [rax + PSLOT_LAST_TOKEN], edx
    inc     dword [rax + PSLOT_SEQ_POS]
    inc     dword [rax + PSLOT_GEN_COUNT]

    ; Optional logprob_sum (f64) & entropy_ema (f32) update (NaN/Inf-guarded!)
    test    r15, r15
    jz      .ct_chk_term
    mov     ecx, [r15 + r10*4]
    mov     r11d, ecx
    and     r11d, 0x7f800000
    cmp     r11d, 0x7f800000
    je      .ct_chk_term                        ; skip NaN / +-Inf!
    movd    xmm0, ecx
    cvtss2sd xmm1, xmm0
    addsd   xmm1, [rax + PSLOT_LOGPROB_SUM]
    movsd   [rax + PSLOT_LOGPROB_SUM], xmm1

    ; entropy_ema = 0.8f * ema + 0.2f * max(0.0f, -lp)
    xorps   xmm2, xmm2
    subss   xmm2, xmm0                          ; -lp
    maxss   xmm2, [rel _pb_f32_zero]
    mulss   xmm2, [rel _pb_f32_ema_new]
    movss   xmm3, [rax + PSLOT_ENTROPY_EMA]
    mulss   xmm3, [rel _pb_f32_ema_keep]
    addss   xmm3, xmm2
    movss   [rax + PSLOT_ENTROPY_EMA], xmm3

.ct_chk_term:
    ; Priority: 1) EOS, 2) max_tokens, 3) max_seq_len
    xor     r11d, r11d                          ; reason = 0 (still active)
    mov     ecx, [rax + PSLOT_EOS_TOKEN_ID]
    test    ecx, ecx
    js      .ct_chk_maxtok
    cmp     edx, ecx
    jne     .ct_chk_maxtok
    mov     r11d, PAR_REASON_EOS
    jmp     .ct_mark_fin

.ct_chk_maxtok:
    mov     ecx, [rax + PSLOT_MAX_TOKENS]
    test    ecx, ecx
    jz      .ct_chk_maxseq
    cmp     [rax + PSLOT_GEN_COUNT], ecx
    jb      .ct_chk_maxseq
    mov     r11d, PAR_REASON_MAX_TOKENS
    jmp     .ct_mark_fin

.ct_chk_maxseq:
    mov     ecx, [r12 + PCTX_MAX_SEQ_LEN]
    cmp     [rax + PSLOT_SEQ_POS], ecx
    jb      .ct_next
    mov     r11d, PAR_REASON_MAX_SEQ

.ct_mark_fin:
    mov     dword [rax + PSLOT_STATE], SLOT_FINISHED
    mov     [rax + PSLOT_REASON_CODE], r11d
    and     dword [rax + PSLOT_FLAGS], ~PSLOT_FLG_ACTIVE
    cmp     dword [r12 + PCTX_B_ACTIVE], 0
    je      .ct_fin_masks
    dec     dword [r12 + PCTX_B_ACTIVE]
.ct_fin_masks:
    inc     dword [r12 + PCTX_TOTAL_FINISHED]
    mov     ecx, esi
    mov     edx, 1
    shl     edx, cl
    or      r9d, edx                            ; fin_mask |= (1 << slot_id)
    or      [r12 + PCTX_FINISHED_MASK], edx
    not     edx
    and     [r12 + PCTX_ACTIVE_MASK], edx

.ct_next:
    inc     r10d
    jmp     .ct_lp

.ct_done:
    inc     dword [r12 + PCTX_TOTAL_STEPS]
    mov     eax, ebp
    add     [r12 + PCTX_TOTAL_TOKENS_COMMIT], rax
    test    rbx, rbx
    jz      .ct_ret_act
    mov     [rbx], r9d
.ct_ret_act:
    mov     eax, [r12 + PCTX_B_ACTIVE]
    jmp     .ct_exit

.ct_empty:
    test    rbx, rbx
    jz      .ct_ret_act
    mov     dword [rbx], 0
    jmp     .ct_ret_act

.ct_err_state:
    mov     eax, PAR_ERR_STATE
    jmp     .ct_exit
.ct_inv:
    mov     eax, PAR_ERR_INVALID
.ct_exit:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; 6. par_batch_sample_row_f32
; int32_t par_batch_sample_row_f32(const float *logits [rdi],
;                                  int32_t vocab_n [esi],
;                                  float temp [xmm0], float top_p [xmm1],
;                                  int32_t top_k [edx],
;                                  uint64_t *prng_state [rcx],
;                                  float *out_logprob [r8]) -> token_id or <0
;
; Stack layout: 100% 16B-aligned. Zero heap / zero syscalls for:
;   - greedy (temp <= 0 or NaN)
;   - top_k <= 64
;   - top_k == 0 or top_k >= vocab_n (full vocab)
; Uses temporary SYS_mmap/SYS_munmap ONLY when 64 < top_k < vocab_n.
; ============================================================================
; Stack frame offsets (total 1672 B + 6 pushes (48 B) + ret (8 B) = 1728 B = 108*16):
%define SM_STK_VALS                     0           ; float[64]  (256 B)
%define SM_STK_IDXS                     256         ; i32[64]    (256 B)
%define SM_STK_W                        512         ; f64[64]    (512 B)
%define SM_STK_SCALED                   1024        ; f64[64]    (512 B)
%define SM_PRNG_PTR                     1536        ; u64
%define SM_OUT_LP_PTR                   1544        ; u64
%define SM_MMAP_BASE                    1552        ; u64 (0 if stack-only)
%define SM_MMAP_BYTES                   1560        ; u64
%define SM_VALS_PTR                     1568        ; u64
%define SM_IDXS_PTR                     1576        ; u64
%define SM_W_PTR                        1584        ; u64
%define SM_SCALED_PTR                   1592        ; u64
%define SM_TEMP_F64                     1600        ; f64
%define SM_TOPP_F64                     1608        ; f64
%define SM_MAX_F64                      1616        ; f64
%define SM_SUM_F64                      1624        ; f64
%define SM_TOPP_ACTIVE                  1632        ; u32
%define SM_K_CAP                        1636        ; u32
%define SM_BS_THRESH                    1640        ; f64 exact top_p * full_sum_w
%define SM_BS_SUM_SCR                   1648        ; f64 binary-search / strict sum
%define SM_BS_W_TAU                     1656        ; f64 weight at boundary tau
%define SM_BS_LO_ORD                    1664        ; u32 ordered f32 low bound
%define SM_BS_HI_ORD                    1668        ; u32 ordered f32 high / n_tau_take
%define SM_FRAME_BYTES                  1672

par_batch_sample_row_f32:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, SM_FRAME_BYTES                 ; 8 + 48 + 1640 = 1696 (16B-aligned!)

    mov     qword [rsp + SM_MMAP_BASE], 0
    mov     qword [rsp + SM_MMAP_BYTES], 0
    mov     dword [rsp + SM_TOPP_ACTIVE], 0
    mov     [rsp + SM_PRNG_PTR], rcx
    mov     [rsp + SM_OUT_LP_PTR], r8

    test    rdi, rdi
    jz      .sr_inv
    test    esi, esi
    jle     .sr_inv

    mov     r12, rdi                            ; r12 = logits
    mov     r13d, esi                           ; r13d = vocab_n
    mov     r14d, edx                           ; r14d = top_k

    ; Classify top_p (xmm1) up-front so every temp > 0 branch sees valid state
    movd    eax, xmm1
    mov     ecx, eax
    and     ecx, 0x7fffffff
    cmp     ecx, 0x7f800000
    jae     .sr_topp_done
    ucomiss xmm1, [rel _pb_f32_zero]
    jbe     .sr_topp_done
    ucomiss xmm1, [rel _pb_f32_one]
    jae     .sr_topp_done
    cvtss2sd xmm2, xmm1
    movsd   [rsp + SM_TOPP_F64], xmm2
    mov     dword [rsp + SM_TOPP_ACTIVE], 1
.sr_topp_done:

    ; Classify temp (xmm0)
    movd    eax, xmm0
    mov     ecx, eax
    and     ecx, 0x7fffffff
    cmp     ecx, 0x7f800000
    ja      .sr_greedy                          ; NaN -> greedy
    test    ecx, ecx
    jz      .sr_greedy                          ; +-0.0f -> greedy
    test    eax, 0x80000000
    jnz     .sr_greedy                          ; negative (incl -Inf) -> greedy

    ; Positive temp (finite OR +Inf: (x - max) / +Inf = +-0.0 -> +0.0 -> exp = 1.0,
    ; preserving exact top_k & top_p truncation uniformly over highest raw logits!)
    cvtss2sd xmm2, xmm0
    movsd   [rsp + SM_TEMP_F64], xmm2

    ; Single-element vocab or top_k == 1 -> fast top-1 selection
    cmp     r13d, 1
    je      .sr_top1_temp
    cmp     r14d, 1
    je      .sr_top1_temp

    ; Normalize top_k: if top_k <= 0 or top_k >= vocab_n -> full-vocab (0)
    test    r14d, r14d
    jle     .sr_k_full
    cmp     r14d, r13d
    jl      .sr_k_bounded
.sr_k_full:
    ; If vocab_n <= 64, use exact stack top-K with K = vocab_n!
    cmp     r13d, PAR_MAX_TOPK_STACK
    jle     .sr_use_stack_full
    jmp     .sr_full_vocab_large

.sr_use_stack_full:
    mov     r14d, r13d                          ; K_eff = vocab_n <= 64

.sr_k_bounded:
    ; Bounded top-K sampling: 2 <= r14d <= vocab_n
    cmp     r14d, PAR_MAX_TOPK_STACK
    ja      .sr_alloc_mmap_k
    lea     rax, [rsp + SM_STK_VALS]
    mov     [rsp + SM_VALS_PTR], rax
    lea     rax, [rsp + SM_STK_IDXS]
    mov     [rsp + SM_IDXS_PTR], rax
    lea     rax, [rsp + SM_STK_W]
    mov     [rsp + SM_W_PTR], rax
    lea     rax, [rsp + SM_STK_SCALED]
    mov     [rsp + SM_SCALED_PTR], rax
    mov     dword [rsp + SM_K_CAP], PAR_MAX_TOPK_STACK
    jmp     .sr_topk_scan

.sr_alloc_mmap_k:
    ; 64 < K_eff < vocab_n -> temporary anonymous mmap (unmapped before return)
    mov     eax, r14d
    add     eax, 1
    and     eax, ~1                             ; even K_cap for 8B alignment
    mov     [rsp + SM_K_CAP], eax
    mov     ecx, eax
    imul    rcx, rcx, 24                        ; 4+4+8+8 B per entry
    add     rcx, 4095
    and     rcx, ~4095
    mov     [rsp + SM_MMAP_BYTES], rcx
    mov     eax, SYS_mmap
    xor     edi, edi
    mov     rsi, rcx
    mov     edx, PROT_RW
    mov     r10d, MAP_PRIV_ANON
    mov     r8, -1
    xor     r9d, r9d
    syscall
    cmp     rax, -4095
    jae     .sr_mmap_err
    mov     [rsp + SM_MMAP_BASE], rax
    mov     [rsp + SM_VALS_PTR], rax
    mov     ecx, [rsp + SM_K_CAP]
    lea     rdx, [rax + rcx*4]
    mov     [rsp + SM_IDXS_PTR], rdx
    lea     rdx, [rax + rcx*8]
    mov     [rsp + SM_W_PTR], rdx
    shl     rcx, 4
    lea     rdx, [rax + rcx]
    mov     [rsp + SM_SCALED_PTR], rdx

.sr_topk_scan:
    ; Single scan over logits[0..r13d-1]:
    ;   - Collects +Inf count (ebp) & indices (stored in idxs[] when ebp > 0)
    ;   - Collects sorted descending top-r14d finite (vals, idxs), count in ebx
    mov     r8, [rsp + SM_VALS_PTR]
    mov     r9, [rsp + SM_IDXS_PTR]
    xor     ebx, ebx                            ; n_fin_kept = 0
    xor     ebp, ebp                            ; n_pos_inf = 0
    xor     r10d, r10d                          ; j = 0..vocab_n-1
.sr_tk_lp:
    cmp     r10d, r13d
    jae     .sr_tk_scan_done
    mov     eax, [r12 + r10*4]
    mov     ecx, eax
    and     ecx, 0x7fffffff
    cmp     ecx, 0x7f800000
    ja      .sr_tk_next                         ; skip NaN
    je      .sr_tk_inf
    test    ebp, ebp
    jnz     .sr_tk_next                         ; +Inf already dominates finite!

    movd    xmm0, eax
    cmp     ebx, r14d
    jb      .sr_tk_ins
    ucomiss xmm0, [r8 + rbx*4 - 4]
    jbe     .sr_tk_next                         ; fast reject (ties favor earlier idx)
    lea     r11d, [rbx - 1]
    jmp     .sr_tk_shift
.sr_tk_ins:
    mov     r11d, ebx
    inc     ebx
.sr_tk_shift:
    test    r11d, r11d
    jz      .sr_tk_put
    movss   xmm1, [r8 + r11*4 - 4]
    ucomiss xmm0, xmm1
    jbe     .sr_tk_put
    movss   [r8 + r11*4], xmm1
    mov     edx, [r9 + r11*4 - 4]
    mov     [r9 + r11*4], edx
    dec     r11d
    jmp     .sr_tk_shift
.sr_tk_put:
    movss   [r8 + r11*4], xmm0
    mov     [r9 + r11*4], r10d
    jmp     .sr_tk_next

.sr_tk_inf:
    cmp     eax, 0x7f800000
    jne     .sr_tk_next                         ; -Inf skipped
    cmp     ebp, r14d
    jae     .sr_tk_inf_cnt
    mov     [r9 + rbp*4], r10d                  ; reuse idxs[] for +Inf tokens!
.sr_tk_inf_cnt:
    inc     ebp
.sr_tk_next:
    inc     r10d
    jmp     .sr_tk_lp

.sr_tk_scan_done:
    test    ebp, ebp
    jnz     .sr_handle_posinf_topk
    test    ebx, ebx
    jz      .sr_all_invalid_temp

    ; Compute FP64 scaled[] & w[] over kept finite top-K [0..ebx-1]
    mov     r8, [rsp + SM_VALS_PTR]
    mov     r10, [rsp + SM_W_PTR]
    mov     r11, [rsp + SM_SCALED_PTR]
    cvtss2sd xmm0, [r8]                         ; max_v = vals[0]
    movsd   [rsp + SM_MAX_F64], xmm0
    xorpd   xmm1, xmm1
    movsd   [rsp + SM_SUM_F64], xmm1
    xor     r15d, r15d                          ; i = 0..ebx-1
.sr_tk_exp_lp:
    cmp     r15d, ebx
    jae     .sr_tk_exp_done
    cvtss2sd xmm0, [r8 + r15*4]
    subsd   xmm0, [rsp + SM_MAX_F64]
    divsd   xmm0, [rsp + SM_TEMP_F64]
    addsd   xmm0, [rel _pb_f64_zero]            ; canonicalize -0.0 -> +0.0 (temp=+Inf)
    movsd   [r11 + r15*8], xmm0
    call    _pb_exp_neg_f64
    movsd   [r10 + r15*8], xmm0
    addsd   xmm0, [rsp + SM_SUM_F64]
    movsd   [rsp + SM_SUM_F64], xmm0
    inc     r15d
    jmp     .sr_tk_exp_lp

.sr_tk_exp_done:
    ; Nucleus top_p truncation over sorted [0..ebx-1]
    mov     r10, [rsp + SM_W_PTR]
    movsd   xmm5, [rsp + SM_SUM_F64]            ; nuc_sum = total_w
    mov     ebp, ebx                            ; m = ebx
    cmp     dword [rsp + SM_TOPP_ACTIVE], 0
    je      .sr_tk_sample
    movsd   xmm4, [rsp + SM_TOPP_F64]
    mulsd   xmm4, xmm5                          ; thresh = top_p * total_w
    xorpd   xmm5, xmm5                          ; nuc_sum = 0.0
    xor     ebp, ebp
.sr_tk_nuc_lp:
    cmp     ebp, ebx
    jae     .sr_tk_sample
    addsd   xmm5, [r10 + rbp*8]
    inc     ebp
    ucomisd xmm5, xmm4
    jb      .sr_tk_nuc_lp

.sr_tk_sample:
    ; Draw u in [0, 1) via SplitMix64, target = u * nuc_sum (xmm5)
    movsd   [rsp + SM_SUM_F64], xmm5            ; save nuc_sum
    mov     rdi, [rsp + SM_PRNG_PTR]
    call    _pb_splitmix64_f64                  ; xmm0 = u
    mulsd   xmm0, [rsp + SM_SUM_F64]            ; target = u * nuc_sum
    mov     r10, [rsp + SM_W_PTR]
    xorpd   xmm1, xmm1                          ; acc = 0.0
    xor     r15d, r15d                          ; i = 0..m-1
    xor     eax, eax                            ; last_nz = 0 (never select zero-weight tail!)
.sr_tk_pick_lp:
    cmp     r15d, ebp
    jae     .sr_tk_use_last_nz
    movsd   xmm2, [r10 + r15*8]
    ucomisd xmm2, [rel _pb_f64_zero]
    jbe     .sr_tk_pick_nxt
    mov     eax, r15d
    addsd   xmm1, xmm2
    ucomisd xmm0, xmm1
    jb      .sr_tk_picked
.sr_tk_pick_nxt:
    inc     r15d
    jmp     .sr_tk_pick_lp
.sr_tk_use_last_nz:
    mov     r15d, eax

.sr_tk_picked:
    mov     r9, [rsp + SM_IDXS_PTR]
    mov     ebx, [r9 + r15*4]                   ; token_id = idxs[chosen]
    mov     rax, [rsp + SM_OUT_LP_PTR]
    test    rax, rax
    jz      .sr_ret_tok_ebx
    ; logprob = scaled[chosen] - ln(nuc_sum)
    movsd   xmm0, [rsp + SM_SUM_F64]
    call    _pb_ln_pos_f64                      ; xmm0 = ln(nuc_sum)
    mov     r11, [rsp + SM_SCALED_PTR]
    movsd   xmm1, [r11 + r15*8]
    subsd   xmm1, xmm0
    cvtsd2ss xmm1, xmm1
    mov     rax, [rsp + SM_OUT_LP_PTR]
    movss   [rax], xmm1
    jmp     .sr_ret_tok_ebx

; --- +Inf handling inside bounded top-K ---
.sr_handle_posinf_topk:
    cmp     ebp, r14d
    cmova   ebp, r14d                           ; eff_c = min(n_pos_inf, K_eff)
    cmp     dword [rsp + SM_TOPP_ACTIVE], 0
    je      .sr_inf_tk_pick
    cvtsi2sd xmm0, ebp
    mulsd   xmm0, [rsp + SM_TOPP_F64]
    cvttsd2si eax, xmm0
    cvtsi2sd xmm1, eax
    ucomisd xmm0, xmm1
    jbe     .sr_inf_tk_m
    inc     eax
.sr_inf_tk_m:
    cmp     eax, 1
    jge     .sr_inf_tk_mc
    mov     eax, 1
.sr_inf_tk_mc:
    cmp     eax, ebp
    cmovg   eax, ebp
    mov     ebp, eax
.sr_inf_tk_pick:
    mov     rdi, [rsp + SM_PRNG_PTR]
    call    _pb_splitmix64_f64
    cvtsi2sd xmm1, ebp
    mulsd   xmm0, xmm1
    cvttsd2si eax, xmm0
    cmp     eax, ebp
    jl      .sr_inf_tk_ok
    lea     eax, [ebp - 1]
.sr_inf_tk_ok:
    mov     r9, [rsp + SM_IDXS_PTR]
    mov     ebx, [r9 + rax*4]
    mov     rax, [rsp + SM_OUT_LP_PTR]
    test    rax, rax
    jz      .sr_ret_tok_ebx
    cvtsi2sd xmm0, ebp
    call    _pb_ln_pos_f64
    xorpd   xmm1, xmm1
    subsd   xmm1, xmm0                          ; 0.0 - ln(m) (canonical +0.0 if m==1)
    cvtsd2ss xmm1, xmm1
    mov     rax, [rsp + SM_OUT_LP_PTR]
    movss   [rax], xmm1
    jmp     .sr_ret_tok_ebx

; --- Full-vocab sampling for vocab_n > 64 (top_k == 0 or >= vocab_n, ZERO heap/mmap!) ---
.sr_full_vocab_large:
    lea     rax, [rsp + SM_STK_VALS]
    mov     [rsp + SM_VALS_PTR], rax
    lea     rax, [rsp + SM_STK_IDXS]
    mov     [rsp + SM_IDXS_PTR], rax
    lea     rax, [rsp + SM_STK_W]
    mov     [rsp + SM_W_PTR], rax
    lea     rax, [rsp + SM_STK_SCALED]
    mov     [rsp + SM_SCALED_PTR], rax

    ; Pass 1: find +Inf count (ebp) AND sorted top-64 finite (vals, idxs)
    mov     r8, [rsp + SM_VALS_PTR]
    mov     r9, [rsp + SM_IDXS_PTR]
    xor     ebx, ebx                            ; n_top64 = 0..64
    xor     ebp, ebp                            ; n_pos_inf = 0
    xor     r10d, r10d                          ; j = 0..vocab_n-1
.sr_fv_p1:
    cmp     r10d, r13d
    jae     .sr_fv_p1_done
    mov     eax, [r12 + r10*4]
    mov     ecx, eax
    and     ecx, 0x7fffffff
    cmp     ecx, 0x7f800000
    ja      .sr_fv_p1_next
    je      .sr_fv_p1_inf
    test    ebp, ebp
    jnz     .sr_fv_p1_next

    movd    xmm0, eax
    cmp     ebx, PAR_MAX_TOPK_STACK
    jb      .sr_fv_ins
    ucomiss xmm0, [r8 + rbx*4 - 4]
    jbe     .sr_fv_p1_next
    lea     r11d, [rbx - 1]
    jmp     .sr_fv_shf
.sr_fv_ins:
    mov     r11d, ebx
    inc     ebx
.sr_fv_shf:
    test    r11d, r11d
    jz      .sr_fv_put
    movss   xmm1, [r8 + r11*4 - 4]
    ucomiss xmm0, xmm1
    jbe     .sr_fv_put
    movss   [r8 + r11*4], xmm1
    mov     edx, [r9 + r11*4 - 4]
    mov     [r9 + r11*4], edx
    dec     r11d
    jmp     .sr_fv_shf
.sr_fv_put:
    movss   [r8 + r11*4], xmm0
    mov     [r9 + r11*4], r10d
    jmp     .sr_fv_p1_next

.sr_fv_p1_inf:
    cmp     eax, 0x7f800000
    jne     .sr_fv_p1_next
    inc     ebp
.sr_fv_p1_next:
    inc     r10d
    jmp     .sr_fv_p1

.sr_fv_p1_done:
    test    ebp, ebp
    jnz     .sr_fv_posinf
    test    ebx, ebx
    jz      .sr_all_invalid_temp

    ; Pass 2: compute full_sum_w across all finite vocab logits
    cvtss2sd xmm0, [r8]                         ; max_v = top64 vals[0]
    movsd   [rsp + SM_MAX_F64], xmm0
    xorpd   xmm1, xmm1
    movsd   [rsp + SM_SUM_F64], xmm1
    xor     r15d, r15d                          ; j = 0..vocab_n-1
.sr_fv_p2:
    cmp     r15d, r13d
    jae     .sr_fv_p2_done
    mov     eax, [r12 + r15*4]
    mov     ecx, eax
    and     ecx, 0x7f800000
    cmp     ecx, 0x7f800000
    je      .sr_fv_p2_next
    cvtss2sd xmm0, [r12 + r15*4]
    subsd   xmm0, [rsp + SM_MAX_F64]
    divsd   xmm0, [rsp + SM_TEMP_F64]
    addsd   xmm0, [rel _pb_f64_zero]
    call    _pb_exp_neg_f64
    addsd   xmm0, [rsp + SM_SUM_F64]
    movsd   [rsp + SM_SUM_F64], xmm0
.sr_fv_p2_next:
    inc     r15d
    jmp     .sr_fv_p2

.sr_fv_p2_done:
    ; If top_p is active, check whether exact full-vocab nucleus lies inside top-64
    cmp     dword [rsp + SM_TOPP_ACTIVE], 0
    je      .sr_fv_pass3

    mov     r8, [rsp + SM_VALS_PTR]
    mov     r10, [rsp + SM_W_PTR]
    mov     r11, [rsp + SM_SCALED_PTR]
    movsd   xmm4, [rsp + SM_TOPP_F64]
    mulsd   xmm4, [rsp + SM_SUM_F64]            ; thresh = top_p * full_sum_w
    movsd   [rsp + SM_BS_THRESH], xmm4
    xorpd   xmm5, xmm5                          ; top64_cum = 0.0
    xor     r15d, r15d
.sr_fv_nuc:
    cmp     r15d, ebx
    jae     .sr_fv_nuc_overflow
    cvtss2sd xmm0, [r8 + r15*4]
    subsd   xmm0, [rsp + SM_MAX_F64]
    divsd   xmm0, [rsp + SM_TEMP_F64]
    addsd   xmm0, [rel _pb_f64_zero]
    movsd   [r11 + r15*8], xmm0
    call    _pb_exp_neg_f64
    movsd   [r10 + r15*8], xmm0
    addsd   xmm5, xmm0
    inc     r15d
    ucomisd xmm5, xmm4
    jb      .sr_fv_nuc
    ; Exact full-vocab nucleus fits inside top-64 with m = r15d, nuc_sum = xmm5!
    mov     ebp, r15d
    jmp     .sr_tk_sample

.sr_fv_nuc_overflow:
    ; If fewer than 64 finite logits existed in total, all of them are already in top-64!
    cmp     ebx, PAR_MAX_TOPK_STACK
    jb      .sr_fv_all_in_top64

    ; Exact zero-allocation full-vocab nucleus binary search over ordered IEEE-754 f32 keys!
    ; Zero heap, zero SYS_mmap: finds largest key tau with sum_{ord >= tau} w_j >= thresh.
    mov     dword [rsp + SM_BS_LO_ORD], 0x00800000 ; ord(-FLT_MAX)
    mov     eax, [r8]                           ; vals[0] == max finite logit
    cmp     eax, 0x80000000
    jne     .sr_bs_hi_nz
    xor     eax, eax
.sr_bs_hi_nz:
    test    eax, eax
    js      .sr_bs_hi_neg
    xor     eax, 0x80000000
    jmp     .sr_bs_hi_st
.sr_bs_hi_neg:
    not     eax
.sr_bs_hi_st:
    mov     [rsp + SM_BS_HI_ORD], eax

.sr_bs_lp:
    mov     r8d, [rsp + SM_BS_LO_ORD]
    mov     r9d, [rsp + SM_BS_HI_ORD]
    cmp     r8d, r9d
    jae     .sr_bs_done
    mov     eax, r8d
    mov     edx, r9d
    add     rax, rdx
    inc     rax
    shr     rax, 1
    mov     ebp, eax                            ; ebp = upper midpoint mid (u32)

    xorpd   xmm0, xmm0
    movsd   [rsp + SM_BS_SUM_SCR], xmm0
    xor     r15d, r15d
.sr_bs_scan:
    cmp     r15d, r13d
    jae     .sr_bs_cmp
    mov     eax, [r12 + r15*4]
    mov     ecx, eax
    and     ecx, 0x7f800000
    cmp     ecx, 0x7f800000
    je      .sr_bs_scan_nxt
    mov     edx, eax
    cmp     edx, 0x80000000
    jne     .sr_bs_ord1_nz
    xor     edx, edx
.sr_bs_ord1_nz:
    test    edx, edx
    js      .sr_bs_ord1_neg
    xor     edx, 0x80000000
    jmp     .sr_bs_ord1_ok
.sr_bs_ord1_neg:
    not     edx
.sr_bs_ord1_ok:
    cmp     edx, ebp
    jb      .sr_bs_scan_nxt
    cvtss2sd xmm0, [r12 + r15*4]
    subsd   xmm0, [rsp + SM_MAX_F64]
    divsd   xmm0, [rsp + SM_TEMP_F64]
    addsd   xmm0, [rel _pb_f64_zero]
    call    _pb_exp_neg_f64
    addsd   xmm0, [rsp + SM_BS_SUM_SCR]
    movsd   [rsp + SM_BS_SUM_SCR], xmm0
.sr_bs_scan_nxt:
    inc     r15d
    jmp     .sr_bs_scan

.sr_bs_cmp:
    movsd   xmm0, [rsp + SM_BS_SUM_SCR]
    ucomisd xmm0, [rsp + SM_BS_THRESH]
    jb      .sr_bs_hi_down
    mov     [rsp + SM_BS_LO_ORD], ebp
    jmp     .sr_bs_lp
.sr_bs_hi_down:
    lea     eax, [ebp - 1]
    mov     [rsp + SM_BS_HI_ORD], eax
    jmp     .sr_bs_lp

.sr_bs_done:
    ; Exact boundary key tau = [rsp + SM_BS_LO_ORD]
    mov     ebp, [rsp + SM_BS_LO_ORD]
    xorpd   xmm0, xmm0
    movsd   [rsp + SM_BS_SUM_SCR], xmm0         ; sum_strict = sum_{ord > tau} w_j
    movsd   [rsp + SM_BS_W_TAU], xmm0           ; w_tau
    xor     r14d, r14d                          ; cnt_tau = count_{ord == tau}
    xor     r15d, r15d
.sr_bs_pa:
    cmp     r15d, r13d
    jae     .sr_bs_pa_done
    mov     eax, [r12 + r15*4]
    mov     ecx, eax
    and     ecx, 0x7f800000
    cmp     ecx, 0x7f800000
    je      .sr_bs_pa_nxt
    mov     edx, eax
    cmp     edx, 0x80000000
    jne     .sr_bs_ord2_nz
    xor     edx, edx
.sr_bs_ord2_nz:
    test    edx, edx
    js      .sr_bs_ord2_neg
    xor     edx, 0x80000000
    jmp     .sr_bs_ord2_ok
.sr_bs_ord2_neg:
    not     edx
.sr_bs_ord2_ok:
    cmp     edx, ebp
    jb      .sr_bs_pa_nxt
    je      .sr_bs_pa_eq
    cvtss2sd xmm0, [r12 + r15*4]
    subsd   xmm0, [rsp + SM_MAX_F64]
    divsd   xmm0, [rsp + SM_TEMP_F64]
    addsd   xmm0, [rel _pb_f64_zero]
    call    _pb_exp_neg_f64
    addsd   xmm0, [rsp + SM_BS_SUM_SCR]
    movsd   [rsp + SM_BS_SUM_SCR], xmm0
    jmp     .sr_bs_pa_nxt
.sr_bs_pa_eq:
    test    r14d, r14d
    jnz     .sr_bs_pa_eq_inc
    cvtss2sd xmm0, [r12 + r15*4]
    subsd   xmm0, [rsp + SM_MAX_F64]
    divsd   xmm0, [rsp + SM_TEMP_F64]
    addsd   xmm0, [rel _pb_f64_zero]
    call    _pb_exp_neg_f64
    movsd   [rsp + SM_BS_W_TAU], xmm0
.sr_bs_pa_eq_inc:
    inc     r14d
.sr_bs_pa_nxt:
    inc     r15d
    jmp     .sr_bs_pa

.sr_bs_pa_done:
    ; Compute exact tie count n_tau_take and exact nuc_sum
    movsd   xmm5, [rsp + SM_BS_SUM_SCR]         ; nuc_sum = sum_strict
    movsd   xmm4, [rsp + SM_BS_THRESH]
    movsd   xmm6, [rsp + SM_BS_W_TAU]
    xor     r11d, r11d                          ; n_tau_take = 0
.sr_bs_tie_lp:
    cmp     r11d, r14d
    jae     .sr_bs_tie_done
    ucomisd xmm5, xmm4
    jae     .sr_bs_tie_done
    addsd   xmm5, xmm6
    inc     r11d
    jmp     .sr_bs_tie_lp
.sr_bs_tie_done:
    movsd   [rsp + SM_SUM_F64], xmm5            ; exact nuc_sum for logprob!
    mov     [rsp + SM_BS_HI_ORD], r11d          ; save n_tau_take

    ; Pass B: sample strictly inside exact nucleus {ord > tau} U first n_tau_take {ord == tau}
    mov     rdi, [rsp + SM_PRNG_PTR]
    call    _pb_splitmix64_f64                  ; xmm0 = u
    mulsd   xmm0, [rsp + SM_SUM_F64]            ; target = u * nuc_sum
    movsd   [rsp + SM_TOPP_F64], xmm0           ; save target
    xorpd   xmm1, xmm1
    movsd   [rsp + SM_STK_W], xmm1              ; acc = 0.0
    mov     r9, [rsp + SM_IDXS_PTR]
    mov     ebx, [r9]                           ; fallback = argmax (guaranteed in nucleus)
    xor     r14d, r14d                          ; tau_seen = 0
    xor     r15d, r15d
.sr_bs_p3:
    cmp     r15d, r13d
    jae     .sr_fv_p3_done
    mov     eax, [r12 + r15*4]
    mov     ecx, eax
    and     ecx, 0x7f800000
    cmp     ecx, 0x7f800000
    je      .sr_bs_p3_nxt
    mov     edx, eax
    cmp     edx, 0x80000000
    jne     .sr_bs_ord3_nz
    xor     edx, edx
.sr_bs_ord3_nz:
    test    edx, edx
    js      .sr_bs_ord3_neg
    xor     edx, 0x80000000
    jmp     .sr_bs_ord3_ok
.sr_bs_ord3_neg:
    not     edx
.sr_bs_ord3_ok:
    cmp     edx, ebp
    jb      .sr_bs_p3_nxt
    ja      .sr_bs_p3_in
    cmp     r14d, [rsp + SM_BS_HI_ORD]
    jae     .sr_bs_p3_nxt
    inc     r14d
.sr_bs_p3_in:
    cvtss2sd xmm0, [r12 + r15*4]
    subsd   xmm0, [rsp + SM_MAX_F64]
    divsd   xmm0, [rsp + SM_TEMP_F64]
    addsd   xmm0, [rel _pb_f64_zero]
    call    _pb_exp_neg_f64
    ucomisd xmm0, [rel _pb_f64_zero]
    jbe     .sr_bs_p3_nxt
    mov     ebx, r15d
    addsd   xmm0, [rsp + SM_STK_W]
    movsd   [rsp + SM_STK_W], xmm0
    ucomisd xmm0, [rsp + SM_TOPP_F64]
    ja      .sr_fv_p3_done
.sr_bs_p3_nxt:
    inc     r15d
    jmp     .sr_bs_p3

.sr_fv_all_in_top64:
    mov     ebp, ebx
    jmp     .sr_tk_sample

.sr_fv_pass3:
    ; Full-vocab O(V) zero-allocation temperature sampling
    mov     rdi, [rsp + SM_PRNG_PTR]
    call    _pb_splitmix64_f64                  ; xmm0 = u
    mulsd   xmm0, [rsp + SM_SUM_F64]            ; target = u * full_sum_w
    movsd   [rsp + SM_TOPP_F64], xmm0           ; reuse slot for target
    xorpd   xmm1, xmm1
    movsd   [rsp + SM_STK_W], xmm1              ; reuse slot for acc = 0.0
    mov     r9, [rsp + SM_IDXS_PTR]
    mov     ebx, [r9]                           ; fallback = argmax token
    xor     r15d, r15d
.sr_fv_p3:
    cmp     r15d, r13d
    jae     .sr_fv_p3_done
    mov     eax, [r12 + r15*4]
    mov     ecx, eax
    and     ecx, 0x7f800000
    cmp     ecx, 0x7f800000
    je      .sr_fv_p3_next
    cvtss2sd xmm0, [r12 + r15*4]
    subsd   xmm0, [rsp + SM_MAX_F64]
    divsd   xmm0, [rsp + SM_TEMP_F64]
    addsd   xmm0, [rel _pb_f64_zero]
    call    _pb_exp_neg_f64
    ucomisd xmm0, [rel _pb_f64_zero]
    jbe     .sr_fv_p3_next                      ; never select zero-weight underflow token!
    mov     ebx, r15d
    addsd   xmm0, [rsp + SM_STK_W]
    movsd   [rsp + SM_STK_W], xmm0
    ucomisd xmm0, [rsp + SM_TOPP_F64]
    ja      .sr_fv_p3_done
.sr_fv_p3_next:
    inc     r15d
    jmp     .sr_fv_p3

.sr_fv_p3_done:
    mov     rax, [rsp + SM_OUT_LP_PTR]
    test    rax, rax
    jz      .sr_ret_tok_ebx
    movsd   xmm0, [rsp + SM_SUM_F64]
    call    _pb_ln_pos_f64                      ; xmm0 = ln(full_sum_w)
    cvtss2sd xmm1, [r12 + rbx*4]
    subsd   xmm1, [rsp + SM_MAX_F64]
    divsd   xmm1, [rsp + SM_TEMP_F64]
    addsd   xmm1, [rel _pb_f64_zero]
    subsd   xmm1, xmm0
    cvtsd2ss xmm1, xmm1
    mov     rax, [rsp + SM_OUT_LP_PTR]
    movss   [rax], xmm1
    jmp     .sr_ret_tok_ebx

; --- +Inf handling for full vocab (>64) ---
.sr_fv_posinf:
    cmp     dword [rsp + SM_TOPP_ACTIVE], 0
    je      .sr_fv_inf_pick
    cvtsi2sd xmm0, ebp
    mulsd   xmm0, [rsp + SM_TOPP_F64]
    cvttsd2si eax, xmm0
    cvtsi2sd xmm1, eax
    ucomisd xmm0, xmm1
    jbe     .sr_fv_inf_m
    inc     eax
.sr_fv_inf_m:
    cmp     eax, 1
    jge     .sr_fv_inf_mc
    mov     eax, 1
.sr_fv_inf_mc:
    cmp     eax, ebp
    cmovg   eax, ebp
    mov     ebp, eax
.sr_fv_inf_pick:
    mov     rdi, [rsp + SM_PRNG_PTR]
    call    _pb_splitmix64_f64
    cvtsi2sd xmm1, ebp
    mulsd   xmm0, xmm1
    cvttsd2si edx, xmm0
    cmp     edx, ebp
    jl      .sr_fv_inf_find
    lea     edx, [ebp - 1]
.sr_fv_inf_find:
    xor     r10d, r10d
    xor     ebx, ebx
.sr_fv_inf_lp:
    cmp     r10d, r13d
    jae     .sr_fv_inf_lp_out
    cmp     dword [r12 + r10*4], 0x7f800000
    jne     .sr_fv_inf_nxt
    mov     ebx, r10d
    test    edx, edx
    jz      .sr_fv_inf_lp_out
    dec     edx
.sr_fv_inf_nxt:
    inc     r10d
    jmp     .sr_fv_inf_lp
.sr_fv_inf_lp_out:
    mov     rax, [rsp + SM_OUT_LP_PTR]
    test    rax, rax
    jz      .sr_ret_tok_ebx
    cvtsi2sd xmm0, ebp
    call    _pb_ln_pos_f64
    xorpd   xmm1, xmm1
    subsd   xmm1, xmm0
    cvtsd2ss xmm1, xmm1
    mov     rax, [rsp + SM_OUT_LP_PTR]
    movss   [rax], xmm1
    jmp     .sr_ret_tok_ebx

; --- temp > 0 with top_k == 1 or vocab_n == 1 ---
.sr_top1_temp:
    mov     rdi, [rsp + SM_PRNG_PTR]
    call    _pb_splitmix64_f64
    xor     ebx, ebx                            ; best_idx = 0
    xor     ebp, ebp                            ; found_valid = 0
    xor     r10d, r10d
.sr_t1_lp:
    cmp     r10d, r13d
    jae     .sr_t1_done
    mov     eax, [r12 + r10*4]
    mov     ecx, eax
    and     ecx, 0x7fffffff
    cmp     ecx, 0x7f800000
    ja      .sr_t1_nxt                          ; NaN
    cmp     eax, 0xff800000
    je      .sr_t1_nxt                          ; -Inf
    cmp     eax, 0x7f800000
    je      .sr_t1_pinf
    test    ebp, ebp
    jz      .sr_t1_take
    movd    xmm0, eax
    ucomiss xmm0, xmm6
    jbe     .sr_t1_nxt
.sr_t1_take:
    movd    xmm6, eax
    mov     ebx, r10d
    mov     ebp, 1
    jmp     .sr_t1_nxt
.sr_t1_pinf:
    mov     ebx, r10d
    mov     ebp, 2
    jmp     .sr_t1_done
.sr_t1_nxt:
    inc     r10d
    jmp     .sr_t1_lp
.sr_t1_done:
    mov     rax, [rsp + SM_OUT_LP_PTR]
    test    rax, rax
    jz      .sr_ret_tok_ebx
    mov     dword [rax], 0                      ; truncated top-1 prob = 1.0 -> logprob = 0.0f
    jmp     .sr_ret_tok_ebx

; --- All logits NaN or -Inf fallback (temp > 0) ---
.sr_all_invalid_temp:
    mov     rdi, [rsp + SM_PRNG_PTR]
    call    _pb_splitmix64_f64
    xor     ebx, ebx                            ; deterministic fallback token 0
    mov     rax, [rsp + SM_OUT_LP_PTR]
    test    rax, rax
    jz      .sr_ret_tok_ebx
    cvtsi2sd xmm0, r13d
    call    _pb_ln_pos_f64
    xorpd   xmm1, xmm1
    subsd   xmm1, xmm0                          ; -ln(vocab_n), +0.0 if vocab_n==1
    cvtsd2ss xmm1, xmm1
    mov     rax, [rsp + SM_OUT_LP_PTR]
    movss   [rax], xmm1
    jmp     .sr_ret_tok_ebx

; --- Greedy Argmax path (temp <= 0.0f or NaN) ---
.sr_greedy:
    xor     ebx, ebx                            ; best_idx = 0
    xor     ebp, ebp                            ; n_pos_inf = 0
    xor     r14d, r14d                          ; has_finite = 0
    xor     r10d, r10d                          ; j = 0..vocab_n-1
.sr_gr_lp:
    cmp     r10d, r13d
    jae     .sr_gr_done
    mov     eax, [r12 + r10*4]
    mov     ecx, eax
    and     ecx, 0x7fffffff
    cmp     ecx, 0x7f800000
    ja      .sr_gr_nxt                          ; skip NaN
    je      .sr_gr_inf
    test    ebp, ebp
    jnz     .sr_gr_nxt                          ; +Inf already won
    test    r14d, r14d
    jz      .sr_gr_take
    movd    xmm0, eax
    ucomiss xmm0, xmm6
    jbe     .sr_gr_nxt
.sr_gr_take:
    movd    xmm6, eax
    mov     ebx, r10d
    mov     r14d, 1
    jmp     .sr_gr_nxt
.sr_gr_inf:
    cmp     eax, 0x7f800000
    jne     .sr_gr_nxt                          ; -Inf skipped
    test    ebp, ebp
    jnz     .sr_gr_icnt
    mov     ebx, r10d                           ; first +Inf wins deterministically
.sr_gr_icnt:
    inc     ebp
.sr_gr_nxt:
    inc     r10d
    jmp     .sr_gr_lp

.sr_gr_done:
    mov     rax, [rsp + SM_OUT_LP_PTR]
    test    rax, rax
    jz      .sr_ret_tok_ebx                     ; fast single-pass greedy when out_logprob==NULL!
    test    ebp, ebp
    jnz     .sr_gr_lp_inf
    test    r14d, r14d
    jz      .sr_gr_lp_allbad

    ; Exact full-vocab log_softmax(logits)[best] at T=1.0: -ln(sum exp(x_j - max))
    cvtss2sd xmm0, xmm6
    movsd   [rsp + SM_MAX_F64], xmm0
    xorpd   xmm1, xmm1
    movsd   [rsp + SM_SUM_F64], xmm1
    xor     r15d, r15d
.sr_gr_sum:
    cmp     r15d, r13d
    jae     .sr_gr_sum_dn
    mov     eax, [r12 + r15*4]
    mov     ecx, eax
    and     ecx, 0x7f800000
    cmp     ecx, 0x7f800000
    je      .sr_gr_sum_nxt
    cvtss2sd xmm0, [r12 + r15*4]
    subsd   xmm0, [rsp + SM_MAX_F64]
    call    _pb_exp_neg_f64
    addsd   xmm0, [rsp + SM_SUM_F64]
    movsd   [rsp + SM_SUM_F64], xmm0
.sr_gr_sum_nxt:
    inc     r15d
    jmp     .sr_gr_sum

.sr_gr_sum_dn:
    movsd   xmm0, [rsp + SM_SUM_F64]
    call    _pb_ln_pos_f64
    xorpd   xmm1, xmm1
    subsd   xmm1, xmm0                          ; 0.0 - ln(Z)
    cvtsd2ss xmm1, xmm1
    mov     rax, [rsp + SM_OUT_LP_PTR]
    movss   [rax], xmm1
    jmp     .sr_ret_tok_ebx

.sr_gr_lp_inf:
    cvtsi2sd xmm0, ebp
    call    _pb_ln_pos_f64
    xorpd   xmm1, xmm1
    subsd   xmm1, xmm0
    cvtsd2ss xmm1, xmm1
    mov     rax, [rsp + SM_OUT_LP_PTR]
    movss   [rax], xmm1
    jmp     .sr_ret_tok_ebx

.sr_gr_lp_allbad:
    cvtsi2sd xmm0, r13d
    call    _pb_ln_pos_f64
    xorpd   xmm1, xmm1
    subsd   xmm1, xmm0
    cvtsd2ss xmm1, xmm1
    mov     rax, [rsp + SM_OUT_LP_PTR]
    movss   [rax], xmm1

.sr_ret_tok_ebx:
    mov     r14d, ebx
    jmp     .sr_cleanup

.sr_mmap_err:
    mov     r14d, PAR_ERR_MMAP
    jmp     .sr_cleanup
.sr_inv:
    mov     r14d, PAR_ERR_INVALID

.sr_cleanup:
    mov     rdi, [rsp + SM_MMAP_BASE]
    test    rdi, rdi
    jz      .sr_done
    mov     rsi, [rsp + SM_MMAP_BYTES]
    mov     eax, SYS_munmap
    syscall
.sr_done:
    mov     eax, r14d
    add     rsp, SM_FRAME_BYTES
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; 7. Auxiliary Setters, CopyOp Getter & BSlotState[16] GPU Slab Exporter
; ============================================================================

; int32_t par_batch_set_spec_k(ParBatchCtx *ctx [rdi], uint32_t spec_k [esi])
par_batch_set_spec_k:
    test    rdi, rdi
    jz      .sk_inv
    cmp     dword [rdi + PCTX_MAGIC], PAR_CTX_MAGIC
    jne     .sk_inv
    cmp     esi, 1
    jb      .sk_inv
    cmp     esi, PAR_MAX_SPEC_K
    ja      .sk_inv
    mov     [rdi + PCTX_SPEC_K], esi
    xor     eax, eax
    ret
.sk_inv:
    mov     eax, PAR_ERR_INVALID
    ret

; int32_t par_batch_set_slot_loop_passes(ParBatchCtx *ctx [rdi],
;                                        int32_t slot_id [esi],
;                                        uint32_t loop_passes [edx])
par_batch_set_slot_loop_passes:
    test    rdi, rdi
    jz      .lp_inv
    cmp     dword [rdi + PCTX_MAGIC], PAR_CTX_MAGIC
    jne     .lp_inv
    test    esi, esi
    js      .lp_inv
    cmp     esi, [rdi + PCTX_B_CAP]
    jae     .lp_inv
    cmp     edx, 1
    jb      .lp_inv
    cmp     edx, PAR_MAX_LOOP_PASSES
    ja      .lp_inv
    call    _pb_slot_ptr
    cmp     dword [rax + PSLOT_STATE], SLOT_ACTIVE
    jne     .lp_state
    mov     [rax + PSLOT_LOOP_PASSES], edx
    xor     eax, eax
    ret
.lp_state:
    mov     eax, PAR_ERR_STATE
    ret
.lp_inv:
    mov     eax, PAR_ERR_INVALID
    ret

; int32_t par_batch_set_slot_pfx_handle(ParBatchCtx *ctx [rdi],
;                                       int32_t slot_id [esi],
;                                       uint64_t pfx_handle [rdx])
par_batch_set_slot_pfx_handle:
    test    rdi, rdi
    jz      .ph_inv
    cmp     dword [rdi + PCTX_MAGIC], PAR_CTX_MAGIC
    jne     .ph_inv
    test    esi, esi
    js      .ph_inv
    cmp     esi, [rdi + PCTX_B_CAP]
    jae     .ph_inv
    call    _pb_slot_ptr
    mov     ecx, [rax + PSLOT_STATE]
    cmp     ecx, SLOT_ACTIVE
    je      .ph_set
    cmp     ecx, SLOT_FINISHED
    jne     .ph_state
.ph_set:
    mov     [rax + PSLOT_PFX_HANDLE], rdx
    xor     eax, eax
    ret
.ph_state:
    mov     eax, PAR_ERR_STATE
    ret
.ph_inv:
    mov     eax, PAR_ERR_INVALID
    ret

; int32_t par_batch_set_slot_last_token(ParBatchCtx *ctx [rdi],
;                                       int32_t slot_id [esi],
;                                       int32_t tok [edx])
par_batch_set_slot_last_token:
    test    rdi, rdi
    jz      .lt_inv
    cmp     dword [rdi + PCTX_MAGIC], PAR_CTX_MAGIC
    jne     .lt_inv
    test    esi, esi
    js      .lt_inv
    cmp     esi, [rdi + PCTX_B_CAP]
    jae     .lt_inv
    call    _pb_slot_ptr
    cmp     dword [rax + PSLOT_STATE], SLOT_ACTIVE
    jne     .lt_state
    mov     [rax + PSLOT_LAST_TOKEN], edx
    xor     eax, eax
    ret
.lt_state:
    mov     eax, PAR_ERR_STATE
    ret
.lt_inv:
    mov     eax, PAR_ERR_INVALID
    ret

; int32_t par_batch_get_last_copy_op(const ParBatchCtx *ctx [rdi], ParCopyOp *out [rsi])
par_batch_get_last_copy_op:
    test    rdi, rdi
    jz      .gc_inv
    cmp     dword [rdi + PCTX_MAGIC], PAR_CTX_MAGIC
    jne     .gc_inv
    test    rsi, rsi
    jz      .gc_inv
    mov     rax, [rdi + PCTX_LAST_COPY_OP + 0]
    mov     [rsi + 0], rax
    mov     rax, [rdi + PCTX_LAST_COPY_OP + 8]
    mov     [rsi + 8], rax
    mov     rax, [rdi + PCTX_LAST_COPY_OP + 16]
    mov     [rsi + 16], rax
    mov     rax, [rdi + PCTX_LAST_COPY_OP + 24]
    mov     [rsi + 24], rax
    xor     eax, eax
    ret
.gc_inv:
    mov     eax, PAR_ERR_INVALID
    ret

; int32_t par_batch_export_bslot_table(const ParBatchCtx *ctx [rdi],
;                                      const ParStepPlan *plan [rsi],
;                                      void *bslot_1024b [rdx]) -> B_eff or <0
; Exports compact BSlotState[16] (1,024 B) matching ACT_BSLOT_OFF (0x41F1000).
par_batch_export_bslot_table:
    push    rbx
    push    r12
    push    r13
    push    r14

    test    rdi, rdi
    jz      .eb_inv
    cmp     dword [rdi + PCTX_MAGIC], PAR_CTX_MAGIC
    jne     .eb_inv
    test    rsi, rsi
    jz      .eb_inv
    test    rdx, rdx
    jz      .eb_inv

    mov     r12, rdi                            ; ctx
    mov     r13, rsi                            ; plan
    mov     r14, rdx                            ; out 1024 B
    mov     ebx, [r13 + PPLAN_B_EFF]
    cmp     ebx, [r12 + PCTX_B_CAP]
    ja      .eb_inv

    ; Pass 1: atomic pre-validation of plan slot IDs (bounds, uniqueness, SLOT_ACTIVE)
    xor     r9d, r9d                            ; seen_mask
    xor     ecx, ecx
.eb_val:
    cmp     ecx, ebx
    jae     .eb_zero
    mov     esi, [r13 + PPLAN_ACTIVE_SLOT_IDS + rcx*4]
    cmp     esi, [r12 + PCTX_B_CAP]
    jae     .eb_inv
    bt      r9d, esi
    jc      .eb_inv
    bts     r9d, esi
    mov     rdi, r12
    call    _pb_slot_ptr
    cmp     dword [rax + PSLOT_STATE], SLOT_ACTIVE
    jne     .eb_state
    inc     ecx
    jmp     .eb_val

.eb_zero:
    ; Zero all 16 BSlotState entries (1,024 B = 128 qwords)
    mov     rdi, r14
    xor     eax, eax
    mov     ecx, ((PAR_MAX_BATCH * BSLOT_SIZE) / 8)
    cld
    rep     stosq

    ; Mark all 16 entries inactive sentinel seq_id = 0xFFFFFFFF, pfx_handle = -1
    xor     ecx, ecx
    mov     rax, -1
    mov     r8, r14
.eb_init:
    cmp     ecx, PAR_MAX_BATCH
    jae     .eb_fill
    mov     dword [r8 + BSLOT_SEQ_ID], PAR_INVALID_SLOT
    mov     dword [r8 + BSLOT_GDN_SLOT], PAR_INVALID_SLOT
    mov     dword [r8 + BSLOT_KV_SLOT], PAR_INVALID_SLOT
    mov     [r8 + BSLOT_PFX_HANDLE], rax
    add     r8, BSLOT_SIZE
    inc     ecx
    jmp     .eb_init

.eb_fill:
    xor     ecx, ecx                            ; k = 0..b_eff-1
    mov     r8, r14
.eb_lp:
    cmp     ecx, ebx
    jae     .eb_done
    mov     esi, [r13 + PPLAN_ACTIVE_SLOT_IDS + rcx*4]
    cmp     esi, [r12 + PCTX_B_CAP]
    jae     .eb_inv
    mov     rdi, r12
    call    _pb_slot_ptr                        ; rax = slot*
    mov     edx, [rax + PSLOT_SEQ_POS]
    mov     [r8 + BSLOT_POS], edx
    mov     [r8 + BSLOT_SEQ_ID], esi
    mov     edx, [rax + PSLOT_GDN_SLOT_ID]
    mov     [r8 + BSLOT_GDN_SLOT], edx
    mov     edx, [rax + PSLOT_KV_BLOCK_ID]
    mov     [r8 + BSLOT_KV_SLOT], edx
    mov     edx, [rax + PSLOT_LAST_TOKEN]
    mov     [r8 + BSLOT_TOKEN_IN], edx
    mov     dword [r8 + BSLOT_TOKEN_OUT], PAR_INVALID_SLOT
    mov     edx, 1                              ; bit0 = active
    mov     r9d, [rax + PSLOT_FLAGS]
    test    r9d, PSLOT_FLG_PREFILL_DONE
    jz      .eb_chk_ovf
    or      edx, 2
.eb_chk_ovf:
    test    r9d, PSLOT_FLG_HGCA_OVERFLOW
    jz      .eb_st_flg
    or      edx, 4
.eb_st_flg:
    mov     [r8 + BSLOT_FLAGS], edx
    mov     rdx, [rax + PSLOT_PFX_HANDLE]
    mov     [r8 + BSLOT_PFX_HANDLE], rdx
    add     r8, BSLOT_SIZE
    inc     ecx
    jmp     .eb_lp

.eb_done:
    mov     eax, ebx
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.eb_state:
    mov     eax, PAR_ERR_STATE
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.eb_inv:
    mov     eax, PAR_ERR_INVALID
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
section .text

%endif ; PARALLEL_BATCH_RUNTIME_INC
