; SPDX-License-Identifier: MIT
; ============================================================================
; serve_async_ttft.inc - Async Wire-TTFT & COPY4 Immutable KV Checkpoint Split
;   Pure x86-64 NASM (Zero libc. Zero malloc. System V AMD64 ABI.)
;
; Eliminates wire-TTFT and t_tok1_to_tok2 stalls on cold/long-context URC saves:
;   1. Token 1 is emitted over SSE (srv_emit_token) BEFORE checkpointing starts.
;   2. Mutable state (conv + 48L GDN SSM + optional Loop GDN + optional DFlash2
;      ring + at-most-1 partial tail KV block when n_toks % 64 != 0) is saved
;      synchronously before decode step 1 can mutate it.
;   3. All strictly complete prefill KV blocks [start_blk .. floor(n_toks/64)-1]
;      are immutable during decode and stream asynchronously behind live decode
;      on dedicated COPY4 (NVC3B5) PCEs (0% SM contention, 0 B extra VRAM).
;   4. PFX_SLF_DMA_INFLIGHT stays pinned on the slot until the final immutable
;      KV block finishes and sfence completes; pr7_async_kv_fence MUST be
;      called before slot reuse, eviction, new save, or next request lookup.
; ============================================================================
%ifndef SERVE_ASYNC_TTFT_INC
%define SERVE_ASYNC_TTFT_INC

bits 64
default rel

%ifndef PFX_SLF_DMA_INFLIGHT
%define PFX_SLF_DMA_INFLIGHT    (1 << 4)
%endif

%define PR7_AKV_IDLE            0
%define PR7_AKV_INFLIGHT        1
%define PR7_AKV_ERR_INVALID     -1
%define PR7_AKV_ERR_DMA         -2

; --- Pr7AsyncKvOps Struct (88 bytes, injected callbacks & buffers) ---
;   submit_kv_blk(edi=rank, rsi=stage_va, edx=blk_idx, ecx=is_h2d[0]) -> rax=seq (<0 err)
;   ce_wait(edi=rank, rsi=seq) -> rax=0 OK (<0 err)
;   get_kv_ddr_ptr(rdi=pfx_ctx, esi=slot_id, edx=blk_idx, ecx=rank) -> rax=ptr (0 err)
;   memcpy_nt(rdi=dst, rsi=src, rdx=nbytes) -> void
;   clear_inflight(rdi=pfx_ctx, esi=slot_id) -> void
%define AKVO_SUBMIT_KV          0
%define AKVO_CE_WAIT            8
%define AKVO_GET_KV_PTR         16
%define AKVO_MEMCPY_NT          24
%define AKVO_CLEAR_INFLIGHT     32
%define AKVO_PFX_CTX            40
%define AKVO_STAGE0_VA          48
%define AKVO_STAGE1_VA          56
%define AKVO_STAGE_HALF_BYTES   64
%define AKVO_SEM0_PTR           72          ; volatile u64* GPU 0 host semaphore
%define AKVO_SEM1_PTR           80          ; volatile u64* GPU 1 host semaphore
%define AKVO_SIZE               88

; --- Pr7AsyncKvState Struct (64 bytes, caller-allocated in .bss) ---
%define AKVS_ACTIVE             0           ; u32 (0=IDLE, 1=INFLIGHT)
%define AKVS_SLOT_ID            4           ; u32 URC slot_id with PFX_SLF_DMA_INFLIGHT
%define AKVS_CUR_BLK            8           ; u32 block currently in-flight on PCE
%define AKVS_END_BLK            12          ; u32 exclusive upper bound (floor(n_toks/64))
%define AKVS_KV_RAW_BYTES       16          ; u64 exact bytes per KV block per rank
%define AKVS_SEQ0               24          ; u64 GPU 0 pending semaphore target
%define AKVS_SEQ1               32          ; u64 GPU 1 pending semaphore target
%define AKVS_BLKS_DONE          40          ; u32 telemetry: blocks drained asynchronously
%define AKVS_POLL_CALLS         44          ; u32 telemetry: poll invocations
%define AKVS_N_RANKS            48          ; u32 (1 or 2)
%define AKVS_PAD                52          ; u32
%define AKVS_RESERVED           56          ; u64
%define AKVS_SIZE               64

global pr7_async_kv_split_plan
global pr7_async_kv_init
global pr7_async_kv_begin
global pr7_async_kv_poll
global pr7_async_kv_fence

section .text

; ----------------------------------------------------------------------------
; pr7_async_kv_split_plan(edi = start_blk, esi = n_toks)
;   -> eax = sync_tail_blk (floor(n_toks/64) if n_toks%64 != 0, else -1)
;   -> edx = async_end_blk (= floor(n_toks/64); async range is [start_blk, edx))
;
; Race-free split invariant:
;   Only strictly complete 64-token blocks (< floor(n_toks/64)) are immutable
;   during decode. If n_toks is not a multiple of 64, the partial last block
;   floor(n_toks/64) will be mutated by decode token 1 and MUST be saved
;   synchronously alongside GDN+conv before decode begins.
; ----------------------------------------------------------------------------
pr7_async_kv_split_plan:
    mov     edx, esi
    shr     edx, 6                          ; full_blks = floor(n_toks / 64)
    cmp     edx, edi
    jae     .sp_chk_tail
    ; start_blk already covers/exceeds full_blks -> empty async range, no tail
    mov     edx, edi
    mov     eax, -1
    ret
.sp_chk_tail:
    test    esi, 63
    jz      .sp_aligned
    mov     eax, edx                        ; partial tail block index = full_blks
    ret
.sp_aligned:
    mov     eax, -1                         ; no partial tail block
    ret
; ----------------------------------------------------------------------------
; Internal helper: validate Pr7AsyncKvOps pointers for n_ranks (1 or 2)
;   rdi = ops, esi = n_ranks -> eax = 0 OK / -1 ERR
; ----------------------------------------------------------------------------
_akv_validate_ops:
    cmp     qword [rdi + AKVO_SUBMIT_KV], 0
    je      .avo_err
    cmp     qword [rdi + AKVO_CE_WAIT], 0
    je      .avo_err
    cmp     qword [rdi + AKVO_GET_KV_PTR], 0
    je      .avo_err
    cmp     qword [rdi + AKVO_MEMCPY_NT], 0
    je      .avo_err
    cmp     qword [rdi + AKVO_CLEAR_INFLIGHT], 0
    je      .avo_err
    cmp     qword [rdi + AKVO_STAGE0_VA], 0
    je      .avo_err
    cmp     qword [rdi + AKVO_SEM0_PTR], 0
    je      .avo_err
    cmp     qword [rdi + AKVO_STAGE_HALF_BYTES], 0
    je      .avo_err
    cmp     esi, 2
    jb      .avo_ok
    cmp     qword [rdi + AKVO_STAGE1_VA], 0
    je      .avo_err
    cmp     qword [rdi + AKVO_SEM1_PTR], 0
    je      .avo_err
.avo_ok:
    xor     eax, eax
    ret
.avo_err:
    mov     eax, -1
    ret


; ----------------------------------------------------------------------------
; void pr7_async_kv_init(rdi = Pr7AsyncKvState *st)
; ----------------------------------------------------------------------------
pr7_async_kv_init:
    test    rdi, rdi
    jz      .aki_ret
    cld
    xor     eax, eax
    mov     ecx, AKVS_SIZE / 8
    rep     stosq
.aki_ret:
    ret

; ----------------------------------------------------------------------------
; int pr7_async_kv_begin(rdi = Pr7AsyncKvState *st,
;                        rsi = const Pr7AsyncKvOps *ops,
;                        edx = u32 slot_id,
;                        ecx = u32 start_blk,
;                        r8d = u32 async_end_blk,
;                        r9  = u64 kv_raw_bytes)
;   Note: caller passes n_ranks via st->n_ranks (0 -> default 2).
;   Returns: 1 (INFLIGHT), 0 (IDLE, nothing to stream -> inflight cleared!), <0 ERR.
; ----------------------------------------------------------------------------
pr7_async_kv_begin:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 16

    test    rdi, rdi
    jz      .akb_inval
    test    rsi, rsi
    jz      .akb_inval
    cmp     dword [rdi + AKVS_ACTIVE], 0
    jne     .akb_inval                      ; caller MUST fence previous save first!

    mov     r12, rdi                        ; st
    mov     r13, rsi                        ; ops
    mov     r14d, edx                       ; slot_id
    mov     ebx, ecx                        ; start_blk
    mov     ebp, r8d                        ; async_end_blk

    mov     eax, [r12 + AKVS_N_RANKS]
    test    eax, eax
    jnz     .akb_nr_ok
    mov     eax, 2
    mov     [r12 + AKVS_N_RANKS], eax
.akb_nr_ok:
    cmp     eax, 2
    ja      .akb_inval
    mov     rdi, r13
    mov     esi, eax
    call    _akv_validate_ops
    test    eax, eax
    js      .akb_inval

    ; If start_blk >= async_end_blk -> zero immutable blocks to stream; clear inflight now!
    cmp     ebx, ebp
    jae     .akb_empty

    ; Bounds check kv_raw_bytes against staging half capacity (prevents ping-pong overflow!)
    test    r9, r9
    jz      .akb_inval
    cmp     r9, [r13 + AKVO_STAGE_HALF_BYTES]
    ja      .akb_inval

    mov     [r12 + AKVS_SLOT_ID],      r14d
    mov     [r12 + AKVS_CUR_BLK],      ebx
    mov     [r12 + AKVS_END_BLK],      ebp
    mov     [r12 + AKVS_KV_RAW_BYTES], r9
    mov     dword [r12 + AKVS_BLKS_DONE], 0
    mov     dword [r12 + AKVS_POLL_CALLS], 0

    ; Kick off first block (ebx) into staging half (ebx & 1) on GPU 0 (+ GPU 1)
    mov     eax, ebx
    and     eax, 1
    imul    rax, [r13 + AKVO_STAGE_HALF_BYTES]
    mov     [rsp + 0], rax                  ; half_off

    xor     edi, edi
    mov     rsi, [r13 + AKVO_STAGE0_VA]
    add     rsi, rax
    mov     edx, ebx
    xor     ecx, ecx                        ; is_h2d = 0 (D2H)
    call    [r13 + AKVO_SUBMIT_KV]
    test    rax, rax
    js      .akb_dma_err
    mov     [r12 + AKVS_SEQ0], rax

    cmp     dword [r12 + AKVS_N_RANKS], 2
    jb      .akb_armed
    mov     edi, 1
    mov     rsi, [r13 + AKVO_STAGE1_VA]
    add     rsi, [rsp + 0]
    mov     edx, ebx
    xor     ecx, ecx
    call    [r13 + AKVO_SUBMIT_KV]
    test    rax, rax
    js      .akb_r1_err
    mov     [r12 + AKVS_SEQ1], rax

.akb_armed:
    mov     dword [r12 + AKVS_ACTIVE], 1
    mov     eax, PR7_AKV_INFLIGHT
    jmp     .akb_ret

.akb_empty:
    mov     dword [r12 + AKVS_ACTIVE], 0
    mov     rdi, [r13 + AKVO_PFX_CTX]
    mov     esi, r14d
    call    [r13 + AKVO_CLEAR_INFLIGHT]
    xor     eax, eax
    jmp     .akb_ret

.akb_r1_err:
    ; Drain already-submitted rank 0 DMA before returning error!
    xor     edi, edi
    mov     rsi, [r12 + AKVS_SEQ0]
    call    [r13 + AKVO_CE_WAIT]
.akb_dma_err:
    mov     dword [r12 + AKVS_ACTIVE], 0
    mov     rdi, [r13 + AKVO_PFX_CTX]
    mov     esi, r14d
    call    [r13 + AKVO_CLEAR_INFLIGHT]
    mov     eax, PR7_AKV_ERR_DMA
    jmp     .akb_ret

.akb_inval:
    mov     eax, PR7_AKV_ERR_INVALID
.akb_ret:
    add     rsp, 16
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal helper: retire completed block cur_blk, kick cur_blk+1 if pending,
; copy cur_blk staging -> DDR4, and finalize if last block!
;   rdi = st, rsi = ops -> eax = 0 (IDLE) / 1 (INFLIGHT) / <0 (ERR)
; ----------------------------------------------------------------------------
_akv_retire_and_advance:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                         ; [0]=cur_half, [8]=next_half, [16]=ddr0, [24]=ddr1

    mov     r12, rdi                        ; st
    mov     r13, rsi                        ; ops
    mov     r14d, [r12 + AKVS_CUR_BLK]      ; completed blk b
    mov     eax, r14d
    and     eax, 1
    imul    rax, [r13 + AKVO_STAGE_HALF_BYTES]
    mov     [rsp + 0], rax                  ; cur_half_off

    ; Resolve DDR4 destination pointers BEFORE submitting block b+1 so a NULL
    ; lookup fails cleanly with ZERO in-flight next-block DMA!
    mov     rdi, [r13 + AKVO_PFX_CTX]
    mov     esi, [r12 + AKVS_SLOT_ID]
    mov     edx, r14d
    xor     ecx, ecx
    call    [r13 + AKVO_GET_KV_PTR]
    test    rax, rax
    jz      .ara_err
    mov     [rsp + 16], rax                 ; ddr0
    cmp     dword [r12 + AKVS_N_RANKS], 2
    jb      .ara_kick_next
    mov     rdi, [r13 + AKVO_PFX_CTX]
    mov     esi, [r12 + AKVS_SLOT_ID]
    mov     edx, r14d
    mov     ecx, 1
    call    [r13 + AKVO_GET_KV_PTR]
    test    rax, rax
    jz      .ara_err
    mov     [rsp + 24], rax                 ; ddr1

.ara_kick_next:
    ; Kick block b+1 into OTHER staging half BEFORE CPU copies block b -> DDR4!
    lea     ebx, [r14d + 1]
    cmp     ebx, [r12 + AKVS_END_BLK]
    jae     .ara_copy_cur
    mov     eax, ebx
    and     eax, 1
    imul    rax, [r13 + AKVO_STAGE_HALF_BYTES]
    mov     [rsp + 8], rax                  ; next_half_off

    xor     edi, edi
    mov     rsi, [r13 + AKVO_STAGE0_VA]
    add     rsi, rax
    mov     edx, ebx
    xor     ecx, ecx
    call    [r13 + AKVO_SUBMIT_KV]
    test    rax, rax
    js      .ara_err
    mov     [r12 + AKVS_SEQ0], rax

    cmp     dword [r12 + AKVS_N_RANKS], 2
    jb      .ara_copy_cur
    mov     edi, 1
    mov     rsi, [r13 + AKVO_STAGE1_VA]
    add     rsi, [rsp + 8]
    mov     edx, ebx
    xor     ecx, ecx
    call    [r13 + AKVO_SUBMIT_KV]
    test    rax, rax
    js      .ara_r1_err
    mov     [r12 + AKVS_SEQ1], rax

.ara_copy_cur:
    ; Copy completed block b -> DDR4 rank 0 (+ rank 1)
    mov     rdi, [rsp + 16]
    mov     rsi, [r13 + AKVO_STAGE0_VA]
    add     rsi, [rsp + 0]
    mov     rdx, [r12 + AKVS_KV_RAW_BYTES]
    call    [r13 + AKVO_MEMCPY_NT]

    cmp     dword [r12 + AKVS_N_RANKS], 2
    jb      .ara_adv
    mov     rdi, [rsp + 24]
    mov     rsi, [r13 + AKVO_STAGE1_VA]
    add     rsi, [rsp + 0]
    mov     rdx, [r12 + AKVS_KV_RAW_BYTES]
    call    [r13 + AKVO_MEMCPY_NT]

.ara_adv:
    inc     dword [r12 + AKVS_BLKS_DONE]
    mov     [r12 + AKVS_CUR_BLK], ebx
    cmp     ebx, [r12 + AKVS_END_BLK]
    jb      .ara_still_inflight

    ; Final block finished: sfence + clear PFX_SLF_DMA_INFLIGHT!
    sfence
    mov     dword [r12 + AKVS_ACTIVE], 0
    mov     rdi, [r13 + AKVO_PFX_CTX]
    mov     esi, [r12 + AKVS_SLOT_ID]
    call    [r13 + AKVO_CLEAR_INFLIGHT]
    xor     eax, eax
    jmp     .ara_ret

.ara_still_inflight:
    mov     eax, PR7_AKV_INFLIGHT
    jmp     .ara_ret

.ara_r1_err:
    ; Drain already-submitted rank 0 next-block DMA before returning error!
    xor     edi, edi
    mov     rsi, [r12 + AKVS_SEQ0]
    call    [r13 + AKVO_CE_WAIT]
.ara_err:
    mov     dword [r12 + AKVS_ACTIVE], 0
    mov     rdi, [r13 + AKVO_PFX_CTX]
    mov     esi, [r12 + AKVS_SLOT_ID]
    call    [r13 + AKVO_CLEAR_INFLIGHT]
    mov     eax, PR7_AKV_ERR_DMA
.ara_ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; int pr7_async_kv_poll(rdi = Pr7AsyncKvState *st, rsi = const Pr7AsyncKvOps *ops)
;   Non-blocking step called between decode steps (0 stall if PCE still busy!).
;   Returns: 0 (IDLE / completed), 1 (INFLIGHT), <0 (DMA error).
; ----------------------------------------------------------------------------
pr7_async_kv_poll:
    push    rbx
    push    r12
    push    r13
    test    rdi, rdi
    jz      .akp_inval
    test    rsi, rsi
    jz      .akp_inval
    cmp     dword [rdi + AKVS_ACTIVE], 0
    je      .akp_idle
    mov     r12, rdi
    mov     r13, rsi
    inc     dword [r12 + AKVS_POLL_CALLS]

    ; Non-blocking burst-drain loop: retires EVERY block whose COPY4 semaphore
    ; is already complete, returning immediately without blocking when PCE busy!
.akp_lp:
    cmp     dword [r12 + AKVS_ACTIVE], 0
    je      .akp_idle
    mov     rax, [r13 + AKVO_SEM0_PTR]
    test    rax, rax
    jz      .akp_inval
    mov     rcx, [r12 + AKVS_SEQ0]
    cmp     [rax], rcx
    jb      .akp_busy
    cmp     dword [r12 + AKVS_N_RANKS], 2
    jb      .akp_ready
    mov     rax, [r13 + AKVO_SEM1_PTR]
    test    rax, rax
    jz      .akp_inval
    mov     rcx, [r12 + AKVS_SEQ1]
    cmp     [rax], rcx
    jb      .akp_busy

.akp_ready:
    lfence
    mov     rdi, r12
    mov     rsi, r13
    call    _akv_retire_and_advance
    test    eax, eax
    js      .akp_ret
    jnz     .akp_lp
    jmp     .akp_idle

.akp_busy:
    mov     eax, PR7_AKV_INFLIGHT
    jmp     .akp_ret
.akp_idle:
    xor     eax, eax
    jmp     .akp_ret
.akp_inval:
    mov     eax, PR7_AKV_ERR_INVALID
.akp_ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; int pr7_async_kv_fence(rdi = Pr7AsyncKvState *st, rsi = const Pr7AsyncKvOps *ops)
;   Blocking drain barrier called before slot reuse, eviction, new save, or
;   next request lookup! Guarantees PFX_SLF_DMA_INFLIGHT is cleared on return.
;   Returns: 0 (IDLE / drained OK), <0 (DMA error).
; ----------------------------------------------------------------------------
pr7_async_kv_fence:
    push    rbx
    push    r12
    push    r13
    test    rdi, rdi
    jz      .akf_inval
    test    rsi, rsi
    jz      .akf_inval
    mov     r12, rdi
    mov     r13, rsi

.akf_lp:
    cmp     dword [r12 + AKVS_ACTIVE], 0
    je      .akf_ok

    xor     ebx, ebx                        ; wait_err_flag
    xor     edi, edi
    mov     rsi, [r12 + AKVS_SEQ0]
    call    [r13 + AKVO_CE_WAIT]
    test    rax, rax
    jns     .akf_w1
    mov     ebx, 1
.akf_w1:
    cmp     dword [r12 + AKVS_N_RANKS], 2
    jb      .akf_chk
    mov     edi, 1
    mov     rsi, [r12 + AKVS_SEQ1]
    call    [r13 + AKVO_CE_WAIT]
    test    rax, rax
    jns     .akf_chk
    mov     ebx, 1
.akf_chk:
    test    ebx, ebx
    jnz     .akf_err

.akf_retire:
    mov     rdi, r12
    mov     rsi, r13
    call    _akv_retire_and_advance
    test    eax, eax
    js      .akf_ret
    jnz     .akf_lp
.akf_ok:
    xor     eax, eax
    jmp     .akf_ret
.akf_err:
    mov     dword [r12 + AKVS_ACTIVE], 0
    mov     rdi, [r13 + AKVO_PFX_CTX]
    mov     esi, [r12 + AKVS_SLOT_ID]
    call    [r13 + AKVO_CLEAR_INFLIGHT]
    mov     eax, PR7_AKV_ERR_DMA
    jmp     .akf_ret
.akf_inval:
    mov     eax, PR7_AKV_ERR_INVALID
.akf_ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

%endif
