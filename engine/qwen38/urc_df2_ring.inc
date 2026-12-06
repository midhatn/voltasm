; SPDX-License-Identifier: MIT
; ============================================================================
; urc_df2_ring.inc - Warm-URC Prefix-Cache DFlash2 5-Layer KV Ring Snapshot
;   Pure x86-64 NASM (Zero libc. Zero malloc. System V AMD64 ABI.)
;
; Enables DFlash2 (297-489 tok/s) to remain ACTIVE on warm DDR4 Hybrid URC
; prefix-cache hits (restored_len > 0) instead of falling back to B=1 decode!
;
; Memory & Race Invariants:
;   - Zero extra GPU VRAM (0 B): reuses existing G_DF2_AUX_VA (20 MiB/GPU
;     5-layer W=2048 FP16 ring) and existing PFX_STAGE_HALF_BYTES (2x4 MiB
;     ping-pong sysmem staging) over dedicated COPY4 (NVC3B5) PCEs.
;   - Partial-ring transfer optimization: transfers only valid_slots =
;     min(ctx_len, 2048) slots per layer (valid_slots * 1024 B <= 2 MiB/layer).
;   - Eviction & DMA race guard: executes strictly inside PFX_SLF_DMA_INFLIGHT
;     on save, rejects restore if PFX_SLF_DMA_INFLIGHT is still active, and
;     validates magic + ctx_len + FNV-1a header checksum before touching GPU.
;   - Graceful fallback: slots saved without DFlash2 (PFX_SLF_HAS_DF2_RING==0)
;     return 0 (DF2_URC_NO_SNAPSHOT) so caller cleanly falls back to B=1.
; ============================================================================
%ifndef URC_DF2_RING_INC
%define URC_DF2_RING_INC

bits 64
default rel

; --- DFlash2 5-Layer Ring Geometry (exact match to qwen38_engine.asm) ---
%define DF2_URC_RING_K_OFF      0x0000000   ; [5, 2048, 4, 128] f16 = 10 MiB
%define DF2_URC_RING_V_OFF      0x0A00000   ; [5, 2048, 4, 128] f16 = 10 MiB
%define DF2_URC_RING_LAYERS     5
%define DF2_URC_RING_SLOTS      2048
%define DF2_URC_SLOT_BYTES      1024        ; 4 local KV heads * 128 dims * 2 B
%define DF2_URC_LAYER_BYTES     0x200000    ; 2,097,152 B (2 MiB/layer)
%define DF2_URC_HALF_BYTES      0x0A00000   ; 10,485,760 B (10 MiB for K or V)
%define DF2_URC_META_BYTES      64          ; 64B header before K/V payload
%define DF2_URC_TOTAL_BYTES     (DF2_URC_META_BYTES + 2 * DF2_URC_HALF_BYTES)

%define DF2_URC_HDR_MAGIC       0x32464455  ; "UDF2"
%define DF2_URC_HDR_VERSION     1

; --- URC Slot Flag Extension (bit 5, zero conflict with prefix_cache_x86.inc bits 0..4) ---
%ifndef PFX_SLF_DMA_INFLIGHT
%define PFX_SLF_DMA_INFLIGHT    (1 << 4)
%endif
%define PFX_SLF_HAS_DF2_RING    (1 << 5)

; --- Return Codes ---
%define DF2_URC_RESTORED        1
%define DF2_URC_NO_SNAPSHOT     0
%define DF2_URC_OK              0
%define DF2_URC_ERR_INVALID     -1
%define DF2_URC_ERR_UNFLUSHED   -2
%define DF2_URC_ERR_INFLIGHT    -3
%define DF2_URC_ERR_DMA         -4

; --- Pr7Df2Meta Struct (32 bytes) ---
%define DF2M_CTX_POS0           0           ; u32 g_df2_ctx_pos0
%define DF2M_CTX_LEN            4           ; u32 g_df2_ctx_len
%define DF2M_N_CTX              8           ; u32 g_df2_n_ctx (must be 0 at snapshot!)
%define DF2M_PREV_A             12          ; u32 g_df2_prev_a
%define DF2M_LOG_SLOT           16          ; u32 g_df2_log_slot
%define DF2M_RESERVED0          20          ; u32
%define DF2M_RESERVED1          24          ; u64
%define DF2M_SIZE               32

; --- Pr7UrcDf2Hdr Struct (64 bytes, stored at +0 of per-rank DF2 DDR4 tail) ---
%define DF2H_MAGIC              0           ; u32 DF2_URC_HDR_MAGIC
%define DF2H_VERSION            4           ; u32 DF2_URC_HDR_VERSION
%define DF2H_CTX_POS0           8           ; u32
%define DF2H_CTX_LEN            12          ; u32
%define DF2H_N_CTX              16          ; u32 (0)
%define DF2H_VALID_SLOTS        20          ; u32 min(ctx_len, 2048)
%define DF2H_LAYER_BYTES        24          ; u32 valid_slots * 1024
%define DF2H_PREV_A             28          ; u32
%define DF2H_LOG_SLOT           32          ; u32
%define DF2H_RANK               36          ; u32 (0 or 1)
%define DF2H_RESERVED0          40          ; u64
%define DF2H_RESERVED1          48          ; u64
%define DF2H_CHECKSUM           56          ; u64 FNV-1a over bytes [0..55]
%define DF2H_SIZE               64

; --- Pr7UrcDf2Ops Struct (80 bytes, DMA + staging descriptor) ---
;   ce_submit_1d(edi=rank, rsi=src_va, rdx=dst_va, ecx=nbytes) -> rax=seq (or <0)
;   ce_wait(edi=rank, rsi=seq) -> rax=0 OK (or <0)
;   memcpy_nt(rdi=dst, rsi=src, rdx=nbytes) -> void
%define DF2O_CE_SUBMIT_1D       0           ; u64 fn ptr
%define DF2O_CE_WAIT            8           ; u64 fn ptr
%define DF2O_MEMCPY_NT          16          ; u64 fn ptr
%define DF2O_STAGE0_VA          24          ; u64 GPU 0 staging base (2 x stage_half)
%define DF2O_STAGE1_VA          32          ; u64 GPU 1 staging base (2 x stage_half)
%define DF2O_STAGE_HALF_BYTES   40          ; u64 (>= 0x200000, default 0x400000)
%define DF2O_AUX0_VA            48          ; u64 GPU 0 G_DF2_AUX_VA
%define DF2O_AUX1_VA            56          ; u64 GPU 1 G_DF2_AUX_VA
%define DF2O_N_RANKS            64          ; u32 (1 or 2; default 2)
%define DF2O_PAD                68          ; u32
%define DF2O_RESERVED           72          ; u64
%define DF2O_SIZE               80

%define DF2_FNV_OFFSET          0xcbf29ce484222325
%define DF2_FNV_PRIME           0x00000100000001b3

global pr7_urc_df2_ring_plan
global pr7_urc_df2_hdr_checksum
global pr7_urc_df2_snapshot
global pr7_urc_df2_restore

section .text

; ----------------------------------------------------------------------------
; pr7_urc_df2_ring_plan(edi = ctx_len) -> eax = valid_slots, edx = layer_bytes
; ----------------------------------------------------------------------------
pr7_urc_df2_ring_plan:
    mov     eax, edi
    cmp     eax, DF2_URC_RING_SLOTS
    jbe     .rp_ok
    mov     eax, DF2_URC_RING_SLOTS
.rp_ok:
    mov     edx, eax
    shl     edx, 10                         ; * 1024 B/slot
    ret

; ----------------------------------------------------------------------------
; u64 pr7_urc_df2_hdr_checksum(rdi = const void *hdr56) -> rax
;   Computes 64-bit FNV-1a over the first 56 bytes of Pr7UrcDf2Hdr.
; ----------------------------------------------------------------------------
pr7_urc_df2_hdr_checksum:
    mov     rax, DF2_FNV_OFFSET
    mov     r8,  DF2_FNV_PRIME
    xor     ecx, ecx
.hc_lp:
    cmp     ecx, 56
    jae     .hc_done
    movzx   edx, byte [rdi + rcx]
    xor     rax, rdx
    imul    rax, r8
    inc     ecx
    jmp     .hc_lp
.hc_done:
    ret

; ----------------------------------------------------------------------------
; Internal helper: slab index s in 0..9 -> (vram_off in rax, ddr_off in rdx)
;   s = 0..4 -> K layer s:   vram = DF2_URC_RING_K_OFF + s * 0x200000
;   s = 5..9 -> V layer s-5: vram = DF2_URC_RING_V_OFF + (s-5) * 0x200000
;   ddr_off  = DF2_URC_META_BYTES + s * layer_bytes
;   Input: edi = s (0..9), esi = layer_bytes
; ----------------------------------------------------------------------------
_urc_df2_slab_offsets:
    mov     eax, edi
    cmp     eax, DF2_URC_RING_LAYERS
    jb      .so_k
    sub     eax, DF2_URC_RING_LAYERS
    imul    rax, DF2_URC_LAYER_BYTES
    add     rax, DF2_URC_RING_V_OFF
    jmp     .so_ddr
.so_k:
    imul    rax, DF2_URC_LAYER_BYTES
    add     rax, DF2_URC_RING_K_OFF
.so_ddr:
    mov     edx, edi
    imul    rdx, rsi
    add     rdx, DF2_URC_META_BYTES
    ret

; ----------------------------------------------------------------------------
; Internal helper: validate Pr7UrcDf2Ops pointers for n_ranks (1 or 2)
;   rdi = ops, esi = n_ranks -> eax = 0 OK / -1 ERR
; ----------------------------------------------------------------------------
_urc_df2_validate_ops:
    cmp     qword [rdi + DF2O_CE_SUBMIT_1D], 0
    je      .vo_err
    cmp     qword [rdi + DF2O_CE_WAIT], 0
    je      .vo_err
    cmp     qword [rdi + DF2O_MEMCPY_NT], 0
    je      .vo_err
    cmp     qword [rdi + DF2O_STAGE0_VA], 0
    je      .vo_err
    cmp     qword [rdi + DF2O_AUX0_VA], 0
    je      .vo_err
    cmp     qword [rdi + DF2O_STAGE_HALF_BYTES], DF2_URC_LAYER_BYTES
    jb      .vo_err
    cmp     esi, 2
    jb      .vo_ok
    cmp     qword [rdi + DF2O_STAGE1_VA], 0
    je      .vo_err
    cmp     qword [rdi + DF2O_AUX1_VA], 0
    je      .vo_err
.vo_ok:
    xor     eax, eax
    ret
.vo_err:
    mov     eax, -1
    ret

; ----------------------------------------------------------------------------
; int pr7_urc_df2_snapshot(rdi = const Pr7UrcDf2Ops *ops,
;                          rsi = void *ddr4_rank0,
;                          rdx = void *ddr4_rank1,
;                          rcx = const Pr7Df2Meta *meta) -> eax (0 OK / <0 ERR)
;
; Saves all 5 layers of K and V (valid_slots = min(ctx_len, 2048)) from GPU 0
; (and GPU 1 if n_ranks==2) into the URC slot's DDR4 tail using double-buffered
; ping-pong staging overlapped with COPY4 D2H DMA!
; ----------------------------------------------------------------------------
pr7_urc_df2_snapshot:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack (88 B -> 16B aligned):
    ;   [0]=ops, [8]=ddr0, [16]=ddr1, [24]=meta, [32]=valid_slots, [36]=layer_bytes,
    ;   [40]=n_ranks, [48]=seq0, [56]=seq1, [64]=stage_half
    sub     rsp, 88

    test    rdi, rdi
    jz      .sn_inval
    test    rsi, rsi
    jz      .sn_inval
    test    rcx, rcx
    jz      .sn_inval
    cmp     dword [rcx + DF2M_N_CTX], 0
    jne     .sn_unflushed

    mov     [rsp + 0],  rdi
    mov     [rsp + 8],  rsi
    mov     [rsp + 16], rdx
    mov     [rsp + 24], rcx

    mov     eax, [rdi + DF2O_N_RANKS]
    test    eax, eax
    jnz     .sn_nr_ok
    mov     eax, 2
.sn_nr_ok:
    cmp     eax, 2
    ja      .sn_inval
    cmp     eax, 2
    jne     .sn_nr_set
    test    rdx, rdx
    jz      .sn_inval
.sn_nr_set:
    mov     [rsp + 40], eax

    mov     esi, eax
    call    _urc_df2_validate_ops
    test    eax, eax
    js      .sn_inval
    mov     rax, [rdi + DF2O_STAGE_HALF_BYTES]
    mov     [rsp + 64], rax
    mov     dword [rsp + 72], 0             ; pending DMA bitmask (bit0=r0, bit1=r1)

    ; Invalidate existing DDR4 header magic BEFORE any DMA so a failed snapshot
    ; can NEVER leave a stale valid "UDF2" header in a reused slot!
    mov     rax, [rsp + 8]
    mov     dword [rax + DF2H_MAGIC], 0
    cmp     dword [rsp + 40], 2
    jb      .sn_inv_done
    mov     rax, [rsp + 16]
    mov     dword [rax + DF2H_MAGIC], 0
.sn_inv_done:

    ; Plan transfer bytes = min(ctx_len, 2048) * 1024
    mov     rcx, [rsp + 24]
    mov     edi, [rcx + DF2M_CTX_LEN]
    call    pr7_urc_df2_ring_plan
    mov     [rsp + 32], eax                 ; valid_slots
    mov     [rsp + 36], edx                 ; layer_bytes
    test    edx, edx
    jz      .sn_write_hdrs                  ; ctx_len == 0 -> header-only snapshot

    ; Submit slab 0 into staging half 0 on rank 0 (and rank 1 if n_ranks==2)
    mov     r12, [rsp + 0]                  ; ops
    xor     edi, edi
    mov     esi, [rsp + 36]
    call    _urc_df2_slab_offsets           ; rax = vram_off(0)

    mov     r14, rax                        ; vram_off(0) (keep rsp 16B-aligned!)
    xor     edi, edi                        ; rank 0
    mov     rsi, [r12 + DF2O_AUX0_VA]
    add     rsi, r14
    mov     rdx, [r12 + DF2O_STAGE0_VA]     ; half 0
    mov     ecx, [rsp + 36]
    call    [r12 + DF2O_CE_SUBMIT_1D]
    mov     [rsp + 48], rax                 ; seq0
    test    rax, rax
    js      .sn_dma_err
    or      dword [rsp + 72], 1

    cmp     dword [rsp + 40], 2
    jb      .sn_lp_init
    mov     edi, 1
    mov     rsi, [r12 + DF2O_AUX1_VA]
    add     rsi, r14
    mov     rdx, [r12 + DF2O_STAGE1_VA]
    mov     ecx, [rsp + 36]
    call    [r12 + DF2O_CE_SUBMIT_1D]
    mov     [rsp + 56], rax                 ; seq1
    test    rax, rax
    js      .sn_dma_err
    or      dword [rsp + 72], 2

.sn_lp_init:
    xor     r13d, r13d                      ; slab s = 0..9
.sn_lp:
    ; Wait slab s on rank 0 (+ rank 1), clearing pending mask bits as each completes
    mov     r12, [rsp + 0]
    and     dword [rsp + 72], ~1
    xor     edi, edi
    mov     rsi, [rsp + 48]
    call    [r12 + DF2O_CE_WAIT]
    test    rax, rax
    js      .sn_dma_err
    cmp     dword [rsp + 40], 2
    jb      .sn_sub_next
    and     dword [rsp + 72], ~2
    mov     edi, 1
    mov     rsi, [rsp + 56]
    call    [r12 + DF2O_CE_WAIT]
    test    rax, rax
    js      .sn_dma_err

.sn_sub_next:
    ; Current half = (s & 1) * stage_half -> r14
    mov     eax, r13d
    and     eax, 1
    imul    r14, rax, 1
    imul    r14, [rsp + 64]

    ; Kick slab s+1 into OTHER staging half BEFORE CPU copies slab s -> DDR4!
    lea     ebx, [r13d + 1]
    cmp     ebx, (2 * DF2_URC_RING_LAYERS)
    jae     .sn_copy_cur
    mov     eax, ebx
    and     eax, 1
    imul    rbp, rax, 1
    imul    rbp, [rsp + 64]                 ; next_half_off
    mov     edi, ebx
    mov     esi, [rsp + 36]
    call    _urc_df2_slab_offsets           ; rax = vram_off(s+1)
    mov     r15, rax

    xor     edi, edi
    mov     rsi, [r12 + DF2O_AUX0_VA]
    add     rsi, r15
    mov     rdx, [r12 + DF2O_STAGE0_VA]
    add     rdx, rbp
    mov     ecx, [rsp + 36]
    call    [r12 + DF2O_CE_SUBMIT_1D]
    mov     [rsp + 48], rax
    test    rax, rax
    js      .sn_dma_err
    or      dword [rsp + 72], 1

    cmp     dword [rsp + 40], 2
    jb      .sn_copy_cur
    mov     edi, 1
    mov     rsi, [r12 + DF2O_AUX1_VA]
    add     rsi, r15
    mov     rdx, [r12 + DF2O_STAGE1_VA]
    add     rdx, rbp
    mov     ecx, [rsp + 36]
    call    [r12 + DF2O_CE_SUBMIT_1D]
    mov     [rsp + 56], rax
    test    rax, rax
    js      .sn_dma_err
    or      dword [rsp + 72], 2

.sn_copy_cur:
    ; Copy completed slab s from staging half r14 -> DDR4 rank 0 (+ rank 1)
    mov     edi, r13d
    mov     esi, [rsp + 36]
    call    _urc_df2_slab_offsets           ; rdx = ddr_off(s)
    mov     r15, rdx

    mov     rdi, [rsp + 8]
    add     rdi, r15
    mov     rsi, [r12 + DF2O_STAGE0_VA]
    add     rsi, r14
    mov     edx, [rsp + 36]
    call    [r12 + DF2O_MEMCPY_NT]

    cmp     dword [rsp + 40], 2
    jb      .sn_next
    mov     rdi, [rsp + 16]
    add     rdi, r15
    mov     rsi, [r12 + DF2O_STAGE1_VA]
    add     rsi, r14
    mov     edx, [rsp + 36]
    call    [r12 + DF2O_MEMCPY_NT]

.sn_next:
    inc     r13d
    cmp     r13d, (2 * DF2_URC_RING_LAYERS)
    jb      .sn_lp
    sfence

.sn_write_hdrs:
    ; Commit 64-byte verified headers LAST on rank 0 (and rank 1 if n_ranks==2)
    xor     r13d, r13d
.sn_hdr_lp:
    cmp     r13d, [rsp + 40]
    jae     .sn_ok
    mov     rdi, [rsp + 8]
    test    r13d, r13d
    jz      .sn_hdr_ptr
    mov     rdi, [rsp + 16]
.sn_hdr_ptr:
    mov     rcx, [rsp + 24]                 ; meta
    mov     dword [rdi + DF2H_MAGIC],       DF2_URC_HDR_MAGIC
    mov     dword [rdi + DF2H_VERSION],     DF2_URC_HDR_VERSION
    mov     eax,  [rcx + DF2M_CTX_POS0]
    mov     [rdi + DF2H_CTX_POS0],          eax
    mov     eax,  [rcx + DF2M_CTX_LEN]
    mov     [rdi + DF2H_CTX_LEN],           eax
    mov     dword [rdi + DF2H_N_CTX],       0
    mov     eax,  [rsp + 32]
    mov     [rdi + DF2H_VALID_SLOTS],       eax
    mov     eax,  [rsp + 36]
    mov     [rdi + DF2H_LAYER_BYTES],       eax
    mov     eax,  [rcx + DF2M_PREV_A]
    mov     [rdi + DF2H_PREV_A],            eax
    mov     eax,  [rcx + DF2M_LOG_SLOT]
    mov     [rdi + DF2H_LOG_SLOT],          eax
    mov     [rdi + DF2H_RANK],              r13d
    mov     qword [rdi + DF2H_RESERVED0],   0
    mov     qword [rdi + DF2H_RESERVED1],   0
    mov     rbx, rdi                        ; preserve hdr ptr (keep rsp 16B-aligned!)
    call    pr7_urc_df2_hdr_checksum
    mov     [rbx + DF2H_CHECKSUM],          rax
    inc     r13d
    jmp     .sn_hdr_lp

.sn_ok:
    sfence
    xor     eax, eax
    jmp     .sn_ret
.sn_inval:
    mov     eax, DF2_URC_ERR_INVALID
    jmp     .sn_ret
.sn_unflushed:
    mov     eax, DF2_URC_ERR_UNFLUSHED
    jmp     .sn_ret
.sn_dma_err:
    ; Drain any in-flight peer DMA so zero async copies touch staging after return!
    mov     r12, [rsp + 0]
    test    dword [rsp + 72], 1
    jz      .sn_err_chk1
    xor     edi, edi
    mov     rsi, [rsp + 48]
    call    [r12 + DF2O_CE_WAIT]
.sn_err_chk1:
    test    dword [rsp + 72], 2
    jz      .sn_err_ret
    mov     edi, 1
    mov     rsi, [rsp + 56]
    call    [r12 + DF2O_CE_WAIT]
.sn_err_ret:
    mov     eax, DF2_URC_ERR_DMA
.sn_ret:
    add     rsp, 88
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; int pr7_urc_df2_restore(rdi = const Pr7UrcDf2Ops *ops,
;                         rsi = const void *ddr4_rank0,
;                         rdx = const void *ddr4_rank1,
;                         ecx = u32 slot_flags,
;                         r8d = u32 expected_restored_len,
;                         r9  = Pr7Df2Meta *out_meta)
;   -> eax = 1 (DF2_URC_RESTORED), 0 (DF2_URC_NO_SNAPSHOT fallback), or <0 ERR
; ----------------------------------------------------------------------------
pr7_urc_df2_restore:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack (88 B): [0]=ops, [8]=ddr0, [16]=ddr1, [24]=out_meta, [32]=exp_len,
    ;               [36]=layer_bytes, [40]=n_ranks, [48]=seq0, [56]=seq1, [64]=stage_half
    sub     rsp, 88

    test    rdi, rdi
    jz      .rs_inval
    test    rsi, rsi
    jz      .rs_inval
    test    r9, r9
    jz      .rs_inval

    ; Race guard: refuse restore if async DMA is still inflight on this slot!
    test    ecx, PFX_SLF_DMA_INFLIGHT
    jnz     .rs_inflight
    ; Graceful fallback: slot saved without DFlash2 -> caller stays on B=1
    test    ecx, PFX_SLF_HAS_DF2_RING
    jz      .rs_fallback

    mov     [rsp + 0],  rdi
    mov     [rsp + 8],  rsi
    mov     [rsp + 16], rdx
    mov     [rsp + 24], r9
    mov     [rsp + 32], r8d

    mov     eax, [rdi + DF2O_N_RANKS]
    test    eax, eax
    jnz     .rs_nr_ok
    mov     eax, 2
.rs_nr_ok:
    cmp     eax, 2
    ja      .rs_inval
    cmp     eax, 2
    jne     .rs_nr_set
    test    rdx, rdx
    jz      .rs_inval
.rs_nr_set:
    mov     [rsp + 40], eax

    mov     esi, eax
    call    _urc_df2_validate_ops
    test    eax, eax
    js      .rs_inval
    mov     rax, [rdi + DF2O_STAGE_HALF_BYTES]
    mov     [rsp + 64], rax
    mov     dword [rsp + 72], 0             ; pending DMA bitmask

    ; Compute expected (valid_slots, layer_bytes)
    mov     edi, r8d
    call    pr7_urc_df2_ring_plan
    mov     ebp, eax                        ; expected valid_slots
    mov     [rsp + 36], edx                 ; expected layer_bytes

    ; Validate BOTH rank headers (magic, version, ctx_len, n_ctx==0, valid_slots, checksum)
    xor     r13d, r13d
.rs_chk_hdr:
    cmp     r13d, [rsp + 40]
    jae     .rs_hdr_ok
    mov     rbx, [rsp + 8]
    test    r13d, r13d
    jz      .rs_chk_go
    mov     rbx, [rsp + 16]
.rs_chk_go:
    cmp     dword [rbx + DF2H_MAGIC], DF2_URC_HDR_MAGIC
    jne     .rs_fallback
    cmp     dword [rbx + DF2H_VERSION], DF2_URC_HDR_VERSION
    jne     .rs_fallback
    mov     eax, [rsp + 32]
    cmp     [rbx + DF2H_CTX_LEN], eax
    jne     .rs_fallback
    cmp     dword [rbx + DF2H_N_CTX], 0
    jne     .rs_fallback
    cmp     [rbx + DF2H_VALID_SLOTS], ebp
    jne     .rs_fallback
    mov     eax, [rsp + 36]
    cmp     [rbx + DF2H_LAYER_BYTES], eax
    jne     .rs_fallback
    cmp     [rbx + DF2H_RANK], r13d
    jne     .rs_fallback
    mov     rdi, rbx
    call    pr7_urc_df2_hdr_checksum
    cmp     rax, [rbx + DF2H_CHECKSUM]
    jne     .rs_fallback
    inc     r13d
    jmp     .rs_chk_hdr

.rs_hdr_ok:
    cmp     dword [rsp + 36], 0
    je      .rs_fill_meta                   ; ctx_len == 0 -> no ring payload to DMA

    ; Pre-stage slab 0 into staging half 0 on rank 0 (+ rank 1)
    mov     r12, [rsp + 0]
    mov     rdi, [r12 + DF2O_STAGE0_VA]
    mov     rsi, [rsp + 8]
    add     rsi, DF2_URC_META_BYTES
    mov     edx, [rsp + 36]
    call    [r12 + DF2O_MEMCPY_NT]

    cmp     dword [rsp + 40], 2
    jb      .rs_pre_sf
    mov     rdi, [r12 + DF2O_STAGE1_VA]
    mov     rsi, [rsp + 16]
    add     rsi, DF2_URC_META_BYTES
    mov     edx, [rsp + 36]
    call    [r12 + DF2O_MEMCPY_NT]
.rs_pre_sf:
    sfence

    ; Overlapped H2D loop over slabs s = 0..9
    xor     r13d, r13d
.rs_lp:
    mov     r12, [rsp + 0]
    mov     eax, r13d
    and     eax, 1
    imul    r14, rax, 1
    imul    r14, [rsp + 64]                 ; cur_half_off
    mov     edi, r13d
    mov     esi, [rsp + 36]
    call    _urc_df2_slab_offsets           ; rax = vram_off(s)
    mov     r15, rax

    ; Submit slab s H2D on rank 0 (+ rank 1)
    xor     edi, edi
    mov     rsi, [r12 + DF2O_STAGE0_VA]
    add     rsi, r14
    mov     rdx, [r12 + DF2O_AUX0_VA]
    add     rdx, r15
    mov     ecx, [rsp + 36]
    call    [r12 + DF2O_CE_SUBMIT_1D]
    mov     [rsp + 48], rax
    test    rax, rax
    js      .rs_dma_err
    or      dword [rsp + 72], 1

    cmp     dword [rsp + 40], 2
    jb      .rs_stage_next
    mov     edi, 1
    mov     rsi, [r12 + DF2O_STAGE1_VA]
    add     rsi, r14
    mov     rdx, [r12 + DF2O_AUX1_VA]
    add     rdx, r15
    mov     ecx, [rsp + 36]
    call    [r12 + DF2O_CE_SUBMIT_1D]
    mov     [rsp + 56], rax
    test    rax, rax
    js      .rs_dma_err
    or      dword [rsp + 72], 2

.rs_stage_next:
    ; Overlap CPU staging of slab s+1 into OTHER half while GPU DMAs slab s!
    lea     ebx, [r13d + 1]
    cmp     ebx, (2 * DF2_URC_RING_LAYERS)
    jae     .rs_wait
    mov     eax, ebx
    and     eax, 1
    imul    rbp, rax, 1
    imul    rbp, [rsp + 64]                 ; next_half_off
    mov     edi, ebx
    mov     esi, [rsp + 36]
    call    _urc_df2_slab_offsets           ; rdx = ddr_off(s+1)
    mov     r15, rdx

    mov     rdi, [r12 + DF2O_STAGE0_VA]
    add     rdi, rbp
    mov     rsi, [rsp + 8]
    add     rsi, r15
    mov     edx, [rsp + 36]
    call    [r12 + DF2O_MEMCPY_NT]

    cmp     dword [rsp + 40], 2
    jb      .rs_stage_sf
    mov     rdi, [r12 + DF2O_STAGE1_VA]
    add     rdi, rbp
    mov     rsi, [rsp + 16]
    add     rsi, r15
    mov     edx, [rsp + 36]
    call    [r12 + DF2O_MEMCPY_NT]
.rs_stage_sf:
    sfence

.rs_wait:
    and     dword [rsp + 72], ~1
    xor     edi, edi
    mov     rsi, [rsp + 48]
    call    [r12 + DF2O_CE_WAIT]
    test    rax, rax
    js      .rs_dma_err
    cmp     dword [rsp + 40], 2
    jb      .rs_next
    and     dword [rsp + 72], ~2
    mov     edi, 1
    mov     rsi, [rsp + 56]
    call    [r12 + DF2O_CE_WAIT]
    test    rax, rax
    js      .rs_dma_err

.rs_next:
    inc     r13d
    cmp     r13d, (2 * DF2_URC_RING_LAYERS)
    jb      .rs_lp

.rs_fill_meta:
    ; Restore host DFlash2 metadata from validated rank-0 header!
    mov     rbx, [rsp + 8]
    mov     r9,  [rsp + 24]
    mov     eax, [rbx + DF2H_CTX_POS0]
    mov     [r9 + DF2M_CTX_POS0], eax
    mov     eax, [rbx + DF2H_CTX_LEN]
    mov     [r9 + DF2M_CTX_LEN],  eax
    mov     dword [r9 + DF2M_N_CTX], 0
    mov     eax, [rbx + DF2H_PREV_A]
    mov     [r9 + DF2M_PREV_A],   eax
    mov     eax, [rbx + DF2H_LOG_SLOT]
    mov     [r9 + DF2M_LOG_SLOT], eax
    mov     dword [r9 + DF2M_RESERVED0], 0
    mov     qword [r9 + DF2M_RESERVED1], 0

    mov     eax, DF2_URC_RESTORED
    jmp     .rs_ret
.rs_fallback:
    mov     eax, DF2_URC_NO_SNAPSHOT
    jmp     .rs_ret
.rs_inval:
    mov     eax, DF2_URC_ERR_INVALID
    jmp     .rs_ret
.rs_inflight:
    mov     eax, DF2_URC_ERR_INFLIGHT
    jmp     .rs_ret
.rs_dma_err:
    ; Drain any in-flight peer DMA before returning!
    mov     r12, [rsp + 0]
    test    dword [rsp + 72], 1
    jz      .rs_err_chk1
    xor     edi, edi
    mov     rsi, [rsp + 48]
    call    [r12 + DF2O_CE_WAIT]
.rs_err_chk1:
    test    dword [rsp + 72], 2
    jz      .rs_err_ret
    mov     edi, 1
    mov     rsi, [rsp + 56]
    call    [r12 + DF2O_CE_WAIT]
.rs_err_ret:
    mov     eax, DF2_URC_ERR_DMA
.rs_ret:
    add     rsp, 88
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%endif
