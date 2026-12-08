; SPDX-License-Identifier: MIT
; ============================================================================
; spec_sass_swap.inc - Pure x86-64 NASM Double-Buffered Executable SM70 Arena
;                      & Atomic Volta QMDv02_02 Hot-Swap Engine
;
; Zero libc. Zero libcuda.so. Zero ELF/cubin parsing. Zero cuModuleLoadData.
;
; Architecture:
;   - Keeps G_PROG_VA (1.68 MiB .rodata) strictly immutable as Golden fallback.
;   - Allocates one 1.75 MiB BAR1 Write-Combining executable ping-pong arena
;     per active rank (14 hot SM70 kernels x 2 banks [A, B] x 64 KiB = 1.75 MiB,
;     allocated ONLY when --spec-swap / --bench-spec-swap / --spec-sass active).
;   - Indexes every pre-built QMDv02_02 descriptor in [g_dev[r] + G_QMD_VA]
;     whose 49-bit PROGRAM_ADDRESS (dw48..dw49, offset +192) matches each
;     registered kernel's immutable Golden VA (zero runtime graph scan).
;   - Safe 4-step hot-swap between decode steps:
;       1. Stream N x 16 B SM70 slots directly into the INACTIVE BAR1 WC bank
;          via rep movsq (strict length-preserving Law 5: n_slots == golden).
;       2. mfence + uncached BAR1 dword readback to drain PCIe WC buffers.
;       3. Emit NVC3C0_INV_SHADER_CACHES_NO_WFI (0x1698 = 0x00001011, flushes
;          L0I$/L1I$, L1D$, constant cache) + NVC3C0_INVALIDATE_SKED_CACHES
;          (0x0298 = 0) + 64-bit completion semaphore on rank's compute channel.
;       4. Atomically patch aligned u64 [qmd + 192] = next_va & 0x1FFFFFFFFFFFF
;          across all indexed QMDs + mfence + WC readback of last QMD.
;   - Works on BOTH --single-card (TP=1) AND Dual-V100 (TP=2 lockstep!).
; ============================================================================
%ifndef SPEC_SASS_SWAP_INC
%define SPEC_SASS_SWAP_INC

%define SSW_MAX_KERNELS         14
%define SSW_SLOT_BYTES          0x10000             ; 64 KiB per ping-pong bank (max 4096 SM70 slots)
%define SSW_ARENA_BYTES         (SSW_MAX_KERNELS * 2 * SSW_SLOT_BYTES) ; 1,835,008 B (1.75 MiB)
%define SSW_MAX_QMDS_PER_K      1024                ; max indexed QMDs per kernel per rank
%define SSW_QMD_PROG_ADDR_OFF   192                 ; QMDv02_02 dw48..dw49 (48 * 4)
%define SSW_VA49_MASK           0x0001FFFFFFFFFFFF  ; 49-bit Volta virtual address mask
%define SSW_BANK_A              0
%define SSW_BANK_B              1
%define SSW_BANK_GOLDEN         2

; SswKernel descriptor offsets (64 B each)
%define SSWK_SIZE               64
%define SSWK_HOST_PTR           0                   ; u64 immutable .rodata ptr
%define SSWK_GOLDEN_VA          8                   ; u64 immutable G_PROG_VA + off
%define SSWK_BANK_A_VA          16                  ; u64 BAR1 WC Bank A GPU VA
%define SSWK_BANK_B_VA          24                  ; u64 BAR1 WC Bank B GPU VA
%define SSWK_ACTIVE_VA          32                  ; u64 live PROGRAM_ADDRESS
%define SSWK_N_BYTES            40                  ; u32 exact byte length (multiple of 16)
%define SSWK_N_SLOTS            44                  ; u32 n_bytes >> 4
%define SSWK_ACTIVE_BANK        48                  ; u32 (0=A, 1=B, 2=Golden)
%define SSWK_N_QMDS             52                  ; u32 indexed QMD count
%define SSWK_LOOP_START         56                  ; u32 primary inner hot-loop start slot (for stall/mutator passes)
%define SSWK_LOOP_END           60                  ; u32 primary inner hot-loop end slot (incl)

; Kernel registry IDs (shared with future mutator, verifier, and evolver modules)
%define SSW_KID_I3_BM32         0
%define SSW_KID_I3_SWIGLU       1
%define SSW_KID_I3_HMMA         2
%define SSW_KID_I3_16W          3
%define SSW_KID_GDN_B8          4
%define SSW_KID_VFP6_DB         5
%define SSW_KID_VFP6_SWIGLU     6
%define SSW_KID_VFP6_BM32       7
%define SSW_KID_I8_8W           8
%define SSW_KID_I8_16W          9
%define SSW_KID_GEMM_I3         10
%define SSW_KID_GEMM_I3_SWI     11
%define SSW_KID_GEMM_VFP6       12
%define SSW_KID_GEMM_I8         13

; Ensure adjacent boundary symbols from kernels_all_q38.o are visible for exact size math
extern k_gemv_bn8_i3g128_bm32_multi_sm70, k_gemv_bn8_i3g128_16w_sm70
extern k_gemv_bn8_ffn_swiglu_i3g128_sm70, k_tp1_f16_res_rmsnorm_sm70
extern k_gemv_bn8_hmma_i3g128_sm70, k_gemv_bn16_hmma_i3g128_sm70
extern k_gdn_decode_fused_b8_sm70, k_gdn_decode_fused_multislot_sm70
extern k_gemv_bn8_hmma_vfp6_db_sm70, k_gemv_bn8_hmma_i8g64_8w_sm70
extern k_gemv_bn8_ffn_swiglu_vfp6_sm70, k_lmhead_b8_hmma_i8g64_8w_sm70
extern k_gemv_bn8_vfp6_bm32_multi_sm70, k_gemv_bn8_i8g64_16w_sm70
extern k_dflash_supp_score_i8g64_sm70
extern k_gemm_i3g128_rd32_h884_sm70, k_gemm_i3g128_rd32_swiglu_h884_sm70
extern k_gemm_vfp6_rd32_h884_sm70, k_gemm_i8g64_rd32_h884_sm70
extern k_gemm_vfp6_rd32_swiglu_h884_sm70

global g_spec_swap_enabled, g_bench_spec_swap
global g_ssw_ready, g_ssw_swap_count
global g_ssw_last_upload_ns, g_ssw_last_inv_ns, g_ssw_last_flip_ns
global ssw_init, ssw_get_kernel, ssw_inv_shader_icache
global ssw_upload_inactive, ssw_commit_bank, ssw_upload_and_swap
global ssw_revert_golden, ssw_revert_all_golden
global q38_run_bench_spec_swap

section .bss
alignb 64
g_spec_swap_enabled:    resd 1          ; 1=allocate ping-pong arenas & index QMDs
g_bench_spec_swap:      resd 1          ; 1=run --bench-spec-swap live silicon self-test
g_ssw_ready:            resd 1          ; 1 after ssw_init completes
g_ssw_pad0:             resd 1
g_ssw_arena_va:         resq 2          ; [rank] 1.75 MiB BAR1 WC executable ping-pong arena
g_ssw_swap_count:       resq 1          ; total successful hot-swaps performed
g_ssw_last_upload_ns:   resq 1          ; last BAR1 WC write + flush duration (ns)
g_ssw_last_inv_ns:      resq 1          ; last NVC3C0 0x1698 I$ + 0x0298 SKED inv duration (ns)
g_ssw_last_flip_ns:     resq 1          ; last atomic QMD dw48..dw49 patch duration (ns)
alignb 64
g_ssw_kerns:            resb (2 * SSW_MAX_KERNELS * SSWK_SIZE)
alignb 64
g_ssw_qmd_pool:         resq (2 * SSW_MAX_KERNELS * SSW_MAX_QMDS_PER_K)
alignb 64
g_ssw_scratch:          resb SSW_SLOT_BYTES ; 64 KiB host scratch for mutated bytecode staging
alignb 16
g_ssw_ref_toks:         resd 16
g_ssw_rep_toks:         resd 16
g_ssw_sha_ref:          resb 32
g_ssw_sha_rep:          resb 32

section .rodata
align 8
; Table entries: dq start_sym, next_sym, name_ptr, loop_start, loop_end (40 B / entry)
%define SSW_META_STRIDE 40
ssw_kmeta_table:
    dq k_gemv_bn8_i3g128_bm32_multi_sm70, k_gemv_bn8_i3g128_16w_sm70,          s_ssw_k0,  108, 264
    dq k_gemv_bn8_ffn_swiglu_i3g128_sm70, k_gemv_bn8_i3g128_bm32_multi_sm70,   s_ssw_k1,   96, 252
    dq k_gemv_bn8_hmma_i3g128_sm70,       k_gemv_bn16_hmma_i3g128_sm70,        s_ssw_k2,  126, 282
    dq k_gemv_bn8_i3g128_16w_sm70,        k_tp1_f16_res_rmsnorm_sm70,          s_ssw_k3,  100, 256
    dq k_gdn_decode_fused_b8_sm70,        k_gdn_decode_fused_multislot_sm70,   s_ssw_k4,  482, 631
    dq k_gemv_bn8_hmma_vfp6_db_sm70,      k_gemv_bn8_hmma_i8g64_8w_sm70,       s_ssw_k5,  124, 264
    dq k_gemv_bn8_ffn_swiglu_vfp6_sm70,   k_gemv_bn8_hmma_vfp6_db_sm70,        s_ssw_k6,   96, 236
    dq k_gemv_bn8_vfp6_bm32_multi_sm70,   k_gemv_bn8_i8g64_16w_sm70,           s_ssw_k7,  108, 248
    dq k_gemv_bn8_hmma_i8g64_8w_sm70,     k_lmhead_b8_hmma_i8g64_8w_sm70,      s_ssw_k8,  124, 240
    dq k_gemv_bn8_i8g64_16w_sm70,         k_dflash_supp_score_i8g64_sm70,      s_ssw_k9,  100, 216
    dq k_gemm_i3g128_rd32_h884_sm70,      k_gemm_i3g128_rd32_swiglu_h884_sm70, s_ssw_k10, 705, 1088
    dq k_gemm_i3g128_rd32_swiglu_h884_sm70, k_gemv_bn8_ffn_swiglu_i3g128_sm70, s_ssw_k11, 705, 1088
    dq k_gemm_vfp6_rd32_h884_sm70,        k_gemm_i8g64_rd32_h884_sm70,         s_ssw_k12, 705, 1088
    dq k_gemm_i8g64_rd32_h884_sm70,       k_gemm_vfp6_rd32_swiglu_h884_sm70,   s_ssw_k13, 705, 1088

s_ssw_k0:  db "k_gemv_bn8_i3g128_bm32_multi_sm70", 0
s_ssw_k1:  db "k_gemv_bn8_ffn_swiglu_i3g128_sm70", 0
s_ssw_k2:  db "k_gemv_bn8_hmma_i3g128_sm70", 0
s_ssw_k3:  db "k_gemv_bn8_i3g128_16w_sm70", 0
s_ssw_k4:  db "k_gdn_decode_fused_b8_sm70", 0
s_ssw_k5:  db "k_gemv_bn8_hmma_vfp6_db_sm70", 0
s_ssw_k6:  db "k_gemv_bn8_ffn_swiglu_vfp6_sm70", 0
s_ssw_k7:  db "k_gemv_bn8_vfp6_bm32_multi_sm70", 0
s_ssw_k8:  db "k_gemv_bn8_hmma_i8g64_8w_sm70", 0
s_ssw_k9:  db "k_gemv_bn8_i8g64_16w_sm70", 0
s_ssw_k10: db "k_gemm_i3g128_rd32_h884_sm70", 0
s_ssw_k11: db "k_gemm_i3g128_rd32_swiglu_h884_sm70", 0
s_ssw_k12: db "k_gemm_vfp6_rd32_h884_sm70", 0
s_ssw_k13: db "k_gemm_i8g64_rd32_h884_sm70", 0

msg_ssw_ok1:    db "[OK] SPEC-SASS executable ping-pong arena ready (ranks=", 0
msg_ssw_ok2:    db ", arena=1792 KiB/rank, indexed_qmds=", 0
msg_ssw_ok3:    db ", golden G_PROG_VA immutable)", 10, 0
msg_ssw_err_alc: db "[ERR] SPEC-SASS ping-pong BAR1 arena gpu_alloc failed", 10, 0
msg_ssw_err_sz: db "[ERR] SPEC-SASS kernel metadata length invalid or >64 KiB", 10, 0

msg_ssb_hdr:    db "[SPEC-SWAP] Running live atomic QMDv02_02 hot-swap self-test (ranks=", 0
msg_ssb_hdr2:   db ")...", 10, 0
msg_ssb_tgt:    db "[SPEC-SWAP] Primary target: ", 0
msg_ssb_tgt2:   db " (slots=", 0
msg_ssb_tgt3:   db ", qmds/rank=", 0
msg_ssb_tgt4:   db ", loop=", 0
msg_ssb_dots:   db "..", 0
msg_ssb_rp:     db ")", 10, 0
msg_ssb_gold:   db "[SPEC-SWAP] Golden 16-tok decode: ", 0
msg_ssb_pp:     db "[SPEC-SWAP] Test 1 (16x live Bank A<->B ping-pong mid-sentence): ", 0
msg_ssb_lat:    db "  last_swap: upload_wc=", 0
msg_ssb_inv:    db " ns, icache_inv=", 0
msg_ssb_flp:    db " ns, qmd_flip=", 0
msg_ssb_pq:     db " ns (", 0
msg_ssb_pq2:    db " ns/QMD)", 10, 0
msg_ssb_mut:    db "[SPEC-SWAP] Test 2 (mutated stall=11 conservative Bank A): ", 0
msg_ssb_mut2:   db " us (inflated_slots=", 0
msg_ssb_mut3:   db ") -> live hot-swap Bank B (tight): ", 0
msg_ssb_rev:    db "[SPEC-SWAP] Test 3 (zero-DMA revert to immutable G_PROG_VA): ", 0
msg_ssb_us:     db " us", 10, 0
msg_ssb_sha:    db "  sha256_ref=", 0
msg_ssb_sha2:   db " rep=", 0
msg_ssb_ex:     db " (16/16 EXACT)", 10, 0
msg_ssb_fail:   db "[SPEC-SWAP] FAIL: mismatch or no active target kernel!", 10, 0
msg_ssb_pass:   db "[SPEC-SWAP] PASS (all live hot-swaps & revert 100% bit-exact, total_swaps=", 0

align 4
ssw_bench_prompt:
    dd 7985, 264, 356, 729, 311, 10818, 279, 5810, 1472, 315, 264, 2117, 13, 198, 198, 32

section .text

; ----------------------------------------------------------------------------
; ssw_get_kernel(edi=rank, esi=kid) -> rax = SswKernel* or 0
; ----------------------------------------------------------------------------
ssw_get_kernel:
    cmp     edi, [rel g_n_ranks]
    jae     .sgk_bad
    cmp     esi, SSW_MAX_KERNELS
    jae     .sgk_bad
    mov     eax, edi
    imul    eax, SSW_MAX_KERNELS
    add     eax, esi
    shl     rax, 6                              ; * 64 (SSWK_SIZE)
    lea     rcx, [rel g_ssw_kerns]
    add     rax, rcx
    ret
.sgk_bad:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; Internal: ssw_qmd_list_ptr(edi=rank, esi=kid) -> rax = u64* qmd_ptrs[1024]
; ----------------------------------------------------------------------------
ssw_qmd_list_ptr:
    mov     eax, edi
    imul    eax, SSW_MAX_KERNELS
    add     eax, esi
    shl     rax, 13                             ; * 1024 * 8 = 8192 B
    lea     rcx, [rel g_ssw_qmd_pool]
    add     rax, rcx
    ret

; ----------------------------------------------------------------------------
; ssw_inv_shader_icache(edi=rank) -> rax = 0 OK, -1 err
; Flushes L0I$/L1I$, L1D$, constant cache (0x1698 = 0x1011) + SKED (0x0298 = 0).
; ----------------------------------------------------------------------------
ssw_inv_shader_icache:
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .sic_err0
    push    rbx
    push    r12
    sub     rsp, 8
    mov     ebx, edi
    call    gpu_set_active

    mov     eax, ebx
    imul    rax, G_STRIDE
    lea     r12, [rel g_dev]
    add     r12, rax
    mov     r8, [r12 + G_CTRL_VA]
    lea     r9, [r8 + CTRL_SEM_OFF]
    add     r8, CTRL_PB_SSW_OFF                 ; dedicated PB slot; never clobber CTRL_PB_OFF (+0)!
    inc     qword [r12 + G_SEM_SEQ]
    mov     r10, [r12 + G_SEM_SEQ]

    xor     ecx, ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_INV_SHADER_CACHES_NO_WFI, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC3C0_INV_ALL_CACHES_VAL   ; 0x00001011 (I$ + D$ + C$)
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_INVALIDATE_SKED_CACHES, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(0, NVC36F_SEM_ADDR_LO, 5)
    inc     ecx
    mov     [r8 + rcx*4], r9d
    inc     ecx
    mov     rax, r9
    shr     rax, 32
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     [r8 + rcx*4], r10d
    inc     ecx
    mov     rax, r10
    shr     rax, 32
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], NVC36F_SEM_EXEC_REL64
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(0, NVC36F_NON_STALL_INTR, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx
    sfence

    mov     rdi, r8
    mov     esi, ecx
    call    gpu_submit_compute

    mov     rdi, [r12 + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, [r12 + G_SEM_SEQ]
    call    gpu_wait_u64
    test    rax, rax
    js      .sic_err
    xor     edi, edi
    call    gpu_set_active
    xor     eax, eax
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
.sic_err:
    xor     edi, edi
    call    gpu_set_active
    mov     rax, -1
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
.sic_err0:
    mov     rax, -1
    ret

; ----------------------------------------------------------------------------
; ssw_init() -> rax = 0 OK (or disabled no-op), -1 fail-closed error
; ----------------------------------------------------------------------------
ssw_init:
    mov     dword [rel g_ssw_ready], 0
    mov     qword [rel g_ssw_swap_count], 0
    mov     qword [rel g_ssw_arena_va], 0
    mov     qword [rel g_ssw_arena_va + 8], 0
    cmp     dword [rel g_spec_swap_enabled], 0
    je      .sswi_noop

    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    ; [rsp+0]=total_indexed_qmds, [rsp+8]=rank
    mov     qword [rsp + 0], 0

    ; Zero SswKernel table
    lea     rdi, [rel g_ssw_kerns]
    xor     eax, eax
    mov     ecx, (2 * SSW_MAX_KERNELS * SSWK_SIZE) / 8
    rep     stosq

    xor     r13d, r13d                          ; rank = 0 .. g_n_ranks-1
.sswi_rank_lp:
    cmp     r13d, [rel g_n_ranks]
    jge     .sswi_ranks_done
    mov     [rsp + 8], r13

    mov     edi, r13d
    call    gpu_set_active
    mov     rdi, SSW_ARENA_BYTES
    mov     rsi, (GPU_ALLOC_CPU | GPU_ALLOC_WC)
    call    gpu_alloc
    test    rax, rax
    jnz     .sswi_alc_ok
    lea     rdi, [rel msg_ssw_err_alc]
    call    sys_write_str
    jmp     .sswi_fail
.sswi_alc_ok:
    lea     rcx, [rel g_ssw_arena_va]
    mov     [rcx + r13*8], rax
    mov     r14, rax                            ; arena_base_va

    mov     rax, r13
    imul    rax, G_STRIDE
    lea     r12, [rel g_dev]
    add     r12, rax                            ; r12 = &g_dev[rank]

    ; Populate all 14 SswKernel descriptors using linker-exact (next_sym - start_sym)
    xor     ebx, ebx                            ; kid = 0..13
    lea     rbp, [rel sass_kernels_start]
.sswi_k_lp:
    mov     eax, ebx
    imul    eax, SSW_META_STRIDE
    lea     r15, [rel ssw_kmeta_table]
    add     r15, rax

    mov     r8, [r15 + 0]                       ; host start_sym
    mov     r9, [r15 + 8]                       ; host next_sym
    sub     r9, r8                              ; n_bytes
    test    r9, r9
    jle     .sswi_bad_sz
    cmp     r9, SSW_SLOT_BYTES
    ja      .sswi_bad_sz
    test    r9, 15
    jnz     .sswi_bad_sz

    mov     edi, r13d
    mov     esi, ebx
    call    ssw_get_kernel                      ; rax = SswKernel*
    mov     [rax + SSWK_HOST_PTR], r8
    mov     r10, r8
    sub     r10, rbp                            ; offset from sass_kernels_start
    add     r10, [r12 + G_PROG_VA]
    mov     rcx, SSW_VA49_MASK
    and     r10, rcx
    mov     [rax + SSWK_GOLDEN_VA], r10
    mov     [rax + SSWK_ACTIVE_VA], r10

    mov     ecx, ebx
    shl     rcx, 17                             ; kid * 2 * 64 KiB
    lea     r10, [r14 + rcx]
    mov     [rax + SSWK_BANK_A_VA], r10
    add     r10, SSW_SLOT_BYTES
    mov     [rax + SSWK_BANK_B_VA], r10

    mov     [rax + SSWK_N_BYTES], r9d
    shr     r9d, 4
    mov     [rax + SSWK_N_SLOTS], r9d
    mov     dword [rax + SSWK_ACTIVE_BANK], SSW_BANK_GOLDEN
    mov     dword [rax + SSWK_N_QMDS], 0
    mov     r10d, [r15 + 24]
    mov     [rax + SSWK_LOOP_START], r10d
    mov     r10d, [r15 + 32]
    mov     [rax + SSWK_LOOP_END], r10d

    inc     ebx
    cmp     ebx, SSW_MAX_KERNELS
    jl      .sswi_k_lp

    ; One-time scan over [g_dev[rank].G_QMD_VA] (0..G_NQMD-1) to index matching QMDs
    xor     ebp, ebp                            ; qmd index
    mov     r15d, [r12 + G_NQMD]
    mov     r14, [r12 + G_QMD_VA]
.sswi_q_lp:
    cmp     ebp, r15d
    jge     .sswi_q_done
    mov     rax, rbp
    shl     rax, 10                             ; * QSLOT_STRIDE (0x400)
    lea     r8, [r14 + rax]                     ; qmd_ptr
    mov     r9, [r8 + SSW_QMD_PROG_ADDR_OFF]
    mov     rcx, SSW_VA49_MASK
    and     r9, rcx

    xor     ebx, ebx
.sswi_match_lp:
    mov     edi, r13d
    mov     esi, ebx
    call    ssw_get_kernel
    cmp     r9, [rax + SSWK_GOLDEN_VA]
    jne     .sswi_match_nxt
    mov     edx, [rax + SSWK_N_QMDS]
    cmp     edx, SSW_MAX_QMDS_PER_K
    jae     .sswi_match_brk
    push    rax
    push    rdx
    mov     edi, r13d
    mov     esi, ebx
    call    ssw_qmd_list_ptr
    pop     rdx
    mov     [rax + rdx*8], r8
    pop     rax
    inc     dword [rax + SSWK_N_QMDS]
    inc     qword [rsp + 0]
    jmp     .sswi_match_brk
.sswi_match_nxt:
    inc     ebx
    cmp     ebx, SSW_MAX_KERNELS
    jl      .sswi_match_lp
.sswi_match_brk:
    inc     ebp
    jmp     .sswi_q_lp
.sswi_q_done:
    inc     r13d
    jmp     .sswi_rank_lp

.sswi_ranks_done:
    xor     edi, edi
    call    gpu_set_active
    mov     dword [rel g_ssw_ready], 1

    lea     rdi, [rel msg_ssw_ok1]
    call    sys_write_str
    mov     edi, [rel g_n_ranks]
    call    sys_print_u64
    lea     rdi, [rel msg_ssw_ok2]
    call    sys_write_str
    mov     rdi, [rsp + 0]
    call    sys_print_u64
    lea     rdi, [rel msg_ssw_ok3]
    call    sys_write_str

    xor     eax, eax
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.sswi_bad_sz:
    lea     rdi, [rel msg_ssw_err_sz]
    call    sys_write_str
.sswi_fail:
    xor     edi, edi
    call    gpu_set_active
    mov     rax, -1
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.sswi_noop:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; ssw_upload_inactive(edi=rank, esi=kid, rdx=host_buf, ecx=n_slots)
;   -> eax = next_bank (0 or 1), or -1 on error.
; Copies N x 16 B into inactive BAR1 WC bank + readback flush + I$/SKED inv.
; Records g_ssw_last_upload_ns and g_ssw_last_inv_ns.
; ----------------------------------------------------------------------------
ssw_upload_inactive:
    cmp     dword [rel g_ssw_ready], 0
    je      .sui_err0
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .sui_err0
    test    rdx, rdx
    jz      .sui_err0
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     r12d, edi                           ; rank
    mov     r13d, esi                           ; kid
    mov     r14, rdx                            ; host_buf
    mov     r15d, ecx                           ; n_slots

    call    ssw_get_kernel
    test    rax, rax
    jz      .sui_err
    mov     rbx, rax                            ; SswKernel*
    ; Strict length-preserving invariant (Volta Law 5 L0I$ cliff guard!)
    cmp     r15d, [rbx + SSWK_N_SLOTS]
    jne     .sui_err

    ; Pick inactive bank: if currently Bank A (0) -> Bank B (1); else -> Bank A (0)
    xor     ebp, ebp
    cmp     dword [rbx + SSWK_ACTIVE_BANK], SSW_BANK_A
    jne     .sui_bank_ok
    mov     ebp, SSW_BANK_B
.sui_bank_ok:
    mov     rdi, [rbx + SSWK_BANK_A_VA]
    test    ebp, ebp
    jz      .sui_dst_ok
    mov     rdi, [rbx + SSWK_BANK_B_VA]
.sui_dst_ok:
    mov     [rsp + 8], rdi                      ; save dst_va

    call    sys_clock_ns
    mov     [rsp + 0], rax

    ; Direct BAR1 Write-Combining stream (rep movsq) + uncached dword readback flush!
    mov     rdi, [rsp + 8]
    mov     rsi, r14
    mov     ecx, [rbx + SSWK_N_BYTES]
    shr     ecx, 3                              ; qwords (n_bytes % 16 == 0)
    rep     movsq
    mfence
    mov     rax, [rsp + 8]
    mov     eax, [rax]                          ; BAR1 WC flush readback
    lfence

    call    sys_clock_ns
    sub     rax, [rsp + 0]
    mov     [rel g_ssw_last_upload_ns], rax

    ; Flush GPU L0I$/L1I$/L1D$/C$ + SKED caches before swapping QMD pointer
    call    sys_clock_ns
    mov     [rsp + 0], rax
    mov     edi, r12d
    call    ssw_inv_shader_icache
    test    rax, rax
    js      .sui_err
    call    sys_clock_ns
    sub     rax, [rsp + 0]
    mov     [rel g_ssw_last_inv_ns], rax

    mov     eax, ebp                            ; return next_bank (0 or 1)
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.sui_err:
    mov     eax, -1
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.sui_err0:
    mov     eax, -1
    ret

; ----------------------------------------------------------------------------
; ssw_commit_bank(edi=rank, esi=kid, edx=bank [0=A|1=B|2=Golden]) -> rax = flip_ns or -1
; Atomically updates aligned u64 QMDv02_02 dw48..dw49 (PROGRAM_ADDRESS) on
; every indexed QMD for (rank, kid) + mfence + WC readback verify.
; ----------------------------------------------------------------------------
ssw_commit_bank:
    cmp     dword [rel g_ssw_ready], 0
    je      .scb_err0
    cmp     edx, SSW_BANK_GOLDEN
    ja      .scb_err0
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 16
    mov     r12d, edi
    mov     r13d, esi
    mov     r14d, edx

    call    ssw_get_kernel
    test    rax, rax
    jz      .scb_err
    mov     rbx, rax

    ; Resolve target 49-bit GPU VA
    cmp     r14d, SSW_BANK_A
    je      .scb_va_a
    cmp     r14d, SSW_BANK_B
    je      .scb_va_b
    mov     rbp, [rbx + SSWK_GOLDEN_VA]
    jmp     .scb_va_ok
.scb_va_a:
    mov     rbp, [rbx + SSWK_BANK_A_VA]
    jmp     .scb_va_ok
.scb_va_b:
    mov     rbp, [rbx + SSWK_BANK_B_VA]
.scb_va_ok:
    mov     rax, SSW_VA49_MASK
    and     rbp, rax

    mov     edi, r12d
    mov     esi, r13d
    call    ssw_qmd_list_ptr
    mov     r12, rax                            ; u64* qmd_list
    mov     r13d, [rbx + SSWK_N_QMDS]

    call    sys_clock_ns
    mov     [rsp + 0], rax

    test    r13d, r13d
    jz      .scb_no_qmds
    xor     ecx, ecx
.scb_lp:
    mov     rdi, [r12 + rcx*8]
    mov     [rdi + SSW_QMD_PROG_ADDR_OFF], rbp  ; atomic aligned 64-bit dw48..dw49 write!
    inc     ecx
    cmp     ecx, r13d
    jl      .scb_lp
    mfence
    mov     eax, [rdi + SSW_QMD_PROG_ADDR_OFF]  ; WC flush readback on last QMD
    lfence
.scb_no_qmds:
    mov     [rbx + SSWK_ACTIVE_VA], rbp
    mov     [rbx + SSWK_ACTIVE_BANK], r14d
    inc     qword [rel g_ssw_swap_count]

    call    sys_clock_ns
    sub     rax, [rsp + 0]
    mov     [rel g_ssw_last_flip_ns], rax

    add     rsp, 16
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.scb_err:
    mov     rax, -1
    add     rsp, 16
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.scb_err0:
    mov     rax, -1
    ret

; ----------------------------------------------------------------------------
; ssw_upload_and_swap(edi=rank, esi=kid, rdx=host_buf, ecx=n_slots) -> rax = total_ns or -1
; ----------------------------------------------------------------------------
ssw_upload_and_swap:
    push    rbx
    push    rbp
    sub     rsp, 8
    mov     ebx, edi
    mov     ebp, esi
    call    ssw_upload_inactive
    test    eax, eax
    js      .suas_err
    mov     edi, ebx
    mov     esi, ebp
    mov     edx, eax
    call    ssw_commit_bank
    test    rax, rax
    js      .suas_err
    add     rax, [rel g_ssw_last_upload_ns]
    add     rax, [rel g_ssw_last_inv_ns]
    add     rsp, 8
    pop     rbp
    pop     rbx
    ret
.suas_err:
    mov     rax, -1
    add     rsp, 8
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; ssw_revert_golden(edi=rank, esi=kid) -> rax = flip_ns or -1 (zero DMA!)
; ----------------------------------------------------------------------------
ssw_revert_golden:
    push    rbx
    push    rbp
    sub     rsp, 8
    mov     ebx, edi
    mov     ebp, esi
    call    ssw_inv_shader_icache
    test    rax, rax
    js      .srg_err
    mov     edi, ebx
    mov     esi, ebp
    mov     edx, SSW_BANK_GOLDEN
    call    ssw_commit_bank
    add     rsp, 8
    pop     rbp
    pop     rbx
    ret
.srg_err:
    mov     rax, -1
    add     rsp, 8
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; ssw_revert_all_golden(edi=rank) -> rax = 0 OK, -1 err
; ----------------------------------------------------------------------------
ssw_revert_all_golden:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     r12d, edi
    call    ssw_inv_shader_icache
    test    rax, rax
    js      .srag_err
    xor     ebx, ebx
.srag_lp:
    mov     edi, r12d
    mov     esi, ebx
    mov     edx, SSW_BANK_GOLDEN
    call    ssw_commit_bank
    inc     ebx
    cmp     ebx, SSW_MAX_KERNELS
    jl      .srag_lp
    xor     eax, eax
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
.srag_err:
    mov     rax, -1
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal: ssw_inflate_stalls_legal(rdi=buf, esi=loop_start, edx=loop_end, ecx=n_slots)
;   -> eax = count of inflated slots.
; Legal Volta Law 1/2 stall inflation inside hot loop: raises stall in [1..5]
; ONLY on pure fixed-latency ALU slots (wr=7, rd=7, wait=0, no_yield=1, scalar/
; vector ALU opcodes; never touches HMMA.884, BRA, BAR.SYNC, or LSU/SFU ops!)
; to stall = 11 (strictly < 12 -> legal without yield!), proving GPU silicon
; actually fetches & executes the swapped ping-pong bank.
; ----------------------------------------------------------------------------
ssw_inflate_stalls_legal:
    xor     eax, eax
    cmp     edx, ecx
    jb      .sisl_ok
    lea     edx, [ecx - 1]
.sisl_ok:
    cmp     esi, edx
    jg      .sisl_done
.sisl_lp:
    mov     r8d, esi
    shl     r8, 4
    mov     r9, [rdi + r8 + 0]                  ; lo
    mov     r10, [rdi + r8 + 8]                 ; hi
    test    r9, r9
    jz      .sisl_nxt
    ; Check bit 45 (no_yield == 1)
    bt      r10, 45
    jnc     .sisl_nxt
    ; Require wr==7 (hi[48:46]), rd==7 (hi[51:49]), wait==0 (hi[57:52]) -> (hi>>46)&0xFFF == 0x03F
    mov     r11, r10
    shr     r11, 46
    and     r11d, 0xFFF
    cmp     r11d, 0x03F
    jne     .sisl_nxt
    ; Pure ALU opcode whitelist (skip HMMA 0x236, BRA 0x947, BAR 0xb1d, LSU/SFU/pred)
    mov     r11d, r9d
    and     r11d, 0xFFF
    cmp     r11d, 0x210                         ; IADD3
    je      .sisl_alu_ok
    cmp     r11d, 0x810                         ; IADD3 (imm)
    je      .sisl_alu_ok
    cmp     r11d, 0x212                         ; LOP3
    je      .sisl_alu_ok
    cmp     r11d, 0x812                         ; LOP3 (imm)
    je      .sisl_alu_ok
    cmp     r11d, 0x819                         ; SHF (imm)
    je      .sisl_alu_ok
    cmp     r11d, 0x220                         ; FADD
    je      .sisl_alu_ok
    cmp     r11d, 0x221                         ; FMUL
    je      .sisl_alu_ok
    cmp     r11d, 0x223                         ; FFMA
    je      .sisl_alu_ok
    cmp     r11d, 0x230                         ; HADD2
    je      .sisl_alu_ok
    cmp     r11d, 0x232                         ; HMUL2
    je      .sisl_alu_ok
    cmp     r11d, 0x816                         ; PRMT (imm)
    jne     .sisl_nxt
.sisl_alu_ok:
    ; Extract stall = hi[44:41]
    mov     r11, r10
    shr     r11, 41
    and     r11d, 0xF
    test    r11d, r11d
    jz      .sisl_nxt
    cmp     r11d, 5
    ja      .sisl_nxt
    ; Replace stall with 11 (0xB) — legal on GV100 since 11 <= 11 with no_yield=1!
    mov     rcx, 0xF
    shl     rcx, 41
    not     rcx
    and     r10, rcx
    mov     rcx, 11
    shl     rcx, 41
    or      r10, rcx
    mov     [rdi + r8 + 8], r10
    inc     eax
.sisl_nxt:
    inc     esi
    cmp     esi, edx
    jle     .sisl_lp
.sisl_done:
    ret

; ----------------------------------------------------------------------------
; Internal: ssw_run_16_decode(rdi=out_toks_u32[16], esi=swap_kid_or_neg1) -> rax = decode_ns
; If esi >= 0, performs live Bank A<->B ping-pong swap between EVERY token!
; ----------------------------------------------------------------------------
ssw_run_16_decode:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 24
    mov     r12, rdi                            ; out_toks
    mov     r13d, esi                           ; swap_kid or -1

    call    q38_engine_reset
    lea     rdi, [rel ssw_bench_prompt]
    mov     esi, 16
    xor     edx, edx
    call    q38_forward_batch
    test    eax, eax
    js      .sr16_err
    mov     [rsp + 0], eax

    call    sys_clock_ns
    mov     [rsp + 8], rax

    xor     ebx, ebx
.sr16_lp:
    test    r13d, r13d
    js      .sr16_fwd
    ; Swap all active ranks on every single step!
    xor     ebp, ebp
.sr16_sw_r:
    cmp     ebp, [rel g_n_ranks]
    jge     .sr16_fwd
    mov     edi, ebp
    mov     esi, r13d
    call    ssw_get_kernel
    mov     rdx, [rax + SSWK_HOST_PTR]
    mov     ecx, [rax + SSWK_N_SLOTS]
    mov     edi, ebp
    mov     esi, r13d
    call    ssw_upload_and_swap
    test    rax, rax
    js      .sr16_err
    inc     ebp
    jmp     .sr16_sw_r
.sr16_fwd:
    lea     rdi, [rsp + 0]
    mov     esi, 1
    lea     edx, [ebx + 16]
    call    q38_forward_batch
    test    eax, eax
    js      .sr16_err
    mov     [r12 + rbx*4], eax
    mov     [rsp + 0], eax
    inc     ebx
    cmp     ebx, 16
    jl      .sr16_lp

    call    sys_clock_ns
    sub     rax, [rsp + 8]
    add     rsp, 24
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.sr16_err:
    mov     rax, -1
    add     rsp, 24
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal: ssw_check_match_16() -> eax = 0 exact match, -1 mismatch
; ----------------------------------------------------------------------------
ssw_check_match_16:
    lea     rdi, [rel g_ssw_rep_toks]
    mov     esi, 64
    lea     rdx, [rel g_ssw_sha_rep]
    call    vis_sha256
    lea     r8, [rel g_ssw_ref_toks]
    lea     r9, [rel g_ssw_rep_toks]
    xor     ecx, ecx
.scm_t:
    mov     eax, [r8 + rcx*4]
    cmp     eax, [r9 + rcx*4]
    jne     .scm_bad
    inc     ecx
    cmp     ecx, 16
    jl      .scm_t
    lea     r8, [rel g_ssw_sha_ref]
    lea     r9, [rel g_ssw_sha_rep]
    xor     ecx, ecx
.scm_s:
    mov     rax, [r8 + rcx*8]
    cmp     rax, [r9 + rcx*8]
    jne     .scm_bad
    inc     ecx
    cmp     ecx, 4
    jl      .scm_s
    xor     eax, eax
    ret
.scm_bad:
    mov     eax, -1
    ret

; ----------------------------------------------------------------------------
; q38_run_bench_spec_swap() -> eax = 0 PASS, -1 FAIL
; ----------------------------------------------------------------------------
q38_run_bench_spec_swap:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40

    lea     rdi, [rel msg_ssb_hdr]
    call    sys_write_str
    mov     edi, [rel g_n_ranks]
    call    sys_print_u64
    lea     rdi, [rel msg_ssb_hdr2]
    call    sys_write_str

    ; Find first decode GEMV kernel (0..9) with active indexed QMDs on rank 0
    mov     r12d, -1
    xor     ebx, ebx
.srb_find:
    xor     edi, edi
    mov     esi, ebx
    call    ssw_get_kernel
    test    rax, rax
    jz      .srb_fnxt
    cmp     dword [rax + SSWK_N_QMDS], 0
    je      .srb_fnxt
    mov     r12d, ebx
    mov     r13, rax                            ; SswKernel* on rank 0
    jmp     .srb_found
.srb_fnxt:
    inc     ebx
    cmp     ebx, 10
    jl      .srb_find
    jmp     .srb_fail
.srb_found:
    ; Print selected kernel metadata
    lea     rdi, [rel msg_ssb_tgt]
    call    sys_write_str
    mov     eax, r12d
    imul    eax, SSW_META_STRIDE
    lea     rcx, [rel ssw_kmeta_table]
    mov     rdi, [rcx + rax + 16]
    call    sys_write_str
    lea     rdi, [rel msg_ssb_tgt2]
    call    sys_write_str
    mov     edi, [r13 + SSWK_N_SLOTS]
    call    sys_print_u64
    lea     rdi, [rel msg_ssb_tgt3]
    call    sys_write_str
    mov     edi, [r13 + SSWK_N_QMDS]
    call    sys_print_u64
    lea     rdi, [rel msg_ssb_tgt4]
    call    sys_write_str
    mov     edi, [r13 + SSWK_LOOP_START]
    call    sys_print_u64
    lea     rdi, [rel msg_ssb_dots]
    call    sys_write_str
    mov     edi, [r13 + SSWK_LOOP_END]
    call    sys_print_u64
    lea     rdi, [rel msg_ssb_rp]
    call    sys_write_str

    ; Golden reference 16-token run (plus warmup)
    lea     rdi, [rel g_ssw_ref_toks]
    mov     esi, -1
    call    ssw_run_16_decode
    test    rax, rax
    js      .srb_fail
    lea     rdi, [rel g_ssw_ref_toks]
    mov     esi, -1
    call    ssw_run_16_decode
    test    rax, rax
    js      .srb_fail
    mov     r14, rax                            ; golden_ns
    lea     rdi, [rel g_ssw_ref_toks]
    mov     esi, 64
    lea     rdx, [rel g_ssw_sha_ref]
    call    vis_sha256

    lea     rdi, [rel msg_ssb_gold]
    call    sys_write_str
    mov     rax, r14
    xor     edx, edx
    mov     rcx, 1000
    div     rcx
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [rel msg_ssb_us]
    call    sys_write_str

    ; --- Test 1: 16x live ping-pong Bank A <-> B between EVERY single token ---
    lea     rdi, [rel g_ssw_rep_toks]
    mov     esi, r12d
    call    ssw_run_16_decode
    test    rax, rax
    js      .srb_fail
    mov     r15, rax
    call    ssw_check_match_16
    test    eax, eax
    jnz     .srb_fail

    lea     rdi, [rel msg_ssb_pp]
    call    sys_write_str
    mov     rax, r15
    xor     edx, edx
    mov     rcx, 1000
    div     rcx
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [rel msg_ssb_us]
    call    sys_write_str
    lea     rdi, [rel msg_ssb_lat]
    call    sys_write_str
    mov     rdi, [rel g_ssw_last_upload_ns]
    call    sys_print_u64
    lea     rdi, [rel msg_ssb_inv]
    call    sys_write_str
    mov     rdi, [rel g_ssw_last_inv_ns]
    call    sys_print_u64
    lea     rdi, [rel msg_ssb_flp]
    call    sys_write_str
    mov     rdi, [rel g_ssw_last_flip_ns]
    call    sys_print_u64
    lea     rdi, [rel msg_ssb_pq]
    call    sys_write_str
    mov     rax, [rel g_ssw_last_flip_ns]
    xor     edx, edx
    mov     ecx, [r13 + SSWK_N_QMDS]
    div     rcx
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [rel msg_ssb_pq2]
    call    sys_write_str
    lea     rdi, [rel msg_ssb_sha]
    call    sys_write_str
    mov     rdi, [rel g_ssw_sha_ref]
    call    sys_print_hex64
    lea     rdi, [rel msg_ssb_sha2]
    call    sys_write_str
    mov     rdi, [rel g_ssw_sha_rep]
    call    sys_print_hex64
    lea     rdi, [rel msg_ssb_ex]
    call    sys_write_str

    ; --- Test 2: Legally mutated stall=11 conservative binary vs tight hot-swap ---
    ; Inflate stalls on ALL active decode GEMV kernels (0..9) that have QMDs, so latency delta is unmistakable!
    mov     dword [rsp + 16], 0                 ; total inflated slots on rank 0
    xor     ebx, ebx
.srb_mut_lp:
    xor     edi, edi
    mov     esi, ebx
    call    ssw_get_kernel
    mov     rbp, rax
    cmp     dword [rbp + SSWK_N_QMDS], 0
    je      .srb_mut_nxt
    ; Copy immutable Golden .rodata -> g_ssw_scratch
    lea     rdi, [rel g_ssw_scratch]
    mov     rsi, [rbp + SSWK_HOST_PTR]
    mov     ecx, [rbp + SSWK_N_BYTES]
    shr     ecx, 3
    rep     movsq
    ; Inflate stalls legally inside inner hot loop
    lea     rdi, [rel g_ssw_scratch]
    mov     esi, [rbp + SSWK_LOOP_START]
    mov     edx, [rbp + SSWK_LOOP_END]
    mov     ecx, [rbp + SSWK_N_SLOTS]
    call    ssw_inflate_stalls_legal
    add     [rsp + 16], eax
    ; Upload & swap mutated kernel onto every active rank
    xor     r14d, r14d
.srb_mut_r:
    cmp     r14d, [rel g_n_ranks]
    jge     .srb_mut_nxt
    mov     edi, r14d
    mov     esi, ebx
    lea     rdx, [rel g_ssw_scratch]
    mov     ecx, [rbp + SSWK_N_SLOTS]
    call    ssw_upload_and_swap
    test    rax, rax
    js      .srb_fail
    inc     r14d
    jmp     .srb_mut_r
.srb_mut_nxt:
    inc     ebx
    cmp     ebx, 10
    jl      .srb_mut_lp

    ; Run 16 decode tokens on conservative stall=11 binaries
    lea     rdi, [rel g_ssw_rep_toks]
    mov     esi, -1
    call    ssw_run_16_decode
    test    rax, rax
    js      .srb_fail
    mov     [rsp + 0], rax                      ; cons_ns
    call    ssw_check_match_16
    test    eax, eax
    jnz     .srb_fail

    ; Hot-swap back to tight bytecode into the OTHER ping-pong bank (NOT G_PROG_VA yet!)
    xor     ebx, ebx
.srb_tgh_lp:
    xor     edi, edi
    mov     esi, ebx
    call    ssw_get_kernel
    mov     rbp, rax
    cmp     dword [rbp + SSWK_N_QMDS], 0
    je      .srb_tgh_nxt
    xor     r14d, r14d
.srb_tgh_r:
    cmp     r14d, [rel g_n_ranks]
    jge     .srb_tgh_nxt
    mov     edi, r14d
    mov     esi, ebx
    mov     rdx, [rbp + SSWK_HOST_PTR]
    mov     ecx, [rbp + SSWK_N_SLOTS]
    call    ssw_upload_and_swap
    test    rax, rax
    js      .srb_fail
    inc     r14d
    jmp     .srb_tgh_r
.srb_tgh_nxt:
    inc     ebx
    cmp     ebx, 10
    jl      .srb_tgh_lp

    lea     rdi, [rel g_ssw_rep_toks]
    mov     esi, -1
    call    ssw_run_16_decode
    test    rax, rax
    js      .srb_fail
    mov     [rsp + 8], rax                      ; tight_ns
    call    ssw_check_match_16
    test    eax, eax
    jnz     .srb_fail

    lea     rdi, [rel msg_ssb_mut]
    call    sys_write_str
    mov     rax, [rsp + 0]
    xor     edx, edx
    mov     rcx, 1000
    div     rcx
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [rel msg_ssb_mut2]
    call    sys_write_str
    mov     edi, [rsp + 16]
    call    sys_print_u64
    lea     rdi, [rel msg_ssb_mut3]
    call    sys_write_str
    mov     rax, [rsp + 8]
    xor     edx, edx
    mov     rcx, 1000
    div     rcx
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [rel msg_ssb_us]
    call    sys_write_str
    lea     rdi, [rel msg_ssb_sha]
    call    sys_write_str
    mov     rdi, [rel g_ssw_sha_ref]
    call    sys_print_hex64
    lea     rdi, [rel msg_ssb_sha2]
    call    sys_write_str
    mov     rdi, [rel g_ssw_sha_rep]
    call    sys_print_hex64
    lea     rdi, [rel msg_ssb_ex]
    call    sys_write_str

    ; --- Test 3: Zero-DMA revert to immutable G_PROG_VA on all active ranks ---
    xor     r14d, r14d
.srb_rev_r:
    cmp     r14d, [rel g_n_ranks]
    jge     .srb_rev_run
    mov     edi, r14d
    call    ssw_revert_all_golden
    test    rax, rax
    js      .srb_fail
    inc     r14d
    jmp     .srb_rev_r
.srb_rev_run:
    lea     rdi, [rel g_ssw_rep_toks]
    mov     esi, -1
    call    ssw_run_16_decode
    test    rax, rax
    js      .srb_fail
    mov     r15, rax
    call    ssw_check_match_16
    test    eax, eax
    jnz     .srb_fail

    lea     rdi, [rel msg_ssb_rev]
    call    sys_write_str
    mov     rax, r15
    xor     edx, edx
    mov     rcx, 1000
    div     rcx
    mov     rdi, rax
    call    sys_print_u64
    lea     rdi, [rel msg_ssb_us]
    call    sys_write_str

    lea     rdi, [rel msg_ssb_pass]
    call    sys_write_str
    mov     rdi, [rel g_ssw_swap_count]
    call    sys_print_u64
    lea     rdi, [rel msg_ssb_rp]
    call    sys_write_str

    xor     eax, eax
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.srb_fail:
    lea     rdi, [rel msg_ssb_fail]
    call    sys_write_str
    mov     eax, -1
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%endif ; SPEC_SASS_SWAP_INC
