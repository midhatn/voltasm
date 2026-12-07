; SPDX-License-Identifier: MIT
; ============================================================================
; dlsa_runtime.inc - Host Runtime Wiring for --attn-dlsa (D-LSA Sparse Attn)
;
; Included by engine/qwen38/qwen38_engine.asm (B=1..8 single-stream decode &
; DFlash2 speculative verify, Q8_0_64 KV cache).
; Zero overhead & +0 B VRAM when g_dlsa_enabled == 0.
; Exact dense bypass (0-ULP parity, 0 extra QMDs executed) whenever
; n_far <= 256 (all kv_len <= 5,120) or start_pos < max(g_dlsa_min_seq, 5120).
; ============================================================================

%define DLSA_OFF_HBIAS          0           ; F32 [16, 2, 6]          = 768 B (48 B/layer)
%define DLSA_OFF_LOGTAU         768         ; F32 [16, 2]             = 128 B (8 B/layer)
%define DLSA_OFF_WSAL           896         ; F32 [16, 2, 192]        = 24,576 B (1,536 B/layer)
%define DLSA_OFF_WK             25472       ; F16 [16, 2, 192, 64]    = 786,432 B (49,152 B/layer)
%define DLSA_OFF_WQ             811904      ; F16 [16, 2, 6, 64, 192] = 4,718,592 B (load-time transposed)
%define DLSA_RANK_BYTES_RT      5530496     ; exact half of 11,060,992 B payload
%define DLSA_STAGE_STRIDE       0x546400    ; align256(5,530,496) = 5,530,624 B (2x = 10.55 MiB < 16 MiB)

%define DLSA_LAY_MAX_CHUNKS     0
%define DLSA_LAY_STRIDE_C_MAX   8
%define DLSA_LAY_CKEY_LBYTES    16
%define DLSA_LAY_CSC_LBYTES     24
%define DLSA_LAY_OFF_CKEY       32
%define DLSA_LAY_OFF_CSC        40
%define DLSA_LAY_OFF_SCORES     48
%define DLSA_LAY_OFF_TOPIDX     56
%define DLSA_LAY_OFF_NFAR       64
%define DLSA_LAY_TOTAL_BYTES    72

%define DLSA_BLOCK_SIZE         16
%define DLSA_LOCAL_WINDOW       1024
%define DLSA_FAR_TOPK           256
%define DLSA_HARD_MIN_SEQ       5120        ; 1024 + 256 * 16 (hard floor)
%define DLSA_DEFAULT_MIN_SEQ    20480       ; v1.1 default crossover threshold (20K)
%define DLSA_D_IDX              64

global g_dlsa_enabled, g_dlsa_router_path, g_dlsa_min_seq
global g_dlsa_key_int8, g_dlsa_sal_scale_bits, g_dlsa_hash
global g_dlsa_valid_chunks, g_dlsa_last_end_pos
global q38_dlsa_invalidate, q38_dlsa_note_rollback

section .bss
alignb 8
g_dlsa_router_path:     resq 1              ; 0 -> auto <model_dir>/dlsa_router.safetensors
g_dlsa_hash:            resq 1              ; non-zero FNV-1a when ON, 0 when OFF
g_dlsa_va:              resq 2              ; single contiguous VRAM slab per GPU (0 when OFF)
g_dlsa_lay:             resq 10             ; dlsa_compute_vram_layout output (80 B)
g_dlsa_rb_first:        resq 2              ; bulk chunk-update first QMD ptr per rank
g_dlsa_rb_last:         resq 2              ; bulk chunk-update last QMD ptr per rank
g_dlsa_b8_kv_qmd:       resq 32             ; [rank*16 + fa] Q_kv ptr (B8 graph)
g_dlsa_b8_dn_qmd:       resq 32             ; [rank*16 + fa] Q_dense ptr (B8 graph)
g_dlsa_b8_sc_qmd:       resq 32             ; [rank*16 + fa] Q_score ptr (B8 graph)
g_dlsa_spec_kv_qmd:     resq 32             ; [rank*16 + fa] Q_kv ptr (DFlash2 verify graph)
g_dlsa_spec_dn_qmd:     resq 32             ; [rank*16 + fa] Q_dense ptr (DFlash2 verify graph)
g_dlsa_spec_sc_qmd:     resq 32             ; [rank*16 + fa] Q_score ptr (DFlash2 verify graph)
g_dlsa_enabled:         resd 1              ; 0=off (default), 1=on
g_dlsa_min_seq:         resd 1              ; default 20480 (hard floor 5120)
g_dlsa_key_int8:        resd 1              ; 0=fp16 (default), 1=int8 SoA
g_dlsa_sal_scale_bits:  resd 1              ; 0 -> 1.0f in kernel, else IEEE-754 f32 bits
g_dlsa_valid_chunks:    resd 1              ; computed far chunks watermark [0..valid)
g_dlsa_last_end_pos:    resd 1              ; end pos (start_pos + B) of last commit/step
g_dlsa_b8_mode:         resd 1              ; cached B8 graph mode (-1=init, 0=dense, 1=sparse)
g_dlsa_b8_nblk:         resd 1              ; cached B8 Q_score grid_y
g_dlsa_spec_mode:       resd 1              ; cached SPEC graph mode (-1=init, 0=dense, 1=sparse)
g_dlsa_spec_nblk:       resd 1              ; cached SPEC Q_score grid_y

section .rodata
s_dlsa_sfx:             db "/dlsa_router.safetensors", 0
m_dlsa_ok1:             db "[D-LSA] router loaded: ", 0
m_dlsa_ok_f16:          db " (fmt=fp16, d_idx=64, local=1024, topk=256, min_seq=", 0
m_dlsa_ok_i8:           db " (fmt=int8, d_idx=64, local=1024, topk=256, min_seq=", 0
m_dlsa_ok_vram:         db ", vram=", 0
m_dlsa_ok_end:          db " KiB/GPU)", 10, 0
m_dlsa_err_kv:          db "[ERR] --attn-dlsa requires Q8_0_64 KV (--kv-q8); incompatible with --kv-fp16 / --kv-fp4-nope / --kv-fp16q", 10, 0
m_dlsa_err_nodir:       db "[ERR] --attn-dlsa requires an explicit path (--attn-dlsa <dlsa_router.safetensors>) when model is not a directory", 10, 0
m_dlsa_err_path:        db "[ERR] model directory path too long for dlsa_router.safetensors auto-detect", 10, 0
m_dlsa_err_file1:       db "[ERR] missing or invalid dlsa_router safetensors: ", 0
m_dlsa_err_file2:       db " (expected 5 finite tensors head_bias[16,4,6] F32, log_tau[16,4] F32, w_sal[16,4,192] F32, W_k[16,4,192,64] F16, W_q[16,4,6,192,64] F16; 11060992 B payload)", 10, 0
m_dlsa_err_dma:         db "[ERR] failed to allocate/DMA --attn-dlsa VRAM slab (or GPU poisoned)", 10, 0
m_dlsa_err_qmd:         db "[ERR] QMD arena overflow while building --attn-dlsa chunk-update graph", 10, 0
m_dlsa_err_oob:         db "[ERR] --attn-dlsa chunk-key sync out of bounds for --max-seq", 10, 0

section .text

; ----------------------------------------------------------------------------
; q38_dlsa_invalidate() - Reset chunk-key watermark (prompt reset / URC restore)
; Preserves all GPRs except none needed (saves nothing, touches only .bss).
; ----------------------------------------------------------------------------
q38_dlsa_invalidate:
    mov     dword [rel g_dlsa_valid_chunks], 0
    mov     dword [rel g_dlsa_last_end_pos], 0
    ret

; ----------------------------------------------------------------------------
; q38_dlsa_note_rollback(edi = new_committed_pos)
;   Records authoritative committed KV position (e.g. post speculative verify
;   reject/accept). Clamps g_dlsa_valid_chunks <= new_pos >> 4 without touching
;   any far chunk >= 1024 tokens behind during normal B<=8 reject!
; ----------------------------------------------------------------------------
q38_dlsa_note_rollback:
    mov     [rel g_dlsa_last_end_pos], edi
    mov     eax, edi
    shr     eax, 4
    cmp     [rel g_dlsa_valid_chunks], eax
    jbe     .dnr_done
    mov     [rel g_dlsa_valid_chunks], eax
.dnr_done:
    ret

; ----------------------------------------------------------------------------
; q38_dlsa_init() -> rax (0 = OK / disabled, -1 = fail-closed error)
;   Allocates +0 B VRAM when g_dlsa_enabled == 0.
; ----------------------------------------------------------------------------
q38_dlsa_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    ; [rsp+0..143]=stat_buf[144], [rsp+144..655]=path_buf[512]
    sub     rsp, 664

    mov     qword [rel g_dlsa_va], 0
    mov     qword [rel g_dlsa_va + 8], 0
    mov     qword [rel g_dlsa_hash], 0
    mov     qword [rel g_dlsa_rb_first], 0
    mov     qword [rel g_dlsa_rb_first + 8], 0
    mov     qword [rel g_dlsa_rb_last], 0
    mov     qword [rel g_dlsa_rb_last + 8], 0
    mov     dword [rel g_dlsa_valid_chunks], 0
    mov     dword [rel g_dlsa_last_end_pos], 0
    mov     dword [rel g_dlsa_b8_mode], -1
    mov     dword [rel g_dlsa_b8_nblk], 0
    mov     dword [rel g_dlsa_spec_mode], -1
    mov     dword [rel g_dlsa_spec_nblk], 0

    cmp     dword [rel g_dlsa_enabled], 0
    je      .di_ok

    ; Enforce hard floor min_seq >= 5120
    cmp     dword [rel g_dlsa_min_seq], DLSA_HARD_MIN_SEQ
    jae     .di_min_ok
    mov     dword [rel g_dlsa_min_seq], DLSA_HARD_MIN_SEQ
.di_min_ok:

    ; Fail-closed KV mode guard (Q8_0_64 HMMA only in v1)
    cmp     dword [rel g_kv_q8], 0
    je      .di_err_kv
    cmp     dword [rel g_kv_fp4_nope], 0
    jne     .di_err_kv
    cmp     dword [rel g_kv_fp16q], 0
    jne     .di_err_kv

    ; Resolve explicit path OR <g_vfp6_dir>/dlsa_router.safetensors
    mov     r12, [rel g_dlsa_router_path]
    test    r12, r12
    jnz     .di_load

    mov     rsi, [rel g_vfp6_dir]
    test    rsi, rsi
    jz      .di_err_nodir
    mov     eax, 4                              ; SYS_stat
    mov     rdi, rsi
    mov     rsi, rsp
    syscall
    test    rax, rax
    js      .di_err_nodir
    mov     eax, [rsp + 24]
    and     eax, 0xF000
    cmp     eax, 0x4000                         ; S_IFDIR
    jne     .di_err_nodir

    mov     rsi, [rel g_vfp6_dir]
    lea     rdi, [rsp + 144]
    xor     ecx, ecx
.di_cpd:
    mov     al, [rsi + rcx]
    test    al, al
    jz      .di_cpd_dn
    cmp     ecx, (512 - 26)
    jae     .di_err_path
    mov     [rdi + rcx], al
    inc     ecx
    jmp     .di_cpd
.di_cpd_dn:
    test    ecx, ecx
    jz      .di_err_nodir
    cmp     byte [rdi + rcx - 1], '/'
    jne     .di_add_sfx
    dec     ecx
.di_add_sfx:
    lea     rsi, [rel s_dlsa_sfx]
    xor     edx, edx
.di_cps:
    mov     al, [rsi + rdx]
    mov     [rdi + rcx], al
    inc     ecx
    inc     edx
    test    al, al
    jnz     .di_cps
    lea     r12, [rsp + 144]

.di_load:
    ; Parse, validate finiteness & metadata, and TP=2 slice directly into g_zero_stage
    ; (2 x 0x546400 = 11,061,248 B < 16 MiB g_zero_stage, zero extra host RAM!)
    mov     rdi, r12
    mov     rsi, [rel g_zero_stage]
    lea     rdx, [rsi + DLSA_STAGE_STRIDE]
    lea     rcx, [rel g_dlsa_hash]
    call    st_parse_dlsa_router_file
    test    rax, rax
    js      .di_err_file

    ; Compute single-slab per-GPU VRAM layout
    mov     edi, [rel g_max_seq]
    mov     esi, [rel g_dlsa_key_int8]
    lea     rdx, [rel g_dlsa_lay]
    call    dlsa_compute_vram_layout
    test    rax, rax
    jz      .di_err_dma
    mov     rbp, rax                            ; total_bytes per GPU

    sfence
    xor     ebx, ebx                            ; rank = 0, 1
.di_rk:
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .di_err_dma
    mov     edi, ebx
    call    gpu_set_active
    mov     rdi, rbp
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .di_err_dma
    mov     r13, rax
    lea     rcx, [rel g_dlsa_va]
    mov     [rcx + rbx*8], r13

    mov     rdi, r13
    mov     rsi, [rel g_zero_stage]
    test    ebx, ebx
    jz      .di_dma_go
    add     rsi, DLSA_STAGE_STRIDE
.di_dma_go:
    mov     edx, DLSA_RANK_BYTES_RT
    call    gpu_dma_copy
    test    rax, rax
    js      .di_err_dma
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .di_err_dma
    inc     ebx
    cmp     ebx, 2
    jl      .di_rk

    ; Scrub 2 * DLSA_STAGE_STRIDE back to zero so g_zero_stage invariant holds
    cld
    mov     rdi, [rel g_zero_stage]
    xor     eax, eax
    mov     rcx, (2 * DLSA_STAGE_STRIDE) / 8
    rep     stosq
    sfence

    ; Log concise startup summary
    lea     rdi, [rel m_dlsa_ok1]
    call    sys_write_str
    mov     rdi, r12
    call    sys_write_str
    lea     rdi, [rel m_dlsa_ok_f16]
    cmp     dword [rel g_dlsa_key_int8], 0
    je      .di_pfmt
    lea     rdi, [rel m_dlsa_ok_i8]
.di_pfmt:
    call    sys_write_str
    mov     edi, [rel g_dlsa_min_seq]
    call    sys_print_u64
    lea     rdi, [rel m_dlsa_ok_vram]
    call    sys_write_str
    mov     rdi, rbp
    shr     rdi, 10                             ; KiB/GPU
    call    sys_print_u64
    lea     rdi, [rel m_dlsa_ok_end]
    call    sys_write_str
.di_ok:
    xor     eax, eax
    jmp     .di_ret

.di_err_kv:
    lea     rdi, [rel m_dlsa_err_kv]
    call    sys_write_str
    jmp     .di_fail
.di_err_nodir:
    lea     rdi, [rel m_dlsa_err_nodir]
    call    sys_write_str
    jmp     .di_fail
.di_err_path:
    lea     rdi, [rel m_dlsa_err_path]
    call    sys_write_str
    jmp     .di_fail
.di_err_file:
    mov     qword [rel g_dlsa_hash], 0
    lea     rdi, [rel m_dlsa_err_file1]
    call    sys_write_str
    mov     rdi, r12
    call    sys_write_str
    lea     rdi, [rel m_dlsa_err_file2]
    call    sys_write_str
    jmp     .di_fail
.di_err_dma:
    mov     qword [rel g_dlsa_va], 0
    mov     qword [rel g_dlsa_va + 8], 0
    mov     qword [rel g_dlsa_hash], 0
    cld
    mov     rdi, [rel g_zero_stage]
    xor     eax, eax
    mov     rcx, (2 * DLSA_STAGE_STRIDE) / 8
    rep     stosq
    sfence
    lea     rdi, [rel m_dlsa_err_dma]
    call    sys_write_str
.di_fail:
    mov     rax, -1
.di_ret:
    add     rsp, 664
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; q38_dlsa_emit_b8_attn()
;   Called from .b8_attn_kvq8 when g_dlsa_enabled != 0.
;   Inputs: r12 = dev_ptr, r13 = rank (0/1), rbp = att_layer_idx (0..15).
;   Emits Q_dense, Q_score, Q_topk, Q_sparse right after Q_kv and records
;   {Q_kv, Q_dense, Q_score} for O(16) DEP0 pointer switching.
;   Preserves r12, r13, r14, r15, rbp, rbx.
; ----------------------------------------------------------------------------
q38_dlsa_emit_b8_attn:
    push    rbx
    push    r14
    push    r15

    ; Compute table slot idx = rank*16 + fa -> r14
    mov     r14, r13
    shl     r14, 4
    add     r14, rbp

    ; Capture Q_kv (current tail QMD before emitting Q_dense)
    mov     rax, [r12 + G_B8_LAST_QMD]
    cmp     dword [rel g_building_b8], 2
    jne     .deb_got_kv
    mov     rax, [r12 + G_SPEC_LAST_QMD]
.deb_got_kv:
    mov     r15, rax                            ; Q_kv
    lea     rcx, [rel g_dlsa_b8_kv_qmd]
    cmp     dword [rel g_building_b8], 2
    jne     .deb_sv_kv
    lea     rcx, [rel g_dlsa_spec_kv_qmd]
.deb_sv_kv:
    mov     [rcx + r14*8], r15

    ; 1. Emit Q_dense (dense k_fa_verify_hmma_q8_0_64_sm70 or k_fa_verify_hmma_k8v4_sm70, sk=40)
    cmp     dword [rel g_kv_k8v4], 0
    jne     .deb_dn_k8v4
    EMIT_Q  k_fa_verify_hmma_q8_0_64_sm70, 2, 40, 384, 96, 0xFB00
    jmp     .deb_dn_done
.deb_dn_k8v4:
    EMIT_Q  k_fa_verify_hmma_k8v4_sm70, 2, 40, 384, 96, 0xFB00
.deb_dn_done:
    lea     rcx, [rel g_dlsa_b8_dn_qmd]
    cmp     dword [rel g_building_b8], 2
    jne     .deb_sv_dn
    lea     rcx, [rel g_dlsa_spec_dn_qmd]
.deb_sv_dn:
    mov     [rcx + r14*8], rax
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x168], r8
    mov     esi, 0x170
    call    fill_kv_q8_ptrs
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x190], r8
    mov     dword [rdx + 0x198], 40
    mov     dword [rdx + 0x19c], 0
    mov     dword [rdx + 0x1a0], 0

    ; Load per-rank D-LSA slab base into rbx
    lea     rcx, [rel g_dlsa_va]
    mov     rbx, [rcx + r13*8]

    ; 2. Emit Q_score (k_dlsa_chunk_score_sm70, grid=(2, n_blk, 1), block=128, 64r, 0x3500)
    EMIT_Q  k_dlsa_chunk_score_sm70, 2, 1, 128, 64, 0x3500
    lea     rcx, [rel g_dlsa_b8_sc_qmd]
    cmp     dword [rel g_building_b8], 2
    jne     .deb_sv_sc
    lea     rcx, [rel g_dlsa_spec_sc_qmd]
.deb_sv_sc:
    mov     [rcx + r14*8], rax
    mov     r8, rbx
    add     r8, [rel g_dlsa_lay + DLSA_LAY_OFF_SCORES]
    mov     [rdx + 0x160], r8                   ; scores_out_va
    mov     r8, [r12 + G_ACT_VA]
    add     r8, ACT_BUFB_OFF
    mov     [rdx + 0x168], r8                   ; q_f32_va ([B,12,256] post-Q-norm+RoPE64; NoPE=[64..255])
    imul    r8, rbp, 294912
    add     r8, DLSA_OFF_WQ
    add     r8, rbx
    mov     [rdx + 0x170], r8                   ; router_wq_va (W_q[fa] [2,6,64,192] F16 transposed)
    mov     r8, rbp
    imul    r8, [rel g_dlsa_lay + DLSA_LAY_CKEY_LBYTES]
    add     r8, [rel g_dlsa_lay + DLSA_LAY_OFF_CKEY]
    add     r8, rbx
    mov     [rdx + 0x178], r8                   ; ckey_va
    xor     r8d, r8d
    cmp     dword [rel g_dlsa_key_int8], 0
    je      .deb_sc_nocsc
    mov     r8, rbp
    imul    r8, [rel g_dlsa_lay + DLSA_LAY_CSC_LBYTES]
    add     r8, [rel g_dlsa_lay + DLSA_LAY_OFF_CSC]
    add     r8, rbx
.deb_sc_nocsc:
    mov     [rdx + 0x180], r8                   ; ckey_sc_va (0 if fp16)
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x188], r8                   ; state_va
    mov     dword [rdx + 0x190], DLSA_D_IDX     ; d_score = 64
    ; flags: bit0=!int8, bits[4:3]=2 (qkv_proj), bit6=0 (transposed [64,192] fast LDG.E.128), bit7=1 (logsumexp)
    mov     r8d, 0x91                           ; fp16 | mode2 | [64,192] | gqa_lse
    cmp     dword [rel g_dlsa_key_int8], 0
    je      .deb_sc_fl
    mov     r8d, 0x90                           ; int8 | mode2 | [64,192] | gqa_lse
.deb_sc_fl:
    mov     [rdx + 0x194], r8d                  ; flags
    mov     dword [rdx + 0x198], 0              ; min_seq (host switches DEP0!)
    mov     dword [rdx + 0x19c], 0              ; stride_c (0 -> ceil4(n_far))
    mov     dword [rdx + 0x1a0], 0              ; start_pos_imm
    mov     dword [rdx + 0x1a4], 0              ; B_imm
    mov     dword [rdx + 0x1a8], DLSA_LOCAL_WINDOW
    mov     dword [rdx + 0x1ac], 0              ; score_scale_f32 (0 -> 1.0f)
    imul    r8, rbp, 48
    add     r8, rbx                             ; DLSA_OFF_HBIAS == 0
    mov     [rdx + 0x1b0], r8                   ; router_bias_va (head_bias[fa] [2,6] F32)
    lea     r8, [rbp*8 + DLSA_OFF_LOGTAU]
    add     r8, rbx
    mov     [rdx + 0x1b8], r8                   ; log_tau_va (log_tau[fa] [2] F32)

    ; 3. Emit Q_topk (k_dlsa_radix_topk_256_sm70, grid=(2, 1, 1), block=512, 48r, 0x0A00)
    EMIT_Q  k_dlsa_radix_topk_256_sm70, 2, 1, 512, 48, 0x0A00
    mov     r8, rbx
    add     r8, [rel g_dlsa_lay + DLSA_LAY_OFF_TOPIDX]
    mov     [rdx + 0x160], r8                   ; out_topidx_va
    mov     r8, rbx
    add     r8, [rel g_dlsa_lay + DLSA_LAY_OFF_NFAR]
    mov     [rdx + 0x168], r8                   ; out_nfar_va
    mov     r8, rbx
    add     r8, [rel g_dlsa_lay + DLSA_LAY_OFF_SCORES]
    mov     [rdx + 0x170], r8                   ; scores_va
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8                   ; state_va
    mov     dword [rdx + 0x180], 0              ; n_far_imm
    mov     dword [rdx + 0x184], 0              ; stride_c (0 -> ceil4(n_far))
    mov     dword [rdx + 0x188], DLSA_FAR_TOPK  ; k_top = 256
    mov     dword [rdx + 0x18c], 0              ; n_sink = 0
    mov     dword [rdx + 0x190], 0              ; start_pos_imm
    mov     dword [rdx + 0x194], 0              ; B_imm
    mov     dword [rdx + 0x198], DLSA_LOCAL_WINDOW
    mov     dword [rdx + 0x19c], 0              ; min_seq
    mov     dword [rdx + 0x1a0], 0              ; flags (shared route)

    ; 4. Emit Q_sparse (k_dlsa_sparse_attn_q8_sm70 or k_dlsa_sparse_attn_k8v4_sm70, sk=40)
    cmp     dword [rel g_kv_k8v4], 0
    jne     .deb_sp_k8v4
    EMIT_Q  k_dlsa_sparse_attn_q8_sm70, 2, 40, 384, 96, 0xFB00
    jmp     .deb_sp_done
.deb_sp_k8v4:
    EMIT_Q  k_dlsa_sparse_attn_k8v4_sm70, 2, 40, 384, 96, 0xFB00
.deb_sp_done:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8                   ; sk_buf_va (drop-in for red kernel)
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x168], r8                   ; q_f32_va
    mov     esi, 0x170
    call    fill_kv_q8_ptrs                     ; 0x170..0x188: k_q8, k_sc, v_q8, v_sc
    mov     r8, rbx
    add     r8, [rel g_dlsa_lay + DLSA_LAY_OFF_TOPIDX]
    mov     [rdx + 0x190], r8                   ; top_idx_va
    mov     r8, rbx
    add     r8, [rel g_dlsa_lay + DLSA_LAY_OFF_NFAR]
    mov     [rdx + 0x198], r8                   ; n_far_va
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x1a0], r8                   ; state_va
    mov     dword [rdx + 0x1a8], 40             ; split_k = 40
    mov     dword [rdx + 0x1ac], 0              ; flags = 0 (shared B=1..8, causal local)
    mov     qword [rdx + 0x1b0], 0              ; union_mask_va = 0
    mov     dword [rdx + 0x1b8], 0              ; start_pos_imm
    mov     dword [rdx + 0x1bc], 0              ; B_imm
    mov     dword [rdx + 0x1c0], DLSA_LOCAL_WINDOW
    mov     dword [rdx + 0x1c4], 0              ; n_sel_imm
    mov     dword [rdx + 0x1c8], DLSA_FAR_TOPK  ; top_stride = 256

    pop     r15
    pop     r14
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; q38_dlsa_link_dense_to_red(rax = Q_red, r13 = rank, rbp = att_layer_idx)
;   Redirects Q_dense.DEP0 -> Q_red so dense bypass skips Q_score/Q_topk/Q_sparse.
;   Preserves rax, rdx, r12, r13, rbp!
; ----------------------------------------------------------------------------
q38_dlsa_link_dense_to_red:
    mov     r8, r13
    shl     r8, 4
    add     r8, rbp
    lea     r9, [rel g_dlsa_b8_dn_qmd]
    cmp     dword [rel g_building_b8], 2
    jne     .dldr_go
    lea     r9, [rel g_dlsa_spec_dn_qmd]
.dldr_go:
    mov     r9, [r9 + r8*8]
    mov     r8, rax
    shr     r8, 8
    mov     [r9 + QMD_DEP0_PTR_OFF], r8d
    ret

; ----------------------------------------------------------------------------
; q38_dlsa_build_rebuild_graph() -> rax (0 = OK / disabled, -1 = QMD overflow)
;   Builds a 16-QMD chained k_dlsa_chunk_update_sm70 graph per rank in G_QMD_VA
;   with static 8-dword pushbuffer at G_CTRL_VA + CTRL_PB_DLSA_REBUILD_OFF.
; ----------------------------------------------------------------------------
q38_dlsa_build_rebuild_graph:
    cmp     dword [rel g_dlsa_enabled], 0
    jne     .dbr_start
    xor     eax, eax
    ret
.dbr_start:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                              ; 16B stack alignment before calls

    xor     r13d, r13d                          ; rank = 0, 1
.dbr_rk:
    mov     edi, r13d
    call    gpu_set_active
    mov     rax, r13
    imul    rax, G_STRIDE
    lea     r12, [rel g_dev]
    add     r12, rax

    mov     eax, [r12 + G_NQMD]
    add     eax, 16
    cmp     eax, MAX_QMDS
    ja      .dbr_ovf

    lea     rcx, [rel g_dlsa_va]
    mov     r15, [rcx + r13*8]                  ; slab base
    xor     r14d, r14d                          ; prev_qmd = 0
    xor     ebp, ebp                            ; fa = 0..15
.dbr_fa:
    mov     eax, [r12 + G_NQMD]
    inc     dword [r12 + G_NQMD]
    shl     rax, 10                             ; * QSLOT_STRIDE (0x400)
    add     rax, [r12 + G_QMD_VA]
    mov     rbx, rax                            ; qmd_ptr
    test    ebp, ebp
    jnz     .dbr_chain
    lea     rcx, [rel g_dlsa_rb_first]
    mov     [rcx + r13*8], rbx
    jmp     .dbr_fill
.dbr_chain:
    mov     rax, rbx
    shr     rax, 8
    mov     [r14 + QMD_DEP0_PTR_OFF], eax
    or      dword [r14 + QMD_DEP0_CTRL_OFF], QMD_DW4_DEP_LINK
.dbr_fill:
    lea     rsi, [rel k_dlsa_chunk_update_sm70]
    lea     rax, [rel sass_kernels_start]
    sub     rsi, rax
    add     rsi, [r12 + G_PROG_VA]
    mov     rdi, rbx
    mov     rdx, 4096
    lea     rcx, [rbx + QSLOT_CBUF_OFF]
    mov     r8d, 48                             ; regs
    mov     r9d, 0x3200                         ; 12.50 KiB SMEM (uniform 0x11)
    call    gpu_fill_qmd_base
    mov     eax, [rbx + 17*4]
    and     eax, ~(0x7f << 18)
    or      eax, (0x11 << 18)
    mov     [rbx + 17*4], eax
    mov     eax, [rbx + 20*4]
    and     eax, ~(0x7f << 17)
    or      eax, (0x11 << 17)
    mov     [rbx + 20*4], eax
    mov     dword [rbx + 12*4], 2               ; grid_x = 2 KV heads
    mov     dword [rbx + 13*4], 1               ; grid_y = n_chunks (patched dynamically)
    mov     dword [rbx + 14*4], 1
    mov     dword [rbx + 18*4], ((192 << 16) | QMD_VERSION_V02_02)
    or      dword [rbx + 5*4],  QMD_DW5_INV_CONST
    or      dword [rbx + 33*4], QMD_DW33_CBUF0_INV

    lea     rdx, [rbx + QSLOT_CBUF_OFF]
    mov     r8, rbp
    imul    r8, [rel g_dlsa_lay + DLSA_LAY_CKEY_LBYTES]
    add     r8, [rel g_dlsa_lay + DLSA_LAY_OFF_CKEY]
    add     r8, r15
    mov     [rdx + 0x160], r8                   ; ckey_va
    xor     r8d, r8d
    cmp     dword [rel g_dlsa_key_int8], 0
    je      .dbr_nocsc
    mov     r8, rbp
    imul    r8, [rel g_dlsa_lay + DLSA_LAY_CSC_LBYTES]
    add     r8, [rel g_dlsa_lay + DLSA_LAY_OFF_CSC]
    add     r8, r15
.dbr_nocsc:
    mov     [rdx + 0x168], r8                   ; ckey_sc_va
    ; kv_k_q8_va & kv_k_sc_va (from G_KV_Q8_VA)
    mov     r8, rbp
    imul    r8, [rel g_kv_q8_layer_bytes]
    add     r8, [r12 + G_KV_Q8_VA]
    mov     [rdx + 0x170], r8                   ; kv_k_q8_va
    mov     r9d, [rel g_max_seq]
    shl     r9, 9                               ; max_seq * 512
    add     r8, r9
    mov     [rdx + 0x178], r8                   ; kv_k_sc_va
    imul    r8, rbp, 49152
    add     r8, DLSA_OFF_WK
    add     r8, r15
    mov     [rdx + 0x180], r8                   ; router_wk_va (W_k[fa] [2,192,64] F16)
    mov     qword [rdx + 0x188], 0              ; state_va = 0 (bulk mode)
    mov     dword [rdx + 0x190], DLSA_D_IDX     ; d_score = 64
    ; flags: bit0=!int8, bits[4:3]=2, bit5=1 (bulk), bit6=1 (HF row-major [192,64])
    mov     r8d, 0x71
    cmp     dword [rel g_dlsa_key_int8], 0
    je      .dbr_fl
    mov     r8d, 0x70
.dbr_fl:
    mov     [rdx + 0x194], r8d                  ; flags
    mov     dword [rdx + 0x198], 0              ; c_start (patched)
    mov     dword [rdx + 0x19c], 1              ; n_chunks (patched)
    imul    r8, rbp, 1536
    add     r8, DLSA_OFF_WSAL
    add     r8, r15
    mov     [rdx + 0x1a0], r8                   ; w_sal_va (w_sal[fa] [2,192] F32)
    mov     r8d, [rel g_dlsa_sal_scale_bits]
    mov     [rdx + 0x1a8], r8d                  ; sal_scale_f32 (0 -> 1.0f)
    mov     dword [rdx + 0x1ac], 0

    mov     r14, rbx
    inc     ebp
    cmp     ebp, 16
    jb      .dbr_fa

    ; Attach RELEASE0 semaphore to final QMD (fa == 15)
    lea     rcx, [rel g_dlsa_rb_last]
    mov     [rcx + r13*8], r14
    mov     rcx, [r12 + G_CTRL_VA]
    add     rcx, CTRL_SEM_OFF
    or      dword [r14 + 4*4], QMD_DW4_REL0_EN
    mov     [r14 + QMD_REL0_ADDR_LO_OFF], ecx
    shr     rcx, 32
    and     ecx, 0xff
    or      ecx, QMD_REL0_STRUCT_1W
    mov     [r14 + QMD_REL0_ADDR_HI_OFF], ecx

    ; Static 8-dword pushbuffer at G_CTRL_VA + CTRL_PB_DLSA_REBUILD_OFF
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, CTRL_PB_DLSA_REBUILD_OFF
    mov     dword [r8 + 0],  NVM_HDR(1, NVC3C0_INV_SHADER_CACHES_NO_WFI, 1)
    mov     dword [r8 + 4],  NVC3C0_INV_ALL_CACHES_VAL
    mov     dword [r8 + 8],  NVM_HDR(1, NVC3C0_INVALIDATE_SKED_CACHES, 1)
    mov     dword [r8 + 12], 0
    mov     dword [r8 + 16], NVM_HDR(1, NVC3C0_SEND_PCAS_A, 1)
    lea     rcx, [rel g_dlsa_rb_first]
    mov     rax, [rcx + r13*8]
    shr     rax, 8
    mov     [r8 + 20], eax
    mov     dword [r8 + 24], NVM_HDR(1, NVC3C0_SEND_SIGNALING_PCAS_B, 1)
    mov     dword [r8 + 28], NVC3C0_PCAS_INVALIDATE_SCHEDULE
    mfence
    mov     eax, [r14 + QMD_REL0_PAYLOAD_OFF]
    lfence

    inc     r13d
    cmp     r13d, 2
    jl      .dbr_rk

    xor     eax, eax
    jmp     .dbr_ret
.dbr_ovf:
    lea     rdi, [rel m_dlsa_err_qmd]
    call    sys_write_str
    mov     rax, -1
.dbr_ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; q38_dlsa_sync_chunks(edi = c_start, esi = n_chunks) -> rax (0 = OK, -1 = err)
;   Executes bulk/incremental 16-layer k_dlsa_chunk_update_sm70 on both GPUs.
; ----------------------------------------------------------------------------
q38_dlsa_sync_chunks:
    test    esi, esi
    jnz     .dsc_chk
    xor     eax, eax
    ret
.dsc_chk:
    push    rbx
    push    r12
    push    r13
    mov     r12d, edi                           ; c_start
    mov     r13d, esi                           ; n_chunks
    lea     rax, [r12 + r13]
    cmp     rax, [rel g_dlsa_lay + DLSA_LAY_MAX_CHUNKS]
    ja      .dsc_oob

    ; Patch 16 consecutive rebuild QMDs + semaphore payload on both ranks
    xor     ebx, ebx
.dsc_prk:
    lea     rcx, [rel g_dlsa_rb_first]
    mov     rdx, [rcx + rbx*8]
    mov     ecx, 16
.dsc_plp:
    mov     [rdx + 13*4], r13d                  ; grid_y = n_chunks
    mov     [rdx + QSLOT_CBUF_OFF + 0x198], r12d
    mov     [rdx + QSLOT_CBUF_OFF + 0x19c], r13d
    add     rdx, QSLOT_STRIDE
    dec     ecx
    jnz     .dsc_plp

    mov     rax, rbx
    imul    rax, G_STRIDE
    lea     r8, [rel g_dev]
    add     r8, rax
    inc     qword [r8 + G_SEM_SEQ]
    mov     rax, [r8 + G_SEM_SEQ]
    lea     rcx, [rel g_dlsa_rb_last]
    mov     rdx, [rcx + rbx*8]
    mov     [rdx + QMD_REL0_PAYLOAD_OFF], eax
    mfence
    mov     eax, [rdx + QMD_REL0_PAYLOAD_OFF]
    lfence
    inc     ebx
    cmp     ebx, 2
    jl      .dsc_prk
    sfence

    xor     edi, edi
    call    gpu_set_active
    mov     rdi, [rel g_dev + G_CTRL_VA]
    add     rdi, CTRL_PB_DLSA_REBUILD_OFF
    mov     esi, 8
    call    gpu_submit_compute

    mov     edi, 1
    call    gpu_set_active
    mov     rdi, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     rdi, CTRL_PB_DLSA_REBUILD_OFF
    mov     esi, 8
    call    gpu_submit_compute

    mov     rdi, [rel g_dev + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, [rel g_dev + G_SEM_SEQ]
    call    gpu_wait_u64
    test    rax, rax
    jns     .dsc_w0
    lea     rdi, [rel msg_tout0]
    call    sys_write_str
    mov     rax, -1
    jmp     .dsc_ret
.dsc_w0:
    mov     rdi, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, [rel g_dev + G_STRIDE + G_SEM_SEQ]
    call    gpu_wait_u64
    test    rax, rax
    jns     .dsc_ok
    lea     rdi, [rel msg_tout1]
    call    sys_write_str
    mov     rax, -1
    jmp     .dsc_ret
.dsc_oob:
    lea     rdi, [rel m_dlsa_err_oob]
    call    sys_write_str
    mov     rax, -1
    jmp     .dsc_ret
.dsc_ok:
    xor     eax, eax
.dsc_ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; q38_dlsa_prepare_step(edi = start_pos, esi = B, edx = is_spec) -> rax (0/-1)
;   Plans dense vs sparse for B=1..8 decode (is_spec=0) or DFlash2 verify (1),
;   syncs any missing/aged far chunks, and toggles Q_kv.DEP0 + Q_score.grid_y
;   ONLY on mode/n_blk transition (0 BAR1 writes steady-state!).
; ----------------------------------------------------------------------------
q38_dlsa_prepare_step:
    cmp     dword [rel g_dlsa_enabled], 0
    jne     .dpst_go
    xor     eax, eax
    ret
.dpst_go:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 32                             ; [rsp+0..23] = plan[6] u32
    mov     r12d, edx                           ; is_spec

    mov     edx, [rel g_dlsa_min_seq]
    lea     rcx, [rel g_dlsa_valid_chunks]
    lea     r8,  [rel g_dlsa_last_end_pos]
    mov     r9,  rsp
    call    dlsa_plan_step

    mov     esi, [rsp + 16]                     ; sync_n_chunks
    test    esi, esi
    jz      .dpst_chk_patch
    mov     edi, [rsp + 12]                     ; sync_c_start
    call    q38_dlsa_sync_chunks
    test    rax, rax
    js      .dpst_ret
    mov     eax, [rsp + 4]                      ; n_far
    mov     [rel g_dlsa_valid_chunks], eax

.dpst_chk_patch:
    mov     eax, [rsp + 0]                      ; sparse_active (0/1)
    mov     r13d, [rsp + 8]                     ; score_grid_y
    test    r12d, r12d
    jnz     .dpst_cmp_spec
    cmp     eax, [rel g_dlsa_b8_mode]
    jne     .dpst_patch_b8
    test    eax, eax
    jz      .dpst_ok
    cmp     r13d, [rel g_dlsa_b8_nblk]
    je      .dpst_ok
.dpst_patch_b8:
    mov     [rel g_dlsa_b8_mode], eax
    mov     [rel g_dlsa_b8_nblk], r13d
    lea     r8,  [rel g_dlsa_b8_kv_qmd]
    lea     r9,  [rel g_dlsa_b8_dn_qmd]
    lea     r10, [rel g_dlsa_b8_sc_qmd]
    mov     dword [rel g_dec_inv_all], 1
    jmp     .dpst_do_patch

.dpst_cmp_spec:
    cmp     eax, [rel g_dlsa_spec_mode]
    jne     .dpst_patch_spec
    test    eax, eax
    jz      .dpst_ok
    cmp     r13d, [rel g_dlsa_spec_nblk]
    je      .dpst_ok
.dpst_patch_spec:
    mov     [rel g_dlsa_spec_mode], eax
    mov     [rel g_dlsa_spec_nblk], r13d
    lea     r8,  [rel g_dlsa_spec_kv_qmd]
    lea     r9,  [rel g_dlsa_spec_dn_qmd]
    lea     r10, [rel g_dlsa_spec_sc_qmd]
    mov     rbx, [rel g_dev + G_SPEC_FIRST_QMD]
    or      dword [rbx + 5*4],  QMD_DW5_INV_CONST
    or      dword [rbx + 33*4], QMD_DW33_CBUF0_INV
    mov     rbx, [rel g_dev + G_STRIDE + G_SPEC_FIRST_QMD]
    or      dword [rbx + 5*4],  QMD_DW5_INV_CONST
    or      dword [rbx + 33*4], QMD_DW33_CBUF0_INV

.dpst_do_patch:
    xor     ecx, ecx                            ; i = 0..31 (rank*16 + fa)
.dpst_lp:
    mov     rdi, [r8 + rcx*8]                   ; Q_kv
    mov     rsi, [r9 + rcx*8]                   ; Q_dense
    mov     rdx, [r10 + rcx*8]                  ; Q_score
    test    eax, eax
    jz      .dpst_set_dep
    mov     [rdx + 13*4], r13d                  ; Q_score.grid_y = score_grid_y
    mov     rsi, rdx                            ; target = Q_score
.dpst_set_dep:
    shr     rsi, 8
    mov     [rdi + QMD_DEP0_PTR_OFF], esi
    inc     ecx
    cmp     ecx, 32
    jb      .dpst_lp
    sfence

.dpst_ok:
    xor     eax, eax
.dpst_ret:
    add     rsp, 32
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; q38_dlsa_after_prefill(edi = start_pos, esi = B) -> rax (0/-1)
;   Called after each prefill chunk (B > 8) completes on both GPUs.
;   Maintains watermark + incrementally builds newly-aged far chunks straight
;   out of L2 cache once end_pos >= max(min_seq, 5120) && end_n_far > 256.
;   Runs 0 QMDs for any prompt <= 5,135 tokens (or when --attn-dlsa is OFF).
; ----------------------------------------------------------------------------
q38_dlsa_after_prefill:
    cmp     dword [rel g_dlsa_enabled], 0
    jne     .dap_go
    xor     eax, eax
    ret
.dap_go:
    mov     eax, [rel g_dlsa_last_end_pos]
    cmp     edi, eax
    je      .dap_wm_ok
    ja      .dap_jump
    mov     ecx, edi
    shr     ecx, 4
    cmp     [rel g_dlsa_valid_chunks], ecx
    jbe     .dap_wm_ok
    mov     [rel g_dlsa_valid_chunks], ecx
    jmp     .dap_wm_ok
.dap_jump:
    mov     dword [rel g_dlsa_valid_chunks], 0
.dap_wm_ok:
    lea     eax, [edi + esi]                    ; end_pos
    mov     [rel g_dlsa_last_end_pos], eax
    mov     edx, [rel g_dlsa_min_seq]
    cmp     edx, DLSA_HARD_MIN_SEQ
    jae     .dap_min_ok
    mov     edx, DLSA_HARD_MIN_SEQ
.dap_min_ok:
    cmp     eax, edx
    jb      .dap_ok
    sub     eax, DLSA_LOCAL_WINDOW
    shr     eax, 4                              ; end_n_far
    cmp     eax, DLSA_FAR_TOPK
    jbe     .dap_ok
    mov     edi, [rel g_dlsa_valid_chunks]
    cmp     edi, eax
    jae     .dap_ok
    push    rax
    mov     esi, eax
    sub     esi, edi                            ; n_chunks
    call    q38_dlsa_sync_chunks
    pop     rcx
    test    rax, rax
    js      .dap_ret
    mov     [rel g_dlsa_valid_chunks], ecx
.dap_ok:
    xor     eax, eax
.dap_ret:
    ret
