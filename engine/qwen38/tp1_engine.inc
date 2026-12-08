; SPDX-License-Identifier: MIT
; ============================================================================
; tp1_engine.inc - Single-GPU (TP=1) Static Volta DEPENDENT_QMD Graph Builder
;
; Builds Prefill (B <= 256) and Decode (B <= 8) static hardware-chained QMD
; graphs exclusively on physical GPU 0 using sequential dual head-half
; execution (hg = 0, then hg = 1) with local-only SM70 residual+RMSNorm
; kernels (kernels_tp1_sm70.asm):
;   - Zero NVLink peer pointers, zero NVLink barrier/watchdog, zero Async CE.
;   - Reuses all 201 existing GDN, Full-Attn, and Diamond GEMM/GEMV kernels
;     unmodified -> 0-ULP bit-exact parity vs Dual-V100 TP=2!
;   - Supports --kv-fp16, --kv-q8, --kv-k8v4 (+ --kv-v-center), --kv-fp16q,
;     and --kv-fp4-nope (+ --kv-v-center), plus sampling Top-20 merge.
;   - Keeps the default TP=2 graph builder in qwen38_engine.asm 100% verbatim.
; ============================================================================

section .text

; Helper: tp1_fill_kv_q8_ptrs(edi=hg [0|1], r12=&g_dev[0], rbp=att_idx, rdx=cbuf0, esi=base_off)
; Preserves rax, rdx, rcx, rsi, rdi, rbp, r12, r13.
tp1_fill_kv_q8_ptrs:
    mov     r8, rbp
    imul    r8, [rel g_kv_q8_layer_bytes]
    mov     r9, [r12 + G_KV_Q8_VA]
    test    edi, edi
    jz      .t1q8_base
    mov     r9, [rel g_tp1_kv_q8_va]
.t1q8_base:
    add     r8, r9
    mov     r11d, [rel g_max_seq]
    mov     r9, r11
    shl     r9, 9                               ; max_seq * 512
    mov     r10, r11
    shl     r10, 5                              ; max_seq * 32
    mov     [rdx + rsi + 0],  r8                ; kv_k_q8_va
    add     r8, r9
    mov     [rdx + rsi + 8],  r8                ; kv_k_sc_va
    add     r8, r10
    mov     [rdx + rsi + 16], r8                ; kv_v_q8_va / kv_v_fp4_va
    cmp     dword [rel g_kv_k8v4], 0
    je      .t1q8_vq8
    shr     r9, 1                               ; max_seq * 256 (V FP4-E2M1)
.t1q8_vq8:
    add     r8, r9
    mov     [rdx + rsi + 24], r8                ; kv_v_sc_va
    ret

; Helper: tp1_fill_kv_fp4_ptrs(edi=hg [0|1], rbp=att_idx, rdx=cbuf0, esi=base_off)
tp1_fill_kv_fp4_ptrs:
    mov     r8, rbp
    imul    r8, [rel g_kv_fp4_layer_bytes]
    mov     eax, edi
    lea     r9, [rel g_kv_fp4_va]
    add     r8, [r9 + rax*8]
    lea     r9, [rel g_kv_fp4_sub_off]
    mov     r10, r8
    add     r10, [r9 + 0]
    mov     [rdx + rsi + 0],  r10
    mov     r10, r8
    add     r10, [r9 + 8]
    mov     [rdx + rsi + 8],  r10
    mov     r10, r8
    add     r10, [r9 + 16]
    mov     [rdx + rsi + 16], r10
    mov     r10, r8
    add     r10, [r9 + 24]
    mov     [rdx + rsi + 24], r10
    mov     r10, r8
    add     r10, [r9 + 32]
    mov     [rdx + rsi + 32], r10
    mov     r10, r8
    add     r10, [r9 + 40]
    mov     [rdx + rsi + 40], r10
    ret

; Helper: tp1_get_kv_vc_va(edi=hg [0|1], rbp=att_idx) -> r8 = layer VA or 0
; Preserves rax, rdx, rcx, rsi, rdi, rbp, r12, r13.
tp1_get_kv_vc_va:
    mov     r9d, edi
    lea     r10, [rel g_kv_v_center_va]
    mov     r8, [r10 + r9*8]
    test    r8, r8
    jz      .t1vc_done
    mov     r9, rbp
    shl     r9, 11                              ; fa * 2048 B
    add     r8, r9
.t1vc_done:
    ret

; Helper: tp1_set_hg_slots(edi=hg [0|1], r14d=layer) -> rcx = &q38_gpu_layers[(hg*64 + layer)*16]
tp1_layer_slots:
    mov     eax, edi
    shl     eax, 6
    add     eax, r14d
    shl     rax, 8
    lea     rcx, [rel q38_gpu_layers]
    add     rcx, rax
    ret

; Helper: tp1_part_va(edi=hg [0|1]) -> rsi = g_tp1_scratch_va + TP1_PART{0|1}_OFF
tp1_part_va:
    mov     rsi, [rel g_tp1_scratch_va]
    add     rsi, TP1_PART0_OFF
    test    edi, edi
    jz      .t1pv_ok
    add     rsi, (TP1_PART1_OFF - TP1_PART0_OFF)
.t1pv_ok:
    ret

; Helper: tp1_st_base(edi=hg [0|1], r12=&g_dev[0]) -> r8 = st_base VA
tp1_st_base:
    mov     r8, [r12 + G_ST_VA]
    test    edi, edi
    jz      .t1sb_ok
    mov     r8, [rel g_tp1_st_va]
.t1sb_ok:
    ret

; Helper: tp1_kv_f16_base(edi=hg [0|1], r12=&g_dev[0]) -> r8 = kv_f16_base VA
tp1_kv_f16_base:
    mov     r8, [r12 + G_KV_VA]
    test    edi, edi
    jz      .t1kb_ok
    mov     r8, [rel g_tp1_kv_va]
.t1kb_ok:
    ret

; ============================================================================
; i64 q38_tp1_build_graphs(void) -> rax = 0 OK, -1 error
;   Compiles Prefill (B<=256) and Decode (B<=8) QMD graphs on GPU 0 (r13 = 0).
; ============================================================================
q38_tp1_build_graphs:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack (72 B -> 6 pushes + ret + 72 = 128 B, 16B aligned!):
    ;   [rsp+8]  layer_slots_ptr   [rsp+16] W0_va   [rsp+24] W1_va   [rsp+32] W2_va / last_dq
    ;   [rsp+40] qt0               [rsp+44] qt1     [rsp+56] hg (0 or 1)
    sub     rsp, 72

    ; Diamond checkpoints use QT_I8G64_RD32 lm_head; fail closed on unsupported qtype
    cmp     dword [rel q38_gpu_lmhead + GSLOT_QTYPE], QT_I8G64_RD32
    jne     .t1_fail

    lea     r12, [rel g_dev]
    xor     r13d, r13d                          ; physical rank = 0 ALWAYS!

    mov     dword [r12 + G_NQMD], 0
    mov     dword [r12 + G_NPATCH], 0
    mov     dword [r12 + G_CUR_GSTART], 0
    mov     dword [rel g_building_b8], 0

    ; ==================== 1. PREFILL GRAPH (B <= 256) ====================
    call    emit_embed_q38
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    mov     [rdx + 0x160], rcx                  ; out_f32_va = x_buf
    mov     rcx, [rel q38_gpu_embd + GSLOT_VA]
    mov     [rdx + 0x168], rcx                  ; embd_va (shared SH_FULL)
    mov     rcx, [r12 + G_CTRL_VA]
    add     rcx, CTRL_TOKS_OFF
    mov     [rdx + 0x170], rcx
    mov     rcx, [r12 + G_ACT_VA]
    add     rcx, ACT_STATE_OFF
    mov     [rdx + 0x178], rcx
    mov     dword [rdx + 0x180], 1
    mov     dword [rdx + 0x184], 0
    mov     dword [rdx + 0x188], 0
    mov     dword [rdx + 0x18c], 0
    mov     dword [rdx + 0x190], 0
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch
    mov     rdi, [r12 + G_ACT_VA]
    add     rdi, ACT_STATE_OFF
    call    emit_rope_fp64_if_enabled
%ifdef PROFILE_QMD
    mov     edi, 0
    call    mark_prof
%endif

    xor     r14d, r14d                          ; layer 0..63
    xor     r15d, r15d                          ; gdn_idx 0..47
    xor     ebp, ebp                            ; att_idx 0..15

.t1_pf_lay:
    ; Layer 0 attn_norm -> g_tp1_scratch_va + TP1_XNORM_OFF (L1..L63 fused in prev AR #2!)
    test    r14d, r14d
    jnz     .t1_pf_skip_l0n
    EMIT_Q  k_rmsnorm_batch_f16_q38, 1, 1, 256, 48, 0x400
    mov     [r12 + G_L0_NORM_QMD], rax
    mov     r8, [rel g_tp1_scratch_va]
    add     r8, TP1_XNORM_OFF
    mov     [rdx + 0x160], r8                   ; read-only normalized X for hg=0 and hg=1
    mov     rcx, [r12 + G_ACT_VA]
    mov     [rdx + 0x168], rcx
    mov     r8, [rel q38_gpu_layers + SL_ATTN_NORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x178], r8
    mov     rdi, rax
    mov     esi, PT_GRID_X_B
    call    add_patch
%ifdef PROFILE_QMD
    mov     edi, 1
    call    mark_prof
%endif
.t1_pf_skip_l0n:

    mov     eax, r14d
    and     eax, 3
    cmp     eax, 3
    je      .t1_pf_att_start

    ; ---------- Prefill GDN Layer (hg = 0, then hg = 1) ----------
    mov     dword [rsp + 56], 0
.t1_pf_gdn_hg:
    mov     edi, [rsp + 56]
    call    tp1_layer_slots
    mov     [rsp + 8], rcx

    mov     dword [rsp + 40], 0
%ifdef PROFILE_QMD
    mov     qword [rel g_prof_tmp_dq], 0
%endif
    mov     rax, [rsp + 8]
    mov     ecx, [rax + SL_GDN_QKV*GSLOT_SIZE  + GSLOT_QTYPE]
    cmp     ecx, [rax + SL_GDN_GATE*GSLOT_SIZE + GSLOT_QTYPE]
    jne     .t1_gq_std
    cmp     ecx, QT_VFP6_RD32
    je      .t1_gq_vfp6
    cmp     ecx, QT_I3G128_RD32
    jne     .t1_gq_std
    mov     rcx, [rax + SL_GDN_QKV*GSLOT_SIZE  + GSLOT_VA]
    mov     [rsp + 16], rcx
    mov     rcx, [rax + SL_GDN_GATE*GSLOT_SIZE + GSLOT_VA]
    mov     [rsp + 24], rcx
    EMIT_Q  k_gemm_i3g128_rd32_h884_sm70, 80, 1, 256, 192, 0xc400
    jmp     .t1_gq_cbuf
.t1_gq_vfp6:
    mov     rcx, [rax + SL_GDN_QKV*GSLOT_SIZE  + GSLOT_VA]
    mov     [rsp + 16], rcx
    mov     rcx, [rax + SL_GDN_GATE*GSLOT_SIZE + GSLOT_VA]
    mov     [rsp + 24], rcx
    EMIT_Q  k_gemm_vfp6_rd32_h884_sm70, 80, 1, 256, 192, 0xc400
    jmp     .t1_gq_cbuf
.t1_gq_std:
    mov     rbx, [rsp + 8]
    add     rbx, SL_GDN_QKV * GSLOT_SIZE
    cmp     dword [rbx + GSLOT_QTYPE], QT_F16
    je      .t1_gq0_f16
    mov     rdi, [r12 + G_WF16_VA]
    mov     [rsp + 16], rdi
    mov     esi, 5120
    mov     edx, 5120
    call    emit_dq_slot_qmd
%ifdef PROFILE_QMD
    mov     [rel g_prof_tmp_dq], rax
    mov     edi, 0
    call    record_prof_dq
%endif
    jmp     .t1_gq0_dn
.t1_gq0_f16:
    mov     rcx, [rbx + GSLOT_VA]
    mov     [rsp + 16], rcx
.t1_gq0_dn:
    mov     rbx, [rsp + 8]
    add     rbx, SL_GDN_GATE * GSLOT_SIZE
    cmp     dword [rbx + GSLOT_QTYPE], QT_F16
    je      .t1_gq1_f16
    mov     rdi, [r12 + G_WF16_VA]
    add     rdi, 0x3200000
    mov     [rsp + 24], rdi
    mov     esi, 3072
    mov     edx, 5120
    call    emit_dq_slot_qmd
%ifdef PROFILE_QMD
    mov     [rel g_prof_tmp_dq], rax
    mov     edi, 1
    call    record_prof_dq
%endif
    jmp     .t1_gq1_dn
.t1_gq1_f16:
    mov     rcx, [rbx + GSLOT_VA]
    mov     [rsp + 24], rcx
.t1_gq1_dn:
    EMIT_Q  k_gemm_mixed_soa16_256x128_8w_hsk_h884_sm70, 80, 1, 256, 192, 0xc400
.t1_gq_cbuf:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8,  [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x160], r8
    mov     r8,  [rsp + 16]
    mov     [rdx + 0x168], r8
    mov     r8,  [rel g_tp1_scratch_va]
    add     r8,  TP1_XNORM_OFF
    mov     [rdx + 0x170], r8                   ; read-only X_norm
    lea     r8,  [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], 8192
    mov     dword [rdx + 0x184], 5120
    mov     dword [rdx + 0x188], 0
    mov     dword [rdx + 0x18c], 2
    mov     dword [rdx + 0x190], 5120
    mov     dword [rdx + 0x194], 0
    lea     r8,  [rcx + ACT_SK_OFF]
    mov     [rdx + 0x198], r8
    lea     r8,  [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x1a0], r8
    lea     r8,  [rcx + ACT_SK_CTR_OFF]
    mov     [rdx + 0x1a8], r8
    mov     dword [rdx + 0x1b0], 40
    mov     dword [rdx + 0x1b4], 0
    mov     r8,  [rsp + 24]
    mov     [rdx + 0x1b8], r8
    lea     r8,  [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x1c0], r8
    mov     dword [rdx + 0x1c8], 3072
    mov     dword [rdx + 0x1cc], 0
    mov     qword [rdx + 0x1d0], 0
    mov     qword [rdx + 0x1d8], 0
    mov     dword [rdx + 0x1e0], 0
    mov     dword [rdx + 0x1e4], 0
    mov     qword [rdx + 0x1e8], 0
    mov     dword [rdx + 0x1f0], 0
    mov     dword [rdx + 0x1f4], 0
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_np3
    cmp     dword [rsp + 56], 0
    jne     .t1_np3
    mov     rax, [rel g_prof_tmp_dq]
    mov     edi, 2
    mov     esi, 1
    call    mark_prof_dq
    mov     edi, 3
    call    mark_prof
    mov     ecx, [rel g_prof_marks + 3*4]
    mov     [rel g_prof_marks + 4*4], ecx
    mov     [rel g_prof_marks + 5*4], ecx
.t1_np3:
%endif

    ; GDN alpha/beta SK=10 + reduce
    EMIT_Q  k_gdn_ab_f16_sk10_sm70, 10, 1, 256, 96, 0x8000
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_GDN_ALPHA*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x168], r8
    mov     r8, [rel g_tp1_scratch_va]
    add     r8, TP1_XNORM_OFF
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x178], r8
    mov     rdi, rax
    mov     esi, PT_GRID_Y_CEIL64
    call    add_patch
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_np4
    cmp     dword [rsp + 56], 0
    jne     .t1_np4
    mov     edi, 6
    call    mark_prof
.t1_np4:
%endif

    EMIT_Q  k_ab_gates_sk10_reduce_sm70, 1, 1, 128, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SA_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_SB_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x170], r8
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_GDN_A*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x178], r8
    mov     r8, [r9 + SL_GDN_DT*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x180], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x188], r8
    mov     rdi, rax
    mov     esi, PT_GRID_X_CEIL4
    call    add_patch

    ; Conv4 + SiLU + L2-norm + 2-buf conv_st[hg]
    EMIT_Q  k_conv4_silu_l2_f16_q38, 40, 1, 128, 64, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x168], r8
    mov     r8, [rsp + 8]
    mov     r8, [r8 + SL_GDN_CONV*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x170], r8
    mov     edi, [rsp + 56]
    call    tp1_st_base
    mov     r9, r15
    imul    r9, ST_CONV_LAYER
    add     r8, r9
    mov     [rdx + 0x178], r8
    add     r8, ST_CONV1_OFF
    mov     [rdx + 0x180], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x188], r8
    mov     rdi, rax
    mov     esi, PT_GRID_Y_CEIL32
    call    add_patch
    mov     esi, PT_GDN_BYPASS_WY
    call    add_patch
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_np5
    cmp     dword [rsp + 56], 0
    jne     .t1_np5
    mov     edi, 7
    call    mark_prof
.t1_np5:
%endif

    ; WY prep -> WY recur -> delta128 tail (consecutive for BYPASS_WY/TAIL!)
    EMIT_Q  k_gdn_wy_prep_32_f16_sm70, 24, 1, 128, 112, 0x5300
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_SA_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_SB_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x178], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x180], r8
    mov     rdi, rax
    mov     esi, PT_GRID_Y_FL32_MIN1
    call    add_patch
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_npwyp
    cmp     dword [rsp + 56], 0
    jne     .t1_npwyp
    mov     edi, 28
    call    mark_prof
.t1_npwyp:
%endif

    EMIT_Q  k_gdn_wy_recur_32_v2_f16_sm70, 24, 2, 256, 128, 0x8800
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x160], r8
    mov     edi, [rsp + 56]
    call    tp1_st_base
    mov     r9, r15
    imul    r9, ST_SSM_LAYER
    add     r8, r9
    add     r8, ST_SSM_OFF
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x178], r8
    mov     rdi, rax
    mov     esi, PT_GDN_BYPASS_TAIL
    call    add_patch
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_npwyr
    cmp     dword [rsp + 56], 0
    jne     .t1_npwyr
    mov     edi, 29
    call    mark_prof
.t1_npwyr:
%endif

    EMIT_Q  k_delta128_prefill_f16_sm70, 192, 1, 128, 64, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_SA_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_SB_OFF]
    mov     [rdx + 0x170], r8
    mov     edi, [rsp + 56]
    call    tp1_st_base
    mov     r9, r15
    imul    r9, ST_SSM_LAYER
    add     r8, r9
    add     r8, ST_SSM_OFF
    mov     [rdx + 0x178], r8
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x180], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x188], r8
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_np6
    cmp     dword [rsp + 56], 0
    jne     .t1_np6
    mov     edi, 8
    call    mark_prof
.t1_np6:
%endif

    ; rmsnorm_swiglu_heads -> ACT_XF16_OFF (disjoint from TP1_XNORM_OFF!)
    EMIT_Q  k_rmsnorm_swiglu_heads_4w_f16in_q38, 6, 1, 128, 32, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x170], r8
    mov     r8, [rsp + 8]
    mov     r8, [r8 + SL_GDN_NORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x178], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x180], r8
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_np7
    cmp     dword [rsp + 56], 0
    jne     .t1_np7
    mov     edi, 9
    call    mark_prof
.t1_np7:
%endif

    ; gdn_out (5120 x 3072) -> TP1_PART{0|1}_OFF (FP16 partial, local L2 only!)
    mov     edi, [rsp + 56]
    call    tp1_part_va
    mov     rdi, [rsp + 8]
    add     rdi, SL_GDN_OUT * GSLOT_SIZE
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF
    mov     ecx, 5120
    mov     r8d, 3072
    xor     r9d, r9d
    call    emit_dq_and_gemm
    mov     dword [rax + QSLOT_CBUF_OFF + 0x18c], 2
%ifdef PROFILE_QMD
    push    rax
    push    rdx
    mov     rax, rdx
    mov     edi, 2
    call    record_prof_dq
    pop     rdx
    pop     rax
    test    r14d, r14d
    jnz     .t1_np8
    cmp     dword [rsp + 56], 0
    jne     .t1_np8
    push    rax
    mov     rax, rdx
    mov     edi, 10
    mov     esi, 9
    call    mark_prof_dq
    pop     rax
    mov     edi, 11
    call    mark_prof
.t1_np8:
%endif

    inc     dword [rsp + 56]
    cmp     dword [rsp + 56], 2
    jb      .t1_pf_gdn_hg
    inc     r15d
    jmp     .t1_pf_after_seq

    ; ---------- Prefill Full Attention Layer (hg = 0, then hg = 1) ----------
.t1_pf_att_start:
    mov     dword [rsp + 56], 0
.t1_pf_att_hg:
    mov     edi, [rsp + 56]
    call    tp1_layer_slots
    mov     [rsp + 8], rcx

    mov     dword [rsp + 40], 0
%ifdef PROFILE_QMD
    mov     qword [rel g_prof_tmp_dq], 0
%endif
    mov     rax, [rsp + 8]
    mov     ecx, [rax + SL_ATT_Q*GSLOT_SIZE + GSLOT_QTYPE]
    cmp     ecx, [rax + SL_ATT_K*GSLOT_SIZE + GSLOT_QTYPE]
    jne     .t1_aq_std
    cmp     ecx, [rax + SL_ATT_V*GSLOT_SIZE + GSLOT_QTYPE]
    jne     .t1_aq_std
    cmp     ecx, QT_VFP6_RD32
    je      .t1_aq_vfp6
    cmp     ecx, QT_I3G128_RD32
    jne     .t1_aq_std
    mov     rcx, [rax + SL_ATT_Q*GSLOT_SIZE + GSLOT_VA]
    mov     [rsp + 16], rcx
    mov     rcx, [rax + SL_ATT_K*GSLOT_SIZE + GSLOT_VA]
    mov     [rsp + 24], rcx
    mov     rcx, [rax + SL_ATT_V*GSLOT_SIZE + GSLOT_VA]
    mov     [rsp + 32], rcx
    EMIT_Q  k_gemm_i3g128_rd32_h884_sm70, 80, 1, 256, 192, 0xc400
    jmp     .t1_aq_cbuf
.t1_aq_vfp6:
    mov     rcx, [rax + SL_ATT_Q*GSLOT_SIZE + GSLOT_VA]
    mov     [rsp + 16], rcx
    mov     rcx, [rax + SL_ATT_K*GSLOT_SIZE + GSLOT_VA]
    mov     [rsp + 24], rcx
    mov     rcx, [rax + SL_ATT_V*GSLOT_SIZE + GSLOT_VA]
    mov     [rsp + 32], rcx
    EMIT_Q  k_gemm_vfp6_rd32_h884_sm70, 80, 1, 256, 192, 0xc400
    jmp     .t1_aq_cbuf
.t1_aq_std:
    mov     rbx, [rsp + 8]
    add     rbx, SL_ATT_Q * GSLOT_SIZE
    cmp     dword [rbx + GSLOT_QTYPE], QT_F16
    je      .t1_aq0_f16
    mov     rdi, [r12 + G_WF16_VA]
    mov     [rsp + 16], rdi
    mov     esi, 6144
    mov     edx, 5120
    call    emit_dq_slot_qmd
%ifdef PROFILE_QMD
    mov     [rel g_prof_tmp_dq], rax
    mov     edi, 5
    call    record_prof_dq
%endif
    jmp     .t1_aq0_dn
.t1_aq0_f16:
    mov     rcx, [rbx + GSLOT_VA]
    mov     [rsp + 16], rcx
.t1_aq0_dn:
    mov     rbx, [rsp + 8]
    add     rbx, SL_ATT_K * GSLOT_SIZE
    cmp     dword [rbx + GSLOT_QTYPE], QT_F16
    je      .t1_aq1_f16
    mov     rdi, [r12 + G_WF16_VA]
    add     rdi, 0x3C00000
    mov     [rsp + 24], rdi
    mov     esi, 512
    mov     edx, 5120
    call    emit_dq_slot_qmd
%ifdef PROFILE_QMD
    mov     [rel g_prof_tmp_dq], rax
    mov     edi, 7
    call    record_prof_dq
%endif
    jmp     .t1_aq1_dn
.t1_aq1_f16:
    mov     rcx, [rbx + GSLOT_VA]
    mov     [rsp + 24], rcx
.t1_aq1_dn:
    mov     rbx, [rsp + 8]
    add     rbx, SL_ATT_V * GSLOT_SIZE
    cmp     dword [rbx + GSLOT_QTYPE], QT_F16
    je      .t1_aq2_f16
    mov     rdi, [r12 + G_WF16_VA]
    add     rdi, 0x4100000
    mov     [rsp + 32], rdi
    mov     esi, 512
    mov     edx, 5120
    call    emit_dq_slot_qmd
%ifdef PROFILE_QMD
    mov     [rel g_prof_tmp_dq], rax
    mov     edi, 7
    call    record_prof_dq
%endif
    jmp     .t1_aq2_dn
.t1_aq2_f16:
    mov     rcx, [rbx + GSLOT_VA]
    mov     [rsp + 32], rcx
.t1_aq2_dn:
    EMIT_Q  k_gemm_mixed_soa16_256x128_8w_hsk_h884_sm70, 80, 1, 256, 192, 0xc400
.t1_aq_cbuf:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8,  [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x160], r8
    mov     r8,  [rsp + 16]
    mov     [rdx + 0x168], r8
    mov     r8,  [rel g_tp1_scratch_va]
    add     r8,  TP1_XNORM_OFF
    mov     [rdx + 0x170], r8
    lea     r8,  [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], 7168
    mov     dword [rdx + 0x184], 5120
    mov     dword [rdx + 0x188], 0
    mov     dword [rdx + 0x18c], 0
    mov     dword [rdx + 0x190], 6144
    mov     dword [rdx + 0x194], 0
    lea     r8,  [rcx + ACT_SK_OFF]
    mov     [rdx + 0x198], r8
    mov     qword [rdx + 0x1a0], 0
    lea     r8,  [rcx + ACT_SK_CTR_OFF]
    mov     [rdx + 0x1a8], r8
    mov     dword [rdx + 0x1b0], 48
    mov     dword [rdx + 0x1b4], 52
    mov     r8,  [rsp + 24]
    mov     [rdx + 0x1b8], r8
    lea     r8,  [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x1c0], r8
    mov     dword [rdx + 0x1c8], 512
    mov     dword [rdx + 0x1cc], 0
    mov     r8,  [rsp + 32]
    mov     [rdx + 0x1d0], r8
    lea     r8,  [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x1d8], r8
    mov     dword [rdx + 0x1e0], 512
    mov     dword [rdx + 0x1e4], 0
    mov     qword [rdx + 0x1e8], 0
    mov     dword [rdx + 0x1f0], 0
    mov     dword [rdx + 0x1f4], 0
%ifdef PROFILE_QMD
    cmp     r14d, 3
    jne     .t1_npa2
    cmp     dword [rsp + 56], 0
    jne     .t1_npa2
    mov     rax, [rel g_prof_tmp_dq]
    mov     edi, 20
    mov     esi, 31
    call    mark_prof_dq
    mov     edi, 21
    call    mark_prof
    mov     ecx, [rel g_prof_marks + 21*4]
    mov     [rel g_prof_marks + 22*4], ecx
.t1_npa2:
%endif

    ; KV write (fp16 / q8 / k8v4 / fp4_nope) for half hg
    cmp     dword [rel g_kv_fp4_nope], 0
    jne     .t1_pf_kvfp4
    cmp     dword [rel g_kv_q8], 0
    jne     .t1_pf_kvq8
    EMIT_Q  k_kv_norm_rope_256_sm70, 2, 1, 128, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x168], r8
    mov     edi, [rsp + 56]
    call    tp1_kv_f16_base
    mov     r9, rbp
    imul    r9, KV_LAYER_BYTES
    add     r8, r9
    mov     [rdx + 0x170], r8
    add     r8, KV_V_OFF
    mov     [rdx + 0x178], r8
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_ATT_KNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x180], r8
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x188], r8
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x190], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x198], r8
    mov     rdi, rax
    mov     esi, PT_GRID_Y_CEIL4
    call    add_patch
    jmp     .t1_pf_kv_dn
.t1_pf_kvq8:
    cmp     dword [rel g_kv_k8v4], 0
    jne     .t1_pf_kvk8v4
    EMIT_Q  k_kv_write_q8_0_64_sm70, 2, 1, 128, 48, 0x400
    jmp     .t1_pf_kvq8_a
.t1_pf_kvk8v4:
    EMIT_Q  k_kv_write_k8v4_sm70, 2, 1, 128, 48, 0x400
.t1_pf_kvq8_a:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x168], r8
    mov     edi, [rsp + 56]
    mov     esi, 0x170
    call    tp1_fill_kv_q8_ptrs
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_ATT_KNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x190], r8
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x198], r8
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x1a0], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x1a8], r8
    mov     dword [rdx + 0x1b0], 0
    mov     dword [rdx + 0x1b4], 0
    cmp     dword [rel g_kv_k8v4], 0
    je      .t1_pf_kvq8_p
    mov     edi, [rsp + 56]
    call    tp1_get_kv_vc_va
    mov     [rdx + 0x1b8], r8
.t1_pf_kvq8_p:
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch
    jmp     .t1_pf_kv_dn
.t1_pf_kvfp4:
    EMIT_Q  k_pr7_kv_pack_fp4_nope_sm70, 2, 1, 256, 48, 0x400
    push    rax
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x168], r8
    mov     edi, [rsp + 64]                     ; +8 due to push rax
    mov     esi, 0x170
    call    tp1_fill_kv_fp4_ptrs
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x1a0], r8
    mov     dword [rdx + 0x1a8], 0
    mov     dword [rdx + 0x1ac], 0
    mov     r9, [rsp + 16]                      ; +8 due to push rax
    mov     r8, [r9 + SL_ATT_KNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1b0], r8
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x1b8], r8
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x1c0], r8
    mov     edi, [rsp + 64]
    call    tp1_get_kv_vc_va
    mov     [rdx + 0x1c8], r8
    pop     rdi
    mov     esi, PT_GRID_Y_B
    call    add_patch
.t1_pf_kv_dn:
%ifdef PROFILE_QMD
    cmp     r14d, 3
    jne     .t1_npa3
    cmp     dword [rsp + 56], 0
    jne     .t1_npa3
    mov     edi, 23
    call    mark_prof
.t1_npa3:
%endif

    ; FA2 prefill -> ACT_XF16_OFF (disjoint from TP1_XNORM_OFF!)
    cmp     dword [rel g_kv_fp4_nope], 0
    jne     .t1_pf_fa2_fp4
    cmp     dword [rel g_kv_q8], 0
    jne     .t1_pf_fa2_q8
    EMIT_Q  k_attn_gate_256_fa2_v2_32_sm70, 12, 1, 128, 128, 0x8000
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x168], r8
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_ATT_QNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x170], r8
    mov     edi, [rsp + 56]
    call    tp1_kv_f16_base
    mov     r9, rbp
    imul    r9, KV_LAYER_BYTES
    add     r8, r9
    mov     [rdx + 0x178], r8
    add     r8, KV_V_OFF
    mov     [rdx + 0x180], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x188], r8
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x190], r8
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x198], r8
    jmp     .t1_pf_fa2_p
.t1_pf_fa2_q8:
    cmp     dword [rel g_kv_k8v4], 0
    jne     .t1_pf_fa2_k8v4
    EMIT_Q  k_attn_gate_256_fa2_q8_32_sm70, 12, 1, 128, 128, 0x8000
    jmp     .t1_pf_fa2_q8a
.t1_pf_fa2_k8v4:
    EMIT_Q  k_attn_gate_256_fa2_k8v4_32_sm70, 12, 1, 128, 128, 0x8000
.t1_pf_fa2_q8a:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x168], r8
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_ATT_QNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x170], r8
    mov     edi, [rsp + 56]
    mov     esi, 0x178
    call    tp1_fill_kv_q8_ptrs
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x198], r8
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x1a0], r8
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x1a8], r8
    mov     dword [rdx + 0x1b0], 0
    cmp     dword [rel g_kv_k8v4], 0
    je      .t1_pf_fa2_p
    mov     edi, [rsp + 56]
    call    tp1_get_kv_vc_va
    mov     [rdx + 0x1b8], r8
    jmp     .t1_pf_fa2_p
.t1_pf_fa2_fp4:
    EMIT_Q  k_attn_gate_256_fa2_fp4_nope_32_sm70, 12, 1, 128, 128, 0x8000
    push    rax
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x168], r8
    mov     r9, [rsp + 16]                      ; +8 due to push rax
    mov     r8, [r9 + SL_ATT_QNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x170], r8
    mov     edi, [rsp + 64]
    mov     esi, 0x178
    call    tp1_fill_kv_fp4_ptrs
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x1a8], r8
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x1b0], r8
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x1b8], r8
    mov     edi, [rsp + 64]
    call    tp1_get_kv_vc_va
    mov     [rdx + 0x1c0], r8
    mov     dword [rdx + 0x1c8], 0
    pop     rax
.t1_pf_fa2_p:
    mov     rdi, rax
    mov     esi, PT_GRID_Y_CEIL32
    call    add_patch
%ifdef PROFILE_QMD
    cmp     r14d, 3
    jne     .t1_npa4
    cmp     dword [rsp + 56], 0
    jne     .t1_npa4
    mov     edi, 24
    call    mark_prof
.t1_npa4:
%endif

    ; att_o (5120 x 3072) -> TP1_PART{0|1}_OFF (FP16 partial)
    mov     edi, [rsp + 56]
    call    tp1_part_va
    mov     rdi, [rsp + 8]
    add     rdi, SL_ATT_O * GSLOT_SIZE
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF
    mov     ecx, 5120
    mov     r8d, 3072
    xor     r9d, r9d
    call    emit_dq_and_gemm
    mov     dword [rax + QSLOT_CBUF_OFF + 0x18c], 2
%ifdef PROFILE_QMD
    push    rax
    push    rdx
    mov     rax, rdx
    mov     edi, 6
    call    record_prof_dq
    pop     rdx
    pop     rax
    cmp     r14d, 3
    jne     .t1_npa5
    cmp     dword [rsp + 56], 0
    jne     .t1_npa5
    push    rax
    mov     rax, rdx
    mov     edi, 25
    mov     esi, 24
    call    mark_prof_dq
    pop     rax
    mov     edi, 26
    call    mark_prof
.t1_npa5:
%endif

    inc     dword [rsp + 56]
    cmp     dword [rsp + 56], 2
    jb      .t1_pf_att_hg
    inc     ebp

    ; ---------- Local Residual #1 + post_attention_norm -> TP1_XNORM_OFF ----------
.t1_pf_after_seq:
    EMIT_Q  k_tp1_f16_res_rmsnorm_sm70, 1, 1, 640, 48, 0x400
    mov     r9, [rel g_tp1_scratch_va]
    lea     r8, [r9 + TP1_XNORM_OFF]
    mov     [rdx + 0x160], r8
    mov     rcx, [r12 + G_ACT_VA]
    mov     [rdx + 0x168], rcx
    lea     r8, [r9 + TP1_PART0_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [r9 + TP1_PART1_OFF]
    mov     [rdx + 0x178], r8
    mov     r8, r14
    shl     r8, 8
    lea     r9, [rel q38_gpu_layers]
    mov     r8, [r9 + r8 + SL_POST_NORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x180], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x188], r8
    mov     dword [rdx + 0x190], 0
    mov     rdi, rax
    mov     esi, PT_GRID_X_B
    call    add_patch
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_np9
    mov     edi, 12
    call    mark_prof
    mov     eax, [rel g_prof_marks + 12*4]
    mov     [rel g_prof_marks + 13*4], eax
.t1_np9:
%endif

    ; ---------- Prefill Dense SwiGLU FFN (hg = 0, then hg = 1) ----------
    mov     dword [rsp + 56], 0
.t1_pf_ffn_hg:
    mov     edi, [rsp + 56]
    call    tp1_layer_slots
    mov     [rsp + 8], rcx

    mov     rax, [rsp + 8]
    mov     ecx, [rax + SL_FFN_GATE*GSLOT_SIZE + GSLOT_QTYPE]
    cmp     ecx, [rax + SL_FFN_UP*GSLOT_SIZE   + GSLOT_QTYPE]
    jne     .t1_ffn_std
    cmp     ecx, QT_VFP6_RD32
    je      .t1_ffn_rd32
    cmp     ecx, QT_I3G128_RD32
    jne     .t1_ffn_std
.t1_ffn_rd32:
    mov     rcx, [rax + SL_FFN_GATE*GSLOT_SIZE + GSLOT_VA]
    mov     [rsp + 16], rcx
    mov     rcx, [rax + SL_FFN_UP*GSLOT_SIZE   + GSLOT_VA]
    mov     [rsp + 24], rcx
    mov     dword [rsp + 40], 0
    mov     dword [rsp + 44], 0
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_np11r
    cmp     dword [rsp + 56], 0
    jne     .t1_np11r
    xor     eax, eax
    mov     edi, 14
    mov     esi, 13
    call    mark_prof_dq
.t1_np11r:
%endif
    mov     rax, [rsp + 8]
    cmp     dword [rax + SL_FFN_GATE*GSLOT_SIZE + GSLOT_QTYPE], QT_I3G128_RD32
    je      .t1_ffn_i3
    EMIT_Q  k_gemm_vfp6_rd32_swiglu_h884_sm70, 80, 1, 256, 192, 0xc400
    jmp     .t1_ffn_cbuf
.t1_ffn_i3:
    EMIT_Q  k_gemm_i3g128_rd32_swiglu_h884_sm70, 80, 1, 256, 192, 0xc400
    jmp     .t1_ffn_cbuf
.t1_ffn_std:
    mov     qword [rsp + 32], 0
    mov     dword [rsp + 40], 0
    mov     dword [rsp + 44], 0
    mov     rbx, [rsp + 8]
    add     rbx, SL_FFN_GATE * GSLOT_SIZE
    cmp     dword [rbx + GSLOT_QTYPE], QT_F16
    je      .t1_fg_f16
    mov     rdi, [r12 + G_WF16_VA]
    mov     [rsp + 16], rdi
    mov     esi, FFN_LOCAL
    mov     edx, DIM
    call    emit_dq_slot_qmd
    mov     [rsp + 32], rax
%ifdef PROFILE_QMD
    mov     edi, 3
    call    record_prof_dq
%endif
    jmp     .t1_fg_dn
.t1_fg_f16:
    mov     rcx, [rbx + GSLOT_VA]
    mov     [rsp + 16], rcx
.t1_fg_dn:
    mov     rbx, [rsp + 8]
    add     rbx, SL_FFN_UP * GSLOT_SIZE
    cmp     dword [rbx + GSLOT_QTYPE], QT_F16
    je      .t1_fu_f16
    mov     rdi, [r12 + G_WF16_VA]
    add     rdi, 0x5500000
    mov     [rsp + 24], rdi
    mov     esi, FFN_LOCAL
    mov     edx, DIM
    call    emit_dq_slot_qmd
    mov     [rsp + 32], rax
%ifdef PROFILE_QMD
    mov     edi, 3
    call    record_prof_dq
%endif
    jmp     .t1_fu_dn
.t1_fu_f16:
    mov     rcx, [rbx + GSLOT_VA]
    mov     [rsp + 24], rcx
.t1_fu_dn:
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_np11s
    cmp     dword [rsp + 56], 0
    jne     .t1_np11s
    mov     rax, [rsp + 32]
    mov     edi, 14
    mov     esi, 13
    call    mark_prof_dq
.t1_np11s:
%endif
    EMIT_Q  k_dual_gemm_f16_256x128_8w_hsk_h884_swiglu_sm70, 80, 1, 256, 192, 0xc400
.t1_ffn_cbuf:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x160], r8
    mov     r8, [rsp + 16]
    mov     [rdx + 0x168], r8
    mov     r9, [rel g_tp1_scratch_va]
    add     r9, TP1_XNORM_OFF
    mov     [rdx + 0x170], r9
    lea     r9, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x178], r9
    mov     dword [rdx + 0x180], FFN_LOCAL
    mov     dword [rdx + 0x184], DIM
    mov     dword [rdx + 0x188], (DIM * 2)
    mov     dword [rdx + 0x18c], 0
    mov     r8, [rsp + 24]
    mov     [rdx + 0x190], r8
    lea     r9, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x198], r9
    lea     r9, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x1a0], r9
    lea     r9, [rcx + ACT_SK_CTR_OFF]
    mov     [rdx + 0x1a8], r9
    mov     dword [rdx + 0x1b0], 0
    mov     dword [rdx + 0x1b4], 0
    mov     dword [rdx + 0x1b8], 0
    mov     dword [rdx + 0x1bc], 0
    mov     qword [rdx + 0x1c0], 0
    mov     dword [rdx + 0x1c8], 0
    mov     dword [rdx + 0x1cc], 0
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_np12
    cmp     dword [rsp + 56], 0
    jne     .t1_np12
    mov     edi, 15
    call    mark_prof
    mov     eax, [rel g_prof_marks + 15*4]
    mov     [rel g_prof_marks + 30*4], eax
    mov     [rel g_prof_marks + 16*4], eax
.t1_np12:
%endif

    ; ffn_down (5120 x 8704) -> TP1_PART{0|1}_OFF (FP16 for L0..L62, FP32 for L63!)
    mov     edi, [rsp + 56]
    call    tp1_part_va
    mov     rdi, [rsp + 8]
    add     rdi, SL_FFN_DOWN * GSLOT_SIZE
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_BUFB_OFF
    mov     ecx, DIM
    mov     r8d, FFN_LOCAL
    xor     r9d, r9d
    call    emit_dq_and_gemm
    cmp     r14d, 63
    je      .t1_pf_fd_f32
    mov     dword [rax + QSLOT_CBUF_OFF + 0x18c], 2
.t1_pf_fd_f32:
%ifdef PROFILE_QMD
    push    rax
    push    rdx
    mov     rax, rdx
    mov     edi, 4
    call    record_prof_dq
    pop     rdx
    pop     rax
    test    r14d, r14d
    jnz     .t1_np13
    cmp     dword [rsp + 56], 0
    jne     .t1_np13
    push    rax
    mov     rax, rdx
    mov     edi, 17
    mov     esi, 16
    call    mark_prof_dq
    pop     rax
    mov     edi, 18
    call    mark_prof
.t1_np13:
%endif

    inc     dword [rsp + 56]
    cmp     dword [rsp + 56], 2
    jb      .t1_pf_ffn_hg

    ; ---------- Local Residual #2 (L0..L62 fused w/ next attn_norm; L63 FP32 last_only) ----------
    cmp     r14d, 63
    je      .t1_pf_ar2_l63
    EMIT_Q  k_tp1_f16_res_rmsnorm_sm70, 1, 1, 640, 48, 0x400
    mov     r9, [rel g_tp1_scratch_va]
    lea     r8, [r9 + TP1_XNORM_OFF]
    mov     [rdx + 0x160], r8
    mov     rcx, [r12 + G_ACT_VA]
    mov     [rdx + 0x168], rcx
    lea     r8, [r9 + TP1_PART0_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [r9 + TP1_PART1_OFF]
    mov     [rdx + 0x178], r8
    lea     r8, [r14 + 1]
    shl     r8, 8
    lea     r9, [rel q38_gpu_layers]
    mov     r8, [r9 + r8 + SL_ATTN_NORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x180], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x188], r8
    mov     dword [rdx + 0x190], 0
    mov     rdi, rax
    mov     esi, PT_GRID_X_B
    call    add_patch
    jmp     .t1_pf_ar2_dn
.t1_pf_ar2_l63:
    EMIT_Q  k_tp1_f32_res_rmsnorm_b8_sm70, 1, 1, 256, 64, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR  ; needed when tail-skip fires RELEASE0 here
    mov     qword [rdx + 0x160], 0                  ; out_f16_va = 0 (residual update only)
    mov     rcx, [r12 + G_ACT_VA]
    mov     [rdx + 0x168], rcx
    mov     r9, [rel g_tp1_scratch_va]
    lea     r8, [r9 + TP1_PART0_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [r9 + TP1_PART1_OFF]
    mov     [rdx + 0x178], r8
    mov     qword [rdx + 0x180], 0
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x188], r8
    mov     dword [rdx + 0x190], 1                  ; flags = 1 (last_only: token B - 1)
    mov     dword [rdx + 0x194], 0
    mov     [rel g_l63_ar2_qmd], rax
.t1_pf_ar2_dn:
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_np14
    mov     edi, 19
    call    mark_prof
.t1_np14:
    cmp     r14d, 2
    jne     .t1_np14_l2
    mov     edi, 31
    call    mark_prof
.t1_np14_l2:
    cmp     r14d, 63
    jne     .t1_np15
    mov     edi, 27
    call    mark_prof
.t1_np15:
%endif

    inc     r14d
    cmp     r14d, 64
    jl      .t1_pf_lay

    ; ---------- Prefill Tail: output_norm -> F16 -> LM-head hg=0 + hg=1 ----------
    EMIT_Q  k_rmsnorm_last_f32_q38, 1, 1, 256, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x160], r8
    mov     [rdx + 0x168], rcx
    mov     r8, [rel q38_gpu_out_norm + GSLOT_VA]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x178], r8

    EMIT_Q  k_q19_f32_to_f16_5120_sm70, 1, 1, 256, 32, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x168], r8

    mov     dword [rsp + 56], 0
.t1_pf_lmh_hg:
    EMIT_Q  k_lmhead_b8_hmma_i8g64_8w_sm70, Q19_LM_VER_GRID, 1, 256, 64, 0x2a00
    mov     ebx, [rsp + 56]
    lea     rcx, [rel g_pf_lmh_qmd]
    mov     [rcx + rbx*8], rax
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8
    mov     r8, rbx
    shl     r8, 4
    lea     r9, [rel q38_gpu_lmhead]
    mov     r8, [r9 + r8 + GSLOT_VA]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x170], r8
    mov     qword [rdx + 0x178], 0
    mov     qword [rdx + 0x180], 0
    mov     qword [rdx + 0x188], 0
    mov     dword [rdx + 0x190], VOCAB_HALF
    imul    r8d, ebx, VOCAB_HALF
    mov     [rdx + 0x194], r8d
    mov     dword [rdx + 0x198], Q19_LM_VER_GRID
    mov     dword [rdx + 0x19c], 1
    mov     dword [rdx + 0x1a0], 1
    mov     qword [rdx + 0x1a8], 0
    mov     qword [rdx + 0x1b0], 0
    mov     dword [rdx + 0x1b8], 0

    EMIT_Q  k_argmax_b8_reduce_sm70, 1, 1, 256, 32, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, CTRL_OUT_OFF
    cmp     dword [rsp + 56], 0
    je      .t1_pf_am_dst
    add     r8, (CTRL_OUT_TP1_OFF - CTRL_OUT_OFF)
.t1_pf_am_dst:
    mov     [rdx + 0x168], r8
    mov     qword [rdx + 0x170], 0
    mov     dword [rdx + 0x178], Q19_LM_VER_GRID
    mov     dword [rdx + 0x17c], 1

    cmp     qword [rel st_gpu_perm_lut + GSLOT_VA], 0
    je      .t1_pf_lmh_nxt
    EMIT_Q  k_frspec_remap_top16_sm70, 1, 1, 128, 32, 0
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, CTRL_OUT_OFF
    cmp     dword [rsp + 56], 0
    je      .t1_pf_rm_dst
    add     r8, (CTRL_OUT_TP1_OFF - CTRL_OUT_OFF)
.t1_pf_rm_dst:
    mov     [rdx + 0x160], r8
    mov     [rdx + 0x168], r8
    mov     r8, [rel st_gpu_perm_lut + GSLOT_VA]
    mov     [rdx + 0x170], r8
    mov     dword [rdx + 0x178], 1
    mov     dword [rdx + 0x17c], 8
    mov     dword [rdx + 0x180], 4
    mov     dword [rdx + 0x184], VOCAB_SIZE
.t1_pf_lmh_nxt:
    inc     dword [rsp + 56]
    cmp     dword [rsp + 56], 2
    jb      .t1_pf_lmh_hg

    ; Wire Prefill final QMD RELEASE0 -> CTRL_SEM_OFF
    mov     rcx, [r12 + G_CTRL_VA]
    add     rcx, CTRL_SEM_OFF
    or      dword [rax + 4*4], QMD_DW4_REL0_EN
    mov     [rax + QMD_REL0_ADDR_LO_OFF], ecx
    shr     rcx, 32
    and     ecx, 0xff
%ifdef PROFILE_QMD
    or      ecx, QMD_REL0_STRUCT_4W
%else
    or      ecx, QMD_REL0_STRUCT_1W
%endif
    mov     [rax + QMD_REL0_ADDR_HI_OFF], ecx

    ; Pre-build static Prefill Compute Pushbuffer at CTRL_PB_OFF
    mov     r8, [r12 + G_CTRL_VA]
    mov     dword [r8 + 0],  NVM_HDR(1, NVC3C0_INV_SHADER_CACHES_NO_WFI, 1)
    mov     dword [r8 + 4],  NVC3C0_INV_ALL_CACHES_VAL
    mov     dword [r8 + 8],  NVM_HDR(1, NVC3C0_INVALIDATE_SKED_CACHES, 1)
    mov     dword [r8 + 12], 0
    mov     dword [r8 + 16], NVM_HDR(1, NVC3C0_SEND_PCAS_A, 1)
    mov     rax, [r12 + G_FIRST_QMD]
    shr     rax, 8
    mov     [r8 + 20], eax
    mov     dword [r8 + 24], NVM_HDR(1, NVC3C0_SEND_SIGNALING_PCAS_B, 1)
    mov     dword [r8 + 28], NVC3C0_PCAS_INVALIDATE_SCHEDULE

    ; Flush WC and snapshot GPU 0 L63 AR2 QMD for intermediate-chunk tail skip
    mfence
    mov     rdx, [rel g_l63_ar2_qmd]
    test    rdx, rdx
    jz      .t1_pf_snap_dn
    mov     eax, [rdx + 4*4]
    mov     [rel g_pf_l63_orig_dw4], eax
    mov     eax, [rdx + QMD_REL0_ADDR_LO_OFF]
    mov     [rel g_pf_l63_orig_rel0_lo], eax
    mov     eax, [rdx + QMD_REL0_ADDR_HI_OFF]
    mov     [rel g_pf_l63_orig_rel0_hi], eax
    mov     eax, [rdx + QMD_REL0_PAYLOAD_OFF]
    mov     [rel g_pf_l63_orig_rel0_pay], eax
    mov     dword [rel g_pf_l63_snap_ok], 1
.t1_pf_snap_dn:
    mov     rax, [r12 + G_LAST_QMD]
    mov     eax, [rax + QMD_REL0_PAYLOAD_OFF]
    lfence

    ; ==================== 2. DECODE B<=8 GRAPH ====================
    mov     dword [rel g_b8_host_remap_active], 0
    cmp     dword [rel g_no_b1_qmd_trim], 0
    jne     .t1_b8_rm_ok
    cmp     dword [rel g_b8_perm_lut_ready], 0
    je      .t1_b8_rm_ok
    cmp     qword [rel st_gpu_perm_lut + GSLOT_VA], 0
    je      .t1_b8_rm_ok
    mov     dword [rel g_b8_host_remap_active], 1
.t1_b8_rm_ok:
    mov     dword [rel g_building_b8], 1
    mov     eax, [r12 + G_NQMD]
    mov     [r12 + G_CUR_GSTART], eax
    mov     dword [r12 + G_B8_NQMD], 0
    mov     dword [r12 + G_B8_NPATCH], 0
    mov     rax, [r12 + G_ACT_VA]
    add     rax, ACT_STATE_OFF
    mov     [rel g_cur_state_va], rax

    call    emit_embed_q38
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    mov     [rdx + 0x160], rcx
    mov     rcx, [rel q38_gpu_embd + GSLOT_VA]
    mov     [rdx + 0x168], rcx
    mov     rcx, [r12 + G_CTRL_VA]
    add     rcx, CTRL_TOKS_OFF
    mov     [rdx + 0x170], rcx
    mov     rcx, [rel g_cur_state_va]
    mov     [rdx + 0x178], rcx
    mov     dword [rdx + 0x180], 1
    mov     dword [rdx + 0x184], 0
    mov     dword [rdx + 0x188], 0
    mov     dword [rdx + 0x18c], 0
    mov     dword [rdx + 0x190], 0
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch
    mov     rdi, [rel g_cur_state_va]
    call    emit_rope_fp64_if_enabled
%ifdef PROFILE_QMD
    mov     edi, 0
    call    mark_prof
%endif

    xor     r14d, r14d
    xor     r15d, r15d
    xor     ebp, ebp

.t1_b8_lay:
    test    r14d, r14d
    jnz     .t1_b8_skip_l0n
    EMIT_Q  k_rmsnorm_batch_f16_q38, 1, 1, 256, 48, 0x400
    mov     [r12 + G_B8_L0_NORM_QMD], rax
    mov     r8, [rel g_tp1_scratch_va]
    add     r8, TP1_XNORM_OFF
    mov     [rdx + 0x160], r8
    mov     rcx, [r12 + G_ACT_VA]
    mov     [rdx + 0x168], rcx
    mov     r8, [rel q38_gpu_layers + SL_ATTN_NORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x170], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8
    mov     rdi, rax
    mov     esi, PT_GRID_X_B
    call    add_patch
%ifdef PROFILE_QMD
    mov     edi, 1
    call    mark_prof
%endif
.t1_b8_skip_l0n:

    mov     eax, r14d
    and     eax, 3
    cmp     eax, 3
    je      .t1_b8_att_start

    ; ---------- Decode B<=8 GDN Layer (hg = 0, then hg = 1) ----------
    mov     dword [rsp + 56], 0
.t1_b8_gdn_hg:
    mov     edi, [rsp + 56]
    call    tp1_layer_slots
    mov     [rsp + 8], rcx

    mov     rax, [rsp + 8]
    mov     ecx, [rax + SL_GDN_QKV*GSLOT_SIZE  + GSLOT_QTYPE]
    cmp     ecx, [rax + SL_GDN_GATE*GSLOT_SIZE + GSLOT_QTYPE]
    jne     .t1_b8_gq_unf
    cmp     ecx, QT_VFP6_RD32
    je      .t1_b8_gq_vfp6
    cmp     ecx, QT_I3G128_RD32
    jne     .t1_b8_gq_unf
    EMIT_Q  k_gemv_bn8_i3g128_bm32_multi_sm70, 256, 1, 256, 64, 0x2400
    jmp     .t1_b8_gq_cbuf
.t1_b8_gq_vfp6:
    EMIT_Q  k_gemv_bn8_vfp6_bm32_multi_sm70, 256, 1, 256, 64, 0x2400
.t1_b8_gq_cbuf:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x160], r8
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_GDN_QKV*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x168], r8
    mov     r8, [rel g_tp1_scratch_va]
    add     r8, TP1_XNORM_OFF
    mov     [rdx + 0x170], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], 8192
    mov     dword [rdx + 0x184], 5120
    mov     dword [rdx + 0x188], 5120
    mov     dword [rdx + 0x18c], 0
    mov     dword [rdx + 0x190], 160
    mov     dword [rdx + 0x194], 0
    mov     dword [rdx + 0x198], 1
    mov     r8, [r9 + SL_GDN_GATE*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1a0], r8
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x1a8], r8
    mov     dword [rdx + 0x1b0], 3072
    mov     dword [rdx + 0x1b4], 0
    mov     qword [rdx + 0x1b8], 0
    mov     qword [rdx + 0x1c0], 0
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_b8_gq_dn
    cmp     dword [rsp + 56], 0
    jne     .t1_b8_gq_dn
    mov     edi, 3
    call    mark_prof
    mov     edi, 5
    call    mark_prof
%endif
    jmp     .t1_b8_gq_dn
.t1_b8_gq_unf:
    mov     rdi, [rsp + 8]
    add     rdi, SL_GDN_QKV * GSLOT_SIZE
    mov     rsi, [r12 + G_ACT_VA]
    add     rsi, ACT_BUFA_OFF
    mov     rdx, [rel g_tp1_scratch_va]
    add     rdx, TP1_XNORM_OFF
    mov     ecx, 5120
    mov     r8d, 5120
    xor     r9d, r9d
    call    emit_bn8_gemm
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_b8_p1
    cmp     dword [rsp + 56], 0
    jne     .t1_b8_p1
    mov     edi, 3
    call    mark_prof
.t1_b8_p1:
%endif
    mov     rdi, [rsp + 8]
    add     rdi, SL_GDN_GATE * GSLOT_SIZE
    mov     rsi, [r12 + G_ACT_VA]
    add     rsi, ACT_BUFC_OFF
    mov     rdx, [rel g_tp1_scratch_va]
    add     rdx, TP1_XNORM_OFF
    mov     ecx, 3072
    mov     r8d, 5120
    xor     r9d, r9d
    call    emit_bn8_gemm
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_b8_gq_dn
    cmp     dword [rsp + 56], 0
    jne     .t1_b8_gq_dn
    mov     edi, 5
    call    mark_prof
%endif
.t1_b8_gq_dn:

    ; Fused 24-V-Head GDN decode megakernel (separate sync_va per half!)
    EMIT_Q  k_gdn_decode_fused_b8_sm70, 96, 1, 256, 64, 0x2C00
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x160], r8
    mov     r8, [rel g_tp1_scratch_va]
    add     r8, TP1_XNORM_OFF
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x178], r8
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_GDN_ALPHA*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x180], r8
    mov     r8, [r9 + SL_GDN_BETA*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x188], r8
    mov     r8, [r9 + SL_GDN_CONV*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x190], r8
    mov     r8, [r9 + SL_GDN_A*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x198], r8
    mov     r8, [r9 + SL_GDN_DT*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1a0], r8
    mov     r8, [r9 + SL_GDN_NORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1a8], r8
    mov     edi, [rsp + 56]
    call    tp1_st_base
    mov     r9, r15
    imul    r9, ST_CONV_LAYER
    add     r9, r8
    mov     [rdx + 0x1b0], r9
    add     r9, ST_CONV1_OFF
    mov     [rdx + 0x1b8], r9
    mov     r9, r15
    imul    r9, ST_SSM_LAYER
    add     r8, r9
    add     r8, ST_SSM_OFF
    mov     [rdx + 0x1c0], r8
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x1c8], r8
    lea     r8, [rcx + ACT_Q23_GDN_SYNC_OFF]
    cmp     dword [rsp + 56], 0
    je      .t1_b8_gsync_ok
    mov     r8, [rel g_tp1_scratch_va]
    add     r8, TP1_GDN_SYNC1_OFF
.t1_b8_gsync_ok:
    mov     [rdx + 0x1d0], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x1d8], r8
    mov     qword [rdx + 0x1e0], 0
    mov     qword [rdx + 0x1e8], 0
    mov     [rdx + 0x1f0], r15d
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_b8_gp6
    cmp     dword [rsp + 56], 0
    jne     .t1_b8_gp6
    mov     edi, 6
    call    mark_prof
    mov     edi, 7
    call    mark_prof
    mov     edi, 8
    call    mark_prof
    mov     edi, 9
    call    mark_prof
.t1_b8_gp6:
%endif

    mov     edi, [rsp + 56]
    call    tp1_part_va
    mov     rdi, [rsp + 8]
    add     rdi, SL_GDN_OUT * GSLOT_SIZE
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_BUFY_OFF
    mov     ecx, 5120
    mov     r8d, 3072
    mov     r9d, 2
    call    emit_bn8_gemm
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_b8_p7
    cmp     dword [rsp + 56], 0
    jne     .t1_b8_p7
    mov     edi, 11
    call    mark_prof
.t1_b8_p7:
%endif

    inc     dword [rsp + 56]
    cmp     dword [rsp + 56], 2
    jb      .t1_b8_gdn_hg
    inc     r15d
    jmp     .t1_b8_after_seq

    ; ---------- Decode B<=8 Full Attention Layer (hg = 0, then hg = 1) ----------
.t1_b8_att_start:
    mov     dword [rsp + 56], 0
.t1_b8_att_hg:
    mov     edi, [rsp + 56]
    call    tp1_layer_slots
    mov     [rsp + 8], rcx

    mov     rax, [rsp + 8]
    mov     ecx, [rax + SL_ATT_Q*GSLOT_SIZE + GSLOT_QTYPE]
    cmp     ecx, [rax + SL_ATT_K*GSLOT_SIZE + GSLOT_QTYPE]
    jne     .t1_b8_aq_unf
    cmp     ecx, [rax + SL_ATT_V*GSLOT_SIZE + GSLOT_QTYPE]
    jne     .t1_b8_aq_unf
    cmp     ecx, QT_VFP6_RD32
    je      .t1_b8_aq_vfp6
    cmp     ecx, QT_I3G128_RD32
    jne     .t1_b8_aq_unf
    EMIT_Q  k_gemv_bn8_i3g128_bm32_multi_sm70, 224, 1, 256, 64, 0x2400
    jmp     .t1_b8_aq_cbuf
.t1_b8_aq_vfp6:
    EMIT_Q  k_gemv_bn8_vfp6_bm32_multi_sm70, 224, 1, 256, 64, 0x2400
.t1_b8_aq_cbuf:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x160], r8
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_ATT_Q*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x168], r8
    mov     r8, [rel g_tp1_scratch_va]
    add     r8, TP1_XNORM_OFF
    mov     [rdx + 0x170], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], 7168
    mov     dword [rdx + 0x184], 5120
    mov     dword [rdx + 0x188], 6144
    mov     dword [rdx + 0x18c], 0
    mov     dword [rdx + 0x190], 192
    mov     dword [rdx + 0x194], 208
    mov     dword [rdx + 0x198], 1
    mov     r8, [r9 + SL_ATT_K*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1a0], r8
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x1a8], r8
    mov     dword [rdx + 0x1b0], 512
    mov     dword [rdx + 0x1b4], 512
    mov     r8, [r9 + SL_ATT_V*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1b8], r8
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x1c0], r8
%ifdef PROFILE_QMD
    cmp     r14d, 3
    jne     .t1_b8_aq_dn
    cmp     dword [rsp + 56], 0
    jne     .t1_b8_aq_dn
    mov     edi, 21
    call    mark_prof
    mov     edi, 22
    call    mark_prof
%endif
    jmp     .t1_b8_aq_dn
.t1_b8_aq_unf:
    mov     rdi, [rsp + 8]
    add     rdi, SL_ATT_Q * GSLOT_SIZE
    mov     rsi, [r12 + G_ACT_VA]
    add     rsi, ACT_BUFA_OFF
    mov     rdx, [rel g_tp1_scratch_va]
    add     rdx, TP1_XNORM_OFF
    mov     ecx, 6144
    mov     r8d, 5120
    xor     r9d, r9d
    call    emit_bn8_gemm
%ifdef PROFILE_QMD
    cmp     r14d, 3
    jne     .t1_b8_pa1
    cmp     dword [rsp + 56], 0
    jne     .t1_b8_pa1
    mov     edi, 21
    call    mark_prof
.t1_b8_pa1:
%endif
    mov     rdi, [rsp + 8]
    add     rdi, SL_ATT_K * GSLOT_SIZE
    mov     rsi, [r12 + G_ACT_VA]
    add     rsi, ACT_BUFC_OFF
    mov     rdx, [rel g_tp1_scratch_va]
    add     rdx, TP1_XNORM_OFF
    mov     ecx, 512
    mov     r8d, 5120
    xor     r9d, r9d
    call    emit_bn8_gemm
    mov     rdi, [rsp + 8]
    add     rdi, SL_ATT_V * GSLOT_SIZE
    mov     rsi, [r12 + G_ACT_VA]
    add     rsi, ACT_BUFY_OFF
    mov     rdx, [rel g_tp1_scratch_va]
    add     rdx, TP1_XNORM_OFF
    mov     ecx, 512
    mov     r8d, 5120
    xor     r9d, r9d
    call    emit_bn8_gemm
%ifdef PROFILE_QMD
    cmp     r14d, 3
    jne     .t1_b8_aq_dn
    cmp     dword [rsp + 56], 0
    jne     .t1_b8_aq_dn
    mov     edi, 22
    call    mark_prof
%endif
.t1_b8_aq_dn:

    cmp     dword [rel g_kv_fp4_nope], 0
    jne     .t1_b8_kvfp4
    cmp     dword [rel g_kv_q8], 0
    jne     .t1_b8_kvq8

    ; FP16 KV decode for half hg
    EMIT_Q  k_qk_norm_rope_kv_256_batch_q38, 14, 1, 32, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x178], r8
    mov     edi, [rsp + 56]
    call    tp1_kv_f16_base
    mov     r9, rbp
    imul    r9, KV_LAYER_BYTES
    add     r8, r9
    mov     [rdx + 0x180], r8
    add     r8, KV_V_OFF
    mov     [rdx + 0x188], r8
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_ATT_QNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x190], r8
    mov     r8, [r9 + SL_ATT_KNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x198], r8
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x1a0], r8
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x1a8], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x1b0], r8
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch
%ifdef PROFILE_QMD
    cmp     r14d, 3
    jne     .t1_b8_pa3f
    cmp     dword [rsp + 56], 0
    jne     .t1_b8_pa3f
    mov     edi, 23
    call    mark_prof
.t1_b8_pa3f:
%endif
    EMIT_Q  k_attn_gate_256_splitk_b8_sm70, 12, 32, 128, 64, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x168], r8
    mov     edi, [rsp + 56]
    call    tp1_kv_f16_base
    mov     r9, rbp
    imul    r9, KV_LAYER_BYTES
    add     r8, r9
    mov     [rdx + 0x170], r8
    add     r8, KV_V_OFF
    mov     [rdx + 0x178], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x180], r8

    EMIT_Q  k_attn_gate_256_splitk_red_sm70, 12, 1, 32, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x170], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch
    jmp     .t1_b8_kv_dn

.t1_b8_kvq8:
    cmp     dword [rel g_kv_k8v4], 0
    jne     .t1_b8_kvq8_unf
    cmp     dword [rel g_no_b1_qmd_trim], 0
    jne     .t1_b8_kvq8_unf
    EMIT_Q  k_qk_norm_rope_kv_write_q8_0_64_sm70, 14, 1, 128, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x168], r8
    mov     edi, [rsp + 56]
    mov     esi, 0x170
    call    tp1_fill_kv_q8_ptrs
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_ATT_KNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x190], r8
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x198], r8
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x1a0], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x1a8], r8
    mov     dword [rdx + 0x1b0], 0
    mov     dword [rdx + 0x1b4], 0
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x1b8], r8
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x1c0], r8
    mov     r8, [r9 + SL_ATT_QNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1c8], r8
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch
    jmp     .t1_b8_kvq8_fd
.t1_b8_kvq8_unf:
    EMIT_Q  k_qk_norm_rope_kv_256_batch_q38, 12, 1, 32, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x178], r8
    mov     qword [rdx + 0x180], 0
    mov     qword [rdx + 0x188], 0
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_ATT_QNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x190], r8
    mov     r8, [r9 + SL_ATT_KNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x198], r8
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x1a0], r8
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x1a8], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x1b0], r8
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch

    cmp     dword [rel g_kv_k8v4], 0
    jne     .t1_b8_k8v4_w
    EMIT_Q  k_kv_write_q8_0_64_sm70, 2, 1, 128, 48, 0x400
    jmp     .t1_b8_q8_wa
.t1_b8_k8v4_w:
    EMIT_Q  k_kv_write_k8v4_sm70, 2, 1, 128, 48, 0x400
.t1_b8_q8_wa:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x168], r8
    mov     edi, [rsp + 56]
    mov     esi, 0x170
    call    tp1_fill_kv_q8_ptrs
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_ATT_KNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x190], r8
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x198], r8
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x1a0], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x1a8], r8
    mov     dword [rdx + 0x1b0], 0
    mov     dword [rdx + 0x1b4], 0
    cmp     dword [rel g_kv_k8v4], 0
    je      .t1_b8_q8_wp
    mov     edi, [rsp + 56]
    call    tp1_get_kv_vc_va
    mov     [rdx + 0x1b8], r8
.t1_b8_q8_wp:
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch
.t1_b8_kvq8_fd:
%ifdef PROFILE_QMD
    cmp     r14d, 3
    jne     .t1_b8_pa3q
    cmp     dword [rsp + 56], 0
    jne     .t1_b8_pa3q
    mov     edi, 23
    call    mark_prof
.t1_b8_pa3q:
%endif
    cmp     dword [rel g_kv_fp16q], 0
    jne     .t1_b8_fd_16q
    cmp     dword [rel g_kv_k8v4], 0
    jne     .t1_b8_fd_k8v4
    EMIT_Q  k_fa_verify_hmma_q8_0_64_sm70, 2, 40, 384, 96, 0xFB00
    jmp     .t1_b8_fd_a
.t1_b8_fd_k8v4:
    EMIT_Q  k_fa_verify_hmma_k8v4_sm70, 2, 40, 384, 96, 0xFB00
    jmp     .t1_b8_fd_a
.t1_b8_fd_16q:
    EMIT_Q  k_pr7_flash_decode_fp16q_q8kv_sm70, 4, 40, 128, 64, 0x9F00
    mov     ecx, [rax + 17*4]
    and     ecx, ~(0x7f << 18)
    or      ecx, (0x19 << 18)
    mov     [rax + 17*4], ecx
    mov     ecx, [rax + 20*4]
    and     ecx, ~(0x7f << 17)
    or      ecx, (0x19 << 17)
    mov     [rax + 20*4], ecx
.t1_b8_fd_a:
    mov     dword [rdx + 0x198], 40
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x168], r8
    mov     edi, [rsp + 56]
    mov     esi, 0x170
    call    tp1_fill_kv_q8_ptrs
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x190], r8
    mov     dword [rdx + 0x19c], 0
    mov     dword [rdx + 0x1a0], 0

    EMIT_Q  k_flash_decode_q8_0_64_red_sm70, 12, 1, 32, 48, 0
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x170], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], 40
    mov     dword [rdx + 0x184], 0
    mov     dword [rdx + 0x188], 0
    mov     dword [rdx + 0x18c], 0
    xor     r8d, r8d
    cmp     dword [rel g_kv_k8v4], 0
    je      .t1_b8_fd_nomu
    mov     edi, [rsp + 56]
    call    tp1_get_kv_vc_va
.t1_b8_fd_nomu:
    mov     [rdx + 0x190], r8
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch
    jmp     .t1_b8_kv_dn

.t1_b8_kvfp4:
    EMIT_Q  k_qk_norm_rope_kv_256_batch_q38, 12, 1, 32, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x178], r8
    mov     qword [rdx + 0x180], 0
    mov     qword [rdx + 0x188], 0
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_ATT_QNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x190], r8
    mov     r8, [r9 + SL_ATT_KNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x198], r8
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x1a0], r8
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x1a8], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x1b0], r8
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch

    EMIT_Q  k_pr7_kv_pack_fp4_nope_sm70, 2, 1, 256, 48, 0x400
    push    rax
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x168], r8
    mov     edi, [rsp + 64]
    mov     esi, 0x170
    call    tp1_fill_kv_fp4_ptrs
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x1a0], r8
    mov     dword [rdx + 0x1a8], 0
    mov     dword [rdx + 0x1ac], 0
    mov     r9, [rsp + 16]
    mov     r8, [r9 + SL_ATT_KNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1b0], r8
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x1b8], r8
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x1c0], r8
    mov     edi, [rsp + 64]
    call    tp1_get_kv_vc_va
    mov     [rdx + 0x1c8], r8
    pop     rdi
    mov     esi, PT_GRID_Y_B
    call    add_patch
%ifdef PROFILE_QMD
    cmp     r14d, 3
    jne     .t1_b8_pa3p
    cmp     dword [rsp + 56], 0
    jne     .t1_b8_pa3p
    mov     edi, 23
    call    mark_prof
.t1_b8_pa3p:
%endif

    EMIT_Q  k_fa_verify_hmma_fp4_nope_sm70, 2, 40, 384, 96, 0xFA00
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x168], r8
    mov     edi, [rsp + 56]
    mov     esi, 0x170
    call    tp1_fill_kv_fp4_ptrs
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x1a0], r8
    mov     dword [rdx + 0x1a8], 40
    mov     dword [rdx + 0x1ac], 0
    mov     dword [rdx + 0x1b0], 0

    EMIT_Q  k_flash_decode_q8_0_64_red_sm70, 12, 1, 32, 48, 0
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x170], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], 40
    mov     dword [rdx + 0x184], 0
    mov     dword [rdx + 0x188], 0
    mov     dword [rdx + 0x18c], 0
    mov     edi, [rsp + 56]
    call    tp1_get_kv_vc_va
    mov     [rdx + 0x190], r8
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch

.t1_b8_kv_dn:
%ifdef PROFILE_QMD
    cmp     r14d, 3
    jne     .t1_b8_pa4
    cmp     dword [rsp + 56], 0
    jne     .t1_b8_pa4
    mov     edi, 24
    call    mark_prof
.t1_b8_pa4:
%endif
    mov     edi, [rsp + 56]
    call    tp1_part_va
    mov     rdi, [rsp + 8]
    add     rdi, SL_ATT_O * GSLOT_SIZE
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF
    mov     ecx, 5120
    mov     r8d, 3072
    mov     r9d, 2
    call    emit_bn8_gemm
%ifdef PROFILE_QMD
    cmp     r14d, 3
    jne     .t1_b8_pa5
    cmp     dword [rsp + 56], 0
    jne     .t1_b8_pa5
    mov     edi, 26
    call    mark_prof
.t1_b8_pa5:
%endif

    inc     dword [rsp + 56]
    cmp     dword [rsp + 56], 2
    jb      .t1_b8_att_hg
    inc     ebp

    ; ---------- Local Residual #1 + post_attention_norm -> TP1_XNORM_OFF ----------
.t1_b8_after_seq:
    EMIT_Q  k_tp1_f16_res_rmsnorm_b8_sm70, 1, 1, 512, 48, 0x400
    mov     r9, [rel g_tp1_scratch_va]
    lea     r8, [r9 + TP1_XNORM_OFF]
    mov     [rdx + 0x160], r8
    mov     rcx, [r12 + G_ACT_VA]
    mov     [rdx + 0x168], rcx
    lea     r8, [r9 + TP1_PART0_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [r9 + TP1_PART1_OFF]
    mov     [rdx + 0x178], r8
    mov     r8, r14
    shl     r8, 8
    lea     r9, [rel q38_gpu_layers]
    mov     r8, [r9 + r8 + SL_POST_NORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x180], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x188], r8
    mov     dword [rdx + 0x190], 0
    mov     rdi, rax
    mov     esi, PT_GRID_X_B
    call    add_patch
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_b8_p8
    mov     edi, 12
    call    mark_prof
.t1_b8_p8:
%endif

    ; ---------- Decode B<=8 Dense SwiGLU FFN (hg = 0, then hg = 1) ----------
    mov     dword [rsp + 56], 0
.t1_b8_ffn_hg:
    mov     edi, [rsp + 56]
    call    tp1_layer_slots
    mov     [rsp + 8], rcx

    mov     rdi, [rsp + 8]
    mov     eax, [rdi + SL_FFN_GATE*GSLOT_SIZE + GSLOT_QTYPE]
    mov     ecx, [rdi + SL_FFN_UP*GSLOT_SIZE   + GSLOT_QTYPE]
    mov     r8,  [rdi + SL_FFN_GATE*GSLOT_SIZE + GSLOT_VA]
    mov     r9,  [rdi + SL_FFN_UP*GSLOT_SIZE   + GSLOT_VA]
    cmp     eax, ecx
    jne     .t1_b8_ffn_unf
    cmp     eax, QT_VFP6_RD32
    je      .t1_b8_ffn_vfp6
    cmp     eax, QT_I3G128_RD32
    jne     .t1_b8_ffn_unf
    lea     rsi, [rel k_gemv_bn8_ffn_swiglu_i3g128_sm70]
    jmp     .t1_b8_ffn_emit
.t1_b8_ffn_vfp6:
    lea     rsi, [rel k_gemv_bn8_ffn_swiglu_vfp6_sm70]
.t1_b8_ffn_emit:
    push    r8
    push    r9
    push    qword 0x2400
    mov     edx, (FFN_LOCAL / 16)
    mov     ecx, 1
    mov     r8d, 256
    mov     r9d, 64
    call    emit_qmd
    add     rsp, 8
    pop     r9
    pop     r8
    mov     rcx, [r12 + G_ACT_VA]
    lea     rax, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x160], rax
    mov     [rdx + 0x168], r8
    mov     rax, [rel g_tp1_scratch_va]
    add     rax, TP1_XNORM_OFF
    mov     [rdx + 0x170], rax
    mov     rax, [rel g_cur_state_va]
    mov     [rdx + 0x178], rax
    mov     dword [rdx + 0x180], FFN_LOCAL
    mov     dword [rdx + 0x184], DIM
    mov     dword [rdx + 0x188], 0
    mov     dword [rdx + 0x198], 1
    mov     [rdx + 0x1a0], r9
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_b8_ffn_fp
    cmp     dword [rsp + 56], 0
    jne     .t1_b8_ffn_fp
    mov     edi, 15
    call    mark_prof
    mov     edi, 30
    call    mark_prof
    mov     edi, 16
    call    mark_prof
.t1_b8_ffn_fp:
%endif
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_BUFA_OFF
    jmp     .t1_b8_fd_go
.t1_b8_ffn_unf:
    mov     rdi, [rsp + 8]
    add     rdi, SL_FFN_GATE * GSLOT_SIZE
    mov     rsi, [r12 + G_ACT_VA]
    add     rsi, ACT_BUFA_OFF
    mov     rdx, [rel g_tp1_scratch_va]
    add     rdx, TP1_XNORM_OFF
    mov     ecx, FFN_LOCAL
    mov     r8d, DIM
    xor     r9d, r9d
    call    emit_bn8_gemm
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_b8_p9
    cmp     dword [rsp + 56], 0
    jne     .t1_b8_p9
    mov     edi, 15
    call    mark_prof
.t1_b8_p9:
%endif
    mov     rdi, [rsp + 8]
    add     rdi, SL_FFN_UP * GSLOT_SIZE
    mov     rsi, [r12 + G_ACT_VA]
    add     rsi, ACT_BUFB_OFF
    mov     rdx, [rel g_tp1_scratch_va]
    add     rdx, TP1_XNORM_OFF
    mov     ecx, FFN_LOCAL
    mov     r8d, DIM
    xor     r9d, r9d
    call    emit_bn8_gemm
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_b8_p10
    cmp     dword [rsp + 56], 0
    jne     .t1_b8_p10
    mov     edi, 30
    call    mark_prof
.t1_b8_p10:
%endif
    EMIT_Q  k_swiglu_batch_f16_q38, 17, 1, 128, 32, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x170], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], FFN_LOCAL
    mov     rdi, rax
    mov     esi, PT_GRID_X_SWIGLU
    call    add_patch
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_b8_p11
    cmp     dword [rsp + 56], 0
    jne     .t1_b8_p11
    mov     edi, 16
    call    mark_prof
.t1_b8_p11:
%endif
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF
.t1_b8_fd_go:
    mov     edi, [rsp + 56]
    call    tp1_part_va
    mov     rdi, [rsp + 8]
    add     rdi, SL_FFN_DOWN * GSLOT_SIZE
    mov     ecx, DIM
    mov     r8d, FFN_LOCAL
    mov     r9d, 2
    cmp     r14d, 63
    jne     .t1_b8_fd_call
    xor     r9d, r9d
.t1_b8_fd_call:
    call    emit_bn8_gemm
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_b8_p12
    cmp     dword [rsp + 56], 0
    jne     .t1_b8_p12
    mov     edi, 18
    call    mark_prof
.t1_b8_p12:
%endif

    inc     dword [rsp + 56]
    cmp     dword [rsp + 56], 2
    jb      .t1_b8_ffn_hg

    ; ---------- Local Residual #2 (L0..L62 fused; L63 FP32 w/ optional out_norm fusion) ----------
    cmp     r14d, 63
    je      .t1_b8_ar2_l63
    EMIT_Q  k_tp1_f16_res_rmsnorm_b8_sm70, 1, 1, 512, 48, 0x400
    mov     r9, [rel g_tp1_scratch_va]
    lea     r8, [r9 + TP1_XNORM_OFF]
    mov     [rdx + 0x160], r8
    mov     rcx, [r12 + G_ACT_VA]
    mov     [rdx + 0x168], rcx
    lea     r8, [r9 + TP1_PART0_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [r9 + TP1_PART1_OFF]
    mov     [rdx + 0x178], r8
    lea     r8, [r14 + 1]
    shl     r8, 8
    lea     r9, [rel q38_gpu_layers]
    mov     r8, [r9 + r8 + SL_ATTN_NORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x180], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x188], r8
    mov     dword [rdx + 0x190], 0
    mov     rdi, rax
    mov     esi, PT_GRID_X_B
    call    add_patch
    jmp     .t1_b8_ar2_dn
.t1_b8_ar2_l63:
    EMIT_Q  k_tp1_f32_res_rmsnorm_b8_sm70, 1, 1, 256, 64, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    xor     r8d, r8d
    cmp     dword [rel g_no_b1_qmd_trim], 0
    jne     .t1_b8_l63_nf
    lea     r8, [rcx + ACT_XF16_OFF]
.t1_b8_l63_nf:
    mov     [rdx + 0x160], r8                   ; 0 when --no-b1-qmd-trim, else ACT_XF16_OFF
    mov     [rdx + 0x168], rcx
    mov     r9, [rel g_tp1_scratch_va]
    lea     r8, [r9 + TP1_PART0_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [r9 + TP1_PART1_OFF]
    mov     [rdx + 0x178], r8
    mov     r8, [rel q38_gpu_out_norm + GSLOT_VA]
    mov     [rdx + 0x180], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x188], r8
    mov     dword [rdx + 0x190], 0              ; flags = 0 (all B tokens)
    mov     dword [rdx + 0x194], 0
    mov     rdi, rax
    mov     esi, PT_GRID_X_B
    call    add_patch
.t1_b8_ar2_dn:
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_b8_p13
    mov     edi, 19
    call    mark_prof
.t1_b8_p13:
    cmp     r14d, 2
    jne     .t1_b8_p14
    mov     edi, 31
    call    mark_prof
.t1_b8_p14:
    cmp     r14d, 63
    jne     .t1_b8_p15
    mov     edi, 27
    call    mark_prof
.t1_b8_p15:
%endif

    inc     r14d
    cmp     r14d, 64
    jl      .t1_b8_lay

    ; ---------- Decode B<=8 Tail: optional unfused out_norm + LM-head hg=0 + hg=1 ----------
    cmp     dword [rel g_no_b1_qmd_trim], 0
    je      .t1_b8_lmh_start
    EMIT_Q  k_rmsnorm_batch_f16_q38, 1, 1, 256, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    mov     [rdx + 0x168], rcx
    mov     r8, [rel q38_gpu_out_norm + GSLOT_VA]
    mov     [rdx + 0x170], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8
    mov     rdi, rax
    mov     esi, PT_GRID_X_B
    call    add_patch

.t1_b8_lmh_start:
    mov     dword [rsp + 56], 0
.t1_b8_lmh_hg:
    EMIT_Q  k_lmhead_b8_hmma_i8g64_8w_sm70, Q19_LM_VER_GRID, 1, 256, 64, 0x2a00
    mov     ebx, [rsp + 56]
    lea     rcx, [rel g_b8_lmh_qmd]
    mov     [rcx + rbx*8], rax
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8
    mov     r8, rbx
    shl     r8, 4
    lea     r9, [rel q38_gpu_lmhead]
    mov     r8, [r9 + r8 + GSLOT_VA]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x170], r8
    mov     qword [rdx + 0x178], 0
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x180], r8
    mov     qword [rdx + 0x188], 0
    mov     dword [rdx + 0x190], VOCAB_HALF
    imul    r8d, ebx, VOCAB_HALF
    mov     [rdx + 0x194], r8d
    mov     dword [rdx + 0x198], Q19_LM_VER_GRID
    mov     dword [rdx + 0x19c], 1
    mov     dword [rdx + 0x1a0], 1
    mov     qword [rdx + 0x1a8], 0
    mov     qword [rdx + 0x1b0], 0
    mov     dword [rdx + 0x1b8], 0

    EMIT_Q  k_argmax_b8_reduce_sm70, 1, 1, 256, 32, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, CTRL_OUT_OFF
    cmp     dword [rsp + 56], 0
    je      .t1_b8_am_dst
    add     r8, (CTRL_OUT_TP1_OFF - CTRL_OUT_OFF)
.t1_b8_am_dst:
    mov     [rdx + 0x168], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x170], r8
    mov     dword [rdx + 0x178], Q19_LM_VER_GRID
    mov     dword [rdx + 0x17c], 1
    push    rax
    mov     rdi, rax
    mov     esi, PT_GRID_X_B
    call    add_patch
    pop     rax

    cmp     dword [rel g_b8_host_remap_active], 0
    jne     .t1_b8_lmh_nxt
    cmp     qword [rel st_gpu_perm_lut + GSLOT_VA], 0
    je      .t1_b8_lmh_nxt
    EMIT_Q  k_frspec_remap_top16_sm70, 1, 1, 128, 32, 0
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, CTRL_OUT_OFF
    cmp     dword [rsp + 56], 0
    je      .t1_b8_rm_dst
    add     r8, (CTRL_OUT_TP1_OFF - CTRL_OUT_OFF)
.t1_b8_rm_dst:
    mov     [rdx + 0x160], r8
    mov     [rdx + 0x168], r8
    mov     r8, [rel st_gpu_perm_lut + GSLOT_VA]
    mov     [rdx + 0x170], r8
    mov     dword [rdx + 0x178], 8
    mov     dword [rdx + 0x17c], 8
    mov     dword [rdx + 0x180], 4
    mov     dword [rdx + 0x184], VOCAB_SIZE
.t1_b8_lmh_nxt:
    inc     dword [rsp + 56]
    cmp     dword [rsp + 56], 2
    jb      .t1_b8_lmh_hg

    ; Wire Decode final QMD RELEASE0 -> CTRL_SEM_OFF
    mov     rcx, [r12 + G_CTRL_VA]
    add     rcx, CTRL_SEM_OFF
    or      dword [rax + 4*4], QMD_DW4_REL0_EN
    mov     [rax + QMD_REL0_ADDR_LO_OFF], ecx
    shr     rcx, 32
    and     ecx, 0xff
%ifdef PROFILE_QMD
    or      ecx, QMD_REL0_STRUCT_4W
%else
    or      ecx, QMD_REL0_STRUCT_1W
%endif
    mov     [rax + QMD_REL0_ADDR_HI_OFF], ecx

    ; Pre-build static B<=8 Compute Pushbuffer at CTRL_PB_B8_OFF
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, CTRL_PB_B8_OFF
    mov     dword [r8 + 0],  NVM_HDR(1, NVC3C0_INV_SHADER_CACHES_NO_WFI, 1)
    mov     dword [r8 + 4],  NVC3C0_INV_ALL_CACHES_VAL
    mov     dword [r8 + 8],  NVM_HDR(1, NVC3C0_INVALIDATE_SKED_CACHES, 1)
    mov     dword [r8 + 12], 0
    mov     dword [r8 + 16], NVM_HDR(1, NVC3C0_SEND_PCAS_A, 1)
    mov     rax, [r12 + G_B8_FIRST_QMD]
    shr     rax, 8
    mov     [r8 + 20], eax
    mov     dword [r8 + 24], NVM_HDR(1, NVC3C0_SEND_SIGNALING_PCAS_B, 1)
    mov     dword [r8 + 28], NVC3C0_PCAS_INVALIDATE_SCHEDULE

    mfence
    mov     r10, [r12 + G_B8_LAST_QMD]
    mov     eax, [r10 + QMD_REL0_PAYLOAD_OFF]
    lfence

    cmp     dword [r12 + G_NQMD], MAX_QMDS
    ja      .t1_fail
    cmp     dword [r12 + G_NPATCH], 2048
    ja      .t1_fail
    cmp     dword [r12 + G_B8_NPATCH], 2048
    ja      .t1_fail

    mov     dword [rel g_building_b8], 0
    xor     eax, eax
    jmp     .t1_ret
.t1_fail:
    mov     dword [rel g_building_b8], 0
    mov     rax, -1
.t1_ret:
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
