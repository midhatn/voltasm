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

; Helper: tp1_tap_offset(edi = layer 0..63) -> eax = byte offset in [B, 25600] f32 tap row, or -1
;   All 5 DFlash2 tap layers {5, 19, 33, 47, 61} live contiguously (stride = 102,400 B/tok)
;   inside G_DF2_AUX_VA + DF2_TAP_OFF (256 * 102,400 = 25.0 MiB exact, zero L33 split copy!).
tp1_tap_offset:
    cmp     edi, 5
    je      .tto_0
    cmp     edi, 19
    je      .tto_1
    cmp     edi, 33
    je      .tto_2
    cmp     edi, 47
    je      .tto_3
    cmp     edi, 61
    je      .tto_4
    mov     eax, -1
    ret
.tto_0:
    xor     eax, eax
    ret
.tto_1:
    mov     eax, 20480
    ret
.tto_2:
    mov     eax, 40960
    ret
.tto_3:
    mov     eax, 61440
    ret
.tto_4:
    mov     eax, 81920
    ret

%ifndef TP1_FULLWIDTH_LEGACY
; Helper: tp1_upload_gdn_descs(edi = is_spec [0|1], r12 = &g_dev[0])
;   Populates 48 * 2 * 128 B = 12,288 B dual-half GDN descriptor table inside
;   g_zero_stage + 0x100000, DMAs it once to g_tp1_scratch_va +
;   TP1_GDN_DESC_{B8|SPEC}_OFF (+0 B VRAM delta!), and re-zeroes staging!
;   16-byte System V stack alignment preserved at gpu_dma_copy.
tp1_upload_gdn_descs:
    push    rbx
    push    rbp
    push    r14
    push    r15
    sub     rsp, 8                              ; 4 pushes + ret + 8 = 48 B (16B aligned!)
    mov     ebp, edi                            ; ebp = is_spec (0 or 1)
    mov     rbx, [rel g_zero_stage]
    add     rbx, 0x100000                       ; dst staging ptr (12 KiB)
    xor     r14d, r14d                          ; layer = 0..63
    xor     r15d, r15d                          ; gdn_idx = 0..47
.t1gd_lay:
    mov     eax, r14d
    and     eax, 3
    cmp     eax, 3
    je      .t1gd_nxt_lay
    xor     edi, edi                            ; hg = 0, 1
.t1gd_hg:
    mov     rax, r15
    shl     rax, 8                              ; gdn_idx * 256
    mov     edx, edi
    shl     edx, 7                              ; hg * 128
    add     rax, rdx
    lea     rsi, [rbx + rax]                    ; rsi = &desc[gdn_idx][hg][0]

    ; Slot pointer for (hg, r14d) -> rcx
    call    tp1_layer_slots                     ; preserves rbx, rbp, r12, r14, r15, rsi, rdi!

    ; Half-specific G_ACT_VA offset = hg * TP1_DUAL_ACT_STRIDE -> r11
    xor     r11d, r11d
    test    edi, edi
    jz      .t1gd_off_ok
    mov     r11d, TP1_DUAL_ACT_STRIDE
.t1gd_off_ok:
    mov     r9, [r12 + G_ACT_VA]
    add     r9, r11
    lea     r8, [r9 + ACT_BUFY_OFF]
    mov     [rsi + 0x00], r8                    ; out_f16_va
    lea     r8, [r9 + ACT_BUFA_OFF]
    mov     [rsi + 0x08], r8                    ; qkv_in_va
    lea     r8, [r9 + ACT_BUFC_OFF]
    mov     [rsi + 0x10], r8                    ; z_f32_va
    mov     r8, [rcx + SL_GDN_ALPHA*GSLOT_SIZE + GSLOT_VA]
    mov     [rsi + 0x18], r8                    ; w_alpha_f16_va
    mov     r8, [rcx + SL_GDN_BETA*GSLOT_SIZE + GSLOT_VA]
    mov     [rsi + 0x20], r8                    ; w_beta_f16_va
    mov     r8, [rcx + SL_GDN_CONV*GSLOT_SIZE + GSLOT_VA]
    mov     [rsi + 0x28], r8                    ; conv_w_t_va
    mov     r8, [rcx + SL_GDN_A*GSLOT_SIZE + GSLOT_VA]
    mov     [rsi + 0x30], r8                    ; acoef_va
    mov     r8, [rcx + SL_GDN_DT*GSLOT_SIZE + GSLOT_VA]
    mov     [rsi + 0x38], r8                    ; dt_va
    mov     r8, [rcx + SL_GDN_NORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rsi + 0x40], r8                    ; ssm_norm_va

    call    tp1_st_base                         ; r8 = st_base(hg)
    mov     r10, r15
    imul    r10, ST_CONV_LAYER
    add     r10, r8
    mov     [rsi + 0x48], r10                   ; conv_st0_va

    add     r10, ST_CONV1_OFF                   ; normal: conv_st1_va
    xor     rax, rax                            ; normal: kv_post_va = 0
    xor     rdx, rdx                            ; normal: gb_log_va  = 0
    test    ebp, ebp
    jz      .t1gd_md_ok
    mov     r10, r15
    imul    r10, MECHD_LAYER_STRIDE
    test    edi, edi
    jnz     .t1gd_md1
    add     r10, [r12 + G_DF2_AUX_VA]
    add     r10, DF2_MECHD_OFF
    jmp     .t1gd_md_set
.t1gd_md1:
    add     r10, [rel g_tp1_df2_aux_va]
    add     r10, TP1_DF2_MECHD1_OFF
.t1gd_md_set:
    lea     rax, [r10 + MECHD_KVPOST_OFF]       ; Mech-D: kv_post_va
    lea     rdx, [r10 + MECHD_GBLOG_OFF]        ; Mech-D: gb_log_va
    add     r10, MECHD_CONVH_OFF                ; Mech-D: conv_hist_va
.t1gd_md_ok:
    mov     [rsi + 0x50], r10                   ; conv_st1_or_hist_va
    mov     r10, r15
    imul    r10, ST_SSM_LAYER
    add     r8, r10
    add     r8, ST_SSM_OFF
    mov     [rsi + 0x58], r8                    ; ssm_state_va
    lea     r8, [r9 + ACT_BUFB_OFF]
    mov     [rsi + 0x60], r8                    ; qk_buf_va
    mov     r8, [r12 + G_ACT_VA]
    add     r8, ACT_Q23_GDN_SYNC_OFF
    test    edi, edi
    jz      .t1gd_sy_ok
    mov     r8, [rel g_tp1_scratch_va]
    add     r8, TP1_GDN_SYNC1_OFF
.t1gd_sy_ok:
    mov     [rsi + 0x68], r8                    ; sync_va
    mov     [rsi + 0x70], rax                   ; kv_post_va
    mov     [rsi + 0x78], rdx                   ; gb_log_va

    inc     edi
    cmp     edi, 2
    jb      .t1gd_hg
    inc     r15d
.t1gd_nxt_lay:
    inc     r14d
    cmp     r14d, 64
    jl      .t1gd_lay

    sfence
    mov     rdi, [rel g_tp1_scratch_va]
    add     rdi, TP1_GDN_DESC_B8_OFF
    test    ebp, ebp
    jz      .t1gd_dma
    add     rdi, (TP1_GDN_DESC_SPEC_OFF - TP1_GDN_DESC_B8_OFF)
.t1gd_dma:
    mov     rsi, rbx
    mov     edx, (48 * 256)
    call    gpu_dma_copy
    ; Re-zero staging buffer so g_zero_stage remains pristine
    cld
    mov     rdi, rbx
    xor     eax, eax
    mov     ecx, (48 * 256) / 8
    rep     stosq
    sfence
    add     rsp, 8
    pop     r15
    pop     r14
    pop     rbp
    pop     rbx
    ret
%endif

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

    ; ---------- Local Residual #2 (L0..L62 fused w/ next attn_norm + optional DFlash2 tap; L63 FP32 last_only) ----------
    cmp     r14d, 63
    je      .t1_pf_ar2_l63
    cmp     dword [rel df2_enabled], 0
    je      .t1_pf_ar2_notap
    mov     edi, r14d
    call    tp1_tap_offset
    test    eax, eax
    js      .t1_pf_ar2_notap
    ; Tap layer {5, 19, 33, 47, 61}: reuse k_nvlink_ar_f16_res_rmsnorm_b8_sm70 with my_flag_va=0
    ; (skips NVLink barrier/spin completely, 0-ULP FP32 reduction, writes contiguous [B, 25600] tap!)
    push    rax
    EMIT_Q  k_nvlink_ar_f16_res_rmsnorm_b8_sm70, 1, 1, 512, 48, 0x400
    pop     r10                                 ; tap byte offset (0, 20480, 40960, 61440, 81920)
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
    mov     qword [rdx + 0x190], 0              ; my_flag_va = 0 (skip NVLink sync!)
    mov     qword [rdx + 0x198], 0              ; peer_flag_va = 0
    mov     qword [rdx + 0x1a0], 0
    mov     dword [rdx + 0x1a8], 0
    mov     r8, [r12 + G_DF2_AUX_VA]
    add     r8, DF2_TAP_OFF
    add     r8, r10
    mov     [rdx + 0x1b0], r8                   ; tap_dst_va
    mov     dword [rdx + 0x1b8], 1              ; tap_mode = 1 (all 5120 floats)
    mov     dword [rdx + 0x1bc], 102400         ; tap_stride_b = 25600 * 4 B/tok
    mov     rdi, rax
    mov     esi, PT_GRID_X_B
    call    add_patch
    jmp     .t1_pf_ar2_dn
.t1_pf_ar2_notap:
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

    ; ==================== 2. DECODE B<=8 & SPEC VERIFY B<=8 GRAPHS ====================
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
.t1_b8_mode_lp:
    mov     eax, [r12 + G_NQMD]
    mov     [r12 + G_CUR_GSTART], eax
    cmp     dword [rel g_building_b8], 1
    jne     .t1_b8_clr_spec
    mov     dword [r12 + G_B8_NQMD], 0
    mov     dword [r12 + G_B8_NPATCH], 0
    jmp     .t1_b8_clr_dn
.t1_b8_clr_spec:
    mov     dword [r12 + G_SPEC_NQMD], 0
    mov     dword [r12 + G_SPEC_NPATCH], 0
.t1_b8_clr_dn:
%ifndef TP1_FULLWIDTH_LEGACY
    xor     edi, edi
    cmp     dword [rel g_building_b8], 2
    sete    dil
    call    tp1_upload_gdn_descs
%endif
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
    cmp     dword [rel g_building_b8], 1
    jne     .t1_b8_l0n_nosave
    mov     [r12 + G_B8_L0_NORM_QMD], rax
.t1_b8_l0n_nosave:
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

    ; ---------- Decode B<=8 GDN Layer (Dual-Pointer Full-Width or legacy hg=0,1) ----------
%ifndef TP1_FULLWIDTH_LEGACY
    xor     edi, edi
    call    tp1_layer_slots
    mov     [rsp + 16], rcx                     ; slots0
    mov     edi, 1
    call    tp1_layer_slots
    mov     [rsp + 24], rcx                     ; slots1
    mov     rax, [rsp + 16]
    mov     edx, [rax + SL_GDN_QKV*GSLOT_SIZE  + GSLOT_QTYPE]
    cmp     edx, [rax + SL_GDN_GATE*GSLOT_SIZE + GSLOT_QTYPE]
    jne     .t1_b8_gdn_seq
    cmp     edx, [rcx + SL_GDN_QKV*GSLOT_SIZE  + GSLOT_QTYPE]
    jne     .t1_b8_gdn_seq
    cmp     edx, [rcx + SL_GDN_GATE*GSLOT_SIZE + GSLOT_QTYPE]
    jne     .t1_b8_gdn_seq
    cmp     dword [rax + SL_GDN_OUT*GSLOT_SIZE + GSLOT_QTYPE], QT_I8G64_RD32
    jne     .t1_b8_gdn_seq
    cmp     dword [rcx + SL_GDN_OUT*GSLOT_SIZE + GSLOT_QTYPE], QT_I8G64_RD32
    jne     .t1_b8_gdn_seq
    cmp     edx, QT_VFP6_RD32
    je      .t1_b8_gdn_dual_vfp6
%ifndef I3G128_V2_LEGACY
    cmp     edx, QT_I3G128_RD32
    jne     .t1_b8_gdn_seq
    EMIT_Q  k_gemv_bn8_i3g128_bm32_multi_dual_sm70, 256, 2, 256, 64, 0x2400
    jmp     .t1_b8_gdn_dual_qcb
%else
    jmp     .t1_b8_gdn_seq
%endif
.t1_b8_gdn_dual_vfp6:
    EMIT_Q  k_gemv_bn8_vfp6_bm32_multi_dual_sm70, 256, 2, 256, 64, 0x2400
.t1_b8_gdn_dual_qcb:
    mov     rcx, [r12 + G_ACT_VA]
    mov     r9,  [rsp + 16]                     ; slots0
    mov     r10, [rsp + 24]                     ; slots1
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x160], r8                   ; Y0a
    mov     r8, [r9 + SL_GDN_QKV*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x168], r8                   ; W0a
    mov     r8, [rel g_tp1_scratch_va]
    add     r8, TP1_XNORM_OFF
    mov     [rdx + 0x170], r8                   ; shared read-only X_norm
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8                   ; state_va
    mov     dword [rdx + 0x180], 8192
    mov     dword [rdx + 0x184], 5120
    mov     dword [rdx + 0x188], 5120
    mov     dword [rdx + 0x18c], 0
    mov     dword [rdx + 0x190], 160
    mov     dword [rdx + 0x194], 0
    mov     dword [rdx + 0x198], 1
    mov     r8, [r9 + SL_GDN_GATE*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1a0], r8                   ; W1a
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x1a8], r8                   ; Y1a
    mov     dword [rdx + 0x1b0], 3072
    mov     dword [rdx + 0x1b4], 0
    mov     qword [rdx + 0x1b8], 0
    mov     qword [rdx + 0x1c0], 0
    lea     r8, [rcx + ACT_BUFA_OFF + TP1_DUAL_ACT_STRIDE]
    mov     [rdx + 0x1c8], r8                   ; Y0b
    mov     r8, [r10 + SL_GDN_QKV*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1d0], r8                   ; W0b
    mov     r8, [r10 + SL_GDN_GATE*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1d8], r8                   ; W1b
    lea     r8, [rcx + ACT_BUFC_OFF + TP1_DUAL_ACT_STRIDE]
    mov     [rdx + 0x1e0], r8                   ; Y1b
    mov     qword [rdx + 0x1e8], 0
    mov     qword [rdx + 0x1f0], 0
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_b8_gdn_dual_p1
    mov     edi, 3
    call    mark_prof
    mov     edi, 5
    call    mark_prof
.t1_b8_gdn_dual_p1:
%endif

    ; QMD 2: Dual-half 48-V-head fused GDN decode (grid=(96,2) = 192 CTAs << 320 cap!)
    EMIT_Q  k_gdn_decode_fused_b8_dual_sm70, 96, 2, 256, 64, 0x2C00
    mov     r8, [rel g_tp1_scratch_va]
    add     r8, TP1_GDN_DESC_B8_OFF
    cmp     dword [rel g_building_b8], 2
    jne     .t1_b8_gdn_desc_ok
    add     r8, (TP1_GDN_DESC_SPEC_OFF - TP1_GDN_DESC_B8_OFF)
.t1_b8_gdn_desc_ok:
    mov     r9, r15
    shl     r9, 8                               ; gdn_idx * 256
    add     r8, r9
    mov     [rdx + 0x160], r8                   ; desc_va[gdn_idx]
    mov     r8, [rel g_tp1_scratch_va]
    add     r8, TP1_XNORM_OFF
    mov     [rdx + 0x168], r8                   ; shared x_f16_va
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x170], r8                   ; state_va
    mov     [rdx + 0x178], r15d                 ; gdn_layer_id
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_b8_gdn_dual_p2
    mov     edi, 6
    call    mark_prof
    mov     edi, 7
    call    mark_prof
    mov     edi, 8
    call    mark_prof
    mov     edi, 9
    call    mark_prof
.t1_b8_gdn_dual_p2:
%endif

    ; QMD 3: Dual-half 16w gdn_out -> TP1_PART0_OFF & TP1_PART1_OFF (grid=(160,2) = 320 CTAs!)
    EMIT_Q  k_gemv_bn8_i8g64_16w_dual_sm70, 160, 2, 512, 64, 0x4800
    mov     r9,  [rsp + 16]                     ; slots0
    mov     r10, [rsp + 24]                     ; slots1
    mov     rcx, [r12 + G_ACT_VA]
    mov     r11, [rel g_tp1_scratch_va]
    lea     r8, [r11 + TP1_PART0_OFF]
    mov     [rdx + 0x160], r8                   ; out0_va
    mov     r8, [r9 + SL_GDN_OUT*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x168], r8                   ; w0_va
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x170], r8                   ; x0_va
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8                   ; state_va
    mov     dword [rdx + 0x180], 5120
    mov     dword [rdx + 0x184], 3072
    mov     dword [rdx + 0x188], 5120
    mov     dword [rdx + 0x18c], 2              ; FP16 partial (0-ULP parity vs TP=2!)
    mov     dword [rdx + 0x190], 1
    mov     dword [rdx + 0x194], 0
    mov     dword [rdx + 0x198], 1
    lea     r8, [r11 + TP1_PART1_OFF]
    mov     [rdx + 0x1a0], r8                   ; out1_va
    mov     r8, [r10 + SL_GDN_OUT*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1a8], r8                   ; w1_va
    lea     r8, [rcx + ACT_BUFY_OFF + TP1_DUAL_ACT_STRIDE]
    mov     [rdx + 0x1b0], r8                   ; x1_va
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_b8_gdn_dual_p3
    mov     edi, 11
    call    mark_prof
.t1_b8_gdn_dual_p3:
%endif
    inc     r15d
    jmp     .t1_b8_after_seq
.t1_b8_gdn_seq:
%endif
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
%ifdef I3G128_V2_LEGACY
    EMIT_Q  k_gemv_bn8_i3g128_bm32_multi_sm70, 256, 1, 256, 64, 0x2400
%else
    EMIT_Q  k_gemv_bn8_i3g128_bm32_multi_v2_sm70, 256, 1, 256, 64, 0x2400
%endif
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
    mov     [rdx + 0x1b0], r9                   ; conv_st0_va
    add     r9, ST_CONV1_OFF                    ; normal: conv_st1_va
    xor     r10d, r10d                          ; normal: kv_post_va = 0
    xor     r11d, r11d                          ; normal: gb_log_va  = 0
    cmp     dword [rel g_building_b8], 2
    jne     .t1_b8_gdn_norm
    mov     r9, r15
    imul    r9, MECHD_LAYER_STRIDE
    cmp     dword [rsp + 56], 0
    jne     .t1_b8_gdn_md1
    add     r9, [r12 + G_DF2_AUX_VA]
    add     r9, DF2_MECHD_OFF
    jmp     .t1_b8_gdn_md_set
.t1_b8_gdn_md1:
    add     r9, [rel g_tp1_df2_aux_va]
    add     r9, TP1_DF2_MECHD1_OFF
.t1_b8_gdn_md_set:
    lea     r10, [r9 + MECHD_KVPOST_OFF]        ; Mech-D: kv_post_va
    lea     r11, [r9 + MECHD_GBLOG_OFF]         ; Mech-D: gb_log_va
    add     r9, MECHD_CONVH_OFF                 ; Mech-D: conv_hist_va
.t1_b8_gdn_norm:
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
    mov     [rdx + 0x1e0], r10
    mov     [rdx + 0x1e8], r11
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

    ; ---------- Decode B<=8 Full Attention Layer (Dual QKV + Core + Dual O, or legacy hg=0,1) ----------
.t1_b8_att_start:
    mov     dword [rsp + 60], 0                 ; att_dual_active = 0
    mov     qword [rsp + 48], 0                 ; act_half_off = 0
%ifndef TP1_FULLWIDTH_LEGACY
    xor     edi, edi
    call    tp1_layer_slots
    mov     [rsp + 16], rcx                     ; slots0
    mov     edi, 1
    call    tp1_layer_slots
    mov     [rsp + 24], rcx                     ; slots1
    mov     rax, [rsp + 16]
    mov     edx, [rax + SL_ATT_Q*GSLOT_SIZE + GSLOT_QTYPE]
    cmp     edx, [rax + SL_ATT_K*GSLOT_SIZE + GSLOT_QTYPE]
    jne     .t1_b8_att_seq_init
    cmp     edx, [rax + SL_ATT_V*GSLOT_SIZE + GSLOT_QTYPE]
    jne     .t1_b8_att_seq_init
    cmp     edx, [rcx + SL_ATT_Q*GSLOT_SIZE + GSLOT_QTYPE]
    jne     .t1_b8_att_seq_init
    cmp     edx, [rcx + SL_ATT_K*GSLOT_SIZE + GSLOT_QTYPE]
    jne     .t1_b8_att_seq_init
    cmp     edx, [rcx + SL_ATT_V*GSLOT_SIZE + GSLOT_QTYPE]
    jne     .t1_b8_att_seq_init
    cmp     dword [rax + SL_ATT_O*GSLOT_SIZE + GSLOT_QTYPE], QT_I8G64_RD32
    jne     .t1_b8_att_seq_init
    cmp     dword [rcx + SL_ATT_O*GSLOT_SIZE + GSLOT_QTYPE], QT_I8G64_RD32
    jne     .t1_b8_att_seq_init
    cmp     edx, QT_VFP6_RD32
    je      .t1_b8_att_dual_vfp6
%ifndef I3G128_V2_LEGACY
    cmp     edx, QT_I3G128_RD32
    jne     .t1_b8_att_seq_init
    EMIT_Q  k_gemv_bn8_i3g128_bm32_multi_dual_sm70, 224, 2, 256, 64, 0x2400
    jmp     .t1_b8_att_dual_qcb
%else
    jmp     .t1_b8_att_seq_init
%endif
.t1_b8_att_dual_vfp6:
    EMIT_Q  k_gemv_bn8_vfp6_bm32_multi_dual_sm70, 224, 2, 256, 64, 0x2400
.t1_b8_att_dual_qcb:
    mov     rcx, [r12 + G_ACT_VA]
    mov     r9,  [rsp + 16]                     ; slots0
    mov     r10, [rsp + 24]                     ; slots1
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x160], r8                   ; Y0a = Q0
    mov     r8, [r9 + SL_ATT_Q*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x168], r8                   ; W0a
    mov     r8, [rel g_tp1_scratch_va]
    add     r8, TP1_XNORM_OFF
    mov     [rdx + 0x170], r8                   ; shared read-only X_norm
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
    mov     [rdx + 0x1a0], r8                   ; W1a
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x1a8], r8                   ; Y1a = K0
    mov     dword [rdx + 0x1b0], 512
    mov     dword [rdx + 0x1b4], 512
    mov     r8, [r9 + SL_ATT_V*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1b8], r8                   ; W2a
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x1c0], r8                   ; Y2a = V0
    lea     r8, [rcx + ACT_BUFA_OFF + TP1_DUAL_ACT_STRIDE]
    mov     [rdx + 0x1c8], r8                   ; Y0b = Q1
    mov     r8, [r10 + SL_ATT_Q*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1d0], r8                   ; W0b
    mov     r8, [r10 + SL_ATT_K*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1d8], r8                   ; W1b
    lea     r8, [rcx + ACT_BUFC_OFF + TP1_DUAL_ACT_STRIDE]
    mov     [rdx + 0x1e0], r8                   ; Y1b = K1
    mov     r8, [r10 + SL_ATT_V*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1e8], r8                   ; W2b
    lea     r8, [rcx + ACT_BUFY_OFF + TP1_DUAL_ACT_STRIDE]
    mov     [rdx + 0x1f0], r8                   ; Y2b = V1
%ifdef PROFILE_QMD
    cmp     r14d, 3
    jne     .t1_b8_att_dual_p1
    mov     edi, 21
    call    mark_prof
    mov     edi, 22
    call    mark_prof
.t1_b8_att_dual_p1:
%endif
    mov     dword [rsp + 60], 1                 ; att_dual_active = 1
.t1_b8_att_seq_init:
%endif
    mov     dword [rsp + 56], 0
.t1_b8_att_hg:
    mov     edi, [rsp + 56]
    call    tp1_layer_slots
    mov     [rsp + 8], rcx
    xor     eax, eax
    cmp     dword [rsp + 60], 0
    je      .t1_b8_att_hoff_ok
    cmp     dword [rsp + 56], 0
    je      .t1_b8_att_hoff_ok
    mov     eax, TP1_DUAL_ACT_STRIDE
.t1_b8_att_hoff_ok:
    mov     [rsp + 48], rax
    cmp     dword [rsp + 60], 0
    jne     .t1_b8_aq_dn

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
%ifdef I3G128_V2_LEGACY
    EMIT_Q  k_gemv_bn8_i3g128_bm32_multi_sm70, 224, 1, 256, 64, 0x2400
%else
    EMIT_Q  k_gemv_bn8_i3g128_bm32_multi_v2_sm70, 224, 1, 256, 64, 0x2400
%endif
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
    mov     r10, [rsp + 48]
    lea     r8, [rcx + ACT_BUFA_OFF]
    add     r8, r10
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFC_OFF]
    add     r8, r10
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_BUFY_OFF]
    add     r8, r10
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
    mov     r10, [rsp + 48]
    lea     r8, [rcx + ACT_XF16_OFF]
    add     r8, r10
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_BUFA_OFF]
    add     r8, r10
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
    mov     r10, [rsp + 48]
    lea     r8, [rcx + ACT_BUFC_OFF]
    add     r8, r10
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFY_OFF]
    add     r8, r10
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
    add     r8, [rsp + 48]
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
    mov     r10, [rsp + 48]
    lea     r8, [rcx + ACT_BUFA_OFF]
    add     r8, r10
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFC_OFF]
    add     r8, r10
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_BUFY_OFF]
    add     r8, r10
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
    mov     r10, [rsp + 48]
    lea     r8, [rcx + ACT_BUFC_OFF]
    add     r8, r10
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFY_OFF]
    add     r8, r10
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
    mov     r10, [rsp + 48]
    lea     r8, [rcx + ACT_XF16_OFF]
    add     r8, r10
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_BUFA_OFF]
    add     r8, r10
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
    mov     r10, [rsp + 48]
    lea     r8, [rcx + ACT_BUFA_OFF]
    add     r8, r10
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFC_OFF]
    add     r8, r10
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_BUFY_OFF]
    add     r8, r10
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
    mov     r10, [rsp + 56]                     ; act_half_off shifted +8 by push rax!
    lea     r8, [rcx + ACT_BUFC_OFF]
    add     r8, r10
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFY_OFF]
    add     r8, r10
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
    mov     r10, [rsp + 48]
    lea     r8, [rcx + ACT_XF16_OFF]
    add     r8, r10
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_BUFA_OFF]
    add     r8, r10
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
    cmp     dword [rsp + 60], 0
    jne     .t1_b8_att_nxt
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

.t1_b8_att_nxt:
    inc     dword [rsp + 56]
    cmp     dword [rsp + 56], 2
    jb      .t1_b8_att_hg
%ifndef TP1_FULLWIDTH_LEGACY
    cmp     dword [rsp + 60], 0
    je      .t1_b8_att_done_all
    EMIT_Q  k_gemv_bn8_i8g64_16w_dual_sm70, 160, 2, 512, 64, 0x4800
    mov     r9,  [rsp + 16]                     ; slots0
    mov     r10, [rsp + 24]                     ; slots1
    mov     rcx, [r12 + G_ACT_VA]
    mov     r11, [rel g_tp1_scratch_va]
    lea     r8, [r11 + TP1_PART0_OFF]
    mov     [rdx + 0x160], r8                   ; out0_va
    mov     r8, [r9 + SL_ATT_O*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x168], r8                   ; w0_va
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x170], r8                   ; x0_va
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], 5120
    mov     dword [rdx + 0x184], 3072
    mov     dword [rdx + 0x188], 5120
    mov     dword [rdx + 0x18c], 2              ; FP16 partial
    mov     dword [rdx + 0x190], 1
    mov     dword [rdx + 0x194], 0
    mov     dword [rdx + 0x198], 1
    lea     r8, [r11 + TP1_PART1_OFF]
    mov     [rdx + 0x1a0], r8                   ; out1_va
    mov     r8, [r10 + SL_ATT_O*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1a8], r8                   ; w1_va
    lea     r8, [rcx + ACT_XF16_OFF + TP1_DUAL_ACT_STRIDE]
    mov     [rdx + 0x1b0], r8                   ; x1_va
%ifdef PROFILE_QMD
    cmp     r14d, 3
    jne     .t1_b8_att_done_all
    mov     edi, 26
    call    mark_prof
%endif
.t1_b8_att_done_all:
%endif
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

    ; ---------- Decode B<=8 Dense SwiGLU FFN (Dual-Pointer Full-Width or legacy hg=0,1) ----------
%ifndef TP1_FULLWIDTH_LEGACY
    xor     edi, edi
    call    tp1_layer_slots
    mov     [rsp + 16], rcx                     ; slots0
    mov     edi, 1
    call    tp1_layer_slots
    mov     [rsp + 24], rcx                     ; slots1
    mov     rax, [rsp + 16]
    mov     edx, [rax + SL_FFN_GATE*GSLOT_SIZE + GSLOT_QTYPE]
    cmp     edx, [rax + SL_FFN_UP*GSLOT_SIZE   + GSLOT_QTYPE]
    jne     .t1_b8_ffn_seq
    cmp     edx, [rcx + SL_FFN_GATE*GSLOT_SIZE + GSLOT_QTYPE]
    jne     .t1_b8_ffn_seq
    cmp     edx, [rcx + SL_FFN_UP*GSLOT_SIZE   + GSLOT_QTYPE]
    jne     .t1_b8_ffn_seq
    mov     esi, [rax + SL_FFN_DOWN*GSLOT_SIZE + GSLOT_QTYPE]
    cmp     esi, [rcx + SL_FFN_DOWN*GSLOT_SIZE + GSLOT_QTYPE]
    jne     .t1_b8_ffn_seq
    ; Check down qtype supported in dual mode
    cmp     esi, QT_VFP6_RD32
    je      .t1_b8_ffn_dq_ok
%ifndef I3G128_V2_LEGACY
    cmp     esi, QT_I3G128_RD32
    je      .t1_b8_ffn_dq_ok
%endif
    jmp     .t1_b8_ffn_seq
.t1_b8_ffn_dq_ok:
    mov     [rsp + 44], esi                     ; down_qt
    cmp     edx, QT_VFP6_RD32
    je      .t1_b8_ffn_dual_vfp6
%ifndef I3G128_V2_LEGACY
    cmp     edx, QT_I3G128_RD32
    jne     .t1_b8_ffn_seq
    EMIT_Q  k_gemv_bn8_ffn_swiglu_i3g128_dual_sm70, (FFN_LOCAL / 16), 2, 256, 64, 0x2400
    jmp     .t1_b8_ffn_dual_scb
%else
    jmp     .t1_b8_ffn_seq
%endif
.t1_b8_ffn_dual_vfp6:
    EMIT_Q  k_gemv_bn8_ffn_swiglu_vfp6_dual_sm70, (FFN_LOCAL / 16), 2, 256, 64, 0x2400
.t1_b8_ffn_dual_scb:
    mov     rcx, [r12 + G_ACT_VA]
    mov     r9,  [rsp + 16]                     ; slots0
    mov     r10, [rsp + 24]                     ; slots1
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x160], r8                   ; out0_va
    mov     r8, [r9 + SL_FFN_GATE*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x168], r8                   ; w0a_va
    mov     r8, [rel g_tp1_scratch_va]
    add     r8, TP1_XNORM_OFF
    mov     [rdx + 0x170], r8                   ; shared read-only X_norm
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], FFN_LOCAL
    mov     dword [rdx + 0x184], DIM
    mov     dword [rdx + 0x188], 0
    mov     dword [rdx + 0x198], 1
    mov     r8, [r9 + SL_FFN_UP*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1a0], r8                   ; w1a_va
    lea     r8, [rcx + ACT_BUFA_OFF + TP1_DUAL_ACT_STRIDE]
    mov     [rdx + 0x1a8], r8                   ; out1_va
    mov     r8, [r10 + SL_FFN_GATE*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1b0], r8                   ; w0b_va
    mov     r8, [r10 + SL_FFN_UP*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1b8], r8                   ; w1b_va
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_b8_ffn_dual_p1
    mov     edi, 15
    call    mark_prof
    mov     edi, 30
    call    mark_prof
    mov     edi, 16
    call    mark_prof
.t1_b8_ffn_dual_p1:
%endif

    ; QMD 2: Dual-half ffn_down -> TP1_PART0_OFF & TP1_PART1_OFF (L0..62 FP16, L63 FP32!)
    cmp     dword [rsp + 44], QT_VFP6_RD32
    je      .t1_b8_fd_dual_vfp6
    EMIT_Q  k_gemv_bn8_i3g128_16w_dual_sm70, 160, 2, 512, 64, 0x4800
    jmp     .t1_b8_fd_dual_cb
.t1_b8_fd_dual_vfp6:
    EMIT_Q  k_gemv_bn8_vfp6_db_dual_sm70, 160, 2, 256, 64, 0x2400
.t1_b8_fd_dual_cb:
    mov     r9,  [rsp + 16]                     ; slots0
    mov     r10, [rsp + 24]                     ; slots1
    mov     rcx, [r12 + G_ACT_VA]
    mov     r11, [rel g_tp1_scratch_va]
    lea     r8, [r11 + TP1_PART0_OFF]
    mov     [rdx + 0x160], r8                   ; out0_va
    mov     r8, [r9 + SL_FFN_DOWN*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x168], r8                   ; w0_va
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x170], r8                   ; x0_va
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], DIM
    mov     dword [rdx + 0x184], FFN_LOCAL
    mov     dword [rdx + 0x188], DIM
    mov     eax, 2
    cmp     r14d, 63
    jne     .t1_b8_fd_dual_fl
    xor     eax, eax
.t1_b8_fd_dual_fl:
    mov     [rdx + 0x18c], eax                  ; out_flag (2=FP16 L0..62, 0=FP32 L63)
    mov     dword [rdx + 0x190], 1
    mov     dword [rdx + 0x194], 0
    mov     dword [rdx + 0x198], 1
    lea     r8, [r11 + TP1_PART1_OFF]
    mov     [rdx + 0x1a0], r8                   ; out1_va
    mov     r8, [r10 + SL_FFN_DOWN*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1a8], r8                   ; w1_va
    lea     r8, [rcx + ACT_BUFA_OFF + TP1_DUAL_ACT_STRIDE]
    mov     [rdx + 0x1b0], r8                   ; x1_va
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_b8_ffn_dual_done
    mov     edi, 18
    call    mark_prof
%endif
.t1_b8_ffn_dual_done:
    jmp     .t1_b8_ffn_after
.t1_b8_ffn_seq:
%endif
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
%ifdef I3G128_V2_LEGACY
    lea     rsi, [rel k_gemv_bn8_ffn_swiglu_i3g128_sm70]
%else
    lea     rsi, [rel k_gemv_bn8_ffn_swiglu_i3g128_v2_sm70]
%endif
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
.t1_b8_ffn_after:

    ; ---------- Local Residual #2 (L0..L62 fused + optional DFlash2 tap; L63 FP32 w/ optional out_norm fusion) ----------
    cmp     r14d, 63
    je      .t1_b8_ar2_l63
    cmp     dword [rel df2_enabled], 0
    je      .t1_b8_ar2_notap
    mov     edi, r14d
    call    tp1_tap_offset
    test    eax, eax
    js      .t1_b8_ar2_notap
    ; Tap layer {5, 19, 33, 47, 61} in BOTH B<=8 (for B<=8 prefill chunks!) and SPEC verify:
    ; k_nvlink_ar_f16_res_rmsnorm_b8_sm70 with my_flag_va=0 (no NVLink sync, 0-ULP parity!)
    push    rax
    EMIT_Q  k_nvlink_ar_f16_res_rmsnorm_b8_sm70, 1, 1, 512, 48, 0x400
    pop     r10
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
    mov     qword [rdx + 0x190], 0
    mov     qword [rdx + 0x198], 0
    mov     qword [rdx + 0x1a0], 0
    mov     dword [rdx + 0x1a8], 0
    mov     r8, [r12 + G_DF2_AUX_VA]
    add     r8, DF2_TAP_OFF
    add     r8, r10
    mov     [rdx + 0x1b0], r8
    mov     dword [rdx + 0x1b8], 1
    mov     dword [rdx + 0x1bc], 102400
    mov     rdi, rax
    mov     esi, PT_GRID_X_B
    call    add_patch
    jmp     .t1_b8_ar2_dn
.t1_b8_ar2_notap:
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
    cmp     dword [rel g_building_b8], 1
    je      .t1_b8_lmh_save
    lea     rcx, [rel g_spec_lmh_qmd]
.t1_b8_lmh_save:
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

    ; Pre-build static B<=8 / SPEC Compute Pushbuffer at CTRL_PB_B8_OFF or CTRL_PB_SPEC_OFF
    mov     r8, [r12 + G_CTRL_VA]
    mov     rdx, CTRL_PB_B8_OFF
    mov     r9, [r12 + G_B8_FIRST_QMD]
    mov     r10, [r12 + G_B8_LAST_QMD]
    cmp     dword [rel g_building_b8], 2
    jne     .t1_b8_pb_go
    mov     rdx, CTRL_PB_SPEC_OFF
    mov     r9, [r12 + G_SPEC_FIRST_QMD]
    mov     r10, [r12 + G_SPEC_LAST_QMD]
.t1_b8_pb_go:
    add     r8, rdx
    mov     dword [r8 + 0],  NVM_HDR(1, NVC3C0_INV_SHADER_CACHES_NO_WFI, 1)
    mov     dword [r8 + 4],  NVC3C0_INV_ALL_CACHES_VAL
    mov     dword [r8 + 8],  NVM_HDR(1, NVC3C0_INVALIDATE_SKED_CACHES, 1)
    mov     dword [r8 + 12], 0
    mov     dword [r8 + 16], NVM_HDR(1, NVC3C0_SEND_PCAS_A, 1)
    mov     rax, r9
    shr     rax, 8
    mov     [r8 + 20], eax
    mov     dword [r8 + 24], NVM_HDR(1, NVC3C0_SEND_SIGNALING_PCAS_B, 1)
    mov     dword [r8 + 28], NVC3C0_PCAS_INVALIDATE_SCHEDULE

    mfence
    mov     eax, [r10 + QMD_REL0_PAYLOAD_OFF]
    lfence

    cmp     dword [rel df2_enabled], 0
    je      .t1_b8_modes_dn
    cmp     dword [rel g_building_b8], 1
    jne     .t1_b8_modes_dn
    mov     dword [rel g_building_b8], 2
    jmp     .t1_b8_mode_lp
.t1_b8_modes_dn:
    cmp     dword [rel df2_enabled], 0
    je      .t1_no_df2_graphs
    call    build_tp1_df2_graphs
.t1_no_df2_graphs:
    cmp     dword [r12 + G_NQMD], MAX_QMDS
    ja      .t1_fail
    cmp     dword [r12 + G_NPATCH], 2048
    ja      .t1_fail
    cmp     dword [r12 + G_B8_NPATCH], 2048
    ja      .t1_fail
    cmp     dword [r12 + G_SPEC_NPATCH], 2048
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

; ============================================================================
; TP=1 DFlash2 Phase-2A Tap-Ingest & Draft/Flush Static Graph Builders (GPU 0)
;   Zero new SM70 SASS kernels; zero NVLink barriers; 0-ULP bit-exact vs TP=2!
; ============================================================================

; emit_tp1_df2_phase2a(r12 = &g_dev[0], r13 = 0)
;   Emits 9 QMDs:
;     1-2: half-0 gather (TP1_DF2_MAP0_OFF -> ACT_XF16_OFF) + fc[0] -> TP1_PART0_OFF
;     3-4: half-1 gather (TP1_DF2_MAP1_OFF -> ACT_XF16_OFF) + fc[1] -> TP1_PART1_OFF
;     5:   local AR + enc_norm -> ACT_XF16_OFF (my_flag_va=0, flags=2)
;     6-7: half-0 5l_kv + qk_norm_rope Mode 2 -> G_DF2_AUX_VA 5L ring
;     8-9: half-1 5l_kv + qk_norm_rope Mode 2 -> g_tp1_df2_aux_va 5L ring
emit_tp1_df2_phase2a:
    push    rbx
    push    r14

    ; 1. Half-0 tap gather [0..7, 0..12799] = [L5, L19, L33_lo] -> ACT_XF16_OFF (clamped FP16)
    EMIT_Q  k_df2_ms_gather_f16_sm70, 25, 8, 128, 32, 0
    cmp     dword [rel g_building_b8], 3
    jne     .t1_p2a_g0_ns
    mov     [rel g_tp1_df2_ing_g0_qmd], rax
    or      dword [rax + 5*4],  QMD_DW5_INV_CONST
    or      dword [rax + 33*4], QMD_DW33_CBUF0_INV
.t1_p2a_g0_ns:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8                   ; dst_f16_va
    mov     r8, [r12 + G_DF2_AUX_VA]
    add     r8, DF2_TAP_OFF
    mov     [rdx + 0x168], r8                   ; src_va (patched per slice in Graph 3!)
    mov     r8, [rel g_tp1_scratch_va]
    add     r8, TP1_DF2_MAP0_OFF
    mov     [rdx + 0x170], r8                   ; map_va (src_tap_row = 2*t)
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x178], r8                   ; state_va ([+48] = df2_n_ctx)
    mov     dword [rdx + 0x180], 12800          ; cols
    mov     dword [rdx + 0x184], 0              ; mode = 0 (F32 -> clamped FP16)
    mov     dword [rdx + 0x188], 8              ; B_imm
%ifdef PROFILE_QMD
    mov     edi, 14
    call    mark_prof
%endif

%ifndef TP1_FULLWIDTH_LEGACY
    cmp     dword [rel df2_mode], 1
    jne     .t1_p2a_fc_seq
    ; 2..3 (Dual VFP6): Half-1 tap gather -> ACT_XF16_OFF + 0x40000, then ONE dual fc [160x2]!
    EMIT_Q  k_df2_ms_gather_f16_sm70, 25, 8, 128, 32, 0
    cmp     dword [rel g_building_b8], 3
    jne     .t1_p2a_dg1_ns
    mov     [rel g_tp1_df2_ing_g1_qmd], rax
    or      dword [rax + 5*4],  QMD_DW5_INV_CONST
    or      dword [rax + 33*4], QMD_DW33_CBUF0_INV
.t1_p2a_dg1_ns:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF + 0x40000]
    mov     [rdx + 0x160], r8                   ; disjoint 256 KiB offset (> 200 KiB!)
    mov     r8, [r12 + G_DF2_AUX_VA]
    add     r8, DF2_TAP_OFF
    mov     [rdx + 0x168], r8
    mov     r8, [rel g_tp1_scratch_va]
    add     r8, TP1_DF2_MAP1_OFF
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], 12800
    mov     dword [rdx + 0x184], 0
    mov     dword [rdx + 0x188], 8

    EMIT_Q  k_gemv_bn8_vfp6_db_dual_sm70, 160, 2, 256, 64, 0x2400
    mov     rcx, [r12 + G_ACT_VA]
    mov     r9,  [rel g_tp1_scratch_va]
    lea     r8, [r9 + TP1_PART0_OFF]
    mov     [rdx + 0x160], r8                   ; out0_va
    mov     r8, [rel df2_gpu_fc]
    mov     [rdx + 0x168], r8                   ; w0_va
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x170], r8                   ; x0_va
    lea     r8, [rcx + ACT_STATE_OFF + 32]      ; reads state[+48] = df2_n_ctx!
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], 5120
    mov     dword [rdx + 0x184], 12800
    mov     dword [rdx + 0x188], 5120
    mov     dword [rdx + 0x18c], 0
    mov     dword [rdx + 0x190], 1
    mov     dword [rdx + 0x194], 0
    mov     dword [rdx + 0x198], 8
    lea     r8, [r9 + TP1_PART1_OFF]
    mov     [rdx + 0x1a0], r8                   ; out1_va
    mov     r8, [rel df2_gpu_fc + 8]
    mov     [rdx + 0x1a8], r8                   ; w1_va
    lea     r8, [rcx + ACT_XF16_OFF + 0x40000]
    mov     [rdx + 0x1b0], r8                   ; x1_va
    jmp     .t1_p2a_fc_done
.t1_p2a_fc_seq:
%endif
    ; 2. Half-0 fc ([5120, 12800]) -> TP1_PART0_OFF
    push    qword 0                             ; sysmembar = 0
    push    qword 8                             ; B_imm
    push    qword 12800                         ; K
    mov     rdi, [rel g_tp1_scratch_va]
    add     rdi, TP1_PART0_OFF
    mov     rsi, [rel df2_gpu_fc]
    mov     rdx, [rel df2_gpu_fc_sc]
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8,  [rcx + ACT_STATE_OFF + 32]     ; reads state[+48] = df2_n_ctx!
    add     rcx, ACT_XF16_OFF
    mov     r9d, 5120
    call    emit_df2_rd32_gemm
    add     rsp, 24

    ; 3. Half-1 tap gather [0..7, 12800..25599] = [L33_hi, L47, L61] -> ACT_XF16_OFF (clamped FP16)
    EMIT_Q  k_df2_ms_gather_f16_sm70, 25, 8, 128, 32, 0
    cmp     dword [rel g_building_b8], 3
    jne     .t1_p2a_g1_ns
    mov     [rel g_tp1_df2_ing_g1_qmd], rax
    or      dword [rax + 5*4],  QMD_DW5_INV_CONST
    or      dword [rax + 33*4], QMD_DW33_CBUF0_INV
.t1_p2a_g1_ns:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    mov     r8, [r12 + G_DF2_AUX_VA]
    add     r8, DF2_TAP_OFF
    mov     [rdx + 0x168], r8
    mov     r8, [rel g_tp1_scratch_va]
    add     r8, TP1_DF2_MAP1_OFF
    mov     [rdx + 0x170], r8                   ; map_va (src_tap_row = 2*t + 1)
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], 12800
    mov     dword [rdx + 0x184], 0
    mov     dword [rdx + 0x188], 8

    ; 4. Half-1 fc ([5120, 12800]) -> TP1_PART1_OFF
    push    qword 0
    push    qword 8
    push    qword 12800
    mov     rdi, [rel g_tp1_scratch_va]
    add     rdi, TP1_PART1_OFF
    mov     rsi, [rel df2_gpu_fc + 8]
    mov     rdx, [rel df2_gpu_fc_sc + 8]
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8,  [rcx + ACT_STATE_OFF + 32]
    add     rcx, ACT_XF16_OFF
    mov     r9d, 5120
    call    emit_df2_rd32_gemm
    add     rsp, 24
.t1_p2a_fc_done:

    ; 5. Local FP32 AR (TP1_PART0_OFF + TP1_PART1_OFF) + enc_norm -> ACT_XF16_OFF (my_flag_va=0!)
    EMIT_Q  k_df2_ar_conv_res_norm_f32_sm70, 8, 1, 640, 64, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    mov     qword [rdx + 0x160], 0
    mov     qword [rdx + 0x168], 0
    mov     qword [rdx + 0x170], 0
    mov     qword [rdx + 0x178], 0
    mov     r9, [rel g_tp1_scratch_va]
    lea     r8, [r9 + TP1_PART0_OFF]
    mov     [rdx + 0x180], r8
    lea     r8, [r9 + TP1_PART1_OFF]
    mov     [rdx + 0x188], r8
    mov     qword [rdx + 0x190], 0
    mov     qword [rdx + 0x198], 0
    mov     r8, [rel df2_gpu_enc_norm]
    mov     [rdx + 0x1a0], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x1a8], r8
    mov     qword [rdx + 0x1b0], 0              ; my_flag_va = 0 (skip NVLink barrier!)
    mov     qword [rdx + 0x1b8], 0
    mov     dword [rdx + 0x1c0], 0
    mov     dword [rdx + 0x1c4], 2              ; flags = 2 (read B from state[+48] = df2_n_ctx)
    mov     dword [rdx + 0x1c8], 8
    mov     dword [rdx + 0x1cc], 0
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x1d0], r8                   ; direct clamped FP16 output for both 5l_kv halves!

    ; 6..9. Both halves: 5l_kv ([5120, 5120]) -> k_df2_qk_norm_rope_ring_sm70 Mode 2
%ifndef TP1_FULLWIDTH_LEGACY
    cmp     dword [rel df2_mode], 1
    jne     .t1_p2a_kv_seq
    ; ONE dual 5l_kv [160x2] reading shared ACT_XF16_OFF -> DF2_CTX_5LKV_OFF (hg=0) & DF2_GATE_F32_OFF (hg=1)
    EMIT_Q  k_gemv_bn8_vfp6_db_dual_sm70, 160, 2, 256, 64, 0x2400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_CTX_5LKV_OFF]
    mov     [rdx + 0x160], r8                   ; out0_va
    mov     r8, [rel df2_gpu_5l_kv]
    mov     [rdx + 0x168], r8                   ; w0_va
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x170], r8                   ; shared x0_va
    lea     r8, [rcx + ACT_STATE_OFF + 32]
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], 5120
    mov     dword [rdx + 0x184], 5120
    mov     dword [rdx + 0x188], 5120
    mov     dword [rdx + 0x18c], 0
    mov     dword [rdx + 0x190], 1
    mov     dword [rdx + 0x194], 0
    mov     dword [rdx + 0x198], 8
    lea     r8, [rcx + DF2_GATE_F32_OFF]        ; 320 KiB unused in Phase 2A (> 160 KiB!)
    mov     [rdx + 0x1a0], r8                   ; out1_va
    mov     r8, [rel df2_gpu_5l_kv + 8]
    mov     [rdx + 0x1a8], r8                   ; w1_va
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x1b0], r8                   ; shared x1_va

    xor     r14d, r14d
.t1_p2a_dkv_qkr:
    EMIT_Q  k_df2_qk_norm_rope_ring_sm70, 20, 8, 32, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_CTX_5LKV_OFF]
    test    r14d, r14d
    jz      .t1_p2a_dkv_in
    lea     r8, [rcx + DF2_GATE_F32_OFF]
.t1_p2a_dkv_in:
    mov     [rdx + 0x160], r8
    mov     qword [rdx + 0x168], 0
    mov     r8, [r12 + G_DF2_AUX_VA]
    test    r14d, r14d
    jz      .t1_p2a_dring_ok
    mov     r8, [rel g_tp1_df2_aux_va]
.t1_p2a_dring_ok:
    mov     [rdx + 0x170], r8
    add     r8, DF2_RING_V_OFF
    mov     [rdx + 0x178], r8
    mov     qword [rdx + 0x180], 0
    lea     r9, [rel df2_gpu_knorm_5l]
    mov     r8, [r9 + r14*8]
    mov     [rdx + 0x188], r8
    lea     r8, [rcx + ACT_DF2_RCOS_CTX_OFF]
    mov     [rdx + 0x190], r8
    add     r8, 0x800
    mov     [rdx + 0x198], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x1a0], r8
    mov     dword [rdx + 0x1a8], 2
    mov     dword [rdx + 0x1ac], 8
    mov     dword [rdx + 0x1b0], 0
    inc     r14d
    cmp     r14d, 2
    jl      .t1_p2a_dkv_qkr
    jmp     .t1_p2a_kv_done
.t1_p2a_kv_seq:
%endif
    xor     r14d, r14d                          ; hg = 0, 1
.t1_p2a_kv_hg:
    push    qword 0
    push    qword 8
    push    qword 5120
    mov     rcx, [r12 + G_ACT_VA]
    lea     rdi, [rcx + DF2_CTX_5LKV_OFF]
    lea     r9, [rel df2_gpu_5l_kv]
    mov     rsi, [r9 + r14*8]
    lea     r9, [rel df2_gpu_5l_kv_sc]
    mov     rdx, [r9 + r14*8]
    lea     r8,  [rcx + ACT_STATE_OFF + 32]
    add     rcx, ACT_XF16_OFF                   ; read-only across hg=0 and hg=1!
    mov     r9d, 5120
    call    emit_df2_rd32_gemm
    add     rsp, 24

    EMIT_Q  k_df2_qk_norm_rope_ring_sm70, 20, 8, 32, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_CTX_5LKV_OFF]
    mov     [rdx + 0x160], r8
    mov     qword [rdx + 0x168], 0
    mov     r8, [r12 + G_DF2_AUX_VA]
    test    r14d, r14d
    jz      .t1_p2a_ring_ok
    mov     r8, [rel g_tp1_df2_aux_va]
.t1_p2a_ring_ok:
    mov     [rdx + 0x170], r8
    add     r8, DF2_RING_V_OFF
    mov     [rdx + 0x178], r8
    mov     qword [rdx + 0x180], 0
    lea     r9, [rel df2_gpu_knorm_5l]
    mov     r8, [r9 + r14*8]
    mov     [rdx + 0x188], r8
    lea     r8, [rcx + ACT_DF2_RCOS_CTX_OFF]
    mov     [rdx + 0x190], r8
    add     r8, 0x800
    mov     [rdx + 0x198], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x1a0], r8
    mov     dword [rdx + 0x1a8], 2
    mov     dword [rdx + 0x1ac], 8
    mov     dword [rdx + 0x1b0], 0

    inc     r14d
    cmp     r14d, 2
    jl      .t1_p2a_kv_hg
.t1_p2a_kv_done:

%ifdef PROFILE_QMD
    mov     edi, 0
    call    mark_prof
%endif
    pop     r14
    pop     rbx
    ret

; build_tp1_df2_graphs(r12 = &g_dev[0], r13 = 0)
;   Compiles Graph 3 (DF2_ING), Graph 4 (DF2_DRF), and Graph 5 (DF2_FLS) on GPU 0!
build_tp1_df2_graphs:
    push    rbx
    push    rbp
    push    r14
    push    r15

    ; Pre-fill mask token IDs [1..7] in G_CTRL_VA[0] + CTRL_DF2_TOKS_OFF
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, CTRL_DF2_TOKS_OFF
    mov     dword [r8], 0
    mov     eax, [rel df2_mask_tok]
    mov     ecx, 1
.t1_mt_lp:
    mov     [r8 + rcx*4], eax
    inc     ecx
    cmp     ecx, 8
    jl      .t1_mt_lp

    ; ===================== GRAPH 3: df2_ingest_graph (9 QMDs) =====================
    mov     eax, [r12 + G_NQMD]
    mov     [r12 + G_CUR_GSTART], eax
    mov     dword [rel g_building_b8], 3
    call    emit_tp1_df2_phase2a
    mov     rdi, [r12 + G_DF2_ING_FIRST]
    mov     rsi, [r12 + G_DF2_ING_LAST]
    mov     edx, CTRL_PB_DF2_ING_OFF
    call    finalize_df2_pb

    ; ===================== GRAPH 4: df2_draft_graph ===============================
    mov     eax, [r12 + G_NQMD]
    mov     [r12 + G_CUR_GSTART], eax
    mov     dword [rel g_building_b8], 4

    ; Phase 2A (9 QMDs, all early-exit cleanly when df2_n_ctx == 0!)
    call    emit_tp1_df2_phase2a

    ; Phase 2B Init: k_embed (Q4_K / I8G64 / I4G64 / F16, SYSMEMBAR, DF2_DUMMY_STATE_VA!)
    mov     eax, [rel q38_gpu_embd + GSLOT_QTYPE]
    lea     rsi, [rel k_embed_q4_k_batch_q38]
    cmp     eax, QT_I8G64_RD32
    jne     .t1_e5_i4
    lea     rsi, [rel k_embed_i8g64_batch_q38]
    jmp     .t1_e5_go
.t1_e5_i4:
    cmp     eax, QT_I4G64_RD32
    jne     .t1_e5_f16
    lea     rsi, [rel k_embed_i4g64_batch_q38]
    jmp     .t1_e5_go
.t1_e5_f16:
    cmp     eax, QT_F16
    jne     .t1_e5_go
    lea     rsi, [rel k_embed_f16_batch_q38]
.t1_e5_go:
    mov     edx, 5
    mov     ecx, 8
    mov     r8d, 128
    mov     r9d, 48
    push    qword 0x400
    call    emit_qmd
    add     rsp, 8
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_RES_F32_OFF]
    mov     [rdx + 0x160], r8
    mov     r8, [rel q38_gpu_embd + GSLOT_VA]
    mov     [rdx + 0x168], r8
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, CTRL_DF2_TOKS_OFF
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + ACT_DF2_DUMMY_ST_OFF]
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], 8
    mov     dword [rdx + 0x184], 0
    mov     dword [rdx + 0x188], 0
    mov     dword [rdx + 0x18c], 0

    ; Layer 0 attn_norm (norm-only -> DF2_NORM_F32_OFF + ACT_XF16_OFF)
    EMIT_Q  k_df2_ar_conv_res_norm_f32_sm70, 8, 1, 640, 64, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    mov     qword [rdx + 0x160], 0
    mov     qword [rdx + 0x168], 0
    lea     r8, [rcx + DF2_NORM_F32_OFF]
    mov     [rdx + 0x170], r8
    mov     qword [rdx + 0x178], 0
    lea     r8, [rcx + DF2_RES_F32_OFF]
    mov     [rdx + 0x180], r8
    mov     qword [rdx + 0x188], 0
    mov     qword [rdx + 0x190], 0
    mov     qword [rdx + 0x198], 0
    mov     r8, [rel df2_gpu_layers + DF2_G_ATTN_NORM*8]
    mov     [rdx + 0x1a0], r8
    mov     qword [rdx + 0x1a8], 0
    mov     qword [rdx + 0x1b0], 0
    mov     qword [rdx + 0x1b8], 0
    mov     dword [rdx + 0x1c0], 0
    mov     dword [rdx + 0x1c4], 0
    mov     dword [rdx + 0x1c8], 8
    mov     dword [rdx + 0x1cc], 0
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x1d0], r8
%ifdef PROFILE_QMD
    mov     edi, 1
    call    mark_prof
%endif

    ; Phase 2B Layers l = 0..4
    xor     r14d, r14d
.t1_df2_lay:
    mov     eax, r14d
    shl     eax, 7                              ; l * 128 (half-0 / shared layer ptr)
    lea     r15, [rel df2_gpu_layers]
    add     r15, rax
    lea     rbx, [rel df2_gpu_layers_sc]
    add     rbx, rax

    ; 1. attn_conv_proj (shared DF2_SH_FULL, M=1280, K=5120) -> ACT_SK_OFF
    push    qword 0
    push    qword 8
    push    qword 5120
    mov     rcx, [r12 + G_ACT_VA]
%if DF2_CPROJ_SK > 1
    lea     rdi, [rcx + ACT_SK_OFF]
%else
    lea     rdi, [rcx + DF2_DYN_RAW_OFF]
%endif
    mov     rsi, [r15 + DF2_G_ATTN_CPROJ*8]
    mov     rdx, [rbx + DF2_G_ATTN_CPROJ*8]
    add     rcx, ACT_XF16_OFF
    xor     r8d, r8d
    mov     r9d, 1280
    mov     eax, DF2_CPROJ_SK
    call    emit_df2_rd32_gemm_sk
    add     rsp, 24

    ; 2. attn_conv.prepare -> direct clamped FP16 in TP1_XNORM_OFF (preserved across hg=0..1!)
    EMIT_Q  k_df2_conv_prepare_q8_sm70, 8, 1, 640, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    mov     qword [rdx + 0x160], 0
    mov     qword [rdx + 0x168], 0
    mov     qword [rdx + 0x170], 0
    lea     r8, [rcx + DF2_NORM_F32_OFF]
    mov     [rdx + 0x178], r8
    mov     r8, [r15 + DF2_G_ATTN_CBASE*8]
    mov     [rdx + 0x180], r8
%if DF2_CPROJ_SK > 1
    lea     r8, [rcx + ACT_SK_OFF]
%else
    lea     r8, [rcx + DF2_DYN_RAW_OFF]
%endif
    mov     [rdx + 0x188], r8
    lea     r8, [rcx + DF2_DYN_FIN_OFF]
    mov     [rdx + 0x190], r8
    mov     qword [rdx + 0x198], 0
    mov     dword [rdx + 0x1a0], 8
    mov     dword [rdx + 0x1a4], DF2_CPROJ_SK
    mov     r8, [rel g_tp1_scratch_va]
    add     r8, TP1_XNORM_OFF                   ; disjoint from ACT_XF16_OFF written by swa_red!
    mov     [rdx + 0x1a8], r8
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_df2_pm2
    mov     edi, 2
    call    mark_prof
.t1_df2_pm2:
%endif

    ; 3..6. Attention head-halves (Dual VFP6 qkv+o_proj or sequential hg=0,1!)
%ifndef TP1_FULLWIDTH_LEGACY
    cmp     dword [rel df2_mode], 1
    jne     .t1_df2_att_seq
    ; 3 (Dual VFP6): qkv_fused [96x2]=192 CTAs reading shared TP1_XNORM_OFF -> DF2_QKV_F32_OFF & ACT_BUFB_OFF
    EMIT_Q  k_gemv_bn8_vfp6_db_dual_sm70, 96, 2, 256, 64, 0x2400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_QKV_F32_OFF]
    mov     [rdx + 0x160], r8                   ; out0_va
    mov     r8, [r15 + DF2_G_QKV*8]
    mov     [rdx + 0x168], r8                   ; w0_va
    mov     r8, [rel g_tp1_scratch_va]
    add     r8, TP1_XNORM_OFF
    mov     [rdx + 0x170], r8                   ; shared x0_va
    mov     qword [rdx + 0x178], 0
    mov     dword [rdx + 0x180], 3072
    mov     dword [rdx + 0x184], 5120
    mov     dword [rdx + 0x188], 3072
    mov     dword [rdx + 0x18c], 0
    mov     dword [rdx + 0x190], 1
    mov     dword [rdx + 0x194], 0
    mov     dword [rdx + 0x198], 8
    lea     r8, [rcx + ACT_BUFB_OFF]            ; 17 MiB completely unused in DF2_DRF!
    mov     [rdx + 0x1a0], r8                   ; out1_va
    mov     r8, [r15 + 5*128 + DF2_G_QKV*8]
    mov     [rdx + 0x1a8], r8                   ; w1_va
    mov     r8, [rel g_tp1_scratch_va]
    add     r8, TP1_XNORM_OFF
    mov     [rdx + 0x1b0], r8                   ; shared x1_va

    ; 4..5. Sequential hg=0,1 SWA core -> ACT_XF16_OFF (+0 for hg=0, +0x10000 for hg=1!)
    xor     ebp, ebp
.t1_df2_datt_hg:
    mov     eax, ebp
    imul    eax, 5
    add     eax, r14d
    shl     eax, 7
    lea     r15, [rel df2_gpu_layers]
    add     r15, rax

    EMIT_Q  k_df2_qk_norm_rope_ring_sm70, 20, 8, 32, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_QKV_F32_OFF]
    test    ebp, ebp
    jz      .t1_df2_dqkr_in
    lea     r8, [rcx + ACT_BUFB_OFF]
.t1_df2_dqkr_in:
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + DF2_Q_BLK_F32_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + DF2_K_BLK_F16_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + DF2_V_BLK_F16_OFF]
    mov     [rdx + 0x178], r8
    mov     r8, [r15 + DF2_G_QNORM*8]
    mov     [rdx + 0x180], r8
    mov     r8, [r15 + DF2_G_KNORM*8]
    mov     [rdx + 0x188], r8
    lea     r8, [rcx + ACT_DF2_RCOS_BLK_OFF]
    mov     [rdx + 0x190], r8
    add     r8, 0x800
    mov     [rdx + 0x198], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x1a0], r8
    mov     dword [rdx + 0x1a8], 3
    mov     dword [rdx + 0x1ac], 8
    mov     dword [rdx + 0x1b0], 0
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_df2_dpm3
    test    ebp, ebp
    jnz     .t1_df2_dpm3
    mov     edi, 3
    call    mark_prof
.t1_df2_dpm3:
%endif

    EMIT_Q  k_df2_swa_attn_b8_hmma_sm70, 4, DF2_SWA_SPLITK, 128, 96, 0x4800
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + DF2_Q_BLK_F32_OFF]
    mov     [rdx + 0x168], r8
    mov     eax, r14d
    shl     eax, 21
    mov     r8, [r12 + G_DF2_AUX_VA]
    test    ebp, ebp
    jz      .t1_df2_dswa_ring
    mov     r8, [rel g_tp1_df2_aux_va]
.t1_df2_dswa_ring:
    add     r8, rax
    mov     [rdx + 0x170], r8
    add     r8, DF2_RING_V_OFF
    mov     [rdx + 0x178], r8
    lea     r8, [rcx + DF2_K_BLK_F16_OFF]
    mov     [rdx + 0x180], r8
    lea     r8, [rcx + DF2_V_BLK_F16_OFF]
    mov     [rdx + 0x188], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x190], r8
    mov     dword [rdx + 0x198], 0
    mov     dword [rdx + 0x19c], 0
    mov     qword [rdx + 0x1a0], 0
    mov     qword [rdx + 0x1a8], 0
    mov     qword [rdx + 0x1b0], 0
    mov     dword [rdx + 0x1b8], 0
    mov     dword [rdx + 0x1bc], DF2_SWA_SPLITK
    mov     dword [rdx + 0x1c0], 0

%if DF2_SWA_SPLITK == 16
    EMIT_Q  k_df2_swa_attn_b8_splitk_red_sm70, 16, 8, 32, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    mov     qword [rdx + 0x160], 0
    mov     qword [rdx + 0x168], 0
    mov     qword [rdx + 0x170], 0
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x178], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x180], r8
    mov     dword [rdx + 0x188], 0
    mov     dword [rdx + 0x18c], 0
    mov     qword [rdx + 0x190], 0
    mov     qword [rdx + 0x198], 0
    lea     r8, [rcx + ACT_XF16_OFF]
    test    ebp, ebp
    jz      .t1_df2_dred_out
    add     r8, 0x10000                         ; disjoint 64 KiB offset (> 32 KiB!)
.t1_df2_dred_out:
    mov     [rdx + 0x1a0], r8
%else
    EMIT_Q  k_df2_swa_attn_b8_hmma_red_sm70, 16, 8, 32, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_X_OFF]
    mov     [rdx + 0x160], r8
    mov     qword [rdx + 0x168], 0
    mov     qword [rdx + 0x170], 0
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x178], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x180], r8
    mov     dword [rdx + 0x188], 0
    mov     dword [rdx + 0x18c], 0
    mov     dword [rdx + 0x190], DF2_SWA_SPLITK
    mov     dword [rdx + 0x194], 0
    mov     qword [rdx + 0x198], 0
    mov     edi, 4
    mov     rcx, [r12 + G_ACT_VA]
    lea     rsi, [rcx + ACT_XF16_OFF]
    test    ebp, ebp
    jz      .t1_df2_df16_out
    add     rsi, 0x10000
.t1_df2_df16_out:
    lea     rdx, [rcx + ACT_X_OFF]
    call    emit_df2_f32_to_f16
%endif
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_df2_dpm4
    test    ebp, ebp
    jnz     .t1_df2_dpm4
    mov     edi, 4
    call    mark_prof
.t1_df2_dpm4:
%endif
    inc     ebp
    cmp     ebp, 2
    jl      .t1_df2_datt_hg

    ; 6 (Dual VFP6): o_proj [160x2]=320 CTAs -> TP1_PART0_OFF & TP1_PART1_OFF!
    mov     eax, r14d
    shl     eax, 7
    lea     r15, [rel df2_gpu_layers]
    add     r15, rax
    EMIT_Q  k_gemv_bn8_vfp6_db_dual_sm70, 160, 2, 256, 64, 0x2400
    mov     rcx, [r12 + G_ACT_VA]
    mov     r9,  [rel g_tp1_scratch_va]
    lea     r8, [r9 + TP1_PART0_OFF]
    mov     [rdx + 0x160], r8
    mov     r8, [r15 + DF2_G_O*8]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x170], r8
    mov     qword [rdx + 0x178], 0
    mov     dword [rdx + 0x180], 5120
    mov     dword [rdx + 0x184], 2048
    mov     dword [rdx + 0x188], 5120
    mov     dword [rdx + 0x18c], 0
    mov     dword [rdx + 0x190], 1
    mov     dword [rdx + 0x194], 0
    mov     dword [rdx + 0x198], 8
    lea     r8, [r9 + TP1_PART1_OFF]
    mov     [rdx + 0x1a0], r8
    mov     r8, [r15 + 5*128 + DF2_G_O*8]
    mov     [rdx + 0x1a8], r8
    lea     r8, [rcx + ACT_XF16_OFF + 0x10000]
    mov     [rdx + 0x1b0], r8
    jmp     .t1_df2_att_done
.t1_df2_att_seq:
%endif
    xor     ebp, ebp
.t1_df2_att_hg:
    mov     eax, ebp
    imul    eax, 5
    add     eax, r14d
    shl     eax, 7
    lea     r15, [rel df2_gpu_layers]
    add     r15, rax
    lea     rbx, [rel df2_gpu_layers_sc]
    add     rbx, rax

    ; 3. qkv_fused (M=3072, K=5120, x = TP1_XNORM_OFF read-only!) -> DF2_QKV_F32_OFF
    push    qword 0
    push    qword 8
    push    qword 5120
    mov     rdi, [r12 + G_ACT_VA]
    add     rdi, DF2_QKV_F32_OFF
    mov     rsi, [r15 + DF2_G_QKV*8]
    mov     rdx, [rbx + DF2_G_QKV*8]
    mov     rcx, [rel g_tp1_scratch_va]
    add     rcx, TP1_XNORM_OFF
    xor     r8d, r8d
    mov     r9d, 3072
    call    emit_df2_rd32_gemm
    add     rsp, 24

    ; 4. qk_norm_rope Mode 3
    EMIT_Q  k_df2_qk_norm_rope_ring_sm70, 20, 8, 32, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_QKV_F32_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + DF2_Q_BLK_F32_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + DF2_K_BLK_F16_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + DF2_V_BLK_F16_OFF]
    mov     [rdx + 0x178], r8
    mov     r8, [r15 + DF2_G_QNORM*8]
    mov     [rdx + 0x180], r8
    mov     r8, [r15 + DF2_G_KNORM*8]
    mov     [rdx + 0x188], r8
    lea     r8, [rcx + ACT_DF2_RCOS_BLK_OFF]
    mov     [rdx + 0x190], r8
    add     r8, 0x800
    mov     [rdx + 0x198], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x1a0], r8
    mov     dword [rdx + 0x1a8], 3
    mov     dword [rdx + 0x1ac], 8
    mov     dword [rdx + 0x1b0], 0
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_df2_pm3
    test    ebp, ebp
    jnz     .t1_df2_pm3
    mov     edi, 3
    call    mark_prof
.t1_df2_pm3:
%endif

    ; 5a. GQA-4 HMMA Split-K SWA Stage 1 (hg's own 5L KV ring!)
    EMIT_Q  k_df2_swa_attn_b8_hmma_sm70, 4, DF2_SWA_SPLITK, 128, 96, 0x4800
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + DF2_Q_BLK_F32_OFF]
    mov     [rdx + 0x168], r8
    mov     eax, r14d
    shl     eax, 21                             ; l * 2 MiB
    mov     r8, [r12 + G_DF2_AUX_VA]
    test    ebp, ebp
    jz      .t1_df2_swa_ring
    mov     r8, [rel g_tp1_df2_aux_va]
.t1_df2_swa_ring:
    add     r8, rax
    mov     [rdx + 0x170], r8
    add     r8, DF2_RING_V_OFF
    mov     [rdx + 0x178], r8
    lea     r8, [rcx + DF2_K_BLK_F16_OFF]
    mov     [rdx + 0x180], r8
    lea     r8, [rcx + DF2_V_BLK_F16_OFF]
    mov     [rdx + 0x188], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x190], r8
    mov     dword [rdx + 0x198], 0
    mov     dword [rdx + 0x19c], 0
    mov     qword [rdx + 0x1a0], 0
    mov     qword [rdx + 0x1a8], 0
    mov     qword [rdx + 0x1b0], 0
    mov     dword [rdx + 0x1b8], 0
    mov     dword [rdx + 0x1bc], DF2_SWA_SPLITK
    mov     dword [rdx + 0x1c0], 0

    ; 5b. SWA Stage 2 Reduce -> ACT_XF16_OFF (clamped FP16; TP1_XNORM_OFF untouched!)
%if DF2_SWA_SPLITK == 16
    EMIT_Q  k_df2_swa_attn_b8_splitk_red_sm70, 16, 8, 32, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    mov     qword [rdx + 0x160], 0
    mov     qword [rdx + 0x168], 0
    mov     qword [rdx + 0x170], 0
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x178], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x180], r8
    mov     dword [rdx + 0x188], 0
    mov     dword [rdx + 0x18c], 0
    mov     qword [rdx + 0x190], 0
    mov     qword [rdx + 0x198], 0
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x1a0], r8
%else
    EMIT_Q  k_df2_swa_attn_b8_hmma_red_sm70, 16, 8, 32, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_X_OFF]
    mov     [rdx + 0x160], r8
    mov     qword [rdx + 0x168], 0
    mov     qword [rdx + 0x170], 0
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x178], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x180], r8
    mov     dword [rdx + 0x188], 0
    mov     dword [rdx + 0x18c], 0
    mov     dword [rdx + 0x190], DF2_SWA_SPLITK
    mov     dword [rdx + 0x194], 0
    mov     qword [rdx + 0x198], 0
    mov     edi, 4
    mov     rcx, [r12 + G_ACT_VA]
    lea     rsi, [rcx + ACT_XF16_OFF]
    lea     rdx, [rcx + ACT_X_OFF]
    call    emit_df2_f32_to_f16
%endif
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_df2_pm4
    test    ebp, ebp
    jnz     .t1_df2_pm4
    mov     edi, 4
    call    mark_prof
.t1_df2_pm4:
%endif

    ; 6. o_proj (M=5120, K=2048) -> TP1_PART{0|1}_OFF
    push    qword 0
    push    qword 8
    push    qword 2048
    mov     rdi, [rel g_tp1_scratch_va]
    add     rdi, TP1_PART0_OFF
    test    ebp, ebp
    jz      .t1_df2_op_dst
    add     rdi, (TP1_PART1_OFF - TP1_PART0_OFF)
.t1_df2_op_dst:
    mov     rsi, [r15 + DF2_G_O*8]
    mov     rdx, [rbx + DF2_G_O*8]
    mov     rcx, [r12 + G_ACT_VA]
    add     rcx, ACT_XF16_OFF
    xor     r8d, r8d
    mov     r9d, 5120
    call    emit_df2_rd32_gemm
    add     rsp, 24

    inc     ebp
    cmp     ebp, 2
    jl      .t1_df2_att_hg
.t1_df2_att_done:

    ; Restore half-0 / shared layer pointers for l = r14d
    mov     eax, r14d
    shl     eax, 7
    lea     r15, [rel df2_gpu_layers]
    add     r15, rax
    lea     rbx, [rel df2_gpu_layers_sc]
    add     rbx, rax

    ; 7. Local AR #1 + attn_conv.finish + res + ffn_norm (my_flag_va=0, flags=5)
    EMIT_Q  k_df2_ar_conv_res_norm_f32_sm70, 8, 1, 640, 64, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    mov     qword [rdx + 0x160], 0
    mov     qword [rdx + 0x168], 0
    lea     r8, [rcx + DF2_NORM_F32_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + DF2_RES_F32_OFF]
    mov     [rdx + 0x178], r8
    mov     r9, [rel g_tp1_scratch_va]
    lea     r8, [r9 + TP1_PART0_OFF]
    mov     [rdx + 0x180], r8
    lea     r8, [r9 + TP1_PART1_OFF]
    mov     [rdx + 0x188], r8
    mov     r8, [r15 + DF2_G_ATTN_CBASE*8]
    mov     [rdx + 0x190], r8
    lea     r8, [rcx + DF2_DYN_FIN_OFF]
    mov     [rdx + 0x198], r8
    mov     r8, [r15 + DF2_G_FFN_NORM*8]
    mov     [rdx + 0x1a0], r8
    mov     qword [rdx + 0x1a8], 0
    mov     qword [rdx + 0x1b0], 0
    mov     qword [rdx + 0x1b8], 0
    mov     dword [rdx + 0x1c0], 0
    mov     dword [rdx + 0x1c4], 5
    mov     dword [rdx + 0x1c8], 8
    mov     dword [rdx + 0x1cc], 0
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x1d0], r8
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_df2_pm5
    mov     edi, 5
    call    mark_prof
.t1_df2_pm5:
%endif

    ; 8. ffn_conv_proj (shared DF2_SH_FULL, M=1280, K=5120) -> ACT_SK_OFF
    push    qword 0
    push    qword 8
    push    qword 5120
    mov     rcx, [r12 + G_ACT_VA]
%if DF2_CPROJ_SK > 1
    lea     rdi, [rcx + ACT_SK_OFF]
%else
    lea     rdi, [rcx + DF2_DYN_RAW_OFF]
%endif
    mov     rsi, [r15 + DF2_G_FFN_CPROJ*8]
    mov     rdx, [rbx + DF2_G_FFN_CPROJ*8]
    add     rcx, ACT_XF16_OFF
    xor     r8d, r8d
    mov     r9d, 1280
    mov     eax, DF2_CPROJ_SK
    call    emit_df2_rd32_gemm_sk
    add     rsp, 24

    ; 9. ffn_conv.prepare -> direct clamped FP16 in TP1_XNORM_OFF (preserved across hg=0..1!)
    EMIT_Q  k_df2_conv_prepare_q8_sm70, 8, 1, 640, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    mov     qword [rdx + 0x160], 0
    mov     qword [rdx + 0x168], 0
    mov     qword [rdx + 0x170], 0
    lea     r8, [rcx + DF2_NORM_F32_OFF]
    mov     [rdx + 0x178], r8
    mov     r8, [r15 + DF2_G_FFN_CBASE*8]
    mov     [rdx + 0x180], r8
%if DF2_CPROJ_SK > 1
    lea     r8, [rcx + ACT_SK_OFF]
%else
    lea     r8, [rcx + DF2_DYN_RAW_OFF]
%endif
    mov     [rdx + 0x188], r8
    lea     r8, [rcx + DF2_DYN_FIN_OFF]
    mov     [rdx + 0x190], r8
    mov     qword [rdx + 0x198], 0
    mov     dword [rdx + 0x1a0], 8
    mov     dword [rdx + 0x1a4], DF2_CPROJ_SK
    mov     r8, [rel g_tp1_scratch_va]
    add     r8, TP1_XNORM_OFF
    mov     [rdx + 0x1a8], r8
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_df2_pm6
    mov     edi, 6
    call    mark_prof
.t1_df2_pm6:
%endif

    ; 10..13. FFN halves (Dual VFP6 SwiGLU + ffn_down or sequential hg=0,1!)
%ifndef TP1_FULLWIDTH_LEGACY
    cmp     dword [rel df2_mode], 1
    jne     .t1_df2_ffn_seq
    ; 10 (Dual VFP6): ffn_gate+up+SwiGLU [544x2]=1088 CTAs -> DF2_GATE_F32_OFF & DF2_UP_F32_OFF
    EMIT_Q  k_gemv_bn8_ffn_swiglu_vfp6_dual_sm70, (8704 / 16), 2, 256, 64, 0x2400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_GATE_F32_OFF]
    mov     [rdx + 0x160], r8                   ; out0_va (136 KiB <= 320 KiB)
    mov     r8, [r15 + DF2_G_GATE*8]
    mov     [rdx + 0x168], r8                   ; w0a
    mov     r8, [rel g_tp1_scratch_va]
    add     r8, TP1_XNORM_OFF
    mov     [rdx + 0x170], r8                   ; shared read-only X_norm
    mov     qword [rdx + 0x178], 0
    mov     dword [rdx + 0x180], 8704
    mov     dword [rdx + 0x184], 5120
    mov     dword [rdx + 0x188], 0
    mov     dword [rdx + 0x198], 8
    mov     r8, [r15 + DF2_G_UP*8]
    mov     [rdx + 0x1a0], r8                   ; w1a
    lea     r8, [rcx + DF2_UP_F32_OFF]
    mov     [rdx + 0x1a8], r8                   ; out1_va (136 KiB <= 320 KiB unused!)
    mov     r8, [r15 + 5*128 + DF2_G_GATE*8]
    mov     [rdx + 0x1b0], r8                   ; w0b
    mov     r8, [r15 + 5*128 + DF2_G_UP*8]
    mov     [rdx + 0x1b8], r8                   ; w1b
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_df2_dffn_p7
    mov     edi, 7
    call    mark_prof
.t1_df2_dffn_p7:
%endif

    ; 13 (Dual VFP6): ffn_down [160x2]=320 CTAs -> TP1_PART0_OFF & TP1_PART1_OFF!
    EMIT_Q  k_gemv_bn8_vfp6_db_dual_sm70, 160, 2, 256, 64, 0x2400
    mov     rcx, [r12 + G_ACT_VA]
    mov     r9,  [rel g_tp1_scratch_va]
    lea     r8, [r9 + TP1_PART0_OFF]
    mov     [rdx + 0x160], r8
    mov     r8, [r15 + DF2_G_DOWN*8]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + DF2_GATE_F32_OFF]
    mov     [rdx + 0x170], r8
    mov     qword [rdx + 0x178], 0
    mov     dword [rdx + 0x180], 5120
    mov     dword [rdx + 0x184], 8704
    mov     dword [rdx + 0x188], 5120
    mov     dword [rdx + 0x18c], 0
    mov     dword [rdx + 0x190], 1
    mov     dword [rdx + 0x194], 0
    mov     dword [rdx + 0x198], 8
    lea     r8, [r9 + TP1_PART1_OFF]
    mov     [rdx + 0x1a0], r8
    mov     r8, [r15 + 5*128 + DF2_G_DOWN*8]
    mov     [rdx + 0x1a8], r8
    lea     r8, [rcx + DF2_UP_F32_OFF]
    mov     [rdx + 0x1b0], r8
    jmp     .t1_df2_ffn_done
.t1_df2_ffn_seq:
%endif
    xor     ebp, ebp
.t1_df2_ffn_hg:
    mov     eax, ebp
    imul    eax, 5
    add     eax, r14d
    shl     eax, 7
    lea     r15, [rel df2_gpu_layers]
    add     r15, rax
    lea     rbx, [rel df2_gpu_layers_sc]
    add     rbx, rax

    cmp     dword [rel df2_mode], 1
    jne     .t1_df2_ffn_fp8
    ; V100-FP6 drafter: fused 1-QMD Split-Lane ffn_gate+ffn_up+SwiGLU -> FP16 DF2_GATE_F32_OFF
    EMIT_Q  k_gemv_bn8_ffn_swiglu_vfp6_sm70, (8704 / 16), 1, 256, 64, 0x2400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_GATE_F32_OFF]
    mov     [rdx + 0x160], r8
    mov     r8, [r15 + DF2_G_GATE*8]
    mov     [rdx + 0x168], r8
    mov     r8, [rel g_tp1_scratch_va]
    add     r8, TP1_XNORM_OFF
    mov     [rdx + 0x170], r8
    mov     qword [rdx + 0x178], 0
    mov     dword [rdx + 0x180], 8704
    mov     dword [rdx + 0x184], 5120
    mov     dword [rdx + 0x188], 0
    mov     dword [rdx + 0x198], 8
    mov     r8, [r15 + DF2_G_UP*8]
    mov     [rdx + 0x1a0], r8
    jmp     .t1_df2_ffn_sw_dn
.t1_df2_ffn_fp8:
    ; FP8-E4M3 drafter: gate + up + swiglu -> ACT_XF16_OFF (TP1_XNORM_OFF untouched!)
    push    qword 0
    push    qword 8
    push    qword 5120
    mov     rdi, [r12 + G_ACT_VA]
    add     rdi, DF2_GATE_F32_OFF
    mov     rsi, [r15 + DF2_G_GATE*8]
    mov     rdx, [rbx + DF2_G_GATE*8]
    mov     rcx, [rel g_tp1_scratch_va]
    add     rcx, TP1_XNORM_OFF
    xor     r8d, r8d
    mov     r9d, 8704
    call    emit_df2_rd32_gemm
    add     rsp, 24

    push    qword 0
    push    qword 8
    push    qword 5120
    mov     rdi, [r12 + G_ACT_VA]
    add     rdi, DF2_UP_F32_OFF
    mov     rsi, [r15 + DF2_G_UP*8]
    mov     rdx, [rbx + DF2_G_UP*8]
    mov     rcx, [rel g_tp1_scratch_va]
    add     rcx, TP1_XNORM_OFF
    xor     r8d, r8d
    mov     r9d, 8704
    call    emit_df2_rd32_gemm
    add     rsp, 24

    EMIT_Q  k_swiglu_batch_f16_q38, 136, 1, 128, 40, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + DF2_GATE_F32_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + DF2_UP_F32_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + ACT_DF2_DUMMY_ST_OFF]
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], 8704
.t1_df2_ffn_sw_dn:
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_df2_pm7
    test    ebp, ebp
    jnz     .t1_df2_pm7
    mov     edi, 7
    call    mark_prof
.t1_df2_pm7:
%endif

    ; 13. ffn_down (M=5120, K=8704) -> TP1_PART{0|1}_OFF
    push    qword 0
    push    qword 8
    push    qword 8704
    mov     rdi, [rel g_tp1_scratch_va]
    add     rdi, TP1_PART0_OFF
    test    ebp, ebp
    jz      .t1_df2_fd_dst
    add     rdi, (TP1_PART1_OFF - TP1_PART0_OFF)
.t1_df2_fd_dst:
    mov     rsi, [r15 + DF2_G_DOWN*8]
    mov     rdx, [rbx + DF2_G_DOWN*8]
    mov     rcx, [r12 + G_ACT_VA]
    cmp     dword [rel df2_mode], 1
    jne     .t1_df2_fd_xf
    add     rcx, DF2_GATE_F32_OFF
    jmp     .t1_df2_fd_xok
.t1_df2_fd_xf:
    add     rcx, ACT_XF16_OFF
.t1_df2_fd_xok:
    xor     r8d, r8d
    mov     r9d, 5120
    call    emit_df2_rd32_gemm
    add     rsp, 24

    inc     ebp
    cmp     ebp, 2
    jl      .t1_df2_ffn_hg
.t1_df2_ffn_done:

    ; Restore half-0 / shared layer ptr for l = r14d
    mov     eax, r14d
    shl     eax, 7
    lea     r15, [rel df2_gpu_layers]
    add     r15, rax

    ; 14. Local AR #2 + ffn_conv.finish + res + next_norm/out_norm (my_flag_va=0, flags=5)
    EMIT_Q  k_df2_ar_conv_res_norm_f32_sm70, 8, 1, 640, 64, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    mov     qword [rdx + 0x160], 0
    mov     qword [rdx + 0x168], 0
    lea     r8, [rcx + DF2_NORM_F32_OFF]
    cmp     r14d, 4
    jb      .t1_df2_ar2_f32
    xor     r8d, r8d                            ; l==4: nothing reads DF2_NORM_F32_OFF in Phase 2C
.t1_df2_ar2_f32:
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + DF2_RES_F32_OFF]
    mov     [rdx + 0x178], r8
    mov     r9, [rel g_tp1_scratch_va]
    lea     r8, [r9 + TP1_PART0_OFF]
    mov     [rdx + 0x180], r8
    lea     r8, [r9 + TP1_PART1_OFF]
    mov     [rdx + 0x188], r8
    mov     r8, [r15 + DF2_G_FFN_CBASE*8]
    mov     [rdx + 0x190], r8
    lea     r8, [rcx + DF2_DYN_FIN_OFF]
    mov     [rdx + 0x198], r8
    cmp     r14d, 4
    je      .t1_df2_outn
    mov     r8, [r15 + 128 + DF2_G_ATTN_NORM*8]
    jmp     .t1_df2_nn_ok
.t1_df2_outn:
    mov     r8, [rel df2_gpu_out_norm]
.t1_df2_nn_ok:
    mov     [rdx + 0x1a0], r8
    mov     qword [rdx + 0x1a8], 0
    mov     qword [rdx + 0x1b0], 0
    mov     qword [rdx + 0x1b8], 0
    mov     dword [rdx + 0x1c0], 0
    mov     dword [rdx + 0x1c4], 5
    mov     dword [rdx + 0x1c8], 8
    mov     dword [rdx + 0x1cc], 0
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x1d0], r8
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .t1_df2_pm8
    mov     edi, 8
    call    mark_prof
.t1_df2_pm8:
    cmp     r14d, 4
    jne     .t1_df2_pm9
    mov     edi, 9
    call    mark_prof
.t1_df2_pm9:
%endif

    inc     r14d
    cmp     r14d, 5
    jl      .t1_df2_lay

    ; ===================== PHASE 2C (100% LOCAL ON GPU 0!) ========================
    ; 1. sel_hidden (M=256, K=5120, B=7, sk=DF2_SELH_SK) -> ACT_SK_OFF (untouched by lm_head!)
    push    qword 0
    push    qword 7
    push    qword 5120
    mov     rcx, [r12 + G_ACT_VA]
%if DF2_SELH_SK > 1
    lea     rdi, [rcx + ACT_SK_OFF]
%else
    lea     rdi, [rcx + DF2_H_PROJ_OFF]
%endif
    mov     rsi, [rel df2_gpu_sel_hid]
    mov     rdx, [rel df2_gpu_sel_hid_sc]
    add     rcx, (ACT_XF16_OFF + 10240)
    xor     r8d, r8d
    mov     r9d, 256
    mov     eax, DF2_SELH_SK
    call    emit_df2_rd32_gemm_sk
    add     rsp, 24
%ifdef PROFILE_QMD
    mov     edi, 10
    call    mark_prof
%endif

    ; Determine draft LM-head mode in r14d:
    ;   g_lmh_1bit_active != 0 -> r14d = g_lmh_1bit_kg (256/512, < VOCAB_HALF)
    ;   FR-Spec active         -> r14d = 16384 or 32768 (< VOCAB_HALF)
    ;   Full 248K              -> r14d = VOCAB_HALF (124160)
    cmp     dword [rel g_lmh_1bit_active], 0
    je      .t1_p2c_chk_fr
    mov     r14d, [rel g_lmh_1bit_kg]
    jmp     .t1_p2c_lmh_lp_init
.t1_p2c_chk_fr:
    mov     r14d, VOCAB_HALF
    cmp     qword [rel st_gpu_perm_lut + GSLOT_VA], 0
    je      .t1_p2c_lmh_lp_init
    mov     eax, [rel g_frspec_m]
    cmp     eax, 0
    jle     .t1_p2c_lmh_lp_init
    cmp     eax, VOCAB_HALF
    jae     .t1_p2c_lmh_lp_init
    mov     r14d, eax

.t1_p2c_lmh_lp_init:
    ; 2. Draft LM-head for half 0 -> TP1_DF2_T16A_{VAL,ID}_OFF, half 1 -> TP1_DF2_T16B_{VAL,ID}_OFF
    xor     ebp, ebp
.t1_p2c_lmh_hg:
    cmp     dword [rel g_lmh_1bit_active], 0
    jne     .t1_p2c_1bit
    cmp     r14d, VOCAB_HALF
    jb      .t1_p2c_frspec

    ; --- Branch A: Full 248K persistent 8-warp Top-16 ---
    EMIT_Q  k_lmhead_b8_hmma_i8g64_8w_sm70, Q19_LM_GRID, 1, 256, 64, 0x2a00
    mov     qword [rdx + 0x160], 0
    mov     rax, rbp
    shl     rax, 4
    lea     r8, [rel q38_gpu_lmhead]
    mov     r8, [r8 + rax + GSLOT_VA]
    mov     [rdx + 0x168], r8
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF + 10240]
    mov     [rdx + 0x170], r8
    mov     qword [rdx + 0x178], 0
    mov     qword [rdx + 0x180], 0
    mov     qword [rdx + 0x188], 0
    mov     dword [rdx + 0x190], VOCAB_HALF
    imul    r8d, ebp, VOCAB_HALF
    mov     [rdx + 0x194], r8d
    mov     dword [rdx + 0x198], Q19_LM_GRID
    mov     dword [rdx + 0x19c], 1
    mov     dword [rdx + 0x1a0], 7
    mov     r9, [rel g_tp1_scratch_va]
    lea     r8, [r9 + TP1_DF2_T16A_VAL_OFF]
    lea     r10, [r9 + TP1_DF2_T16A_ID_OFF]
    test    ebp, ebp
    jz      .t1_p2c_fl_dst
    lea     r8, [r9 + TP1_DF2_T16B_VAL_OFF]
    lea     r10, [r9 + TP1_DF2_T16B_ID_OFF]
.t1_p2c_fl_dst:
    mov     [rdx + 0x1a8], r8
    mov     [rdx + 0x1b0], r10
    mov     dword [rdx + 0x1b8], 0
    jmp     .t1_p2c_lmh_nxt

.t1_p2c_frspec:
    ; --- Branch B: Diamond FR-Spec 32K/64K + 512 Supplement + Bitonic Top-16 ---
    mov     edx, r14d
    shr     edx, 5
    mov     ecx, 1
    mov     r8d, 256
    mov     r9d, 64
    push    qword 0x2400
    lea     rsi, [rel k_gemv_bn8_hmma_i8g64_8w_sm70]
    call    emit_qmd
    add     rsp, 8
    mov     r8, [r12 + G_WF16_VA]
    mov     [rdx + 0x160], r8
    mov     rax, rbp
    shl     rax, 4
    lea     r8, [rel q38_gpu_lmhead]
    mov     r8, [r8 + rax + GSLOT_VA]
    mov     [rdx + 0x168], r8
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF + 10240]
    mov     [rdx + 0x170], r8
    mov     qword [rdx + 0x178], 0
    mov     dword [rdx + 0x180], VOCAB_HALF
    mov     dword [rdx + 0x184], 5120
    mov     [rdx + 0x188], r14d
    mov     dword [rdx + 0x18c], 0
    mov     dword [rdx + 0x190], 1
    mov     [rdx + 0x194], r14d
    mov     dword [rdx + 0x198], 7

    EMIT_Q  k_dflash_supp_score_i8g64_sm70, 32, 7, 128, 64, 0
    mov     r8, [r12 + G_WF16_VA]
    add     r8, 0x400000
    mov     [rdx + 0x160], r8
    mov     rax, rbp
    shl     rax, 4
    lea     r8, [rel q38_gpu_lmhead]
    mov     r8, [r8 + rax + GSLOT_VA]
    mov     [rdx + 0x168], r8
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF + 10240]
    mov     [rdx + 0x170], r8
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, CTRL_DF2_SUPP_ROWS_OFF
    test    ebp, ebp
    jz      .t1_p2c_sr_ok
    add     r8, (CTRL_DF2_SUPP_ROWS_TP1_OFF - CTRL_DF2_SUPP_ROWS_OFF)
.t1_p2c_sr_ok:
    mov     [rdx + 0x178], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x180], r8
    mov     dword [rdx + 0x188], 5120
    mov     dword [rdx + 0x18c], 0
    mov     dword [rdx + 0x190], 7
    mov     dword [rdx + 0x194], 512
    mov     dword [rdx + 0x198], VOCAB_HALF

    EMIT_Q  k_warp_bitonic_top16_merge_sm70, 7, 1, 256, 64, 0x400
    mov     r9, [rel g_tp1_scratch_va]
    lea     r8, [r9 + TP1_DF2_T16A_VAL_OFF]
    lea     r10, [r9 + TP1_DF2_T16A_ID_OFF]
    test    ebp, ebp
    jz      .t1_p2c_bt_dst
    lea     r8, [r9 + TP1_DF2_T16B_VAL_OFF]
    lea     r10, [r9 + TP1_DF2_T16B_ID_OFF]
.t1_p2c_bt_dst:
    mov     [rdx + 0x160], r8
    mov     [rdx + 0x168], r10
    mov     r8, [r12 + G_WF16_VA]
    mov     [rdx + 0x170], r8
    add     r8, 0x400000
    mov     [rdx + 0x178], r8
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, CTRL_DF2_SUPP_IDS_OFF
    mov     [rdx + 0x180], r8
    mov     r8, [rel st_gpu_perm_lut + GSLOT_VA]
    mov     [rdx + 0x188], r8
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x190], r8
    mov     [rdx + 0x198], r14d
    mov     dword [rdx + 0x19c], 0
    mov     dword [rdx + 0x1a0], 7
    imul    r8d, ebp, VOCAB_HALF
    mov     [rdx + 0x1a4], r8d
    mov     [rdx + 0x1a8], r14d
    mov     dword [rdx + 0x1ac], 512
    jmp     .t1_p2c_lmh_nxt

.t1_p2c_1bit:
    ; --- Branch C: Multilingual 1-bit lm_head shortlist (--frspec 1bit / 1bit-1k / 1bit-512) ---
    ; Quantize x_f16[1..7] ONCE on ebp == 0 (LMH1B_QBIN_OFF is read-only across scan..top16!)
    test    ebp, ebp
    jnz     .t1_p2c_1b_scan
    EMIT_Q  k_lmh_1bit_quant_q_sm70, 7, 1, 256, 48, 0x5100
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_QBIN_OFF
    mov     [rdx + 0x160], r8
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF + 10240]
    mov     [rdx + 0x168], r8
    mov     dword [rdx + 0x170], 5120
    mov     dword [rdx + 0x174], 7
    mov     dword [rdx + 0x178], 0
.t1_p2c_1b_scan:
    EMIT_Q  k_lmh_1bit_scan_q2_sm70, LMH1B_SCAN_GRID_X, 1, 256, 64, 0x2400
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_ORD15_OFF
    mov     [rdx + 0x160], r8
    lea     r9, [rel g_lmh_1bit_va]
    mov     r8, [r9 + rbp*8]
    mov     [rdx + 0x168], r8
    add     r8, LMH1B_RN_OFF
    mov     [rdx + 0x170], r8
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_QBIN_OFF
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], LMH1B_M_TILES
    mov     dword [rdx + 0x184], LMH1B_K_CHUNKS
    mov     dword [rdx + 0x188], 7

    EMIT_Q  k_lmh_1bit_part_topk_sm70, LMH1B_PART_GRID_X, 7, 256, 48, 0
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_PCAND_OFF
    mov     [rdx + 0x160], r8
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_ORD15_OFF
    mov     [rdx + 0x168], r8
    mov     dword [rdx + 0x170], VOCAB_HALF
    mov     dword [rdx + 0x174], LMH1B_PART_GRID_X
    mov     dword [rdx + 0x178], 7

    EMIT_Q  k_lmh_1bit_bsearch_sel_sm70, 7, 1, 256, 48, 0x100
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_IDX_OFF
    mov     [rdx + 0x160], r8
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_PCAND_OFF
    mov     [rdx + 0x168], r8
    mov     dword [rdx + 0x170], LMH1B_PART_NCAND
    mov     [rdx + 0x174], r14d
    mov     dword [rdx + 0x178], 7

    mov     edx, r14d
    add     edx, 3
    shr     edx, 2
    mov     ecx, 7
    mov     r8d, 32
    mov     r9d, 64
    push    qword 0
    lea     rsi, [rel k_lmh_1bit_rerank_i8g64_sm70]
    call    emit_qmd
    add     rsp, 8
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_LOGITS_OFF
    mov     [rdx + 0x160], r8
    mov     rax, rbp
    shl     rax, 4
    lea     r8, [rel q38_gpu_lmhead]
    mov     r8, [r8 + rax + GSLOT_VA]
    mov     [rdx + 0x168], r8
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF + 10240]
    mov     [rdx + 0x170], r8
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_IDX_OFF
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], 5120
    mov     [rdx + 0x184], r14d
    mov     dword [rdx + 0x188], 7
    mov     dword [rdx + 0x18c], VOCAB_HALF

    EMIT_Q  k_lmh_1bit_top16_sm70, 7, 1, 256, 48, 0x400
    mov     r9, [rel g_tp1_scratch_va]
    lea     r8, [r9 + TP1_DF2_T16A_VAL_OFF]
    lea     r10, [r9 + TP1_DF2_T16A_ID_OFF]
    test    ebp, ebp
    jz      .t1_p2c_1b_dst
    lea     r8, [r9 + TP1_DF2_T16B_VAL_OFF]
    lea     r10, [r9 + TP1_DF2_T16B_ID_OFF]
.t1_p2c_1b_dst:
    mov     [rdx + 0x160], r8
    mov     [rdx + 0x168], r10
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_LOGITS_OFF
    mov     [rdx + 0x170], r8
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_IDX_OFF
    mov     [rdx + 0x178], r8
    mov     r8, [rel st_gpu_perm_lut + GSLOT_VA]
    mov     [rdx + 0x180], r8
    mov     [rdx + 0x188], r14d
    mov     dword [rdx + 0x18c], 7
    imul    r8d, ebp, VOCAB_HALF
    mov     [rdx + 0x190], r8d
    mov     dword [rdx + 0x194], VOCAB_HALF

.t1_p2c_lmh_nxt:
    inc     ebp
    cmp     ebp, 2
    jl      .t1_p2c_lmh_hg

%ifdef PROFILE_QMD
    mov     edi, 11
    call    mark_prof
    mov     edi, 12
    call    mark_prof
    mov     edi, 13
    call    mark_prof
%endif

    ; 3. Merge half-0 + half-1 Top-16 directly into CPU-cached G_CTRL_VA[0] (0 D2H DMAs, 0 NVLink!)
    EMIT_Q  k_df2_top16_merge_sm70, 7, 1, 256, 48, 0x8400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_CTRL_VA]
    lea     r8, [rcx + CTRL_DF2_T16_VAL_OFF]    ; host-mapped out_unary_va   (448 B)
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + CTRL_DF2_T16_ID_OFF]     ; host-mapped out_cand_id_va (448 B)
    mov     [rdx + 0x168], r8
    mov     r9, [rel g_tp1_scratch_va]
    lea     r8, [r9 + TP1_DF2_T16A_VAL_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [r9 + TP1_DF2_T16A_ID_OFF]
    mov     [rdx + 0x178], r8
    lea     r8, [r9 + TP1_DF2_T16B_VAL_OFF]
    mov     [rdx + 0x180], r8
    lea     r8, [r9 + TP1_DF2_T16B_ID_OFF]
    mov     [rdx + 0x188], r8
    mov     eax, (Q19_LM_GRID * 16)
    mov     ecx, VOCAB_HALF
    cmp     r14d, VOCAB_HALF
    jae     .t1_p2c_t16_set
    mov     eax, 16                             ; FR-Spec / 1-bit already reduced to 16 canonical/half!
    xor     ecx, ecx
.t1_p2c_t16_set:
    mov     [rdx + 0x190], eax
    mov     [rdx + 0x194], eax
    mov     dword [rdx + 0x198], 3
    mov     dword [rdx + 0x19c], 0
    mov     [rdx + 0x1a0], ecx

    ; Optional remap of 7x16 merged IDs in-place in G_CTRL_VA[0] when full 248K persistent lm_head used FR-Spec perm_lut
    cmp     r14d, VOCAB_HALF
    jb      .t1_p2c_no_remap
    mov     r9, [rel st_gpu_perm_lut + GSLOT_VA]
    test    r9, r9
    jz      .t1_p2c_no_remap
    EMIT_Q  k_frspec_remap_top16_sm70, 1, 1, 128, 32, 0
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_CTRL_VA]
    lea     r8, [rcx + CTRL_DF2_T16_ID_OFF]     ; host-mapped [7, 16] u32 in-place!
    mov     [rdx + 0x160], r8
    mov     [rdx + 0x168], r8
    mov     r8, [rel st_gpu_perm_lut + GSLOT_VA]
    mov     [rdx + 0x170], r8
    mov     dword [rdx + 0x178], 112
    mov     dword [rdx + 0x17c], 4
    mov     dword [rdx + 0x180], 0
    mov     dword [rdx + 0x184], VOCAB_SIZE
.t1_p2c_no_remap:

    ; 4. Gather 112 candidate successor rows locally -> TP1_DF2_SUCC_EMB_OFF (ZERO NVLink barrier!)
    EMIT_Q  k_df2_sel_gather_succ_sm70, 112, 1, 256, 32, 0x400
    mov     r8, [rel g_tp1_scratch_va]
    add     r8, TP1_DF2_SUCC_EMB_OFF
    mov     [rdx + 0x160], r8
    mov     rcx, [r12 + G_CTRL_VA]
    lea     r8, [rcx + CTRL_DF2_T16_ID_OFF]     ; host-mapped cand_id[112] (L2-hot!)
    mov     [rdx + 0x168], r8
    mov     r8, [rel df2_gpu_sel_succ]
    mov     [rdx + 0x170], r8
    mov     dword [rdx + 0x178], VOCAB_SIZE

    ; 5. 4-way pipelined local selector walk -> G_CTRL_VA[0] + CTRL_DF2_VERIFY_OFF
    EMIT_Q  k_df2_selector_walk_fast_sm70, 1, 1, 256, 48, 0x1000
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     r8, [r12 + G_CTRL_VA]
    lea     r9, [r8 + CTRL_DF2_VERIFY_OFF]
    mov     [rdx + 0x160], r9
    lea     r9, [r8 + CTRL_DF2_T16_VAL_OFF]     ; host-mapped unary[7, 16] (L2-hot!)
    mov     [rdx + 0x168], r9
    lea     r9, [r8 + CTRL_DF2_T16_ID_OFF]      ; host-mapped cand_id[7, 16] (L2-hot!)
    mov     [rdx + 0x170], r9
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_H_PROJ_OFF]
    xor     r9d, r9d
%if DF2_SELH_SK > 1
    lea     r8, [rcx + ACT_SK_OFF]
    mov     r9d, DF2_SELH_SK
%endif
    mov     [rdx + 0x178], r8
    mov     [rdx + 0x1a0], r9d
    mov     r8, [rel df2_gpu_sel_pred]
    mov     [rdx + 0x180], r8
    mov     r8, [rel g_tp1_scratch_va]
    add     r8, TP1_DF2_SUCC_EMB_OFF
    mov     [rdx + 0x188], r8
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x190], r8
    mov     dword [rdx + 0x198], VOCAB_SIZE
    mov     dword [rdx + 0x19c], 0

    mov     rdi, [r12 + G_DF2_DRF_FIRST]
    mov     rsi, [r12 + G_DF2_DRF_LAST]
    mov     edx, CTRL_PB_DF2_DRF_OFF
    call    finalize_df2_pb

    ; ===================== GRAPH 5: q38_gdn_flush_graph (96 QMDs = 2x48) ==========
    mov     eax, [r12 + G_NQMD]
    mov     [r12 + G_CUR_GSTART], eax
    mov     dword [rel g_building_b8], 5
    xor     ebp, ebp                            ; hg = 0, 1
.t1_fls_hg:
    xor     r14d, r14d                          ; gdn_idx = 0..47
.t1_fls_lp:
    EMIT_Q  k_delta128_flush_tail_sm70, 192, 1, 128, 64, 0x400
    mov     r10, [r12 + G_ST_VA]
    mov     r11, [r12 + G_DF2_AUX_VA]
    add     r11, DF2_MECHD_OFF
    test    ebp, ebp
    jz      .t1_fls_base_ok
    mov     r10, [rel g_tp1_st_va]
    mov     r11, [rel g_tp1_df2_aux_va]
    add     r11, TP1_DF2_MECHD1_OFF
.t1_fls_base_ok:
    mov     r8, r14
    imul    r8, ST_SSM_LAYER
    add     r8, r10
    add     r8, ST_SSM_OFF
    mov     [rdx + 0x160], r8
    mov     r9, r14
    imul    r9, MECHD_LAYER_STRIDE
    add     r9, r11
    lea     r8, [r9 + MECHD_KVPOST_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [r9 + MECHD_GBLOG_OFF]
    mov     [rdx + 0x170], r8
    mov     r8, r14
    imul    r8, ST_CONV_LAYER
    add     r8, r10
    mov     [rdx + 0x178], r8
    lea     r8, [r9 + MECHD_CONVH_OFF]
    mov     [rdx + 0x180], r8
    mov     r8, [r12 + G_ACT_VA]
    add     r8, ACT_STATE_OFF
    mov     [rdx + 0x188], r8
    inc     r14d
    cmp     r14d, 48
    jl      .t1_fls_lp

    inc     ebp
    cmp     ebp, 2
    jl      .t1_fls_hg

    mov     rdi, [r12 + G_DF2_FLS_FIRST]
    mov     rsi, [r12 + G_DF2_FLS_LAST]
    mov     edx, CTRL_PB_DF2_FLS_OFF
    call    finalize_df2_pb

    mov     dword [rel g_building_b8], 0
    pop     r15
    pop     r14
    pop     rbp
    pop     rbx
    ret
