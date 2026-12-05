; ============================================================================
; dflash2_runtime.inc - DFlash2 Graph Builders & Lossless Speculative Runtime
;                       Included by qwen38_engine.asm (Zero overhead when off!)
; ============================================================================

q38_get_stage_va:
    mov     rax, [rel g_zero_stage]
    ret

q38_repack_q8_0_planar:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40

    mov     [rsp + 0], edi
    mov     [rsp + 8], rsi
    mov     [rsp + 16], rdx
    mov     [rsp + 24], ecx
    test    ecx, ecx
    jz      .rqp_fail

    call    gpu_set_active
    mov     eax, [rsp + 0]
    imul    rax, G_STRIDE
    lea     r12, [rel g_dev]
    add     r12, rax
    mov     rbx, [r12 + G_QMD_VA]

    lea     rsi, [rel k_repack_q8_0_planar_sm70]
    lea     rax, [rel sass_kernels_start]
    sub     rsi, rax
    add     rsi, [r12 + G_PROG_VA]

    mov     rdi, rbx
    mov     rdx, 4096
    lea     rcx, [rbx + QSLOT_CBUF_OFF]
    mov     r8d, 32
    mov     r9d, 0x400
    call    gpu_fill_qmd_base

    mov     eax, [rbx + 17*4]
    and     eax, ~(0x7f << 18)
    or      eax, (0x11 << 18)
    mov     [rbx + 17*4], eax
    mov     eax, [rbx + 20*4]
    and     eax, ~(0x7f << 17)
    or      eax, (0x11 << 17)
    mov     [rbx + 20*4], eax
    mov     dword [rbx + 11*4], QMD_DW11_SYSMEMBAR

    mov     eax, [rsp + 24]
    add     eax, 31
    shr     eax, 5
    mov     [rbx + 12*4], eax
    mov     dword [rbx + 13*4], 1
    mov     dword [rbx + 14*4], 1
    mov     dword [rbx + 18*4], ((128 << 16) | QMD_VERSION_V02_02)

    lea     rdx, [rbx + QSLOT_CBUF_OFF]
    mov     rax, [rsp + 8]
    mov     [rdx + 0x160], rax
    mov     rax, [rsp + 16]
    mov     [rdx + 0x168], rax
    mov     eax, [rsp + 24]
    mov     [rdx + 0x170], eax

    inc     qword [r12 + G_SEM_SEQ]
    mov     rax, [r12 + G_SEM_SEQ]
    mov     rcx, [r12 + G_CTRL_VA]
    add     rcx, CTRL_SEM_OFF
    or      dword [rbx + 4*4], QMD_DW4_REL0_EN
    mov     [rbx + QMD_REL0_ADDR_LO_OFF], ecx
    shr     rcx, 32
    and     ecx, 0xff
    or      ecx, QMD_REL0_STRUCT_1W
    mov     [rbx + QMD_REL0_ADDR_HI_OFF], ecx
    mov     [rbx + QMD_REL0_PAYLOAD_OFF], eax

    mov     r8, [r12 + G_CTRL_VA]
    xor     ecx, ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_INV_SHADER_CACHES_NO_WFI, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC3C0_INV_ALL_CACHES_VAL
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_INVALIDATE_SKED_CACHES, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_SEND_PCAS_A, 1)
    inc     ecx
    mov     rax, rbx
    shr     rax, 8
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_SEND_SIGNALING_PCAS_B, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC3C0_PCAS_INVALIDATE_SCHEDULE

    mfence
    mov     eax, [rbx + QMD_REL0_PAYLOAD_OFF]
    lfence
    sfence

    mov     rdi, r8
    mov     esi, 8
    call    gpu_submit_compute

    mov     rdi, [r12 + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, [r12 + G_SEM_SEQ]
    call    gpu_wait_u64
    test    rax, rax
    js      .rqp_fail
    xor     eax, eax
    jmp     .rqp_ret
.rqp_fail:
    mov     rax, -1
.rqp_ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

df2_is_tap_layer:
    cmp     edi, 5
    je      .y
    cmp     edi, 19
    je      .y
    cmp     edi, 33
    je      .y
    cmp     edi, 47
    je      .y
    cmp     edi, 61
    je      .y
    xor     eax, eax
    ret
.y:
    mov     eax, 1
    ret

df2_tap_info:
    xor     eax, eax
    xor     edx, edx
    cmp     dword [rel df2_enabled], 0
    je      .ret
    mov     r8, [r12 + G_DF2_AUX_VA]
    add     r8, DF2_TAP_OFF
    test    esi, esi
    jnz     .r1
    cmp     edi, 5
    jne     .r0_19
    mov     rax, r8
    mov     edx, 1
    ret
.r0_19:
    cmp     edi, 19
    jne     .r0_33
    lea     rax, [r8 + 20480]
    mov     edx, 1
    ret
.r0_33:
    cmp     edi, 33
    jne     .ret
    lea     rax, [r8 + 40960]
    mov     edx, 2
    ret
.r1:
    cmp     edi, 33
    jne     .r1_47
    mov     rax, r8
    mov     edx, 3
    ret
.r1_47:
    cmp     edi, 47
    jne     .r1_61
    lea     rax, [r8 + 10240]
    mov     edx, 1
    ret
.r1_61:
    cmp     edi, 61
    jne     .ret
    lea     rax, [r8 + 30720]
    mov     edx, 1
.ret:
    ret

fill_df2_rope:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 24

    mov     r12, rdi
    mov     r13, rsi
    mov     r14d, edx
    mov     ebx, ecx
    xor     ebp, ebp
.t_lp:
    cmp     ebp, ebx
    jge     .done
    lea     eax, [r14d + ebp]
    cvtsi2sd xmm1, eax
    movsd   [rsp + 8], xmm1
    xor     ecx, ecx
    lea     rdx, [rel g_df2_inv_freq]
.i_lp:
    movsd   xmm0, [rsp + 8]
    mulsd   xmm0, [rdx + rcx*8]
    movsd   [rsp + 0], xmm0
    fld     qword [rsp + 0]
    fsincos
    mov     eax, ebp
    shl     eax, 6
    add     eax, ecx
    fstp    dword [rsp + 16]
    fstp    dword [rsp + 20]
    mov     r8d, [rsp + 16]
    mov     r9d, [rsp + 20]
    mov     [r12 + rax*4], r8d
    mov     [r12 + rax*4 + 0x800], r9d
    mov     [r13 + rax*4], r8d
    mov     [r13 + rax*4 + 0x800], r9d
    inc     ecx
    cmp     ecx, 64
    jl      .i_lp
    inc     ebp
    jmp     .t_lp
.done:
    add     rsp, 24
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

finalize_df2_pb:
    mov     rcx, [r12 + G_CTRL_VA]
    add     rcx, CTRL_SEM_OFF
    or      dword [rsi + 4*4], QMD_DW4_REL0_EN
    mov     [rsi + QMD_REL0_ADDR_LO_OFF], ecx
    shr     rcx, 32
    and     ecx, 0xff
%ifdef PROFILE_QMD
    cmp     dword [rel g_building_b8], 4
    jne     .fdp_1w
    or      ecx, QMD_REL0_STRUCT_4W
    jmp     .fdp_hi
.fdp_1w:
%endif
    or      ecx, QMD_REL0_STRUCT_1W
.fdp_hi:
    mov     [rsi + QMD_REL0_ADDR_HI_OFF], ecx

    mov     r8, [r12 + G_CTRL_VA]
    add     r8, rdx
    xor     ecx, ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_INV_SHADER_CACHES_NO_WFI, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC3C0_INV_ALL_CACHES_VAL
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_INVALIDATE_SKED_CACHES, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_SEND_PCAS_A, 1)
    inc     ecx
    mov     rax, rdi
    shr     rax, 8
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_SEND_SIGNALING_PCAS_B, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC3C0_PCAS_INVALIDATE_SCHEDULE

    mfence
    mov     eax, [rsi + QMD_REL0_PAYLOAD_OFF]
    lfence
    ret

emit_df2_phase2a:
    EMIT_Q  k_df2_quant_f32_to_q8_1_sm70, 50, 8, 256, 32, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_TAP_QS_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + DF2_TAP_D_OFF]
    mov     [rdx + 0x168], r8
    mov     r8, [r12 + G_DF2_AUX_VA]
    add     r8, DF2_TAP_OFF
    mov     [rdx + 0x170], r8
    mov     r8, [r12 + G_ACT_VA]
    add     r8, ACT_STATE_OFF
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], 12800
    mov     dword [rdx + 0x184], 8
    mov     dword [rdx + 0x188], 48
%ifdef PROFILE_QMD
    mov     edi, 14
    call    mark_prof
%endif

    EMIT_Q  k_df2_gemm_q8_0_q8_1_b8_sm70, 640, 1, 128, 64, 0x1400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_DF2_PART0_OFF
    mov     [rdx + 0x160], r8
    lea     r9, [rel df2_gpu_fc]
    mov     r8, [r9 + r13*8]
    mov     [rdx + 0x168], r8
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_TAP_QS_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + DF2_TAP_D_OFF]
    mov     [rdx + 0x178], r8
    mov     r8, [r12 + G_ACT_VA]
    add     r8, ACT_STATE_OFF
    mov     [rdx + 0x180], r8
    mov     dword [rdx + 0x188], 5120
    mov     dword [rdx + 0x18c], 12800
    mov     dword [rdx + 0x190], 5120
    mov     dword [rdx + 0x194], 8
    mov     dword [rdx + 0x198], 48

    EMIT_Q  k_df2_ar_conv_res_norm_f32_sm70, 8, 1, 640, 64, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_CTX_QS_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + DF2_CTX_D_OFF]
    mov     [rdx + 0x168], r8
    mov     qword [rdx + 0x170], 0
    mov     qword [rdx + 0x178], 0
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_DF2_PART0_OFF
    mov     [rdx + 0x180], r8
    mov     r8, [rbp + G_PEER_VA]
    add     r8, PEER_DF2_PART0_OFF
    mov     [rdx + 0x188], r8
    mov     qword [rdx + 0x190], 0
    mov     qword [rdx + 0x198], 0
    lea     r9, [rel df2_gpu_enc_norm]
    mov     r8, [r9 + r13*8]
    mov     [rdx + 0x1a0], r8
    mov     r8, [r12 + G_ACT_VA]
    add     r8, ACT_STATE_OFF
    mov     [rdx + 0x1a8], r8
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_DF2_SYNC_OFF
    mov     [rdx + 0x1b0], r8
    mov     r8, [rbp + G_PEER_VA]
    add     r8, PEER_DF2_SYNC_OFF
    mov     [rdx + 0x1b8], r8
    mov     dword [rdx + 0x1c0], 1
    mov     dword [rdx + 0x1c4], 2
    mov     dword [rdx + 0x1c8], 8

    EMIT_Q  k_df2_gemm_q8_0_q8_1_b8_sm70, 640, 1, 128, 64, 0x1400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_CTX_5LKV_OFF]
    mov     [rdx + 0x160], r8
    lea     r9, [rel df2_gpu_5l_kv]
    mov     r8, [r9 + r13*8]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + DF2_CTX_QS_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + DF2_CTX_D_OFF]
    mov     [rdx + 0x178], r8
    mov     r8, [r12 + G_ACT_VA]
    add     r8, ACT_STATE_OFF
    mov     [rdx + 0x180], r8
    mov     dword [rdx + 0x188], 5120
    mov     dword [rdx + 0x18c], 5120
    mov     dword [rdx + 0x190], 5120
    mov     dword [rdx + 0x194], 8
    mov     dword [rdx + 0x198], 48

    EMIT_Q  k_df2_qk_norm_rope_ring_sm70, 20, 8, 32, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_CTX_5LKV_OFF]
    mov     [rdx + 0x160], r8
    mov     qword [rdx + 0x168], 0
    mov     r8, [r12 + G_DF2_AUX_VA]
    mov     [rdx + 0x170], r8
    add     r8, DF2_RING_V_OFF
    mov     [rdx + 0x178], r8
    mov     qword [rdx + 0x180], 0
    lea     r9, [rel df2_gpu_knorm_5l]
    mov     r8, [r9 + r13*8]
    mov     [rdx + 0x188], r8
    mov     r8, [r12 + G_ACT_VA]
    add     r8, ACT_DF2_RCOS_CTX_OFF
    mov     [rdx + 0x190], r8
    add     r8, 0x800
    mov     [rdx + 0x198], r8
    mov     r8, [r12 + G_ACT_VA]
    add     r8, ACT_STATE_OFF
    mov     [rdx + 0x1a0], r8
    mov     dword [rdx + 0x1a8], 2
    mov     dword [rdx + 0x1ac], 8
    mov     dword [rdx + 0x1b0], 0
%ifdef PROFILE_QMD
    mov     edi, 0
    call    mark_prof
%endif
    ret

build_df2_graphs:
    push    rbx
    push    rbp
    push    r14
    push    r15
    mov     rbp, rdi                            ; peer_dev

    ; Pre-fill mask token IDs [1..7] in G_CTRL_VA + CTRL_DF2_TOKS_OFF
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, CTRL_DF2_TOKS_OFF
    mov     dword [r8], 0
    mov     eax, [rel df2_mask_tok]
    mov     ecx, 1
.mt_lp:
    mov     [r8 + rcx*4], eax
    inc     ecx
    cmp     ecx, 8
    jl      .mt_lp

    ; ===================== GRAPH 3: df2_ingest_graph (5 QMDs) =====================
    mov     eax, [r12 + G_NQMD]
    mov     [r12 + G_CUR_GSTART], eax
    mov     dword [rel g_building_b8], 3
    call    emit_df2_phase2a
    mov     rdi, [r12 + G_DF2_ING_FIRST]
    mov     rsi, [r12 + G_DF2_ING_LAST]
    mov     edx, CTRL_PB_DF2_ING_OFF
    call    finalize_df2_pb

    ; ===================== GRAPH 4: df2_draft_graph (82/80 QMDs) ==================
    mov     eax, [r12 + G_NQMD]
    mov     [r12 + G_CUR_GSTART], eax
    mov     dword [rel g_building_b8], 4

    ; Phase 2A (QMDs 0..4, early-exits when df2_n_ctx == 0!)
    call    emit_df2_phase2a

    ; Phase 2B Init: QMD 5 = k_embed (block=128 + SYSMEMBAR + DF2_DUMMY_STATE_VA!)
    EMIT_Q  k_embed_q4_k_batch_q38, 5, 8, 128, 48, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_RES_F32_OFF]
    mov     [rdx + 0x160], r8
    mov     rax, r13
    shl     rax, 4
    lea     r9, [rel q38_gpu_embd]
    mov     r8, [r9 + rax + GSLOT_VA]
    mov     [rdx + 0x168], r8
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, CTRL_DF2_TOKS_OFF
    mov     [rdx + 0x170], r8
    mov     r8, [r12 + G_ACT_VA]
    add     r8, ACT_DF2_DUMMY_ST_OFF
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], 8
    mov     dword [rdx + 0x184], 0
    mov     dword [rdx + 0x188], 0
    mov     dword [rdx + 0x18c], 0

    ; QMD 6: Layer 0 attn_norm (norm-only: peer=0, conv=0, res=0, my_flag=0, state=0, B_imm=8)
    EMIT_Q  k_df2_ar_conv_res_norm_f32_sm70, 8, 1, 640, 64, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_NORM_QS_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + DF2_NORM_D_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + DF2_NORM_F32_OFF]
    mov     [rdx + 0x170], r8
    mov     qword [rdx + 0x178], 0
    lea     r8, [rcx + DF2_RES_F32_OFF]
    mov     [rdx + 0x180], r8
    mov     qword [rdx + 0x188], 0
    mov     qword [rdx + 0x190], 0
    mov     qword [rdx + 0x198], 0
    mov     eax, r13d
    imul    eax, 5
    shl     eax, 7
    lea     r9, [rel df2_gpu_layers]
    mov     r8, [r9 + rax + DF2_G_ATTN_NORM*8]
    mov     [rdx + 0x1a0], r8
    mov     qword [rdx + 0x1a8], 0
    mov     qword [rdx + 0x1b0], 0
    mov     qword [rdx + 0x1b8], 0
    mov     dword [rdx + 0x1c0], 0
    mov     dword [rdx + 0x1c4], 0
    mov     dword [rdx + 0x1c8], 8
%ifdef PROFILE_QMD
    mov     edi, 1
    call    mark_prof
%endif

    ; Phase 2B Layers l = 0..4 (14 QMDs/layer)
    xor     r14d, r14d
.df2_l_lp:
    mov     eax, r13d
    imul    eax, 5
    add     eax, r14d
    shl     eax, 7
    lea     r15, [rel df2_gpu_layers]
    add     r15, rax

    ; 1. attn_conv_proj (M=1280, K=5120)
    EMIT_Q  k_df2_gemm_q8_0_q8_1_b8_sm70, 160, 1, 128, 64, 0x1400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_DYN_RAW_OFF]
    mov     [rdx + 0x160], r8
    mov     r8, [r15 + DF2_G_ATTN_CPROJ*8]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + DF2_NORM_QS_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + DF2_NORM_D_OFF]
    mov     [rdx + 0x178], r8
    mov     qword [rdx + 0x180], 0
    mov     dword [rdx + 0x188], 1280
    mov     dword [rdx + 0x18c], 5120
    mov     dword [rdx + 0x190], 1280
    mov     dword [rdx + 0x194], 8
    mov     dword [rdx + 0x198], 0

    ; 2. attn_conv.prepare -> DF2_XPREP_QS/D + DF2_DYN_FIN
    EMIT_Q  k_df2_conv_prepare_q8_sm70, 8, 1, 640, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_XPREP_QS_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + DF2_XPREP_D_OFF]
    mov     [rdx + 0x168], r8
    mov     qword [rdx + 0x170], 0
    lea     r8, [rcx + DF2_NORM_F32_OFF]
    mov     [rdx + 0x178], r8
    mov     r8, [r15 + DF2_G_ATTN_CBASE*8]
    mov     [rdx + 0x180], r8
    lea     r8, [rcx + DF2_DYN_RAW_OFF]
    mov     [rdx + 0x188], r8
    lea     r8, [rcx + DF2_DYN_FIN_OFF]
    mov     [rdx + 0x190], r8
    mov     qword [rdx + 0x198], 0
    mov     dword [rdx + 0x1a0], 8
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .df2_pm2
    mov     edi, 2
    call    mark_prof
.df2_pm2:
%endif

    ; 3. qkv_fused (M=3072, K=5120)
    EMIT_Q  k_df2_gemm_q8_0_q8_1_b8_sm70, 384, 1, 128, 64, 0x1400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_QKV_F32_OFF]
    mov     [rdx + 0x160], r8
    mov     r8, [r15 + DF2_G_QKV*8]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + DF2_XPREP_QS_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + DF2_XPREP_D_OFF]
    mov     [rdx + 0x178], r8
    mov     qword [rdx + 0x180], 0
    mov     dword [rdx + 0x188], 3072
    mov     dword [rdx + 0x18c], 5120
    mov     dword [rdx + 0x190], 3072
    mov     dword [rdx + 0x194], 8
    mov     dword [rdx + 0x198], 0

    ; 4. qk_norm_rope Mode 3 (Block QKV + dynamic RoPE)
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
    mov     r8, [r12 + G_ACT_VA]
    add     r8, ACT_DF2_RCOS_BLK_OFF
    mov     [rdx + 0x190], r8
    add     r8, 0x800
    mov     [rdx + 0x198], r8
    mov     r8, [r12 + G_ACT_VA]
    add     r8, ACT_STATE_OFF
    mov     [rdx + 0x1a0], r8
    mov     dword [rdx + 0x1a8], 3
    mov     dword [rdx + 0x1ac], 8
    mov     dword [rdx + 0x1b0], 0
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .df2_pm3
    mov     edi, 3
    call    mark_prof
.df2_pm3:
%endif

    ; 5a. Q19a-1 Split-K=16 FlashDecoding SWA Stage 1 (256 CTAs -> O_part + ML_part in ACT_SK_OFF)
    EMIT_Q  k_df2_swa_attn_b8_splitk_sm70, 16, 16, 256, 64, 0x2000
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8                   ; sk_buf_va
    lea     r8, [rcx + DF2_Q_BLK_F32_OFF]
    mov     [rdx + 0x168], r8                   ; q_blk_f32_va
    mov     eax, r14d
    shl     eax, 21                             ; l * 2 MiB ring stride (EXACT match to DF2_RING_V_OFF!)
    mov     r8, [r12 + G_DF2_AUX_VA]
    add     r8, rax
    mov     [rdx + 0x170], r8                   ; kv_ring_k_va
    add     r8, DF2_RING_V_OFF
    mov     [rdx + 0x178], r8                   ; kv_ring_v_va
    lea     r8, [rcx + DF2_K_BLK_F16_OFF]
    mov     [rdx + 0x180], r8                   ; k_blk_f16_va
    lea     r8, [rcx + DF2_V_BLK_F16_OFF]
    mov     [rdx + 0x188], r8                   ; v_blk_f16_va
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x190], r8                   ; state_va ([+44]=df2_ctx_len)
    mov     dword [rdx + 0x198], 0              ; s_imm (unused when state_va != 0)

    ; 5b. Q19a-1 Split-K=16 FlashDecoding SWA Stage 2 Reduce + Fused Q8_1_F32 Quantize (128 CTAs)
    EMIT_Q  k_df2_swa_attn_b8_splitk_red_sm70, 16, 8, 32, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    mov     qword [rdx + 0x160], 0              ; out_f32_va = 0 (skip FP32 store, Q8_1 only)
    lea     r8, [rcx + DF2_ATTN_QS_OFF]
    mov     [rdx + 0x168], r8                   ; out_qs_va
    lea     r8, [rcx + DF2_ATTN_D_OFF]
    mov     [rdx + 0x170], r8                   ; out_d_va
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x178], r8                   ; sk_buf_va
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x180], r8                   ; state_va
    mov     dword [rdx + 0x188], 0              ; s_imm
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .df2_pm4
    mov     edi, 4
    call    mark_prof
.df2_pm4:
%endif

    ; 6. o_proj -> PEER_DF2_PART1_OFF (even slot!)
    EMIT_Q  k_df2_gemm_q8_0_q8_1_b8_sm70, 640, 1, 128, 64, 0x1400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_DF2_PART1_OFF
    mov     [rdx + 0x160], r8
    mov     r8, [r15 + DF2_G_O*8]
    mov     [rdx + 0x168], r8
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_ATTN_QS_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + DF2_ATTN_D_OFF]
    mov     [rdx + 0x178], r8
    mov     qword [rdx + 0x180], 0
    mov     dword [rdx + 0x188], 5120
    mov     dword [rdx + 0x18c], 2048
    mov     dword [rdx + 0x190], 5120
    mov     dword [rdx + 0x194], 8
    mov     dword [rdx + 0x198], 0

    ; 7. AR + attn_conv.finish + res + ffn_norm (ar_slot=2+2*l, flags=5!)
    EMIT_Q  k_df2_ar_conv_res_norm_f32_sm70, 8, 1, 640, 64, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_NORM_QS_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + DF2_NORM_D_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + DF2_NORM_F32_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + DF2_RES_F32_OFF]
    mov     [rdx + 0x178], r8
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_DF2_PART1_OFF
    mov     [rdx + 0x180], r8
    mov     r8, [rbp + G_PEER_VA]
    add     r8, PEER_DF2_PART1_OFF
    mov     [rdx + 0x188], r8
    mov     r8, [r15 + DF2_G_ATTN_CBASE*8]
    mov     [rdx + 0x190], r8
    lea     r8, [rcx + DF2_DYN_FIN_OFF]
    mov     [rdx + 0x198], r8
    mov     r8, [r15 + DF2_G_FFN_NORM*8]
    mov     [rdx + 0x1a0], r8
    mov     r8, [r12 + G_ACT_VA]
    add     r8, ACT_STATE_OFF
    mov     [rdx + 0x1a8], r8
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_DF2_SYNC_OFF
    mov     [rdx + 0x1b0], r8
    mov     r8, [rbp + G_PEER_VA]
    add     r8, PEER_DF2_SYNC_OFF
    mov     [rdx + 0x1b8], r8
    lea     ecx, [r14d*2 + 2]
    mov     [rdx + 0x1c0], ecx
    mov     dword [rdx + 0x1c4], 5
    mov     dword [rdx + 0x1c8], 8
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .df2_pm5
    mov     edi, 5
    call    mark_prof
.df2_pm5:
%endif

    ; 8. ffn_conv_proj (M=1280, K=5120)
    EMIT_Q  k_df2_gemm_q8_0_q8_1_b8_sm70, 160, 1, 128, 64, 0x1400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_DYN_RAW_OFF]
    mov     [rdx + 0x160], r8
    mov     r8, [r15 + DF2_G_FFN_CPROJ*8]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + DF2_NORM_QS_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + DF2_NORM_D_OFF]
    mov     [rdx + 0x178], r8
    mov     qword [rdx + 0x180], 0
    mov     dword [rdx + 0x188], 1280
    mov     dword [rdx + 0x18c], 5120
    mov     dword [rdx + 0x190], 1280
    mov     dword [rdx + 0x194], 8
    mov     dword [rdx + 0x198], 0

    ; 9. ffn_conv.prepare
    EMIT_Q  k_df2_conv_prepare_q8_sm70, 8, 1, 640, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_XPREP_QS_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + DF2_XPREP_D_OFF]
    mov     [rdx + 0x168], r8
    mov     qword [rdx + 0x170], 0
    lea     r8, [rcx + DF2_NORM_F32_OFF]
    mov     [rdx + 0x178], r8
    mov     r8, [r15 + DF2_G_FFN_CBASE*8]
    mov     [rdx + 0x180], r8
    lea     r8, [rcx + DF2_DYN_RAW_OFF]
    mov     [rdx + 0x188], r8
    lea     r8, [rcx + DF2_DYN_FIN_OFF]
    mov     [rdx + 0x190], r8
    mov     qword [rdx + 0x198], 0
    mov     dword [rdx + 0x1a0], 8
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .df2_pm6
    mov     edi, 6
    call    mark_prof
.df2_pm6:
%endif

    ; 10. ffn_gate (M=8704, K=5120)
    EMIT_Q  k_df2_gemm_q8_0_q8_1_b8_sm70, 1088, 1, 128, 64, 0x1400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_GATE_F32_OFF]
    mov     [rdx + 0x160], r8
    mov     r8, [r15 + DF2_G_GATE*8]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + DF2_XPREP_QS_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + DF2_XPREP_D_OFF]
    mov     [rdx + 0x178], r8
    mov     qword [rdx + 0x180], 0
    mov     dword [rdx + 0x188], 8704
    mov     dword [rdx + 0x18c], 5120
    mov     dword [rdx + 0x190], 8704
    mov     dword [rdx + 0x194], 8
    mov     dword [rdx + 0x198], 0

    ; 11. ffn_up (M=8704, K=5120)
    EMIT_Q  k_df2_gemm_q8_0_q8_1_b8_sm70, 1088, 1, 128, 64, 0x1400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_UP_F32_OFF]
    mov     [rdx + 0x160], r8
    mov     r8, [r15 + DF2_G_UP*8]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + DF2_XPREP_QS_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + DF2_XPREP_D_OFF]
    mov     [rdx + 0x178], r8
    mov     qword [rdx + 0x180], 0
    mov     dword [rdx + 0x188], 8704
    mov     dword [rdx + 0x18c], 5120
    mov     dword [rdx + 0x190], 8704
    mov     dword [rdx + 0x194], 8
    mov     dword [rdx + 0x198], 0

    ; 12. swiglu (separate gate/up)
    EMIT_Q  k_df2_swiglu_q8_1_sm70, 34, 8, 256, 32, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_MLP_QS_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + DF2_MLP_D_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + DF2_GATE_F32_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + DF2_UP_F32_OFF]
    mov     [rdx + 0x178], r8
    mov     qword [rdx + 0x180], 0
    mov     dword [rdx + 0x188], 8704
    mov     dword [rdx + 0x18c], 8
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .df2_pm7
    mov     edi, 7
    call    mark_prof
.df2_pm7:
%endif

    ; 13. ffn_down -> PEER_DF2_PART0_OFF (odd slot!)
    EMIT_Q  k_df2_gemm_q8_0_q8_1_b8_sm70, 640, 1, 128, 64, 0x1400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_DF2_PART0_OFF
    mov     [rdx + 0x160], r8
    mov     r8, [r15 + DF2_G_DOWN*8]
    mov     [rdx + 0x168], r8
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_MLP_QS_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + DF2_MLP_D_OFF]
    mov     [rdx + 0x178], r8
    mov     qword [rdx + 0x180], 0
    mov     dword [rdx + 0x188], 5120
    mov     dword [rdx + 0x18c], 8704
    mov     dword [rdx + 0x190], 5120
    mov     dword [rdx + 0x194], 8
    mov     dword [rdx + 0x198], 0

    ; 14. AR + ffn_conv.finish + res + next_norm (ar_slot=3+2*l, flags=5!)
    EMIT_Q  k_df2_ar_conv_res_norm_f32_sm70, 8, 1, 640, 64, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_NORM_QS_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + DF2_NORM_D_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + DF2_NORM_F32_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + DF2_RES_F32_OFF]
    mov     [rdx + 0x178], r8
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_DF2_PART0_OFF
    mov     [rdx + 0x180], r8
    mov     r8, [rbp + G_PEER_VA]
    add     r8, PEER_DF2_PART0_OFF
    mov     [rdx + 0x188], r8
    mov     r8, [r15 + DF2_G_FFN_CBASE*8]
    mov     [rdx + 0x190], r8
    lea     r8, [rcx + DF2_DYN_FIN_OFF]
    mov     [rdx + 0x198], r8
    cmp     r14d, 4
    je      .use_out_n
    mov     r8, [r15 + 128 + DF2_G_ATTN_NORM*8]
    jmp     .got_nn
.use_out_n:
    lea     r9, [rel df2_gpu_out_norm]
    mov     r8, [r9 + r13*8]
.got_nn:
    mov     [rdx + 0x1a0], r8
    mov     r8, [r12 + G_ACT_VA]
    add     r8, ACT_STATE_OFF
    mov     [rdx + 0x1a8], r8
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_DF2_SYNC_OFF
    mov     [rdx + 0x1b0], r8
    mov     r8, [rbp + G_PEER_VA]
    add     r8, PEER_DF2_SYNC_OFF
    mov     [rdx + 0x1b8], r8
    lea     ecx, [r14d*2 + 3]
    mov     [rdx + 0x1c0], ecx
    mov     dword [rdx + 0x1c4], 5
    mov     dword [rdx + 0x1c8], 8
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .df2_pm8
    mov     edi, 8
    call    mark_prof
.df2_pm8:
    cmp     r14d, 4
    jne     .df2_pm9
    mov     edi, 9
    call    mark_prof
.df2_pm9:
%endif

    inc     r14d
    cmp     r14d, 5
    jl      .df2_l_lp

    ; ===================== PHASE 2C ===============================================
    test    r13d, r13d
    jnz     .skip_sel_h
    EMIT_Q  k_df2_gemm_q8_0_q8_1_b8_sm70, 32, 1, 128, 64, 0x1400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_H_PROJ_OFF]
    mov     [rdx + 0x160], r8
    mov     r8, [rel df2_gpu_sel_hid]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + DF2_NORM_QS_OFF + 5120]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + DF2_NORM_D_OFF + 640]
    mov     [rdx + 0x178], r8
    mov     qword [rdx + 0x180], 0
    mov     dword [rdx + 0x188], 256
    mov     dword [rdx + 0x18c], 5120
    mov     dword [rdx + 0x190], 256
    mov     dword [rdx + 0x194], 7
    mov     dword [rdx + 0x198], 0
%ifdef PROFILE_QMD
    mov     edi, 10
    call    mark_prof
%endif
.skip_sel_h:

    ; Pre-convert [7, 5120] FP32 -> ACT_XF16_OFF FP16 once (~3 us) so LM-head avoids 320x redundant X F2F!
    EMIT_Q  k_q19_f32_to_f16_5120_sm70, 7, 1, 256, 32, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8                   ; dst_f16_va
    lea     r8, [rcx + DF2_NORM_F32_OFF + 20480] ; src_f32_va[1..7]
    mov     [rdx + 0x168], r8

    ; Q19a-2 Fused Planar Q6_K Pipelined HFMA2 LM-Head + Stage-1 Top-16 (x_is_f16=1, 96 KB SMEM 0x19 -> 4 CTAs/SM!)
    cmp     dword [rel g_decode_compact], 0
    jne     .df2_lmh_q22b
    EMIT_Q  k_lmhead_b8_hmma_planar_q6k_sm70, Q19_LM_GRID, 1, 128, 64, 0x5500
    mov     ecx, [rax + 17*4]
    and     ecx, ~(0x7f << 18)
    or      ecx, (0x19 << 18)
    mov     [rax + 17*4], ecx
    mov     ecx, [rax + 20*4]
    and     ecx, ~(0x7f << 17)
    or      ecx, (0x19 << 17)
    mov     [rax + 20*4], ecx
    jmp     .df2_lmh_args
.df2_lmh_q22b:
    EMIT_Q  k_lmhead_b8_hmma_q6k_rd32_sm70, Q19_LM_GRID, 1, 256, 64, 0x2a00
.df2_lmh_args:
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     qword [rdx + 0x160], 0              ; out_pair_va = 0 (skip argmax)
    mov     r9, r13
    shl     r9, 4
    lea     r8, [rel q38_gpu_lmhead]
    mov     r8, [r8 + r9 + GSLOT_VA]
    mov     [rdx + 0x168], r8                   ; w_planar_va
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]            ; x_f16_va[1..7]
    mov     [rdx + 0x170], r8
    mov     qword [rdx + 0x178], 0              ; norm_w_va = 0
    mov     qword [rdx + 0x180], 0              ; state_va = 0 -> B_imm = 7
    mov     qword [rdx + 0x188], 0              ; logits_out_va = 0 (ZERO 3.48 MB logits traffic!)
    mov     dword [rdx + 0x190], VOCAB_HALF
    mov     r8d, r13d
    imul    r8d, VOCAB_HALF
    mov     [rdx + 0x194], r8d                  ; vocab_off
    mov     dword [rdx + 0x198], Q19_LM_GRID
    mov     dword [rdx + 0x19c], 1              ; x_is_f16 = 1!
    mov     dword [rdx + 0x1a0], 7              ; B_imm = 7
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_DF2_Q19_T16_VAL_OFF
    mov     [rdx + 0x1a8], r8                   ; top16_val_va [7, Q19_LM_GRID*16] f32
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_DF2_Q19_T16_ID_OFF
    mov     [rdx + 0x1b0], r8                   ; top16_id_va  [7, Q19_LM_GRID*16] u32
%ifdef PROFILE_QMD
    mov     edi, 11
    call    mark_prof
    mov     edi, 12                             ; keeps g_prof_df2_marks[12] valid (t16=0 us, bar accurate!)
    call    mark_prof
%endif

    EMIT_Q  k_nvlink_barrier_only, 1, 1, 32, 32, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     r8, [rbp + G_PEER_VA]
    add     r8, PEER_DF2_SEL_SYNC_OFF
    mov     [rdx + 0x160], r8
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_DF2_SEL_SYNC_OFF
    mov     [rdx + 0x168], r8
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_DF2_SEL_STEP_OFF
    mov     [rdx + 0x170], r8
%ifdef PROFILE_QMD
    mov     edi, 13
    call    mark_prof
%endif

    ; Q19a-3a: BOTH GPUs run k_df2_top16_merge_sm70 (A=GPU0, B=GPU1; r9/r10 MUST be set AFTER EMIT_Q!)
    EMIT_Q  k_df2_top16_merge_sm70, 7, 1, 256, 48, 0x8400
    mov     r9,  [r12 + G_PEER_VA]              ; assume rank 0: local = GPU 0, peer = GPU 1
    mov     r10, [rbp + G_PEER_VA]
    test    r13d, r13d
    jz      .q19_m_ord_ok
    xchg    r9, r10                             ; rank 1: swap so r9 = GPU 0, r10 = GPU 1!
.q19_m_ord_ok:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_LOGITS_OFF]          ; local out_unary_va   (448 B)
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + DF2_LOGITS_OFF + 0x1000] ; local out_cand_id_va (448 B)
    mov     [rdx + 0x168], r8
    lea     r8, [r9  + PEER_DF2_Q19_T16_VAL_OFF] ; val_a = GPU 0
    mov     [rdx + 0x170], r8
    lea     r8, [r9  + PEER_DF2_Q19_T16_ID_OFF]  ; id_a  = GPU 0
    mov     [rdx + 0x178], r8
    lea     r8, [r10 + PEER_DF2_Q19_T16_VAL_OFF] ; val_b = GPU 1
    mov     [rdx + 0x180], r8
    lea     r8, [r10 + PEER_DF2_Q19_T16_ID_OFF]  ; id_b  = GPU 1
    mov     [rdx + 0x188], r8
    mov     dword [rdx + 0x190], (Q19_LM_GRID * 16) ; N_a = 3840
    mov     dword [rdx + 0x194], (Q19_LM_GRID * 16) ; N_b = 3840 (total 7680 <= 8192 SMEM!)
    mov     dword [rdx + 0x198], 3              ; reserved (unconditional 4-way STRONG.SYS)
    mov     dword [rdx + 0x19c], 0              ; vocab_off_a
    mov     dword [rdx + 0x1a0], VOCAB_HALF     ; vocab_off_b

    ; Q19a-3b: GPU 1 ONLY gathers 112 candidate successor rows locally -> 112 KiB contiguous push to GPU 0!
    test    r13d, r13d
    jz      .skip_sel_g
    EMIT_Q  k_df2_sel_gather_succ_sm70, 112, 1, 256, 32, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     r8, [rbp + G_PEER_VA]               ; GPU 0 peer-mapped VRAM!
    add     r8, PEER_DF2_Q19_SUCC_EMB_OFF
    mov     [rdx + 0x160], r8                   ; out_succ_emb_va ([112, 256] f32 = 112 KiB)
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_LOGITS_OFF + 0x1000] ; GPU 1 local cand_id[112]
    mov     [rdx + 0x168], r8
    mov     r8, [rel df2_gpu_sel_succ]          ; GPU 1 LOCAL planar Q8_0!
    mov     [rdx + 0x170], r8
    mov     dword [rdx + 0x178], 248320         ; vocab_size
.skip_sel_g:

    ; Q19a-3c: Barrier #2 (BOTH GPUs, reuses monotonic PEER_DF2_SEL_SYNC_OFF / STEP_OFF!)
    EMIT_Q  k_nvlink_barrier_only, 1, 1, 32, 32, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     r8, [rbp + G_PEER_VA]
    add     r8, PEER_DF2_SEL_SYNC_OFF
    mov     [rdx + 0x160], r8
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_DF2_SEL_SYNC_OFF
    mov     [rdx + 0x168], r8
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_DF2_SEL_STEP_OFF
    mov     [rdx + 0x170], r8

    ; Q19a-3d: GPU 0 ONLY runs 100% local HBM2 4-way pipelined selector walk!
    test    r13d, r13d
    jnz     .skip_sel_w
    EMIT_Q  k_df2_selector_walk_fast_sm70, 1, 1, 256, 48, 0x1000
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, CTRL_DF2_VERIFY_OFF
    mov     [rdx + 0x160], r8                   ; out_verify_ids_va ([8] u32)
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_LOGITS_OFF]          ; GPU 0 local unary[7, 16]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + DF2_LOGITS_OFF + 0x1000] ; GPU 0 local cand_id[7, 16]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + DF2_H_PROJ_OFF]          ; GPU 0 local h_proj[7, 256]
    mov     [rdx + 0x178], r8
    mov     r8, [rel df2_gpu_sel_pred]          ; GPU 0 LOCAL planar Q8_0!
    mov     [rdx + 0x180], r8
    mov     r8, [r12 + G_PEER_VA]               ; GPU 0 LOCAL peer buffer!
    add     r8, PEER_DF2_Q19_SUCC_EMB_OFF
    mov     [rdx + 0x188], r8                   ; succ_emb_va ([7, 16, 256] f32)
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x190], r8                   ; state_va ([+56]=df2_anchor_tok)
    mov     dword [rdx + 0x198], 248320         ; vocab_size
    mov     dword [rdx + 0x19c], 0              ; anchor_imm
.skip_sel_w:

    mov     rdi, [r12 + G_DF2_DRF_FIRST]
    mov     rsi, [r12 + G_DF2_DRF_LAST]
    mov     edx, CTRL_PB_DF2_DRF_OFF
    call    finalize_df2_pb

    ; ===================== GRAPH 5: q38_gdn_flush_graph (48 QMDs) =================
    mov     eax, [r12 + G_NQMD]
    mov     [r12 + G_CUR_GSTART], eax
    mov     dword [rel g_building_b8], 5
    xor     r14d, r14d
.fls_lp:
    EMIT_Q  k_delta128_flush_tail_sm70, 192, 1, 128, 64, 0x400
    mov     r8, r14
    imul    r8, ST_SSM_LAYER
    add     r8, [r12 + G_ST_VA]
    add     r8, ST_SSM_OFF
    mov     [rdx + 0x160], r8
    mov     r9, r14
    imul    r9, MECHD_LAYER_STRIDE
    add     r9, [r12 + G_DF2_AUX_VA]
    add     r9, DF2_MECHD_OFF
    lea     r8, [r9 + MECHD_KVPOST_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [r9 + MECHD_GBLOG_OFF]
    mov     [rdx + 0x170], r8
    mov     r8, r14
    imul    r8, ST_CONV_LAYER
    add     r8, [r12 + G_ST_VA]
    mov     [rdx + 0x178], r8
    lea     r8, [r9 + MECHD_CONVH_OFF]
    mov     [rdx + 0x180], r8
    mov     r8, [r12 + G_ACT_VA]
    add     r8, ACT_STATE_OFF
    mov     [rdx + 0x188], r8
    inc     r14d
    cmp     r14d, 48
    jl      .fls_lp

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


; Copy contiguous host CTRL_DF2_STATE_OFF..(+nbytes) -> VRAM ACT_STATE_OFF on BOTH GPUs!
sync_df2_state_to_vram:
    push    rbx
    mov     ebx, edi
    sfence
    xor     edi, edi
    call    gpu_set_active
    mov     rdi, [rel g_dev + G_ACT_VA]
    add     rdi, ACT_STATE_OFF
    mov     rsi, [rel g_dev + G_CTRL_VA]
    add     rsi, CTRL_DF2_STATE_OFF
    mov     edx, ebx
    call    gpu_dma_copy
    mov     edi, 1
    call    gpu_set_active
    mov     rdi, [rel g_dev + G_STRIDE + G_ACT_VA]
    add     rdi, ACT_STATE_OFF
    mov     rsi, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     rsi, CTRL_DF2_STATE_OFF
    mov     edx, ebx
    call    gpu_dma_copy
    pop     rbx
    ret

submit_and_wait_dual:
    push    rbx
    push    r12
    push    r13
    mov     r12d, edi
    mov     r13, rsi

    lea     rbx, [rel g_dev]
    inc     qword [rbx + G_SEM_SEQ]
    mov     rax, [rbx + G_SEM_SEQ]
    mov     rcx, [rbx + r13]
    mov     [rcx + QMD_REL0_PAYLOAD_OFF], eax
    mfence
    mov     eax, [rcx + QMD_REL0_PAYLOAD_OFF]
    lfence

    lea     rbx, [rel g_dev + G_STRIDE]
    inc     qword [rbx + G_SEM_SEQ]
    mov     rax, [rbx + G_SEM_SEQ]
    mov     rcx, [rbx + r13]
    mov     [rcx + QMD_REL0_PAYLOAD_OFF], eax
    mfence
    mov     eax, [rcx + QMD_REL0_PAYLOAD_OFF]
    lfence
    sfence

    xor     edi, edi
    call    gpu_set_active
    mov     rdi, [rel g_dev + G_CTRL_VA]
    add     rdi, r12
    mov     esi, 8
    call    gpu_submit_compute

    mov     edi, 1
    call    gpu_set_active
    mov     rdi, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     rdi, r12
    mov     esi, 8
    call    gpu_submit_compute

    mov     rdi, [rel g_dev + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, [rel g_dev + G_SEM_SEQ]
    call    gpu_wait_u64
    test    rax, rax
    jns     .w0_ok
    lea     rdi, [rel msg_tout0]
    call    sys_write_str
    mov     rax, -1
    jmp     .ret
.w0_ok:
    mov     rdi, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, [rel g_dev + G_STRIDE + G_SEM_SEQ]
    call    gpu_wait_u64
    test    rax, rax
    jns     .w1_ok
    lea     rdi, [rel msg_tout1]
    call    sys_write_str
    mov     rax, -1
    jmp     .ret
.w1_ok:
    lfence
    xor     eax, eax
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

q38_df2_ingest_tap_slice:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     r12d, edi
    mov     r13d, esi
    mov     r14d, edx
.lp:
    test    r13d, r13d
    jle     .ok
    mov     ebx, r13d
    cmp     ebx, 8
    jbe     .n_ok
    mov     ebx, 8
.n_ok:
    mov     rdi, [rel g_dev + G_CTRL_VA]
    add     rdi, CTRL_DF2_RCOS_CTX_OFF
    mov     rsi, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     rsi, CTRL_DF2_RCOS_CTX_OFF
    mov     edx, r14d
    mov     ecx, ebx
    call    fill_df2_rope

    mov     eax, [rel g_df2_call_seq]
    inc     dword [rel g_df2_call_seq]
    mov     r8, [rel g_dev + G_CTRL_VA]
    add     r8, CTRL_DF2_STATE_OFF
    mov     [r8 + 40], eax
    mov     [r8 + 48], ebx
    mov     [r8 + 52], r14d
    mov     r8, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     r8, CTRL_DF2_STATE_OFF
    mov     [r8 + 40], eax
    mov     [r8 + 48], ebx
    mov     [r8 + 52], r14d

    mov     rax, r12
    imul    rax, 51200
    mov     rcx, [rel g_dev + G_DF2_AUX_VA]
    add     rcx, DF2_TAP_OFF
    add     rcx, rax
    mov     rdx, [rel g_dev + G_DF2_ING_FIRST]
    mov     [rdx + QSLOT_CBUF_OFF + 0x170], rcx
    mov     rcx, [rel g_dev + G_STRIDE + G_DF2_AUX_VA]
    add     rcx, DF2_TAP_OFF
    add     rcx, rax
    mov     rdx, [rel g_dev + G_STRIDE + G_DF2_ING_FIRST]
    mov     [rdx + QSLOT_CBUF_OFF + 0x170], rcx

    mov     edi, 0x1100
    call    sync_df2_state_to_vram

    mov     edi, CTRL_PB_DF2_ING_OFF
    mov     esi, G_DF2_ING_LAST
    call    submit_and_wait_dual
    test    rax, rax
    js      .ret

    add     r12d, ebx
    add     r14d, ebx
    sub     r13d, ebx
    jmp     .lp
.ok:
    xor     eax, eax
.ret:
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

q38_df2_begin_decode:
    push    rbx
    push    r12
    push    r13
    mov     r12d, edi
    mov     r13d, esi

    cmp     dword [rel g_conv_parity], 0
    je      .conv_synced
    xor     ebx, ebx
.cs_lp:
    mov     edi, ebx
    call    gpu_set_active
    mov     rax, rbx
    imul    rax, G_STRIDE
    lea     rcx, [rel g_dev]
    add     rcx, rax
    mov     rdi, [rcx + G_ST_VA]
    lea     rsi, [rdi + ST_CONV1_OFF]
    mov     rdx, (48 * ST_CONV_LAYER)
    call    gpu_dma_copy
    inc     ebx
    cmp     ebx, 2
    jl      .cs_lp
    mov     dword [rel g_conv_parity], 0
.conv_synced:

    mov     dword [rel g_df2_prev_a], 0
    mov     dword [rel g_df2_log_slot], 0
    mov     dword [rel g_df2_n_ctx], 0
    mov     [rel g_df2_ctx_pos0], r12d
    mov     [rel g_df2_ctx_len], r12d
    mov     [rel g_df2_anchor_tok], r13d
    mov     qword [rel g_df2_steps], 0
    mov     qword [rel g_df2_acc_total], 0
    mov     qword [rel g_df2_draft_ns], 0
    mov     qword [rel g_df2_verify_ns], 0

    pop     r13
    pop     r12
    pop     rbx
    ret

q38_df2_step:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40

    mov     [rsp + 0], edi
    mov     [rsp + 4], esi
    mov     [rsp + 8], rdx
    mov     [rsp + 16], rcx

    call    sys_clock_ns
    mov     [rsp + 24], rax

    cmp     dword [rsp + 4], 1
    jg      .do_full_draft
    mov     esi, [rel g_df2_n_ctx]
    test    esi, esi
    jz      .b1_no_ing
    xor     edi, edi
    mov     edx, [rel g_df2_ctx_pos0]
    call    q38_df2_ingest_tap_slice
    test    rax, rax
    js      .step_ret
    mov     dword [rel g_df2_n_ctx], 0
.b1_no_ing:
    mov     eax, [rel g_df2_prev_a]
    mov     edx, [rel g_df2_log_slot]
    mov     rbx, [rel g_dev + G_CTRL_VA]
    mov     [rbx + CTRL_DF2_STATE_OFF + 32], eax
    mov     [rbx + CTRL_DF2_STATE_OFF + 36], edx
    mov     rbx, [rel g_dev + G_STRIDE + G_CTRL_VA]
    mov     [rbx + CTRL_DF2_STATE_OFF + 32], eax
    mov     [rbx + CTRL_DF2_STATE_OFF + 36], edx
    mov     edi, 64
    call    sync_df2_state_to_vram
    call    sys_clock_ns
    mov     rcx, rax
    sub     rcx, [rsp + 24]
    add     [rel g_df2_draft_ns], rcx
    mov     [rsp + 24], rax
    mov     rdi, [rsp + 8]
    mov     eax, [rel g_df2_anchor_tok]
    mov     [rdi], eax
    jmp     .draft_done

.do_full_draft:
    mov     ecx, [rel g_df2_n_ctx]
    test    ecx, ecx
    jz      .skip_ctx_rope
    mov     rdi, [rel g_dev + G_CTRL_VA]
    add     rdi, CTRL_DF2_RCOS_CTX_OFF
    mov     rsi, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     rsi, CTRL_DF2_RCOS_CTX_OFF
    mov     edx, [rel g_df2_ctx_pos0]
    call    fill_df2_rope
.skip_ctx_rope:
    mov     rdi, [rel g_dev + G_CTRL_VA]
    add     rdi, CTRL_DF2_RCOS_BLK_OFF
    mov     rsi, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     rsi, CTRL_DF2_RCOS_BLK_OFF
    mov     edx, [rel g_df2_ctx_len]
    mov     ecx, 8
    call    fill_df2_rope

    mov     eax, [rel g_df2_call_seq]
    inc     dword [rel g_df2_call_seq]
    mov     r8d, [rel g_df2_ctx_len]
    mov     r9d, [rel g_df2_n_ctx]
    mov     r10d, [rel g_df2_ctx_pos0]
    mov     r11d, [rel g_df2_anchor_tok]

    xor     ecx, ecx
.df2_st_lp:
    mov     rdx, rcx
    imul    rdx, G_STRIDE
    lea     rbx, [rel g_dev]
    mov     rbx, [rbx + rdx + G_CTRL_VA]
    mov     edx, [rel g_df2_prev_a]
    mov     [rbx + CTRL_DF2_STATE_OFF + 32], edx
    mov     edx, [rel g_df2_log_slot]
    mov     [rbx + CTRL_DF2_STATE_OFF + 36], edx
    mov     [rbx + CTRL_DF2_STATE_OFF + 40], eax
    mov     [rbx + CTRL_DF2_STATE_OFF + 44], r8d
    mov     [rbx + CTRL_DF2_STATE_OFF + 48], r9d
    mov     [rbx + CTRL_DF2_STATE_OFF + 52], r10d
    mov     [rbx + CTRL_DF2_STATE_OFF + 56], r11d
    mov     [rbx + CTRL_DF2_TOKS_OFF], r11d
    inc     ecx
    cmp     ecx, 2
    jl      .df2_st_lp

    mov     edi, 0x2100
    call    sync_df2_state_to_vram

    mov     edi, CTRL_PB_DF2_DRF_OFF
    mov     esi, G_DF2_DRF_LAST
    call    submit_and_wait_dual
    test    rax, rax
    js      .step_ret
%ifdef PROFILE_QMD
    mov     rax, [rel g_dev + G_CTRL_VA]
    mov     rax, [rax + CTRL_SEM_OFF + 8]
    mov     [rel g_prof_df2_end_ts], rax
    mov     dword [rel g_prof_df2_valid], 1
%endif

    call    sys_clock_ns
    mov     rcx, rax
    sub     rcx, [rsp + 24]
    add     [rel g_df2_draft_ns], rcx
    mov     [rsp + 24], rax

    mov     rsi, [rel g_dev + G_CTRL_VA]
    add     rsi, CTRL_DF2_VERIFY_OFF
    mov     rdi, [rsp + 8]
    mov     ecx, 8
    rep     movsd
.draft_done:

    mov     r15d, [rsp + 4]
    mov     ebp, [rsp + 0]
    mov     r14, [rsp + 8]

    cmp     r15d, [rel g_last_spec_patched_B]
    je      .sp_skip_pre
    lea     r9d, [r15d + 3]
    shr     r9d, 2
    mov     r10d, r15d
    imul    r10d, FFN_LOCAL
    add     r10d, 511
    shr     r10d, 9
.sp_skip_pre:
    xor     r13d, r13d
.sp_rank:
    mov     rax, r13
    imul    rax, G_STRIDE
    lea     r12, [rel g_dev]
    add     r12, rax

    mov     rdi, [r12 + G_CTRL_VA]
    add     rdi, CTRL_TOKS_OFF
    mov     rsi, r14
    mov     ecx, r15d
    rep     movsd

    mov     eax, [rel g_call_seq]
    mov     rbx, [r12 + G_SPEC_FIRST_QMD]
    mov     [rbx + QSLOT_CBUF_OFF + 0x180], r15d
    mov     [rbx + QSLOT_CBUF_OFF + 0x184], ebp
    mov     [rbx + QSLOT_CBUF_OFF + 0x188], eax
    mov     dword [rbx + QSLOT_CBUF_OFF + 0x18c], 0

    cmp     r15d, [rel g_last_spec_patched_B]
    je      .sp_pt_done
    mov     ecx, [r12 + G_SPEC_NPATCH]
    mov     rax, r13
    shl     rax, 11
    shl     rax, 4
    lea     rbx, [rel g_spec_patch_arr]
    add     rbx, rax
.sp_pt_lp:
    test    ecx, ecx
    jz      .sp_pt_done
    mov     rdi, [rbx]
    mov     eax, [rbx + 8]
    cmp     eax, PT_GRID_X_B
    je      .sp_xb
    cmp     eax, PT_GRID_Y_B
    je      .sp_yb
    cmp     eax, PT_GRID_X_SWIGLU
    je      .sp_sw
    mov     [rdi + 13*4], r9d
    jmp     .sp_nxt
.sp_xb:
    mov     [rdi + 12*4], r15d
    jmp     .sp_nxt
.sp_yb:
    mov     [rdi + 13*4], r15d
    jmp     .sp_nxt
.sp_sw:
    mov     [rdi + 12*4], r10d
.sp_nxt:
    add     rbx, 16
    dec     ecx
    jmp     .sp_pt_lp
.sp_pt_done:
    inc     r13d
    cmp     r13d, 2
    jl      .sp_rank

    mov     [rel g_last_spec_patched_B], r15d
    inc     dword [rel g_call_seq]

%ifdef PROFILE_QMD
    mov     dword [rel g_last_run_was_b8], 2
%endif
    mov     edi, CTRL_PB_SPEC_OFF
    mov     esi, G_SPEC_LAST_QMD
    call    submit_and_wait_dual
    test    rax, rax
    js      .step_ret
%ifdef PROFILE_QMD
    mov     rax, [rel g_dev + G_CTRL_VA]
    mov     rax, [rax + CTRL_SEM_OFF + 8]
    mov     [rel g_prof_spec_end_ts], rax
%endif

    call    sys_clock_ns
    sub     rax, [rsp + 24]
    add     [rel g_df2_verify_ns], rax

    mov     r8, [rel g_dev + G_CTRL_VA]
    add     r8, CTRL_OUT_OFF
    mov     r9, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     r9, CTRL_OUT_OFF
    mov     rdi, [rsp + 16]
    xor     ecx, ecx
.red_lp:
    cmp     ecx, r15d
    jge     .red_done
    mov     eax, ecx
    shl     eax, 3
    movss   xmm0, [r8 + rax]
    movss   xmm1, [r9 + rax]
    mov     edx, [r8 + rax + 4]
    ucomiss xmm1, xmm0
    jbe     .red_g0
    mov     edx, [r9 + rax + 4]
.red_g0:
    mov     [rdi + rcx*4], edx
    inc     ecx
    jmp     .red_lp
.red_done:
    xor     eax, eax
.step_ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

q38_df2_commit_meta:
    mov     [rel g_df2_prev_a], edi
    xor     dword [rel g_df2_log_slot], 1
    mov     [rel g_df2_n_ctx], edi
    mov     [rel g_df2_ctx_pos0], esi
    lea     eax, [esi + edi]
    mov     [rel g_df2_ctx_len], eax
    mov     [rel g_df2_anchor_tok], edx
    inc     qword [rel g_df2_steps]
    mov     eax, edi
    add     [rel g_df2_acc_total], rax
    ret

q38_df2_flush:
    mov     eax, [rel g_df2_prev_a]
    test    eax, eax
    jz      .fl_ing
    mov     edx, [rel g_df2_log_slot]
    xor     edx, 1
    mov     r8, [rel g_dev + G_CTRL_VA]
    add     r8, CTRL_DF2_STATE_OFF
    mov     [r8 + 32], eax
    mov     [r8 + 36], edx
    mov     r8, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     r8, CTRL_DF2_STATE_OFF
    mov     [r8 + 32], eax
    mov     [r8 + 36], edx

    mov     edi, 64
    call    sync_df2_state_to_vram

    mov     edi, CTRL_PB_DF2_FLS_OFF
    mov     esi, G_DF2_FLS_LAST
    call    submit_and_wait_dual
    test    rax, rax
    js      .fl_ret
    mov     dword [rel g_df2_prev_a], 0
.fl_ing:
    mov     esi, [rel g_df2_n_ctx]
    test    esi, esi
    jz      .fl_noop
    xor     edi, edi
    mov     edx, [rel g_df2_ctx_pos0]
    call    q38_df2_ingest_tap_slice
    test    rax, rax
    js      .fl_ret
    mov     dword [rel g_df2_n_ctx], 0
.fl_noop:
    mov     dword [rel g_conv_parity], 0
    xor     eax, eax
.fl_ret:
    ret
