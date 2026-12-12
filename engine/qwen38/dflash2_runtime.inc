; ============================================================================
; dflash2_runtime.inc - DFlash2 Graph Builders & Lossless Speculative Runtime
;                       Included by qwen38_engine.asm (Zero overhead when off!)
; ============================================================================

%define LMH1B_M_TILES           3880            ; 124,160 / 32
%define LMH1B_N_SB              20              ; 5,120 / 256
%define LMH1B_K_CHUNKS          40              ; 5,120 / 128
%define LMH1B_SCAN_GRID_X       485             ; ceil(3880 / 8)
%define LMH1B_PART_GRID_X       80              ; 80 CTAs x 8w x 4 = 2,560 cands/tok
%define LMH1B_PART_NCAND        2560
%define LMH1B_WBIN_BYTES        79462400        ; 3880 * 40 * 512 (75.78 MiB)
%define LMH1B_RN_OFF            79462400        ; 512B-aligned
%define LMH1B_RN_BYTES          248320          ; 124,160 * 2 (0.237 MiB)
%define LMH1B_RAW_BYTES         79710720        ; 76.02 MiB/GPU exact
%define LMH1B_ALLOC_BYTES       0x04e00000      ; 78 MiB (2 MiB huge-page aligned)

; Scratch offsets inside existing 176 MiB G_WF16_VA (+0 B extra scratch VRAM!)
%define LMH1B_MU_OFF            0x000000        ; init only: [5120] f32 = 20 KiB
%define LMH1B_QBIN_OFF          0x000000        ; [<=16, 40, 2, 4 u32] <= 20 KiB
%define LMH1B_ORD15_OFF         0x010000        ; [<=16, 124160] u16   <= 3.79 MiB
%define LMH1B_PCAND_OFF         0x410000        ; [<=16, 2560] u32     <= 160 KiB
%define LMH1B_IDX_OFF           0x450000        ; [<=16, 1024] u32     <= 64 KiB
%define LMH1B_LOGITS_OFF        0x470000        ; [<=16, 1024] f32     <= 64 KiB

; Dedicated DFlash2 Async CE pushbuffer & host semaphore inside ACE_PB_VA (64 KiB).
; Disjoint from SP-TP (0..0x25D4), serving KV offload (0x3000), VIS (0x4000..0x47FF),
; prefix/mindgit (0x5000..0x6FFF), and host semaphores 0x8000..0x8300.
%define DF2_ACE_PB_OFF          0x7000
%define DF2_ACE_SEM_OFF         0x8400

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
    cmp     dword [rel g_vis_active], 0
    je      .t_pos_ok
    cmp     eax, [rel g_vis_prompt_len]
    jae     .t_pos_dec
    mov     rcx, rax
    imul    rcx, 12
    mov     rdx, [rel g_vis_thw_host]
    mov     eax, [rdx + rcx]
    jmp     .t_pos_ok
.t_pos_dec:
    add     eax, [rel g_vis_rope_delta]
    jns     .t_pos_ok
    xor     eax, eax
.t_pos_ok:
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
    test    r13, r13
    jz      .i_no_r13
    mov     [r13 + rax*4], r8d
    mov     [r13 + rax*4 + 0x800], r9d
.i_no_r13:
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

emit_df2_f32_to_f16:
    ; edi = grid_x (units of 5120 floats), rsi = dst_f16_va, rdx = src_f32_va
    push    rsi
    push    rdx
    mov     edx, edi
    lea     rsi, [rel k_pr7_tap_f32_to_f16_clamped_sm70]
    mov     ecx, 1
    mov     r8d, 256
    mov     r9d, 40
    push    qword 0x400
    call    emit_qmd
    add     rsp, 8
    pop     r9                                  ; src_f32_va
    pop     r8                                  ; dst_f16_va
    mov     [rdx + 0x160], r8
    mov     [rdx + 0x168], r9
    mov     dword [rdx + 0x170], 0              ; default FMNMX [-65504, 65504] + NaN->0 clamp
    ret

%ifndef DF2_CPROJ_SK
%define DF2_CPROJ_SK        4   ; 40 x 4 = 160 CTAs (2.0 CTAs/SM = 16w/SM, exact 20/4 = 5 SBs/CTA)
%endif
%ifndef DF2_SELH_SK
%define DF2_SELH_SK         10  ; 8 x 10 = 80 CTAs (1.0 CTA/SM, exact 20/10 = 2 SBs/CTA)
%endif

emit_df2_rd32_gemm:
    mov     eax, 1                              ; default split_k = 1
emit_df2_rd32_gemm_sk:
    ; Native V100-FP6 (df2_mode==1) or FP8-E4M3 (df2_mode==2) BN=8 HMMA GEMV
    ;   eax=split_k (>= 1), rdi=out_va, rsi=w_va, rdx=sc_va, rcx=x_f16_va, r8=state_va, r9d=M
    ;   stack before call: [rsp+0]=K, [rsp+8]=B_imm, [rsp+16]=sysmembar
    push    rbx
    sub     rsp, 64
    mov     [rsp + 0],  rdi                     ; out_va
    mov     [rsp + 8],  rsi                     ; w_va
    mov     [rsp + 16], rdx                     ; sc_va
    mov     [rsp + 24], rcx                     ; x_f16_va
    mov     [rsp + 32], r8                      ; state_va
    mov     [rsp + 40], r9d                     ; M
    mov     [rsp + 44], eax                     ; split_k

    lea     rsi, [rel k_gemv_bn8_hmma_vfp6_db_sm70]
    cmp     dword [rel df2_mode], 2
    jne     .df2g_k_ok
    lea     rsi, [rel k_gemv_bn8_hmma_fp8e4m3_sm70]
.df2g_k_ok:
    mov     edx, [rsp + 40]
    shr     edx, 5                              ; grid_x = M / 32
    mov     ecx, [rsp + 44]                     ; grid_y = split_k
    mov     r8d, 256
    mov     r9d, 64
    push    qword 0x2400
    call    emit_qmd
    add     rsp, 8

    cmp     dword [rsp + 96], 0
    je      .df2g_nosmb
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
.df2g_nosmb:
    mov     rcx, [rsp + 0]
    mov     [rdx + 0x160], rcx                  ; out_va (FP32, or [sk, B, M] if sk>1)
    mov     rcx, [rsp + 8]
    mov     [rdx + 0x168], rcx                  ; w_va
    mov     rcx, [rsp + 24]
    mov     [rdx + 0x170], rcx                  ; x_f16_va
    mov     rcx, [rsp + 32]
    mov     [rdx + 0x178], rcx                  ; state_va (0 or ACT_STATE_OFF+32)
    mov     ecx, [rsp + 40]
    mov     [rdx + 0x180], ecx                  ; M
    mov     [rdx + 0x188], ecx                  ; out_stride = M
    mov     ecx, [rsp + 80]
    mov     [rdx + 0x184], ecx                  ; K
    xor     ecx, ecx
    cmp     dword [rel df2_mode], 2
    jne     .df2g_fl_ok
    cmp     dword [rel df2_fp8_scale_is_f16], 0
    je      .df2g_fl_ok
    mov     ecx, 4                              ; bit 2: FP16 S_eff
.df2g_fl_ok:
    mov     [rdx + 0x18c], ecx                  ; out_flag (FP32 out)
    mov     ecx, [rsp + 44]
    mov     [rdx + 0x190], ecx                  ; split_k
    mov     dword [rdx + 0x194], 0              ; M_active = 0
    mov     ecx, [rsp + 88]
    mov     [rdx + 0x198], ecx                  ; B_imm
    cmp     dword [rel df2_mode], 2
    jne     .df2g_done
    mov     rcx, [rsp + 16]
    mov     [rdx + 0x1a0], rcx                  ; row_scales_va
    mov     qword [rdx + 0x1a8], 0              ; x_scale_va = 0
.df2g_done:
    add     rsp, 64
    pop     rbx
    ret

emit_df2_phase2a:
    cmp     dword [rel df2_mode], 0
    jne     .p2a_rd32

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
    jmp     .p2a_ar

.p2a_rd32:
    ; Convert [8, 12800] (= 20 x 5120) taps F32 -> ACT_XF16_OFF FP16 (src at c0[0x168]!)
    mov     edi, 20
    mov     rsi, [r12 + G_ACT_VA]
    add     rsi, ACT_XF16_OFF
    mov     rdx, [r12 + G_DF2_AUX_VA]
    add     rdx, DF2_TAP_OFF
    call    emit_df2_f32_to_f16
%ifdef PROFILE_QMD
    mov     edi, 14
    call    mark_prof
%endif
    ; fc ([5120, 12800], state_va = ACT_STATE_OFF + 32 -> reads state[+48]=df2_n_ctx!)
    push    qword 1                             ; sysmembar
    push    qword 8                             ; B_imm
    push    qword 12800                         ; K
    mov     rdi, [r12 + G_PEER_VA]
    add     rdi, PEER_DF2_PART0_OFF
    lea     r9, [rel df2_gpu_fc]
    mov     rsi, [r9 + r13*8]
    lea     r9, [rel df2_gpu_fc_sc]
    mov     rdx, [r9 + r13*8]
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8,  [rcx + ACT_STATE_OFF + 32]
    add     rcx, ACT_XF16_OFF
    mov     r9d, 5120
    call    emit_df2_rd32_gemm
    add     rsp, 24

.p2a_ar:
    EMIT_Q  k_df2_ar_conv_res_norm_f32_sm70, 8, 1, 640, 64, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    cmp     dword [rel df2_mode], 0
    jne     .p2a_ar_f32
    lea     r8, [rcx + DF2_CTX_QS_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + DF2_CTX_D_OFF]
    mov     [rdx + 0x168], r8
    mov     qword [rdx + 0x170], 0
    mov     qword [rdx + 0x1d0], 0
    jmp     .p2a_ar_common
.p2a_ar_f32:
    mov     qword [rdx + 0x160], 0
    mov     qword [rdx + 0x168], 0
    mov     qword [rdx + 0x170], 0              ; skip unused ACT_X_OFF FP32 store
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x1d0], r8                   ; direct clamped FP16 output for 5l_kv!
.p2a_ar_common:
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
    mov     dword [rdx + 0x1cc], 0

    cmp     dword [rel df2_mode], 0
    jne     .p2a_kv_rd32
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
    jmp     .p2a_qkr

.p2a_kv_rd32:
    ; ACT_XF16_OFF already populated directly by k_df2_ar_conv_res_norm_f32_sm70 (c0[0x1d0])!
    push    qword 0                             ; sysmembar
    push    qword 8                             ; B_imm
    push    qword 5120                          ; K
    mov     rcx, [r12 + G_ACT_VA]
    lea     rdi, [rcx + DF2_CTX_5LKV_OFF]
    lea     r9, [rel df2_gpu_5l_kv]
    mov     rsi, [r9 + r13*8]
    lea     r9, [rel df2_gpu_5l_kv_sc]
    mov     rdx, [r9 + r13*8]
    lea     r8,  [rcx + ACT_STATE_OFF + 32]
    add     rcx, ACT_XF16_OFF
    mov     r9d, 5120
    call    emit_df2_rd32_gemm
    add     rsp, 24

.p2a_qkr:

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
    ; Optional Pre-RoPE int8 Far-KV archive + masked chunk summary (+0 QMDs when off!)
    cmp     dword [rel g_df2_ret_cap], 0
    je      .p2a_no_far
    call    emit_df2_far_phase2a
.p2a_no_far:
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

    ; Zero dedicated DFlash2 Async CE host semaphore at ACE_PB_VA + DF2_ACE_SEM_OFF
    mov     edi, r13d
    call    ace_ctx_ptr
    cmp     dword [rax + ACE_INITIALIZED], 0
    je      .df2_ace_sem_ok
    mov     rcx, [rax + ACE_PB_VA]
    mov     qword [rcx + DF2_ACE_SEM_OFF], 0
    test    r13d, r13d
    jnz     .df2_ace_sem_ok
    mov     qword [rel g_df2_ce_seq], 0
.df2_ace_sem_ok:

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

    ; Phase 2B Init: QMD 5 = k_embed (Q4_K / I8G64 / F16, block=128 + SYSMEMBAR + DF2_DUMMY_STATE_VA!)
    mov     eax, [rel q38_gpu_embd + GSLOT_QTYPE]
    lea     rsi, [rel k_embed_q4_k_batch_q38]
    cmp     eax, QT_I8G64_RD32
    jne     .df2_e5_chk_i4
    lea     rsi, [rel k_embed_i8g64_batch_q38]
    jmp     .df2_e5_go
.df2_e5_chk_i4:
    cmp     eax, QT_I4G64_RD32
    jne     .df2_e5_chk_f16
    lea     rsi, [rel k_embed_i4g64_batch_q38]
    jmp     .df2_e5_go
.df2_e5_chk_f16:
    cmp     eax, QT_F16
    jne     .df2_e5_go
    lea     rsi, [rel k_embed_f16_batch_q38]
.df2_e5_go:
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
    cmp     dword [rel df2_mode], 0
    jne     .df2_l0n_f32
    lea     r8, [rcx + DF2_NORM_QS_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + DF2_NORM_D_OFF]
    mov     [rdx + 0x168], r8
    mov     qword [rdx + 0x1d0], 0
    jmp     .df2_l0n_c
.df2_l0n_f32:
    mov     qword [rdx + 0x160], 0
    mov     qword [rdx + 0x168], 0
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x1d0], r8                   ; direct clamped FP16 for L0 attn_conv_proj!
.df2_l0n_c:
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
    mov     dword [rdx + 0x1cc], 0
%ifdef PROFILE_QMD
    mov     edi, 1
    call    mark_prof
%endif

    ; Phase 2B Layers l = 0..4
    xor     r14d, r14d
.df2_l_lp:
    mov     eax, r13d
    imul    eax, 5
    add     eax, r14d
    shl     eax, 7
    lea     r15, [rel df2_gpu_layers]
    add     r15, rax
    lea     rbx, [rel df2_gpu_layers_sc]
    add     rbx, rax

    ; 1. attn_conv_proj (M=1280, K=5120)
    cmp     dword [rel df2_mode], 0
    jne     .df2_acp_rd32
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
    jmp     .df2_acp_done
.df2_acp_rd32:
    push    qword 0
    push    qword 8
    push    qword 5120
    mov     rcx, [r12 + G_ACT_VA]
%if DF2_CPROJ_SK > 1
    lea     rdi, [rcx + ACT_SK_OFF]             ; [DF2_CPROJ_SK, 8, 1280] f32 partials (160 KiB <= 10 MiB)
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
.df2_acp_done:

    ; 2. attn_conv.prepare -> Q8_1 (GGUF) or fused split-K red + direct clamped FP16 (VFP6/FP8) + DF2_DYN_FIN
    EMIT_Q  k_df2_conv_prepare_q8_sm70, 8, 1, 640, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    cmp     dword [rel df2_mode], 0
    jne     .df2_acpr_f16
    lea     r8, [rcx + DF2_XPREP_QS_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + DF2_XPREP_D_OFF]
    mov     [rdx + 0x168], r8
    mov     qword [rdx + 0x170], 0
    lea     r8, [rcx + DF2_DYN_RAW_OFF]
    mov     [rdx + 0x188], r8
    mov     dword [rdx + 0x1a4], 1
    mov     qword [rdx + 0x1a8], 0
    jmp     .df2_acpr_c
.df2_acpr_f16:
    mov     qword [rdx + 0x160], 0
    mov     qword [rdx + 0x168], 0
    mov     qword [rdx + 0x170], 0              ; skip unused ACT_X_OFF FP32 store
%if DF2_CPROJ_SK > 1
    lea     r8, [rcx + ACT_SK_OFF]
%else
    lea     r8, [rcx + DF2_DYN_RAW_OFF]
%endif
    mov     [rdx + 0x188], r8
    mov     dword [rdx + 0x1a4], DF2_CPROJ_SK
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x1a8], r8                   ; direct clamped FP16 output for qkv_fused!
.df2_acpr_c:
    lea     r8, [rcx + DF2_NORM_F32_OFF]
    mov     [rdx + 0x178], r8
    mov     r8, [r15 + DF2_G_ATTN_CBASE*8]
    mov     [rdx + 0x180], r8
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
    cmp     dword [rel df2_mode], 0
    jne     .df2_qkv_rd32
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
    jmp     .df2_qkv_done
.df2_qkv_rd32:
    push    qword 0
    push    qword 8
    push    qword 5120
    mov     rcx, [r12 + G_ACT_VA]
    lea     rdi, [rcx + DF2_QKV_F32_OFF]
    mov     rsi, [r15 + DF2_G_QKV*8]
    mov     rdx, [rbx + DF2_G_QKV*8]
    add     rcx, ACT_XF16_OFF
    xor     r8d, r8d
    mov     r9d, 3072
    call    emit_df2_rd32_gemm
    add     rsp, 24
.df2_qkv_done:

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

    ; Optional Pre-RoPE Far-KV chunk score + top-32 chrono sort + gather/RoPE(p_virt)
    cmp     dword [rel g_df2_ret_cap], 0
    je      .df2_no_far_ret
    call    emit_df2_far_layer_retrieve
.df2_no_far_ret:

%ifndef DF2_SWA_SPLITK
%define DF2_SWA_SPLITK 16
%endif
    ; 5a. GQA-4 Cooperative HMMA.884 Split-K FlashDecoding SWA Stage 1 (Br=32, Bc=32, D=128)
    ;     Default sk=16 (64 CTAs = 1 full wave on 80 SMs, aligned 4x32 tiles @ W=2048, 1.02 MiB L2)
    EMIT_Q  k_df2_swa_attn_b8_hmma_sm70, 4, DF2_SWA_SPLITK, 128, 96, 0x4800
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
    mov     dword [rdx + 0x19c], 0              ; b_imm = 0 -> B = 8
    lea     r9, [rel g_df2_far_va]
    mov     r8, [r9 + r13*8]
    test    r8, r8
    jz      .df2_swa_nofar
    mov     rax, r8
    add     rax, [rel g_df2_far_off_wsk]
    mov     [rdx + 0x1a0], rax                  ; ws_far_k16_va
    mov     rax, r8
    add     rax, [rel g_df2_far_off_wsv]
    mov     [rdx + 0x1a8], rax                  ; ws_far_v16_va
    mov     rax, r8
    add     rax, [rel g_df2_far_off_wsn]
    mov     [rdx + 0x1b0], rax                  ; ws_far_nfar_va
    jmp     .df2_swa_far_ok
.df2_swa_nofar:
    mov     qword [rdx + 0x1a0], 0
    mov     qword [rdx + 0x1a8], 0
    mov     qword [rdx + 0x1b0], 0
.df2_swa_far_ok:
    mov     dword [rdx + 0x1b8], 0              ; ring_cap = 0 -> W = 2048
    mov     dword [rdx + 0x1bc], DF2_SWA_SPLITK ; split_k
    mov     dword [rdx + 0x1c0], 0              ; flags = 0 -> bidirectional block (is_causal=0)

%if DF2_SWA_SPLITK == 16
    ; 5b. Split-K=16 SWA Stage 2 Reduce with fused direct clamped FP16 output (c0[0x1a0]).
    ;     Drop-in byte-identical to k_df2_swa_attn_b8_hmma_red_sm70 at W=2048, split_k=16
    ;     (both stock and Far-KV visit identical splits: ceil(2047/16)==ceil(2048/16)==128,
    ;     15*128=1920 < 2047), pruning the 5 standalone emit_df2_f32_to_f16 QMDs.
    EMIT_Q  k_df2_swa_attn_b8_splitk_red_sm70, 16, 8, 32, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    cmp     dword [rel df2_mode], 0
    jne     .df2_swar_f16
    mov     qword [rdx + 0x160], 0              ; out_f32_va = 0 (Q8_1 only)
    lea     r8, [rcx + DF2_ATTN_QS_OFF]
    mov     [rdx + 0x168], r8                   ; out_qs_va
    lea     r8, [rcx + DF2_ATTN_D_OFF]
    mov     [rdx + 0x170], r8                   ; out_d_va
    mov     qword [rdx + 0x1a0], 0              ; out_f16_va = 0
    jmp     .df2_swar_c
.df2_swar_f16:
    mov     qword [rdx + 0x160], 0              ; skip unused ACT_X_OFF FP32 store
    mov     qword [rdx + 0x168], 0
    mov     qword [rdx + 0x170], 0
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x1a0], r8                   ; direct clamped FP16 [8, 2048] for o_proj!
.df2_swar_c:
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x178], r8                   ; sk_buf_va
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x180], r8                   ; state_va
    mov     dword [rdx + 0x188], 0              ; s_imm
    mov     dword [rdx + 0x18c], 0              ; reserved (HMMA red ring_cap)
    mov     qword [rdx + 0x190], 0              ; reserved (HMMA red split_k)
    mov     qword [rdx + 0x198], 0              ; reserved (HMMA red ws_far_nfar_va)
%else
    ; 5b. Generalized GQA-4 HMMA Split-K FlashDecoding SWA Stage 2 Reduce (non-default split_k)
    EMIT_Q  k_df2_swa_attn_b8_hmma_red_sm70, 16, 8, 32, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    cmp     dword [rel df2_mode], 0
    jne     .df2_swar_f32
    mov     qword [rdx + 0x160], 0              ; out_f32_va = 0 (Q8_1 only)
    lea     r8, [rcx + DF2_ATTN_QS_OFF]
    mov     [rdx + 0x168], r8                   ; out_qs_va
    lea     r8, [rcx + DF2_ATTN_D_OFF]
    mov     [rdx + 0x170], r8                   ; out_d_va
    jmp     .df2_swar_c
.df2_swar_f32:
    lea     r8, [rcx + ACT_X_OFF]
    mov     [rdx + 0x160], r8                   ; out_f32_va = [8, 2048] FP32
    mov     qword [rdx + 0x168], 0
    mov     qword [rdx + 0x170], 0
.df2_swar_c:
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x178], r8                   ; sk_buf_va
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x180], r8                   ; state_va
    mov     dword [rdx + 0x188], 0              ; s_imm
    mov     dword [rdx + 0x18c], 0              ; ring_cap = 0 -> W = 2048
    mov     dword [rdx + 0x190], DF2_SWA_SPLITK ; split_k
    mov     dword [rdx + 0x194], 0              ; reserved
    lea     r9, [rel g_df2_far_va]
    mov     r8, [r9 + r13*8]
    test    r8, r8
    jz      .df2_swar_nofar
    add     r8, [rel g_df2_far_off_wsn]
    mov     [rdx + 0x198], r8                   ; ws_far_nfar_va
    jmp     .df2_swar_far_ok
.df2_swar_nofar:
    mov     qword [rdx + 0x198], 0
.df2_swar_far_ok:
    cmp     dword [rel df2_mode], 0
    je      .df2_swar_done
    ; Convert [8, 2048] = 16,384 floats (covered by 4 x 5120 = 20,480 in 10 MiB ACT_X_OFF -> ACT_XF16_OFF)
    mov     edi, 4
    mov     rcx, [r12 + G_ACT_VA]
    lea     rsi, [rcx + ACT_XF16_OFF]
    lea     rdx, [rcx + ACT_X_OFF]
    call    emit_df2_f32_to_f16
.df2_swar_done:
%endif
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .df2_pm4
    mov     edi, 4
    call    mark_prof
.df2_pm4:
%endif

    ; 6. o_proj -> PEER_DF2_PART1_OFF (even slot!)
    cmp     dword [rel df2_mode], 0
    jne     .df2_op_rd32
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
    jmp     .df2_op_done
.df2_op_rd32:
    push    qword 1                             ; sysmembar
    push    qword 8
    push    qword 2048
    mov     rdi, [r12 + G_PEER_VA]
    add     rdi, PEER_DF2_PART1_OFF
    mov     rsi, [r15 + DF2_G_O*8]
    mov     rdx, [rbx + DF2_G_O*8]
    mov     rcx, [r12 + G_ACT_VA]
    add     rcx, ACT_XF16_OFF
    xor     r8d, r8d
    mov     r9d, 5120
    call    emit_df2_rd32_gemm
    add     rsp, 24
.df2_op_done:

    ; 7. AR + attn_conv.finish + res + ffn_norm (ar_slot=2+2*l, flags=5!)
    EMIT_Q  k_df2_ar_conv_res_norm_f32_sm70, 8, 1, 640, 64, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    cmp     dword [rel df2_mode], 0
    jne     .df2_ar1_f32
    lea     r8, [rcx + DF2_NORM_QS_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + DF2_NORM_D_OFF]
    mov     [rdx + 0x168], r8
    mov     qword [rdx + 0x1d0], 0
    jmp     .df2_ar1_c
.df2_ar1_f32:
    mov     qword [rdx + 0x160], 0
    mov     qword [rdx + 0x168], 0
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x1d0], r8                   ; direct clamped FP16 for ffn_conv_proj!
.df2_ar1_c:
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
    mov     dword [rdx + 0x1cc], 0
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .df2_pm5
    mov     edi, 5
    call    mark_prof
.df2_pm5:
%endif

    ; 8. ffn_conv_proj (M=1280, K=5120)
    cmp     dword [rel df2_mode], 0
    jne     .df2_fcp_rd32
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
    jmp     .df2_fcp_done
.df2_fcp_rd32:
    push    qword 0
    push    qword 8
    push    qword 5120
    mov     rcx, [r12 + G_ACT_VA]
%if DF2_CPROJ_SK > 1
    lea     rdi, [rcx + ACT_SK_OFF]             ; [DF2_CPROJ_SK, 8, 1280] f32 partials (160 KiB <= 10 MiB)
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
.df2_fcp_done:

    ; 9. ffn_conv.prepare -> Q8_1 (GGUF) or fused split-K red + direct clamped FP16 (VFP6/FP8) + DF2_DYN_FIN
    EMIT_Q  k_df2_conv_prepare_q8_sm70, 8, 1, 640, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    cmp     dword [rel df2_mode], 0
    jne     .df2_fcpr_f16
    lea     r8, [rcx + DF2_XPREP_QS_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + DF2_XPREP_D_OFF]
    mov     [rdx + 0x168], r8
    mov     qword [rdx + 0x170], 0
    lea     r8, [rcx + DF2_DYN_RAW_OFF]
    mov     [rdx + 0x188], r8
    mov     dword [rdx + 0x1a4], 1
    mov     qword [rdx + 0x1a8], 0
    jmp     .df2_fcpr_c
.df2_fcpr_f16:
    mov     qword [rdx + 0x160], 0
    mov     qword [rdx + 0x168], 0
    mov     qword [rdx + 0x170], 0              ; skip unused ACT_X_OFF FP32 store
%if DF2_CPROJ_SK > 1
    lea     r8, [rcx + ACT_SK_OFF]
%else
    lea     r8, [rcx + DF2_DYN_RAW_OFF]
%endif
    mov     [rdx + 0x188], r8
    mov     dword [rdx + 0x1a4], DF2_CPROJ_SK
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x1a8], r8                   ; direct clamped FP16 output for ffn_gate/up!
.df2_fcpr_c:
    lea     r8, [rcx + DF2_NORM_F32_OFF]
    mov     [rdx + 0x178], r8
    mov     r8, [r15 + DF2_G_FFN_CBASE*8]
    mov     [rdx + 0x180], r8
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
    cmp     dword [rel df2_mode], 0
    jne     .df2_fg_rd32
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
    jmp     .df2_fg_done
.df2_fg_rd32:
    cmp     dword [rel df2_mode], 1
    jne     .df2_fg_fp8
    ; V100-FP6 drafter: fused 1-QMD Split-Lane BM=16 ffn_gate+ffn_up+SwiGLU -> FP16 at DF2_GATE_F32_OFF!
    EMIT_Q  k_gemv_bn8_ffn_swiglu_vfp6_sm70, (8704 / 16), 1, 256, 64, 0x2400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_GATE_F32_OFF]
    mov     [rdx + 0x160], r8                   ; out_f16_va (disjoint from ACT_XF16_OFF!)
    mov     r8, [r15 + DF2_G_GATE*8]
    mov     [rdx + 0x168], r8                   ; w0_va = gate
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x170], r8                   ; x_f16_va
    mov     qword [rdx + 0x178], 0              ; state_va = 0 -> B_imm = 8
    mov     dword [rdx + 0x180], 8704           ; M
    mov     dword [rdx + 0x184], 5120           ; K
    mov     dword [rdx + 0x188], 0              ; swap_gu = 0
    mov     dword [rdx + 0x198], 8              ; B_imm = 8
    mov     r8, [r15 + DF2_G_UP*8]
    mov     [rdx + 0x1a0], r8                   ; w1_va = up
    jmp     .df2_sw_done
.df2_fg_fp8:
    push    qword 0
    push    qword 8
    push    qword 5120
    mov     rcx, [r12 + G_ACT_VA]
    lea     rdi, [rcx + DF2_GATE_F32_OFF]
    mov     rsi, [r15 + DF2_G_GATE*8]
    mov     rdx, [rbx + DF2_G_GATE*8]
    add     rcx, ACT_XF16_OFF
    xor     r8d, r8d
    mov     r9d, 8704
    call    emit_df2_rd32_gemm
    add     rsp, 24
.df2_fg_done:

    ; 11. ffn_up (M=8704, K=5120)
    cmp     dword [rel df2_mode], 0
    jne     .df2_fu_rd32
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
    jmp     .df2_fu_done
.df2_fu_rd32:
    push    qword 0
    push    qword 8
    push    qword 5120
    mov     rcx, [r12 + G_ACT_VA]
    lea     rdi, [rcx + DF2_UP_F32_OFF]
    mov     rsi, [r15 + DF2_G_UP*8]
    mov     rdx, [rbx + DF2_G_UP*8]
    add     rcx, ACT_XF16_OFF
    xor     r8d, r8d
    mov     r9d, 8704
    call    emit_df2_rd32_gemm
    add     rsp, 24
.df2_fu_done:

    ; 12. swiglu (separate gate/up -> Q8_1 for GGUF, FP16 ACT_XF16_OFF for VFP6/FP8!)
    cmp     dword [rel df2_mode], 0
    jne     .df2_sw_f16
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
    jmp     .df2_sw_done
.df2_sw_f16:
    ; 8 * 8704 / 512 = 136 CTAs exact; ACT_DF2_DUMMY_ST_OFF[+16] = 8 set by QMD 5 k_embed!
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
.df2_sw_done:
%ifdef PROFILE_QMD
    test    r14d, r14d
    jnz     .df2_pm7
    mov     edi, 7
    call    mark_prof
.df2_pm7:
%endif

    ; 13. ffn_down -> PEER_DF2_PART0_OFF (odd slot!)
    cmp     dword [rel df2_mode], 0
    jne     .df2_fd_rd32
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
    jmp     .df2_fd_done
.df2_fd_rd32:
    push    qword 1                             ; sysmembar
    push    qword 8
    push    qword 8704
    mov     rdi, [r12 + G_PEER_VA]
    add     rdi, PEER_DF2_PART0_OFF
    mov     rsi, [r15 + DF2_G_DOWN*8]
    mov     rdx, [rbx + DF2_G_DOWN*8]
    mov     rcx, [r12 + G_ACT_VA]
    cmp     dword [rel df2_mode], 1
    jne     .df2_fd_x_f16
    add     rcx, DF2_GATE_F32_OFF               ; V100-FP6 fused SwiGLU wrote FP16 here!
    jmp     .df2_fd_x_ok
.df2_fd_x_f16:
    add     rcx, ACT_XF16_OFF
.df2_fd_x_ok:
    xor     r8d, r8d
    mov     r9d, 5120
    call    emit_df2_rd32_gemm
    add     rsp, 24
.df2_fd_done:

    ; 14. AR + ffn_conv.finish + res + next_norm (ar_slot=3+2*l, flags=5!)
    EMIT_Q  k_df2_ar_conv_res_norm_f32_sm70, 8, 1, 640, 64, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    cmp     dword [rel df2_mode], 0
    jne     .df2_ar2_f32
    lea     r8, [rcx + DF2_NORM_QS_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + DF2_NORM_D_OFF]
    mov     [rdx + 0x168], r8
    mov     qword [rdx + 0x1d0], 0
    jmp     .df2_ar2_c
.df2_ar2_f32:
    mov     qword [rdx + 0x160], 0
    mov     qword [rdx + 0x168], 0
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x1d0], r8                   ; direct clamped FP16 for next layer / Phase 2C!
.df2_ar2_c:
    lea     r8, [rcx + DF2_NORM_F32_OFF]
    cmp     r14d, 4
    jb      .df2_ar2_f32_ok
    xor     r8d, r8d                            ; l==4: nothing reads DF2_NORM_F32_OFF in Phase 2C
    lea     r9, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x1d0], r9                   ; l==4: emit [0..7, 5120] clamped FP16 for all df2_mode!
.df2_ar2_f32_ok:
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
    mov     dword [rdx + 0x1cc], 0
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
    cmp     dword [rel df2_mode], 0
    jne     .p2c_rd32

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
    ; [0..7, 5120] clamped FP16 already emitted by layer-4 AR2 into ACT_XF16_OFF;
    ; Phase 2C reads rows [1..7] directly at ACT_XF16_OFF + 10240 (256B-aligned)!
    jmp     .p2c_lmh

.p2c_rd32:
    ; Rows [1..7, 5120] clamped FP16 already at ACT_XF16_OFF + 10240 (reused by sel_hidden & lm_head!)
    test    r13d, r13d
    jnz     .p2c_lmh
    push    qword 0
    push    qword 7
    push    qword 5120
    mov     rcx, [r12 + G_ACT_VA]
%if DF2_SELH_SK > 1
    lea     rdi, [rcx + ACT_SK_OFF]             ; [DF2_SELH_SK, 7, 256] f32 partials (70 KiB <= 10 MiB)
%else
    lea     rdi, [rcx + DF2_H_PROJ_OFF]
%endif
    mov     rsi, [rel df2_gpu_sel_hid]
    mov     rdx, [rel df2_gpu_sel_hid_sc]
    add     rcx, (ACT_XF16_OFF + 10240)         ; x_f16_va[1..7]
    xor     r8d, r8d
    mov     r9d, 256
    mov     eax, DF2_SELH_SK
    call    emit_df2_rd32_gemm_sk
    add     rsp, 24
%ifdef PROFILE_QMD
    mov     edi, 10
    call    mark_prof
%endif
.p2c_lmh:

    cmp     dword [rel q38_gpu_lmhead + GSLOT_QTYPE], QT_I8G64_RD32
    je      .df2_lmh_diamond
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
    lea     r8, [rcx + ACT_XF16_OFF + 10240]    ; x_f16_va[1..7] (256B-aligned)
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

    jmp     .df2_lmh_post
.df2_lmh_diamond:
    ; Multilingual 1-bit lm_head shortlist (--frspec 1bit / 1bit-1k; 0 B overhead when off!)
    cmp     dword [rel g_lmh_1bit_active], 0
    jne     .df2_dia_1bit
    ; DIAMOND 32K+512 (or 64K+512 / full) FR-Spec INT8 g=64 Draft lm_head + Supplement + Bitonic Top-16!
    mov     r14d, VOCAB_HALF                    ; default M_base = full 124,160
    cmp     qword [rel st_gpu_perm_lut + GSLOT_VA], 0
    je      .df2_dia_m_ok
    mov     eax, [rel g_frspec_m]
    cmp     eax, 0
    jle     .df2_dia_m_ok                       ; <= 0 means off/full
    cmp     eax, VOCAB_HALF
    jae     .df2_dia_m_ok
    mov     r14d, eax                           ; M_base = 16384 (32K) or 32768 (64K)
.df2_dia_m_ok:
    cmp     r14d, VOCAB_HALF
    jb      .df2_dia_frspec
    ; Full 248K vocab (--frspec off / no perm_lut): persistent 8-warp fused Top-16 (ZERO logits HBM2 traffic!)
    EMIT_Q  k_lmhead_b8_hmma_i8g64_8w_sm70, Q19_LM_GRID, 1, 256, 64, 0x2a00
    mov     dword [rdx + 0x1b8], 0              ; M_active = 0 (full 124,160!)
    jmp     .df2_lmh_args
.df2_dia_frspec:
    mov     edx, r14d
    shr     edx, 5                              ; grid_x = M_base / 32
    mov     ecx, 1
    mov     r8d, 256
    mov     r9d, 64
    push    qword 0x2400
    lea     rsi, [rel k_gemv_bn8_hmma_i8g64_8w_sm70]
    call    emit_qmd
    add     rsp, 8
    mov     r8, [r12 + G_WF16_VA]
    mov     [rdx + 0x160], r8                   ; out_logits [7, M_base] f32
    mov     r9, r13
    shl     r9, 4
    lea     r8, [rel q38_gpu_lmhead]
    mov     r8, [r8 + r9 + GSLOT_VA]
    mov     [rdx + 0x168], r8
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF + 10240]    ; x_f16_va[1..7]
    mov     [rdx + 0x170], r8
    mov     qword [rdx + 0x178], 0              ; state_va = 0 -> B_imm = 7
    mov     dword [rdx + 0x180], VOCAB_HALF
    mov     dword [rdx + 0x184], 5120
    mov     [rdx + 0x188], r14d                 ; out_stride = M_base
    mov     dword [rdx + 0x18c], 0              ; out_flag = F32
    mov     dword [rdx + 0x190], 1              ; split_k = 1
    mov     [rdx + 0x194], r14d                 ; M_active = M_base!
    mov     dword [rdx + 0x198], 7              ; B_imm = 7

    ; Dynamic 512-token supplement scoring (only when FR-Spec pruning M_base < VOCAB_HALF!)
    cmp     r14d, VOCAB_HALF
    jae     .df2_dia_nosupp
    EMIT_Q  k_dflash_supp_score_i8g64_sm70, 32, 7, 128, 64, 0
    mov     r8, [r12 + G_WF16_VA]
    add     r8, 0x400000
    mov     [rdx + 0x160], r8                   ; out_logits [7, 512] f32
    mov     r9, r13
    shl     r9, 4
    lea     r8, [rel q38_gpu_lmhead]
    mov     r8, [r8 + r9 + GSLOT_VA]
    mov     [rdx + 0x168], r8                   ; W_i8g64
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF + 10240]
    mov     [rdx + 0x170], r8                   ; X_f16 [7, 5120] (rows 1..7)
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, CTRL_DF2_SUPP_ROWS_OFF
    mov     [rdx + 0x178], r8                   ; supp_rows_va [512] u32
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x180], r8                   ; state_va ([+16]=7, [+64]=n_supp!)
    mov     dword [rdx + 0x188], 5120           ; K = 5120!
    mov     dword [rdx + 0x18c], 0              ; n_supp_imm (overridden by state[+64])
    mov     dword [rdx + 0x190], 7              ; B_imm
    mov     dword [rdx + 0x194], 512            ; out_stride
    mov     dword [rdx + 0x198], VOCAB_HALF     ; M_local = 124,160!
.df2_dia_nosupp:

    ; Ballot-skipped bitonic Top-16 merge -> PEER_DF2_Q19_T16_VAL/ID [7, 16] (canonical vocab IDs!)
    EMIT_Q  k_warp_bitonic_top16_merge_sm70, 7, 1, 256, 64, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_DF2_Q19_T16_VAL_OFF
    mov     [rdx + 0x160], r8                   ; out_val [7, 16] f32
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_DF2_Q19_T16_ID_OFF
    mov     [rdx + 0x168], r8                   ; out_id  [7, 16] u32 (canonical!)
    mov     r8, [r12 + G_WF16_VA]
    mov     [rdx + 0x170], r8                   ; base_logits [7, M_base]
    xor     r8d, r8d
    xor     r9d, r9d
    cmp     r14d, VOCAB_HALF
    jae     .df2_dia_bs_set
    mov     r8, [r12 + G_WF16_VA]
    add     r8, 0x400000                        ; supp_logits
    mov     r9, [r12 + G_CTRL_VA]
    add     r9, CTRL_DF2_SUPP_IDS_OFF           ; supp_ids (canonical!)
.df2_dia_bs_set:
    mov     [rdx + 0x178], r8                   ; supp_logits_va
    mov     [rdx + 0x180], r9                   ; supp_ids_va
    mov     rcx, r13
    shl     rcx, 4
    lea     r8, [rel st_gpu_perm_lut]
    mov     r8, [r8 + rcx + GSLOT_VA]
    mov     [rdx + 0x188], r8                   ; perm_lut_va
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x190], r8                   ; state_va ([+16]=7, [+64]=n_supp)
    mov     [rdx + 0x198], r14d                 ; M_base
    mov     dword [rdx + 0x19c], 0
    mov     dword [rdx + 0x1a0], 7              ; B_imm
    mov     r8d, r13d
    imul    r8d, VOCAB_HALF
    mov     [rdx + 0x1a4], r8d                  ; vocab_off
    mov     [rdx + 0x1a8], r14d                 ; base_stride = M_base
    mov     dword [rdx + 0x1ac], 512            ; supp_stride = 512
%ifdef PROFILE_QMD
    mov     edi, 11
    call    mark_prof
    mov     edi, 12
    call    mark_prof
%endif
    jmp     .df2_lmh_post

.df2_dia_1bit:
    ; 6-QMD lossless DFlash2 draft 1-bit shortlist chain (B=7, full 248K coverage, +0 B extra scratch!)
    mov     r14d, [rel g_lmh_1bit_kg]           ; 256 (1bit) or 512 (1bit-1k), strictly < VOCAB_HALF!
    ; 1. k_lmh_1bit_quant_q_sm70: 20x256 FWHT + 2-bit uniform query bit-planes
    EMIT_Q  k_lmh_1bit_quant_q_sm70, 7, 1, 256, 48, 0x5100
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_QBIN_OFF
    mov     [rdx + 0x160], r8                   ; q_bin_va
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF + 10240]    ; x_f16_va[1..7]
    mov     [rdx + 0x168], r8
    mov     dword [rdx + 0x170], 5120           ; K
    mov     dword [rdx + 0x174], 7              ; B
    mov     dword [rdx + 0x178], 0              ; thresh_c = default 1.32f

    ; 2. k_lmh_1bit_scan_q2_sm70: merged weighted Harley-Seal CSA scan -> ord15[7, 124160]
    EMIT_Q  k_lmh_1bit_scan_q2_sm70, LMH1B_SCAN_GRID_X, 1, 256, 64, 0x2400
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_ORD15_OFF
    mov     [rdx + 0x160], r8                   ; ord15_va
    lea     r9, [rel g_lmh_1bit_va]
    mov     r8, [r9 + r13*8]
    mov     [rdx + 0x168], r8                   ; w_bin_va
    add     r8, LMH1B_RN_OFF
    mov     [rdx + 0x170], r8                   ; rn_f16_va
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_QBIN_OFF
    mov     [rdx + 0x178], r8                   ; q_bin_va
    mov     dword [rdx + 0x180], LMH1B_M_TILES  ; 3880
    mov     dword [rdx + 0x184], LMH1B_K_CHUNKS ; 40
    mov     dword [rdx + 0x188], 7              ; B

    ; 3. k_lmh_1bit_part_topk_sm70: exact per-warp Top-4 -> 2,560 cands/tok (0 atomics)
    EMIT_Q  k_lmh_1bit_part_topk_sm70, LMH1B_PART_GRID_X, 7, 256, 48, 0
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_PCAND_OFF
    mov     [rdx + 0x160], r8                   ; part_cands_va
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_ORD15_OFF
    mov     [rdx + 0x168], r8                   ; ord15_va
    mov     dword [rdx + 0x170], VOCAB_HALF     ; 124160
    mov     dword [rdx + 0x174], LMH1B_PART_GRID_X ; 80
    mov     dword [rdx + 0x178], 7              ; B

    ; 4. k_lmh_1bit_bsearch_sel_sm70: 15-step binary search + 2-pass ballot compaction -> [7, kg]
    EMIT_Q  k_lmh_1bit_bsearch_sel_sm70, 7, 1, 256, 48, 0x100
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_IDX_OFF
    mov     [rdx + 0x160], r8                   ; out_idx_va
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_PCAND_OFF
    mov     [rdx + 0x168], r8                   ; part_cands_va
    mov     dword [rdx + 0x170], LMH1B_PART_NCAND ; 2560
    mov     [rdx + 0x174], r14d                 ; kg
    mov     dword [rdx + 0x178], 7              ; B

    ; 5. k_lmh_1bit_rerank_i8g64_sm70: 4-row overlapped exact QT_I8G64_RD32 rerank -> [7, kg]
    mov     edx, r14d
    add     edx, 3
    shr     edx, 2                              ; ceil(kg / 4) CTAs
    mov     ecx, 7
    mov     r8d, 32
    mov     r9d, 64
    push    qword 0
    lea     rsi, [rel k_lmh_1bit_rerank_i8g64_sm70]
    call    emit_qmd
    add     rsp, 8
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_LOGITS_OFF
    mov     [rdx + 0x160], r8                   ; out_logits_va
    mov     r9, r13
    shl     r9, 4
    lea     r8, [rel q38_gpu_lmhead]
    mov     r8, [r8 + r9 + GSLOT_VA]
    mov     [rdx + 0x168], r8                   ; w_i8g64_va
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF + 10240]    ; x_f16_va[1..7]
    mov     [rdx + 0x170], r8
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_IDX_OFF
    mov     [rdx + 0x178], r8                   ; shortlist_idx_va
    mov     dword [rdx + 0x180], 5120           ; K
    mov     [rdx + 0x184], r14d                 ; kg
    mov     dword [rdx + 0x188], 7              ; B
    mov     dword [rdx + 0x18c], VOCAB_HALF     ; 124160

    ; 6. k_lmh_1bit_top16_sm70: deterministic bitonic Top-16 w/ LUT remap -> PEER_DF2_Q19_T16
    EMIT_Q  k_lmh_1bit_top16_sm70, 7, 1, 256, 48, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_DF2_Q19_T16_VAL_OFF
    mov     [rdx + 0x160], r8                   ; out_val_va
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_DF2_Q19_T16_ID_OFF
    mov     [rdx + 0x168], r8                   ; out_id_va (canonical!)
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_LOGITS_OFF
    mov     [rdx + 0x170], r8                   ; logits_va
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_IDX_OFF
    mov     [rdx + 0x178], r8                   ; local_row_va
    mov     rcx, r13
    shl     rcx, 4
    lea     r8, [rel st_gpu_perm_lut]
    mov     r8, [r8 + rcx + GSLOT_VA]
    mov     [rdx + 0x180], r8                   ; perm_lut_va (0 = identity + vocab_off)
    mov     [rdx + 0x188], r14d                 ; kg
    mov     dword [rdx + 0x18c], 7              ; B
    mov     r8d, r13d
    imul    r8d, VOCAB_HALF
    mov     [rdx + 0x190], r8d                  ; vocab_off
    mov     dword [rdx + 0x194], VOCAB_HALF     ; M_local
%ifdef PROFILE_QMD
    mov     edi, 11
    call    mark_prof
    mov     edi, 12
    call    mark_prof
%endif

.df2_lmh_post:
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
    test    r13d, r13d
    jnz     .q19_m_dst_r1
    ; GPU 0 writes merged [7, 16] Top-16 logits & IDs directly to CPU-cached G_CTRL_VA[0]
    ; (eliminates 2 serial D2H DMAs in df2_sample_draft_block + 1 in df2_maybe_apply_ev_tau).
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_CTRL_VA]
    lea     r8, [rcx + CTRL_DF2_T16_VAL_OFF]    ; host-mapped out_unary_va   (448 B)
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + CTRL_DF2_T16_ID_OFF]     ; host-mapped out_cand_id_va (448 B)
    mov     [rdx + 0x168], r8
    jmp     .q19_m_dst_ok
.q19_m_dst_r1:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_LOGITS_OFF]          ; GPU 1 local out_unary_va   (448 B)
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + DF2_LOGITS_OFF + 0x1000] ; GPU 1 local out_cand_id_va (448 B)
    mov     [rdx + 0x168], r8
.q19_m_dst_ok:
    lea     r8, [r9  + PEER_DF2_Q19_T16_VAL_OFF] ; val_a = GPU 0
    mov     [rdx + 0x170], r8
    lea     r8, [r9  + PEER_DF2_Q19_T16_ID_OFF]  ; id_a  = GPU 0
    mov     [rdx + 0x178], r8
    lea     r8, [r10 + PEER_DF2_Q19_T16_VAL_OFF] ; val_b = GPU 1
    mov     [rdx + 0x180], r8
    lea     r8, [r10 + PEER_DF2_Q19_T16_ID_OFF]  ; id_b  = GPU 1
    mov     [rdx + 0x188], r8
    mov     eax, (Q19_LM_GRID * 16)
    mov     ecx, VOCAB_HALF
    cmp     dword [rel q38_gpu_lmhead + GSLOT_QTYPE], QT_I8G64_RD32
    jne     .q19_t16_set
    cmp     r14d, VOCAB_HALF
    jae     .q19_t16_set                        ; Full 248K used persistent k_lmhead (3840 cands/GPU)!
    mov     eax, 16                             ; Diamond FR-Spec+512 bitonic already reduced to 16 canonical/GPU!
    xor     ecx, ecx                            ; IDs already canonical (0 offset!)
.q19_t16_set:
    mov     [rdx + 0x190], eax                  ; N_a
    mov     [rdx + 0x194], eax                  ; N_b
    mov     dword [rdx + 0x198], 3              ; reserved (unconditional 4-way STRONG.SYS)
    mov     dword [rdx + 0x19c], 0              ; vocab_off_a
    mov     [rdx + 0x1a0], ecx                  ; vocab_off_b

    ; Remap 7x16 merged candidate IDs in-place on BOTH GPUs when full-vocab persistent lm_head used FR-Spec perm_lut!
    cmp     dword [rel q38_gpu_lmhead + GSLOT_QTYPE], QT_I8G64_RD32
    jne     .df2_t16_no_remap
    cmp     r14d, VOCAB_HALF
    jb      .df2_t16_no_remap                   ; FR-Spec bitonic already emitted canonical vocab IDs!
    mov     rcx, r13
    shl     rcx, 4
    lea     r8, [rel st_gpu_perm_lut]
    cmp     qword [r8 + rcx + GSLOT_VA], 0
    je      .df2_t16_no_remap
    EMIT_Q  k_frspec_remap_top16_sm70, 1, 1, 128, 32, 0
    test    r13d, r13d
    jnz     .df2_t16_rm_r1
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_CTRL_VA]
    lea     r8, [rcx + CTRL_DF2_T16_ID_OFF]     ; GPU 0 host-mapped [7, 16] u32 in-place!
    jmp     .df2_t16_rm_va
.df2_t16_rm_r1:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_LOGITS_OFF + 0x1000] ; GPU 1 local [7, 16] u32 in-place!
.df2_t16_rm_va:
    mov     [rdx + 0x160], r8                   ; dst_ids_va ([7, 16] u32 in-place!)
    mov     [rdx + 0x168], r8                   ; src_ids_va
    mov     rcx, r13
    shl     rcx, 4
    lea     r8, [rel st_gpu_perm_lut]
    mov     r8, [r8 + rcx + GSLOT_VA]
    mov     [rdx + 0x170], r8                   ; perm_lut_va
    mov     dword [rdx + 0x178], 112            ; n_ids = 7 * 16
    mov     dword [rdx + 0x17c], 4              ; stride_bytes = 4
    mov     dword [rdx + 0x180], 0              ; id_byte_off = 0
    mov     dword [rdx + 0x184], VOCAB_SIZE     ; vocab_size = 248320
.df2_t16_no_remap:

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
    lea     r9, [r8 + CTRL_DF2_VERIFY_OFF]
    mov     [rdx + 0x160], r9                   ; out_verify_ids_va ([8] u32)
    lea     r9, [r8 + CTRL_DF2_T16_VAL_OFF]
    mov     [rdx + 0x168], r9                   ; GPU 0 host-mapped unary[7, 16] (L2-hot!)
    lea     r9, [r8 + CTRL_DF2_T16_ID_OFF]
    mov     [rdx + 0x170], r9                   ; GPU 0 host-mapped cand_id[7, 16] (L2-hot!)
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_H_PROJ_OFF]          ; GPU 0 local h_proj[7, 256]
    xor     r9d, r9d
%if DF2_SELH_SK > 1
    cmp     dword [rel df2_mode], 0
    je      .df2_sw_hp_ok
    lea     r8, [rcx + ACT_SK_OFF]              ; [DF2_SELH_SK, 7, 256] f32 split-K partials
    mov     r9d, DF2_SELH_SK
.df2_sw_hp_ok:
%endif
    mov     [rdx + 0x178], r8
    mov     [rdx + 0x1a0], r9d                  ; h_proj_sk (0/1 = single-split)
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


; Copy contiguous host CTRL_DF2_STATE_OFF..(+edi) -> VRAM ACT_STATE_OFF:
;   - TP=2 (g_tp1_mode == 0): concurrent dual-GPU NVC3B5 Async Copy Engines (1 RTT
;     instead of 2 serial DMAs; optional esi != 0 piggybacks 512 B Far-KV base RoPE
;     into the same pushbuffer per GPU for 1 RTT instead of 4 serial DMAs).
;   - TP=1 (g_tp1_mode != 0) or uninitialized Async CE: rank-0-only (TP=1) or
;     dual-rank (TP=2) gpu_dma_copy fallback (NEVER accesses g_dev[1] or ace_ctx_ptr(1)
;     when g_tp1_mode != 0!).
; Returns rax = 0 OK, -1 DMA/timeout/poisoned error.
sync_df2_state_to_vram:
    xor     esi, esi
df2_sync_state_and_far_rope:
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .sd_err_fast
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                              ; 16B aligned before calls
    mov     r12d, edi                           ; state_nbytes
    mov     r13d, esi                           ; include_far_rope (0 or 1)
    sfence

    cmp     dword [rel g_tp1_mode], 0
    jne     .sd_fallback
    cmp     dword [rel g_async_ce + ACE_INITIALIZED], 0
    je      .sd_fallback
    cmp     dword [rel g_async_ce + ACE_CTX_SIZE + ACE_INITIALIZED], 0
    je      .sd_fallback

    inc     qword [rel g_df2_ce_seq]
    mov     r14, [rel g_df2_ce_seq]

    ; Submit BOTH GPU 0 and GPU 1 Async CE DMAs concurrently before waiting on either!
    xor     ebx, ebx                            ; rank = 0, 1
.sd_sub_rk:
    mov     edi, ebx
    call    ace_ctx_ptr
    mov     rbp, [rax + ACE_PB_VA]
    lea     r15, [rbp + DF2_ACE_PB_OFF]
    mov     rdi, r15

    test    r12d, r12d
    jz      .sd_chk_far
    mov     rax, rbx
    imul    rax, G_STRIDE
    lea     r8, [rel g_dev]
    mov     rsi, [r8 + rax + G_CTRL_VA]
    add     rsi, CTRL_DF2_STATE_OFF             ; src_va (sysmem)
    mov     rdx, [r8 + rax + G_ACT_VA]
    add     rdx, ACT_STATE_OFF                  ; dst_va (VRAM)
    mov     ecx, r12d
    call    ace_pb_emit_dma_1d_bare
    mov     rdi, rax

.sd_chk_far:
    test    r13d, r13d
    jz      .sd_emit_rel
    mov     rax, rbx
    imul    rax, G_STRIDE
    lea     r8, [rel g_dev]
    mov     rsi, [r8 + rax + G_CTRL_VA]
    add     rsi, CTRL_DF2_FAR_ROPE_OFF          ; src_va (sysmem)
    lea     r8, [rel g_df2_far_va]
    mov     rdx, [r8 + rbx*8]
    add     rdx, [rel g_df2_far_off_bcs]        ; dst_va (VRAM)
    mov     ecx, 512
    call    ace_pb_emit_dma_1d_bare
    mov     rdi, rax

.sd_emit_rel:
    lea     rsi, [rbp + DF2_ACE_SEM_OFF]
    mov     edx, r14d
    call    ace_pb_emit_flush_rel_overwrite
    sub     rax, r15
    shr     rax, 2
    mov     edi, ebx
    mov     rsi, r15
    mov     edx, eax
    call    ace_submit
    inc     ebx
    cmp     ebx, 2
    jl      .sd_sub_rk

    ; Wait for BOTH GPU 0 and GPU 1 Async CE completions
    xor     ebx, ebx
.sd_wt_rk:
    mov     edi, ebx
    call    ace_ctx_ptr
    mov     rdi, [rax + ACE_PB_VA]
    add     rdi, DF2_ACE_SEM_OFF
    mov     rsi, r14
    call    gpu_wait_u64
    test    rax, rax
    js      .sd_err
    inc     ebx
    cmp     ebx, 2
    jl      .sd_wt_rk
    xor     eax, eax
    jmp     .sd_ret

.sd_fallback:
    xor     ebx, ebx
.sd_fb_rk:
    mov     edi, ebx
    call    gpu_set_active
    test    r12d, r12d
    jz      .sd_fb_far
    mov     rax, rbx
    imul    rax, G_STRIDE
    lea     r8, [rel g_dev]
    mov     rdi, [r8 + rax + G_ACT_VA]
    add     rdi, ACT_STATE_OFF
    mov     rsi, [r8 + rax + G_CTRL_VA]
    add     rsi, CTRL_DF2_STATE_OFF
    mov     edx, r12d
    call    gpu_dma_copy
    test    rax, rax
    js      .sd_err
.sd_fb_far:
    test    r13d, r13d
    jz      .sd_fb_nxt
    mov     rax, rbx
    imul    rax, G_STRIDE
    lea     r8, [rel g_dev]
    mov     rsi, [r8 + rax + G_CTRL_VA]
    add     rsi, CTRL_DF2_FAR_ROPE_OFF
    lea     r8, [rel g_df2_far_va]
    mov     rdi, [r8 + rbx*8]
    add     rdi, [rel g_df2_far_off_bcs]
    mov     edx, 512
    call    gpu_dma_copy
    test    rax, rax
    js      .sd_err
.sd_fb_nxt:
    inc     ebx
    cmp     dword [rel g_tp1_mode], 0
    jne     .sd_ok
    cmp     ebx, 2
    jl      .sd_fb_rk
.sd_ok:
    xor     eax, eax
    jmp     .sd_ret
.sd_err:
    mov     rax, -1
.sd_ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.sd_err_fast:
    mov     rax, -1
    ret

submit_and_wait_dual:
    push    rbx
    push    r12
    push    r13
    mov     r12d, edi
    mov     r13, rsi

    ; Write BAR1 WC release payload(s) first, flush WC once, then issue BAR1
    ; readback(s) (overlapped back-to-back PCIe RTTs in TP=2, rank 0 only in TP=1)
    ; before ringing compute doorbell(s).
    lea     rbx, [rel g_dev]
    inc     qword [rbx + G_SEM_SEQ]
    mov     rax, [rbx + G_SEM_SEQ]
    mov     rcx, [rbx + r13]
    mov     [rcx + QMD_REL0_PAYLOAD_OFF], eax

    cmp     dword [rel g_tp1_mode], 0
    jne     .swd_tp1_sub
    lea     rbx, [rel g_dev + G_STRIDE]
    inc     qword [rbx + G_SEM_SEQ]
    mov     rax, [rbx + G_SEM_SEQ]
    mov     rdx, [rbx + r13]
    mov     [rdx + QMD_REL0_PAYLOAD_OFF], eax

    sfence
    mov     eax, [rcx + QMD_REL0_PAYLOAD_OFF]
    mov     r8d, [rdx + QMD_REL0_PAYLOAD_OFF]
    lfence
    jmp     .swd_sub_g0

.swd_tp1_sub:
    sfence
    mov     eax, [rcx + QMD_REL0_PAYLOAD_OFF]
    lfence

.swd_sub_g0:
    xor     edi, edi
    call    gpu_set_active
    mov     rdi, [rel g_dev + G_CTRL_VA]
    add     rdi, r12
    mov     esi, 8
    call    gpu_submit_compute

    cmp     dword [rel g_tp1_mode], 0
    jne     .swd_wait0
    mov     edi, 1
    call    gpu_set_active
    mov     rdi, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     rdi, r12
    mov     esi, 8
    call    gpu_submit_compute

.swd_wait0:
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
    cmp     dword [rel g_tp1_mode], 0
    jne     .w1_ok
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
    xor     esi, esi
    cmp     dword [rel g_tp1_mode], 0
    jne     .ing_rope_call
    mov     rsi, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     rsi, CTRL_DF2_RCOS_CTX_OFF
.ing_rope_call:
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
    cmp     dword [rel g_tp1_mode], 0
    jne     .ing_tp1_patch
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
    mov     edi, 0x170
    cmp     dword [rel df2_mode], 0
    je      .ing_off_ok
    mov     edi, 0x168                          ; k_q19_f32_to_f16_5120_sm70 src_f32_va @ c0[0x168]!
.ing_off_ok:
    mov     rdx, [rel g_dev + G_DF2_ING_FIRST]
    mov     [rdx + QSLOT_CBUF_OFF + rdi], rcx
    mov     rcx, [rel g_dev + G_STRIDE + G_DF2_AUX_VA]
    add     rcx, DF2_TAP_OFF
    add     rcx, rax
    mov     rsi, [rel g_dev + G_STRIDE + G_DF2_ING_FIRST]
    mov     [rsi + QSLOT_CBUF_OFF + rdi], rcx
    cmp     dword [rel df2_mode], 0
    je      .ing_gx_ok
    ; Tight grid_x = ceil(ebx * 12800 / 5120) = (ebx * 5 + 1) >> 1 (3..20 CTAs)
    lea     ecx, [rbx + rbx*4 + 1]
    shr     ecx, 1
    mov     [rdx + 12*4], ecx
    mov     [rsi + 12*4], ecx
    jmp     .ing_gx_ok
.ing_tp1_patch:
    ; TP=1: all 5 tap layers live contiguously as [B, 25600] f32 (102,400 B/tok) in G_DF2_AUX_VA[0]!
    ; Patch src_va (c0[0x168]) on BOTH half-0 and half-1 k_df2_ms_gather_f16_sm70 QMDs!
    mov     rax, r12
    imul    rax, 102400
    mov     rcx, [rel g_dev + G_DF2_AUX_VA]
    add     rcx, DF2_TAP_OFF
    add     rcx, rax
    mov     rdx, [rel g_tp1_df2_ing_g0_qmd]
    mov     [rdx + QSLOT_CBUF_OFF + 0x168], rcx
    mov     rsi, [rel g_tp1_df2_ing_g1_qmd]
    mov     [rsi + QSLOT_CBUF_OFF + 0x168], rcx
.ing_gx_ok:

    mov     edi, 0x1100
    call    sync_df2_state_to_vram
    test    rax, rax
    js      .ret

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
    cmp     dword [rel g_tp1_mode], 0
    jne     .cs_tp1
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
    jmp     .cs_after
.cs_tp1:
    xor     edi, edi
    call    gpu_set_active
    mov     rdi, [rel g_dev + G_ST_VA]
    lea     rsi, [rdi + ST_CONV1_OFF]
    mov     rdx, (48 * ST_CONV_LAYER)
    call    gpu_dma_copy
    mov     rdi, [rel g_tp1_st_va]
    lea     rsi, [rdi + ST_CONV1_OFF]
    mov     rdx, (48 * ST_CONV_LAYER)
    call    gpu_dma_copy
.cs_after:
    call    q38_loop_sync_conv_for_spec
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
    call    df2_reset_spec_patch_cache
    call    ev_tau_reset_stats

    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; df2_reset_spec_patch_cache()
;   Resets G_SPEC_NPATCH delta-cache state on engine init, q38_engine_reset,
;   and decode start so the next verify step re-syncs all BAR1 QMD fields.
; ----------------------------------------------------------------------------
df2_reset_spec_patch_cache:
    mov     dword [rel g_last_spec_patched_B], 0
    mov     dword [rel g_last_spec_patched_pos], 0xFFFFFFFF
    mov     dword [rel g_last_spec_patched_swiglu], 0
    mov     dword [rel g_last_spec_patched_ceil4], 0
    ret

; ----------------------------------------------------------------------------
; df2_patch_spec_qmds(edi = u32 B [1..8], esi = u32 pos, edx = u32 call_seq)
;   Delta-cached BAR1 QMD patcher for DFlash2 Verify (spec_graph) across ranks
;   0..g_n_ranks-1 (1 in TP=1, 2 in TP=2):
;     - Always updates G_SPEC_FIRST_QMD cbuf0[+0x188] = call_seq.
;     - Updates cbuf0[+0x184] = pos ONLY when pos != g_last_spec_patched_pos
;       (or on initial post-reset miss when g_last_spec_patched_B == 0).
;     - On steady-state B == g_last_spec_patched_B: skips the entire
;       G_SPEC_NPATCH BAR1 loop, cbuf0[+0x180], cbuf0[+0x18c], and DW5/DW33.
;     - On B transition: updates cbuf0[+0x180] = B and G_SPEC_NPATCH grid dims
;       (skipping PT_GRID_X_SWIGLU / PT_GRID_Y_CEIL4 writes when derived grid
;       counts are unchanged), and asserts sticky DW5/DW33 INV_CONST + zero
;       cbuf0[+0x18c] once on initial post-reset sync.
; ----------------------------------------------------------------------------
df2_patch_spec_qmds:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r15d, edi                           ; B (1..8)
    mov     ebp, esi                            ; pos
    mov     r14d, edx                           ; call_seq

    mov     r8d, [rel g_last_spec_patched_B]    ; prev_B (0 = initial / post-reset)
    xor     r9d, r9d                            ; ceil4
    xor     r10d, r10d                          ; swiglu_gx
    cmp     r15d, r8d
    je      .dpsq_ranks
    lea     r9d, [r15d + 3]
    shr     r9d, 2                              ; ceil(B / 4)
    mov     r10d, r15d
    imul    r10d, FFN_LOCAL
    add     r10d, 511
    shr     r10d, 9                             ; ceil(B * FFN_LOCAL / 512)

.dpsq_ranks:
    xor     r13d, r13d                          ; rank = 0, 1
.dpsq_rk:
    mov     rax, r13
    imul    rax, G_STRIDE
    lea     r12, [rel g_dev]
    add     r12, rax

    mov     rbx, [r12 + G_SPEC_FIRST_QMD]
    mov     [rbx + QSLOT_CBUF_OFF + 0x188], r14d ; call_seq (monotonic every step)
    test    r8d, r8d
    jz      .dpsq_wr_pos
    cmp     ebp, [rel g_last_spec_patched_pos]
    je      .dpsq_pos_ok
.dpsq_wr_pos:
    mov     [rbx + QSLOT_CBUF_OFF + 0x184], ebp ; pos
.dpsq_pos_ok:
    cmp     r15d, r8d
    je      .dpsq_pt_done

    mov     [rbx + QSLOT_CBUF_OFF + 0x180], r15d ; B
    test    r8d, r8d
    jnz     .dpsq_do_arr
    mov     dword [rbx + QSLOT_CBUF_OFF + 0x18c], 0
    or      dword [rbx + 5*4],  QMD_DW5_INV_CONST
    or      dword [rbx + 33*4], QMD_DW33_CBUF0_INV

.dpsq_do_arr:
    mov     ecx, [r12 + G_SPEC_NPATCH]
    mov     rax, r13
    shl     rax, 11
    shl     rax, 4
    lea     rbx, [rel g_spec_patch_arr]
    add     rbx, rax
    mov     r11d, [rel g_last_spec_patched_ceil4]
.dpsq_pt_lp:
    test    ecx, ecx
    jz      .dpsq_pt_done
    mov     rdi, [rbx]
    mov     eax, [rbx + 8]
    cmp     eax, PT_GRID_X_B
    je      .dpsq_xb
    cmp     eax, PT_GRID_Y_B
    je      .dpsq_yb
    cmp     eax, PT_GRID_X_SWIGLU
    je      .dpsq_sw
    cmp     r9d, r11d
    je      .dpsq_nxt
    mov     [rdi + 13*4], r9d
    jmp     .dpsq_nxt
.dpsq_xb:
    mov     [rdi + 12*4], r15d
    jmp     .dpsq_nxt
.dpsq_yb:
    mov     [rdi + 13*4], r15d
    jmp     .dpsq_nxt
.dpsq_sw:
    cmp     r10d, [rel g_last_spec_patched_swiglu]
    je      .dpsq_nxt
    mov     [rdi + 12*4], r10d
.dpsq_nxt:
    add     rbx, 16
    dec     ecx
    jmp     .dpsq_pt_lp
.dpsq_pt_done:
    inc     r13d
    cmp     r13d, [rel g_n_ranks]
    jl      .dpsq_rk

    mov     [rel g_last_spec_patched_pos], ebp
    cmp     r15d, r8d
    je      .dpsq_hit
    mov     [rel g_last_spec_patched_B], r15d
    mov     [rel g_last_spec_patched_swiglu], r10d
    mov     [rel g_last_spec_patched_ceil4], r9d
    inc     qword [rel g_spec_patch_misses]
    jmp     .dpsq_ret
.dpsq_hit:
    inc     qword [rel g_spec_patch_hits]
.dpsq_ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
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

    mov     eax, [rsp + 4]
    mov     [rel g_df2_last_verify_b], eax
    mov     dword [rel g_df2_last_mode], 2
    dec     eax
    mov     [rel g_df2_last_k], eax
    mov     qword [rel g_df2_last_draft_ns], 0

    cmp     dword [rsp + 4], 1
    jle     .do_b1_plain_path

    ; M8-SAM Phase-A & Top7LmsCtrl (--sam / --spec auto) decision hook.
    ; Active for both greedy (T=0) and stochastic (T>0 / presence_penalty) decoding;
    ; when g_sampling_active != 0 and mode == 1, .do_sam_or_plain_sync populates exact
    ; point-mass q_j = delta_{x_j} so pr7_df2_reject_sample stays strictly lossless.
    ; (STRICT invariant: DFlash2 stays k=7!)
    mov     eax, [rel g_sam_enabled]
    or      eax, [rel g_spec_auto]
    jz      .do_full_draft
    mov     edi, [rsp + 4]
    dec     edi                                 ; max_k_draft (1..7)
    mov     rsi, [rsp + 8]
    add     rsi, 4                              ; out_draft_ptr = verify_ids[1..]
    call    q38_sam_decide                      ; eax = mode (0=plain, 1=SAM, 2=DFlash2), edx = k_draft
    mov     [rel g_df2_last_mode], eax
    mov     [rel g_df2_last_k], edx
    cmp     eax, 2
    je      .do_full_draft
    ; mode == 0 (plain, k=0) OR mode == 1 (M8-SAM, k=1..7): skip 5-layer DFlash2 draft graph!
    lea     ecx, [edx + 1]                      ; actual verify_B = 1 + k_draft
    mov     [rsp + 4], ecx
    mov     [rel g_df2_last_verify_b], ecx
    jmp     .do_sam_or_plain_sync

.do_b1_plain_path:
    mov     dword [rel g_df2_last_mode], 0
    mov     dword [rel g_df2_last_k], 0
    mov     dword [rel g_df2_last_verify_b], 1
.do_sam_or_plain_sync:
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
    cmp     dword [rel g_tp1_mode], 0
    jne     .b1_st_ok
    mov     rbx, [rel g_dev + G_STRIDE + G_CTRL_VA]
    mov     [rbx + CTRL_DF2_STATE_OFF + 32], eax
    mov     [rbx + CTRL_DF2_STATE_OFF + 36], edx
.b1_st_ok:
    mov     edi, 64
    call    sync_df2_state_to_vram
    test    rax, rax
    js      .step_ret
    call    sys_clock_ns
    mov     rcx, rax
    sub     rcx, [rsp + 24]
    mov     [rel g_df2_last_draft_ns], rcx
    add     [rel g_df2_draft_ns], rcx
    mov     [rsp + 24], rax
    mov     rdi, [rsp + 8]
    mov     eax, [rel g_df2_anchor_tok]
    mov     [rdi], eax
    ; Under T>0 / sampling with M8-SAM (mode == 1): populate exact lossless point-mass
    ; proposal q_j(x_j) = 1.0f into g_df2_draft_{ids,probs}[j*20 + 0], padding slots
    ; 1..19 with {0xFFFFFFFF, 0.0f}. Plain mode == 0 (B=1, k_draft=0) skips straight
    ; to .draft_done so df2_verify_reject_block samples p_target[0] directly.
    cmp     dword [rel g_sampling_active], 0
    je      .draft_done
    cmp     dword [rel g_df2_last_mode], 1
    jne     .draft_done
    mov     ecx, [rel g_df2_last_k]             ; k_draft in 1..7
    test    ecx, ecx
    jle     .draft_done
    cmp     ecx, 7
    jbe     .sam_pm_k_ok
    mov     ecx, 7
.sam_pm_k_ok:
    lea     r10, [rel g_df2_draft_ids]
    lea     r11, [rel g_df2_draft_probs]
    xor     r8d, r8d                            ; j = 0..k_draft-1
.sam_pm_lp:
    cmp     r8d, ecx
    jge     .draft_done
    mov     eax, [rdi + r8*4 + 4]               ; x_j = verify_ids[j + 1]
    mov     [r10], eax
    mov     dword [r11], 0x3f800000             ; 1.0f
    mov     edx, 1
.sam_pm_pad:
    mov     dword [r10 + rdx*4], 0xFFFFFFFF
    mov     dword [r11 + rdx*4], 0
    inc     edx
    cmp     edx, 20
    jl      .sam_pm_pad
    add     r10, 80                             ; next row (20 * 4 bytes)
    add     r11, 80
    inc     r8d
    jmp     .sam_pm_lp

.do_full_draft:
    mov     ecx, [rel g_df2_n_ctx]
    test    ecx, ecx
    jz      .skip_ctx_rope
    mov     rdi, [rel g_dev + G_CTRL_VA]
    add     rdi, CTRL_DF2_RCOS_CTX_OFF
    xor     esi, esi
    cmp     dword [rel g_tp1_mode], 0
    jne     .df2_cr_call
    mov     rsi, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     rsi, CTRL_DF2_RCOS_CTX_OFF
.df2_cr_call:
    mov     edx, [rel g_df2_ctx_pos0]
    call    fill_df2_rope
.skip_ctx_rope:
    mov     rdi, [rel g_dev + G_CTRL_VA]
    add     rdi, CTRL_DF2_RCOS_BLK_OFF
    xor     esi, esi
    cmp     dword [rel g_tp1_mode], 0
    jne     .df2_br_call
    mov     rsi, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     rsi, CTRL_DF2_RCOS_BLK_OFF
.df2_br_call:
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
    cmp     ecx, [rel g_n_ranks]
    jl      .df2_st_lp

    mov     rbx, [rel g_dev + G_CTRL_VA]
    mov     dword [rbx + CTRL_DF2_STATE_OFF + 16], 7
    cmp     dword [rel g_tp1_mode], 0
    jne     .df2_b7_ok
    mov     rbx, [rel g_dev + G_STRIDE + G_CTRL_VA]
    mov     dword [rbx + CTRL_DF2_STATE_OFF + 16], 7
.df2_b7_ok:
    call    df2_supp_sync_ctrl
    xor     esi, esi
    cmp     dword [rel g_df2_ret_cap], 0
    je      .df2_sync_go
    call    df2_far_fill_base_rope_ctrl
    mov     esi, eax
.df2_sync_go:
    mov     edi, 0x2100
    call    df2_sync_state_and_far_rope
    test    rax, rax
    js      .step_ret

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
    mov     [rel g_df2_last_draft_ns], rcx
    add     [rel g_df2_draft_ns], rcx
    mov     [rsp + 24], rax

    cmp     dword [rel g_sampling_active], 0
    jne     .draft_prob_sample
    mov     rsi, [rel g_dev + G_CTRL_VA]
    add     rsi, CTRL_DF2_VERIFY_OFF
    mov     rdi, [rsp + 8]
    mov     ecx, 8
    rep     movsd
    jmp     .draft_ev_tau
.draft_prob_sample:
    mov     rdi, [rsp + 8]
    mov     esi, [rsp + 4]
    call    df2_sample_draft_block
.draft_ev_tau:
    mov     edi, [rsp + 0]
    mov     esi, [rsp + 4]
    call    df2_maybe_apply_ev_tau
    mov     [rsp + 4], eax
.draft_done:

    mov     r15d, [rsp + 4]
    mov     ebp, [rsp + 0]
    mov     r14, [rsp + 8]

    cmp     dword [rel g_loop_active], 0
    je      .sp_stock_ver
    call    q38_loop_effective_t
    cmp     eax, 2
    jl      .sp_stock_ver
    mov     rdi, r14
    mov     esi, r15d
    mov     edx, ebp
    call    q38_loop_spec_verify
    test    eax, eax
    js      .step_ret
    jmp     .sp_after_ver
.sp_stock_ver:
    mov     edi, [rel g_sampling_active]
    call    q38_sync_lmh_t20_mode
    cmp     dword [rel g_dlsa_enabled], 0
    je      .sp_dlsa_ready
    mov     edi, ebp
    mov     esi, r15d
    mov     edx, 1
    call    q38_dlsa_prepare_step
    test    rax, rax
    js      .step_ret
.sp_dlsa_ready:
    cld
    mov     rdi, [rel g_dev + G_CTRL_VA]
    add     rdi, CTRL_TOKS_OFF
    mov     rsi, r14
    mov     ecx, r15d
    rep     movsd
    cmp     dword [rel g_tp1_mode], 0
    jne     .sp_toks_ok
    mov     rdi, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     rdi, CTRL_TOKS_OFF
    mov     rsi, r14
    mov     ecx, r15d
    rep     movsd
.sp_toks_ok:
    mov     edi, r15d
    mov     esi, ebp
    mov     edx, [rel g_call_seq]
    call    df2_patch_spec_qmds
    inc     dword [rel g_call_seq]

%ifdef PROFILE_QMD
    mov     dword [rel g_last_run_was_b8], 2
%endif
    mov     edi, CTRL_PB_SPEC_OFF
    mov     esi, G_SPEC_LAST_QMD
    call    submit_and_wait_dual
    test    rax, rax
    js      .step_ret
    cmp     dword [rel g_dlsa_enabled], 0
    je      .sp_dlsa_post
    lea     eax, [ebp + r15d]
    mov     [rel g_dlsa_last_end_pos], eax
.sp_dlsa_post:
%ifdef PROFILE_QMD
    mov     rax, [rel g_dev + G_CTRL_VA]
    mov     rax, [rax + CTRL_SEM_OFF + 8]
    mov     [rel g_prof_spec_end_ts], rax
%endif

.sp_after_ver:
    call    sys_clock_ns
    sub     rax, [rsp + 24]
    mov     [rel g_df2_last_verify_ns], rax
    add     [rel g_df2_verify_ns], rax

    cmp     dword [rel g_sampling_active], 0
    je      .sp_greedy_red
    mov     rdi, r14
    mov     rsi, [rsp + 16]
    mov     edx, r15d
    call    df2_verify_reject_block
    jmp     .step_ret
.sp_greedy_red:
    mov     r8, [rel g_dev + G_CTRL_VA]
    add     r8, CTRL_OUT_OFF
    mov     r9, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     r9, CTRL_OUT_OFF
    cmp     dword [rel g_tp1_mode], 0
    je      .sp_gr_r9_ok
    lea     r9, [r8 + (CTRL_OUT_TP1_OFF - CTRL_OUT_OFF)]
.sp_gr_r9_ok:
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
    call    q38_b8_remap_tok_edx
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
    push    rdi
    push    rsi
    push    rdx
    cmp     dword [rel g_loop_active], 0
    je      .dcm_stock
    call    q38_loop_effective_t
    cmp     eax, 2
    jl      .dcm_stock
    mov     edi, [rsp + 16]
    call    q38_loop_spec_commit
    pop     rdx
    pop     rsi
    pop     rdi
    mov     dword [rel g_df2_prev_a], 0
    mov     dword [rel g_df2_log_slot], 0
    mov     [rel g_df2_n_ctx], edi
    mov     [rel g_df2_ctx_pos0], esi
    lea     eax, [esi + edi]
    mov     [rel g_df2_ctx_len], eax
    mov     [rel g_df2_anchor_tok], edx
    inc     qword [rel g_df2_steps]
    mov     eax, edi
    add     [rel g_df2_acc_total], rax
    ret
.dcm_stock:
    pop     rdx
    pop     rsi
    pop     rdi
    mov     [rel g_df2_prev_a], edi
    xor     dword [rel g_df2_log_slot], 1
    mov     [rel g_df2_n_ctx], edi
    mov     [rel g_df2_ctx_pos0], esi
    lea     eax, [esi + edi]
    mov     [rel g_df2_ctx_len], eax
    mov     [rel g_df2_anchor_tok], edx
    cmp     dword [rel g_dlsa_enabled], 0
    je      .dcm_dlsa_ok
    push    rdi
    mov     edi, eax
    call    q38_dlsa_note_rollback
    pop     rdi
.dcm_dlsa_ok:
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
    cmp     dword [rel g_tp1_mode], 0
    jne     .fl_st_ok
    mov     r8, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     r8, CTRL_DF2_STATE_OFF
    mov     [r8 + 32], eax
    mov     [r8 + 36], edx
.fl_st_ok:

    mov     edi, 64
    call    sync_df2_state_to_vram
    test    rax, rax
    js      .fl_ret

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

; ============================================================================
; PR #7 Item #3: Lossless Probabilistic DFlash2 Draft & Rejection Helpers
; ============================================================================
; df2_sample_draft_block(rdi = u32 verify_ids[8], esi = B in 2..8)
df2_sample_draft_block:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                             ; 16B aligned!
    mov     r12, rdi                            ; verify_ids
    mov     eax, [rel g_df2_anchor_tok]
    mov     [r12], eax                          ; verify_ids[0] = anchor
    lea     r13d, [esi - 1]                     ; k_draft = B - 1 (1..7)
    test    r13d, r13d
    jle     .dsd_ret
    ; GPU 0 k_df2_top16_merge_sm70 (and optional k_frspec_remap_top16_sm70) already wrote
    ; merged canonical [7, 16] Top-16 logits & IDs directly to CPU-cached G_CTRL_VA[0]
    ; (CTRL_DF2_T16_VAL_OFF / CTRL_DF2_T16_ID_OFF) with QMD_DW11_SYSMEMBAR -> 0 D2H DMAs!
    lfence
    xor     ebx, ebx                            ; j = 0..k_draft-1
.dsd_lp:
    cmp     ebx, r13d
    jge     .dsd_restore
    mov     r14d, ebx
    shl     r14d, 6                             ; j * 16 * 4 = j * 64
    mov     r15d, ebx
    imul    r15d, 80                            ; j * 20 * 4 = j * 80
    lea     rax, [rel g_df2_draft_probs]
    add     rax, r15
    sub     rsp, 8
    push    rax                                 ; [rsp+0] = out_probs (16B aligned!)
    mov     rdi, [rel g_dev + G_CTRL_VA]
    lea     rsi, [rdi + CTRL_DF2_T16_ID_OFF]
    add     rdi, CTRL_DF2_T16_VAL_OFF
    add     rdi, r14
    add     rsi, r14
    mov     edx, 16
    lea     rcx, [rel g_sampler_cfg]
    lea     r8,  [rel g_req_rng]
    lea     r9,  [rel g_presence_bitset]
    call    pr7_sample_top20
    add     rsp, 16
    mov     ebp, eax                            ; sampled draft token x
    mov     [r12 + rbx*4 + 4], ebp              ; verify_ids[j + 1] = x
    ; Copy 16 IDs -> g_df2_draft_ids[j*20..+15] and pad slots 16..19 with {0.0f, 0xFFFFFFFF}
    mov     rsi, [rel g_dev + G_CTRL_VA]
    add     rsi, CTRL_DF2_T16_ID_OFF
    add     rsi, r14
    lea     rdi, [rel g_df2_draft_ids]
    add     rdi, r15
    cld
    mov     ecx, 16
    rep     movsd
    mov     dword [rdi + 0],  0xFFFFFFFF
    mov     dword [rdi + 4],  0xFFFFFFFF
    mov     dword [rdi + 8],  0xFFFFFFFF
    mov     dword [rdi + 12], 0xFFFFFFFF
    lea     rdi, [rel g_df2_draft_probs]
    add     rdi, r15
    xor     eax, eax
    mov     [rdi + 64], eax
    mov     [rdi + 68], eax
    mov     [rdi + 72], eax
    mov     [rdi + 76], eax
    ; Tentatively mark x in g_presence_bitset (saving prior bit for reverse restore)
    lea     rdi, [rel g_presence_bitset]
    mov     esi, ebp
    call    pr7_presence_has
    lea     rcx, [rel g_df2_orig_pres]
    mov     [rcx + rbx], al
    lea     rdi, [rel g_presence_bitset]
    mov     esi, ebp
    call    pr7_presence_mark
    inc     ebx
    jmp     .dsd_lp
.dsd_restore:
    lea     r8, [rel g_presence_bitset]
    lea     r9, [rel g_df2_orig_pres]
    mov     ebx, r13d
.dsd_rlp:
    dec     ebx
    js      .dsd_ret
    cmp     byte [r9 + rbx], 0
    jne     .dsd_rlp
    mov     eax, [r12 + rbx*4 + 4]
    cmp     eax, PR7_VOCAB_MAX
    jae     .dsd_rlp
    mov     ecx, eax
    shr     eax, 6
    and     ecx, 63
    btr     [r8 + rax*8], rcx
    jmp     .dsd_rlp
.dsd_ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; df2_verify_reject_block(rdi = verify_ids, rsi = out_ttoks, edx = B) -> eax = 0 OK / <0 err
df2_verify_reject_block:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 104                            ; [rsp+0..79]=Pr7Df2RejectArgs (16B aligned!)
    mov     r12, rdi                            ; verify_ids
    mov     r13, rsi                            ; out_ttoks
    mov     r14d, edx                           ; B (1..8)
    ; Merge GPU 0 + GPU 1 target Top-20 -> G_CTRL_VA[0] + CTRL_T20_VAL/ID_OFF
    mov     edi, r14d
    call    q38_run_target_top20_merge
    test    eax, eax
    js      .dvr_ret
    ; Materialize exact target_probs[0..B-1][0..19] with matching tentative presence bits
    xor     ebx, ebx                            ; j = 0..B-1
.dvr_plp:
    cmp     ebx, r14d
    jge     .dvr_prestore
    test    ebx, ebx
    jz      .dvr_no_mark
    mov     ebp, [r12 + rbx*4]                  ; verify_ids[j]
    lea     rdi, [rel g_presence_bitset]
    mov     esi, ebp
    call    pr7_presence_has
    lea     rcx, [rel g_df2_orig_pres]
    mov     [rcx + rbx - 1], al
    lea     rdi, [rel g_presence_bitset]
    mov     esi, ebp
    call    pr7_presence_mark
.dvr_no_mark:
    mov     r15d, ebx
    imul    r15d, 80                            ; j * 20 * 4
    lea     rax, [rel g_df2_target_probs]
    add     rax, r15
    sub     rsp, 8
    push    rax
    mov     rdi, [rel g_dev + G_CTRL_VA]
    lea     rsi, [rdi + CTRL_T20_ID_OFF]
    add     rdi, CTRL_T20_VAL_OFF
    add     rdi, r15
    add     rsi, r15
    mov     edx, 20
    lea     rcx, [rel g_sampler_cfg]
    xor     r8d, r8d                            ; rng = NULL (compute probs only!)
    lea     r9,  [rel g_presence_bitset]
    call    pr7_sample_top20
    add     rsp, 16
    inc     ebx
    jmp     .dvr_plp
.dvr_prestore:
    lea     r8, [rel g_presence_bitset]
    lea     r9, [rel g_df2_orig_pres]
    lea     ebx, [r14d - 1]
.dvr_rlp:
    dec     ebx
    js      .dvr_reject
    cmp     byte [r9 + rbx], 0
    jne     .dvr_rlp
    mov     eax, [r12 + rbx*4 + 4]
    cmp     eax, PR7_VOCAB_MAX
    jae     .dvr_rlp
    mov     ecx, eax
    shr     eax, 6
    and     ecx, 63
    btr     [r8 + rax*8], rcx
    jmp     .dvr_rlp
.dvr_reject:
    mov     [rsp + DF2R_VERIFY_IDS], r12
    lea     rax, [rel g_df2_draft_probs]
    mov     [rsp + DF2R_DRAFT_PROBS], rax
    lea     rax, [rel g_df2_draft_ids]
    mov     [rsp + DF2R_DRAFT_IDS], rax
    lea     rax, [rel g_df2_target_probs]
    mov     [rsp + DF2R_TARGET_PROBS], rax
    mov     rax, [rel g_dev + G_CTRL_VA]
    add     rax, CTRL_T20_ID_OFF
    mov     [rsp + DF2R_TARGET_IDS], rax
    lea     rax, [rel g_req_rng]
    mov     [rsp + DF2R_RNG], rax
    mov     [rsp + DF2R_OUT_COMMITTED], r13
    mov     [rsp + DF2R_B], r14d
    mov     dword [rsp + DF2R_K], 20
    movss   xmm0, [rel g_sampler_cfg + SCFG_TEMPERATURE]
    xorps   xmm1, xmm1
    mov     eax, 1
    ucomiss xmm0, xmm1
    jbe     .dvr_gset
    xor     eax, eax
.dvr_gset:
    mov     [rsp + DF2R_GREEDY_FLAG], eax
    mov     dword [rsp + DF2R_PAD], 0
    mov     qword [rsp + DF2R_RESERVED], 0
    mov     rdi, rsp
    call    pr7_df2_reject_sample
    test    eax, eax
    jle     .dvr_err
    mov     [rel g_df2_last_prob_n_comm], eax
    xor     eax, eax
    jmp     .dvr_ret
.dvr_err:
    mov     eax, -1
.dvr_ret:
    add     rsp, 104
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .bss
alignb 64
g_df2_draft_probs:      resd 160
g_df2_draft_ids:        resd 160
g_df2_target_probs:     resd 160
g_df2_orig_pres:        resb 8
alignb 8
g_df2_ce_seq:           resq 1      ; monotonic host sem seq for DF2_ACE_SEM_OFF
g_spec_patch_hits:      resq 1      ; G_SPEC_NPATCH delta-cache steady-state hits
g_spec_patch_misses:    resq 1      ; G_SPEC_NPATCH delta-cache B-transition misses
g_last_spec_patched_pos:    resd 1  ; cached pos on G_SPEC_FIRST_QMD (0xFFFFFFFF = invalid)
g_last_spec_patched_swiglu: resd 1  ; cached PT_GRID_X_SWIGLU grid_x
g_last_spec_patched_ceil4:  resd 1  ; cached PT_GRID_Y_CEIL4 grid_y
g_df2_ret_cap:          resd 1      ; 0=off (default), 16384=16k, 32768=32k
g_df2_ret_nc:           resd 1      ; cap / 16 (0, 1024, or 2048)
g_df2_far_va:           resq 2      ; per-rank contiguous VRAM slab (0 when off)
g_df2_far_hmem:         resd 2      ; NVRM memory handles for cleanup on partial fail
g_df2_far_alloc_bytes:  resq 1      ; 2 MiB-aligned NVRM allocation size per GPU
g_df2_far_off_vq:       resq 1
g_df2_far_off_ks:       resq 1
g_df2_far_off_vs:       resq 1
g_df2_far_off_ksum:     resq 1
g_df2_far_off_pos:      resq 1
g_df2_far_off_cpos:     resq 1
g_df2_far_pos_bytes:    resq 1      ; sizeof(far_pos) + sizeof(far_cpos)
g_df2_far_off_wsk:      resq 1
g_df2_far_off_wsv:      resq 1
g_df2_far_off_wsc:      resq 1
g_df2_far_off_wst:      resq 1
g_df2_far_off_wsn:      resq 1
g_df2_far_off_dcos:     resq 1
g_df2_far_off_dsin:     resq 1
g_df2_far_off_bcs:      resq 1
section .rodata
m_df2r_nodf2:   db "[DF2-Retrieve] disabled (requires --dflash2)", 10, 0
m_df2r_ok1:     db "[DF2-Retrieve] Pre-RoPE int8 Far-KV enabled (cap=", 0
m_df2r_ok2:     db ", chunks=", 0
m_df2r_ok3:     db ", K=32, vram=", 0
m_df2r_ok4:     db " MiB/GPU)", 10, 0
m_df2r_oom1:    db "[ERR] --df2-retrieve: insufficient GPU VRAM (need ", 0
m_df2r_oom2:    db " MiB/GPU); use --df2-retrieve 16k|off or reduce --max-seq", 10, 0
m_df2r_badcap:  db "[ERR] --df2-retrieve: unsupported capacity (expected 16384 or 32768)", 10, 0
section .text

; ============================================================================
; Pre-RoPE Int8 Far-KV Passage Retrieval Runtime Helpers (0 B when off!)
; ============================================================================

; q38_df2_far_init() -> rax = 0 OK/disabled, -1 fail-closed VRAM/DMA error
q38_df2_far_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 32

    mov     qword [rel g_df2_far_va], 0
    mov     qword [rel g_df2_far_va + 8], 0
    mov     dword [rel g_df2_far_hmem], 0
    mov     dword [rel g_df2_far_hmem + 4], 0
    mov     qword [rel g_df2_far_alloc_bytes], 0
    mov     dword [rel g_df2_ret_nc], 0

    mov     eax, [rel g_df2_ret_cap]
    test    eax, eax
    jz      .dfi_ok
    cmp     dword [rel df2_enabled], 0
    jne     .dfi_chk_cap
    mov     dword [rel g_df2_ret_cap], 0
    lea     rdi, [rel m_df2r_nodf2]
    call    sys_write_str
    jmp     .dfi_ok

.dfi_chk_cap:
    cmp     eax, 16384
    je      .dfi_layout
    cmp     eax, 32768
    je      .dfi_layout
    lea     rdi, [rel m_df2r_badcap]
    call    sys_write_str
    jmp     .dfi_err

.dfi_layout:
    ; Compute 4 KiB-aligned offsets inside contiguous per-GPU VRAM slab
    mov     r12d, eax                           ; C (16384 or 32768)
    mov     r13d, eax
    shr     r13d, 4                             ; NC = C / 16 (1024 or 2048)
    mov     [rel g_df2_ret_nc], r13d

    xor     rcx, rcx                            ; far_k_q @ +0
    mov     rax, r12
    imul    rax, 2560                           ; 5 * C * 512 B (40 / 80 MiB)
    add     rcx, rax
    mov     [rel g_df2_far_off_vq], rcx
    add     rcx, rax
    mov     [rel g_df2_far_off_ks], rcx
    mov     rax, r12
    imul    rax, 40                             ; 5 * C * 8 B (0.625 / 1.25 MiB)
    add     rcx, rax
    mov     [rel g_df2_far_off_vs], rcx
    add     rcx, rax
    mov     [rel g_df2_far_off_ksum], rcx
    mov     rax, r13
    imul    rax, 5120                           ; 5 * NC * 1024 B (5 / 10 MiB)
    add     rcx, rax
    mov     [rel g_df2_far_off_pos], rcx
    mov     rax, r12
    shl     rax, 2                              ; C * 4 B (64 / 128 KiB)
    mov     rdx, r13
    shl     rdx, 2                              ; NC * 4 B (4 / 8 KiB)
    lea     r8, [rax + rdx]
    mov     [rel g_df2_far_pos_bytes], r8       ; contiguous pos + cpos reset size
    add     rcx, rax
    mov     [rel g_df2_far_off_cpos], rcx
    add     rcx, rdx
    mov     [rel g_df2_far_off_wsk], rcx
    add     rcx, 0x80000                        ; [4, 512, 128] fp16 = 512 KiB
    mov     [rel g_df2_far_off_wsv], rcx
    add     rcx, 0x80000                        ; [4, 512, 128] fp16 = 512 KiB
    mov     [rel g_df2_far_off_wsc], rcx
    add     rcx, 0x8000                         ; [4, 2048] f32 = 32 KiB
    mov     [rel g_df2_far_off_wst], rcx
    add     rcx, 0x1000                         ; [4, 32] i32 (4 KiB aligned)
    mov     [rel g_df2_far_off_wsn], rcx
    add     rcx, 0x1000                         ; [4] u32 (4 KiB aligned)
    mov     [rel g_df2_far_off_dcos], rcx
    add     rcx, 0x20000                        ; [512, 64] f32 = 128 KiB
    mov     [rel g_df2_far_off_dsin], rcx
    add     rcx, 0x20000                        ; [512, 64] f32 = 128 KiB
    mov     [rel g_df2_far_off_bcs], rcx
    add     rcx, 0x1000                         ; [2, 64] f32 (4 KiB aligned)
    mov     r14, rcx                            ; exact raw bytes

    ; 2 MiB-rounded allocation size matching gpu_alloc huge-page alignment
    lea     rax, [r14 + 0x1fffff]
    and     rax, ~0x1fffff
    mov     [rel g_df2_far_alloc_bytes], rax

    ; Precompute static delta RoPE tables [512, 64] cos (+0) & sin (+0x20000)
    ; in g_zero_stage using x87 80-bit fsincos from FP64 g_df2_inv_freq (0 B extra host RAM!)
    mov     rbx, [rel g_zero_stage]
    xor     ebp, ebp                            ; idx = 0..511
.dfi_rlp:
    cmp     ebp, 512
    jge     .dfi_rdone
    cvtsi2sd xmm1, ebp
    movsd   [rsp + 8], xmm1
    xor     ecx, ecx                            ; j = 0..63
    lea     rdx, [rel g_df2_inv_freq]
.dfi_jlp:
    movsd   xmm0, [rsp + 8]
    mulsd   xmm0, [rdx + rcx*8]
    movsd   [rsp + 0], xmm0
    fld     qword [rsp + 0]
    fsincos
    mov     eax, ebp
    shl     eax, 6
    add     eax, ecx
    fstp    dword [rbx + rax*4]                 ; cos(idx * inv_freq[j])
    fstp    dword [rbx + rax*4 + 0x20000]       ; sin(idx * inv_freq[j])
    inc     ecx
    cmp     ecx, 64
    jl      .dfi_jlp
    inc     ebp
    jmp     .dfi_rlp
.dfi_rdone:
    sfence

    ; Fail-closed VRAM allocation + static delta-RoPE upload on BOTH GPUs
    xor     ebx, ebx                            ; rank = 0, 1
.dfi_alloc_rk:
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .dfi_oom
    mov     edi, ebx
    call    gpu_set_active
    mov     rdi, r14
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .dfi_oom
    lea     rcx, [rel g_df2_far_va]
    mov     [rcx + rbx*8], rax
    lea     rcx, [rel g_df2_far_hmem]
    mov     [rcx + rbx*4], edx

    ; Upload contiguous 256 KiB delta cos + sin table
    mov     rdi, rax
    add     rdi, [rel g_df2_far_off_dcos]
    mov     rsi, [rel g_zero_stage]
    mov     edx, 0x40000
    call    gpu_dma_copy
    test    rax, rax
    js      .dfi_oom
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .dfi_oom

    inc     ebx
    cmp     ebx, 2
    jl      .dfi_alloc_rk

    ; Scrub 256 KiB staging region back to zero
    cld
    mov     rdi, [rel g_zero_stage]
    xor     eax, eax
    mov     ecx, (0x40000 / 8)
    rep     stosq
    sfence

    lea     rdi, [rel m_df2r_ok1]
    call    sys_write_str
    mov     edi, r12d
    call    sys_print_u64
    lea     rdi, [rel m_df2r_ok2]
    call    sys_write_str
    mov     edi, r13d
    call    sys_print_u64
    lea     rdi, [rel m_df2r_ok3]
    call    sys_write_str
    mov     rdi, [rel g_df2_far_alloc_bytes]
    shr     rdi, 20
    call    sys_print_u64
    lea     rdi, [rel m_df2r_ok4]
    call    sys_write_str
.dfi_ok:
    xor     eax, eax
    jmp     .dfi_ret

.dfi_oom:
    ; Roll back any partial per-rank allocation and scrub staging
    xor     ebx, ebx
.dfi_free_rk:
    lea     rcx, [rel g_df2_far_va]
    mov     rax, [rcx + rbx*8]
    test    rax, rax
    jz      .dfi_free_nxt
    mov     edi, ebx
    call    gpu_set_active
    lea     rcx, [rel g_df2_far_va]
    mov     rdi, [rcx + rbx*8]
    mov     qword [rcx + rbx*8], 0
    mov     rsi, [rel g_df2_far_alloc_bytes]
    lea     rcx, [rel g_df2_far_hmem]
    mov     edx, [rcx + rbx*4]
    mov     dword [rcx + rbx*4], 0
    call    gpu_free
.dfi_free_nxt:
    inc     ebx
    cmp     ebx, 2
    jl      .dfi_free_rk
    cld
    mov     rdi, [rel g_zero_stage]
    xor     eax, eax
    mov     ecx, (0x40000 / 8)
    rep     stosq
    sfence
    lea     rdi, [rel m_df2r_oom1]
    call    sys_write_str
    mov     rdi, [rel g_df2_far_alloc_bytes]
    shr     rdi, 20
    call    sys_print_u64
    lea     rdi, [rel m_df2r_oom2]
    call    sys_write_str
.dfi_err:
    mov     rax, -1
.dfi_ret:
    add     rsp, 32
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; q38_df2_far_reset() - Set far_pos[C] & far_cpos[NC] = -1 and ws_far_nfar[4] = 0
;   on BOTH GPUs. Preserves zeroed invariant of g_zero_stage! No-op when off.
q38_df2_far_reset:
    ; Always invalidate D-LSA chunk-key watermark on warm URC prefix cache restores
    ; (serve_scale_runtime.inc invokes q38_df2_far_reset unconditionally on restore).
    mov     dword [rel g_dlsa_valid_chunks], 0
    mov     dword [rel g_dlsa_last_end_pos], 0
    cmp     dword [rel g_df2_ret_cap], 0
    je      .dfr_noop
    cmp     qword [rel g_df2_far_va], 0
    je      .dfr_noop
    push    rbx
    push    r12
    push    r13

    mov     r12, [rel g_df2_far_pos_bytes]      ; 68 KiB (16k) or 136 KiB (32k)
    cld
    mov     rdi, [rel g_zero_stage]
    mov     rax, -1
    mov     rcx, r12
    shr     rcx, 3
    rep     stosq
    ; 16 B zero tail right after pos+cpos for ws_far_nfar[4]
    xor     eax, eax
    mov     [rdi], rax
    mov     [rdi + 8], rax
    sfence

    xor     ebx, ebx
.dfr_rk:
    mov     edi, ebx
    call    gpu_set_active
    lea     rcx, [rel g_df2_far_va]
    mov     r13, [rcx + rbx*8]
    mov     rdi, r13
    add     rdi, [rel g_df2_far_off_pos]
    mov     rsi, [rel g_zero_stage]
    mov     rdx, r12
    call    gpu_dma_copy
    mov     rdi, r13
    add     rdi, [rel g_df2_far_off_wsn]
    mov     rsi, [rel g_zero_stage]
    add     rsi, r12
    mov     edx, 16
    call    gpu_dma_copy
    inc     ebx
    cmp     ebx, 2
    jl      .dfr_rk

    ; Scrub staging back to 0 so q38_engine_reset's zeroed-stage invariant holds
    cld
    mov     rdi, [rel g_zero_stage]
    xor     eax, eax
    mov     rcx, r12
    shr     rcx, 3
    rep     stosq
    sfence

    pop     r13
    pop     r12
    pop     rbx
.dfr_noop:
    ret

; df2_far_fill_base_rope_ctrl() -> eax = 1 if filled (ctx_len > 2048 & far_va != 0), 0 if skipped
;   Computes 64-pair cos/sin((q_rope_pos - 2048) * g_df2_inv_freq) into BOTH GPUs'
;   G_CTRL_VA + CTRL_DF2_FAR_ROPE_OFF (512 B) so df2_sync_state_and_far_rope can piggyback
;   it into the same concurrent Async CE DMA submission!
df2_far_fill_base_rope_ctrl:
    cmp     qword [rel g_df2_far_va], 0
    je      .ffbr_skip
    mov     eax, [rel g_df2_ctx_len]
    cmp     eax, 2048
    jbe     .ffbr_skip

    push    rbx
    push    r12
    push    r13
    sub     rsp, 32                             ; 16B aligned

    cmp     dword [rel g_vis_active], 0
    je      .ffbr_pos_ok
    add     eax, [rel g_vis_rope_delta]
    jns     .ffbr_pos_ok
    xor     eax, eax
.ffbr_pos_ok:
    sub     eax, 2048                           ; signed base_pos = q_rope_pos - 2048
    cvtsi2sd xmm1, eax
    movsd   [rsp + 8], xmm1

    mov     r12, [rel g_dev + G_CTRL_VA]
    add     r12, CTRL_DF2_FAR_ROPE_OFF
    xor     r13d, r13d
    cmp     dword [rel g_tp1_mode], 0
    jne     .ffbr_r13_ok
    mov     r13, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     r13, CTRL_DF2_FAR_ROPE_OFF
.ffbr_r13_ok:
    lea     rdx, [rel g_df2_inv_freq]
    xor     ecx, ecx
.ffbr_lp:
    movsd   xmm0, [rsp + 8]
    mulsd   xmm0, [rdx + rcx*8]
    movsd   [rsp + 0], xmm0
    fld     qword [rsp + 0]
    fsincos
    fstp    dword [rsp + 16]
    fstp    dword [rsp + 20]
    mov     r8d, [rsp + 16]
    mov     r9d, [rsp + 20]
    mov     [r12 + rcx*4],       r8d
    mov     [r12 + rcx*4 + 256], r9d
    test    r13, r13
    jz      .ffbr_no_r13
    mov     [r13 + rcx*4],       r8d
    mov     [r13 + rcx*4 + 256], r9d
.ffbr_no_r13:
    inc     ecx
    cmp     ecx, 64
    jl      .ffbr_lp

    add     rsp, 32
    pop     r13
    pop     r12
    pop     rbx
    mov     eax, 1
    ret
.ffbr_skip:
    xor     eax, eax
    ret

; q38_df2_far_sync_base_rope() -> rax = 0 OK / -1 DMA err
;   Standalone wrapper: fills CTRL_DF2_FAR_ROPE_OFF and DMAs 512 B concurrently to both GPUs.
q38_df2_far_sync_base_rope:
    call    df2_far_fill_base_rope_ctrl
    test    eax, eax
    jz      .fsb_ok
    xor     edi, edi                            ; state_nbytes = 0 (far_rope only)
    mov     esi, 1
    jmp     df2_sync_state_and_far_rope
.fsb_ok:
    xor     eax, eax
    ret

; emit_df2_far_phase2a() - Called from emit_df2_phase2a (r12=dev, r13=rank)
emit_df2_far_phase2a:
    push    rbx
    lea     r9, [rel g_df2_far_va]
    mov     rbx, [r9 + r13*8]                   ; base far_va for this rank
    test    rbx, rbx
    jz      .efp_ret

    ; 1. k_df2_far_store_int8_sm70: archive pre-RoPE k_norm + raw V
    EMIT_Q  k_df2_far_store_int8_sm70, 20, 8, 32, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_CTX_5LKV_OFF]
    mov     [rdx + 0x160], r8                   ; fused_kv_va
    lea     r9, [rel df2_gpu_knorm_5l]
    mov     r8, [r9 + r13*8]
    mov     [rdx + 0x168], r8                   ; knorm_5l_va
    mov     [rdx + 0x170], rbx                  ; far_k_q_va (+0)
    mov     r8, rbx
    add     r8, [rel g_df2_far_off_vq]
    mov     [rdx + 0x178], r8                   ; far_v_q_va
    mov     r8, rbx
    add     r8, [rel g_df2_far_off_ks]
    mov     [rdx + 0x180], r8                   ; far_k_s_va
    mov     r8, rbx
    add     r8, [rel g_df2_far_off_vs]
    mov     [rdx + 0x188], r8                   ; far_v_s_va
    mov     r8, rbx
    add     r8, [rel g_df2_far_off_pos]
    mov     [rdx + 0x190], r8                   ; far_pos_va
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x198], r8                   ; state_va ([+48]=n_ctx, [+52]=pos0)
    mov     eax, [rel g_df2_ret_cap]
    mov     [rdx + 0x1a0], eax                  ; cap
    mov     dword [rdx + 0x1a4], 0              ; n_ctx_imm
    mov     dword [rdx + 0x1a8], 0              ; pos0_imm

    ; 2. k_df2_far_update_ksum_sm70: recompute <= 2 touched 16-tok chunk means
    EMIT_Q  k_df2_far_update_ksum_sm70, 20, 2, 32, 48, 0x400
    mov     [rdx + 0x160], rbx                  ; far_k_q_va
    mov     r8, rbx
    add     r8, [rel g_df2_far_off_ks]
    mov     [rdx + 0x168], r8                   ; far_k_s_va
    mov     r8, rbx
    add     r8, [rel g_df2_far_off_ksum]
    mov     [rdx + 0x170], r8                   ; far_ksum_va
    mov     r8, rbx
    add     r8, [rel g_df2_far_off_pos]
    mov     [rdx + 0x178], r8                   ; far_pos_va
    mov     r8, rbx
    add     r8, [rel g_df2_far_off_cpos]
    mov     [rdx + 0x180], r8                   ; far_cpos_va
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x188], r8                   ; state_va
    mov     eax, [rel g_df2_ret_cap]
    mov     [rdx + 0x190], eax                  ; cap
    mov     dword [rdx + 0x194], 0
    mov     dword [rdx + 0x198], 0
.efp_ret:
    pop     rbx
    ret

; emit_df2_far_layer_retrieve() - Called inside build_df2_graphs layer loop
;   (r12=dev, r13=rank, r14d=layer 0..4, r15=df2_gpu_layers ptr; preserves rbx!)
emit_df2_far_layer_retrieve:
    push    rbx
    lea     r9, [rel g_df2_far_va]
    mov     rbx, [r9 + r13*8]
    test    rbx, rbx
    jz      .efl_ret

    ; 1. k_df2_far_score_chunks_sm70: grid=(4, 32, 1), block=256, smem=0x800
    EMIT_Q  k_df2_far_score_chunks_sm70, 4, 32, 256, 48, 0x800
    mov     r8, rbx
    add     r8, [rel g_df2_far_off_wsc]
    mov     [rdx + 0x160], r8                   ; out_scores_va [4, nc]
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + DF2_QKV_F32_OFF]
    mov     [rdx + 0x168], r8                   ; qkv_f32_va (anchor row 0 raw Q)
    mov     r8, [r15 + DF2_G_QNORM*8]
    mov     [rdx + 0x170], r8                   ; q_norm_va [128]
    mov     eax, [rel g_df2_ret_nc]
    imul    rax, r14
    shl     rax, 10                             ; l * nc * 1024 B
    mov     r8, rbx
    add     r8, [rel g_df2_far_off_ksum]
    add     r8, rax
    mov     [rdx + 0x178], r8                   ; far_ksum_l_va
    mov     r8, rbx
    add     r8, [rel g_df2_far_off_cpos]
    mov     [rdx + 0x180], r8                   ; far_cpos_va
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x188], r8                   ; state_va ([+44]=p0)
    mov     eax, [rel g_df2_ret_nc]
    mov     [rdx + 0x190], eax                  ; nc
    mov     dword [rdx + 0x194], 0              ; p0_imm
    mov     dword [rdx + 0x198], 32             ; grid_y

    ; 2. k_df2_far_topk_chunks_sm70: grid=(4, 1, 1), block=256, smem=0x400
    EMIT_Q  k_df2_far_topk_chunks_sm70, 4, 1, 256, 48, 0x400
    mov     r8, rbx
    add     r8, [rel g_df2_far_off_wst]
    mov     [rdx + 0x160], r8                   ; out_topidx_va [4, 32]
    mov     r8, rbx
    add     r8, [rel g_df2_far_off_wsn]
    mov     [rdx + 0x168], r8                   ; out_nfar_va [4]
    mov     r8, rbx
    add     r8, [rel g_df2_far_off_wsc]
    mov     [rdx + 0x170], r8                   ; scores_va
    mov     r8, rbx
    add     r8, [rel g_df2_far_off_cpos]
    mov     [rdx + 0x178], r8                   ; far_cpos_va
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_STATE_OFF]
    mov     [rdx + 0x180], r8                   ; state_va ([+44]=p0)
    mov     eax, [rel g_df2_ret_nc]
    mov     [rdx + 0x188], eax                  ; nc
    mov     dword [rdx + 0x18c], 32             ; k_ret = 32
    mov     dword [rdx + 0x190], 0              ; p0_imm

    ; 3. k_df2_far_gather_rope_sm70: grid=(4, 32, 1), block=256, smem=0x400
    EMIT_Q  k_df2_far_gather_rope_sm70, 4, 32, 256, 48, 0x400
    mov     r8, rbx
    add     r8, [rel g_df2_far_off_wsk]
    mov     [rdx + 0x160], r8                   ; ws_far_k16_va
    mov     r8, rbx
    add     r8, [rel g_df2_far_off_wsv]
    mov     [rdx + 0x168], r8                   ; ws_far_v16_va
    mov     eax, [rel g_df2_ret_cap]
    imul    rax, r14
    mov     rcx, rax
    shl     rax, 9                              ; l * C * 512 B (int8 KV stride)
    shl     rcx, 3                              ; l * C * 8 B   (fp16 scale stride)
    lea     r8, [rbx + rax]
    mov     [rdx + 0x170], r8                   ; far_k_q_l_va
    mov     r8, rbx
    add     r8, [rel g_df2_far_off_vq]
    add     r8, rax
    mov     [rdx + 0x178], r8                   ; far_v_q_l_va
    mov     r8, rbx
    add     r8, [rel g_df2_far_off_ks]
    add     r8, rcx
    mov     [rdx + 0x180], r8                   ; far_k_s_l_va
    mov     r8, rbx
    add     r8, [rel g_df2_far_off_vs]
    add     r8, rcx
    mov     [rdx + 0x188], r8                   ; far_v_s_l_va
    mov     r8, rbx
    add     r8, [rel g_df2_far_off_pos]
    mov     [rdx + 0x190], r8                   ; far_pos_va
    mov     r8, rbx
    add     r8, [rel g_df2_far_off_cpos]
    mov     [rdx + 0x198], r8                   ; far_cpos_va
    mov     r8, rbx
    add     r8, [rel g_df2_far_off_wst]
    mov     [rdx + 0x1a0], r8                   ; topidx_va
    mov     r8, rbx
    add     r8, [rel g_df2_far_off_wsn]
    mov     [rdx + 0x1a8], r8                   ; nfar_va
    mov     r8, rbx
    add     r8, [rel g_df2_far_off_bcs]
    mov     [rdx + 0x1b0], r8                   ; rope_base_cs_va
    mov     r8, rbx
    add     r8, [rel g_df2_far_off_dcos]
    mov     [rdx + 0x1b8], r8                   ; rope_delta_cos_va
    mov     r8, rbx
    add     r8, [rel g_df2_far_off_dsin]
    mov     [rdx + 0x1c0], r8                   ; rope_delta_sin_va
.efl_ret:
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; df2_maybe_apply_ev_tau(edi = u32 pos, esi = u32 max_b) -> eax = effective_b
;   Context-aware lossless EV-tau dynamic draft length hook (mode == 2 only).
;   Phase 1 (T > 0): 0 B extra DMA (reuses host-mapped CTRL_DF2_T16_VAL_OFF + g_df2_draft_probs).
;   Phase 2 (T = 0, pos >= 2048): 0 B extra DMA (reads host-mapped CTRL_DF2_T16_VAL_OFF, u_top1).
;   Active strictly on Q8_0_64 IDP4A KV (disabled on --kv-fp16q, --kv-fp4-nope,
;   --kv-fp16, looped verify, M8-SAM mode==1, plain mode==0, and --no-ev-tau).
; ----------------------------------------------------------------------------
df2_maybe_apply_ev_tau:
    push    rbx
    push    rbp
    sub     rsp, 8                              ; 16B aligned before every call
    mov     ebx, edi                            ; pos
    mov     ebp, esi                            ; max_b

    xor     esi, esi
    cmp     dword [rel g_kv_q8], 0
    je      .ev_chk
    cmp     dword [rel g_kv_fp16q], 0
    jne     .ev_chk
    cmp     dword [rel g_kv_fp4_nope], 0
    jne     .ev_chk
    cmp     dword [rel g_kv_k8v4], 0
    jne     .ev_chk
    cmp     dword [rel g_loop_active], 0
    jne     .ev_chk
    mov     esi, 1
.ev_chk:
    mov     edi, [rel g_ev_tau_enabled]
    mov     edx, [rel g_df2_last_mode]
    mov     ecx, [rel g_sampling_active]
    mov     r8d, ebx
    mov     r9d, ebp
    call    ev_tau_gate_check
    test    eax, eax
    jz      .ev_keep

    cmp     dword [rel g_sampling_active], 0
    jne     .ev_t_pos

    ; Phase 2 (T = 0 greedy, pos >= 2048): 0 B extra DMA — GPU 0 k_df2_top16_merge_sm70
    ; already wrote merged Top-16 logits directly to CPU-cached CTRL_DF2_T16_VAL_OFF!
    lfence
    xor     esi, esi                            ; NULL -> unscaled u_top1 (scale = 1.0)
    jmp     .ev_decide

.ev_t_pos:
    ; Phase 1 (T > 0, 0 B extra DMA): fall back to u_top1 when presence_penalty != 0
    ; so tentative presence-bitset marking never couples B* to sampled draws x_j.
    xor     esi, esi
    mov     eax, [rel g_sampler_cfg + SCFG_PRESENCE_PENALTY]
    and     eax, 0x7FFFFFFF
    jnz     .ev_decide
    lea     rsi, [rel g_df2_draft_probs]

.ev_decide:
    mov     rdi, [rel g_dev + G_CTRL_VA]
    add     rdi, CTRL_DF2_T16_VAL_OFF
    mov     edx, ebp                            ; max_b
    mov     ecx, ebx                            ; pos
    mov     r8d, [rel g_sampling_active]
    test    r8d, r8d
    setnz   r8b
    movzx   r8d, r8b
    cmp     dword [rel g_df2_ret_cap], 0
    je      .ev_no_farkv
    cmp     ebx, EV_TAU_FAR_KV_MIN_POS
    jbe     .ev_no_farkv
    or      r8d, EV_TAU_FLAG_FAR_KV
.ev_no_farkv:
    mov     r9d, [rel g_last_spec_patched_B]
    call    ev_tau_decide_from_logits
    mov     [rel g_df2_last_verify_b], eax
    lea     ecx, [eax - 1]
    mov     [rel g_df2_last_k], ecx
    mov     ebx, eax
    mov     edi, eax
    call    ev_tau_record_b
    mov     eax, ebx
    jmp     .ev_ret

.ev_keep:
    mov     eax, ebp
.ev_ret:
    add     rsp, 8
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Multilingual 1-Bit lm_head Shortlist Index (--frspec 1bit / 1bit-1k)
;   Zero overhead (+0 B VRAM, +0 QMDs) when OFF.
;   On-GPU startup build directly from QT_I8G64_RD32 q38_gpu_lmhead.
; ============================================================================
section .bss
alignb 8
g_lmh_1bit_va:          resq 2                  ; persistent W_bin + rn_f16 slab/GPU (0 when off)
g_lmh_1bit_alloc_bytes: resq 1
g_lmh_1bit_hmem:        resd 2
g_lmh_1bit_active:      resd 1                  ; 1 only when index built cleanly on both GPUs

section .rodata
m_l1b_nodf2:    db "[INFO] --frspec 1bit: DFlash2 disabled; skipping 1-bit lm_head index (+0 B VRAM)", 10, 0
m_l1b_badqt:    db "[WARN] --frspec 1bit requires QT_I8G64_RD32 lm_head; falling back to --frspec off", 10, 0
m_l1b_oom:      db "[ERR] --frspec 1bit: gpu_alloc failed for 76.0 MiB/GPU (78 MiB aligned) index", 10, 0
m_l1b_gpuerr:   db "[ERR] --frspec 1bit: GPU index build failed", 10, 0
m_l1b_ok1:      db "[INFO] FR-Spec 1-bit lm_head: kg=", 0
m_l1b_ok2:      db "/GPU (", 0
m_l1b_ok3:      db " total), +76.0 MiB/GPU (78 MiB alloc), built in ", 0
m_l1b_dot:      db ".", 0
m_l1b_ok4:      db " ms", 10, 0

section .text
; q38_df2_lmh_1bit_init() -> rax = 0 OK/disabled/fallback, -1 fail-closed OOM/GPU error
q38_df2_lmh_1bit_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40

    mov     dword [rel g_lmh_1bit_active], 0
    mov     qword [rel g_lmh_1bit_va], 0
    mov     qword [rel g_lmh_1bit_va + 8], 0
    mov     dword [rel g_lmh_1bit_hmem], 0
    mov     dword [rel g_lmh_1bit_hmem + 4], 0
    mov     qword [rel g_lmh_1bit_alloc_bytes], 0

    mov     eax, [rel g_lmh_1bit_kg]
    test    eax, eax
    jz      .l1bi_ok
    mov     [rsp + 8], eax

    cmp     dword [rel df2_enabled], 0
    jne     .l1bi_chk_qt
    mov     dword [rel g_lmh_1bit_kg], 0
    lea     rdi, [rel m_l1b_nodf2]
    call    sys_write_str
    jmp     .l1bi_ok

.l1bi_chk_qt:
    cmp     dword [rel q38_gpu_lmhead + GSLOT_QTYPE], QT_I8G64_RD32
    je      .l1bi_alloc
    mov     dword [rel g_lmh_1bit_kg], 0
    lea     rdi, [rel m_l1b_badqt]
    call    sys_write_str
    jmp     .l1bi_ok

.l1bi_alloc:
    mov     qword [rel g_lmh_1bit_alloc_bytes], LMH1B_ALLOC_BYTES
    call    sys_clock_ns
    mov     [rsp + 0], rax

    xor     r13d, r13d
.l1bi_alloc_rk:
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .l1bi_oom
    mov     edi, r13d
    cmp     dword [rel g_tp1_mode], 0
    je      .l1bi_al_sa
    xor     edi, edi
.l1bi_al_sa:
    call    gpu_set_active
    mov     rdi, LMH1B_RAW_BYTES
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .l1bi_oom
    lea     rcx, [rel g_lmh_1bit_va]
    mov     [rcx + r13*8], rax
    lea     rcx, [rel g_lmh_1bit_hmem]
    mov     [rcx + r13*4], edx
    inc     r13d
    cmp     r13d, 2
    jl      .l1bi_alloc_rk

    ; Submit 2-QMD DEP0-chained build (build_mu -> build_index):
    ;   TP=2: concurrent on GPU 0 and GPU 1; TP=1: sequential half 0 -> half 1 on GPU 0!
    xor     r13d, r13d
.l1bi_sub_rk:
    mov     edi, r13d
    cmp     dword [rel g_tp1_mode], 0
    je      .l1bi_sub_sa
    xor     edi, edi
.l1bi_sub_sa:
    call    gpu_set_active
    mov     rax, r13
    cmp     dword [rel g_tp1_mode], 0
    je      .l1bi_sub_dev
    xor     eax, eax                            ; TP=1 uses g_dev[0] (QMD/WF16/CTRL/PROG/SEM_SEQ)
.l1bi_sub_dev:
    imul    rax, G_STRIDE
    lea     r12, [rel g_dev]
    add     r12, rax
    mov     rbx, [r12 + G_QMD_VA]               ; QMD slot 0: build_mu

    ; --- Slot 0: k_lmh_1bit_build_mu_sm70 ---
    lea     rsi, [rel k_lmh_1bit_build_mu_sm70]
    lea     rax, [rel sass_kernels_start]
    sub     rsi, rax
    add     rsi, [r12 + G_PROG_VA]
    mov     rdi, rbx
    mov     rdx, 4096
    lea     rcx, [rbx + QSLOT_CBUF_OFF]
    mov     r8d, 48
    mov     r9d, 0x2000
    call    gpu_fill_qmd_base

    mov     eax, [rbx + 17*4]
    and     eax, ~(0x7f << 18)
    or      eax, (0x11 << 18)
    mov     [rbx + 17*4], eax
    mov     eax, [rbx + 20*4]
    and     eax, ~(0x7f << 17)
    or      eax, (0x11 << 17)
    mov     [rbx + 20*4], eax
    mov     dword [rbx + 12*4], LMH1B_N_SB      ; gx = 20
    mov     dword [rbx + 13*4], 1
    mov     dword [rbx + 14*4], 1
    mov     dword [rbx + 18*4], ((256 << 16) | QMD_VERSION_V02_02)

    lea     rdx, [rbx + QSLOT_CBUF_OFF]
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_MU_OFF
    mov     [rdx + 0x160], r8                   ; mu_out_va
    mov     rcx, r13
    shl     rcx, 4
    lea     r9, [rel q38_gpu_lmhead]
    mov     r8, [r9 + rcx + GSLOT_VA]
    mov     [rdx + 0x168], r8                   ; w_i8g64_va
    mov     dword [rdx + 0x170], LMH1B_M_TILES  ; 3880
    mov     dword [rdx + 0x174], LMH1B_N_SB     ; 20
    mov     eax, [rel g_vfp6_i8g64_v2]
    mov     [rdx + DIA_I8G64_V2_C0], eax

    ; DEP0 link slot 0 -> slot 1
    lea     r14, [rbx + QSLOT_STRIDE]           ; QMD slot 1: build_index
    mov     rax, r14
    shr     rax, 8
    mov     [rbx + QMD_DEP0_PTR_OFF], eax
    or      dword [rbx + QMD_DEP0_CTRL_OFF], QMD_DW4_DEP_LINK

    ; --- Slot 1: k_lmh_1bit_build_index_sm70 ---
    lea     rsi, [rel k_lmh_1bit_build_index_sm70]
    lea     rax, [rel sass_kernels_start]
    sub     rsi, rax
    add     rsi, [r12 + G_PROG_VA]
    mov     rdi, r14
    mov     rdx, 4096
    lea     rcx, [r14 + QSLOT_CBUF_OFF]
    mov     r8d, 64
    xor     r9d, r9d
    call    gpu_fill_qmd_base

    mov     eax, [r14 + 17*4]
    and     eax, ~(0x7f << 18)
    or      eax, (0x11 << 18)
    mov     [r14 + 17*4], eax
    mov     eax, [r14 + 20*4]
    and     eax, ~(0x7f << 17)
    or      eax, (0x11 << 17)
    mov     [r14 + 20*4], eax
    mov     dword [r14 + 11*4], QMD_DW11_SYSMEMBAR
    mov     dword [r14 + 12*4], LMH1B_M_TILES   ; gx = 3880
    mov     dword [r14 + 13*4], 1
    mov     dword [r14 + 14*4], 1
    mov     dword [r14 + 18*4], ((256 << 16) | QMD_VERSION_V02_02)

    lea     rdx, [r14 + QSLOT_CBUF_OFF]
    lea     r9, [rel g_lmh_1bit_va]
    mov     r8, [r9 + r13*8]
    mov     [rdx + 0x160], r8                   ; w_bin_va
    add     r8, LMH1B_RN_OFF
    mov     [rdx + 0x168], r8                   ; rn_f16_va
    mov     rcx, r13
    shl     rcx, 4
    lea     r9, [rel q38_gpu_lmhead]
    mov     r8, [r9 + rcx + GSLOT_VA]
    mov     [rdx + 0x170], r8                   ; w_i8g64_va
    mov     r8, [r12 + G_WF16_VA]
    add     r8, LMH1B_MU_OFF
    mov     [rdx + 0x178], r8                   ; mu_local_va
    mov     dword [rdx + 0x180], LMH1B_M_TILES  ; 3880
    mov     dword [rdx + 0x184], LMH1B_N_SB     ; 20
    mov     eax, [rel g_vfp6_i8g64_v2]
    mov     [rdx + DIA_I8G64_V2_C0], eax

    ; Arm 1W release semaphore on slot 1
    inc     qword [r12 + G_SEM_SEQ]
    mov     rax, [r12 + G_SEM_SEQ]
    mov     rcx, [r12 + G_CTRL_VA]
    add     rcx, CTRL_SEM_OFF
    or      dword [r14 + 4*4], QMD_DW4_REL0_EN
    mov     [r14 + QMD_REL0_ADDR_LO_OFF], ecx
    shr     rcx, 32
    and     ecx, 0xff
    or      ecx, QMD_REL0_STRUCT_1W
    mov     [r14 + QMD_REL0_ADDR_HI_OFF], ecx
    mov     [r14 + QMD_REL0_PAYLOAD_OFF], eax

    ; Temporary 8-dword PB at G_CTRL_VA + 0 (before graph build)
    mov     r8, [r12 + G_CTRL_VA]
    mov     dword [r8 + 0*4], NVM_HDR(1, NVC3C0_INV_SHADER_CACHES_NO_WFI, 1)
    mov     dword [r8 + 1*4], NVC3C0_INV_ALL_CACHES_VAL
    mov     dword [r8 + 2*4], NVM_HDR(1, NVC3C0_INVALIDATE_SKED_CACHES, 1)
    mov     dword [r8 + 3*4], 0
    mov     dword [r8 + 4*4], NVM_HDR(1, NVC3C0_SEND_PCAS_A, 1)
    mov     rax, rbx
    shr     rax, 8
    mov     [r8 + 5*4], eax
    mov     dword [r8 + 6*4], NVM_HDR(1, NVC3C0_SEND_SIGNALING_PCAS_B, 1)
    mov     dword [r8 + 7*4], NVC3C0_PCAS_INVALIDATE_SCHEDULE

    mfence
    mov     eax, [r14 + QMD_REL0_PAYLOAD_OFF]
    lfence
    sfence

    mov     rdi, r8
    mov     esi, 8
    call    gpu_submit_compute
    cmp     dword [rel g_tp1_mode], 0
    je      .l1bi_sub_nxt
    ; TP=1: wait for half r13d on GPU 0 before reusing g_dev[0] QMD/WF16 scratch for half 1!
    mov     rdi, [r12 + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, [r12 + G_SEM_SEQ]
    call    gpu_wait_u64
    test    rax, rax
    js      .l1bi_gpu_fail
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .l1bi_gpu_fail
.l1bi_sub_nxt:
    inc     r13d
    cmp     r13d, 2
    jl      .l1bi_sub_rk

    ; Wait for both GPUs to finish building W_bin + rn_f16 (TP=1 already waited sequentially!)
    cmp     dword [rel g_tp1_mode], 0
    jne     .l1bi_wt_done
    xor     r13d, r13d
.l1bi_wt_rk:
    mov     edi, r13d
    call    gpu_set_active
    mov     rax, r13
    imul    rax, G_STRIDE
    lea     r12, [rel g_dev]
    add     r12, rax
    mov     rdi, [r12 + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, [r12 + G_SEM_SEQ]
    call    gpu_wait_u64
    test    rax, rax
    js      .l1bi_gpu_fail
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .l1bi_gpu_fail
    inc     r13d
    cmp     r13d, 2
    jl      .l1bi_wt_rk
.l1bi_wt_done:

    call    sys_clock_ns
    sub     rax, [rsp + 0]                      ; elapsed ns
    xor     edx, edx
    mov     rcx, 100000                         ; tenths of a ms
    div     rcx
    xor     edx, edx
    mov     rcx, 10
    div     rcx                                 ; rax = whole ms, rdx = tenths
    mov     r14, rax
    mov     r15, rdx

    mov     dword [rel g_lmh_1bit_active], 1

    lea     rdi, [rel m_l1b_ok1]
    call    sys_write_str
    mov     edi, [rsp + 8]
    call    sys_print_u64
    lea     rdi, [rel m_l1b_ok2]
    call    sys_write_str
    mov     edi, [rsp + 8]
    shl     edi, 1
    call    sys_print_u64
    lea     rdi, [rel m_l1b_ok3]
    call    sys_write_str
    mov     rdi, r14
    call    sys_print_u64
    lea     rdi, [rel m_l1b_dot]
    call    sys_write_str
    mov     rdi, r15
    call    sys_print_u64
    lea     rdi, [rel m_l1b_ok4]
    call    sys_write_str

.l1bi_ok:
    xor     eax, eax
    jmp     .l1bi_ret

.l1bi_oom:
    lea     r15, [rel m_l1b_oom]
    jmp     .l1bi_rollback
.l1bi_gpu_fail:
    lea     r15, [rel m_l1b_gpuerr]
.l1bi_rollback:
    xor     ebx, ebx
.l1bi_free_rk:
    lea     rcx, [rel g_lmh_1bit_va]
    mov     rax, [rcx + rbx*8]
    test    rax, rax
    jz      .l1bi_free_nxt
    mov     edi, ebx
    cmp     dword [rel g_tp1_mode], 0
    je      .l1bi_fr_sa
    xor     edi, edi
.l1bi_fr_sa:
    call    gpu_set_active
    lea     rcx, [rel g_lmh_1bit_va]
    mov     rdi, [rcx + rbx*8]
    mov     qword [rcx + rbx*8], 0
    mov     rsi, LMH1B_ALLOC_BYTES
    lea     rcx, [rel g_lmh_1bit_hmem]
    mov     edx, [rcx + rbx*4]
    mov     dword [rcx + rbx*4], 0
    call    gpu_free
.l1bi_free_nxt:
    inc     ebx
    cmp     ebx, 2
    jl      .l1bi_free_rk
    mov     qword [rel g_lmh_1bit_alloc_bytes], 0
    mov     dword [rel g_lmh_1bit_active], 0
    mov     rdi, r15
    call    sys_write_str
    mov     rax, -1
.l1bi_ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
