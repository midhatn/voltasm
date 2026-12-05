; ============================================================================
; kernels_q9a_ab_hmma_sm70.asm - Q9a: Dequant-Once-to-L2 + Transposed 1.0x-X
;                                Volta SM70 HMMA.884 Fused alpha+beta+gates!
;
; Zero nvcc. Zero ptxas. Zero libcuda.so. 100% pure NASM -> SM70 SASS.
;
; Two tiny zero-VRAM-overhead kernels (reuses existing G_WF16_VA scratch):
;   1. k_dq_q8_0_pair_f16:
;        Dequantizes w_alpha[24, 5120] + w_beta[24, 5120] Q8_0 (261 KB total)
;        into contiguous wf16_va[48, 5120] FP16 (480 KB -> stays 100% hot in
;        6 MB L2 cache!). Grid=(240,1,1), block=128, regs=48, smem=0x400.
;        c0[0x160] u64 wf16_va
;        c0[0x168] u64 w_alpha_va (480 SBs of 256)
;        c0[0x170] u64 w_beta_va  (480 SBs of 256)
;   2. k_alpha_beta_hmma_sm70:
;        X[8, 64] @ W[48, 64]^T via HMMA.884.RC (1.0x HBM2 reads of X_f16,
;        100% L2 hit on 480 KB W_ab_f16 via 3x coalesced 128B LDG.E.128,
;        64 CTAs @ B=512 = 1.0 wave, 0 tail, regs=64, smem=9 KB!).
;        Epilogue computes exact Kahan softplus + exp + sigmoid -> sa, sb!
;        c0[0x160] u64 sa_va      ([B, 64] f32)
;        c0[0x168] u64 sb_va      ([B, 64] f32)
;        c0[0x170] u64 wf16_va    ([48, 5120] f16: 0..23=alpha, 24..47=beta)
;        c0[0x180] u64 x_f16_va   ([B, 5120] f16)
;        c0[0x188] u64 acoef_va   ([24] f32)
;        c0[0x190] u64 dt_va      ([24] f32)
;        c0[0x198] u64 state_va   ([+16] = B)
; ============================================================================

global k_dq_q8_0_pair_f16
global k_alpha_beta_hmma_sm70

%macro AB_HMMA_RC4 5
    S_HMMA_884_F32_RC 0, (%1+0), %2, %3, (%1+0), ((%4) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 1, (%1+2), %2, %3, (%1+2), (CTRL_YLD(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 2, (%1+4), %2, %3, (%1+4), (CTRL_ALU(2) | CTRL_REUSE_AB)
    S_HMMA_884_F32_RC 3, (%1+6), %2, %3, (%1+6), (%5)
%endmacro

%macro AB_LDS_CHUNK 5
    %if %5 == 0
        S_LOP3_I        %2, R55, %1, LOP3_XOR, CTRL_ALU(1)
    %else
        S_LOP3_I        %2, R55, %1, LOP3_XOR, CTRL_WAIT(%5, 1)
    %endif
    S_LOP3_I            %3, R56, %1, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             %2, %2,  4, CTRL_ALU(1)
    S_SHL_I             %3, %3,  4, CTRL_ALU(6)
    S_IADD3_R           %2, R53, %2, RZ, CTRL_ALU(1)
    S_IADD3_R           %3, R54, %3, RZ, CTRL_ALU(6)
    S_LDS_128           %2, %2,  0, CTRL_WR(%4, 1)
    S_LDS_128           %3, %3,  0, CTRL_WR(%4, 2)
%endmacro

%macro AB_EP_OUT 0
    S_LDS               R20, R0, 0x000, CTRL_WR(0, 1)       ; alpha k_lo (w0)
    S_LDS               R21, R0, 0x400, CTRL_WR(0, 1)       ; alpha k_hi (w1)
    S_LDS               R22, R0, 0x800, CTRL_WR(1, 1)       ; beta  k_lo (w2)
    S_LDS               R23, R0, 0xc00, CTRL_WR(1, 2)       ; beta  k_hi (w3)

    S_IMAD_I            R12, R13, 64, R1, CTRL_ALU(6)       ; t*64 + vh
    S_IMAD_WIDE_U32_I   R26, R12, 4, R4,  CTRL_ALU(1)       ; &sa[t, vh]
    S_IMAD_WIDE_U32_I   R28, R12, 4, R6,  CTRL_ALU(1)       ; &sb[t, vh]
    S_IMAD_WIDE_U32_I   R30, R1,  4, R8,  CTRL_ALU(1)       ; &A[vh]
    S_IMAD_WIDE_U32_I   R32, R1,  4, R10, CTRL_ALU(6)       ; &dt[vh]

    S_LDG_E             R18, R30, 0, CTRL_WR(2, 1)          ; A[vh]
    S_LDG_E             R19, R32, 0, CTRL_WR(2, 2)          ; dt[vh]

    S_FADD_R            R34, R20, R21, CTRL_WAIT(1, 1)      ; alpha
    S_FADD_R            R35, R22, R23, CTRL_WAIT(2, 6)      ; beta

    S_FADD_R            R16, R34, R19, CTRL_WAIT(4, 6)      ; x = alpha + dt_bias
    S_FMUL_I            R17, R35, F32_NEG_LOG2E, CTRL_ALU(6)
    S_FMAX_ABS_R        R20, RZ, R16, CTRL_ALU(6)           ; |x|
    S_MUFU              MUFU_EX2, R17, R17, CTRL_WR(1, 1)   ; exp(-beta)
    S_FMUL_I            R20, R20, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R20, R20, CTRL_WR(2, 4)   ; u = exp(-|x|)
    S_FADD_I            R17, R17, F32_ONE, CTRL_WAIT(2, 1)
    S_FADD_I            R21, R20, F32_ONE, CTRL_WAIT(4, 6)  ; 1 + u
    S_MUFU              MUFU_RCP, R17, R17, CTRL_WR(1, 1)   ; beta_sig
    S_FADD_I            R22, R21, F32_NEG_ONE, CTRL_ALU(6)  ; (1+u) - 1
    S_MUFU              MUFU_RCP, R23, R21, CTRL_WR(2, 1)   ; 1/(1+u)
    S_FSUB_R            R22, R20, R22, CTRL_ALU(6)          ; lo = u - ((1+u)-1)
    S_MUFU              MUFU_LG2, R20, R21, CTRL_WR(3, 1)   ; log2(1+u)
    S_FMUL_R            R22, R22, R23, CTRL_WAIT(4, 1)      ; lo / (1+u)
    S_FMAX_R            R16, R16, RZ, CTRL_ALU(6)           ; max(x, 0)
    S_FFMA_I            R20, R20, F32_LN2, R22, CTRL_WAIT(8, 6) ; ln(1+u)
    S_FADD_R            R16, R16, R20, CTRL_ALU(6)          ; softplus(x)
    S_FMUL_R            R16, R16, R18, CTRL_ALU(6)          ; A * softplus(x)
    S_FMUL_I            R16, R16, F32_LOG2E, CTRL_ALU(6)    ; log2(g) <= 0
    S_MUFU              MUFU_EX2, R24, R16, CTRL_WR(2, 4)   ; g = exp(...)

    S_STG_E             R28, 0,   R17, CTRL_RD_WAIT(5, 2, 1) ; sb[t, vh]
    S_STG_E             R26, 0,   R24, CTRL_RD_WAIT(5, 4, 1) ; sa[t, vh]
    S_STG_E             R26, 128, R16, CTRL_RD(5, 2)         ; sa[t, vh+32]
    S_NOP               CTRL_WAIT(32, 1)
%endmacro

; ============================================================================
; 1. k_dq_q8_0_pair_f16 (960 SBs = 480 alpha + 480 beta -> wf16_va[48, 5120])
;    grid=(240,1,1), block=128, regs=48 (max GP reg = R39 <= 45!)
; ============================================================================
align 256
k_dq_q8_0_pair_f16:
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_LANEID,  CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; wf16_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)              ; w_alpha_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)              ; w_beta_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(6)

    S_SHF_R_U32_I       R3, R0, 5, CTRL_WAIT(7, 6)          ; warp_id (0..3)
    S_IMAD_I            R13, R1, 4, R3, CTRL_ALU(6)         ; dst_sb (0..959)
    S_ISETP_U32_I       CMP_LT, P0, R13, 480, CTRL_ALU(1)
    S_IADD3_I           R15, R13, -480, RZ, CTRL_YLD(13)
    S_SEL_R             R6,  R6,  R8,  P0, CTRL_ALU(1)
    S_SEL_R             R7,  R7,  R9,  P0, CTRL_ALU(1)
    S_SEL_R             R15, R13, R15, P0, CTRL_ALU(6)      ; src_sb (0..479)

    S_SHF_R_U32_I       R10, R2, 2, CTRL_ALU(1)             ; sub (0..7)
    S_LOP3_I            R11, R2, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R11, R11, 3, CTRL_ALU(1)            ; j8 (0,8,16,24)
    S_IMAD_I            R12, R15, 8, R10, CTRL_ALU(1)       ; src_blk_idx
    S_IMAD_I            R18, R13, 8, R10, CTRL_ALU(6)       ; dst_blk_idx
    S_IMAD_WIDE_U32_I   R6, R12, 34, R6, CTRL_ALU(6)        ; &src_blk
    S_LDG_E_U16_EF      R14, R6, 0, CTRL_WR(0, 1)           ; d_f16
    S_IMAD_WIDE_U32_I   R16, R11, 1, R6, CTRL_ALU(6)        ; &src_blk + j8
    S_LDG_E_U16_EF      R20, R16, 2, CTRL_WR(1, 1)          ; q0,q1
    S_LDG_E_U16_EF      R21, R16, 4, CTRL_WR(1, 1)          ; q2,q3
    S_LDG_E_U16_EF      R22, R16, 6, CTRL_WR(1, 1)          ; q4,q5
    S_LDG_E_U16_EF      R23, R16, 8, CTRL_WR(1, 2)          ; q6,q7

    S_IMAD_I            R19, R18, 32, R11, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R19, 2, R4, CTRL_ALU(2)         ; dst_ptr (16B aligned!)

    S_F16_TO_F32_H0     R14, R14, CTRL_WAIT(1, 4)

    S_LOP3_I            R24, R20, 0xff, LOP3_AND, CTRL_WAIT(2, 1)
    S_SHF_R_U32_I       R25, R20, 8, CTRL_ALU(1)
    S_LOP3_I            R26, R21, 0xff, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R27, R21, 8, CTRL_ALU(6)
    S_LOP3_I            R24, R24, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R25, R25, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R26, R26, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R27, R27, 0x80, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_I            R24, R24, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R25, R25, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R26, R26, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R27, R27, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_P128, CTRL_ALU(6)
    S_FMUL_R            R24, R24, R14, CTRL_ALU(1)
    S_FMUL_R            R25, R25, R14, CTRL_ALU(1)
    S_FMUL_R            R26, R26, R14, CTRL_ALU(1)
    S_FMUL_R            R27, R27, R14, CTRL_ALU(6)
    DQ_PACK4_F16        R24, R25, R26, R27, R36, R37

    S_LOP3_I            R24, R22, 0xff, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R25, R22, 8, CTRL_ALU(1)
    S_LOP3_I            R26, R23, 0xff, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R27, R23, 8, CTRL_ALU(6)
    S_LOP3_I            R24, R24, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R25, R25, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R26, R26, 0x80, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R27, R27, 0x80, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_I            R24, R24, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R25, R25, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R26, R26, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R27, R27, F32_MAGIC_U32, LOP3_OR, CTRL_ALU(6)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_P128, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_P128, CTRL_ALU(6)
    S_FMUL_R            R24, R24, R14, CTRL_ALU(1)
    S_FMUL_R            R25, R25, R14, CTRL_ALU(1)
    S_FMUL_R            R26, R26, R14, CTRL_ALU(1)
    S_FMUL_R            R27, R27, R14, CTRL_ALU(6)
    DQ_PACK4_F16        R24, R25, R26, R27, R38, R39

    S_STG_E_128         R4, 0, R36, CTRL_RD(4, 2)
    S_EXIT              PRED_PT, CTRL_WAIT(16, 5)
    S_END_KERNEL
    S_Q4K_PAD_256

; ============================================================================
; 2. k_alpha_beta_hmma_sm70 (FP16 L2-hot W[48, 5120] + 1.0x-X[B, 5120]!)
;    grid=(1, ceil(B/8), 1), block=128, regs=64 (max GP reg = R59 <= 61!), smem=0x2400
;    Persistent regs:
;      R36..R43: Acc_w[8, 32]
;      R44: lane (0..31), R45: warp_id (0..3)
;      R46:R47: w_ptr (wf16_va + row_in_pass*10240 + c8*16, +128/iter)
;      R48:R49: x_ptr (x_f16_va + t*10240 + c8*16, +128/iter)
;      R50: s_x_st, R51: s_w0_st, R52: s_w1_st, R58: s_w2_st
;      R53: s_x_rd, R54: s_w_rd, R55: swz_x_rd, R56: swz_w_rd
;      R57: iter (0..79), R59: const 1
; ============================================================================
align 256
k_alpha_beta_hmma_sm70:
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R2,  SR_CTAID_Y, CTRL_WR(1, 1)
    S_S2R               R44, SR_LANEID,  CTRL_WR(2, 1)

    %assign _ai 36
    %rep 8
        S_MOV_I         _ai, F32_ZERO, CTRL_ALU(1)
        %assign _ai (_ai + 1)
    %endrep

    S_MOV_C0            R46, 0x170, CTRL_ALU(1)             ; wf16_va
    S_MOV_C0            R47, 0x174, CTRL_ALU(1)
    S_MOV_C0            R48, 0x180, CTRL_ALU(1)             ; x_f16_va
    S_MOV_C0            R49, 0x184, CTRL_ALU(1)
    S_MOV_C0            R10, 0x198, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R11, 0x19c, CTRL_ALU(6)
    S_LDG_E             R12, R10, 16, CTRL_WR(3, 4)         ; B (bar 3)

    S_SHF_R_U32_I       R45, R0, 5, CTRL_WAIT(7, 1)         ; warp_id (0..3)
    S_SHF_R_U32_I       R13, R0, 3, CTRL_ALU(1)             ; row_in_pass (0..15)
    S_LOP3_I            R14, R0, 7, LOP3_AND, CTRL_ALU(6)   ; c8 (0..7)

    ; Zero padding rows 24..31 of smem_Wa (0x1000..0x13FF) & smem_Wb (0x2000..0x23FF) ONCE!
    S_ISETP_U32_I       CMP_LT, P5, R13, 8, CTRL_ALU(1)
    S_LOP3_I            R17, R13, 7, LOP3_AND, CTRL_YLD(13)
    S_MOV_I             R18, 0x1000, CTRL_ALU(1)
    S_MOV_I             R19, 0x2000, CTRL_ALU(6)
    S_SEL_R             R18, R18, R19, P5, CTRL_ALU(1)
    S_SHL_I             R17, R17, 7, CTRL_ALU(1)
    S_SHL_I             R19, R14, 4, CTRL_ALU(6)
    S_IADD3_R           R18, R18, R17, RZ, CTRL_ALU(6)
    S_IADD3_R           R18, R18, R19, RZ, CTRL_ALU(1)
    S_MOV_I             R20, 0, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_ALU(1)
    S_MOV_I             R22, 0, CTRL_ALU(1)
    S_MOV_I             R23, 0, CTRL_ALU(6)
    S_STS_128           R18, 0, R20, CTRL_RD(0, 2)

    ; w_ptr (R46:R47) = wf16_va + row_in_pass*10240 + c8*16
    S_IMAD_I            R24, R13, 5120, RZ, CTRL_ALU(6)
    S_IMAD_I            R24, R14, 8, R24, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R46, R24, 2, R46, CTRL_ALU(1)

    ; P1 = (tid < 64), P0 = (tid < 64 && tb*8 + row_x < B)
    S_IMAD_I            R27, R2, 8, R13, CTRL_WAIT(8, 6)    ; t (wait B bar 3!)
    S_ISETP_U32_I       CMP_LT, P1, R0, 64, CTRL_YLD(13)
    S_SEL_R             R28, R27, R12, P1, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R28, R12, CTRL_ALU(6)

    ; x_ptr (R48:R49) = x_f16_va + (t*5120 + c8*8)*2
    S_IMAD_I            R28, R27, 5120, RZ, CTRL_ALU(6)
    S_IMAD_I            R28, R14, 8, R28, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R48, R28, 2, R48, CTRL_ALU(1)

    ; s_x_st (R50) = row_x*128 + ((c8 ^ (row_x & 7)) << 4)
    S_LOP3_I            R29, R13, 7, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R30, R29, 7, CTRL_ALU(1)
    S_LOP3_R            R29, R14, R29, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R29, R29, 4, CTRL_ALU(6)
    S_IADD3_R           R50, R30, R29, RZ, CTRL_ALU(1)

    ; s_w0_st (R51), s_w1_st (R52), s_w2_st (R58)
    S_LOP3_I            R29, R13, 3, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R30, R13, 8, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R30, R30, 1, CTRL_ALU(6)
    S_LOP3_R            R29, R29, R30, LOP3_OR, CTRL_ALU(6)
    S_LOP3_R            R30, R14, R29, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R30, R30, 4, CTRL_ALU(1)
    S_SHL_I             R31, R13, 7, CTRL_ALU(6)
    S_IADD3_R           R51, R31, R30, RZ, CTRL_ALU(6)
    S_IADD3_I           R51, R51, 0x0400, RZ, CTRL_ALU(6)   ; s_w0_st

    S_IADD3_I           R32, R51, 0x0800, RZ, CTRL_ALU(1)   ; Wa[16..23]
    S_LOP3_I            R33, R29, 4, LOP3_XOR, CTRL_ALU(6)
    S_LOP3_R            R33, R14, R33, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R33, R33, 4, CTRL_ALU(1)
    S_LOP3_I            R34, R13, 7, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R34, R34, 7, CTRL_ALU(6)
    S_IADD3_R           R35, R34, R33, RZ, CTRL_ALU(6)
    S_IADD3_I           R35, R35, 0x1400, RZ, CTRL_ALU(6)   ; Wb[0..7]
    S_SEL_R             R52, R32, R35, P5, CTRL_ALU(1)      ; s_w1_st

    S_IADD3_I           R34, R13, 8, RZ, CTRL_ALU(6)
    S_SHL_I             R34, R34, 7, CTRL_ALU(6)
    S_IADD3_R           R58, R34, R33, RZ, CTRL_ALU(6)
    S_IADD3_I           R58, R58, 0x1400, RZ, CTRL_ALU(1)   ; s_w2_st

    ; HMMA read bases: s_x_rd (R53), s_w_rd (R54), swz_x_rd (R55), swz_w_rd (R56)
    S_LOP3_I            R29, R44, 3,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R30, R44, 4,  CTRL_ALU(1)
    S_LOP3_I            R31, R44, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R32, R45, 1,  LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R33, R45, 1,  CTRL_ALU(6)
    S_IMAD_I            R29, R30, 4,  R29, CTRL_ALU(1)
    S_SHL_I             R32, R32, 2,  CTRL_ALU(6)
    S_IMAD_I            R31, R31, 2,  R29, CTRL_ALU(1)
    S_SHL_I             R53, R29, 7,  CTRL_ALU(1)
    S_LOP3_R            R55, R29, R32, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R34, R44, 7,  LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R54, R31, 7,  CTRL_ALU(1)
    S_LOP3_R            R56, R34, R32, LOP3_XOR, CTRL_ALU(6)
    S_IMAD_I            R54, R33, 0x1000, R54, CTRL_ALU(6)
    S_IADD3_I           R54, R54, 0x0400, RZ, CTRL_ALU(1)

    S_MOV_I             R57, 0, CTRL_ALU(1)                 ; iter = 0..79
    S_MOV_I             R59, 1, CTRL_ALU(6)                 ; const 1
    ; Prologue: prefetch iter 0 -> R0..R15 (bar 4 = W, bar 5 = X) + wait zeroing STS (bar 0)!
    S_LDG_E_128         R0,  R46, 0,      CTRL_WR(4, 1)
    S_LDG_E_128         R4,  R46, 163840, CTRL_WR(4, 1)
    S_LDG_E_128         R8,  R46, 327680, CTRL_WR(4, 1)
    S_LDG_E_128         R12, R48, 0,      CTRL_WR(5, 2), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(1, 6)

    ; ========================================================================
    ; Software-Pipelined Main K-Loop (80 iters): LDG(iter+1) overlaps HMMA(iter)!
    ;   bars 4,5 = prefetched LDG.E.128 (R0..R15); bars 0..3 = STS / LDS / HMMA!
    ; ========================================================================
.ab_klp:
    ; 1. Store current iter's R0..R15 -> SMEM (wait bar 4=W, bar 5=X!)
    S_STS_128           R51, 0, R0, CTRL_RD_WAIT(0, 16, 1)
    S_STS_128           R52, 0, R4, CTRL_RD(0, 1)
    S_STS_128           R58, 0, R8, CTRL_RD(0, 1)

    S_MOV_I             R12, 0, CTRL_WAIT(32, 1), PRED_NP0
    S_MOV_I             R13, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R14, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             R15, 0, CTRL_ALU(4), PRED_NP0
    S_STS_128           R50, 0, R12, CTRL_RD_WAIT(1, 32, 1), PRED_P1

    ; Advance pointers & iter AFTER prev LDG bars 4 & 5 have completed!
    S_IMAD_WIDE_U32_I   R46, R59, 128, R46, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R48, R59, 128, R48, CTRL_ALU(1)
    S_IADD3_I           R57, R57, 1,   RZ,  CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P4, R57, 80, CTRL_YLD(13)

    ; Wait STS read-done (bar 0+1 = mask 3) + CTA sync before reading SMEM & overwriting R0..R15!
    S_BAR_SYNC          CTRL_WAIT(3, 6)

    ; 2. Prefetch iter+1 -> R0..R15 (bars 4 & 5) WHILE HMMA runs on R16..R31 (bars 0..3)!
    S_BRA               .ab_skip_pf, PRED_NP4, CTRL_ALU(5)
    S_LDG_E_128         R0,  R46, 0,      CTRL_WR(4, 1)
    S_LDG_E_128         R4,  R46, 163840, CTRL_WR(4, 1)
    S_LDG_E_128         R8,  R46, 327680, CTRL_WR(4, 1)
    S_LDG_E_128         R12, R48, 0,      CTRL_WR(5, 2), PRED_P0
.ab_skip_pf:

    ; 3. Acc_w[8, 32] += X[8, 32] @ W[32, 32]^T (4 unrolled chunks, bars 0..3 only!)
    AB_LDS_CHUNK        0, 16, 20, 0, 0
    AB_LDS_CHUNK        1, 24, 28, 1, 0
    AB_HMMA_RC4         36, 16, 20, CTRL_WAIT(1, 2), CTRL_ALU(2)
    AB_HMMA_RC4         36, 18, 22, CTRL_ALU(2),     CTRL_RD(2, 2)

    AB_LDS_CHUNK        2, 16, 20, 0, 4
    AB_HMMA_RC4         36, 24, 28, CTRL_WAIT(2, 2), CTRL_ALU(2)
    AB_HMMA_RC4         36, 26, 30, CTRL_ALU(2),     CTRL_RD(3, 2)

    AB_LDS_CHUNK        3, 24, 28, 1, 8
    AB_HMMA_RC4         36, 16, 20, CTRL_WAIT(1, 2), CTRL_ALU(2)
    AB_HMMA_RC4         36, 18, 22, CTRL_ALU(2),     CTRL_RD(2, 2)

    AB_HMMA_RC4         36, 24, 28, CTRL_WAIT(6, 2), CTRL_ALU(2)
    AB_HMMA_RC4         36, 26, 30, CTRL_ALU(2),     CTRL_WR(3, 2)

    S_BAR_SYNC          CTRL_WAIT(8, 6)
    S_BRA               .ab_klp, PRED_P4, CTRL_ALU(5)

    ; --- Epilogue ---
    S_LOP3_I            R0, R44, 1,  LOP3_AND, CTRL_WAIT(48, 1)
    S_SHF_R_U32_I       R1, R44, 4,  CTRL_ALU(1)
    S_LOP3_I            R2, R44, 12, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R3, R44, 2,  LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R0, R1,  4,  R0, CTRL_ALU(1)
    S_IMAD_I            R2, R2,  2,  R3, CTRL_ALU(6)
    S_SHL_I             R4, R45, 10, CTRL_ALU(1)
    S_SHL_I             R0, R0,  7,  CTRL_ALU(1)
    S_SHL_I             R2, R2,  2,  CTRL_ALU(6)
    S_IADD3_R           R4, R4, R0, RZ, CTRL_ALU(6)
    S_IADD3_R           R4, R4, R2, RZ, CTRL_ALU(6)
    S_STS_64            R4, 0,   R36, CTRL_RD(0, 1)
    S_STS_64            R4, 16,  R40, CTRL_RD(0, 1)
    S_STS_64            R4, 256, R38, CTRL_RD(0, 1)
    S_STS_64            R4, 272, R42, CTRL_RD(0, 2)
    S_BAR_SYNC          CTRL_WAIT(1, 6)

    S_S2R               R3, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(1, 1)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x188, CTRL_ALU(1)
    S_MOV_C0            R9,  0x18c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x190, CTRL_ALU(1)
    S_MOV_C0            R11, 0x194, CTRL_ALU(1)
    S_MOV_C0            R14, 0x198, CTRL_ALU(1)
    S_MOV_C0            R15, 0x19c, CTRL_ALU(6)
    S_LDG_E             R12, R14, 16, CTRL_WR(2, 2)

    S_SHF_R_U32_I       R14, R3, 4, CTRL_WAIT(7, 1)
    S_LOP3_I            R1,  R3, 15, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R13, R2, 8, R14, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R13, R12, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_SHL_I             R15, R14, 7, CTRL_ALU(1)
    S_SHL_I             R12, R1,  2, CTRL_ALU(6)
    S_IADD3_R           R0,  R15, R12, RZ, CTRL_ALU(6)
    AB_EP_OUT

    S_ISETP_U32_I       CMP_GE, P1, R1, 8, CTRL_YLD(13)
    S_EXIT              PRED_P1, CTRL_ALU(4)
    S_IADD3_I           R1,  R1,  16, RZ, CTRL_ALU(1)
    S_IADD3_I           R0,  R0,  64, RZ, CTRL_ALU(6)
    AB_EP_OUT

    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_Q4K_PAD_256
